"""Paraxial axisymmetric mirror (``geometry.model = "mirror"``).

The coefficients are checked against the field line itself, ``r = r0 sqrt(B0/B)``
(flux conservation), and against the zero-shear slab at mirror ratio 1. The
physics anchor is the interchange estimate ``gamma^2 = omega_*T <omega_D>`` in the
strong-gradient limit (Biglari, Diamond & Rosenbluth, Phys. Fluids B 1, 109
(1989)), with the drift averaged over the flux-tube volume ``dl/B`` as for mirror
flute modes (Rosenbluth & Longmire, Ann. Phys. 1, 120 (1957)):
``gamma = k_y sqrt(2 (a/L_T) <cv>)`` for ``cv = gb``, adiabatic electrons with
``Te = Ti``, in the fast-transit flute regime (``k_par v_ti ~ 1 >> gamma``).
"""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest
from support.helpers import by_precision

from gkx.config import GeometryConfig, GridConfig
from gkx.geometry import (
    MirrorGeometry,
    SAlphaGeometry,
    SlabGeometry,
    apply_geometry_grid_defaults,
    build_flux_tube_geometry,
    load_imported_geometry_netcdf,
    sample_flux_tube_geometry,
    write_geometry_netcdf,
)
from gkx.objectives.core import (
    LinearTerms,
    _default_gradient_linear_params,
    solver_linear_operator_matrix_from_geometry,
)

R, Z0, RHOC = 4.0, 1.0, 0.2
THETA = np.linspace(-np.pi, np.pi, 64, endpoint=False)


def _profiles(geometry, theta=THETA):
    data = sample_flux_tube_geometry(geometry, theta)
    names = ("bmag", "bgrad", "gds2", "gds21", "gds22", "cv", "gb", "cv0", "jacobian")
    return {n: np.asarray(getattr(data, f"{n}_profile")) for n in names}


def test_mirror_coefficients_follow_the_flux_conserving_field_line() -> None:
    geometry = MirrorGeometry(mirror_ratio=R, z0=Z0, rhoc=RHOC)
    p = _profiles(geometry)
    b = p["bmag"]
    assert (b.min(), b.max(), b[32], b[0]) == pytest.approx((1.0, R, 1.0, R))
    k = np.fft.fftfreq(THETA.size, d=1.0 / THETA.size)
    dlnb = np.fft.ifft(1j * k * np.fft.fft(np.log(b))).real
    np.testing.assert_allclose(p["bgrad"], dlnb / Z0, atol=1e-5)
    # |grad x|^2 = |grad y|^2 = (r0/r)^2 = B/B0: flux r^2 B is conserved; no shear.
    np.testing.assert_allclose(p["gds2"], b)
    np.testing.assert_allclose(p["gds22"], b)
    assert not np.any(p["gds21"]) and not np.any(p["cv0"])
    # float32: a product of two rounded profiles, 1-2 ulp from one.
    rtol = by_precision(1e-7, 1e-6)
    np.testing.assert_allclose(p["jacobian"] * b / Z0, 1.0, rtol=rtol)
    # Curvature of the line r(z) by finite differences: (b x kappa).grad y / b.
    z = np.linspace(-np.pi, np.pi, 20001) * Z0
    r = RHOC / np.sqrt(1.0 + (R - 1.0) * np.sin(z / (2 * Z0)) ** 2)
    dr = np.gradient(r, z)
    kappa = np.gradient(dr, z) / (1.0 + dr**2) ** 1.5
    expected = -kappa * r / RHOC
    cv = np.asarray(geometry.drift_coeffs(z / Z0)[0])
    inner = slice(2, -2)  # np.gradient is one-sided at the ends
    np.testing.assert_allclose(cv[inner], expected[inner], atol=2e-3 * cv.max())
    np.testing.assert_array_equal(p["cv"], p["gb"])  # vacuum: kappa = grad_perp ln B
    # Unfavourable at the midplane, favourable at the throats, with the s-alpha
    # convention: cv = 1/R_c for a line of curvature radius R_c bulging outward.
    assert p["cv"][32] == pytest.approx(RHOC * (R - 1) / (4 * Z0**2)) and p["cv"][0] < 0
    outboard = SAlphaGeometry(q=1.0, s_hat=0.0, epsilon=0.0, R0=1.0 / p["cv"][32])
    assert float(outboard.drift_coeffs(np.zeros(1))[0][0]) == pytest.approx(p["cv"][32])


def test_mirror_ratio_one_is_the_shear_free_slab() -> None:
    mirror = _profiles(MirrorGeometry(mirror_ratio=1.0, z0=2.0, rhoc=RHOC))
    slab = _profiles(SlabGeometry(s_hat=0.0, z0=2.0, zero_shat=True))
    for name, values in mirror.items():
        np.testing.assert_allclose(values, slab[name], atol=1e-7, err_msg=name)


def test_mirror_deck_keys_build_a_periodic_shear_free_tube() -> None:
    cfg = GeometryConfig(model="mirror", mirror_ratio=R, z0=Z0, rhoc=RHOC)
    geometry = build_flux_tube_geometry(cfg)
    assert geometry == MirrorGeometry(mirror_ratio=R, z0=Z0, rhoc=RHOC)
    grid = apply_geometry_grid_defaults(geometry, GridConfig(boundary="linked"))
    assert grid.boundary == "periodic"
    assert sample_flux_tube_geometry(geometry, THETA).source_model == "mirror"
    leaves = jax.tree_util.tree_leaves(geometry)
    assert leaves == [R, Z0, RHOC]
    with pytest.raises(ValueError, match="mirror_ratio"):
        GeometryConfig(model="mirror", mirror_ratio=0.5)


def _growth(mirror_ratio=R, rhoc=RHOC, tprim=6.0, terms=None, ky=0.1):
    geometry = sample_flux_tube_geometry(
        MirrorGeometry(mirror_ratio=mirror_ratio, z0=Z0, rhoc=rhoc), THETA[::4]
    )
    params = replace(  # Hermite hypercollision exponent of the deck: Nm / 2
        _default_gradient_linear_params(geometry), tprim=tprim, fprim=0.0, p_hyper_m=6.0
    )
    matrix = solver_linear_operator_matrix_from_geometry(
        geometry,
        n_laguerre=4,
        n_hermite=12,
        ly=2 * np.pi / ky,
        params_linear=params,
        **({} if terms is None else {"terms": terms}),
    )
    return float(np.max(np.linalg.eigvals(np.asarray(matrix)).real))


@pytest.mark.parametrize(
    ("mirror_ratio", "rhoc", "gamma"),
    [(4.0, 0.2, 0.0573), (4.0, 0.1, 0.0421), (2.0, 0.2, 0.0307)],
)
def test_mirror_interchange_growth_matches_the_estimate(
    mirror_ratio, rhoc, gamma
) -> None:
    """16 points, (Nl, Nm) = (4, 12): within 3% of (6, 16) and 1e-5 of 32 points."""

    theta = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    geometry = MirrorGeometry(mirror_ratio=mirror_ratio, z0=Z0, rhoc=rhoc)
    b, cv = (
        np.asarray(geometry.bmag(theta)),
        np.asarray(geometry.drift_coeffs(theta)[0]),
    )
    estimate = 0.1 * np.sqrt(2 * 6.0 * np.sum(cv / b) / np.sum(1 / b))
    measured = _growth(mirror_ratio, rhoc)
    assert measured == pytest.approx(gamma, rel=0.02)
    assert measured == pytest.approx(estimate, rel=0.08)


def test_mirror_growth_needs_curvature_and_an_outward_gradient() -> None:
    base = _growth()
    assert abs(_growth(mirror_ratio=1.0)) < 1e-5  # uniform field: shear-free slab
    assert _growth(tprim=-6.0) < 0.15 * base  # gradient reversed
    assert _growth(terms=LinearTerms(curvature=0.0, gradb=0.0)) < 0.15 * base
    # No drive: the |kz| hypercollisions damp the grid-scale streaming-mirror mode
    # that grows at ~1 v_ti/a without them.
    assert _growth(tprim=0.0) < 0.025 * base


def test_a_written_mirror_line_runs_as_the_analytic_deck(tmp_path) -> None:
    """``geometry_file`` route of examples/16: write, load, same eigenvalue."""

    import gkx
    from support.paths import REPO_ROOT

    case = gkx.load(REPO_ROOT / "examples" / "15_mirror" / "case.toml")
    sampled = sample_flux_tube_geometry(
        MirrorGeometry.from_config(case.geometry), THETA[::4]
    )
    path = write_geometry_netcdf(sampled, tmp_path / "line.nc")
    loaded = load_imported_geometry_netcdf(path)
    for name in ("bmag", "bgrad", "gds2", "gds22", "cv", "gb", "jacobian", "grho"):
        np.testing.assert_array_equal(
            getattr(loaded, f"{name}_profile"), getattr(sampled, f"{name}_profile")
        )
    assert float(loaded.gradpar()) == float(sampled.gradpar()) == 1.0 / Z0
    # HDF5 is not thread-safe; thread-pool scan workers load geometry concurrently.
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        lines = list(pool.map(load_imported_geometry_netcdf, [path] * 32))
    assert all(np.array_equal(g.bmag_profile, loaded.bmag_profile) for g in lines)
    imported = case.replace(
        geometry=replace(
            case.geometry, model="imported-netcdf", geometry_file=str(path)
        )
    )
    analytic, line = gkx.solve(case), gkx.solve(imported)
    assert line.gamma == pytest.approx(analytic.gamma, rel=1e-6)
    assert line.omega == pytest.approx(analytic.omega, abs=1e-6)
