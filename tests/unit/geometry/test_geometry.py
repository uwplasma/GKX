"""Geometry helper tests."""

from dataclasses import replace
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from support.helpers import by_precision, patch_attrs

from gkx.config import GeometryConfig, GridConfig
from gkx.geometry import (
    ZERO_SHAT_THRESHOLD,
    FluxTubeGeometryData,
    SAlphaGeometry,
    SlabGeometry,
    _bgrad_from_bmag,
    _periodic_spectral_derivative,
    apply_geometry_grid_defaults,
    build_flux_tube_geometry,
    ensure_flux_tube_geometry_data,
    load_imported_geometry_netcdf,
    sample_flux_tube_geometry,
    twist_shift_params,
)
from gkx.core_grid import build_spectral_grid
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearParams
import json
from gkx.geometry.differentiable import observable_gradient_validation_report
from gkx.geometry.autodiff_checks import _sensitivity_conditioning_metadata
from gkx.geometry.kernels import (
    finite_diff_nonuniform,
    centered_reflected_difference,
    weighted_centered_difference,
    extend_nperiod_data,
    reflect_and_append,
)
import os
from pathlib import Path
import sys
import netCDF4 as nc
from unittest.mock import MagicMock
from gkx.config import (
    InitializationConfig,
    TimeConfig,
)
from gkx.config import (
    RuntimeConfig,
    RuntimeNormalizationConfig,
    RuntimePhysicsConfig,
    RuntimeSpeciesConfig,
)
from gkx.workflows.runtime.toml import load_runtime_from_toml
from gkx.geometry.vmec_eik import _convert_equilibrium as convert_equilibrium
from gkx.geometry.vmec_eik import gvec_to_wout, write_wout
import gkx.geometry.gvec_state as gvec_state
from gkx.geometry.backend_discovery import geometry_precision
from gkx.geometry.vmec_eik import (
    build_vmec_geometry_request,
    generate_runtime_vmec_eik,
)
import gkx.geometry.imported_vmec as vmec_backend
from gkx.geometry.imported_vmec import internal_vmec_backend_available
from types import SimpleNamespace
import gkx.geometry.vmec_state_controls as controls
import gkx.geometry.vmec_boozer_derivatives as vmec_derivatives
import gkx.geometry.vmec_field_line_sampling as vmec_fieldline_numerics
from gkx.geometry.imported_vmec import _Struct
from gkx.geometry.imported_vmec import (
    _apply_flux_tube_cut,
    _booz_read_wout_square_layout_failure,
    _booz_xform_jax_search_paths,
    _equal_arc_remap,
    _import_booz_backend,
    _import_module_with_search_paths,
    _vmec_fieldlines,
    dermv,
    generate_vmec_eik_internal,
)
from gkx.operators.linear.params import (
    linear_params_for_geometry,
)
import tempfile
from support.reference_physics import _array_parity_metrics
from gkx.geometry.vmec_boozer_derivatives import (
    _MU_0,
    boozer_pressure_gradient,
    raw_drift_profiles,
)
import subprocess
import tomllib
from support.paths import REPO_ROOT


def test_kperp2_matches_s_alpha():
    """k_perp^2 should match the s-alpha formula for kx(theta)."""
    geom = SAlphaGeometry(q=1.4, s_hat=1.0, epsilon=0.0)
    kx0 = jnp.array(0.0)
    ky = jnp.array(1.0)
    theta = jnp.array([0.0, 2.0])
    kperp2 = geom.k_perp2(kx0, ky, theta)
    assert jnp.allclose(kperp2[0], 1.0)
    assert jnp.allclose(kperp2[1], 5.0)


def test_geometry_from_config():
    """Geometry config should map cleanly into the geometry class."""
    cfg = GeometryConfig(q=1.7, s_hat=0.9, epsilon=0.2, R0=3.0, B0=2.0, alpha=0.1)
    for geom in (SAlphaGeometry.from_config(cfg), build_flux_tube_geometry(cfg)):
        assert isinstance(geom, SAlphaGeometry)
        assert geom.q == 1.7
        assert geom.R0 == 3.0
        assert geom.alpha == 0.1

    slab = build_flux_tube_geometry(
        GeometryConfig(model="slab", s_hat=0.3, z0=2.5, zero_shat=False)
    )
    assert isinstance(slab, SlabGeometry)
    assert slab.s_hat == pytest.approx(0.3)
    assert slab.gradpar() == pytest.approx(0.4)


def test_slab_geometry_matches_reference_contract():
    geom = SlabGeometry(s_hat=0.4, z0=3.0)
    theta = jnp.array([-jnp.pi, 0.0, jnp.pi / 2.0])
    gds2, gds21, gds22 = geom.metric_coeffs(theta)
    cv, gb, cv0, gb0 = geom.drift_coeffs(theta)

    assert jnp.allclose(geom.bmag(theta), jnp.ones_like(theta))
    assert jnp.allclose(geom.bgrad(theta), jnp.zeros_like(theta))
    assert geom.gradpar() == pytest.approx(1.0 / 3.0)
    assert jnp.allclose(cv, jnp.zeros_like(theta))
    assert jnp.allclose(gb, jnp.zeros_like(theta))
    assert jnp.allclose(cv0, jnp.zeros_like(theta))
    assert jnp.allclose(gb0, jnp.zeros_like(theta))
    assert jnp.allclose(gds2, 1.0 + (0.4 * theta) ** 2)
    assert jnp.allclose(gds21, -(0.4 * 0.4) * theta)
    assert jnp.allclose(gds22, jnp.full_like(theta, 0.16))

    kx = jnp.array([0.0, 0.2])
    ky = jnp.array([0.1, 0.3])
    assert geom.kx_effective(kx, ky, theta[:2]).shape == (2,)
    assert geom.k_perp2(
        kx[None, :, None], ky[:, None, None], theta[None, None, :]
    ).shape == (2, 2, 3)
    cv_d, gb_d = geom.drift_components(kx, ky, theta)
    assert cv_d.shape == (2, 2, 3)
    assert gb_d.shape == (2, 2, 3)
    assert geom.omega_d(kx, ky, theta).shape == (2, 2, 3)


def test_slab_geometry_pytree_roundtrip_and_z0_default() -> None:
    geom = SlabGeometry(s_hat=0.2, z0=None, zero_shat=False)
    children, aux = geom.tree_flatten()
    restored = SlabGeometry.tree_unflatten(aux, children)

    assert restored.s_hat == pytest.approx(geom.s_hat)
    assert restored.gradpar() == pytest.approx(1.0)


def test_zero_shat_slab_geometry_matches_zero_shear_override():
    geom = SlabGeometry.from_config(
        GeometryConfig(model="slab", s_hat=0.8, zero_shat=True)
    )
    theta = jnp.array([-1.0, 0.0, 1.0])
    gds2, gds21, gds22 = geom.metric_coeffs(theta)

    assert geom.s_hat == pytest.approx(0.0)
    assert geom.gradpar() == pytest.approx(1.0)
    assert jnp.allclose(gds2, jnp.ones_like(theta))
    assert jnp.allclose(gds21, jnp.zeros_like(theta))
    assert jnp.allclose(gds22, jnp.ones_like(theta))


@pytest.mark.parametrize("model", ["slab", "s-alpha"])
def test_auto_zero_shat_threshold_matches_reference_default(model):
    cfg = GeometryConfig(s_hat=0.1 * ZERO_SHAT_THRESHOLD, zero_shat=False)
    if model == "slab":
        geom = SlabGeometry.from_config(replace(cfg, model="slab"))
        assert geom.zero_shat is True
    else:
        geom = SAlphaGeometry.from_config(cfg)
        theta = jnp.array([-1.0, 0.0, 1.0])
        assert jnp.allclose(geom.metric_coeffs(theta)[2], jnp.ones_like(theta))
    assert geom.s_hat == pytest.approx(0.0)


@pytest.mark.parametrize("geometry_type", [SAlphaGeometry, SlabGeometry])
@pytest.mark.parametrize("shear_value", [0.8, -0.8])
def test_analytic_metric_finite_shear_jit_gradient_matches_finite_difference(
    geometry_type,
    shear_value: float,
) -> None:
    dtype = jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32
    theta = jnp.asarray([-0.7, 0.2, 1.1], dtype=dtype)
    shear = jnp.asarray(shear_value, dtype=dtype)
    step = jnp.asarray(1.0e-5 if dtype == jnp.float64 else 1.0e-3, dtype=dtype)

    def metric_vector(s_hat: jnp.ndarray) -> jnp.ndarray:
        if geometry_type is SAlphaGeometry:
            geom = SAlphaGeometry(q=1.4, s_hat=s_hat, epsilon=0.18, alpha=0.2)
        else:
            geom = SlabGeometry(s_hat=s_hat)
        return jnp.concatenate([coeff.ravel() for coeff in geom.metric_coeffs(theta)])

    gradient = jax.jacrev(metric_vector)(shear)
    compiled_gradient = jax.jit(jax.jacrev(metric_vector))(shear)
    finite_difference = (metric_vector(shear + step) - metric_vector(shear - step)) / (
        2.0 * step
    )

    np.testing.assert_allclose(
        np.asarray([gradient, compiled_gradient]),
        np.stack([finite_difference, finite_difference]),
        rtol=2.0e-3 if dtype == jnp.float32 else 2.0e-8,
        atol=2.0e-4 if dtype == jnp.float32 else 2.0e-10,
    )


def test_sampled_analytic_geometry_keeps_floats_and_passes_tracers() -> None:
    """Concrete parameters stay host floats; traced ones reach the sampled data."""

    theta = jnp.linspace(-jnp.pi, jnp.pi, 6, endpoint=False)
    geom = sample_flux_tube_geometry(
        SAlphaGeometry(q=1.4, s_hat=jnp.asarray(0.8), epsilon=0.18, R0=2.5), theta
    )
    for name in ("gradpar_value", "q", "s_hat", "epsilon", "R0", "B0", "alpha"):
        assert type(getattr(geom, name)) is float, name
    assert geom.gradpar() == abs(1.0 / (1.4 * 2.5))
    assert type(linear_params_for_geometry(geom).kpar_scale) is float

    def kpar_scale(q):
        traced = sample_flux_tube_geometry(
            SAlphaGeometry(q=q, s_hat=0.8, epsilon=0.18, R0=2.5), theta
        )
        assert isinstance(traced.q, jax.core.Tracer)
        return linear_params_for_geometry(traced).kpar_scale

    np.testing.assert_allclose(
        jax.grad(kpar_scale)(1.4), -1.0 / (1.4**2 * 2.5), rtol=by_precision(1e-12, 1e-6)
    )

    def non_scalar(q):
        return sample_flux_tube_geometry(
            SAlphaGeometry(q=q, s_hat=0.8, epsilon=0.18), theta
        ).gradpar_value

    with pytest.raises(ValueError, match="gradpar must be scalar"):
        jax.jit(non_scalar)(jnp.ones(2))


def test_bmag_and_omega_d_shapes():
    """Magnetic field and drift frequency should have consistent shapes."""
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    theta = jnp.array([0.0])
    bmag = geom.bmag(theta)
    assert jnp.isclose(bmag[0], 1.0 / (1.0 + geom.epsilon))
    assert jnp.isclose(geom.gradpar(), jnp.abs(1.0 / (geom.q * geom.R0)))

    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0))
    omega_d = geom.omega_d(grid.kx, grid.ky, grid.z)
    assert omega_d.shape == (grid.ky.size, grid.kx.size, grid.z.size)


def test_metric_and_drift_coeffs_at_midplane():
    """Metric and drift coefficients should reduce cleanly at theta=0."""
    geom = SAlphaGeometry(q=1.4, s_hat=0.7, epsilon=0.0, R0=2.0, alpha=0.2)
    theta = jnp.array([0.0])
    gds2, gds21, gds22 = geom.metric_coeffs(theta)
    assert jnp.isclose(gds2[0], 1.0)
    assert jnp.isclose(gds21[0], 0.0)
    assert jnp.isclose(gds22, geom.s_hat * geom.s_hat)

    cv, gb, cv0, gb0 = geom.drift_coeffs(theta)
    expected = geom.drift_scale * (1.0 / geom.R0)
    assert jnp.isclose(cv[0], expected)
    assert jnp.isclose(gb[0], cv[0])
    assert jnp.isclose(cv0[0], 0.0)
    assert jnp.isclose(gb0[0], 0.0)

    cv_d, gb_d = geom.drift_components(jnp.array([0.0]), jnp.array([1.0]), theta)
    assert cv_d.shape == (1, 1, 1)
    assert gb_d.shape == (1, 1, 1)
    bgrad = geom.bgrad(theta)
    assert jnp.isfinite(bgrad[0])


def test_kx_effective_shear_shift():
    """kx_effective should include the s-alpha shear shift."""
    geom = SAlphaGeometry(q=1.4, s_hat=1.0, epsilon=0.0, alpha=0.5)
    kx0 = jnp.array([0.2])
    ky = jnp.array([0.3])
    theta = jnp.array([1.0])
    kx_eff = geom.kx_effective(kx0, ky, theta)
    shear = geom.s_hat * theta - geom.alpha * jnp.sin(theta)
    assert jnp.isclose(kx_eff[0], kx0[0] - shear[0] * ky[0])


def test_geometry_tree_roundtrip():
    """Geometry pytree should round-trip through flatten/unflatten."""
    geom = SAlphaGeometry(q=1.5, s_hat=0.8, epsilon=0.2, R0=3.0, B0=1.8, alpha=0.1)
    children, aux = geom.tree_flatten()
    geom2 = SAlphaGeometry.tree_unflatten(aux, children)
    assert geom2.q == geom.q
    assert geom2.s_hat == geom.s_hat
    assert geom2.epsilon == geom.epsilon
    assert geom2.R0 == geom.R0
    assert geom2.B0 == geom.B0
    assert geom2.alpha == geom.alpha


@pytest.mark.parametrize(
    "geom",
    [
        SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778, alpha=0.1),
        SlabGeometry(s_hat=0.5, z0=2.0),
    ],
    ids=["s-alpha", "slab"],
)
def test_sampled_flux_tube_geometry_matches_analytic_profiles(geom):
    """Sampled geometry data should preserve the analytic profiles."""
    theta = jnp.linspace(-jnp.pi, jnp.pi, 17)
    sampled = sample_flux_tube_geometry(geom, theta)

    assert jnp.allclose(sampled.bmag(theta), geom.bmag(theta))
    assert jnp.allclose(sampled.bgrad(theta), geom.bgrad(theta))
    for s_coeff, g_coeff in zip(
        sampled.metric_coeffs(theta), geom.metric_coeffs(theta)
    ):
        assert jnp.allclose(s_coeff, jnp.broadcast_to(g_coeff, theta.shape))

    if isinstance(geom, SlabGeometry):
        assert sampled.source_model == "slab"
        assert jnp.allclose(sampled.bmag(theta), jnp.ones_like(theta))
        assert jnp.allclose(sampled.bgrad(theta), jnp.zeros_like(theta))
        return
    kx = jnp.array([0.0, 0.2])
    ky = jnp.array([0.1, 0.3])
    theta_b = theta[None, None, :]
    assert jnp.allclose(
        sampled.k_perp2(kx[None, :, None], ky[:, None, None], theta_b),
        geom.k_perp2(kx[None, :, None], ky[:, None, None], theta_b),
    )


def test_sampled_flux_tube_geometry_tree_roundtrip():
    """Sampled geometry should behave as a pytree for JAX transforms."""

    geom = SAlphaGeometry(q=1.8, s_hat=0.6, epsilon=0.14, R0=2.4, alpha=0.2)
    theta = jnp.linspace(-jnp.pi, jnp.pi, 9)
    sampled = sample_flux_tube_geometry(geom, theta)

    leaves, treedef = jax.tree_util.tree_flatten(sampled)
    restored = jax.tree_util.tree_unflatten(treedef, leaves)

    assert restored.source_model == sampled.source_model
    assert restored.kperp2_bmag is sampled.kperp2_bmag
    assert jnp.allclose(restored.theta, sampled.theta)
    assert jnp.allclose(restored.bmag_profile, sampled.bmag_profile)
    assert jnp.allclose(restored.cv_profile, sampled.cv_profile)


def test_ensure_flux_tube_geometry_data_trims_closed_theta_interval():
    """Imported geometry should drop the terminal theta point for solver grids."""

    geom = SAlphaGeometry(q=1.7, s_hat=0.9, epsilon=0.1)
    theta_closed = jnp.linspace(-jnp.pi, jnp.pi, 17)
    theta_solver = theta_closed[:-1]
    sampled = replace(
        sample_flux_tube_geometry(geom, theta_closed),
        cylindrical_R_profile=np.linspace(4.0, 5.0, theta_closed.size),
        cylindrical_Z_profile=np.linspace(-1.0, 1.0, theta_closed.size),
        toroidal_angle_profile=np.linspace(-2.0, 2.0, theta_closed.size),
    )

    ensured = ensure_flux_tube_geometry_data(sampled, theta_solver)

    assert ensured is not sampled
    assert ensured.theta.shape == theta_solver.shape
    assert jnp.allclose(ensured.theta, theta_solver)
    assert jnp.allclose(ensured.bmag_profile, sampled.bmag_profile[:-1])
    np.testing.assert_allclose(
        ensured.cylindrical_R_profile, sampled.cylindrical_R_profile[:-1]
    )


def test_sampled_geometry_rejects_mismatched_theta_and_trim_too_short() -> None:
    geom = sample_flux_tube_geometry(
        SAlphaGeometry(q=1.0, s_hat=0.0, epsilon=0.0), jnp.asarray([0.0])
    )

    with pytest.raises(ValueError, match="fewer than two"):
        geom.trim_terminal_theta_point()
    with pytest.raises(ValueError, match="same last dimension"):
        geom.bmag(jnp.asarray([0.0, 1.0]))
    with pytest.raises(ValueError, match="does not match"):
        geom.bmag(jnp.asarray([1.0]))


def test_sampled_geometry_broadcasts_profiles_on_batched_theta() -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 5)
    geom = sample_flux_tube_geometry(
        SAlphaGeometry(q=1.0, s_hat=0.0, epsilon=0.0), theta
    )
    theta_batched = jnp.stack([theta, theta], axis=0)

    bmag = geom.bmag(theta_batched)

    assert bmag.shape == theta_batched.shape
    assert jnp.allclose(bmag[0], geom.bmag(theta))


def test_periodic_derivative_and_bgrad_validation_paths() -> None:
    assert np.allclose(_periodic_spectral_derivative(np.asarray([1.0]), 1.0), [0.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        _periodic_spectral_derivative(np.ones((2, 2)), 1.0)
    with pytest.raises(ValueError, match="one-dimensional"):
        _bgrad_from_bmag(np.ones((2, 2)), np.ones(2), 1.0, closed=False)
    with pytest.raises(ValueError, match="same shape"):
        _bgrad_from_bmag(np.ones(3), np.ones(2), 1.0, closed=False)
    assert np.allclose(
        _bgrad_from_bmag(np.asarray([0.0]), np.asarray([1.0]), 1.0, closed=False),
        [0.0],
    )


_GROUPED_PROFILES = (
    "bmag bgrad gds2 gds21 gds22 cvdrift gbdrift cvdrift0 gbdrift0 jacobian grho"
).split()


def _write_grouped_geometry(path: Path, theta, profiles: dict, scalars: dict) -> Path:
    """Write a grouped ``Grids``/``Geometry`` NetCDF geometry output."""
    pytest.importorskip("netCDF4")
    with nc.Dataset(path, "w") as root:
        root.createDimension("theta", theta.size)
        root.createGroup("Grids").createVariable("theta", "f8", ("theta",))[:] = theta
        geom = root.createGroup("Geometry")
        for name, values in profiles.items():
            values = np.broadcast_to(np.asarray(values, dtype=float), theta.shape)
            geom.createVariable(name, "f8", ("theta",))[:] = values
        for name, value in scalars.items():
            geom.createVariable(name, "f8", ())[:] = value
    return path


def test_build_flux_tube_geometry_rejects_missing_import_file_and_unknown_model() -> (
    None
):
    with pytest.raises(ValueError, match="geometry_file"):
        build_flux_tube_geometry(GeometryConfig(model="imported-netcdf"))
    with pytest.raises(ValueError, match="geometry.model"):
        build_flux_tube_geometry(GeometryConfig(model="banana"))


def test_twist_shift_params_slab_and_imported_geometry_branches() -> None:
    slab = SlabGeometry(s_hat=0.0)
    jtwist, x0 = twist_shift_params(
        slab, GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0, jtwist=0)
    )
    assert jtwist == 1
    assert x0 == pytest.approx(6.0 / (2.0 * np.pi))

    theta = jnp.linspace(-jnp.pi, jnp.pi, 5)
    imported = FluxTubeGeometryData(
        theta=theta,
        gradpar_value=1.0,
        bmag_profile=jnp.ones(5),
        bgrad_profile=jnp.zeros(5),
        gds2_profile=jnp.ones(5),
        gds21_profile=jnp.full(5, -0.3),
        gds22_profile=jnp.full(5, 0.4),
        cv_profile=jnp.zeros(5),
        gb_profile=jnp.zeros(5),
        cv0_profile=jnp.zeros(5),
        gb0_profile=jnp.zeros(5),
        jacobian_profile=jnp.ones(5),
        grho_profile=jnp.ones(5),
        q=1.0,
        s_hat=0.7,
        epsilon=0.0,
        R0=1.0,
    )
    jtwist, x0 = twist_shift_params(
        imported,
        GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0, y0=2.0, jtwist=None),
    )

    assert jtwist != 0
    assert x0 > 0.0


_LINKED_GRID = GridConfig(
    Nx=4, Ny=4, Nz=16, Lx=6.28, Ly=6.28, boundary="linked", y0=10.0
)


def test_apply_geometry_grid_defaults_promotes_near_zero_shat_to_periodic():
    geom = SlabGeometry.from_config(GeometryConfig(model="slab", s_hat=1.0e-8))
    grid = GridConfig(
        Nx=1, Ny=4, Nz=16, Lx=62.8, Ly=2.0 * np.pi * 100.0, boundary="linked", y0=100.0
    )

    adjusted = apply_geometry_grid_defaults(geom, grid)

    assert adjusted.boundary == "periodic"
    assert adjusted.jtwist is None


def test_apply_geometry_grid_defaults_preserves_open_solver_theta(tmp_path):
    theta = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    path = _write_grouped_geometry(
        tmp_path / "geom.out.nc",
        theta,
        dict.fromkeys(_GROUPED_PROFILES, 1.0),
        {"gradpar": 0.4, "q": 1.7, "shat": 0.5, "rmaj": 5.0, "kxfac": 1.7},
    )

    geom = load_imported_geometry_netcdf(path)
    adjusted = apply_geometry_grid_defaults(geom, _LINKED_GRID)

    spacing = theta[1] - theta[0]
    assert adjusted.Nz == theta.size
    assert adjusted.z_min == pytest.approx(theta[0])
    assert adjusted.z_max == pytest.approx(theta[-1] + spacing)


# ---- from test_differentiable_geometry.py ----


def _x64_enabled() -> bool:
    return bool(jax.config.read("jax_enable_x64"))


def test_observable_gradient_validation_report_passes_with_conditioning_metadata() -> (
    None
):
    dtype = jnp.float64 if _x64_enabled() else jnp.float32
    fd_step = 2.0e-5 if _x64_enabled() else 1.0e-3
    atol = 1.0e-7 if _x64_enabled() else 5.0e-4
    rtol = 5.0e-5 if _x64_enabled() else 5.0e-3
    params = jnp.asarray([0.24, -0.37], dtype=dtype)

    def observables(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([x[0] * x[0] + 2.0 * x[1], jnp.sin(x[0]) + x[1] * x[1]])

    report = observable_gradient_validation_report(
        observables,
        params,
        fd_step=fd_step,
        rtol=rtol,
        atol=atol,
        observable_names=("quadratic_drive", "mixed_wave"),
        param_names=("ripple", "shear"),
        tangent=jnp.asarray([0.6, -0.8], dtype=dtype),
    )

    assert report["passed"] is True
    assert report["finite_passed"] is True
    assert report["derivative_tolerance_passed"] is True
    assert report["tangent_tolerance_passed"] is True
    assert report["conditioning_passed"] is True
    assert report["finite_flags"]["autodiff_jacobian"] is True
    assert report["finite_flags"]["finite_difference_jacobian"] is True
    assert report["conditioning"]["jacobian_shape"] == [2, 2]
    assert report["conditioning"]["sensitivity_map_rank"] == 2
    assert np.isfinite(float(report["conditioning"]["jacobian_condition_number"]))
    assert report["conditioning_gate"]["rank_passed"] is True
    assert report["tangent_direction_norm"] == pytest.approx(
        np.linalg.norm([0.6, -0.8])
    )
    assert np.isfinite(float(report["tangent_ad_norm"]))
    assert len(report["gradient_checks"]) == 4
    assert all(row["passed"] for row in report["gradient_checks"])
    json.dumps(report, allow_nan=False)


def test_observable_gradient_chunking_preserves_jacobian_and_records_policy() -> None:
    dtype = jnp.float64 if _x64_enabled() else jnp.float32
    params = jnp.linspace(0.1, 0.6, 6, dtype=dtype)

    def observables(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(
            [jnp.sum(jnp.sin(x)), jnp.dot(x, x), jnp.prod(1.0 + 0.1 * x)]
        )

    common = {
        "fd_step": 2.0e-4 if _x64_enabled() else 2.0e-3,
        "rtol": 2.0e-3 if _x64_enabled() else 2.0e-2,
        "atol": 2.0e-5 if _x64_enabled() else 2.0e-3,
        "condition_number_max": None,
    }
    full = observable_gradient_validation_report(
        observables, params, jacobian_chunk_size=None, **common
    )
    chunked = observable_gradient_validation_report(
        observables, params, jacobian_chunk_size=2, **common
    )

    assert full["jacobian_chunk_size"] is None
    assert chunked["jacobian_chunk_size"] == 2
    assert full["jacobian_mode"] == "reverse"
    assert chunked["jacobian_mode"] == "forward"
    assert full["passed"] is True and chunked["passed"] is True
    np.testing.assert_allclose(
        np.asarray(chunked["jacobian_ad"]),
        np.asarray(full["jacobian_ad"]),
        rtol=1.0e-6,
        atol=1.0e-7,
    )

    forward = observable_gradient_validation_report(
        observables, params, jacobian_mode="forward", **common
    )
    reverse = observable_gradient_validation_report(
        observables, params, jacobian_mode="reverse", **common
    )
    assert forward["jacobian_mode"] == "forward"
    assert reverse["jacobian_mode"] == "reverse"
    np.testing.assert_allclose(
        np.asarray(forward["jacobian_ad"]),
        np.asarray(reverse["jacobian_ad"]),
        rtol=1.0e-6,
        atol=1.0e-7,
    )


def test_observable_gradient_validation_rejects_invalid_mode_policy() -> None:
    def fn(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([jnp.sum(x)])

    params = jnp.ones(3)
    with pytest.raises(ValueError, match="jacobian_mode"):
        observable_gradient_validation_report(fn, params, jacobian_mode="adjoint")
    with pytest.raises(ValueError, match="only valid for forward"):
        observable_gradient_validation_report(
            fn, params, jacobian_mode="reverse", jacobian_chunk_size=1
        )
    for bad, match in (
        (dict(params=jnp.ones((3, 1))), "one-dimensional"),
        (dict(params=jnp.ones(0)), "at least one parameter"),
        (dict(fd_step=0.0), "fd_step"),
        (dict(rtol=-1.0), "non-negative"),
        (dict(relative_floor=0.0), "relative_floor"),
        (dict(condition_number_max=0.0), "condition_number_max"),
        (dict(observable_fn=lambda x: x[:0]), "at least one observable"),
        (dict(observable_names=("a", "b")), "observable_names length"),
        (dict(param_names=("a",)), "param_names length"),
        (dict(tangent=jnp.ones(2)), "tangent must have"),
        (dict(min_rank=-1), "min_rank"),
    ):
        with pytest.raises(ValueError, match=match):
            observable_gradient_validation_report(
                **{"observable_fn": fn, "params": params, **bad}
            )
    one = jnp.ones((1, 3))
    for jac_ad, jac_fd, p, match in (
        (jnp.ones(3), jnp.ones(3), params, "two-dimensional"),
        (one, jnp.ones((2, 3)), params, "matching shapes"),
        (one, one, jnp.ones(2), "parameter length"),
    ):
        with pytest.raises(ValueError, match=match):
            _sensitivity_conditioning_metadata(jac_ad, jac_fd, p, fd_step=1e-4)


def test_complex_observable_is_checked_as_real_and_imaginary_rows() -> None:
    """A complex observable z(x) is validated as the stacked rows (Re z, Im z)."""

    params = jnp.asarray([0.3, -0.2])
    report = observable_gradient_validation_report(
        lambda x: jnp.exp(1j * x) * x,
        params,
        fd_step=by_precision(1e-5, 3e-3),  # float32: h ~ eps32^(1/3)
        condition_number_max=None,
    )
    assert report["conditioning"]["jacobian_shape"] == [4, 2]
    assert report["derivative_tolerance_passed"] is True


def test_observable_gradient_validation_report_fails_strict_json_on_nonfinite_data() -> (
    None
):
    def nonfinite_observables(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([x[0] / 0.0, x[1] * x[1]])

    report = observable_gradient_validation_report(
        nonfinite_observables,
        jnp.asarray([1.0, 0.2]),
        fd_step=1.0e-3,
        rtol=1.0e-3,
        atol=1.0e-5,
        observable_names=("bad", "finite"),
        param_names=("p0", "p1"),
    )

    assert report["passed"] is False
    assert report["finite_passed"] is False
    assert report["finite_flags"]["observables"] is False
    assert report["finite_flags"]["autodiff_jacobian"] is False
    assert any(
        str(reason).startswith("nonfinite:") for reason in report["failure_reasons"]
    )
    assert report["conditioning"]["finite_ad_jacobian"] is False
    assert report["conditioning_gate"]["passed"] is False
    json.dumps(report, allow_nan=False)


def test_observable_gradient_validation_report_fails_ill_conditioned_synthetic_map() -> (
    None
):
    def rank_deficient_observables(x: jnp.ndarray) -> jnp.ndarray:
        shared = x[0] + x[1]
        return jnp.asarray([shared, 2.0 * shared])

    report = observable_gradient_validation_report(
        rank_deficient_observables,
        jnp.asarray([0.1, -0.2]),
        fd_step=1.0e-3,
        rtol=1.0e-3,
        atol=1.0e-5,
        observable_names=("row0", "row1"),
        param_names=("p0", "p1"),
        min_rank=2,
        condition_number_max=1.0e6,
    )

    assert report["finite_passed"] is True
    assert report["derivative_tolerance_passed"] is True
    assert report["passed"] is False
    assert report["conditioning"]["sensitivity_map_rank"] == 1
    assert report["conditioning_gate"]["rank_passed"] is False
    assert report["conditioning_gate"]["condition_number_passed"] is False
    assert "rank_below_required" in report["failure_reasons"]
    assert "ill_conditioned" in report["failure_reasons"]
    json.dumps(report, allow_nan=False)


# ---- from test_miller_geometry.py ----
# Miller geometry backend, eik-file, and low-level kernel tests.


def test_finite_diff_nonuniform_matches_quadratic_derivative() -> None:
    grid = np.array([0.0, 0.5, 1.5, 3.0])
    values = grid**2
    diff = np.asarray(finite_diff_nonuniform(values, grid))
    np.testing.assert_allclose(diff[1:-1], 2.0 * grid[1:-1], atol=1.0e-6)
    assert np.isfinite(diff[[0, -1]]).all()
    np.testing.assert_allclose(
        np.asarray(finite_diff_nonuniform(np.array([1.0, 2.0]), np.array([0.0, 1.0]))),
        [0.0, 0.0],
    )


def test_centered_reflected_difference_handles_1d_and_2d_axes() -> None:
    arr = np.array([1.0, 2.0, 4.0, 7.0])
    np.testing.assert_allclose(
        np.asarray(centered_reflected_difference(arr, axis="l", parity="e")),
        [0.0, 3.0, 5.0, 0.0],
    )
    np.testing.assert_allclose(
        np.asarray(centered_reflected_difference(arr, axis="r")), [2.0, 3.0, 5.0, 6.0]
    )
    arr2 = np.arange(12.0).reshape(3, 4)
    out_r = np.asarray(centered_reflected_difference(arr2, axis="r"))
    out_l = np.asarray(centered_reflected_difference(arr2, axis="l", parity="o"))
    assert out_r.shape == arr2.shape
    assert out_l.shape == arr2.shape
    with pytest.raises(ValueError):
        centered_reflected_difference(np.ones((2, 2, 2)), axis="l")
    with pytest.raises(ValueError):
        centered_reflected_difference(arr, axis="bad")


def test_weighted_centered_difference_handles_weighted_derivatives() -> None:
    """The three-point nonuniform stencil is exact for a quadratic: d(g^2)/dg = 2g."""

    grid = np.array([0.0, 1.0, 2.0, 4.0])
    values = grid**2
    out_l = np.asarray(weighted_centered_difference(values, grid, axis="l", parity="o"))
    np.testing.assert_allclose(out_l[1:-1], 2.0 * grid[1:-1])
    even = np.asarray(weighted_centered_difference(values, grid, axis="l"))
    assert even[0] == even[-1] == 0.0  # an even profile has zero slope at the ends

    arr2 = np.vstack([values, values + 1.0])
    grid2 = np.vstack([grid, grid])
    out2 = np.asarray(weighted_centered_difference(arr2, grid2, axis="l"))
    np.testing.assert_allclose(out2[:, 1:-1], 2.0 * grid2[:, 1:-1])

    with pytest.raises(ValueError):
        weighted_centered_difference(np.ones(3), np.ones(4), axis="l")
    with pytest.raises(ValueError):
        weighted_centered_difference(np.ones((2, 2, 2)), np.ones((2, 2, 2)), axis="l")
    with pytest.raises(ValueError):
        weighted_centered_difference(values, grid, axis="bad")


def test_nperiod_extension_and_reflection_helpers() -> None:
    base = np.array([0.0, 1.0, 2.0])
    even = np.asarray(extend_nperiod_data(base, 2, istheta=False, parity="e"))
    odd = np.asarray(extend_nperiod_data(base, 2, istheta=False, parity="o"))
    theta = np.asarray(extend_nperiod_data(base, 2, istheta=True))
    assert even.size == 7
    assert odd.size == 7
    assert theta.size == 7
    np.testing.assert_allclose(
        np.asarray(reflect_and_append(base, "e")), [2.0, 1.0, 0.0, 1.0, 2.0]
    )
    np.testing.assert_allclose(
        np.asarray(reflect_and_append(base, "o")), [-2.0, -1.0, 0.0, 1.0, 2.0]
    )


# Internal Miller backend request, collocation, and NetCDF contracts.


from gkx.geometry.analytic import MillerCoreParams, build_collocation_surfaces
from gkx.geometry.kernels import _safe_denom, cumulative_trapezoid
from gkx.geometry.imported_miller import (
    _request_attr,
    generate_miller_eik_internal,
)


def _request() -> SimpleNamespace:
    return SimpleNamespace(
        ntheta=24,
        nperiod=1,
        rhoc=0.5,
        q=1.4,
        s_hat=0.8,
        R0=3.0,
        R_geo=3.0,
        shift=0.0,
        akappa=1.0,
        tri=0.0,
        akappri=0.0,
        tripri=0.0,
        betaprim=0.0,
    )


def test_safe_denom_and_request_attr() -> None:
    assert _safe_denom(0.0) > 0.0
    assert _safe_denom(-0.0) > 0.0
    arr = _safe_denom(np.array([0.0, -1.0e-40, 2.0]))
    assert np.all(np.abs(arr) > 0.0)

    req = SimpleNamespace(q=1.4, s_hat=0.9)
    assert _request_attr(req, "qinp", "q") == 1.4
    assert _request_attr(req, "shat", "s_hat") == 0.9
    with pytest.raises(AttributeError):
        _request_attr(req, "missing_a", "missing_b")


def test_cumulative_trapezoid_supports_1d_and_2d() -> None:
    x = np.array([0.0, 1.0, 2.0])
    y = np.array([0.0, 1.0, 2.0])
    np.testing.assert_allclose(cumulative_trapezoid(y, x), [0.0, 0.5, 2.0])

    y2 = np.vstack([y, 2.0 * y])
    out = cumulative_trapezoid(y2, x, axis=1)
    np.testing.assert_allclose(out[0], [0.0, 0.5, 2.0])
    np.testing.assert_allclose(out[1], [0.0, 1.0, 4.0])

    from scipy.integrate import cumulative_trapezoid as scipy_cumtrapz

    x2 = np.vstack([x, x**2 + 0.5])
    np.testing.assert_allclose(
        cumulative_trapezoid(y2, x2), scipy_cumtrapz(y2, x2, axis=1, initial=0.0)
    )
    assert cumulative_trapezoid(np.ones(1), np.ones(1)).tolist() == [0.0]
    for y_bad, x_bad in (
        (np.ones(2), np.ones(3)),
        (y2, np.ones((2, 3, 1))),
        (y2, np.ones(2)),
        (y2, np.ones((2, 2))),
    ):
        with pytest.raises(ValueError):
            cumulative_trapezoid(y_bad, x_bad, axis=-1)
    with pytest.raises(ValueError):
        cumulative_trapezoid(np.array([1.0, 2.0]), np.array([[0.0, 1.0]]))
    with pytest.raises(NotImplementedError):
        cumulative_trapezoid(np.ones((2, 2)), np.ones(2), axis=0)
    with pytest.raises(ValueError):
        cumulative_trapezoid(np.ones((2, 2, 2)), np.ones((2, 2, 2)))


def test_miller_collocation_preserves_signed_shift_derivative() -> None:
    params = MillerCoreParams(
        ntgrid=8,
        nperiod=1,
        rhoc=0.5,
        qinp=1.4,
        shat=0.8,
        rmaj=3.0,
        r_geo=3.0,
        shift=-0.2,
        akappa=1.0,
        tri=0.0,
        akappri=0.0,
        tripri=0.0,
        betaprim=0.0,
        delrho=1.0e-3,
    )

    state = build_collocation_surfaces(params)
    r_midplane = np.asarray(state["r"])[:, 0]
    rho = np.asarray(state["rho"])
    d_rgeom_drho = np.gradient(r_midplane - rho, rho)[1]

    assert d_rgeom_drho == pytest.approx(params.shift, rel=1.0e-6)


def test_circular_miller_reduces_to_s_alpha_at_small_inverse_aspect_ratio(
    tmp_path: Path,
) -> None:
    """Unshaped, unshifted Miller at epsilon -> 0 is the s-alpha model at alpha = 0.

    With kappa = 1, delta = 0, no Shafranov shift and no pressure gradient, the
    Miller metric and drifts reduce at leading order in epsilon to the circular
    s-alpha forms gds2 = 1 + (s theta)^2, gds21 = -s^2 theta, gds22 = s^2 and
    cvdrift = gbdrift = (cos theta + s theta sin theta)/R (Miller et al., Phys.
    Plasmas 5, 973 (1998), Sec. III; Beer, Cowley and Hammett, Phys. Plasmas 2,
    2687 (1995)). At epsilon = 1e-3 what remains is the O(epsilon) correction and
    the derivative error of the theta grid (second order: 5.7e-3 at 48 points,
    3.6e-4 at 192), so 2.5e-3 at 192 points catches a sign, a factor of two (the
    eik file stores twice the drift) or a swapped coefficient.
    """

    eps, r0 = 1.0e-3, 3.0
    request = SimpleNamespace(
        **{**vars(_request()), "ntheta": 192, "rhoc": eps * r0, "R0": r0, "R_geo": r0}
    )
    miller = load_imported_geometry_netcdf(
        generate_miller_eik_internal(
            output_path=tmp_path / "miller.eiknc.nc", request=request
        )
    )
    assert miller.epsilon == pytest.approx(eps, rel=1e-6)
    s_alpha = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=eps, R0=r0)
    theta = miller.theta
    for coeffs in ("metric_coeffs", "drift_coeffs"):
        for got, want in zip(
            getattr(miller, coeffs)(theta), getattr(s_alpha, coeffs)(theta)
        ):
            got, want = np.asarray(got), np.asarray(want)
            assert np.max(np.abs(got - want)) <= 2.5e-3 * np.max(np.abs(want))


def test_generate_miller_eik_internal_writes_netcdf(tmp_path: Path) -> None:
    req = _request()
    out = generate_miller_eik_internal(
        output_path=tmp_path / "miller.eiknc.nc", request=req
    )
    assert out.exists()

    import netCDF4 as nc

    with nc.Dataset(out) as ds:
        assert "theta" in ds.variables
        assert "bmag" in ds.variables
        assert "aminor" in ds.variables
        assert ds.variables["theta"][:].size > 0
        assert float(ds.variables["q"].getValue()) == pytest.approx(1.4)
        assert float(ds.variables["shat"].getValue()) == pytest.approx(0.8)
        assert float(ds.variables["aminor"].getValue()) == pytest.approx(req.rhoc)

    loaded = load_imported_geometry_netcdf(out)
    assert loaded.epsilon == pytest.approx(req.rhoc / loaded.R0, rel=1e-6)


def test_generate_miller_eik_internal_publishes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer that dies mid-file must not leave a truncated cache entry."""

    def _partial(path, profiles):
        Path(path).write_bytes(b"CDF\x01partial")
        raise OSError("killed mid-write")

    monkeypatch.setattr(
        "gkx.geometry.imported_miller.write_miller_eik_netcdf", _partial
    )
    with pytest.raises(OSError):
        generate_miller_eik_internal(
            output_path=tmp_path / "miller.eiknc.nc", request=_request()
        )
    assert not (tmp_path / "miller.eiknc.nc").exists()


# Runtime Miller eik request and generation contracts.


from gkx.geometry.miller_eik import (
    build_miller_geometry_request,
    generate_runtime_miller_eik,
)


def _runtime_cfg(
    grid: GridConfig,
    method: str,
    geometry: GeometryConfig,
    *,
    tprim: float,
    fprim: float,
    linear: bool,
    contract: str,
) -> RuntimeConfig:
    return RuntimeConfig(
        grid=grid,
        time=TimeConfig(t_max=1.0, dt=0.1, method=method, fixed_dt=True),
        geometry=geometry,
        init=InitializationConfig(init_field="density", init_amp=1.0e-6),
        species=(
            RuntimeSpeciesConfig(
                name="ion", charge=1.0, mass=1.0, tprim=tprim, fprim=fprim
            ),
        ),
        physics=RuntimePhysicsConfig(
            linear=linear,
            nonlinear=not linear,
            adiabatic_electrons=True,
            tau_e=1.0,
            electrostatic=True,
            electromagnetic=False,
            beta=0.0,
            collisions=False,
        ),
        normalization=RuntimeNormalizationConfig(
            contract=contract, diagnostic_norm="rho_star"
        ),
    )


def _miller_runtime_cfg(
    tmp_path: Path, *, geometry_file: str | None = None
) -> RuntimeConfig:
    shape = dict(shift=0.0, akappa=1.0, akappri=0.0, tri=0.0, tripri=0.0)
    return _runtime_cfg(
        GridConfig(
            Nx=32,
            Ny=16,
            Nz=24,
            Lx=62.8,
            Ly=62.8,
            boundary="linked",
            y0=10.0,
            ntheta=24,
            nperiod=1,
        ),
        "rk3",
        GeometryConfig(
            model="miller",
            geometry_file=geometry_file,
            q=1.4,
            s_hat=0.8,
            rhoc=0.5,
            R0=2.77778,
            R_geo=2.77778,
            betaprim=0.0,
            **shape,
        ),
        tprim=2.49,
        fprim=0.8,
        linear=False,
        contract="cyclone",
    )


def test_build_miller_geometry_request_creates_expected_request(tmp_path: Path) -> None:
    cfg = _miller_runtime_cfg(tmp_path)
    request = build_miller_geometry_request(cfg)

    assert request.q == 1.4
    assert request.s_hat == 0.8
    assert request.rhoc == 0.5
    assert request.ntheta == 24
    assert request.nperiod == 1


def test_generate_runtime_miller_eik_reuses_existing_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_path = tmp_path / "cached.eiknc.nc"
    out_path.write_bytes(b"cached")
    cfg = _miller_runtime_cfg(tmp_path, geometry_file=str(out_path))
    mock_gen = MagicMock()
    monkeypatch.setattr(
        "gkx.geometry.miller_eik.generate_miller_eik_internal", mock_gen
    )

    out = generate_runtime_miller_eik(cfg)

    assert out == out_path.resolve()
    mock_gen.assert_not_called()


def test_concurrent_miller_eik_writers_leave_one_readable_file(tmp_path: Path) -> None:
    """Scan workers regenerate one eik file: threads share a lock, processes an atomic rename."""
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial

    from gkx.geometry.flux_tube import load_imported_geometry_netcdf
    from gkx.parallel import independent_map

    out = tmp_path / "shared.eiknc.nc"
    cfg = _miller_runtime_cfg(tmp_path)
    write = partial(generate_runtime_miller_eik, output_path=out, force=True)
    reference = load_imported_geometry_netcdf(write(cfg)).bmag_profile
    with ThreadPoolExecutor(4) as pool:
        assert set(pool.map(write, [cfg] * 8)) == {out.resolve()}
    assert (
        independent_map(write, [cfg] * 2, workers=2, executor="process")
        == [out.resolve()] * 2
    )
    np.testing.assert_array_equal(
        load_imported_geometry_netcdf(out).bmag_profile, reference
    )
    assert [p.name for p in tmp_path.iterdir()] == [out.name]


# ---- from test_vmec_eik.py ----


def _vmec_runtime_cfg(
    tmp_path: Path, *, geometry_file: str | None = None
) -> RuntimeConfig:
    vmec_path = tmp_path / "wout_test.nc"
    vmec_path.write_text("stub", encoding="utf-8")
    return _runtime_cfg(
        GridConfig(
            Nx=1,
            Ny=8,
            Nz=32,
            Lx=62.8,
            Ly=62.8,
            boundary="linked",
            y0=10.0,
            ntheta=32,
            nperiod=1,
        ),
        "rk4",
        GeometryConfig(
            model="vmec",
            vmec_file=str(vmec_path),
            geometry_file=geometry_file,
            torflux=0.64,
            npol=2.0,
            alpha=0.1,
        ),
        tprim=3.0,
        fprim=1.0,
        linear=True,
        contract="kinetic",
    )


def _write_minimal_eik_cache(path: Path, *, include_closed_flag: bool = True) -> None:
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("z", 1)
        for name in ("theta", "bmag", "gradpar", "zeta_plot"):
            ds.createVariable(name, "f8", ("z",))[:] = [1.0]
        ds.createVariable("aminor", "f8").assignValue(0.5)
        ds.createVariable("q", "f8").assignValue(1.4)
        ds.createVariable("shat", "f8").assignValue(0.8)
        if include_closed_flag:
            ds.createVariable("theta_closed_interval", "i4").assignValue(1)


def test_build_vmec_geometry_request_creates_expected_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _vmec_runtime_cfg(tmp_path)
    request = build_vmec_geometry_request(cfg)

    assert request.vmec_file == str(Path(cfg.geometry.vmec_file).resolve())
    assert request.torflux == 0.64
    assert request.npol == 2.0
    assert request.ntheta == 32
    assert request.alpha == 0.1
    assert request.y0 == pytest.approx(10.0)
    assert request.z == (1.0, -1.0)  # Ion + adiabatic electron

    # npol defaults to the 2 nperiod - 1 poloidal turns of the GX deck; a relative
    # wout path resolves against the working directory.
    monkeypatch.chdir(tmp_path)
    cfg = replace(cfg, geometry=replace(cfg.geometry, npol=None, vmec_file="w.nc"))
    cfg = replace(cfg, grid=replace(cfg.grid, nperiod=2))
    request = build_vmec_geometry_request(cfg)
    assert (request.npol, request.vmec_file) == (3.0, str(tmp_path / "w.nc"))

    for change, match in (
        (dict(geometry=replace(cfg.geometry, model="miller")), "model must be 'vmec'"),
        (dict(geometry=replace(cfg.geometry, vmec_file=None)), "vmec_file must be set"),
        (dict(geometry=replace(cfg.geometry, torflux=None)), "torflux must be set"),
        (dict(species=()), "at least one species"),
        (dict(grid=replace(cfg.grid, ntheta=1)), "ntheta >= 2"),
    ):
        with pytest.raises(ValueError, match=match):
            build_vmec_geometry_request(replace(cfg, **change))


@pytest.mark.integration
def test_vmec_roundtrip_gate_is_deterministic(tmp_path: Path) -> None:
    vmec_file = os.environ.get("GKX_VMEC_FILE", "").strip()
    if not vmec_file:
        pytest.skip("Set GKX_VMEC_FILE to enable VMEC roundtrip parity gate.")

    cfg = _vmec_runtime_cfg(tmp_path)
    cfg = replace(
        cfg,
        grid=replace(cfg.grid, Nz=64, ntheta=64),
        geometry=replace(
            cfg.geometry,
            vmec_file=vmec_file,
            geometry_file=None,
            npol=1.0,
            alpha=0.0,
        ),
    )

    out1 = tmp_path / "geom1.eik.nc"
    out2 = tmp_path / "geom2.eik.nc"
    generate_runtime_vmec_eik(cfg, output_path=out1, force=True)
    generate_runtime_vmec_eik(cfg, output_path=out2, force=True)

    g1 = load_imported_geometry_netcdf(out1)
    g2 = load_imported_geometry_netcdf(out2)

    # This is a determinism gate, not a physics gate: any drift here will break
    # VMEC-backed parity workflows in hard-to-debug ways.
    for name in (
        "theta",
        "bmag_profile",
        "gds2_profile",
        "gds21_profile",
        "gds22_profile",
        "cv_profile",
        "gb_profile",
        "jacobian_profile",
        "grho_profile",
    ):
        a = np.asarray(getattr(g1, name))
        b = np.asarray(getattr(g2, name))
        np.testing.assert_allclose(a, b, rtol=0.0, atol=0.0)


def test_build_vmec_geometry_request_infers_npol_from_nperiod(tmp_path: Path) -> None:
    cfg = _vmec_runtime_cfg(tmp_path)
    cfg = replace(
        cfg,
        grid=replace(cfg.grid, nperiod=3),
        geometry=replace(cfg.geometry, npol=None),
    )

    request = build_vmec_geometry_request(cfg)

    assert request.npol == pytest.approx(5.0)


def _patch_default_vmec_cache(monkeypatch, expected_out, *, backend, mock_gen):
    patch_attrs(
        monkeypatch,
        "gkx.geometry.vmec_eik",
        default_vmec_eik_output_path=lambda _request: expected_out,
        internal_vmec_backend_available=lambda: backend,
        generate_vmec_eik_internal=mock_gen,
    )


@pytest.mark.parametrize("cache_state", ["valid", "invalid", "missing"])
def test_generate_runtime_vmec_eik_default_cache_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache_state: str
) -> None:
    """A valid default cache is reused without a backend; others regenerate there."""
    cfg = _vmec_runtime_cfg(tmp_path, geometry_file=None)
    expected_out = tmp_path / "cached.eik.nc"
    if cache_state == "valid":
        _write_minimal_eik_cache(expected_out)
        mock_gen = MagicMock(
            side_effect=AssertionError("cached VMEC geometry should be reused")
        )
    else:
        if cache_state == "invalid":
            expected_out.write_text("partial-not-netcdf", encoding="utf-8")
        mock_gen = MagicMock(return_value=expected_out.resolve())
    _patch_default_vmec_cache(
        monkeypatch, expected_out, backend=cache_state != "valid", mock_gen=mock_gen
    )

    out = generate_runtime_vmec_eik(cfg)

    assert out == expected_out.resolve()
    assert mock_gen.called is (cache_state != "valid")
    if cache_state == "missing":
        _, kwargs = mock_gen.call_args
        assert Path(kwargs["output_path"]) == expected_out


def test_vmec_geometry_netcdf_access_from_threads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HDF5 is not thread-safe: thread scan workers on a VMEC deck share NETCDF_LOCK."""
    from concurrent.futures import ThreadPoolExecutor

    from gkx.workflows.runtime.wout import _wout_nfp, is_wout_file

    def write(*, output_path, request):  # stands in for the eik writer
        _write_minimal_eik_cache(Path(output_path))
        return Path(output_path)

    cfg = _vmec_runtime_cfg(tmp_path, geometry_file=None)
    cached = tmp_path / "cached.eik.nc"
    _write_minimal_eik_cache(cached)
    _patch_default_vmec_cache(monkeypatch, cached, backend=True, mock_gen=write)

    def worker(k: int) -> bool:
        out = tmp_path / f"own{k % 8}.eik.nc"
        assert generate_runtime_vmec_eik(cfg) == cached.resolve()  # cache read
        assert generate_runtime_vmec_eik(cfg, output_path=out, force=True) == out
        return is_wout_file(out) or _wout_nfp(out) is not None

    with ThreadPoolExecutor(8) as pool:
        assert not any(pool.map(worker, range(400)))


@pytest.mark.parametrize(
    ("backend", "expected_message"),
    [("mystery", "Unknown geometry backend")],
)
def test_generate_runtime_vmec_eik_rejects_invalid_backends(
    tmp_path: Path, backend: str, expected_message: str
) -> None:
    cfg = _vmec_runtime_cfg(tmp_path)
    cfg = replace(cfg, geometry=replace(cfg.geometry, geometry_backend=backend))

    with pytest.raises(ValueError, match=expected_message):
        generate_runtime_vmec_eik(cfg)


def test_generate_runtime_vmec_eik_requires_internal_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _vmec_runtime_cfg(tmp_path)
    monkeypatch.setattr(
        "gkx.geometry.vmec_eik.internal_vmec_backend_available", lambda: False
    )

    with pytest.raises(
        RuntimeError, match="Internal VMEC geometry backend dependencies are missing"
    ):
        generate_runtime_vmec_eik(cfg)


# ---- from test_vmec_state_controls_coverage.py ----
# Unit contracts for the vmex state-control helpers in ``vmec_state_controls``.
#
# These exercise the pure coefficient accessor / replacement / index-resolution
# controls that drive the differentiable VMEC-Boozer sensitivity gates.  Every
# case uses synthetic ``SpectralState``-like frozen dataclasses and small arrays
# so no real equilibrium solve is required; numeric expectations, resolved index


# ---------------------------------------------------------------------------
# Synthetic-input factories
# ---------------------------------------------------------------------------
class _ClosableDataset:
    """netCDF-like handle that records exactly one ``close()``."""

    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True


_SQUARE_LAYOUT_MESSAGE = (
    "rmnc0 has unexpected shape (50, 50); one dimension must equal ns=50"
)


# ---------------------------------------------------------------------------
# _new_boozer_object_with_auto_fallback: classic-reader fallback policy
# ---------------------------------------------------------------------------
def test_auto_fallback_closes_dataset_when_classic_reader_also_fails(monkeypatch):
    """A square-layout failure tries the classic reader, then re-raises + closes."""

    monkeypatch.delenv("GKX_BOOZ_BACKEND", raising=False)
    calls = {"new_booz": 0, "import_preferred": "<unset>"}

    def _always_square(_backend: object, _path: object) -> object:
        calls["new_booz"] += 1
        raise ValueError(_SQUARE_LAYOUT_MESSAGE)

    def _fake_import(preferred: str | None = None) -> object:
        calls["import_preferred"] = preferred
        return SimpleNamespace(name="classic-booz")

    monkeypatch.setattr(controls, "_new_booz_object", _always_square)
    monkeypatch.setattr(controls, "_import_booz_backend", _fake_import)

    nc_obj = _ClosableDataset()
    with pytest.raises(ValueError, match="rmnc0 has unexpected shape"):
        controls._new_boozer_object_with_auto_fallback(
            SimpleNamespace(name="jax-booz"), Path("square.nc"), nc_obj
        )

    # Primary attempt + classic fallback attempt both ran; the classic reader
    # was requested explicitly, and the dataset handle is closed on failure.
    assert calls["new_booz"] == 2
    assert calls["import_preferred"] == "booz_xform"
    assert nc_obj.closed is True


# ---------------------------------------------------------------------------
# _load_vmec_state_context: solved-case wiring + 2-D validation
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _resolve_vmec_state_indices (default resolution, clamps, validation)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _perturb_vmec_state (two-control perturbation + immutability)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# _length_two_params (default fill + length-2 validation)
# ---------------------------------------------------------------------------


# ---- from test_imported_vmec_geometry.py ----


@pytest.mark.parametrize(
    ("torflux", "expected"), [(None, 1.5), (0.0, 0.0), (0.25, 1.0)]
)
def test_vmec_profiles_minor_radius(torflux: float | None, expected: float) -> None:
    geo = SimpleNamespace(
        L_reference=2.0,
        dpsidrho=1.0,
        iota_input=0.5,
        s_hat_input=0.1,
        nfp=2,
        alpha=0.0,
        zeta_center=0.0,
        mboz=4,
        nboz=4,
    )
    line_R = np.array([5.0, 6.5, 3.5, 4.0])
    profiles = vmec_backend._vmec_profiles_from_equal_arc(
        geo, {}, line_R, torflux=torflux
    )

    assert profiles["Rmaj"] == pytest.approx(5.0)
    assert profiles["aminor"] == pytest.approx(expected)


def test_vmec_struct_accepts_named_fields_and_remains_mutable() -> None:
    geom = _Struct(theta=np.array([0.0]), nfp=5)

    np.testing.assert_allclose(geom.theta, [0.0])
    assert geom.nfp == 5

    geom.iota = 0.41
    assert geom.iota == pytest.approx(0.41)

    with pytest.raises(AttributeError, match="missing"):
        _ = geom.missing


def test_booz_search_paths_include_env_and_src(monkeypatch, tmp_path: Path) -> None:
    checkout = tmp_path / "booz_xform_jax"
    (checkout / "src").mkdir(parents=True)
    monkeypatch.setenv("GKX_BOOZ_XFORM_JAX_PATH", str(checkout))
    paths = _booz_xform_jax_search_paths()
    assert checkout.resolve() in paths
    assert (checkout / "src").resolve() in paths


def test_import_module_with_search_paths_loads_temp_module(tmp_path: Path) -> None:
    pkg = tmp_path / "mods"
    pkg.mkdir()
    (pkg / "demo_mod.py").write_text("VALUE = 7\n", encoding="utf-8")
    sys.modules.pop("demo_mod", None)
    mod = _import_module_with_search_paths("demo_mod", [pkg])
    assert mod.VALUE == 7
    sys.modules.pop("demo_mod", None)


def test_import_module_with_search_paths_raises_on_missing(tmp_path: Path) -> None:
    with pytest.raises(ImportError):
        _import_module_with_search_paths("missing_demo_mod", [tmp_path / "missing"])


def test_import_booz_backend_falls_back_to_booz_xform(monkeypatch) -> None:
    patch_attrs(
        monkeypatch,
        "gkx.geometry.backend_discovery",
        _booz_xform_jax_search_paths=lambda: [],
        _import_module_with_search_paths=lambda *_args, **_kwargs: (
            _ for _ in ()
        ).throw(ImportError("jax backend missing")),
    )

    marker = SimpleNamespace(name="fallback", Booz_xform=object)

    def _import_module(name: str):
        if name == "booz_xform":
            return marker
        raise ImportError(name)

    monkeypatch.setattr(
        "gkx.geometry.backend_discovery.importlib.import_module",
        _import_module,
    )
    assert _import_booz_backend() is marker


def test_square_layout_failure_matcher_is_specific() -> None:
    assert _booz_read_wout_square_layout_failure(
        ValueError(
            "rmnc0 has unexpected shape (50, 50); one dimension must equal ns=50"
        )
    )
    assert not _booz_read_wout_square_layout_failure(
        ValueError("rmnc0 has unexpected shape (50, 49)")
    )
    assert not _booz_read_wout_square_layout_failure(
        RuntimeError(
            "rmnc0 has unexpected shape (50, 50); one dimension must equal ns=50"
        )
    )


@pytest.mark.parametrize(
    ("override", "chosen", "other"),
    [
        ("fortran", "_import_booz_xform_backend", "_import_booz_xform_jax_backend"),
        ("jax", "_import_booz_xform_jax_backend", "_import_booz_xform_backend"),
    ],
)
def test_import_booz_backend_honors_override(monkeypatch, override, chosen, other):
    marker = SimpleNamespace(name=f"forced-{override}", Booz_xform=object)
    monkeypatch.setenv("GKX_BOOZ_BACKEND", override)

    def _forbidden():
        raise AssertionError(f"{other} should not be imported")

    patch_attrs(
        monkeypatch,
        "gkx.geometry.backend_discovery",
        **{chosen: lambda: marker, other: _forbidden},
    )

    assert _import_booz_backend() is marker


def test_import_booz_backend_rejects_unknown_override(monkeypatch) -> None:
    monkeypatch.setenv("GKX_BOOZ_BACKEND", "unexpected-backend")

    with pytest.raises(ValueError, match="GKX_BOOZ_BACKEND"):
        _import_booz_backend()


def test_import_booz_backend_reports_missing_backends(monkeypatch) -> None:
    monkeypatch.delenv("GKX_BOOZ_BACKEND", raising=False)
    patch_attrs(
        monkeypatch,
        "gkx.geometry.backend_discovery",
        _import_booz_xform_jax_backend=lambda: (_ for _ in ()).throw(
            ImportError("jax missing")
        ),
        _import_booz_xform_backend=lambda: (_ for _ in ()).throw(
            ImportError("booz missing")
        ),
    )

    with pytest.raises(
        ImportError, match="booz_xform_jax/booz_xform backend unavailable"
    ):
        _import_booz_backend()


def test_internal_vmec_backend_available_uses_backend_probe(monkeypatch) -> None:
    monkeypatch.setattr(
        "gkx.geometry.backend_discovery._import_booz_backend",
        lambda: object(),
    )
    assert internal_vmec_backend_available() is True
    monkeypatch.setattr(
        "gkx.geometry.backend_discovery._import_booz_backend",
        lambda: (_ for _ in ()).throw(ImportError("missing")),
    )
    assert internal_vmec_backend_available() is False


def test_dermv() -> None:
    out = dermv(np.array([0.0, 1.0, 4.0, 9.0]), np.array([0.0, 1.0, 2.0, 3.0]))
    np.testing.assert_allclose(out[1:-1], [2.0, 4.0], atol=1.0e-6)

    with pytest.raises(ValueError):
        dermv(np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        dermv(np.ones(2), np.ones(3))


def _cut(theta, geo, **kwargs):
    options = dict(
        ntheta=11,
        npol_min=None,
        which_crossing=0,
        y0=1.0,
        x0=1.0,
        jtwist_in=None,
    )
    return _apply_flux_tube_cut(theta, geo, **(options | kwargs))


def test_apply_flux_tube_cut_none_and_unknown() -> None:
    theta = np.linspace(-np.pi, np.pi, 7)
    geo = _mock_geo_for_cut(theta, gbdrift0=np.linspace(1.0, 2.0, theta.size))
    geo.gds22 = (np.linspace(1.0, 2.0, theta.size) + 2.0)[None, None, :]
    geo.s_hat_input = 0.8

    theta_cut, arrays = _cut(theta, geo, ntheta=theta.size, flux_tube_cut="none")
    np.testing.assert_allclose(theta_cut, theta)
    assert arrays["grad_x"].shape == (3, theta.size)
    assert arrays["b_vec"].shape == (3, theta.size)

    with pytest.raises(ValueError):
        _cut(theta, geo, ntheta=theta.size, flux_tube_cut="bad")


def _rows(n: int, *values: float) -> np.ndarray:
    return np.vstack([np.full(n, value) for value in values])


def test_equal_arc_remap_returns_constant_gradpar() -> None:
    theta = np.linspace(-np.pi, np.pi, 7)
    arrays = {
        "theta_PEST": theta.copy(),
        "bmag": np.linspace(1.0, 2.0, theta.size),
        "gradpar": np.full(theta.size, 2.0),
        "cvdrift": np.linspace(0.0, 1.0, theta.size),
        "gbdrift": np.linspace(1.0, 0.0, theta.size),
        "cvdrift0": np.linspace(0.5, 1.5, theta.size),
        "gbdrift0": np.linspace(1.5, 0.5, theta.size),
        "gds2": np.linspace(2.0, 3.0, theta.size),
        "gds21": np.linspace(-0.5, 0.5, theta.size),
        "gds22": np.linspace(3.0, 4.0, theta.size),
        "grho": np.linspace(0.8, 1.2, theta.size),
        "Rplot": np.linspace(5.0, 6.0, theta.size),
        "Zplot": np.linspace(-1.0, 1.0, theta.size),
        "zeta_plot": np.linspace(0.0, 1.0, theta.size),
        "grad_x": _rows(theta.size, 1.0, 2.0, 3.0),
        "grad_y": _rows(theta.size, 4.0, 5.0, 6.0),
    }

    gradpar_eqarc, out = _equal_arc_remap(theta, arrays, ntheta=9)
    assert np.isfinite(gradpar_eqarc)
    np.testing.assert_allclose(out["gradpar"], np.full(9, gradpar_eqarc))
    assert out["theta"].shape == (9,)
    assert out["grad_x"].shape == (3, 9)
    assert out["b_vec"].shape == (3, 9)
    assert np.isfinite(out["scale"])


def _mock_geo_for_cut(
    theta: np.ndarray,
    *,
    gds21: np.ndarray | None = None,
    gbdrift0: np.ndarray | None = None,
) -> SimpleNamespace:
    base = np.linspace(1.0, 2.0, theta.size)
    theta_scale = max(float(np.max(np.abs(theta))), 1.0)
    even = 1.0 + 0.25 * (theta / theta_scale) ** 2
    gds21_arr = gds21 if gds21 is not None else np.linspace(-1.0, 1.0, theta.size)
    gbdrift0_arr = (
        gbdrift0 if gbdrift0 is not None else np.linspace(-1.0, 1.0, theta.size)
    )
    return SimpleNamespace(
        bmag=even[None, None, :],
        gradpar_theta_b=np.abs(base)[None, None, :],
        cvdrift=base[None, None, :],
        gbdrift=base[None, None, :],
        cvdrift0=base[None, None, :],
        gbdrift0=gbdrift0_arr[None, None, :],
        gds2=(even + 1.0)[None, None, :],
        gds21=gds21_arr[None, None, :],
        gds22=np.ones(theta.size)[None, None, :],
        grho=base[None, None, :],
        R_b=(base + 3.0)[None, None, :],
        Z_b=(base - 1.0)[None, None, :],
        phi_cyl=base[None, None, :],
        grad_x=np.stack([base, base + 1.0, base + 2.0])[:, None, None, :],
        grad_y=np.stack([base + 3.0, base + 4.0, base + 5.0])[:, None, None, :],
        s_hat_input=0.5,
    )


class _ScalarWithData:
    def __init__(self, value: float | int) -> None:
        self.data = np.array(value)


class _FakeVar:
    def __init__(self, data: object, *, with_data: bool = False) -> None:
        self._data = np.asarray(data)
        self._with_data = with_data

    def __getitem__(self, item: object) -> object:
        if self._data.ndim == 0:
            out = self._data
        else:
            out = self._data[item]
        if self._with_data:
            return _ScalarWithData(out)
        return out


class _FakeNCScalarVar:
    def __init__(self, value: float | int) -> None:
        self.value = value

    def __getitem__(self, _item: object) -> np.ndarray:
        return np.array(self.value)


class _FakeNCDataset:
    def __init__(self, mpol: int = 2, ntor: int = 1) -> None:
        self.variables = {
            "mpol": _FakeNCScalarVar(mpol),
            "ntor": _FakeNCScalarVar(ntor),
        }
        self.closed = False

    def close(self) -> None:
        self.closed = True


class _FakeBoozXform:
    def __init__(self) -> None:
        self.verbose = 0
        self.mboz: int | None = None
        self.nboz: int | None = None
        self.read_path: str | None = None
        self.ran = False

    def read_wout(self, path: str) -> None:
        self.read_path = path

    def run(self) -> None:
        self.ran = True


class _SquareLayoutFailingBoozXform(_FakeBoozXform):
    def read_wout(self, path: str) -> None:
        self.read_path = path
        raise ValueError(
            "rmnc0 has unexpected shape (50, 50); one dimension must equal ns=50"
        )


def _const_callable(value: float):
    def _inner(s: object, _value: float = value) -> np.ndarray:
        return np.full_like(np.asarray(s, dtype=float), _value, dtype=float)

    return _inner


def _fake_vmec_spline_struct() -> SimpleNamespace:
    return SimpleNamespace(
        d_pressure_d_s=_const_callable(0.2),
        iota=_const_callable(0.8),
        d_iota_d_s=_const_callable(0.1),
        Gfun=_const_callable(1.5),
        Ifun=_const_callable(0.3),
        phiedge=-2.0 * np.pi,
        Aminor_p=1.2,
        nfp=5,
        raxis_cc=np.array([3.0]),
        xm_b=np.array([0.0, 1.0]),
        xn_b=np.array([0.0, 0.0]),
        mnbooz=2,
        mboz=4,
        nboz=2,
        rmnc_b=[_const_callable(4.0), _const_callable(0.2)],
        zmns_b=[_const_callable(0.0), _const_callable(0.1)],
        numns_b=[_const_callable(0.0), _const_callable(0.05)],
        d_rmnc_b_d_s=[_const_callable(0.0), _const_callable(0.0)],
        d_zmns_b_d_s=[_const_callable(0.0), _const_callable(0.0)],
        d_numns_b_d_s=[_const_callable(0.0), _const_callable(0.0)],
        gmnc_b=[_const_callable(1.0), _const_callable(0.0)],
        bmnc_b=[_const_callable(1.3), _const_callable(0.1)],
        d_bmnc_b_d_s=[_const_callable(0.0), _const_callable(0.0)],
    )


@pytest.mark.parametrize(
    ("flux_tube_cut", "geo", "expected_cut", "jtwist_in"),
    [
        (
            "gds21",
            _mock_geo_for_cut(
                np.linspace(-2.0, 2.0, 9), gds21=np.linspace(-2.0, 2.0, 9) - 0.5
            ),
            0.5,
            None,
        ),
        (
            "gbdrift0",
            _mock_geo_for_cut(
                np.linspace(-2.0, 2.0, 9), gbdrift0=np.linspace(-2.0, 2.0, 9) - 0.75
            ),
            0.75,
            None,
        ),
        (
            "aspect",
            _mock_geo_for_cut(
                np.linspace(-2.0, 2.0, 9), gds21=np.linspace(-2.0, 2.0, 9)
            ),
            1.0,
            1,
        ),
    ],
)
def test_apply_flux_tube_cut_branch_specific_roots(
    flux_tube_cut: str,
    geo: SimpleNamespace,
    expected_cut: float,
    jtwist_in: int | None,
) -> None:
    theta = np.linspace(-2.0, 2.0, 9)
    theta_cut, arrays = _cut(
        theta, geo, flux_tube_cut=flux_tube_cut, jtwist_in=jtwist_in
    )

    assert theta_cut[0] == pytest.approx(-expected_cut, abs=1.0e-6)
    assert theta_cut[-1] == pytest.approx(expected_cut, abs=1.0e-6)
    assert arrays["theta"].shape == (11,)
    assert arrays["grad_x"].shape == (3, 11)


@pytest.mark.parametrize(
    ("offset", "which_crossing", "match"),
    [(None, 0, "No positive gds21 flux-tube crossing"), (0.5, 2, "which_crossing=2")],
)
def test_apply_flux_tube_cut_reports_bad_crossings(offset, which_crossing, match):
    theta = np.linspace(-2.0, 2.0, 9)
    gds21 = np.ones_like(theta) if offset is None else theta - offset
    geo = _mock_geo_for_cut(theta, gds21=gds21)

    with pytest.raises(ValueError, match=match):
        _cut(theta, geo, flux_tube_cut="gds21", which_crossing=which_crossing)


def test_vmec_fieldline_boozer_mode_sum_preserves_surface_axis() -> None:
    coeff = np.array([[1.0, 2.0], [3.0, 4.0]])
    basis = np.arange(2 * 2 * 3 * 4, dtype=float).reshape(2, 2, 3, 4)

    out = vmec_fieldline_numerics._boozer_mode_sum(coeff, basis)

    assert out.shape == (2, 3, 4)
    np.testing.assert_allclose(
        out[0], coeff[0, 0] * basis[0, 0] + coeff[0, 1] * basis[1, 0]
    )
    np.testing.assert_allclose(
        out[1], coeff[1, 0] * basis[0, 1] + coeff[1, 1] * basis[1, 1]
    )


def test_vmec_fieldline_boozer_trig_basis_preserves_mode_axis() -> None:
    xm = np.array([0.0, 1.0, 2.0])
    xn = np.array([0.0, -1.0, 3.0])
    angle = np.linspace(0.0, 0.5, 3 * 2 * 4).reshape(3, 2, 4)

    cosangle, sinangle, mcos, msin, ncos, nsin = (
        vmec_fieldline_numerics._boozer_trig_basis(xm, xn, angle)
    )

    assert cosangle.shape == angle.shape
    assert sinangle.shape == angle.shape
    np.testing.assert_allclose(cosangle, np.cos(angle))
    np.testing.assert_allclose(sinangle, np.sin(angle))
    np.testing.assert_allclose(mcos[2], 2.0 * np.cos(angle[2]))
    np.testing.assert_allclose(msin[1], np.sin(angle[1]))
    np.testing.assert_allclose(ncos[1], -np.cos(angle[1]))
    np.testing.assert_allclose(nsin[2], 3.0 * np.sin(angle[2]))


def test_vmec_fieldline_helper_surface_average_and_centered_integral() -> None:
    theta_grid = np.linspace(-np.pi, np.pi, 21)
    phi_grid = np.linspace(-np.pi, np.pi, 19)
    constant = np.full((phi_grid.size, theta_grid.size), 2.5)

    assert vmec_derivatives._surface_average_2d(
        constant, theta_grid, phi_grid
    ) == pytest.approx(2.5)

    theta = np.linspace(-np.pi, np.pi, 17)
    fieldline = theta[None, None, :]
    centered = vmec_derivatives._centered_fieldline_integral(
        np.ones_like(fieldline), fieldline, theta
    )
    np.testing.assert_allclose(centered[0, 0], theta, atol=1.0e-12)


def test_vmec_fieldline_helper_flux_surface_hngc_averages() -> None:
    d1, d2 = vmec_derivatives._flux_surface_hngc_averages(
        xm_b=np.array([0.0, 1.0]),
        xn_b=np.array([0.0, 0.0]),
        flipit=False,
        lambmnc_b=np.array([[0.0, 0.0]]),
        rmnc_b=np.array([[3.0, 0.4]]),
        zmns_b=np.array([[0.0, 0.4]]),
        numns_b=np.array([[0.0, 0.0]]),
        gmnc_b=np.array([[1.0, 0.0]]),
        res_theta=31,
        res_phi=29,
    )

    assert np.isfinite(d1)
    assert d1 > 0.0
    assert d2 == pytest.approx(0.0, abs=1.0e-14)


_FIELDLINE_KW = dict(
    s_val=0.5,
    betaprim=0.01,
    alpha=0.2,
    include_shear_variation=False,
    include_pressure_variation=False,
    theta1d=np.linspace(-np.pi, np.pi, 9),
    isaxisym=True,
    iota_input=0.9,
    s_hat_input=0.0,
    res_theta=21,
    res_phi=21,
)


def _fake_netcdf_module(monkeypatch, fake_nc) -> None:
    monkeypatch.setitem(
        sys.modules, "netCDF4", SimpleNamespace(Dataset=lambda *a, **k: fake_nc)
    )


def test_vmec_fieldlines_falls_back_for_square_vmex_wout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_nc = _FakeNCDataset(mpol=3, ntor=2)
    jax_backend = SimpleNamespace(Booz_xform=_SquareLayoutFailingBoozXform)
    fortran_backend = SimpleNamespace(Booz_xform=_FakeBoozXform)
    calls: dict[str, object] = {}

    def _fake_import_backend(preferred: str | None = None) -> object:
        if preferred == "booz_xform":
            return fortran_backend
        return jax_backend

    def _fake_splines(_nc: object, booz_obj: object) -> SimpleNamespace:
        calls["booz_obj"] = booz_obj
        return _fake_vmec_spline_struct()

    monkeypatch.delenv("GKX_BOOZ_BACKEND", raising=False)
    _fake_netcdf_module(monkeypatch, fake_nc)
    monkeypatch.setattr(
        "gkx.geometry.vmec_state_controls._import_booz_backend",
        _fake_import_backend,
    )
    monkeypatch.setattr("gkx.geometry.vmec_state_controls._vmec_splines", _fake_splines)

    out = _vmec_fieldlines(vmec_fname="square-vmec-jax.nc", **_FIELDLINE_KW)

    assert fake_nc.closed is True
    assert isinstance(calls["booz_obj"], _FakeBoozXform)
    assert not isinstance(calls["booz_obj"], _SquareLayoutFailingBoozXform)
    assert out.iota_input == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("asked", "used"),
    [({}, (6, 4)), ({"mboz": 40}, (40, 4)), ({"mboz": 9, "nboz": 0}, (9, 0))],
)
def test_boozer_modes_reach_the_transform(monkeypatch, asked, used) -> None:
    """Each mode number is taken on its own; unset, it is twice the wout's."""

    from gkx.geometry.vmec_state_controls import _load_vmec_boozer_splines

    _fake_netcdf_module(monkeypatch, _FakeNCDataset(mpol=3, ntor=2))
    patch_attrs(
        monkeypatch,
        "gkx.geometry.vmec_state_controls",
        _import_booz_backend=lambda: SimpleNamespace(Booz_xform=_FakeBoozXform),
        _vmec_splines=lambda _nc, booz: booz,
    )
    _nc, booz = _load_vmec_boozer_splines("wout.nc", **asked)
    assert booz.ran and (booz.mboz, booz.nboz) == used


def test_boozer_modes_of_a_run_are_recorded(tmp_path, monkeypatch) -> None:
    """The numbers used are in the tube and in the run's Inputs group.

    The default written out gives the default tube bit for bit, and another
    number gives another tube from its own cached file.
    """

    import netCDF4
    from gkx.artifacts.nonlinear_netcdf import _write_input_parameters_group
    from gkx.workflows.runtime.startup import build_runtime_geometry
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    root = Path(__file__).parents[3]
    cfg, _ = load_runtime_from_toml(
        root / "examples/02_linear_stellarator/case_gvec.toml"
    )

    def tube(**modes):
        return build_runtime_geometry(
            replace(cfg, geometry=replace(cfg.geometry, **modes))
        )

    default = tube()
    m, n = default.boozer_modes
    same, fewer = tube(mboz=m, nboz=n), tube(mboz=m - 4)
    assert same.boozer_modes == (m, n) and fewer.boozer_modes == (m - 4, n)
    np.testing.assert_array_equal(same.gds22_profile, default.gds22_profile)
    assert np.any(np.asarray(fewer.gds22_profile) != np.asarray(default.gds22_profile))
    assert len(list(tmp_path.rglob("*.eik.nc"))) == 3
    with netCDF4.Dataset(tmp_path / "out.nc", "w") as out:
        _write_input_parameters_group(out.createGroup("Inputs"), cfg, fewer)
        inputs = out["Inputs"]
        assert (int(inputs["mboz"][...]), int(inputs["nboz"][...])) == (m - 4, n)


@pytest.mark.parametrize("modes", [{"mboz": 0}, {"nboz": -1}, {"mboz": 24.5}])
def test_boozer_modes_must_be_whole_numbers(modes) -> None:
    with pytest.raises(ValueError, match=f"geometry.{next(iter(modes))} must be"):
        GeometryConfig(**modes)


def test_vmec_fieldlines_does_not_fallback_when_booz_backend_is_forced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_nc = _FakeNCDataset(mpol=3, ntor=2)
    jax_backend = SimpleNamespace(Booz_xform=_SquareLayoutFailingBoozXform)

    def _fake_import_backend(preferred: str | None = None) -> object:
        assert preferred is None
        return jax_backend

    monkeypatch.setenv("GKX_BOOZ_BACKEND", "jax")
    _fake_netcdf_module(monkeypatch, fake_nc)
    monkeypatch.setattr(
        "gkx.geometry.vmec_state_controls._import_booz_backend",
        _fake_import_backend,
    )

    with pytest.raises(ValueError, match="rmnc0 has unexpected shape"):
        _vmec_fieldlines(vmec_fname="square-vmec-jax.nc", **_FIELDLINE_KW)
    assert fake_nc.closed is True


def test_vmec_fieldlines_rejects_degenerate_reference_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_nc = _FakeNCDataset(mpol=3, ntor=2)
    fake_backend = SimpleNamespace(Booz_xform=_FakeBoozXform)
    bad_vs = _fake_vmec_spline_struct()
    bad_vs.Aminor_p = 0.0

    _fake_netcdf_module(monkeypatch, fake_nc)
    patch_attrs(
        monkeypatch,
        "gkx.geometry.vmec_state_controls",
        _import_booz_backend=lambda: fake_backend,
        _vmec_splines=lambda _nc, _booz: bad_vs,
    )

    with pytest.raises(ValueError, match="Aminor_p"):
        _vmec_fieldlines(vmec_fname="dummy.nc", **_FIELDLINE_KW)
    assert fake_nc.closed is True


# ---- from test_geometry_physics_contracts.py ----
# Physics gate: geometry contracts that silently corrupt results when broken.
#
# Both properties gated here were wrong in ways that produce plausible-looking
# numbers rather than errors, which is why they are worth a dedicated gate.


def test_s_alpha_retains_field_strength_variation() -> None:
    """s-alpha must keep ``B(theta)``, which is what makes particles trap.

    Trapping supplies the neoclassical polarization behind the
    Rosenbluth-Hinton residual, so a uniform ``|B|`` would silently remove that
    physics while every other term kept working.
    """

    theta = jnp.linspace(-np.pi, np.pi, 33)
    for epsilon in (0.1, 0.18):
        geometry = SAlphaGeometry.from_config(
            GeometryConfig(q=1.4, s_hat=0.8, epsilon=epsilon, R0=2.78)
        )
        bmag = np.asarray(geometry.bmag(theta))
        # The claim is physical -- B = B0 / (1 + eps cos theta) keeps its
        # variation -- so the tolerance has to be the arithmetic's, not a
        # constant. A flat 1e-9 is below float32 resolution: this ran green
        # under x64 and failed by 5.96e-8 at default precision, which is 2**-24,
        # exactly one float32 epsilon. That is the format, not the geometry, and
        # loosening the gate for everyone to accommodate it would hide a real
        # float64 regression. Scale with the dtype actually in use instead.
        tolerance = max(1.0e-9, 8.0 * float(np.finfo(bmag.dtype).eps))
        assert abs(bmag.min() - 1.0 / (1.0 + epsilon)) < tolerance
        assert abs(bmag.max() - 1.0 / (1.0 - epsilon)) < tolerance
        assert np.abs(np.asarray(geometry.bgrad(theta))).max() > 0.0


def _random_state(generator, grid) -> jnp.ndarray:
    shape = (1, 4, 4, grid.ky.size, grid.kx.size, grid.z.size)
    real, imag = (generator.normal(size=shape) * 1.0e-3 for _ in range(2))
    return jnp.asarray(real + 1j * imag)


_UNIT_SPECIES = dict.fromkeys(
    ("charge", "density", "temp", "mass", "tz", "vth"), jnp.asarray([1.0])
)


def test_electromagnetic_zonal_solve_is_continuous_in_beta() -> None:
    """The field solve must not jump when beta becomes infinitesimally finite.

    The adiabatic species responds to ``phi - <phi>``, so quasineutrality
    carries a ``tau_e<phi>`` source at ``ky = 0``. The electrostatic branch
    solves for it exactly; the electromagnetic branch used to rebuild ``phi``
    from ``nbar`` alone and drop it, which over-screened the zonal potential by
    a factor of 7.3 and made the solve discontinuous as ``beta -> 0``.

    Continuity in ``beta`` is the sharp statement: no physical quantity may
    jump between ``beta = 0`` and ``beta = 1e-12``.
    """

    from gkx.terms.fields import solve_fields

    grid = build_spectral_grid(GridConfig(Nx=5, Ny=2, Nz=16, Lx=40.0, Ly=40.0))
    geometry = SAlphaGeometry.from_config(
        GeometryConfig(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.78)
    )
    generator = np.random.default_rng(0)
    state = _random_state(generator, grid)

    def zonal_potential(beta: float) -> np.ndarray:
        params = linear_params_for_geometry(geometry, beta=beta, tau_e=1.0)
        cache = build_linear_cache(grid, geometry, params, 4, 4)
        fields = solve_fields(
            state,
            cache,
            params,
            **_UNIT_SPECIES,
            fapar=jnp.asarray(0.0),
            w_bpar=jnp.asarray(1.0),
        )
        return np.asarray(fields.phi)

    electrostatic = zonal_potential(0.0)
    infinitesimal = zonal_potential(1.0e-12)

    zonal_es = np.abs(electrostatic[..., 0, 1, :]).max()
    zonal_em = np.abs(infinitesimal[..., 0, 1, :]).max()
    assert zonal_es > 0.0
    assert abs(zonal_em / zonal_es - 1.0) < by_precision(1.0e-9, 1.0e-5), (
        f"zonal potential jumps by {zonal_em / zonal_es:.4f} between beta=0 and "
        "beta=1e-12; the ky=0 adiabatic correction is missing from the "
        "electromagnetic branch"
    )

    # Finite beta must still do something physical rather than nothing.
    assert np.abs(zonal_potential(1.0e-2)[..., 0, 1, :]).max() / zonal_es < 0.99


# ---- from test_finite_beta_vmec_boozer_parity.py ----
# Finite-beta parity between the wout runtime path and the vmex-state bridge.
#
# GKX evaluates VMEC flux-tube geometry two ways: the wout runtime path
# (``imported_vmec`` + ``vmec_field_line_sampling``) and the differentiable
# vmex-state bridge (``vmec_boozer_core`` + ``vmec_boozer_drifts``) that the
# adjoint and objective stack uses.  The bridge used to alias ``gbdrift`` to


_FINITE_BETA_CASES = (
    ("LandremanPaul2021_QA_beta2", 0.25),
    ("LandremanPaul2021_QA_beta2", 0.64),
    ("LandremanPaul2021_QA_beta2_current", 0.64),
)
# The bridge and the runtime path disagree at this level on quantities that
# carry no pressure at all (bgrad, gds2), so it is the bridge's own numerical
# floor rather than a pressure tolerance. Before the pressure terms landed
# cvdrift missed by 2.1e-1 to 2.6e-1, an order of magnitude above this.
_DRIFT_TOLERANCE = 2.0e-2
_METRIC_TOLERANCE = 8.0e-2


def _stub_drift_inputs(d_pressure_ds: float) -> tuple[object, ...]:
    """Build the minimal duck-typed bundle ``raw_drift_profiles`` consumes."""

    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, dtype=jnp.float64)[:-1]
    mod_b = 1.0 + 0.1 * jnp.cos(theta)
    request = SimpleNamespace(
        base_Rcos=jnp.zeros((3, 2), dtype=jnp.float64), torflux=0.5
    )
    scales = SimpleNamespace(length=0.3, magnetic_field=1.2)
    profiles = SimpleNamespace(
        boozer_g=jnp.asarray(1.4, dtype=jnp.float64),
        boozer_i=jnp.asarray(0.07, dtype=jnp.float64),
        iota_safe=jnp.asarray(0.42, dtype=jnp.float64),
        d_iota_ds=jnp.asarray(0.11, dtype=jnp.float64),
        s_hat=jnp.asarray(-0.26, dtype=jnp.float64),
        d_pressure_ds=jnp.asarray(d_pressure_ds, dtype=jnp.float64),
    )
    equal_arc = SimpleNamespace(
        mod_b_safe=mod_b,
        sqrt_g_booz=(1.4 + 0.42 * 0.07) / (mod_b * mod_b),
    )
    spectral = SimpleNamespace(
        d_mod_b_d_theta=-0.1 * jnp.sin(theta),
        d_mod_b_d_phi=0.03 * jnp.cos(theta),
        d_mod_b_d_s=0.2 + 0.05 * jnp.cos(theta),
    )
    state = SimpleNamespace(
        spectral=spectral,
        eps=jnp.asarray(1.0e-30, dtype=jnp.float64),
        etf=jnp.asarray(-0.013, dtype=jnp.float64),
        etf_safe=jnp.asarray(-0.013, dtype=jnp.float64),
        local_shear_l1=0.05 * jnp.sin(theta),
        shear_phase=theta,
        metric_bmag_sq=mod_b * mod_b,
    )
    return request, scales, profiles, equal_arc, state


def test_pressure_moves_the_curvature_drift_and_leaves_the_grad_b_drift() -> None:
    """``mu0 dp/ds`` belongs to the curvature, not to ``grad B``.

    Force balance puts the pressure gradient in ``kappa`` and nowhere else, so
    the same term that shifts ``cvdrift`` is subtracted back out of ``gbdrift``.
    The grad-B drift must therefore be numerically identical with and without
    pressure, and the split must equal the analytic offset.
    """

    d_pressure_ds = -3.1e4
    vacuum = raw_drift_profiles(*_stub_drift_inputs(0.0))
    finite = raw_drift_profiles(*_stub_drift_inputs(d_pressure_ds))

    grad_b = np.asarray(finite.gbdrift)
    # The invariant is exactness, so the tolerance tracks the working precision
    # rather than assuming float64: the suite runs both ways.
    tol = 8.0 * float(np.finfo(grad_b.dtype).eps)
    np.testing.assert_allclose(grad_b, np.asarray(vacuum.gbdrift), rtol=tol, atol=tol)
    np.testing.assert_allclose(
        np.asarray(finite.cvdrift0), np.asarray(vacuum.cvdrift0), rtol=tol, atol=tol
    )

    _request, scales, _profiles, _equal_arc, state = _stub_drift_inputs(d_pressure_ds)
    expected_offset = (
        2.0
        * scales.magnetic_field
        * scales.length**2
        * np.sqrt(0.5)
        * _MU_0
        * d_pressure_ds
        * np.sign(float(state.etf))
        / (float(state.etf_safe) * np.asarray(state.metric_bmag_sq))
    )
    np.testing.assert_allclose(
        np.asarray(finite.gbdrift) - np.asarray(finite.cvdrift),
        expected_offset,
        rtol=max(tol, 1e-10),
    )
    assert np.max(np.abs(np.asarray(finite.cvdrift) - np.asarray(vacuum.cvdrift))) > 0.0


def test_pressure_gradient_is_exact_for_a_quadratic_vmec_profile() -> None:
    """``p(s) = p0 (1-s)^2`` differentiates exactly on the VMEC half mesh."""

    ns = 50
    p0 = 2.2e4
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = 0.5 * (s_full[:-1] + s_full[1:])
    pres = np.concatenate([[0.0], p0 * (1.0 - s_half) ** 2])
    wout = SimpleNamespace(pres=pres)

    for s_value in (0.25, 0.64):
        got = float(boozer_pressure_gradient(wout, s_value=s_value, dtype=jnp.float64))
        assert got == pytest.approx(-2.0 * p0 * (1.0 - s_value), rel=2e-3)


def test_pressure_gradient_vanishes_for_a_vacuum_equilibrium() -> None:
    """A wout with no pressure profile must not perturb the vacuum drifts."""

    assert (
        float(
            boozer_pressure_gradient(SimpleNamespace(), s_value=0.5, dtype=jnp.float64)
        )
        == 0.0
    )
    assert (
        float(
            boozer_pressure_gradient(
                SimpleNamespace(pres=np.zeros(50)), s_value=0.5, dtype=jnp.float64
            )
        )
        == 0.0
    )


def test_pressure_gradient_rejects_a_malformed_profile() -> None:
    """Silently dropping pressure is the defect this module exists to remove."""

    with pytest.raises(ValueError, match="pressure profile"):
        boozer_pressure_gradient(
            SimpleNamespace(pres=np.zeros((4, 2))), s_value=0.5, dtype=jnp.float64
        )


def _finite_beta_artifact_dir() -> Path:
    raw = os.environ.get("GKX_FINITE_BETA_VMEC_DIR", "").strip()
    if not raw:
        pytest.skip(
            "Set GKX_FINITE_BETA_VMEC_DIR to a directory holding "
            "input.LandremanPaul2021_QA_beta2[_current] and their wout files "
            "to enable the finite-beta VMEC/Boozer parity gate."
        )
    directory = Path(raw).expanduser()
    if not directory.is_dir():
        pytest.skip(f"GKX_FINITE_BETA_VMEC_DIR is not a directory: {directory}")
    return directory


def _finite_beta_case_paths(directory: Path, case: str) -> tuple[Path, Path]:
    input_path = directory / f"input.{case}"
    wout_path = directory / f"wout_{case}.nc"
    missing = [p.name for p in (input_path, wout_path) if not p.is_file()]
    if missing:
        pytest.skip(f"missing finite-beta artifacts in {directory}: {missing}")
    return input_path, wout_path


def _imported_runtime_geometry(wout_path: Path, *, torflux: float, ntheta: int):
    from gkx.geometry import load_imported_geometry_netcdf

    # The report builders moved to scripts/campaigns; the default EIK request is
    # a constant this parity check needs, not report machinery.
    from gkx.geometry.vmec_eik import _VMEC_EIK_DEFAULT_REQUEST

    payload = dict(_VMEC_EIK_DEFAULT_REQUEST)
    payload.update(
        {
            "vmec_file": str(wout_path),
            "ntheta": int(ntheta),
            "boundary": "none",
            "alpha": 0.0,
            "torflux": float(torflux),
            "include_shear_variation": False,
            "include_pressure_variation": False,
        }
    )
    with tempfile.TemporaryDirectory(prefix="gkx_finite_beta_parity_") as tmp:
        eik_path = Path(tmp) / "finite_beta.eik.nc"
        generate_vmec_eik_internal(
            output_path=eik_path, request=SimpleNamespace(**payload)
        )
        return load_imported_geometry_netcdf(eik_path)


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(("case", "torflux"), _FINITE_BETA_CASES)
def test_finite_beta_drifts_agree_between_wout_and_state_paths(
    case: str, torflux: float
) -> None:
    """The differentiable bridge must reproduce the runtime path at ~2% beta.

    Both routes describe one equilibrium, so a disagreement here is a missing
    physical term or the different discretisation along the line, not a
    convention difference: this gate is what caught the bridge computing the
    grad-B drift and labelling it the curvature drift.
    """

    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    directory = _finite_beta_artifact_dir()
    input_path, wout_path = _finite_beta_case_paths(directory, case)

    from gkx.geometry.vmec_boozer_core import (
        load_solved_vmex_case,
        vmex_boozer_equal_arc_core_profiles_from_state,
    )

    inp, state, runtime, wout = load_solved_vmex_case(str(input_path))

    def both_routes(ntheta):
        bridge = vmex_boozer_equal_arc_core_profiles_from_state(
            state,
            runtime,
            inp,
            wout,
            surface_index=None,
            torflux=torflux,
            alpha=0.0,
            ntheta=ntheta,
            mboz=24,
            nboz=24,
            jit=False,
        )
        imported = _imported_runtime_geometry(wout_path, torflux=torflux, ntheta=ntheta)
        if imported.theta.shape[0] == ntheta + 1:
            imported = imported.trim_terminal_theta_point()
        return bridge, imported

    bridge, imported = both_routes(32)

    # name -> (sampled attribute, tolerance). cvdrift0/gbdrift0 are grad-psi
    # components carrying no pressure term: they were already at 2.2e-2 here
    # before the pressure work and moved by nothing, so they are held to the
    # metric floor they actually share with gds21/gds22 rather than to the
    # drift tolerance.
    checks = {
        "bmag": ("bmag", 1.0e-3),
        **{name: (name, _METRIC_TOLERANCE) for name in ("gds2", "gds21", "gds22")},
        "grho": ("grho", _METRIC_TOLERANCE),
        "cvdrift": ("cv", _DRIFT_TOLERANCE),
        "gbdrift": ("gb", _DRIFT_TOLERANCE),
        "cvdrift0": ("cv0", _METRIC_TOLERANCE),
        "gbdrift0": ("gb0", _METRIC_TOLERANCE),
    }
    for name, (attribute, tolerance) in checks.items():
        metrics = _array_parity_metrics(
            np.asarray(bridge[name]), getattr(imported, f"{attribute}_profile")
        )
        assert bool(metrics["shape_match"]), f"{name} shape mismatch"
        assert float(metrics["normalized_max_abs"]) <= tolerance, (
            f"{name} parity {metrics['normalized_max_abs']:.3e} exceeds {tolerance:.1e}"
        )

    # The split itself is the finite-beta physics: assert it is present in the
    # bridge and the same size as the runtime path, not merely that both are
    # close to zero.
    bridge_split = np.asarray(bridge["cvdrift"]) - np.asarray(bridge["gbdrift"])
    runtime_split = np.asarray(imported.cv_profile) - np.asarray(imported.gb_profile)
    drift_amplitude = float(np.max(np.abs(np.asarray(imported.cv_profile))))
    assert np.max(np.abs(runtime_split)) > 0.1 * drift_amplitude
    np.testing.assert_allclose(
        bridge_split, runtime_split, rtol=0.0, atol=1.0e-3 * drift_amplitude
    )

    # Each route against itself, 32 against 96 points on the shared angles.
    fine, fine_file = both_routes(96)
    same_angle = by_precision(1.0e-12, 1.0e-5)
    np.testing.assert_allclose(bridge["theta"], fine["theta"][::3], atol=same_angle)
    np.testing.assert_allclose(imported.theta, fine_file.theta[::3], atol=same_angle)
    for name, (attribute, _) in checks.items():
        state = (bridge[name], fine[name])
        file = tuple(getattr(g, f"{attribute}_profile") for g in (imported, fine_file))
        for route, (at_32, at_96) in (("state", state), ("file", file)):
            moved = _array_parity_metrics(at_32, np.asarray(at_96)[::3])
            assert moved["normalized_max_abs"] <= by_precision(1.0e-10, 1.0e-3), (
                f"{route} route {name} moved by {moved['normalized_max_abs']:.1e}"
            )


# ---- from test_vmec_example_inventory.py ----


REPO = REPO_ROOT
EXAMPLES = REPO / "examples"
VMEC_INPUTS = EXAMPLES / "vmec"


def _walk_vmec_file_values(obj: object) -> list[str]:
    values: list[str] = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "vmec_file" and isinstance(value, str):
                values.append(value)
            values.extend(_walk_vmec_file_values(value))
    elif isinstance(obj, list):
        for value in obj:
            values.extend(_walk_vmec_file_values(value))
    return values


def test_example_tomls_do_not_ship_geometry_placeholders() -> None:
    forbidden = ("$HSX_VMEC_FILE", "$W7X_VMEC_FILE", "/path/to", "pth to")
    offenders: list[str] = []

    for path in EXAMPLES.rglob("*.toml"):
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            if token in text:
                offenders.append(f"{path.relative_to(REPO)} contains {token!r}")

    assert offenders == []


def test_vmec_backed_examples_point_to_generated_wouts_with_input_decks() -> None:
    missing: list[str] = []

    for path in EXAMPLES.rglob("*.toml"):
        data = tomllib.loads(path.read_text(encoding="utf-8"))
        for vmec_file in _walk_vmec_file_values(data):
            if not vmec_file.endswith(".nc"):
                missing.append(
                    f"{path.relative_to(REPO)} has non-WOUT vmec_file={vmec_file!r}"
                )
                continue
            resolved = (path.parent / vmec_file).resolve()
            if resolved.parent != VMEC_INPUTS.resolve():
                missing.append(
                    f"{path.relative_to(REPO)} points outside examples/vmec: {vmec_file}"
                )
                continue
            stem = resolved.name.removeprefix("wout_").removesuffix(".nc")
            input_deck = VMEC_INPUTS / f"input.{stem}"
            if not input_deck.exists():
                missing.append(
                    f"{path.relative_to(REPO)} expects {resolved.name}, but {input_deck.relative_to(REPO)} is missing"
                )

    assert missing == []


def test_vmec_input_decks_are_small_text_inputs() -> None:
    inputs = sorted(VMEC_INPUTS.glob("input.*"))
    script_text = (VMEC_INPUTS / "generate_wouts.sh").read_text(encoding="utf-8")
    tracked = subprocess.run(
        ["git", "ls-files", "examples/vmec"],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.splitlines()

    assert {path.name for path in inputs} >= {
        "input.circular_tokamak",
        "input.NuhrenbergZille_1988_QHS",
        "input.nfp3_QI_fixed_resolution_final",
    }
    assert all(path.stat().st_size < 100_000 for path in inputs)
    assert [path for path in tracked if path.endswith(".nc")] == []
    assert "${input/input./wout_}.nc" in script_text
    for path in inputs:
        assert path.name in script_text


# Inactive HNGC cost contract and independent local-shear/pressure oracles.
@pytest.mark.parametrize(
    "flags", [(False, False), (True, False), (False, True), (True, True)]
)
@pytest.mark.parametrize("psi", [-0.01, 0.01])
@pytest.mark.parametrize("pressure_slope", [0.0, -700.0])
@pytest.mark.parametrize("shat", [0.0, -1e-8, 0.2])
def test_hngc_integrations_are_needed_only_for_enabled_corrections(
    monkeypatch, flags, psi, pressure_slope, shat
):
    s, iota = 0.25, 0.6
    native_diota = -shat * iota / (2 * s)

    def const(value):
        return lambda x: np.full_like(np.asarray(x), value, dtype=float)

    vs = SimpleNamespace(
        phiedge=-2 * np.pi * psi,
        Aminor_p=0.2,
        nfp=1,
        raxis_cc=np.array([3.0]),
        mnbooz=2,
        mboz=1,
        nboz=0,
        xm_b=np.array([0, 1]),
        xn_b=np.array([0, 0]),
        rmnc_b=[const(3.0), const(0.1)],
        zmns_b=[const(0.0), const(0.1)],
        numns_b=[const(0.0), const(0.0)],
        d_rmnc_b_d_s=[const(0.0), const(0.2)],
        d_zmns_b_d_s=[const(0.0), const(0.2)],
        d_numns_b_d_s=[const(0.0), const(0.0)],
        gmnc_b=[const(-2.0), const(0.1)],
        bmnc_b=[const(1.0), const(0.1)],
        d_bmnc_b_d_s=[const(0.02), const(0.01)],
        Gfun=const(-2.0),
        Ifun=const(0.03),
        iota=const(iota),
        d_iota_d_s=const(native_diota),
        d_pressure_d_s=const(pressure_slope),
    )
    scalars = controls._fieldline_scalar_profiles(
        vs, s_val=s, alpha=0.2, iota_input=0.65, s_hat_input=0.1
    )
    samples = controls._sample_fieldline_boozer_state(
        vs, scalars, theta1d=np.linspace(-np.pi, np.pi, 9), isaxisym=False
    )
    hngc = vmec_derivatives._hngc_mode_corrections(scalars, samples)
    geometry = vmec_derivatives._fieldline_metric_geometry(scalars, samples)
    inv = 0.2 + samples.phi_b**2
    lam = 0.1 + 0.3 * samples.phi_b
    calls, observed = [], {}

    def expensive(*args, **kwargs):
        assert any(flags), "disabled corrections must not integrate the flux surface"
        calls.append(kwargs)
        return vmec_derivatives._FieldlineHNGCIntegrals(1.7, 0.4, inv, lam)

    original_drifts = vmec_derivatives._fieldline_metric_drifts

    def capture_drifts(**kwargs):
        observed.update(kwargs)
        return original_drifts(**kwargs)

    monkeypatch.setattr(vmec_derivatives, "_fieldline_hngc_integrals", expensive)
    monkeypatch.setattr(vmec_derivatives, "_fieldline_metric_drifts", capture_drifts)
    vmec_derivatives._fieldline_metric_coefficients(
        scalars,
        samples,
        hngc,
        s_val=s,
        betaprim=0.003,
        include_shear_variation=flags[0],
        include_pressure_variation=flags[1],
        res_theta=201,
        res_phi=201,
    )
    assert len(calls) == int(any(flags))
    if calls:
        assert calls[0] == {"res_theta": 201, "res_phi": 201}
    # Independent Hegna--Nakajima formula; disabled terms are exact zeros.
    diota = (-0.65 * 0.1 / (2 * s) - native_diota) if flags[0] else 0.0
    drive = 0.003 * scalars.B_reference**2 / (4 * np.sqrt(s))
    dp = drive - vmec_derivatives._MU_0 * pressure_slope if flags[1] else 0.0
    phi = samples.phi_b - scalars.zeta_center
    expected_D = (
        diota * (inv / 1.7 - phi)
        - dp
        * samples.Vprime[:, None, None]
        * (scalars.G + scalars.iota * scalars.boozer_i)[:, None, None]
        * (lam - 0.4 * inv / 1.7)
    ) / psi
    ratio = (
        geometry.alpha_gradients.grad_alpha_dot_grad_psi
        / geometry.alpha_gradients.g_sup_psi_psi
    )
    shear = observed["shear"]
    np.testing.assert_allclose(shear.D_HNGC, expected_D, rtol=1e-13, atol=1e-14)
    if not any(flags):
        np.testing.assert_array_equal(shear.D_HNGC, np.zeros_like(phi))
    # L0 subtracts large equal native-shear terms; bound roundoff by their scale.
    roundoff = (
        32
        * np.finfo(float).eps
        * max(1.0, np.max(abs(ratio)), np.max(abs(native_diota * phi / psi)))
    )
    np.testing.assert_allclose(
        shear.L0, -ratio - native_diota * phi / psi, rtol=1e-13, atol=roundoff
    )
    np.testing.assert_allclose(
        shear.L1, ratio - diota * phi / psi - expected_D, rtol=1e-13, atol=roundoff
    )
    # The guard must preserve native pressure physics even with variation disabled.
    np.testing.assert_array_equal(
        observed["d_pressure_d_s"], np.array([pressure_slope])
    )
    expected_pfac = (
        drive
        / (
            vmec_derivatives._MU_0
            * (pressure_slope if abs(pressure_slope) >= 1e-30 else 1e-8)
        )
        if flags[1]
        else 1.0
    )
    assert observed["pfac"] == pytest.approx(expected_pfac)
    assert observed["sfac"] == pytest.approx(shat / 0.1 if flags[0] else 1.0)


@pytest.mark.parametrize("shat", [0.4, -0.4])
def test_vmec_field_reversal_is_a_radial_mirror_with_signed_outward_flux(
    tmp_path, monkeypatch, shat
):
    """#332: B -> -B through producer, EIK writer, parser and full RHS.

    Reversing the field (Phi_edge, G, I -> -Phi_edge, -G, -I) of a synthetic
    up-down symmetric Boozer surface must change only the odd radial
    couplings (gds21, cvdrift0, gbdrift0), so the reversed solver is the
    original one with kx -> -kx.  The free-energy drive then fixes the sign of
    the outward flux: the flux diagnostics, weighted by the flux-surface
    measure, reproduce the drive in both field directions.
    """

    from gkx.core_ky_layout import FULL
    from gkx.geometry.flux_tube import load_imported_geometry_netcdf
    from gkx.operators.linear.moments import build_H
    from gkx.operators.moments import (
        _heat_flux_channel_contrib_species,
        _particle_flux_channel_contrib_species,
        fieldline_quadrature_weights,
    )
    from gkx.terms.assembly import assemble_rhs_terms_cached
    from gkx.terms.config import TermConfig

    def const(value):
        return lambda x: np.full_like(np.asarray(x, dtype=float), value)

    def surface(sign):
        return SimpleNamespace(
            phiedge=sign * 2 * np.pi * 0.01,
            Aminor_p=0.2,
            nfp=1,
            raxis_cc=np.array([3.0]),
            mnbooz=2,
            mboz=1,
            nboz=0,
            xm_b=np.array([0, 1]),
            xn_b=np.array([0, 0]),
            rmnc_b=[const(3.0), const(0.1)],
            zmns_b=[const(0.0), const(0.1)],
            numns_b=[const(0.0), const(0.0)],
            d_rmnc_b_d_s=[const(0.0), const(0.2)],
            d_zmns_b_d_s=[const(0.0), const(0.2)],
            d_numns_b_d_s=[const(0.0), const(0.0)],
            gmnc_b=[const(-2.0), const(0.1)],
            bmnc_b=[const(1.0), const(0.1)],
            d_bmnc_b_d_s=[const(0.02), const(0.01)],
            Gfun=const(-2.0 * sign),
            Ifun=const(0.03 * sign),
            iota=const(0.6),
            d_iota_d_s=const(-shat * 0.6 / 0.5),
            d_pressure_d_s=const(-700.0),
        )

    request = SimpleNamespace(
        vmec_file="synthetic",
        torflux=0.25,
        beta=0.0,
        alpha=0.0,
        include_shear_variation=False,
        include_pressure_variation=False,
        npol=1.0,
        npol_min=None,
        ntheta=32,
        isaxisym=True,
        boundary="linked",
        which_crossing=None,
        betaprim=0.0,
        y0=10.0,
        x0=None,
        jtwist=None,
    )
    geoms = {}
    for sign in (1.0, -1.0):
        monkeypatch.setattr(
            vmec_backend,
            "_load_vmec_boozer_splines",
            lambda _f, sign=sign, **_modes: (
                SimpleNamespace(close=lambda: None),
                surface(sign),
            ),
        )
        path = vmec_backend.generate_vmec_eik_internal(
            output_path=tmp_path / f"b{sign:+.0f}.eik.nc", request=request
        )
        geoms[sign] = load_imported_geometry_netcdf(path)
    forward, reversed_ = geoms[1.0], geoms[-1.0]
    assert forward.s_hat == pytest.approx(shat)
    for name in ("gds21", "cv0", "gb0"):
        odd = np.asarray(getattr(forward, f"{name}_profile"))
        assert np.max(np.abs(odd)) > 1e-3
        np.testing.assert_array_equal(
            np.asarray(getattr(reversed_, f"{name}_profile")), -odd
        )
    for name in ("bmag", "bgrad", "gds2", "gds22", "cv", "gb", "jacobian", "grho"):
        np.testing.assert_array_equal(
            np.asarray(getattr(reversed_, f"{name}_profile")),
            np.asarray(getattr(forward, f"{name}_profile")),
        )
    assert reversed_.gradpar_value == forward.gradpar_value

    grid = build_spectral_grid(
        GridConfig(
            Nx=5, Ny=6, Nz=32, Lx=50.0 / abs(shat), Ly=20 * np.pi, boundary="linked"
        ),
        ky_layout=FULL,
    )
    tprim, fprim = np.array([3.0, 2.0]), np.array([1.0, 1.0])
    params = LinearParams(
        beta=0.01,
        fapar=1.0,
        tau_e=0.0,
        charge_sign=jnp.asarray([1.0, -1.0]),
        density=jnp.ones(2),
        temp=jnp.ones(2),
        mass=jnp.asarray([1.0, 0.01]),
        tz=jnp.asarray([1.0, -1.0]),
        vth=jnp.asarray([1.0, 10.0]),
        rho=jnp.asarray([1.0, 0.1]),
        fprim=jnp.asarray(fprim),
        tprim=jnp.asarray(tprim),
        nu=jnp.asarray([0.01, 0.1]),
    )
    rng = np.random.default_rng(1)
    shape = (2, 2, 3, grid.ky.size, grid.kx.size, grid.z.size)
    z = np.asarray(grid.z)
    G = sum(
        (rng.normal(size=shape[:-1]) + 1j * rng.normal(size=shape[:-1]))[..., None]
        * np.exp(1j * k * z / 3)
        for k in (-1, 1, 2)
    )
    G = np.fft.fft2(np.fft.ifft2(G, axes=(3, 4)).real, axes=(3, 4))
    mirror = np.concatenate(([0], np.arange(grid.kx.size - 1, 0, -1)))

    def kx_mirror(x):
        return np.take(np.asarray(x), mirror, axis=-2)

    results = {}
    for sign, state in ((1.0, G), (-1.0, kx_mirror(G))):
        cache = build_linear_cache(grid, geoms[sign], params, Nl=2, Nm=3)
        rhs, fields, terms = assemble_rhs_terms_cached(
            jnp.asarray(state),
            cache,
            params,
            terms=TermConfig(end_damping=0.0),
            use_custom_vjp=False,
        )
        vol, flux_fac = fieldline_quadrature_weights(geoms[sign], grid)
        H = build_H(
            jnp.asarray(state),
            cache.Jl,
            fields.phi,
            params.tz,
            fields.apar,
            params.vth,
            fields.bpar,
            cache.JlB,
        )
        drive = float(jnp.real(jnp.sum(vol * jnp.conj(H) * terms["diamagnetic"])))
        args = (
            jnp.asarray(state),
            fields.phi,
            fields.apar,
            fields.bpar,
            cache,
            grid,
            params,
            flux_fac,
        )
        kw = dict(use_dealias=False, flux_scale=1.0)
        Q = np.asarray(
            sum(
                jnp.sum(c, axis=(1, 2, 3))
                for c in _heat_flux_channel_contrib_species(*args, **kw)
            )
        )
        gam = np.asarray(
            sum(
                jnp.sum(c, axis=(1, 2, 3))
                for c in _particle_flux_channel_contrib_species(*args, **kw)
            )
        )
        surface_ratio = float(jnp.sum(vol / flux_fac * vol))  # sum(J grho) / sum(J)
        flux_drive = surface_ratio * float(
            np.sum(fprim * gam + tprim * (Q - 1.5 * gam))
        )
        results[sign] = (rhs, Q, gam, drive, flux_drive)

    tol = 1e-12 if jax.config.x64_enabled else 1e-5
    rhs_f, Q_f, gam_f, drive_f, flux_f = results[1.0]
    rhs_r, Q_r, gam_r, drive_r, flux_r = results[-1.0]
    scale = np.max(np.abs(np.asarray(rhs_f)))
    np.testing.assert_allclose(kx_mirror(rhs_f), np.asarray(rhs_r), atol=tol * scale)
    np.testing.assert_allclose(Q_r, Q_f, rtol=tol * 10)
    np.testing.assert_allclose(gam_r, gam_f, rtol=tol * 10)
    # Bpar closes the drive identity to Laguerre truncation (test_terms_fields).
    for drive, flux in ((drive_f, flux_f), (drive_r, flux_r)):
        np.testing.assert_allclose(drive, flux, rtol=max(1e-6, 50 * tol))
    # Negative control: a reversal that forgets one odd drift is not a mirror.
    broken = replace(reversed_, gb0_profile=-reversed_.gb0_profile)
    cache = build_linear_cache(grid, broken, params, Nl=2, Nm=3)
    rhs_b, _, _ = assemble_rhs_terms_cached(
        jnp.asarray(kx_mirror(G)),
        cache,
        params,
        terms=TermConfig(end_damping=0.0),
        use_custom_vjp=False,
    )
    assert np.max(np.abs(kx_mirror(rhs_f) - np.asarray(rhs_b))) > 1e-4 * scale


# ---- DESC and GVEC equilibria through a wout ----

DATA = Path(__file__).parents[2] / "support" / "data" / "stellarator_equilibria"
DECK = """
[[species]]
name = "ion"
charge = 1.0
mass = 1.0
density = 1.0
temperature = 1.0
tprim = 3.0
fprim = 1.0
nu = 0.0
kinetic = true
[grid]
Nx = 1
Ny = 12
Nz = 32
Lx = 62.8
Ly = 62.8
boundary = "linked"
y0 = 5.0
ntheta = 32
[geometry]
model = "{model}"
vmec_file = "{path}"
torflux = {torflux}
npol = 1.0
[physics]
adiabatic_electrons = true
"""
# Reference: the VMEC flux tube (s = 0.5; q also at s = 0 and 1) of a vmex
# Landreman-Paul QA wout with mpol = ntor = 5, nfp = 2, written by _tube on that wout.
# The wout is examples/vmec's QA_lowres input with MPOL = NTOR = 5, NS_ARRAY = 16 31 and
# FTOL_ARRAY = 1e-8 1e-12. DESC fits (L = 16, M = N = 5) and GVEC converts that wout,
# never the other way round: the reference comes from neither of the two files.
# Peak-normalised tolerances; the drift terms carry the radial derivative of B, which
# a DESC fit of the VMEC surfaces reproduces least well.
# GVEC measured: bmag 4.5e-5, gradpar 8.7e-6, gds2/21/22 1.6e-4/4.4e-4/4.6e-4, gbdrift 3.9e-3.
REF = json.loads((DATA / "qa_small_vmec.json").read_text())
TOL = {
    "desc": dict(
        bmag=1e-3, gradpar=1e-3, gds2=3e-3, gds21=3e-3, gds22=3e-3, gbdrift=0.08
    ),
    "gvec": dict(
        bmag=2e-4, gradpar=5e-5, gds2=1e-3, gds21=1e-3, gds22=1e-3, gbdrift=5e-3
    ),
}
FILES = {"desc": "qa_small.desc.h5", "gvec": "gvec/GVEC_State_0000_00000000.dat"}


@pytest.fixture(scope="module", params=["desc", "gvec"])
def converted(request, tmp_path_factory: pytest.TempPathFactory):
    model = request.param
    cache = tmp_path_factory.mktemp(model)
    return model, convert_equilibrium(model, DATA / FILES[model], cache), cache


def _tube(wout: Path, torflux: float, tmp: Path) -> nc.Dataset:
    deck = tmp / f"case_{torflux}.toml"
    deck.write_text(DECK.format(model="vmec", path=wout, torflux=torflux))
    cfg, _ = load_runtime_from_toml(deck)
    return nc.Dataset(
        generate_runtime_vmec_eik(
            cfg, output_path=tmp / f"{torflux}.eik.nc", force=True
        )
    )


def test_flux_tube_matches_vmec(converted) -> None:
    model, wout, cache = converted
    with _tube(wout, 0.5, cache) as got:
        ref = REF["0.5"]
        assert float(got["q"][:]) == pytest.approx(ref["q"], rel=1e-5)
        for name, tol in TOL[model].items():
            a, b = np.asarray(got[name][:]), np.asarray(ref[name])
            assert np.max(np.abs(a - b)) / np.max(np.abs(b)) < tol, name


@pytest.mark.parametrize("torflux", [0.0, 1.0])
def test_torflux_at_the_boundaries_is_finite_and_matches_vmec_q(
    converted, torflux: float
) -> None:
    _, wout, cache = converted
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = _tube(wout, torflux, cache)
    named = [str(w.message) for w in caught if "no finite" in str(w.message)]
    with got:
        assert float(got["q"][:]) == pytest.approx(REF[str(torflux)]["q"], rel=2e-3)
        assert np.all(np.isfinite(np.asarray(got["gds2"][:])))
        # gds22, grho and the radial drifts are divided by s or its root: on the axis
        # they do not exist, and the warning names each of them.
        lost = [
            name
            for name in ("gds21", "gds22", "grho", "cvdrift", "cvdrift0", "gbdrift0")
            if not np.all(np.isfinite(np.asarray(got[name][:])))
        ]
        assert bool(lost) == (torflux == 0.0) == bool(named)
        assert all(name in named[0] for name in lost)
        path = got.filepath()
    if torflux == 0.0:  # no run starts on such a tube
        with pytest.raises(ValueError, match="no finite .*gds22.*torflux > 0"):
            load_imported_geometry_netcdf(path)
    else:
        load_imported_geometry_netcdf(path)


def test_gvec_signs_follow_vmec_convention(converted) -> None:
    model, wout, _ = converted
    if model != "gvec":
        pytest.skip("DESC and VMEC carry their own iota sign; q is checked above")
    with nc.Dataset(
        wout
    ) as w:  # GVEC runs with zeta = -phi: iota and phi stay positive
        assert float(w["phi"][-1]) > 0.0
        assert np.all(np.asarray(w["iotas"][1:]) > 0.0)
        assert 1.0 / float(w["iotas"][8]) == pytest.approx(REF["0.5"]["q"], rel=5e-2)


# ---- GVEC state files read natively (gkx.geometry.gvec_state) ----
# GVEC's own evaluation (gvec 1.5.1, State.evaluate) of the shipped QA state at two
# points (rho, theta, zeta): X1 = R, X2 = Z, LA = lambda, Jac, |B|, B_theta, B_zeta.
GVEC_POINTS = {
    (0.5, 0.1 + 4 * np.pi / 13, 0.05 + 3 * np.pi / 7): (
        0.915895018961, 0.0179840408617, 0.0895538784589, 0.0128032497352,
        0.980849645494, -0.0154040601654, -0.933486284164,
    ),
    (0.9, 0.1 + 18 * np.pi / 13, 0.05 + np.pi / 7): (
        0.896670560857, -0.348827241278, -0.23949800143, 0.0232844446272,
        1.05217319407, 0.0489831680317, -1.04704816088,
    ),
}  # fmt: skip


def test_gvec_state_evaluates_as_gvec_does() -> None:
    st = gvec_state.read_gvec_state(DATA / FILES["gvec"])
    names = ("X1", "X2", "LA", "Jac", "mod_B", "B_theta", "B_zeta")
    with geometry_precision():
        for (rho, th, ze), ref in GVEC_POINTS.items():
            ev = gvec_state.evaluate_gvec_state(st, rho, th, ze)
            got = [float(np.asarray(ev[k]).item()) for k in names]
            # 12 digits in the table; |B| and B_theta also carry GVEC's iota from
            # parameter.ini, here interpolated from the state's own samples (7e-8).
            np.testing.assert_allclose(got, ref, rtol=2e-7, atol=1e-11)


def _greville(sp: np.ndarray, deg: int, cont: int) -> np.ndarray:
    """GVEC's interpolation points: Greville abscissae, or Lobatto nodes per element."""
    if cont == -1:
        xi = -np.cos(np.pi * np.arange(deg + 1) / max(deg, 1)) * (deg > 0)
        return np.concatenate([a + (xi + 1) * (b - a) / 2 for a, b in zip(sp, sp[1:])])
    t = np.r_[[sp[0]] * deg, sp, [sp[-1]] * deg]
    return np.array([t[i + 1 : i + deg + 1].mean() for i in range(len(sp) - 1 + deg)])


def _tokamak_state(
    path: Path,
    *,
    deg: int = 3,
    cont: int = 2,
    nel: int = 4,
    nfp: int = 1,
    hmap: int = 1,
    x2_kind: int = 1,
    iota: float = 0.5,
    r0: float = 6.0,
    a: float = 1.0,
    z_sign: float = 1.0,
    la2: float = 0.0,
) -> Path:
    """GVEC state file of a circular tokamak, R = R0 + a rho cos(theta),
    Z = a rho sin(theta), lambda = 0, Phi = -a^2 rho^2 / 2, in GVEC's layout (GVEC's
    iota is minus VMEC's). Coefficients of rho in the radial basis are its
    interpolation points, as for any degree >= 1 basis."""
    sp = np.linspace(0.0, 1.0, nel + 1)
    x = _greville(sp, deg, cont)
    nb = len(x)

    def fmt(row) -> str:
        return ", ".join(f"{v:23.15E}" for v in row)

    def base(
        kind: int, modes: int = 1
    ) -> str:  # nbase, deg, cont, modes, sin_cos, excl
        return f"{nb},{deg},{cont},{modes},{kind},0"

    one = np.ones(nb)
    x1 = [f"0, 0, {fmt(r0 * one)}", f"1, 0, {fmt(a * x)}"]
    lines = [
        "## MHD3D Solution... outputLevel and fileID:", "0000,00000000",
        "## grid: nElems, gridType ##", f"{nel},0", "## grid: sp(0:nElems)", fmt(sp),
        "## global: nfp,degGP,mn_nyq(2),hmap ##", f"{nfp},{deg + 2},5,1,{hmap}",
        "## X1_base: ##", base(2, 2), "## X2_base: ##", base(x2_kind),
        "## LA_base: ##", base(1, 1 + (la2 != 0)), "## X1: m,n,X1(1:nbase,iMode) ##", *x1,
        "## X2: m,n,X2(1:nbase,iMode) ##", f"1, 0, {fmt(z_sign * a * x)}",
        "## LA: m,n,LA(1:nbase,iMode) ##", f"1, 0, {fmt(0 * x)}",
        *([f"2, 0, {fmt(la2 * x)}"] if la2 else []),
        "## at X1_base IP point positions (size nBase): spos,phi,chi,iota,pressure ##",
        *(fmt([r, -(a**2) * r**2 / 2, 0.0, -iota, 0.0]) for r in x),
        "## a_minor,r_major,volume ##", fmt([a, r0, 2 * np.pi**2 * r0 * a**2]),
    ]  # fmt: skip
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize(("deg", "cont", "nfp"), [(3, 2, 1), (5, 4, 3), (2, -1, 1)])
def test_gvec_state_of_a_circular_tokamak_gives_the_analytic_field(
    tmp_path: Path, deg: int, cont: int, nfp: int
) -> None:
    """B-spline and discontinuous bases, nfp 1 and 3: J = a^2 rho R, B^zeta = -1/R,
    B^theta = iota_VMEC / R, so the VMEC covariant B_v = R and B_u = iota r^2 / R
    (theta-mean iota r^2 / sqrt(R0^2 - r^2)); q = 1/iota on the line."""
    state = _tokamak_state(
        tmp_path / "T_State_0000_00000000.dat", deg=deg, cont=cont, nfp=nfp
    )
    st = gvec_state.read_gvec_state(state)
    rho, th = np.array([0.3, 0.8]), np.linspace(0, 2 * np.pi, 7)
    with geometry_precision():
        ev = {
            k: np.asarray(v)
            for k, v in gvec_state.evaluate_gvec_state(st, rho, th, [0.4]).items()
        }
    R = 6.0 + rho[:, None, None] * np.cos(th)[None, :, None]
    np.testing.assert_allclose(ev["X1"], R, atol=1e-13)
    np.testing.assert_allclose(ev["Jac"], rho[:, None, None] * R, rtol=1e-12)
    np.testing.assert_allclose(ev["B_zeta"], -R, rtol=1e-12)
    np.testing.assert_allclose(
        ev["B_theta"], 0.5 * rho[:, None, None] ** 2 / R, rtol=1e-12
    )
    wout = gvec_to_wout(state, tmp_path / "wout.nc", ns=12)
    with nc.Dataset(wout) as w:
        s_half = (np.arange(1, 12) - 0.5) / 11
        assert float(w["phi"][-1]) == pytest.approx(np.pi)
        assert float(w["Aminor_p"][:]) == 1.0
        assert float(w["raxis_cc"][0]) == pytest.approx(6.0, rel=1e-14)
        assert int(w["nfp"][:]) == nfp
        np.testing.assert_allclose(w["iotas"][1:], 0.5)
        np.testing.assert_allclose(w["bsubvmnc"][1:, 0], 6.0, rtol=1e-12)
        np.testing.assert_allclose(
            w["bsubumnc"][1:, 0], 0.5 * s_half / np.sqrt(36 - s_half), rtol=1e-7
        )
    with _tube(wout, 0.5, tmp_path) as got:
        assert float(got["q"][:]) == pytest.approx(2.0, rel=1e-6)


def test_gvec_state_is_differentiable_in_its_coefficients() -> None:
    st = gvec_state.read_gvec_state(DATA / FILES["gvec"])

    def mean_b(c):
        x1 = replace(st.X1, coef=c)
        ev = gvec_state.evaluate_gvec_state(
            replace(st, X1=x1), [0.5], [0.3, 1.1], [0.2]
        )
        return jnp.mean(ev["mod_B"])

    with geometry_precision():
        c = jnp.asarray(st.X1.coef)
        dc = jnp.zeros_like(c).at[2, 1].set(1e-6)
        fd = (mean_b(c + dc) - mean_b(c - dc)) / 2e-6
        assert float(jax.grad(mean_b)(c)[2, 1]) == pytest.approx(float(fd), rel=1e-6)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (dict(hmap=10), "knot map"),
        (dict(hmap=21), "axis frame map"),
        (dict(x2_kind=3), "not stellarator symmetric"),
        (dict(cont=1), "radial basis is not GVEC's"),
    ],
)
def test_gvec_state_refusals(tmp_path: Path, edit: dict, match: str) -> None:
    state = _tokamak_state(tmp_path / "T_State_0000_00000000.dat", **edit)
    with pytest.raises(ValueError, match=match):
        gvec_state.read_gvec_state(state)


def test_gvec_state_file_layout_is_checked(tmp_path: Path) -> None:
    state = _tokamak_state(tmp_path / "T_State_0000_00000000.dat")
    text = state.read_text()
    state.write_text(text.replace("## LA_base", "## LB_base"))
    with pytest.raises(ValueError, match="not a GVEC state file"):
        gvec_state.read_gvec_state(state)
    # Fortran writes 0.1-100 for 0.1E-100 and D exponents are legal input.
    state.write_text(
        text.replace("0.000000000000000E+00", "0.1-100").replace("E+00", "D+00")
    )
    assert gvec_state.read_gvec_state(state).nfp == 1
    with pytest.raises(FileNotFoundError, match="does not exist"):
        gvec_state.read_gvec_state(tmp_path / "none.dat")
    (tmp_path / "run").mkdir()
    with pytest.raises(FileNotFoundError, match="no GVEC state"):
        gvec_state.read_gvec_state(tmp_path / "run")


def test_gvec_run_directory_and_state_object_read_the_last_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run directory gives its last state; the cache keys on that file only, so a
    parameter.ini beside it is never read. gvec itself is not importable here."""
    monkeypatch.setitem(sys.modules, "gvec", None)
    _tokamak_state(tmp_path / "T_State_0000_00000001.dat", iota=0.25)
    last = _tokamak_state(tmp_path / "T_State_0000_00000002.dat")
    (tmp_path / "parameter.ini").write_text("iota_coefs = (/0.9/)")
    assert gvec_state.gvec_state_file(tmp_path) == last
    wout = convert_equilibrium("gvec", tmp_path, tmp_path / "cache")
    with nc.Dataset(wout) as w:
        np.testing.assert_allclose(w["iotas"][1:], 0.5)
    (tmp_path / "parameter.ini").write_text("iota_coefs = (/0.1/)")
    assert convert_equilibrium("gvec", last, tmp_path / "cache") == wout
    obj = SimpleNamespace(statefile=last)
    with nc.Dataset(gvec_to_wout(obj, tmp_path / "w2.nc", ns=6)) as w:
        np.testing.assert_allclose(w["iotas"][1:], 0.5)
    with pytest.raises(ValueError, match="call its save"):
        gvec_to_wout(SimpleNamespace(statefile=None), tmp_path / "w3.nc")


def test_left_handed_gvec_state_gives_the_same_flux_tube(tmp_path: Path) -> None:
    """Z -> -Z reverses theta (J < 0 everywhere): read with u = -theta, as DESC's
    VMECIO.save does, the wout is the right-handed one with iota and the flux of the
    opposite sign, and the flux tube is the same. A Jacobian that changes sign (R < 0
    inside the plasma) is refused."""
    tubes = []
    for sign in (1.0, -1.0):
        state = _tokamak_state(
            tmp_path / f"T{sign}_State_0000_00000000.dat", z_sign=sign
        )
        wout = gvec_to_wout(state, tmp_path / f"w{sign}.nc", ns=12)
        with nc.Dataset(wout) as w:
            tubes.append([np.asarray(w[k][:]) for k in ("rmnc", "zmns", "bmnc")])
            tubes[-1] += [float(w["iotas"][5]), float(w["phi"][-1])]
        with _tube(wout, 0.5, tmp_path) as got:
            tubes[-1] += [np.asarray(got[k][:]) for k in ("bmag", "gds2", "gbdrift")]
    right, left = tubes
    for k in (0, 1, 2, 5, 6, 7):
        np.testing.assert_allclose(left[k], right[k], atol=1e-10, rtol=1e-8)
    assert (left[3], left[4]) == pytest.approx((-right[3], -right[4]))
    state = _tokamak_state(tmp_path / "S_State_0000_00000000.dat", r0=0.5)
    with pytest.raises(ValueError, match="Jacobian changes sign"):
        gvec_to_wout(state, tmp_path / "w.nc", ns=6)


def test_reversed_field_and_one_field_period_keep_the_gvec_flux_tube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wout-route invariants through the GVEC reader, on the QA state at alpha =
    0.4 (no stellarator symmetry about the line's centre): theta -> -theta with
    iota -> -iota (J < 0, read with u = -theta) is B -> -B, which negates gds21,
    gbdrift0 and cvdrift0 only (GKX's x -> -x mirror, #332; 3e-13); NFP -> 1 changes
    nothing beyond sampling. The wouts carry no ``signgs``, which a wout reader
    takes as VMEC's -1: both handednesses are written in VMEC's frame."""

    from gkx.workflows.runtime.startup import build_runtime_geometry

    st = gvec_state.read_gvec_state(DATA / FILES["gvec"])

    def flip(f, odd: float):  # f(-theta, zeta): (m, n) -> (m, -n), sines negated
        key = {(m, n, s): i for i, (m, n, s) in enumerate(zip(f.m, f.n, f.sin))}
        coef = np.zeros_like(np.asarray(f.coef))
        for i, (m, n, s) in enumerate(zip(f.m, f.n, f.sin)):
            j = key[(m, -n, s)] if m > 0 else i
            coef[:, j] = (-1 if s and m > 0 else 1) * odd * np.asarray(f.coef)[:, i]
        return replace(f, coef=coef)

    profiles = np.array(st.profiles)
    profiles[:, 3] *= -1
    flipped = replace(
        st, X1=flip(st.X1, 1), X2=flip(st.X2, 1), LA=flip(st.LA, -1), profiles=profiles
    )
    states = {"base": st, "flipped": flipped, "one": replace(st, nfp=1)}
    monkeypatch.setattr(gvec_state, "read_gvec_state", lambda path: states[path])
    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    cfg, _ = load_runtime_from_toml(
        REPO_ROOT / "examples/02_linear_stellarator/case_gvec.toml"
    )
    names = ("bmag", "bgrad", "gds2", "gds21", "gds22", "cv", "gb", "cv0", "gb0")
    tubes = []
    grid_unlinked = replace(cfg.grid, boundary="periodic")
    for key in states:
        wout = gvec_to_wout(key, tmp_path / f"{key}.nc", ns=16)
        geo = replace(cfg.geometry, model="vmec", vmec_file=str(wout), alpha=0.4)
        g = build_runtime_geometry(replace(cfg, grid=grid_unlinked, geometry=geo))
        tubes.append({n: np.asarray(getattr(g, f"{n}_profile")) for n in names})
    base, reversed_b, one_period = tubes
    for n in names:
        peak = np.abs(base[n]).max()
        sign = -1 if n in ("gds21", "cv0", "gb0") else 1
        np.testing.assert_allclose(reversed_b[n], sign * base[n], atol=1e-11 * peak)
        # 2.7e-5 on a fine line (bgrad): the per-period zeta sampling of |B| and B_u, B_v
        # aliases differently over one period of nfp times the points.
        np.testing.assert_allclose(one_period[n], base[n], atol=5e-5 * peak)
    assert np.abs(base["gds21"]).max() > 1e-3  # the mirror is visible on this line


def test_gvec_lambda_modes_beyond_x1_reach_the_wout(tmp_path: Path) -> None:
    """lambda = c rho sin(2 theta) with X1 and X2 at m <= 1: the wout spectrum is the
    union, so lmns(m = 2) = c sqrt(s) on the half grid."""
    state = _tokamak_state(tmp_path / "T_State_0000_00000000.dat", la2=0.025)
    with nc.Dataset(gvec_to_wout(os.fspath(state), tmp_path / "w.nc", ns=12)) as w:
        m2 = (np.asarray(w["xm"][:]) == 2) & (np.asarray(w["xn"][:]) == 0)
        s_half = (np.arange(1, 12) - 0.5) / 11
        np.testing.assert_allclose(w["lmns"][1:, m2][:, 0], 0.025 * np.sqrt(s_half))


@pytest.mark.parametrize("iota", [0.5, -0.5])
def test_write_wout_of_a_circular_tokamak_gives_the_analytic_flux_tube(
    tmp_path: Path, iota: float
) -> None:
    """Large-aspect circular tokamak (R0 = 6, a = 1, |iota| = 0.5): q = 1/|iota|, B ~ 1/R.

    The stored 3-D line (Rplot, Zplot, zeta_plot) lies on the field line of the wout:
    lambda = 0, so theta = atan2(Z, R - R0) and theta - iota * zeta is constant along it
    (to the radial-spline accuracy of the Boozer transform at ns = 12).
    """

    r0, a = 6.0, 1.0

    def sample(fields, s, th, ze):
        r = a * np.sqrt(s)[:, None, None] * np.ones((1, len(th), len(ze)))
        T = th[None, :, None]
        R = r0 + r * np.cos(T)
        full = dict(R=R, Z=r * np.sin(T), lam=0 * R, B=r0 / R, Bv=r0 + 0 * R)
        full["Bu"] = r**2 * iota / r0  # B_theta = r^2 iota / R0
        return {k: full[k] for k in fields}

    wout = write_wout(
        tmp_path / "wout.nc",
        nfp=1,
        mpol=3,
        ntor=0,
        ns=12,
        sample=sample,
        iota=lambda s: iota + 0 * s,
        pres=lambda s: 0 * s,
        phiedge=np.pi * a**2,
        aminor=a,
        raxis=r0,
    )
    with _tube(wout, 0.5, tmp_path) as got:
        assert float(got["q"][:]) == pytest.approx(1 / abs(iota), rel=1e-6)
        bmag = np.asarray(got["bmag"][:])
        rr = a * np.sqrt(0.5)
        assert np.max(bmag) / np.min(bmag) == pytest.approx(
            (r0 + rr) / (r0 - rr), rel=1e-3
        )
        R, Z, zeta = (np.asarray(got[k][:]) for k in ("Rplot", "Zplot", "zeta_plot"))
    assert np.allclose(np.hypot(R - r0, Z), rr, rtol=1e-2)
    label = np.unwrap(np.arctan2(Z, R - r0)) - iota * zeta
    assert np.ptp(label) < 1e-3  # 2.4e-4 rad measured over a 4 pi line


def test_sheared_circular_vmec_tube_reduces_to_s_alpha(tmp_path: Path) -> None:
    """A circular, pressureless wout with iota = 0.5 + 0.4 s at R0/a = 600 gives
    the s-alpha metric and drifts at alpha = 0 with its own q and s_hat.

    The VMEC route (wout -> Boozer -> flux tube) is checked against the
    leading-order circular limit (Beer, Cowley and Hammett, Phys. Plasmas 2, 2687
    (1995)). The difference is O(epsilon): measured 1.3-2.7e-1 at R0/a = 6,
    1.2-2.4e-2 at 60 and 1.2-2.4e-3 at 600 (epsilon = 0.12, 0.012, 0.0012).
    """

    r0 = 600.0

    def sample(fields, s, th, ze):
        r = np.sqrt(s)[:, None, None] * np.ones((1, len(th), len(ze)))
        R = r0 + r * np.cos(th[None, :, None])
        iota = (0.5 + 0.4 * s)[:, None, None]
        full = dict(R=R, Z=r * np.sin(th[None, :, None]), lam=0 * R, B=r0 / R)
        full.update(Bv=r0 + 0 * R, Bu=r**2 * iota / r0)
        return {k: full[k] for k in fields}

    wout = write_wout(
        tmp_path / "wout.nc",
        nfp=1,
        mpol=3,
        ntor=0,
        ns=24,
        sample=sample,
        iota=lambda s: 0.5 + 0.4 * s,
        pres=lambda s: 0 * s,
        phiedge=np.pi,
        aminor=1.0,
        raxis=r0,
    )
    with _tube(wout, 0.5, tmp_path) as got:
        path = got.filepath()
    tube = load_imported_geometry_netcdf(path)
    assert tube.epsilon == pytest.approx(np.sqrt(0.5) / r0, rel=1e-6)
    s_alpha = SAlphaGeometry(
        q=tube.q, s_hat=tube.s_hat, epsilon=np.sqrt(0.5) / r0, R0=r0
    )
    assert tube.q == pytest.approx(1 / 0.7) and tube.s_hat == pytest.approx(-4 / 7)
    for coeffs in ("metric_coeffs", "drift_coeffs"):
        for have, want in zip(
            getattr(tube, coeffs)(tube.theta), getattr(s_alpha, coeffs)(tube.theta)
        ):
            have, want = np.asarray(have), np.asarray(want)
            assert np.max(np.abs(have - want)) <= 5e-3 * np.max(np.abs(want))


def test_conversion_is_cached_by_file_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []

    def fake(src: Path, out: Path, ns: int) -> Path:
        assert ns == 64  # one surface count for every reader (WOUT_SURFACES)
        calls.append(out)
        out.write_text("wout")
        return out

    monkeypatch.setattr("gkx.geometry.vmec_eik.desc_to_wout", fake)
    src = tmp_path / "eq.h5"
    src.write_text("a")
    first = convert_equilibrium("desc", src, tmp_path)
    os.utime(src, ns=(1, 1))  # a touch alone keeps the entry
    assert convert_equilibrium("desc", src, tmp_path) == first and len(calls) == 1
    src.write_text("b")  # same size, new content
    second = convert_equilibrium("desc", src, tmp_path)
    assert second != first and len(calls) == 2


def test_caches_live_in_the_user_cache_not_the_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from gkx.compilation_cache import user_cache_directory

    monkeypatch.delenv("GKX_CACHE_DIR", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert user_cache_directory("vmec_eik") == tmp_path / "xdg" / "gkx" / "vmec_eik"
    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path / "own"))
    assert user_cache_directory("vmec_eik") == tmp_path / "own" / "vmec_eik"
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.delenv("GKX_CACHE_DIR")
    assert user_cache_directory("x") == Path.home() / ".cache" / "gkx" / "x"


def test_conversion_restores_the_x64_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A conversion that flips x64 leaves the run after it at its own precision."""

    def fake(src: Path, out: Path, ns: int) -> Path:
        jax.config.update("jax_enable_x64", not before)
        out.write_text("wout")
        return out

    before = bool(jax.config.jax_enable_x64)
    monkeypatch.setattr("gkx.geometry.vmec_eik.desc_to_wout", fake)
    (tmp_path / "eq.h5").write_text("a")
    convert_equilibrium("desc", tmp_path / "eq.h5", tmp_path)
    assert bool(jax.config.jax_enable_x64) == before


@pytest.mark.parametrize(
    ("name", "model"),
    [
        ("w.nc", "vmec"),
        ("e.h5", "desc"),
        ("e.hdf5", "desc"),
        ("GVEC_State_1.dat", "gvec"),
    ],
)
def test_equilibrium_file_key_detects_the_format(
    name: str, model: str, tmp_path: Path
) -> None:
    deck = tmp_path / "case.toml"
    deck.write_text(
        DECK.format(model="x", path="x", torflux=0.5)
        .replace('model = "x"\n', "")
        .replace('vmec_file = "x"', f'equilibrium_file = "{name}"')
    )
    cfg, _ = load_runtime_from_toml(deck)
    assert cfg.geometry.model == model
    assert cfg.geometry.vmec_file == str(tmp_path / name)


@pytest.mark.parametrize(
    ("extra", "match"),
    [
        ('equilibrium_file = "eq.txt"', "cannot tell the equilibrium format of eq.txt"),
        ('equilibrium_file = "e.h5"\nvmec_file = "w.nc"', "not both"),
    ],
)
def test_equilibrium_file_key_errors(extra: str, match: str, tmp_path: Path) -> None:
    deck = tmp_path / "case.toml"
    text = DECK.format(model="x", path="x", torflux=0.5)
    deck.write_text(text.replace('model = "x"\nvmec_file = "x"', extra))
    with pytest.raises(ValueError, match=match):
        load_runtime_from_toml(deck)


def test_explicit_model_wins_over_the_suffix(tmp_path: Path) -> None:
    deck = tmp_path / "case.toml"
    text = DECK.format(model="gvec", path="x", torflux=0.5)
    deck.write_text(text.replace('vmec_file = "x"', 'equilibrium_file = "state.bin"'))
    assert load_runtime_from_toml(deck)[0].geometry.model == "gvec"


# VMEC growth rates of the QA deck (examples/02_linear_stellarator/case_desc.toml with
# the vmex wout of the same mpol = ntor = 5 equilibrium the DESC and GVEC files fit).
# ky 0.2: 0.067817 x 1.0111, the shift of the end layer on g on the mpol = ntor = 8
# wout of examples/vmec (0.06818 -> 0.06894; ky 0.4 unchanged).
QA_VMEC_GAMMA = {0.2: 0.068570, 0.4: 0.167024}
QA_GAMMA_RTOL = {"desc": 3e-3, "gvec": 3e-3}  # measured: both within 0.1%


# The DESC case (a file alone gives the VMEC growth rates) runs in CI: 10-30 s on a CPU.
@pytest.mark.parametrize(
    "model", ["desc", pytest.param("gvec", marks=pytest.mark.slow)]
)
def test_qa_growth_rates_match_vmec(
    model: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, model, None)  # neither reader needs its package
    import gkx

    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    case = gkx.load(REPO_ROOT / f"examples/02_linear_stellarator/case_{model}.toml")
    scan = gkx.scan(case, list(QA_VMEC_GAMMA))
    for gamma, ref in zip(np.asarray(scan.gamma), QA_VMEC_GAMMA.values()):
        assert gamma == pytest.approx(ref, rel=QA_GAMMA_RTOL[model])


def test_missing_equilibrium_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="nope.h5"):
        convert_equilibrium("desc", tmp_path / "nope.h5", tmp_path)


def test_runtime_routes_desc_and_gvec_through_vmec(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = {}

    def fake(model: str, path: str, cache: Path) -> Path:
        seen["model"] = model
        return DATA / "qa_small_vmec.json"  # unused: the pipeline is stubbed below

    def stub(*, output_path, request):
        seen["vmec_file"] = request.vmec_file
        return Path(output_path)

    monkeypatch.setattr("gkx.geometry.vmec_eik._convert_equilibrium", fake)
    monkeypatch.setattr("gkx.geometry.vmec_eik.generate_vmec_eik_internal", stub)
    monkeypatch.setattr(
        "gkx.geometry.vmec_eik.internal_vmec_backend_available", lambda: True
    )
    for model in ("desc", "gvec"):
        deck = tmp_path / f"{model}.toml"
        deck.write_text(DECK.format(model=model, path=DATA / FILES[model], torflux=0.5))
        cfg, _ = load_runtime_from_toml(deck)
        generate_runtime_vmec_eik(
            replace(cfg), output_path=tmp_path / "g.eik.nc", force=True
        )
        assert seen["model"] == model
        assert seen["vmec_file"].endswith("qa_small_vmec.json")


def test_missing_path_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires an equilibrium file"):
        convert_equilibrium("desc", None, tmp_path)


# ---- Wout signs: B -> -B, left-handed angles, NFP relabelling ----
# stella 85face1/acde68e (PR #266, tests 2g/2h). The gradpar < 0 case (GX PR #35) is
# test_negative_gradpar_is_the_parallel_velocity_reversal in test_terms_fields.py.

_PROFILES = ("bmag", "gradpar", "gds2", "gds22", "gbdrift", "cvdrift", "jacob", "grho")
_ODD = ("gds21", "gbdrift0", "cvdrift0")  # odd in the radial (x) direction
_DECK = """[[species]]
name = "ion"
charge = 1.0
mass = 1.0
density = 1.0
temperature = 1.0
tprim = 3.0
fprim = 1.0
nu = 0.0
kinetic = true
[grid]
Nx = 1
Ny = 4
Nz = 32
Lx = 62.8
Ly = 62.8
boundary = "periodic"
y0 = 5.0
ntheta = 32
[geometry]
model = "vmec"
vmec_file = "{path}"
torflux = 0.5
npol = 1.0
alpha = {alpha}
[physics]
adiabatic_electrons = true
"""


def _read_wout(path):
    import netCDF4 as nc

    with nc.Dataset(path) as d:
        dims = {k: len(v) for k, v in d.dimensions.items()}
        arrays = {
            k: (v.dimensions, np.array(v[:]))
            for k, v in d.variables.items()
            if v.dtype.kind != "S"
        }
    arrays.setdefault("signgs", ((), np.array(-1, dtype=np.int32)))
    return dims, arrays


def _write_wout(wout, path):
    import netCDF4 as nc

    dims, arrays = wout
    with nc.Dataset(path, "w") as d:
        for k, n in dims.items():
            d.createDimension(k, n)
        for k, (shape, value) in arrays.items():
            d.createVariable(k, value.dtype, shape)[:] = value
    return path


def _transform_wout(wout, kind):
    """Rewrite a stellarator-symmetric wout; every case is the same device.

    VMEC basis ``cos/sin(m theta - n zeta)``, ``xn = n nfp``; checked on vmex wouts:
    ``phips = signgs phipf / 2 pi`` and ``sqrt(g) B^zeta = phips (1 + lambda_theta)``.
    ``reverse_b``: every B and flux component negated (|B|, sqrt(g), iota kept).
    ``flip_zeta`` (theta, zeta -> theta, -zeta) and ``flip_theta`` (-> -theta, zeta):
    mode (m, n) -> (m, -n); the angle's covariant and contravariant components,
    sqrt(g), signgs and iota change sign; phi with zeta, chi with theta.
    ``nfp_to_one``: the same xn written with nfp = 1.
    """

    dims, arrays = dict(wout[0]), {k: (s, v.copy()) for k, (s, v) in wout[1].items()}

    def negate(*keys):
        for k in keys:
            if k in arrays:
                arrays[k] = (arrays[k][0], -arrays[k][1])

    def remap(build, only=None):
        for nyq in only or ("", "_nyq"):
            xm, xn = arrays["xm" + nyq][1], arrays["xn" + nyq][1]
            for k, (shape, value) in list(arrays.items()):
                if shape[-1:] == ("mn_mode" + nyq,) and len(shape) == 2:
                    arrays[k] = (shape, build(k, value, xm, xn, nyq))

    def mirror_n(sin_m, sin_m0, lam=1.0):
        def build(k, c, xm, xn, _):
            index = {(a, b): i for i, (a, b) in enumerate(zip(xm, xn))}
            perm = [
                index[(a, -b)] if a > 0 else i for i, (a, b) in enumerate(zip(xm, xn))
            ]
            sign = np.where(xm == 0, sin_m0, sin_m) if k.endswith("s") else 1.0
            return c[:, perm] * sign * (lam if k == "lmns" else 1.0)

        remap(build)

    if kind == "reverse_b":
        negate("bsubumnc", "bsubvmnc", "bsubsmns", "bsupumnc", "bsupvmnc", "currumnc")
        negate("currvmnc", "phi", "phipf", "phips", "chi", "chipf", "buco", "bvco")
    elif kind == "flip_zeta":
        mirror_n(1.0, -1.0)
        negate("gmnc", "bsubvmnc", "bsupvmnc", "currvmnc", "bvco", "signgs", "iotas")
        negate("iotaf")
        negate("phi", "phipf")
    elif kind == "flip_theta":
        mirror_n(-1.0, 1.0, lam=-1.0)
        negate("gmnc", "bsubumnc", "bsupumnc", "currumnc", "buco", "signgs", "iotas")
        negate("iotaf")
        negate("phips", "chi", "chipf")
    elif kind == "nfp_to_one":
        nfp = int(arrays["nfp"][1])
        for nyq, dim, ntor in (("", "mn_mode", "ntor"), ("_nyq", "mn_mode_nyq", None)):
            xm, xn = arrays["xm" + nyq][1], arrays["xn" + nyq][1]
            nmax = int(np.abs(xn).max())
            modes = [(0, n) for n in range(nmax + 1)] + [
                (m, n)
                for m in range(1, int(xm.max()) + 1)
                for n in range(-nmax, nmax + 1)
            ]
            old = {(a, b): i for i, (a, b) in enumerate(zip(xm, xn))}
            dims[dim] = len(modes)

            def build(k, c, _xm, _xn, _nyq, modes=modes, old=old):
                out = np.zeros((c.shape[0], len(modes)))
                for j, mn in enumerate(modes):
                    if mn in old:
                        out[:, j] = c[:, old[mn]]
                return out

            remap(build, only=(nyq,))
            arrays["xm" + nyq] = ((dim,), np.array([m for m, _ in modes], float))
            arrays["xn" + nyq] = ((dim,), np.array([n for _, n in modes], float))
            if ntor:
                arrays["ntor"] = ((), np.array(nmax * 1, dtype=np.int32))
                arrays["mnmax"] = ((), np.array(len(modes), dtype=np.int32))
            else:
                arrays["mnmax_nyq"] = ((), np.array(len(modes), dtype=np.int32))
        assert nfp > 1
        arrays["nfp"] = ((), np.array(1, dtype=np.int32))
    return dims, arrays


def _synthetic_wout(path):
    """Helically shaped large-aspect torus (nfp = 3, sheared iota) via write_wout."""

    from gkx.geometry.vmec_eik import write_wout

    r0, nfp, delta = 6.0, 3, 0.08

    def sample(fields, s, th, ze):
        r = np.sqrt(s)[:, None, None] * np.ones((1, len(th), len(ze)))
        T, Zt = th[None, :, None], ze[None, None, :]
        helix = T - nfp * Zt
        R = r0 + r * np.cos(T) + delta * r * np.cos(helix)
        full = dict(
            R=R,
            Z=r * np.sin(T) - delta * r * np.sin(helix),
            lam=0.05 * r * np.sin(helix),
            B=r0 / R,
            Bu=r**2 * (0.42 + 0.25 * s[:, None, None]) / r0 + 0 * R,
            Bv=r0 + 0 * R,
        )
        return {k: full[k] for k in fields}

    return write_wout(
        path,
        nfp=nfp,
        mpol=3,
        ntor=2,
        ns=12,
        sample=sample,
        iota=lambda s: 0.42 + 0.25 * s,
        pres=lambda s: 0 * s,
        phiedge=np.pi,
        aminor=1.0,
        raxis=r0,
    )


@pytest.fixture(scope="module", params=["synthetic", "vmex_qhs"])
def wout_route(request, tmp_path_factory):
    """A wout from GKX's writer and one from vmex. DESC and GVEC files reach the same
    reader through a wout; their B -> -B and NFP -> 1 cases are in
    ``test_equilibrium_files.py`` and ``test_geometry.py``."""

    from support.paths import REPO_ROOT

    if request.param == "synthetic":
        tmp = tmp_path_factory.mktemp(request.param)
        return _read_wout(_synthetic_wout(tmp / "wout_synthetic.nc"))
    path = REPO_ROOT / "examples" / "vmec" / "wout_NuhrenbergZille_1988_QHS.nc"
    if not path.is_file():
        pytest.skip("solve examples/vmec/input.NuhrenbergZille_1988_QHS with vmex")
    return _read_wout(path)


def _flux_tube(wout, alpha, tmp_path, name):
    import netCDF4 as nc

    from gkx.geometry.vmec_eik import generate_runtime_vmec_eik
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    path = _write_wout(wout, tmp_path / f"wout_{name}.nc")
    deck = tmp_path / f"{name}.toml"
    deck.write_text(_DECK.format(path=path, alpha=alpha))
    cfg, _ = load_runtime_from_toml(deck)
    out = generate_runtime_vmec_eik(
        cfg, output_path=tmp_path / f"{name}.eik.nc", force=True
    )
    with nc.Dataset(out) as d:
        tube = {k: np.ravel(np.asarray(d[k][:])) for k in _PROFILES + _ODD + ("theta",)}
        tube |= {k: float(d[k][:]) for k in ("q", "shat")}
    return tube


@pytest.mark.parametrize("kind", ["reverse_b", "flip_zeta", "flip_theta", "nfp_to_one"])
def test_wout_field_reversal_and_handedness_keep_the_flux_tube(
    wout_route, kind, tmp_path
):
    """The same device in four disguises gives the same flux tube.

    Field line alpha = 0.4 (no stellarator symmetry about its centre), s = 0.5.
    ``flip_zeta``/``nfp_to_one``: identical arrays (same field line and angle theta).
    ``flip_theta`` read at -alpha (alpha = theta - iota zeta changes sign): the
    same line traversed backwards, every array reversed in z, gradpar > 0.
    ``reverse_b`` (Phi, chi, all B and J components negated): even arrays equal,
    gds21, gbdrift0, cvdrift0 negated, the x -> -x mirror that GKX uses for a
    reversed field (#332). Before the reader took psi_t = signgs * phi, a
    left-handed wout (signgs = +1) was read as a reversed field (odd arrays negated).
    """

    if kind == "nfp_to_one" and int(wout_route[1]["nfp"][1]) == 1:
        pytest.skip("already nfp = 1")
    base = _flux_tube(wout_route, 0.4, tmp_path, "base")
    alpha = -0.4 if kind == "flip_theta" else 0.4
    got = _flux_tube(_transform_wout(wout_route, kind), alpha, tmp_path, kind)
    np.testing.assert_allclose(
        [got["q"], got["shat"]], [base["q"], base["shat"]], rtol=1e-10
    )
    assert np.all(got["gradpar"] > 0.0)
    if kind == "flip_theta":
        np.testing.assert_allclose(got["theta"], -base["theta"][::-1], atol=1e-14)
    for name in _PROFILES + _ODD:
        want = base[name][::-1] if kind == "flip_theta" else base[name]
        if kind == "reverse_b" and name in _ODD:
            want = -want
        scale = np.abs(want).max()
        assert np.abs(got[name] - want).max() < 1e-9 * scale, name
    if kind != "flip_theta":  # the field line is not up-down symmetric
        assert (
            np.abs(base["gds21"] + base["gds21"][::-1]).max()
            > 1e-3 * np.abs(base["gds21"]).max()
        )


def test_vmex_in_memory_route_reads_signgs_as_the_wout_reader_does():
    """The in-memory vmex route takes the same edge flux, signgs * phi / 2 pi, with
    no signgs read as -1, so a left-handed vmex state is not a reversed field."""

    from types import SimpleNamespace

    from gkx.geometry.vmec_boozer_core import _resolve_reference_scales

    def edge(**wout):
        scales = _resolve_reference_scales(
            SimpleNamespace(Aminor_p=1.0, phi=np.array([0.0, 2.0 * np.pi]), **wout),
            reference_length=None,
            reference_b=None,
        )
        return scales.edge_toroidal_flux_over_2pi, scales.magnetic_field

    assert edge(signgs=-1) == edge() == (-1.0, 2.0)
    assert edge(signgs=1) == (1.0, 2.0)


def test_infer_root_theta_closed_interval_metadata_and_open_vs_closed_grids(
    tmp_path: Path,
) -> None:
    """Closed [-pi, +pi] root-level eik files trim 49 -> 48 while open
    endpoint=False grids stay open (Nz = 48 and 96)."""

    from netCDF4 import Dataset

    def _write_root_eik(
        path: Path,
        theta: np.ndarray,
        *,
        explicit_flag: bool,
        constant_profiles: bool = False,
    ) -> None:
        with Dataset(path, "w") as ds:
            ds.createDimension("z", theta.size)
            ds.createVariable("theta", "f8", ("z",))[:] = theta
            if constant_profiles:
                ds.createVariable("bmag", "f8", ("z",))[:] = np.ones_like(theta)
                ds.createVariable("gds2", "f8", ("z",))[:] = np.full_like(theta, 1.5)
                ds.createVariable("gds21", "f8", ("z",))[:] = np.zeros_like(theta)
            else:
                ds.createVariable("bmag", "f8", ("z",))[:] = 1.0 + 0.2 * np.sin(
                    theta + 0.37
                )
                ds.createVariable("gds2", "f8", ("z",))[:] = 1.5 + 0.5 * np.sin(
                    theta + 0.9
                )
                ds.createVariable("gds21", "f8", ("z",))[:] = -0.02 + 0.4 * np.cos(
                    theta + 0.2
                )
            ds.createVariable("gradpar", "f8", ("z",))[:] = np.full_like(theta, 0.066)
            ds.createVariable("grho", "f8", ("z",))[:] = np.ones_like(theta)
            ds.createVariable("gds22", "f8", ("z",))[:] = np.full_like(theta, 0.04)
            for name in ("gbdrift", "gbdrift0", "cvdrift", "cvdrift0"):
                ds.createVariable(name, "f8", ("z",))[:] = np.zeros_like(theta)
            ds.createVariable("drhodpsi", "f8").assignValue(1.0)
            ds.createVariable("shat", "f8").assignValue(0.02)
            ds.createVariable("q", "f8").assignValue(2.4)
            ds.createVariable("Rmaj", "f8").assignValue(1.0)
            if explicit_flag:
                ds.createVariable("theta_closed_interval", "i4").assignValue(1)

    closed_theta = np.linspace(-np.pi, np.pi, 49)
    for idx, explicit_flag in enumerate((True, False)):
        path = tmp_path / f"closed_{idx}.eik.nc"
        _write_root_eik(path, closed_theta, explicit_flag=explicit_flag)
        geom = load_imported_geometry_netcdf(path)
        assert geom.theta_closed_interval is True
        adjusted = apply_geometry_grid_defaults(geom, _LINKED_GRID)
        assert adjusted.Nz == 48
        assert adjusted.z_min == pytest.approx(-np.pi)
        assert adjusted.z_max == pytest.approx(np.pi)

    for n_open in (48, 96):
        open_path = tmp_path / f"open_{n_open}.eik.nc"
        _write_root_eik(
            open_path,
            np.linspace(-np.pi, np.pi, n_open, endpoint=False),
            explicit_flag=False,
            constant_profiles=True,
        )
        open_geom = load_imported_geometry_netcdf(open_path)
        assert open_geom.theta_closed_interval is False
        open_adjusted = apply_geometry_grid_defaults(
            open_geom, replace(_LINKED_GRID, Nz=n_open)
        )
        assert open_adjusted.Nz == n_open

    # Cached VMEC eik files without theta_closed_interval are not reused.
    from dataclasses import asdict
    import hashlib
    import json
    from gkx.geometry.vmec_eik import (
        _EIK_CACHE_VERSION,
        _is_reusable_vmec_eik_cache,
        build_vmec_geometry_request,
        default_vmec_eik_output_path,
    )

    legacy_cache = tmp_path / "legacy_cache.eik.nc"
    fresh_cache = tmp_path / "fresh_cache.eik.nc"
    _write_minimal_eik_cache(legacy_cache, include_closed_flag=False)
    _write_minimal_eik_cache(fresh_cache, include_closed_flag=True)
    assert _is_reusable_vmec_eik_cache(legacy_cache) is False
    assert _is_reusable_vmec_eik_cache(fresh_cache) is True

    # A cache file under an unversioned key is not reused even if it contains
    # theta_closed_interval, because the default cache key includes eik_cache_version.
    assert _EIK_CACHE_VERSION == 4
    cfg = _vmec_runtime_cfg(tmp_path, geometry_file=None)
    request = build_vmec_geometry_request(cfg)
    vmec_path = Path(request.vmec_file).resolve()
    stat = vmec_path.stat()
    unversioned_payload = {
        **asdict(request),
        "vmec_file": str(vmec_path),
        "vmec_size": stat.st_size,
        "vmec_mtime_ns": stat.st_mtime_ns,
    }
    unversioned_digest = hashlib.sha256(
        json.dumps(unversioned_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    cache_dir = tmp_path / "vmec_eik_cache"
    cache_dir.mkdir()
    stem = vmec_path.stem.removeprefix("wout_")
    unversioned_cache = cache_dir / f"{stem}_{unversioned_digest}.eik.nc"
    _write_minimal_eik_cache(unversioned_cache, include_closed_flag=True)
    with pytest.MonkeyPatch.context() as mp:
        patch_attrs(
            mp,
            "gkx.geometry.vmec_eik",
            user_cache_directory=lambda _name: cache_dir,
            internal_vmec_backend_available=lambda: True,
        )
        versioned_path = default_vmec_eik_output_path(request)
        assert versioned_path != unversioned_cache
        mock_gen = MagicMock(return_value=versioned_path.resolve())
        patch_attrs(mp, "gkx.geometry.vmec_eik", generate_vmec_eik_internal=mock_gen)
        out = generate_runtime_vmec_eik(cfg)
    assert out == versioned_path.resolve()
    mock_gen.assert_called_once()
    assert Path(mock_gen.call_args.kwargs["output_path"]) == versioned_path.resolve()


def test_linked_and_fix_aspect_cuts_enforce_endpoint_symmetry_without_warnings() -> (
    None
):
    """Linked and fix-aspect cuts accept symmetric endpoints with exact x0=y0
    and reject asymmetric endpoints with ValueError and zero RuntimeWarnings."""

    import warnings
    from gkx.geometry.imported_vmec import (
        _vmec_flux_tube_cut_kind,
        _vmec_line_samples,
        _aspect_cut_candidates,
        _FluxTubeCutRequest,
    )

    assert _vmec_flux_tube_cut_kind(SimpleNamespace(boundary="linked")) == "linked"
    assert _vmec_flux_tube_cut_kind(SimpleNamespace(boundary="fix aspect")) == "aspect"
    assert (
        _vmec_flux_tube_cut_kind(SimpleNamespace(boundary="exact periodic")) == "gds21"
    )
    assert (
        _vmec_flux_tube_cut_kind(SimpleNamespace(boundary="continuous drifts"))
        == "gbdrift0"
    )
    assert _vmec_flux_tube_cut_kind(SimpleNamespace(boundary="periodic")) == "none"

    theta = np.linspace(-2.0, 2.0, 17)
    sym_geo = _mock_geo_for_cut(theta, gds21=theta.copy())
    sym_geo.alpha = 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        theta_aspect, arr_aspect = _cut(
            theta, sym_geo, flux_tube_cut="aspect", jtwist_in=1, y0=1.0, x0=1.0
        )
        theta_linked, _arr_linked = _cut(
            theta, sym_geo, ntheta=theta.size, flux_tube_cut="linked"
        )
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert theta_aspect[-1] == pytest.approx(1.0, abs=1.0e-6)
    assert arr_aspect["bmag"][-1] == pytest.approx(arr_aspect["bmag"][0], rel=1.0e-12)
    np.testing.assert_allclose(theta_linked, theta)

    # Zero gds22 returns no aspect cut candidates cleanly.
    zero_geo = _mock_geo_for_cut(theta, gds21=theta.copy())
    zero_geo.gds22 = np.zeros_like(theta)[None, None, :]
    empty = _aspect_cut_candidates(
        theta,
        _vmec_line_samples(zero_geo),
        zero_geo,
        _FluxTubeCutRequest("aspect", None, 0, 1.0, 1.0, 1, None),
    )
    assert empty.size == 0

    # Asymmetric bmag, gds2, or gds22 must raise ValueError for linked, aspect,
    # and continuous-drifts (gbdrift0) cuts, while emitting zero RuntimeWarnings.
    for cut_kind in ("aspect", "linked", "gbdrift0"):
        asym_geo = _mock_geo_for_cut(
            theta,
            gds21=theta.copy(),
            gbdrift0=theta - 0.75 if cut_kind == "gbdrift0" else None,
        )
        asym_geo.alpha = np.pi / 8.0
        asym_geo.gds2 = np.linspace(1.0, 2.5, theta.size)[None, None, :]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match="stellarator-symmetric") as exc_info:
                _cut(
                    theta,
                    asym_geo,
                    ntheta=theta.size,
                    flux_tube_cut=cut_kind,
                    jtwist_in=1 if cut_kind == "aspect" else None,
                )
        assert "exact periodic" not in str(exc_info.value)
        assert 'boundary="periodic"' in str(exc_info.value)
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]

    # Odd-parity gds21 check: constant gds21 offset cancels in the aspect-cut
    # jump while leaving gds21 asymmetric at the endpoints (L=-0.005, R=0.995).
    for cut_kind in ("aspect", "linked"):
        offset_geo = _mock_geo_for_cut(theta, gds21=0.5 * theta + 0.495)
        offset_geo.s_hat_input = 1.0
        offset_geo.alpha = 0.25
        with pytest.raises(ValueError, match="gds21="):
            _cut(
                theta,
                offset_geo,
                ntheta=theta.size,
                flux_tube_cut=cut_kind,
                jtwist_in=1 if cut_kind == "aspect" else None,
                y0=1.0,
                x0=1.0,
            )

    # Equal-sign non-zero gds21 offset also raises ValueError.
    equal_sign_geo = _mock_geo_for_cut(theta, gds21=np.full_like(theta, 0.5))
    equal_sign_geo.s_hat_input = 1.0
    with pytest.raises(ValueError, match="gds21=") as exc_info:
        _cut(theta, equal_sign_geo, ntheta=theta.size, flux_tube_cut="linked")
    assert "gds22=" not in str(exc_info.value)

    # Endpoint-max scaling for gds22 catches large relative endpoint ratios even
    # when the interior maximum of gds22 is O(1) and gds21 is strictly odd.
    t_g22 = np.linspace(-1.0, 1.0, 33)
    for cut_kind in ("aspect", "linked"):
        gds22_ratio_geo = _mock_geo_for_cut(t_g22, gds21=0.005 * t_g22)
        gds22_ratio_geo.alpha = 0.25
        gds22_ratio_geo.s_hat_input = 1.0
        gds22_ratio_geo.gds2 = (2.0 + 0.25 * t_g22**2)[None, None, :]
        gds22_ratio_geo.gds22 = (1.0 - 0.995 * t_g22**2 - 0.00495 * t_g22)[
            None, None, :
        ]
        with pytest.raises(ValueError, match="gds22=") as exc_info:
            _cut(
                t_g22,
                gds22_ratio_geo,
                ntheta=t_g22.size,
                flux_tube_cut=cut_kind,
                jtwist_in=1 if cut_kind == "aspect" else None,
                y0=21.0,
                x0=21.0,
            )
        msg = str(exc_info.value)
        assert "gds21=" not in msg
        assert "bmag=" not in msg
        assert "gds2=" not in msg

    # Symmetric alpha=0 tubes near shear reversal (including s_hat=1e-13 where
    # gds22 ~ 1e-26 > 1e-30) pass without false refusal.
    for s_hat in (1.0e-6, 1.0e-7, 1.0e-13):
        near_rev_geo = _mock_geo_for_cut(theta, gds21=s_hat * theta)
        near_rev_geo.alpha = 0.0
        near_rev_geo.s_hat_input = s_hat
        near_rev_geo.gds22 = np.full_like(theta, s_hat**2)[None, None, :]
        _cut(theta, near_rev_geo, ntheta=theta.size, flux_tube_cut="linked")

    # Exact zero shear (gds22 = 0 or <= 1e-30, gds21 ~ 1e-14 noise) passes cleanly.
    for tiny_gds22 in (0.0, 1.0e-32):
        zero_shear_geo = _mock_geo_for_cut(theta, gds21=np.full_like(theta, 1.0e-14))
        zero_shear_geo.alpha = 0.0
        zero_shear_geo.s_hat_input = 0.0
        zero_shear_geo.gds22 = np.full_like(theta, tiny_gds22)[None, None, :]
        _cut(theta, zero_shear_geo, ntheta=theta.size, flux_tube_cut="linked")

    # Zero-offset symmetric control (gds21 = 0.5 * theta) passes both aspect and linked.
    sym_cross_geo = _mock_geo_for_cut(theta, gds21=0.5 * theta)
    sym_cross_geo.s_hat_input = 1.0
    theta_sym_aspect, _ = _cut(
        theta,
        sym_cross_geo,
        ntheta=theta.size,
        flux_tube_cut="aspect",
        jtwist_in=1,
        y0=1.0,
        x0=1.0,
    )
    assert theta_sym_aspect[-1] == pytest.approx(1.0, abs=1.0e-6)
    _cut(theta, sym_cross_geo, ntheta=theta.size, flux_tube_cut="linked")


@pytest.mark.integration
@pytest.mark.slow
def test_vmec_fix_aspect_and_linked_symmetry_and_nz_trim(
    tmp_path: Path,
) -> None:
    """LP-QA symmetric field lines (alpha=0 and alpha=-iota*pi/nfp) succeed with
    x0=y0, Nz=48, and <1e-12 end mismatch; asymmetric alpha raises ValueError
    for both fix aspect and linked boundaries with zero RuntimeWarnings."""

    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    import warnings
    import vmex
    from scipy.interpolate import InterpolatedUnivariateSpline
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry.imported_vmec import generate_vmec_eik_internal
    from gkx.geometry.vmec_boozer_core import load_solved_vmex_case
    from gkx.operators.linear.cache_builder import LinearParams, build_linear_cache

    _inp, _state, _rt, wout = load_solved_vmex_case("LandremanPaul2021_QA_lowres")
    wout_path = tmp_path / "wout_lpqa.nc"
    vmex.core.wout.write_wout(wout_path, wout)

    ns = len(wout.iotas)
    s_half = (np.arange(1, ns, dtype=float) - 0.5) / float(ns - 1)
    iota_s05 = float(
        InterpolatedUnivariateSpline(s_half, np.asarray(wout.iotas[1:], dtype=float))(
            0.5
        )
    )
    alpha_sym2 = -iota_s05 * np.pi / float(wout.nfp)

    def _make_req(s: float, alpha: float, boundary: str) -> SimpleNamespace:
        return SimpleNamespace(
            vmec_file=str(wout_path),
            torflux=s,
            alpha=alpha,
            npol=3.0,
            npol_min=None,
            ntheta=48,
            boundary=boundary,
            y0=21.0,
            x0=None,
            jtwist=None,
            which_crossing=None,
            beta=0.0,
            betaprim=None,
            isaxisym=False,
            include_shear_variation=False,
            include_pressure_variation=False,
            dens=[1.0],
            temp=[1.0],
            tprim=[2.49],
            fprim=[0.8],
        )

    for s, alpha in ((0.3, 0.0), (0.5, 0.0), (0.5, alpha_sym2)):
        eik_path = tmp_path / f"lpqa_sym_s{s}_a{alpha:.3f}.eik.nc"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            generate_vmec_eik_internal(
                output_path=eik_path, request=_make_req(s, alpha, "fix aspect")
            )
        assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
        geom = load_imported_geometry_netcdf(eik_path)
        assert geom.theta_closed_interval is True
        for name in ("bmag_profile", "gds2_profile", "gds22_profile"):
            arr = np.asarray(getattr(geom, name), dtype=float)
            assert abs(arr[-1] - arr[0]) / max(np.max(np.abs(arr)), 1.0e-12) < 1.0e-12
        grid_cfg = GridConfig(
            Nx=32, Ny=32, Nz=48, Lx=131.95, Ly=131.95, boundary="fix aspect", y0=21.0
        )
        adj = apply_geometry_grid_defaults(geom, grid_cfg)
        assert adj.Nz == 48
        assert adj.Lx == pytest.approx(2.0 * np.pi * 21.0, rel=2.0e-3)
        sgrid = build_spectral_grid(adj)
        cache = build_linear_cache(sgrid, geom, LinearParams(), Nl=2, Nm=3)
        assert cache.jtwist == adj.jtwist
        np.testing.assert_allclose(
            np.asarray(cache.kx), np.asarray(sgrid.kx), rtol=1.0e-12, atol=1.0e-14
        )

    # Symmetric linked and continuous-drifts tubes also succeed cleanly.
    for boundary in ("linked", "continuous drifts"):
        sym_path = tmp_path / f"lpqa_{boundary.replace(' ', '_')}_sym.eik.nc"
        generate_vmec_eik_internal(
            output_path=sym_path, request=_make_req(0.5, 0.0, boundary)
        )
        assert load_imported_geometry_netcdf(sym_path).theta_closed_interval is True

    # Asymmetric field lines must raise ValueError for fix aspect, linked,
    # and continuous drifts.
    for alpha in (np.pi / 8.0, 3.0 * np.pi / 8.0):
        for boundary in ("fix aspect", "linked", "continuous drifts"):
            out_path = tmp_path / f"lpqa_asym_{boundary}_{alpha:.3f}.eik.nc"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with pytest.raises(ValueError, match="stellarator-symmetric"):
                    generate_vmec_eik_internal(
                        output_path=out_path, request=_make_req(0.3, alpha, boundary)
                    )
            assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]


def test_flux_surface_boozer_geometry_phi_derivatives_match_analytic_3d_modes() -> None:
    """3-D Boozer dR/dphi and dnu/dphi must use the exact trig basis for D1 and D2."""

    from gkx.geometry.vmec_boozer_derivatives import (
        _flux_surface_boozer_geometry,
        _flux_surface_grid,
        _flux_surface_hngc_averages,
        _hngc_mode_corrections,
        _fieldline_metric_geometry,
    )
    from gkx.geometry.vmec_state_controls import (
        _fieldline_scalar_profiles,
        _sample_fieldline_boozer_state,
    )

    xm_b = np.array([0, 1, 0, 1, 1], dtype=float)
    xn_b = np.array([0, 0, 3, 3, -3], dtype=float)
    rmnc_b = np.array([[3.0, 0.25, 0.14, 0.06, -0.04]], dtype=float)
    zmns_b = np.array([[0.0, 0.28, -0.11, 0.05, 0.03]], dtype=float)
    numns_b = np.array([[0.0, 0.04, 0.07, -0.03, 0.02]], dtype=float)
    gmnc_b = np.array([[-2.4, 0.22, -0.15, 0.08, -0.05]], dtype=float)
    lambmnc_b = np.array([[0.0, 0.18, -0.12, 0.07, -0.03]], dtype=float)

    grid = _flux_surface_grid(res_theta=65, res_phi=65)
    geom = _flux_surface_boozer_geometry(
        xm_b=xm_b,
        xn_b=xn_b,
        flipit=False,
        lambmnc_b=lambmnc_b,
        rmnc_b=rmnc_b,
        zmns_b=zmns_b,
        numns_b=numns_b,
        gmnc_b=gmnc_b,
        grid=grid,
    )
    eps = 1.0e-6
    grid_p = SimpleNamespace(
        theta_b_2d=grid.theta_b_2d,
        phi_b_2d=grid.phi_b_2d + eps,
        theta_b_grid=grid.theta_b_grid,
        phi_b_grid=grid.phi_b_grid,
    )
    grid_m = SimpleNamespace(
        theta_b_2d=grid.theta_b_2d,
        phi_b_2d=grid.phi_b_2d - eps,
        theta_b_grid=grid.theta_b_grid,
        phi_b_grid=grid.phi_b_grid,
    )
    gp = _flux_surface_boozer_geometry(
        xm_b=xm_b,
        xn_b=xn_b,
        flipit=False,
        lambmnc_b=lambmnc_b,
        rmnc_b=rmnc_b,
        zmns_b=zmns_b,
        numns_b=numns_b,
        gmnc_b=gmnc_b,
        grid=grid_p,
    )
    gm = _flux_surface_boozer_geometry(
        xm_b=xm_b,
        xn_b=xn_b,
        flipit=False,
        lambmnc_b=lambmnc_b,
        rmnc_b=rmnc_b,
        zmns_b=zmns_b,
        numns_b=numns_b,
        gmnc_b=gmnc_b,
        grid=grid_m,
    )
    d_r_fd = (gp.R_b - gm.R_b) / (2.0 * eps)
    d_nu_fd = (gp.nu_b - gm.nu_b) / (2.0 * eps)
    np.testing.assert_allclose(geom.d_R_b_d_phi_b, d_r_fd, rtol=1.0e-7, atol=1.0e-9)
    np.testing.assert_allclose(geom.d_nu_b_d_phi_b, d_nu_fd, rtol=1.0e-7, atol=1.0e-9)

    def const(value: float):
        return lambda x: np.full_like(np.asarray(x), value, dtype=float)

    iota_irrat = 0.5591887686
    vs = SimpleNamespace(
        phiedge=2.0 * np.pi * 0.15,
        Aminor_p=0.35,
        nfp=3,
        raxis_cc=np.array([3.0]),
        mnbooz=int(xm_b.size),
        mboz=1,
        nboz=0,
        xm_b=xm_b,
        xn_b=xn_b,
        rmnc_b=[const(v) for v in rmnc_b[0]],
        zmns_b=[const(v) for v in zmns_b[0]],
        numns_b=[const(v) for v in numns_b[0]],
        d_rmnc_b_d_s=[const(0.1 * v) for v in rmnc_b[0]],
        d_zmns_b_d_s=[const(0.1 * v) for v in zmns_b[0]],
        d_numns_b_d_s=[const(0.0) for _ in numns_b[0]],
        gmnc_b=[const(v) for v in gmnc_b[0]],
        bmnc_b=[const(v) for v in (1.0, 0.08, -0.06, 0.04, -0.02)],
        d_bmnc_b_d_s=[const(0.0) for _ in xm_b],
        Gfun=const(-2.4),
        Ifun=const(0.05),
        iota=const(iota_irrat),
        d_iota_d_s=const(-0.12),
        d_pressure_d_s=const(-1.0e4),
    )
    scalars = _fieldline_scalar_profiles(
        vs, s_val=0.5, alpha=0.0, iota_input=None, s_hat_input=None
    )
    theta_erg = np.linspace(-150.0 * np.pi, 150.0 * np.pi, 30001)
    samples = _sample_fieldline_boozer_state(
        vs, scalars, theta1d=theta_erg, isaxisym=False
    )
    hngc = _hngc_mode_corrections(scalars, samples)
    metric_geom = _fieldline_metric_geometry(scalars, samples)
    d1, d2 = _flux_surface_hngc_averages(
        xm_b=xm_b,
        xn_b=xn_b,
        flipit=False,
        lambmnc_b=hngc.lambmnc_b,
        rmnc_b=rmnc_b,
        zmns_b=zmns_b,
        numns_b=numns_b,
        gmnc_b=gmnc_b,
        res_theta=129,
        res_phi=129,
    )
    inv_g = 1.0 / metric_geom.alpha_gradients.g_sup_psi_psi[0, 0]
    lam = hngc.lambda_b[0, 0]
    d1_erg = float(np.mean(inv_g))
    d2_erg = float(np.mean(lam * inv_g))
    assert d1 == pytest.approx(d1_erg, rel=2.0e-3)
    assert d2 == pytest.approx(d2_erg, rel=5.0e-3)


def _synthetic_3d_boozer_output(
    *,
    d_iota_ds: float = -0.15,
    pressure_slope: float = -2.5e5,
) -> tuple[dict[str, jnp.ndarray], SimpleNamespace, SimpleNamespace, SimpleNamespace]:
    """Build a synthetic 3-D stellarator Boozer output bundle for bridge tests."""

    from gkx.geometry.vmec_boozer_core import _BoozerCoreRequest, _ReferenceScales

    ns_b = 5
    s_half = jnp.asarray((np.arange(ns_b) + 0.5) / float(ns_b), dtype=jnp.float64)
    ds = s_half - 0.5
    xm_b = jnp.asarray([0, 1, 0, 1, 1], dtype=jnp.int32)
    xn_b = jnp.asarray([0, 0, 3, 3, -3], dtype=jnp.int32)

    bmnc_base = jnp.asarray([1.0, 0.08, -0.07, 0.05, -0.03], dtype=jnp.float64)
    rmnc_base = jnp.asarray([3.0, 0.24, 0.12, 0.05, -0.03], dtype=jnp.float64)
    zmns_base = jnp.asarray([0.0, 0.26, -0.10, 0.04, 0.02], dtype=jnp.float64)
    pmns_base = jnp.asarray([0.0, -0.03, -0.05, 0.02, -0.01], dtype=jnp.float64)
    gmnc_base = jnp.asarray([-2.4, 0.35, -0.28, 0.18, -0.12], dtype=jnp.float64)

    bmnc_b = bmnc_base[None, :] + ds[:, None] * jnp.asarray(
        [0.04, 0.02, -0.02, 0.01, -0.01], dtype=jnp.float64
    )
    rmnc_b = rmnc_base[None, :] + ds[:, None] * jnp.asarray(
        [0.0, 0.25, 0.08, 0.03, -0.02], dtype=jnp.float64
    )
    zmns_b = zmns_base[None, :] + ds[:, None] * jnp.asarray(
        [0.0, 0.25, -0.06, 0.02, 0.01], dtype=jnp.float64
    )
    pmns_b = pmns_base[None, :] + ds[:, None] * jnp.zeros((1, 5), dtype=jnp.float64)
    gmnc_b = gmnc_base[None, :] + ds[:, None] * jnp.zeros((1, 5), dtype=jnp.float64)
    iota_b = 0.559 + d_iota_ds * ds
    buco_b = jnp.full((ns_b,), 0.04, dtype=jnp.float64)
    bvco_b = jnp.full((ns_b,), -2.4, dtype=jnp.float64)
    jlist = jnp.arange(2, ns_b + 2, dtype=jnp.int32)

    out = {
        "ixm_b": xm_b,
        "ixn_b": xn_b,
        "bmnc_b": bmnc_b,
        "rmnc_b": rmnc_b,
        "zmns_b": zmns_b,
        "pmns_b": pmns_b,
        "gmnc_b": gmnc_b,
        "iota_b": iota_b,
        "buco_b": buco_b,
        "bvco_b": bvco_b,
        "jlist": jlist,
    }
    req = _BoozerCoreRequest(
        ntheta=64,
        mboz=21,
        nboz=21,
        base_Rcos=jnp.zeros((ns_b + 1, 2), dtype=jnp.float64),
        ns_full=ns_b + 1,
        surface_index=3,
        torflux=0.5,
        npol=1,
    )
    scales = _ReferenceScales(
        length=0.35,
        magnetic_field=1.2,
        edge_toroidal_flux_over_2pi=-0.0735,
    )
    ns_pres = 21
    s_pres = (np.arange(1, ns_pres) - 0.5) / float(ns_pres - 1)
    pres = np.concatenate([[0.0], pressure_slope * (s_pres - 1.0)])
    wout = SimpleNamespace(pres=pres)
    return out, req, scales, wout


def _synthetic_tube(ntheta: int, alpha: float, iota_shift=0.0, data=None) -> dict:
    """Core profiles of the synthetic nfp=3 equilibrium on one poloidal turn."""

    from gkx.geometry.vmec_boozer_core import _core_mapping_from_boozer_output

    out, req, scales, wout = data or _synthetic_3d_boozer_output(pressure_slope=-4.0e5)
    return _core_mapping_from_boozer_output(
        {**out, "iota_b": out["iota_b"] + iota_shift},
        replace(req, ntheta=ntheta),
        scales,
        wout=wout,
        alpha=alpha,
        surface_stencil_width=None,
        surface_indices=None,
    )


def test_vmec_boozer_tube_is_differentiable_at_a_symmetric_half_tube() -> None:
    """``jax.grad`` matches central differences to second order in the step.

    On the half tube, alpha = -iota pi / nfp, |B| is even about theta = 0, where
    the tube has a point. An arc-length map sampled on the tube's own points and
    inverted by linear interpolation moves that point across an interpolation
    knot when iota changes, which puts a kink in the profiles at this iota.
    """

    alpha = -0.559 * np.pi / 3.0  # iota of the middle surface, nfp = 3
    # built outside: under jit the mode table must be a constant
    data = _synthetic_3d_boozer_output(pressure_slope=-4.0e5)

    def observable(shift):
        tube = _synthetic_tube(16, alpha, shift, data)
        weight = 1.0 + jnp.cos(tube["theta"]) + 0.5 * jnp.sin(tube["theta"])
        return sum(jnp.sum(weight * tube[name]) for name in ("bmag", "gds2", "cvdrift"))

    gradient = float(jax.grad(observable)(0.0))
    traced = float(jax.jit(jax.grad(observable))(0.0))
    assert traced == pytest.approx(gradient, rel=by_precision(1.0e-10, 1.0e-3))

    def error(step: float) -> float:
        central = (observable(step) - observable(-step)) / (2.0 * step)
        return abs(float(central) / gradient - 1.0)

    large, small = by_precision((1.0e-4, 1.0e-5), (3.0e-3, 1.0e-3))
    assert error(large) < by_precision(1.0e-4, 5.0e-2)
    # second order in the step; float32 rounding hides the order
    assert error(small) < by_precision(error(large) / 50.0, 6.0e-3)


def test_vmec_boozer_tube_does_not_depend_on_points_per_turn() -> None:
    """Coarse and fine tubes agree where they share points, and |B| is exact."""

    alpha = 0.25
    fine = _synthetic_tube(96, alpha)
    names = ("bmag", "bgrad", "jacobian", "gds2", "gds21", "gds22", "grho")
    names += ("cvdrift", "gbdrift", "cvdrift0", "gradpar")
    for ntheta in (16, 48):
        coarse = _synthetic_tube(ntheta, alpha)
        for name in names:
            expected = np.asarray(fine[name])[:: 96 // ntheta]
            np.testing.assert_allclose(
                np.asarray(coarse[name]),
                expected,
                rtol=0.0,
                atol=by_precision(1.0e-10, 1.0e-4) * np.abs(expected).max(),
                err_msg=f"{name} at {ntheta} points per turn",
            )

    # Independent reference: arc length by a fine NumPy trapezoid sum.
    out, _req, _scales, _wout = _synthetic_3d_boozer_output()
    m, n, bmnc = (np.asarray(out[k]) for k in ("ixm_b", "ixn_b", "bmnc_b"))
    iota = float(out["iota_b"][2])
    theta = np.linspace(-np.pi, np.pi, 2**17 + 1)
    phase = m[:, None] * theta - n[:, None] * (theta - alpha) / iota
    mod_b = np.sum(bmnc[2][:, None] * np.cos(phase), axis=0)
    # dl/dtheta is proportional to 1/|B| on a surface in Boozer angles
    arc = np.concatenate([[0.0], np.cumsum(0.5 / mod_b[1:] + 0.5 / mod_b[:-1])])
    target = np.linspace(0.0, arc[-1], 97)[:-1]
    np.testing.assert_allclose(
        np.asarray(fine["bmag"]),
        np.interp(target, arc, mod_b) / 1.2,
        rtol=by_precision(1.0e-8, 1.0e-5),
    )


def _one_harmonic_arc(x, a, k):
    """Exact ``int_0^x dt / (1 + a cos(k t))`` and the angle where it is ``y``."""

    lower, upper = np.sqrt(1.0 - a), np.sqrt(1.0 + a)

    def forward(x):
        turns = np.floor((k * x + np.pi) / (2.0 * np.pi))
        half = 0.5 * (k * x - 2.0 * np.pi * turns)
        value = np.arctan2(lower * np.sin(half), upper * np.cos(half))
        return 2.0 * (value + np.pi * turns) / (k * lower * upper)

    def inverse(y):
        phase = k * lower * upper * y
        turns = np.floor((phase + np.pi) / (2.0 * np.pi))
        half = 0.5 * (phase - 2.0 * np.pi * turns)
        value = np.arctan2(upper * np.sin(half), lower * np.cos(half))
        return 2.0 * (value + np.pi * turns) / k

    return forward(x), inverse


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("k", [256.0, 255.5])
def test_equal_arc_line_resolves_harmonics_faster_than_its_grid(k, sign) -> None:
    """A harmonic of 256 periods per turn, sampled by sixteen points per turn.

    A quadrature on cells chosen from the points per turn aliases it, even at
    zero amplitude in the derivative. ``sign`` turns both iota and the field.
    """

    from gkx.geometry.vmec_boozer_core import _build_equal_arc_field_line

    def line(a):
        profiles = SimpleNamespace(
            bmnc_b=sign * jnp.stack([jnp.ones_like(a), a]),
            iota_safe=jnp.asarray(sign * 32.0 / k),
            boozer_g=sign * 1.3,
            boozer_i=0.2,
        )
        built = _build_equal_arc_field_line(
            {"ixm_b": np.array([0, 0]), "ixn_b": np.array([0, sign * 32])},
            SimpleNamespace(ntheta=16, npol=1, base_Rcos=jnp.ones(1), torflux=0.5),
            SimpleNamespace(
                length=1.0,
                magnetic_field=1.0,
                edge_toroidal_flux_over_2pi=1.0,
            ),
            profiles,
            alpha=0.0,
        )
        # int dtheta / |B| over the line
        total = 2.0 * np.pi / built.gradpar_eqarc * (32.0 / k) / (1.3 + 0.2 * 32.0 / k)
        return built.theta_closed, total

    def exact(a):
        ends, inverse = _one_harmonic_arc(np.array([-np.pi, np.pi]), a, k)
        return inverse(np.linspace(ends[0], ends[1], 17)), ends[1] - ends[0]

    h = 1.0e-5
    for a in (0.01, 0.0):
        value, tangent = jax.jvp(line, (jnp.asarray(a),), (jnp.asarray(1.0),))
        reference = exact(a)
        slope = [(x - y) / (2.0 * h) for x, y in zip(exact(a + h), exact(a - h))]
        for got, want, tol in (
            (value[0], reference[0], (1.0e-8, 1.0e-5)),
            (value[1], reference[1], (1.0e-8, 1.0e-5)),
            (tangent[0], slope[0], (1.0e-5, 1.0e-3)),
            (tangent[1], slope[1], (1.0e-5, 1.0e-3)),
        ):
            np.testing.assert_allclose(got, want, rtol=0.0, atol=by_precision(*tol))


def test_equal_arc_angle_first_and_second_derivatives_are_exact() -> None:
    """``|B| = b0 + a cos 5 theta`` against the closed form, mixed term included."""

    from gkx.geometry.numerics import _equal_arc_angles

    def angle(p):
        uniform = jnp.linspace(-jnp.pi, jnp.pi, 17)
        bmnc = jnp.stack([p[1], p[0]])
        return _equal_arc_angles(bmnc, [0, 5], [0, 0], 0.4, 0.0, uniform)[0][3]

    def exact(p):
        r = p[0] / p[1]
        half = 2.5 * (-jnp.pi + 3.0 * jnp.pi / 8.0)
        return 0.4 * jnp.arctan2(
            jnp.sqrt(1.0 + r) * jnp.sin(half), jnp.sqrt(1.0 - r) * jnp.cos(half)
        )

    p = jnp.asarray([0.2, 1.0])
    for derivative, tol in (
        (jax.grad, (1.0e-8, 1.0e-4)),
        (jax.hessian, (1.0e-7, 1.0e-3)),
        (lambda f: jax.jit(jax.hessian(f)), (1.0e-7, 1.0e-3)),
    ):
        np.testing.assert_allclose(
            derivative(angle)(p),
            derivative(exact)(p),
            rtol=0.0,
            atol=by_precision(*tol),
        )


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize("offset", [0.0, 1.0e-12, 1.0e-9, 1.0e-6, 1.0e-3])
def test_equal_arc_length_is_smooth_through_a_resonance(offset, sign) -> None:
    """A harmonic with ``m - n/iota`` at and next to zero, alpha and npol != 0, 1."""

    from gkx.geometry.numerics import _equal_arc_angles

    nodes, weights = np.polynomial.legendre.leggauss(96)
    theta, weights = jnp.asarray(3 * np.pi * nodes), jnp.asarray(3 * np.pi * weights)

    def length(iota):
        uniform = jnp.linspace(-3 * jnp.pi, 3 * jnp.pi, 49)
        bmnc = jnp.asarray([1.0, 0.2])
        return _equal_arc_angles(bmnc, [0, 1], [0, sign], iota, 0.3, uniform)[1]

    def exact(iota):
        field = 1.0 + 0.2 * jnp.cos(theta - sign * (theta - 0.3) / iota)
        return jnp.sum(weights / field)

    iota = sign * (1.0 + offset)
    for derivative, tol in (
        (lambda f: f, (1.0e-8, 1.0e-4)),
        (jax.grad, (1.0e-6, 1.0e-2)),
        (lambda f: jax.jit(jax.grad(jax.grad(f))), (1.0e-4, 1.0)),
    ):
        np.testing.assert_allclose(
            derivative(length)(iota),
            derivative(exact)(iota),
            rtol=0.0,
            atol=by_precision(*tol),
        )


def test_equal_arc_angles_converge_at_a_mirror_ratio_of_two() -> None:
    """Sharp wells: the residual, the angles and a twice finer |B| grid."""

    from gkx.geometry.numerics import (
        _equal_arc_angles,
        _inverse_field_terms,
        _line_integral,
    )

    xm, xn = np.array([0, 0, 0, 0, 1, 2]), np.array([0, 3, 6, 9, 3, -3])
    bmnc = np.array([1.0, 0.27, -0.09, 0.03, 0.04, 0.01])
    iota, alpha = -0.7, 0.4
    uniform = jnp.linspace(-3 * jnp.pi, 3 * jnp.pi, 145)
    theta, total, truncation = _equal_arc_angles(bmnc, xm, xn, iota, alpha, uniform)

    fine = np.linspace(-3 * np.pi, 3 * np.pi, 2**18 + 1)
    field = bmnc @ np.cos(np.outer(xm, fine) - np.outer(xn, (fine - alpha) / iota))
    assert field.max() / field.min() > 1.9
    steps = 0.5 * (1.0 / field[1:] + 1.0 / field[:-1]) * np.diff(fine)
    arc = np.concatenate([[0.0], np.cumsum(steps)])
    want = np.interp(np.linspace(0.0, arc[-1], 145), arc, fine)
    np.testing.assert_allclose(theta, want, rtol=0.0, atol=by_precision(1e-8, 1e-4))
    assert float(truncation) < by_precision(1.0e-8, 1.0e-6)

    target = jnp.linspace(0.0, 1.0, 145) * total
    for oversample in (8, 16):
        k, c, _ = _inverse_field_terms(bmnc, xm, xn, iota, alpha, oversample=oversample)
        residual = _line_integral(theta, uniform[0], k, c)[0] - target
        assert float(jnp.max(jnp.abs(residual))) < by_precision(1.0e-10, 1.0e-4)


def test_equal_arc_angles_refuse_an_unresolved_field() -> None:
    """A strong harmonic at the edge of the mode table, on concrete values only."""

    from gkx.geometry.numerics import _equal_arc_angles

    def truncation(a):
        uniform = jnp.linspace(-jnp.pi, jnp.pi, 17)
        bmnc = jnp.stack([jnp.ones_like(a), a])
        return _equal_arc_angles(bmnc, [0, 20], [0, 0], 0.4, 0.0, uniform)[2]

    assert float(truncation(jnp.asarray(0.05))) < 1.0e-5
    with pytest.raises(ValueError, match="not resolved"):
        truncation(jnp.asarray(0.3))
    assert float(jax.jit(truncation)(jnp.asarray(0.3))) > 1.0e-4


def _small_solve(aphi=(1.0,)):
    """A converged VMEC state on a coarse grid, for the chain from a state."""

    vj = pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    base = vj.VmecInput.from_file(
        str(REPO_ROOT / "examples/vmec/input.LandremanPaul2021_QA_lowres")
    )
    inp = replace(
        base.change_resolution(mpol=3, ntor=3, ntheta=10, nzeta=8),
        ns_array=np.array([7]),
        ftol_array=np.array([1.0e-8]),
        niter_array=np.array([5000]),
        aphi=np.array(aphi),
    )
    params = vj.implicit.params_from_input(inp)
    solved = vj.implicit.run(inp, params, ftol=1.0e-8, max_iterations=5000)
    return inp, solved.state, solved.runtime


@pytest.fixture(scope="module")
def small_solved_state():
    return _small_solve()


def _moved(state, shift):
    """The state with every floating array scaled by ``1 + shift``."""

    return jax.tree_util.tree_map(
        lambda a: (
            a * (1.0 + shift)
            if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating)
            else a
        ),
        state,
    )


@pytest.mark.parametrize(("route", "jit_inner"), [("cached", True), ("direct", False)])
def test_vmec_boozer_mode_table_is_static_under_jit(
    small_solved_state, monkeypatch, route, jit_inner
) -> None:
    """Transform and angle solve under jit, the constants first built there."""

    import importlib

    import gkx.geometry.vmec_boozer_core as core
    from gkx.geometry.numerics import _equal_arc_angles

    bx = importlib.import_module("booz_xform_jax.jax_api")
    inp, state, runtime = small_solved_state
    wout = core.vmex_reference_wout_from_state(state, runtime, inp)
    # "cached": the limits of the mode set that vmex tabulates, so the cache is
    # used.  "direct": the constants are prepared from the inputs instead.
    own = importlib.import_module("vmex.core.boozer_tables").boozer_input_tables(
        state, runtime, 1
    )
    limits = (int(np.max(own["xm"])), int(np.max(own["xn"])) // int(inp.nfp))
    if route == "direct":
        limits = (0, 0)
    monkeypatch.setattr(core, "_grid_mode_limits", lambda *_: limits)
    request = core._resolve_boozer_core_request(
        state,
        surface_index=None,
        torflux=0.5,
        ntheta=8,
        mboz=21,
        nboz=21,
        surface_stencil_width=None,
        npol=1,
    )
    tables = {}
    transform = bx.booz_xform_from_inputs

    def spy(**kwargs):
        out = transform(**kwargs)
        tables["own"] = out["ixm_b"], out["ixn_b"]
        return out

    def observable(shift):
        out, _ = core._run_boozer_transform_from_state(
            _moved(state, shift),
            runtime,
            inp,
            wout,
            request,
            jit=jit_inner,
            surface_stencil_width=None,
        )
        tables["used"] = out["ixm_b"], out["ixn_b"]
        uniform = jnp.linspace(-jnp.pi, jnp.pi, 9)
        theta, total, _ = _equal_arc_angles(
            out["bmnc_b"][2], *tables["used"], out["iota_b"][2], 0.1, uniform
        )
        return jnp.sum(theta**2) + total

    rel = by_precision(1.0e-9, 1.0e-3)
    core._cached_booz_xform_constants.cache_clear()
    value = float(jax.jit(observable)(0.0))
    core._cached_booz_xform_constants.cache_clear()
    gradient = float(jax.jit(jax.grad(observable))(0.0))
    # An eager call after a traced first one fails if a tracer was cached. The
    # table used is the transform's own, in its order.
    with monkeypatch.context() as patch:
        patch.setattr(bx, "booz_xform_from_inputs", spy)
        assert value == pytest.approx(float(observable(0.0)), rel=rel)
    assert core._cached_booz_xform_constants.cache_info().currsize == (
        route == "cached"
    )
    for used, own in zip(tables["used"], tables["own"]):
        assert isinstance(used, np.ndarray)
        np.testing.assert_array_equal(used, np.asarray(own))
    assert gradient == pytest.approx(float(jax.grad(observable)(0.0)), rel=rel)
    core._cached_booz_xform_constants.cache_clear()


@pytest.mark.slow
def test_vmec_boozer_chain_jits_from_a_state(
    small_solved_state,
) -> None:
    """``jit(value)`` and ``jit(grad)`` of the whole tube, from a state."""

    import gkx.geometry.vmec_boozer_core as core

    inp, state, runtime = small_solved_state
    wout = core.vmex_reference_wout_from_state(state, runtime, inp)

    def observable(shift):
        tube = core.vmex_boozer_equal_arc_core_profiles_from_state(
            _moved(state, shift),
            runtime,
            inp,
            wout,
            torflux=0.5,
            alpha=0.1,
            ntheta=8,
            mboz=21,
            nboz=21,
            reference_length=1.0,
            reference_b=1.0,
            jit=True,
        )
        return jnp.sum(tube["gds2"]) + jnp.sum(tube["bmag"])

    rel = by_precision(1.0e-9, 1.0e-3)
    core._cached_booz_xform_constants.cache_clear()
    value = float(jax.jit(observable)(0.0))
    core._cached_booz_xform_constants.cache_clear()
    gradient = float(jax.jit(jax.grad(observable))(0.0))
    assert value == pytest.approx(float(observable(0.0)), rel=rel)
    assert gradient == pytest.approx(float(jax.grad(observable)(0.0)), rel=rel)


@pytest.mark.slow
def test_vmec_boozer_chain_keeps_flux_labels_under_jit() -> None:
    """A traced ``PHIEDGE`` on a nonuniform mesh reads the same surface as an eager call."""

    import gkx.geometry.vmec_boozer_core as core

    inp, state, runtime = _small_solve((0.6, 0.2, 0.2))

    def observable(scale, inp=inp):
        setup = replace(runtime.setup, phips=runtime.setup.phips * scale)
        tube = core.vmex_boozer_equal_arc_core_profiles_from_state(
            state,
            replace(runtime, setup=setup),
            inp,
            None,
            torflux=0.5,
            alpha=0.1,
            ntheta=8,
            mboz=21,
            nboz=21,
            jit=True,
        )
        return jnp.sum(tube["gds2"]) + jnp.sum(tube["bmag"]) + tube["q"]

    rel = by_precision(1.0e-9, 1.0e-3)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*uniform in flux.*")
        eager = float(observable(1.0))
        assert float(jax.jit(observable)(1.0)) == pytest.approx(eager, rel=rel)
        gradient = float(jax.jit(jax.grad(observable))(1.0))
        h = by_precision(1.0e-5, 1.0e-2)
        slope = float(observable(1.0 + h) - observable(1.0 - h)) / (2.0 * h)
    assert gradient == pytest.approx(slope, rel=by_precision(1.0e-6, 2.0e-2))
    # Without APHI the traced labels are unknown: an error, not a uniform mesh.
    with pytest.raises(ValueError, match="static under a JAX trace"):
        jax.jit(lambda scale: observable(scale, inp=object()))(1.0)


def _with_boozer_jacobian(out: dict) -> dict:
    """The output with ``sqrt(g) = (G + iota I) / |B|^2``, as Boozer angles require.

    Needs more modes than |B|: m = 0..12 and |n| <= 12 field periods of 3.
    """

    out = {name: np.asarray(value, dtype=float) for name, value in out.items()}
    grid = 2.0 * np.pi * np.arange(64) / 64.0
    theta, zeta = np.meshgrid(grid, grid / 3.0, indexing="ij")
    modes = [(m, 3 * n) for m in range(13) for n in range(-12, 13) if m > 0 or n >= 0]
    waves = np.array([np.cos(m * theta - n * zeta) for m, n in modes])
    known = [modes.index((int(m), int(n))) for m, n in zip(out["ixm_b"], out["ixn_b"])]
    b = np.einsum("sk,kij->sij", out["bmnc_b"], waves[known])
    flux = out["bvco_b"] + out["iota_b"] * out["buco_b"]
    weight = np.where([m == n == 0 for m, n in modes], 1.0, 2.0) / grid.size**2
    jacobian = weight * np.einsum("sij,kij->sk", flux[:, None, None] / b**2, waves)
    for name in ("bmnc_b", "rmnc_b", "zmns_b", "pmns_b"):
        padded = np.zeros_like(jacobian)
        padded[:, known] = out[name]
        out[name] = padded
    out["ixm_b"], out["ixn_b"] = np.array(modes).T
    return {**out, "gmnc_b": jacobian}


def _spline_table(out: dict, wout: SimpleNamespace, scales) -> SimpleNamespace:
    """The radial functions of the file route for a synthetic Boozer output."""

    s_half = (np.arange(5) + 0.5) / 5.0

    def line(values, order=0):
        fit = np.polyder(np.polyfit(s_half, np.asarray(values, dtype=float), 4), order)
        return lambda s: np.polyval(fit, np.asarray(s, dtype=float))

    table = SimpleNamespace(
        phiedge=2.0 * np.pi * abs(scales.edge_toroidal_flux_over_2pi),
        Aminor_p=scales.length,
        nfp=3,
        raxis_cc=np.array([3.0]),
        mnbooz=out["ixm_b"].size,
        mboz=12,
        nboz=12,
        xm_b=out["ixm_b"],
        xn_b=out["ixn_b"],
        Gfun=line(out["bvco_b"]),
        Ifun=line(out["buco_b"]),
        iota=line(out["iota_b"]),
        d_iota_d_s=line(out["iota_b"], 1),
        d_pressure_d_s=lambda s: np.full_like(s, 20.0 * np.diff(wout.pres)[1]),
    )
    names = {"rmnc": "rmnc", "zmns": "zmns", "numns": "pmns", "bmnc": "bmnc"}
    for name, source in {**names, "gmnc": "gmnc"}.items():
        values = (-1.0 if name == "numns" else 1.0) * out[f"{source}_b"].T
        setattr(table, f"{name}_b", [line(v) for v in values])
        setattr(table, f"d_{name}_b_d_s", [line(v, 1) for v in values])
    return table


@pytest.fixture
def synthetic_file_route(tmp_path, monkeypatch):
    """Run the file route on the synthetic nfp=3 equilibrium."""

    from gkx.geometry.flux_tube import load_imported_geometry_netcdf

    out, _req, scales, wout = _synthetic_3d_boozer_output(pressure_slope=-4.0e5)
    table = _spline_table(_with_boozer_jacobian(out), wout, scales)
    monkeypatch.setattr(
        vmec_backend,
        "_load_vmec_boozer_splines",
        lambda _f, **_modes: (SimpleNamespace(close=lambda: None), table),
    )

    def run(ntheta, boundary="periodic", alpha=0.0, npol=1.0, which_crossing=None):
        request = SimpleNamespace(
            vmec_file="synthetic",
            torflux=0.5,
            beta=0.0,
            alpha=alpha,
            include_shear_variation=False,
            include_pressure_variation=False,
            npol=npol,
            npol_min=None,
            ntheta=ntheta,
            isaxisym=False,
            boundary=boundary,
            which_crossing=which_crossing,
            betaprim=0.0,
            y0=10.0,
            x0=None,
            jtwist=None,
        )
        path = tmp_path / f"{boundary}_{ntheta}.eik.nc".replace(" ", "_")
        generate_vmec_eik_internal(output_path=path, request=request)
        return load_imported_geometry_netcdf(path)

    return run


_PROFILE_NAMES = ("bmag", "bgrad", "gds2", "gds21", "gds22", "grho")
_PROFILE_NAMES += ("cvdrift", "gbdrift", "cvdrift0", "gbdrift0")


def _profile(tube, name: str) -> np.ndarray:
    short = name.replace("drift", "")  # cvdrift0 is stored as cv0_profile
    return np.asarray(getattr(tube, f"{short}_profile"), dtype=float)


@pytest.mark.parametrize("boundary", ["periodic", "fix aspect"])
def test_file_route_does_not_depend_on_points_per_turn(
    synthetic_file_route, boundary
) -> None:
    """48 and 96 points give the same tube where they share points."""

    coarse, fine = (synthetic_file_route(n, boundary) for n in (48, 96))
    assert float(coarse.gradpar_value) == pytest.approx(
        float(fine.gradpar_value), rel=1.0e-6
    )
    assert float(coarse.R0) == pytest.approx(float(fine.R0), rel=1.0e-12)
    for name in _PROFILE_NAMES:
        want = _profile(fine, name)[::2]
        limit = 1.0e-6 if name == "bmag" else 1.0e-5
        np.testing.assert_allclose(
            _profile(coarse, name),
            want,
            rtol=0.0,
            atol=limit * np.ptp(want),
            err_msg=name,
        )


def test_file_route_agrees_with_the_in_memory_tube(synthetic_file_route) -> None:
    """The same uncut line through both routes, which share no interpolation."""

    out, *rest = _synthetic_3d_boozer_output(pressure_slope=-4.0e5)
    field = {name: jnp.asarray(v) for name, v in _with_boozer_jacobian(out).items()}
    field["jlist"] = out["jlist"]
    memory = _synthetic_tube(48, 0.25, data=(field, *rest))
    file = synthetic_file_route(48, alpha=0.25)
    assert float(file.gradpar_value) == pytest.approx(
        float(memory["gradpar"][0]), rel=by_precision(1.0e-8, 1.0e-4)
    )
    for name in _PROFILE_NAMES:
        want = np.asarray(memory[name], dtype=float)
        np.testing.assert_allclose(
            _profile(file, name)[:-1],  # the file repeats the first point at the end
            want,
            rtol=0.0,
            atol=by_precision(1.0e-6, 1.0e-3) * np.ptp(want),
            err_msg=name,
        )


_LINE_FIELDS = {  # xm, xn, |B| harmonics, iota: helical ripple, and wells of mirror ratio 1.9
    "QA": ([0, 1, 2, 1, 0], [0, 0, 0, 2, 2], [1.0, -0.15, 0.01, 3e-3, 2e-3], 0.42),
    "QH": ([0, 1, 2, 1, 0], [0, 4, 8, 0, 4], [1.0, 0.12, 0.01, 4e-3, 2e-3], -1.2),
    "mirror": (
        [0, 0, 0, 0, 1, 2],
        [0, 3, 6, 9, 3, -3],
        [1.0, 0.27, -0.09, 0.03, 0.04, 0.01],
        -0.7,
    ),
}


def _spline_arc(field: str, points: int) -> tuple[np.ndarray, float]:
    """Angles and total length from the file route's fine line of three turns."""

    xm, xn, bmnc, iota = (np.asarray(v, dtype=float) for v in _LINE_FIELDS[field])
    theta = np.linspace(-3 * np.pi, 3 * np.pi, 3 * points + 1)
    phase = np.outer(xm, theta) - np.outer(xn, (theta - 0.4) / iota)
    arrays = {name: np.ones_like(theta) for name in _PROFILE_NAMES}
    arrays |= {"gradpar": bmnc @ np.cos(phase), "Rplot": theta, "Zplot": theta}
    arrays |= {"zeta_plot": theta, "grad_x": _rows(theta.size, 1.0, 0.0, 0.0)}
    arrays |= {"grad_y": _rows(theta.size, 0.0, 1.0, 0.0)}
    gradpar, out = _equal_arc_remap(theta, arrays, ntheta=145)
    return out["zeta_plot"], 2.0 * np.pi / gradpar


@pytest.mark.parametrize("field", list(_LINE_FIELDS))
def test_file_route_arc_length_is_the_series_of_inverse_b(field) -> None:
    """Angles and length against the term-by-term integral of ``1/|B|``.

    The error falls at least with the fourth power of the spacing of the fine
    line, and is below 1e-8 at the number of points the route uses.
    """

    from gkx.geometry.imported_vmec import _LINE_POINTS_PER_TURN
    from gkx.geometry.numerics import _equal_arc_angles

    xm, xn, bmnc, iota = _LINE_FIELDS[field]
    uniform = jnp.linspace(-3 * jnp.pi, 3 * jnp.pi, 145)
    angles, length, _ = _equal_arc_angles(np.asarray(bmnc), xm, xn, iota, 0.4, uniform)

    def errors(points):
        got_angles, got_length = _spline_arc(field, points)
        return np.array(
            [
                np.max(np.abs(got_angles - np.asarray(angles))),
                abs(got_length / float(length) - 1.0),
            ]
        )

    assert np.all(errors(_LINE_POINTS_PER_TURN) < by_precision(1.0e-8, 1.0e-4))
    if jax.config.jax_enable_x64:
        assert errors(64)[0] / errors(128)[0] > 12.0


@pytest.mark.parametrize(
    "line",
    [{}, {"boundary": "fix aspect", "npol": 4.0, "which_crossing": 0}],
    ids=["whole line", "cut out of four turns"],
)
def test_file_route_warns_when_its_line_is_too_coarse(
    synthetic_file_route, monkeypatch, line
) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "error", message="the VMEC field line is not resolved", category=UserWarning
        )
        synthetic_file_route(48, **line)
    monkeypatch.setattr(vmec_backend, "_LINE_POINTS_PER_TURN", 32)
    with pytest.warns(UserWarning, match="not resolved by 32 points"):
        synthetic_file_route(48, **line)


def _independent_equal_arc_bgrad_fd(
    theta_targets: np.ndarray,
    *,
    bmnc: np.ndarray,
    xm: np.ndarray,
    xn: np.ndarray,
    iota: float,
    booz_g: float,
    booz_i: float,
    L_ref: float,
    alpha: float,
    n_fine: int = 16384,
) -> np.ndarray:
    """Compute equal-arc bgrad via pure-NumPy fine-grid finite differences."""

    theta_f = np.linspace(-np.pi, np.pi, n_fine + 1, dtype=float)
    phi_f = (theta_f - float(alpha)) / float(iota)
    phase = xm[:, None] * theta_f[None, :] - xn[:, None] * phi_f[None, :]
    mod_b = np.sum(bmnc[:, None] * np.cos(phase), axis=0)
    sqrt_g = (float(booz_g) + float(iota) * float(booz_i)) / (mod_b**2)
    gradpar_raw = np.abs(float(L_ref) * float(iota) / (mod_b * sqrt_g))
    inv_gp = 1.0 / gradpar_raw
    inv_int = np.concatenate(
        [[0.0], np.cumsum(0.5 * (inv_gp[1:] + inv_gp[:-1]) * np.diff(theta_f))]
    )
    gradpar_eq = 2.0 * np.pi / inv_int[-1]
    theta_eq = gradpar_eq * inv_int - np.pi
    d_mod_b_d_theta_eq = np.gradient(mod_b, theta_eq, edge_order=2)
    bgrad_f = gradpar_eq * d_mod_b_d_theta_eq / mod_b
    return np.interp(np.asarray(theta_targets, dtype=float), theta_eq, bgrad_f)


def test_vmec_boozer_core_and_imported_bgrad_avoid_periodic_fft_gibbs_ringing() -> None:
    """Analytic core bgrad avoids periodic-FFT Gibbs ringing and is exact at any N."""

    from gkx.geometry.vmec_boozer_core import _core_mapping_from_boozer_output

    out, req, scales, wout = _synthetic_3d_boozer_output(pressure_slope=0.0)
    bmnc_0 = np.asarray(out["bmnc_b"][2], dtype=float)
    xm_0 = np.asarray(out["ixm_b"], dtype=float)
    xn_0 = np.asarray(out["ixn_b"], dtype=float)
    iota_0 = float(out["iota_b"][2])
    booz_g = float(out["bvco_b"][2])
    booz_i = float(out["buco_b"][2])

    for alpha in (0.0, float(np.pi / 3.0)):
        errs: dict[int, float] = {}
        for ntheta in (64, 128):
            req_n = replace(req, ntheta=ntheta)
            res = _core_mapping_from_boozer_output(
                out,
                req_n,
                scales,
                wout=wout,
                alpha=alpha,
                surface_stencil_width=None,
                surface_indices=None,
            )
            theta_u = np.asarray(res["theta"], dtype=float)
            expected = _independent_equal_arc_bgrad_fd(
                theta_u,
                bmnc=bmnc_0,
                xm=xm_0,
                xn=xn_0,
                iota=iota_0,
                booz_g=booz_g,
                booz_i=booz_i,
                L_ref=float(scales.length),
                alpha=alpha,
            )
            ref_scale = float(np.max(np.abs(expected)))
            errs[ntheta] = float(
                np.max(np.abs(np.asarray(res["bgrad"], dtype=float) - expected))
                / ref_scale
            )
            if ntheta == 64:
                bmag = np.asarray(res["bmag"], dtype=float)
                h = 2.0 * np.pi / float(ntheta)
                bgrad_fft = (
                    float(res["gradpar"][0])
                    * _periodic_spectral_derivative(bmag, h)
                    / bmag
                )
                fft_rel = float(np.max(np.abs(bgrad_fft - expected)) / ref_scale)
                assert fft_rel > 0.10
        # what is left is the error of the 16384-point reference
        assert max(errs.values()) < by_precision(1.0e-5, 1.0e-3)

    # Smooth periodic closed profiles keep exact periodic spectral accuracy even at N=16.
    theta_coarse = np.linspace(-np.pi, np.pi, 17, dtype=float)
    eps_tok = 0.3
    bmag_tok = 1.0 / (1.0 + eps_tok * np.cos(theta_coarse - 0.5))
    bgrad_tok_exact = eps_tok * np.sin(theta_coarse - 0.5) * bmag_tok
    bgrad_tok = _bgrad_from_bmag(theta_coarse, bmag_tok, 1.0, closed=True)
    tok_rel = float(
        np.max(np.abs(bgrad_tok - bgrad_tok_exact)) / np.max(np.abs(bgrad_tok_exact))
    )
    assert tok_rel < 1.0e-4

    # AD vs central FD on analytic bgrad.
    def bgrad_loss(bmnc_scale: jnp.ndarray) -> jnp.ndarray:
        mod_out = {**out, "bmnc_b": out["bmnc_b"] * bmnc_scale}
        res = _core_mapping_from_boozer_output(
            mod_out,
            req,
            scales,
            wout=wout,
            alpha=float(np.pi / 3.0),
            surface_stencil_width=None,
            surface_indices=None,
        )
        return jnp.sum(res["bgrad"] ** 2)

    grad_ad = float(jax.grad(bgrad_loss)(jnp.asarray(1.0, dtype=jnp.float64)))
    eps = by_precision(1.0e-6, 1.0e-3)
    grad_fd = float((bgrad_loss(1.0 + eps) - bgrad_loss(1.0 - eps)) / (2.0 * eps))
    assert grad_ad == pytest.approx(grad_fd, rel=by_precision(1.0e-6, 1.0e-2))


def test_vmec_eik_writes_and_loads_analytic_bgrad_matching_fine_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """VMEC field-line EIK path writes root-level analytic bgrad matching fine FD."""

    def const(value: float):
        return lambda x: np.full_like(np.asarray(x), value, dtype=float)

    xm_b = np.array([0, 1, 0, 1, 1], dtype=float)
    xn_b = np.array([0, 0, 3, 3, -3], dtype=float)
    bmnc_vals = np.array([1.0, 0.08, -0.07, 0.05, -0.03], dtype=float)
    rmnc_vals = np.array([3.0, 0.24, 0.12, 0.05, -0.03], dtype=float)
    zmns_vals = np.array([0.0, 0.26, -0.10, 0.04, 0.02], dtype=float)
    numns_vals = np.array([0.0, -0.03, -0.05, 0.02, -0.01], dtype=float)
    gmnc_vals = np.array([-2.4, 0.35, -0.28, 0.18, -0.12], dtype=float)
    iota_val = 0.559
    booz_g = -2.4
    booz_i = 0.04
    L_ref = 0.35
    alpha = 0.3

    vs = SimpleNamespace(
        phiedge=2.0 * np.pi * 0.0735,
        Aminor_p=L_ref,
        nfp=3,
        raxis_cc=np.array([3.0]),
        mnbooz=int(xm_b.size),
        mboz=1,
        nboz=0,
        xm_b=xm_b,
        xn_b=xn_b,
        rmnc_b=[const(v) for v in rmnc_vals],
        zmns_b=[const(v) for v in zmns_vals],
        numns_b=[const(v) for v in numns_vals],
        d_rmnc_b_d_s=[const(0.1 * v) for v in rmnc_vals],
        d_zmns_b_d_s=[const(0.1 * v) for v in zmns_vals],
        d_numns_b_d_s=[const(0.0) for _ in numns_vals],
        gmnc_b=[const(v) for v in gmnc_vals],
        bmnc_b=[const(v) for v in bmnc_vals],
        d_bmnc_b_d_s=[const(0.0) for _ in bmnc_vals],
        Gfun=const(booz_g),
        Ifun=const(booz_i),
        iota=const(iota_val),
        d_iota_d_s=const(-0.15),
        d_pressure_d_s=const(0.0),
    )

    # 1. Direct field-line analytic bgrad vs central FD of B(theta) along the line.
    theta_line = np.linspace(-np.pi, np.pi, 65, dtype=float)
    scalars = controls._fieldline_scalar_profiles(
        vs, s_val=0.5, alpha=alpha, iota_input=None, s_hat_input=None
    )
    samples = controls._sample_fieldline_boozer_state(
        vs, scalars, theta1d=theta_line, isaxisym=False
    )
    hngc = vmec_derivatives._hngc_mode_corrections(scalars, samples)
    coeffs = vmec_derivatives._fieldline_metric_coefficients(
        scalars,
        samples,
        hngc,
        s_val=0.5,
        betaprim=0.0,
        include_shear_variation=False,
        include_pressure_variation=False,
        res_theta=21,
        res_phi=21,
    )
    eps_th = 1.0e-6

    def _eval_mod_b(th: np.ndarray) -> np.ndarray:
        ph = (th - alpha) / iota_val
        ang = xm_b[:, None] * th[None, :] - xn_b[:, None] * ph[None, :]
        return np.sum(bmnc_vals[:, None] * np.cos(ang), axis=0)

    mod_b_0 = _eval_mod_b(theta_line)
    d_mod_b_fd = (
        _eval_mod_b(theta_line + eps_th) - _eval_mod_b(theta_line - eps_th)
    ) / (2.0 * eps_th)
    sqrt_g_line = np.asarray(samples.tensors.sqrt_g_booz[0, 0], dtype=float)
    bgrad_line_fd = (
        L_ref * abs(iota_val) / (mod_b_0 * np.abs(sqrt_g_line)) * d_mod_b_fd / mod_b_0
    )
    np.testing.assert_allclose(
        np.asarray(coeffs.bgrad[0, 0], dtype=float),
        bgrad_line_fd,
        rtol=1.0e-7,
        atol=1.0e-9,
    )

    # 2. End-to-end EIK write (root-level bgrad) and load_imported_geometry_netcdf.
    monkeypatch.setattr(
        vmec_backend,
        "_load_vmec_boozer_splines",
        lambda _f, **_modes: (SimpleNamespace(close=lambda: None), vs),
    )
    errs: dict[int, float] = {}
    for ntheta in (64, 128):
        eik_path = tmp_path / f"vmec_3d_bgrad_{ntheta}.eik.nc"
        req = SimpleNamespace(
            vmec_file="synthetic",
            torflux=0.5,
            beta=0.0,
            alpha=alpha,
            include_shear_variation=False,
            include_pressure_variation=False,
            npol=1.0,
            npol_min=None,
            ntheta=ntheta,
            isaxisym=False,
            boundary="periodic",
            which_crossing=None,
            betaprim=0.0,
            y0=10.0,
            x0=None,
            jtwist=None,
        )
        generate_vmec_eik_internal(output_path=eik_path, request=req)
        with nc.Dataset(eik_path, "r") as ds:
            assert ds.groups == {}
            assert "bgrad" in ds.variables
            file_bgrad = np.asarray(ds.variables["bgrad"][:], dtype=float)

        geom = load_imported_geometry_netcdf(eik_path)
        loaded_bgrad = np.asarray(geom.bgrad_profile, dtype=float)
        np.testing.assert_allclose(
            loaded_bgrad,
            file_bgrad,
            rtol=1.0e-12,
            atol=1.0e-14,
        )

        # Independent fine-grid FD reference using the same sqrt_g(theta) Boozer formula.
        theta_f = np.linspace(-np.pi, np.pi, 16385, dtype=float)
        phi_f = (theta_f - alpha) / iota_val
        phase_f = xm_b[:, None] * theta_f[None, :] - xn_b[:, None] * phi_f[None, :]
        mod_b_f = np.sum(bmnc_vals[:, None] * np.cos(phase_f), axis=0)
        sqrt_g_f = np.sum(gmnc_vals[:, None] * np.cos(phase_f), axis=0)
        gradpar_raw_f = np.abs(L_ref * iota_val / (mod_b_f * sqrt_g_f))
        inv_gp = 1.0 / gradpar_raw_f
        inv_int = np.concatenate(
            [[0.0], np.cumsum(0.5 * (inv_gp[1:] + inv_gp[:-1]) * np.diff(theta_f))]
        )
        gradpar_eq_f = 2.0 * np.pi / inv_int[-1]
        theta_eq_f = gradpar_eq_f * inv_int - np.pi
        bgrad_f = (
            gradpar_eq_f * np.gradient(mod_b_f, theta_eq_f, edge_order=2) / mod_b_f
        )
        ref_bgrad = np.interp(np.asarray(geom.theta, dtype=float), theta_eq_f, bgrad_f)
        ref_scale = float(np.max(np.abs(ref_bgrad)))
        errs[ntheta] = float(np.max(np.abs(loaded_bgrad - ref_bgrad)) / ref_scale)

        if ntheta == 64:
            fft_bgrad = _bgrad_from_bmag(
                np.asarray(geom.theta, dtype=float),
                np.asarray(geom.bmag_profile, dtype=float),
                float(geom.gradpar()),
                closed=bool(geom.theta_closed_interval),
            )
            fft_rel = float(np.max(np.abs(fft_bgrad - ref_bgrad)) / ref_scale)
            assert fft_rel > 0.10

    # the finite differences of the reference are good to about 1e-6
    assert max(errs.values()) < 5.0e-6


def test_vmec_boozer_core_includes_pfirsch_schluter_beta_b_and_matches_ad_fd() -> None:
    """Finite-beta differentiable drifts must include equilibrium beta_b and smooth AD."""

    from gkx.geometry.numerics import _equal_arc_angles
    from gkx.geometry.vmec_boozer_core import _core_mapping_from_boozer_output

    out, req, scales, wout = _synthetic_3d_boozer_output(pressure_slope=-4.0e5)
    res_with = _core_mapping_from_boozer_output(
        out,
        req,
        scales,
        wout=wout,
        alpha=0.25,
        surface_stencil_width=None,
        surface_indices=None,
    )
    out_no_g = {k: v for k, v in out.items() if k != "gmnc_b"}
    res_without = _core_mapping_from_boozer_output(
        out_no_g,
        req,
        scales,
        wout=wout,
        alpha=0.25,
        surface_stencil_width=None,
        surface_indices=None,
    )

    # Independent analytic beta_b contribution to cvdrift and gbdrift.
    iota_0 = float(out["iota_b"][2])
    m = np.asarray(out["ixm_b"], dtype=float)
    n = np.asarray(out["ixn_b"], dtype=float)
    bmnc_0 = np.asarray(out["bmnc_b"][2], dtype=float)
    booz_g = float(out["bvco_b"][2])
    booz_i = float(out["buco_b"][2])
    booz_sum = booz_g + iota_0 * booz_i

    uniform = jnp.linspace(-jnp.pi, jnp.pi, req.ntheta + 1)
    theta_closed = np.asarray(_equal_arc_angles(bmnc_0, m, n, iota_0, 0.25, uniform)[0])
    phi_b = (theta_closed - 0.25) / iota_0
    phase = m[:, None] * theta_closed[None, :] - n[:, None] * phi_b[None, :]
    gmnc_0 = np.asarray(out["gmnc_b"][2], dtype=float)
    mod_b = np.sum(bmnc_0[:, None] * np.cos(phase), axis=0)
    d_mod_b_d_phi = np.sum(bmnc_0[:, None] * (n[:, None] * np.sin(phase)), axis=0)
    sqrt_g = booz_sum / (mod_b**2)
    d_sqrt_g_d_phi = -2.0 * booz_sum * d_mod_b_d_phi / (mod_b**3)
    nz_mask = (m != 0.0) | (n != 0.0)
    betamns = np.zeros_like(gmnc_0)
    betamns[nz_mask] = (
        gmnc_0[nz_mask]
        * (_MU_0 * (-4.0e5))
        / (
            float(scales.edge_toroidal_flux_over_2pi)
            * (m[nz_mask] * iota_0 - n[nz_mask])
        )
    )
    beta_b_ref = np.sum(betamns[:, None] * np.sin(phase), axis=0)
    delta_kappa_n = -beta_b_ref * d_sqrt_g_d_phi / (2.0 * sqrt_g * booz_sum)
    raw_delta_drift = (
        -float(scales.magnetic_field)
        * float(scales.length) ** 2
        * np.sqrt(0.5)
        * delta_kappa_n
        * np.sign(float(scales.edge_toroidal_flux_over_2pi))
    )
    expected_delta = raw_delta_drift[:-1]

    # Verify cvdrift and gbdrift both receive the exact analytic beta_b shift (>1% effect).
    cv_delta = np.asarray(res_with["cvdrift"]) - np.asarray(res_without["cvdrift"])
    gb_delta = np.asarray(res_with["gbdrift"]) - np.asarray(res_without["gbdrift"])
    np.testing.assert_allclose(
        cv_delta,
        expected_delta,
        rtol=by_precision(1.0e-12, 1.0e-3),
        atol=by_precision(1.0e-14, 1.0e-5),
    )
    np.testing.assert_allclose(
        gb_delta,
        expected_delta,
        rtol=by_precision(1.0e-12, 1.0e-3),
        atol=by_precision(1.0e-14, 1.0e-5),
    )
    rel_shift = float(
        np.max(np.abs(cv_delta)) / np.max(np.abs(np.asarray(res_with["cvdrift"])))
    )
    assert rel_shift > 1.0e-2

    # AD vs central FD through gmnc_b (isolated beta_b path) and pres.
    def beta_b_loss(gmnc_scale: jnp.ndarray, pres_scale: jnp.ndarray) -> jnp.ndarray:
        mod_out = {**out, "gmnc_b": out["gmnc_b"] * gmnc_scale}
        mod_wout = SimpleNamespace(pres=jnp.asarray(wout.pres) * pres_scale)
        res = _core_mapping_from_boozer_output(
            mod_out,
            req,
            scales,
            wout=mod_wout,
            alpha=0.25,
            surface_stencil_width=None,
            surface_indices=None,
        )
        return jnp.sum(res["cvdrift"] ** 2) + jnp.sum(res["gbdrift"] ** 2)

    g_ad_0, g_ad_1 = jax.grad(beta_b_loss, argnums=(0, 1))(
        jnp.asarray(1.0, dtype=jnp.float64), jnp.asarray(1.0, dtype=jnp.float64)
    )
    assert np.isfinite(float(g_ad_0)) and np.isfinite(float(g_ad_1))
    eps = by_precision(1.0e-6, 1.0e-3)
    g_fd_0 = float(
        (beta_b_loss(1.0 + eps, 1.0) - beta_b_loss(1.0 - eps, 1.0)) / (2.0 * eps)
    )
    g_fd_1 = float(
        (beta_b_loss(1.0, 1.0 + eps) - beta_b_loss(1.0, 1.0 - eps)) / (2.0 * eps)
    )
    assert float(g_ad_0) == pytest.approx(g_fd_0, rel=by_precision(1.0e-6, 1.0e-2))
    assert float(g_ad_1) == pytest.approx(g_fd_1, rel=by_precision(1.0e-6, 1.0e-2))


def test_twist_shift_jtwist_preserves_negative_shear_sign_when_rounding_to_zero() -> (
    None
):
    """Weak negative shear (-0.5 < twist_shift_geo_fac < 0) must yield jtwist = -1."""

    from gkx.operators.linear.cache_builder import _jtwist_and_x0_target

    grid_cfg = GridConfig(Nx=8, Ny=8, Nz=16, y0=10.0, boundary="linked")
    neg_geom = SAlphaGeometry(q=1.4, s_hat=-0.05, epsilon=0.18)
    pos_geom = SAlphaGeometry(q=1.4, s_hat=0.05, epsilon=0.18)
    zero_geom = SAlphaGeometry(q=1.4, s_hat=0.0, epsilon=0.18)

    jtwist_neg, _ = twist_shift_params(neg_geom, grid_cfg)
    jtwist_neg_zero, _ = twist_shift_params(neg_geom, replace(grid_cfg, jtwist=0))
    jtwist_pos, _ = twist_shift_params(pos_geom, grid_cfg)
    jtwist_zero, _ = twist_shift_params(zero_geom, grid_cfg)
    assert jtwist_neg == -1
    assert jtwist_neg_zero == -1
    assert jtwist_pos == 1
    assert jtwist_zero == 1

    sgrid = build_spectral_grid(grid_cfg)
    jt_cb_neg, _ = _jtwist_and_x0_target(
        sgrid, y0=10.0, x0_eff=10.0, twist_shift_geo_fac=-0.3
    )
    jt_cb_pos, _ = _jtwist_and_x0_target(
        sgrid, y0=10.0, x0_eff=10.0, twist_shift_geo_fac=0.3
    )
    assert jt_cb_neg == -1
    assert jt_cb_pos == 1

    cache_neg = build_linear_cache(sgrid, neg_geom, LinearParams(), Nl=2, Nm=3)
    assert cache_neg.jtwist == -1


def test_zero_shear_miller_and_vmec_geometries_retain_radial_flr_and_drifts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Native s_hat = 0 matches s_hat -> 0 for Miller/VMEC; HNGC override refuses 0."""

    from gkx.geometry.imported_miller import generate_miller_eik_internal
    from gkx.geometry.vmec_boozer_core import _core_mapping_from_boozer_output

    # 1. Miller geometry continuity across s_hat = 0.
    tiny_shat = by_precision(1.0e-5, 1.0e-3)
    miller_geoms = {}
    for shat in (0.0, tiny_shat, -tiny_shat):
        out_path = tmp_path / f"miller_shat_{shat:+.1e}.eik.nc"
        req = SimpleNamespace(
            ntheta=32,
            nperiod=1,
            rhoc=0.5,
            qinp=1.4,
            shat=shat,
            Rmaj=2.78,
            R_geo=2.78,
            shift=0.0,
            akappa=1.0,
            tri=0.0,
            akappri=0.0,
            tripri=0.0,
            betaprim=0.0,
        )
        generate_miller_eik_internal(output_path=out_path, request=req)
        miller_geoms[shat] = load_imported_geometry_netcdf(out_path)

    assert miller_geoms[0.0].s_hat == 0.0
    kx = jnp.asarray([0.5], dtype=jnp.float64)
    ky0 = jnp.asarray([0.0], dtype=jnp.float64)
    ky = jnp.asarray([0.3], dtype=jnp.float64)
    th_m = miller_geoms[0.0].theta
    kp_m0 = np.asarray(
        miller_geoms[0.0].k_perp2(
            kx[None, :, None], ky0[:, None, None], th_m[None, None, :]
        )
    )
    kp_mp = np.asarray(
        miller_geoms[tiny_shat].k_perp2(
            kx[None, :, None], ky0[:, None, None], th_m[None, None, :]
        )
    )
    assert float(np.max(np.abs(kp_m0))) > 0.1
    np.testing.assert_allclose(
        kp_m0,
        kp_mp,
        rtol=by_precision(1.0e-5, 5.0e-3),
        atol=by_precision(1.0e-8, 1.0e-5),
    )
    cv_m0, gb_m0 = miller_geoms[0.0].drift_components(kx, ky0, th_m)
    cv_mp, gb_mp = miller_geoms[tiny_shat].drift_components(kx, ky0, th_m)
    assert float(np.max(np.abs(np.asarray(cv_m0)))) > 0.05
    np.testing.assert_allclose(
        np.asarray(cv_m0),
        np.asarray(cv_mp),
        rtol=by_precision(1.0e-5, 5.0e-3),
        atol=by_precision(1.0e-8, 1.0e-5),
    )
    np.testing.assert_allclose(
        np.asarray(gb_m0),
        np.asarray(gb_mp),
        rtol=by_precision(1.0e-5, 5.0e-3),
        atol=by_precision(1.0e-8, 1.0e-5),
    )
    kp_mix0 = np.asarray(
        miller_geoms[0.0].k_perp2(
            kx[None, :, None], ky[:, None, None], th_m[None, None, :]
        )
    )
    kp_mixp = np.asarray(
        miller_geoms[tiny_shat].k_perp2(
            kx[None, :, None], ky[:, None, None], th_m[None, None, :]
        )
    )
    np.testing.assert_allclose(
        kp_mix0,
        kp_mixp,
        rtol=by_precision(1.0e-4, 5.0e-3),
        atol=by_precision(1.0e-6, 1.0e-4),
    )

    # 2. Imported VMEC runtime path at native shat = 0 vs shat = 1e-5.
    def const(value: float):
        return lambda x: np.full_like(np.asarray(x), value, dtype=float)

    def _zero_shear_surface(shat_val: float) -> SimpleNamespace:
        iota_val = 0.6
        return SimpleNamespace(
            phiedge=2.0 * np.pi * 0.02,
            Aminor_p=0.25,
            nfp=1,
            raxis_cc=np.array([3.0]),
            mnbooz=2,
            mboz=1,
            nboz=0,
            xm_b=np.array([0, 1]),
            xn_b=np.array([0, 0]),
            rmnc_b=[const(3.0), const(0.1)],
            zmns_b=[const(0.0), const(0.1)],
            numns_b=[const(0.0), const(0.0)],
            d_rmnc_b_d_s=[const(0.0), const(0.2)],
            d_zmns_b_d_s=[const(0.0), const(0.2)],
            d_numns_b_d_s=[const(0.0), const(0.0)],
            gmnc_b=[const(-2.0), const(0.1)],
            bmnc_b=[const(1.0), const(0.1)],
            d_bmnc_b_d_s=[const(0.02), const(0.01)],
            Gfun=const(-2.0),
            Ifun=const(0.03),
            iota=const(iota_val),
            d_iota_d_s=const(-shat_val * iota_val / 0.5),
            d_pressure_d_s=const(0.0),
        )

    vmec_req = SimpleNamespace(
        vmec_file="synthetic",
        torflux=0.25,
        beta=0.0,
        alpha=0.0,
        include_shear_variation=False,
        include_pressure_variation=False,
        npol=1.0,
        npol_min=None,
        ntheta=32,
        isaxisym=True,
        boundary="periodic",
        which_crossing=None,
        betaprim=0.0,
        y0=10.0,
        x0=None,
        jtwist=None,
    )
    vmec_geoms = {}
    for shat_val in (0.0, 1.0e-5):
        monkeypatch.setattr(
            vmec_backend,
            "_load_vmec_boozer_splines",
            lambda _f, s=shat_val, **_modes: (
                SimpleNamespace(close=lambda: None),
                _zero_shear_surface(s),
            ),
        )
        p = tmp_path / f"vmec_shat_{shat_val:.1e}.eik.nc"
        generate_vmec_eik_internal(output_path=p, request=vmec_req)
        vmec_geoms[shat_val] = load_imported_geometry_netcdf(p)

    assert vmec_geoms[0.0].s_hat == 0.0
    th_v = vmec_geoms[0.0].theta
    kp_v0 = np.asarray(
        vmec_geoms[0.0].k_perp2(
            kx[None, :, None], ky0[:, None, None], th_v[None, None, :]
        )
    )
    kp_vp = np.asarray(
        vmec_geoms[1.0e-5].k_perp2(
            kx[None, :, None], ky0[:, None, None], th_v[None, None, :]
        )
    )
    assert float(np.max(np.abs(kp_v0))) > 1.0e-2
    np.testing.assert_allclose(kp_v0, kp_vp, rtol=1.0e-4, atol=1.0e-8)
    cv_v0, _ = vmec_geoms[0.0].drift_components(kx, ky0, th_v)
    cv_vp, _ = vmec_geoms[1.0e-5].drift_components(kx, ky0, th_v)
    assert float(np.max(np.abs(np.asarray(cv_v0)))) > 1.0e-3
    np.testing.assert_allclose(
        np.asarray(cv_v0), np.asarray(cv_vp), rtol=1.0e-4, atol=1.0e-8
    )

    # HNGC shear-variation override refuses exact s_hat_input == 0.0 because
    # GX's sfac = shat / s_hat_input scaling diverges as s_hat_input -> 0.
    with pytest.raises(ValueError, match="s_hat_input == 0.0"):
        vmec_derivatives._hngc_shear_correction(
            s_val=0.25,
            iota=np.array([0.6]),
            shat=np.array([0.2]),
            iota_input_val=0.6,
            s_hat_input_val=0.0,
            include_shear_variation=True,
        )

    # 3. Differentiable vmec_boozer_core at s_hat = 0 vs tiny nonzero shear, plus AD.
    from gkx.geometry.flux_tube_contract import flux_tube_geometry_from_mapping

    out0, req0, scales0, wout0 = _synthetic_3d_boozer_output(
        d_iota_ds=0.0, pressure_slope=0.0
    )
    outp, reqp, scalesp, woutp = _synthetic_3d_boozer_output(
        d_iota_ds=-1.0e-5, pressure_slope=0.0
    )
    g_core0 = flux_tube_geometry_from_mapping(
        _core_mapping_from_boozer_output(
            out0,
            req0,
            scales0,
            wout=wout0,
            alpha=0.0,
            surface_stencil_width=None,
            surface_indices=None,
        )
    )
    g_corep = flux_tube_geometry_from_mapping(
        _core_mapping_from_boozer_output(
            outp,
            reqp,
            scalesp,
            wout=woutp,
            alpha=0.0,
            surface_stencil_width=None,
            surface_indices=None,
        )
    )
    assert float(g_core0.s_hat) == 0.0
    th_c = g_core0.theta
    kp_c0 = np.asarray(
        g_core0.k_perp2(kx[None, :, None], ky0[:, None, None], th_c[None, None, :])
    )
    kp_cp = np.asarray(
        g_corep.k_perp2(kx[None, :, None], ky0[:, None, None], th_c[None, None, :])
    )
    assert float(np.max(np.abs(kp_c0))) > 1.0e-2
    np.testing.assert_allclose(kp_c0, kp_cp, rtol=1.0e-3, atol=1.0e-7)
    cv_c0, _ = g_core0.drift_components(kx, ky0, th_c)
    cv_cp, _ = g_corep.drift_components(kx, ky0, th_c)
    assert float(np.max(np.abs(np.asarray(cv_c0)))) > 1.0e-3
    np.testing.assert_allclose(
        np.asarray(cv_c0), np.asarray(cv_cp), rtol=1.0e-3, atol=1.0e-7
    )

    # Smooth AD remains intact at nonzero shear.
    out_nz, req_nz, scales_nz, wout_nz = _synthetic_3d_boozer_output(
        d_iota_ds=-0.15, pressure_slope=0.0
    )

    def shear_loss(iota_slope_scale: jnp.ndarray) -> jnp.ndarray:
        iota_base = out_nz["iota_b"][2]
        mod_out = {
            **out_nz,
            "iota_b": iota_base + (out_nz["iota_b"] - iota_base) * iota_slope_scale,
        }
        res = _core_mapping_from_boozer_output(
            mod_out,
            req_nz,
            scales_nz,
            wout=wout_nz,
            alpha=0.0,
            surface_stencil_width=None,
            surface_indices=None,
        )
        return jnp.sum(res["gds22"] ** 2) + jnp.sum(res["cvdrift0"] ** 2)

    g_s_ad = float(jax.grad(shear_loss)(jnp.asarray(1.0, dtype=jnp.float64)))
    eps = by_precision(1.0e-6, 1.0e-3)
    g_s_fd = float((shear_loss(1.0 + eps) - shear_loss(1.0 - eps)) / (2.0 * eps))
    assert g_s_ad == pytest.approx(g_s_fd, rel=by_precision(1.0e-6, 1.0e-2))
