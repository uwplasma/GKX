"""Native DESC reader: DESC's own evaluation, analytic tokamaks, file layouts, errors."""

import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np
import pytest

from gkx.geometry.backend_discovery import geometry_precision
from gkx.geometry.vmec_eik import _convert_equilibrium as convert_equilibrium
from gkx.geometry.vmec_eik import desc_fields, desc_iota, desc_to_wout, read_desc

DATA = Path(__file__).parents[2] / "support/data/stellarator_equilibria"
QA = DATA / "qa_small.desc.h5"  # DESC 0.17.4 fit (L = 16, M = N = 5) of a QA wout
R0, A, IOTA = 6.0, 1.0, 0.5
MU0 = 4e-7 * np.pi


def test_qa_fields_match_desc_compute() -> None:
    """DESC 0.17.4 ``eq.compute`` at (rho, theta, zeta) = (0.05, 0.3, 0.1),
    (0.5, 2.0, 1.0), (1.0, 4.0, 2.5): near the axis, mid radius and the edge."""

    ref = {
        "B": [1.001285360785, 1.026952603273, 1.075353312346],
        "B_t": [-0.005482100127, 0.027967307026, 0.094678529508],
        "B_z": [1.279252566505, 1.02755083116, 1.275980469798],
        "jac": [0.001723641928, 0.011400597417, 0.02233831261],
        "lam": [0.003434585005, 0.042026215157, -0.034437230355],
    }
    eq = read_desc(QA)
    nodes = [(0.05, 0.3, 0.1), (0.5, 2.0, 1.0), (1.0, 4.0, 2.5)]
    for i, (r, t, z) in enumerate(nodes):
        got = desc_fields(eq, [r], [t], [z])
        for key, values in ref.items():
            assert float(got[key][0, 0, 0]) == pytest.approx(values[i], rel=1e-9)
    np.testing.assert_allclose(
        desc_iota(eq, [0.05, 0.5, 1.0]), [-0.42228428, -0.42092538, -0.41589295], 1e-7
    )


class Equilibrium(SimpleNamespace):
    """In-memory stand-in: DESC objects are read through the same attribute names."""


class EquilibriaFamily(SimpleNamespace):
    pass


class PowerSeriesProfile(SimpleNamespace):
    pass


def _basis(modes) -> SimpleNamespace:
    return SimpleNamespace(_modes=np.array(modes))


def _power(params, powers) -> PowerSeriesProfile:
    return PowerSeriesProfile(
        _params=np.array(params, float), _basis=_basis([(p, 0, 0) for p in powers])
    )


def _tokamak(handed: int = 1, current: bool = False, **over) -> Equilibrium:
    """Circular tokamak R = R0 + A rho cos(theta), Z = -handed A rho sin(theta),
    lambda = 0, Psi = pi A^2 (B_phi = 1); handed = 1 is DESC's right-handed default."""

    eq = Equilibrium(
        _NFP=1,
        _Psi=np.pi * A**2,
        _sym=True,
        _M=1,
        _N=0,
        _R_lmn=np.array([R0, A]),
        _R_basis=_basis([(0, 0, 0), (1, 1, 0)]),
        _Z_lmn=np.array([-handed * A]),
        _Z_basis=_basis([(1, -1, 0)]),
        _L_lmn=np.zeros(1),
        _L_basis=_basis([(1, -1, 0)]),
        _iota=None if current else _power([IOTA], [0]),
        _current=_power([1.0e6], [2]) if current else None,  # I = 1 MA rho^2
        _pressure=_power([1.0e4, -1.0e4], [0, 2]),
    )
    eq.__dict__.update(over)
    return eq


def _write(node, group: nc.Dataset) -> None:
    """DESC's HDF5 layout: one group per object, ``__class__`` naming it."""

    cls = f"desc.module.{type(node).__name__}"
    group.createVariable("__class__", str)[...] = cls
    for name, value in vars(node).items():
        if isinstance(value, SimpleNamespace):
            _write(value, group.createGroup(name))
        elif isinstance(value, list):
            fam = group.createGroup(name)
            for i, member in enumerate(value):
                _write(member, fam.createGroup(str(i)))
        elif value is None or isinstance(value, str):
            group.createVariable(name, str)[...] = str(value)
        else:
            value = np.asarray(value)
            value = value.astype(np.int8) if value.dtype == bool else value
            dims = tuple(f"{name}_{i}" for i in range(value.ndim))
            for dim, size in zip(dims, value.shape):
                group.createDimension(dim, size)
            group.createVariable(name, value.dtype, dims)[...] = value


def _file(node, path: Path) -> Path:
    with nc.Dataset(path, "w") as root:
        _write(node, root)
    return path


def _wout(path: Path) -> dict[str, np.ndarray]:
    with nc.Dataset(path) as w:
        return {k: np.asarray(w[k][:]) for k in w.variables}


def test_circular_tokamak_has_the_analytic_field_and_vmec_signs(tmp_path: Path) -> None:
    """|B|^2 = 1 + (iota r / R)^2 with B_zeta = R and B_theta = iota r^2 / R (r = A rho);
    in the wout (VMEC's u = -theta): iotas = -iota, B_u = -B_theta, phi(1) = Psi."""

    eq = read_desc(_tokamak())
    rho, th = np.array([0.3, 0.8]), np.linspace(0, 2 * np.pi, 7)
    f = desc_fields(eq, rho, th, [0.0])
    r = A * rho[:, None, None]
    R = R0 + r * np.cos(th)[None, :, None]
    np.testing.assert_allclose(f["B"], np.sqrt(1 + (IOTA * r / R) ** 2), rtol=1e-13)
    np.testing.assert_allclose(f["B_z"], R, rtol=1e-13)
    np.testing.assert_allclose(f["B_t"], IOTA * r**2 / R, rtol=1e-13)
    w = _wout(desc_to_wout(_tokamak(), tmp_path / "w.nc", ns=9))
    s = (np.arange(1, 9) - 0.5) / 8
    np.testing.assert_allclose(w["iotas"][1:], -IOTA)
    np.testing.assert_allclose(w["phi"][-1], np.pi * A**2)
    np.testing.assert_allclose(w["Aminor_p"], A, rtol=1e-12)
    np.testing.assert_allclose(w["raxis_cc"][0], R0)
    np.testing.assert_allclose(w["bsubvmnc"][1:, 0], R0, rtol=1e-12)
    mean_inv_r = 1 / np.sqrt(R0**2 - A**2 * s)  # <1/R> over theta
    np.testing.assert_allclose(w["bsubumnc"][1:, 0], -IOTA * A**2 * s * mean_inv_r)
    np.testing.assert_allclose(w["pres"][1:], 1e4 * (1 - s))
    assert w["zmns"][-1, 1] == pytest.approx(A)  # Z = A sin(u): counter-clockwise u


def test_a_left_handed_equilibrium_is_the_same_plasma_with_b_reversed(
    tmp_path: Path,
) -> None:
    """DESC's ``ensure_positive_jacobian``: theta -> -theta with iota -> -iota is the
    same surfaces with B -> -B (Psi fixed); the wout keeps the geometry and iota and
    turns B_u, B_v and the flux."""

    right = _wout(desc_to_wout(_tokamak(1), tmp_path / "r.nc", ns=6))
    flipped = _tokamak(-1, _iota=_power([-IOTA], [0]))
    left = _wout(desc_to_wout(flipped, tmp_path / "l.nc", ns=6))
    for key, sign in dict(rmnc=1, zmns=1, lmns=1, bmnc=1, iotas=1, phi=-1).items():
        np.testing.assert_allclose(left[key], sign * right[key], atol=1e-13)
    for key in ("bsubumnc", "bsubvmnc"):
        np.testing.assert_allclose(left[key], -right[key], atol=1e-13)


def test_reversed_field_and_one_field_period_keep_the_flux_tube(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wout-route invariants through the reader, on the QA fixture at alpha = 0.4
    (no stellarator symmetry about the line's centre): theta -> -theta with iota ->
    -iota is B -> -B, which negates gds21, gbdrift0 and cvdrift0 only (GKX's x -> -x
    mirror, #332; 4e-13 measured); NFP -> 1 changes nothing beyond sampling. The wouts carry no ``signgs``, which a
    wout reader takes as VMEC's -1: both handednesses are written in VMEC's frame."""

    from dataclasses import replace

    import gkx.geometry.vmec_eik as vmec_eik
    from gkx.workflows.runtime.startup import build_runtime_geometry
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    eq = read_desc(QA)
    odd = {"R": lambda m: m < 0, "Z": lambda m: m < 0, "L": lambda m: m >= 0}
    flipped = SimpleNamespace(
        **{
            **vars(eq),
            "series": {
                x: (m, np.where(odd[x](m[:, 1]), -c, c))
                for x, (m, c) in eq.series.items()
            },
            "iota": lambda r: -eq.iota(r),
        }
    )
    one = SimpleNamespace(
        **{
            **vars(eq),
            "series": {
                x: (np.c_[m[:, :2], m[:, 2] * eq.nfp], c)
                for x, (m, c) in eq.series.items()
            },
            "nfp": 1,
            "N": eq.N * eq.nfp,
        }
    )
    monkeypatch.setattr(vmec_eik, "read_desc", lambda source, index=-1: source)
    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    deck = Path(__file__).parents[3] / "examples/02_linear_stellarator/case_desc.toml"
    cfg, _ = load_runtime_from_toml(deck)
    names = ("bmag", "bgrad", "gds2", "gds21", "gds22", "cv", "gb", "cv0", "gb0")
    tubes = []
    grid_unlinked = replace(cfg.grid, boundary="periodic")
    for k, source in enumerate((eq, flipped, one)):
        wout = desc_to_wout(source, tmp_path / f"w{k}.nc", ns=16)
        geo = replace(cfg.geometry, model="vmec", vmec_file=str(wout), alpha=0.4)
        g = build_runtime_geometry(replace(cfg, grid=grid_unlinked, geometry=geo))
        tubes.append({n: np.asarray(getattr(g, f"{n}_profile")) for n in names})
    base, reversed_b, one_period = tubes
    for n in names:
        peak = np.abs(base[n]).max()
        sign = -1 if n in ("gds21", "cv0", "gb0") else 1
        np.testing.assert_allclose(reversed_b[n], sign * base[n], atol=1e-11 * peak)
        # 2.9e-5 on a fine line (the derivative bgrad): |B| and B_u, B_v are sampled on a
        # zeta grid of 4 N + 2 points per period, which one period of 4 N nfp + 2
        # points does not reproduce, so their non-band-limited parts alias apart.
        np.testing.assert_allclose(one_period[n], base[n], atol=5e-5 * peak)
    assert np.abs(base["gds21"]).max() > 1e-3  # the mirror is visible on this line


def test_current_profile_gives_the_ampere_iota() -> None:
    """Ampere's law around the circular section: mu0 I = oint B_theta dtheta, so with
    I = I1 rho^2, iota = mu0 I1 sqrt(R0^2 - r^2) / (2 Psi) (r = A rho)."""

    eq = read_desc(_tokamak(current=True))
    rho = np.array([0.1, 0.5, 1.0])
    expected = MU0 * 1e6 * np.sqrt(R0**2 - (A * rho) ** 2) / (2 * np.pi * A**2)
    np.testing.assert_allclose(desc_iota(eq, rho), expected, rtol=1e-12)


def test_file_and_object_agree_and_a_family_gives_its_last_member(
    tmp_path: Path,
) -> None:
    family = EquilibriaFamily(_equilibria=[_tokamak(current=True), _tokamak()])
    path = _file(family, tmp_path / "fam.h5")
    rho, th = [0.5], np.linspace(0, 6, 5)
    for source, index, current in ((path, -1, False), (family, 0, True)):
        got = desc_fields(read_desc(source, index), rho, th, [0.0])
        want = desc_fields(read_desc(_tokamak(current=current)), rho, th, [0.0])
        np.testing.assert_allclose(got["B"], want["B"], rtol=1e-14)


def test_coefficients_are_differentiable() -> None:
    """d<|B|>/dR_lmn through jax.grad equals a centred difference."""

    eq = read_desc(_tokamak())
    modes, coef = eq.series["R"]

    def mean_b(c):
        eq.series["R"] = (modes, c)
        return jnp.mean(desc_fields(eq, [0.6], np.linspace(0, 6, 9), [0.0])["B"])

    with geometry_precision():
        grad = jax.grad(mean_b)(jnp.asarray(coef, float))
        h = 1e-6 * np.eye(len(coef))
        fd = [(mean_b(coef + e) - mean_b(coef - e)) / 2e-6 for e in h]
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


@pytest.mark.parametrize(
    ("over", "error", "match"),
    [
        ({"_sym": False}, ValueError, "stellarator-symmetric"),
        ({"_pressure": None}, ValueError, "pressure"),
        ({"_iota": None}, ValueError, "iota or current"),
        (
            {"_iota": SimpleNamespace(_params=np.ones(1))},
            ValueError,
            "SimpleNamespace profiles are not supported",
        ),
        (
            {
                "_iota": type("SplineProfile", (SimpleNamespace,), {})(
                    _params=np.ones(3), _knots=np.linspace(0, 1, 3), _method="cubic"
                )
            },
            ValueError,
            r"SplineProfile\(method='cubic'\).*method='cubic2'",
        ),
    ],
)
def test_unreadable_equilibria_are_refused(
    tmp_path: Path, over: dict, error: type, match: str
) -> None:
    with pytest.raises(error, match=match):
        desc_to_wout(_file(_tokamak(**over), tmp_path / "e.h5"), tmp_path / "w.nc")


def test_a_non_equilibrium_file_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"\(PowerSeriesProfile\)"):
        read_desc(_file(PowerSeriesProfile(_params=np.ones(1)), tmp_path / "p.h5"))
    nc.Dataset(tmp_path / "old.h5", "w").close()  # DESC 0.3 wrote no __class__
    with pytest.raises(ValueError, match="no __class__.*0.4.13 on"):
        read_desc(tmp_path / "old.h5")


def test_a_desc_file_needs_no_desc_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "desc", None)  # import desc now fails
    wout = convert_equilibrium("desc", QA, tmp_path, ns=8)
    with nc.Dataset(wout) as w:
        assert int(w["ns"][:]) == 8 and int(w["nfp"][:]) == 2
        assert float(w["phi"][-1]) == pytest.approx(0.08385727554)


def _copy(src: Path, dst: Path, fmt: str) -> Path:
    with nc.Dataset(src) as a, nc.Dataset(dst, "w", format=fmt) as b:
        for name, dim in a.dimensions.items():
            b.createDimension(name, len(dim))
        for name, var in a.variables.items():
            b.createVariable(name, var.dtype, var.dimensions)[...] = var[...]
    return dst


@pytest.mark.parametrize(
    ("fmt", "ns"),
    # VMEC2000 and VMEX write NetCDF3 64-bit-offset files; a NetCDF4 file with
    # ns = mnmax = 61 has the square (radius, mn_mode) arrays that VMEX can write.
    [("NETCDF3_64BIT_OFFSET", 16), ("NETCDF4", 61)],
)
def test_a_wout_file_alone_builds_the_example_02_geometry(
    fmt: str, ns: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from gkx.workflows.runtime.startup import build_runtime_geometry
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    wout = _copy(desc_to_wout(QA, tmp_path / "w.nc", ns=ns), tmp_path / "wout.nc", fmt)
    for name in ("vmex", "vmec", "desc", "gvec", "booz_xform", "simsopt"):
        monkeypatch.setitem(sys.modules, name, None)  # every equilibrium code absent
    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    deck = Path(__file__).parents[3] / "examples/02_linear_stellarator/case_desc.toml"
    cfg, _ = load_runtime_from_toml(deck)
    geo = replace(cfg.geometry, model="vmec", vmec_file=str(wout))
    geom = build_runtime_geometry(replace(cfg, geometry=geo))
    assert float(geom.q) == pytest.approx(2.3855, rel=2e-3)
    assert np.all(np.isfinite(np.asarray(geom.gds2_profile)))


def test_an_asymmetric_wout_is_refused(tmp_path: Path) -> None:
    """The Boozer splines read rmnc, zmns, bmnc only; lasym terms would be dropped."""

    from gkx.geometry.vmec_state_controls import _load_vmec_boozer_splines

    wout = desc_to_wout(_tokamak(), tmp_path / "w.nc", ns=6)
    with nc.Dataset(wout, "a") as w:
        w["lasym__logical__"][...] = 1
    with pytest.raises(ValueError, match="not stellarator-symmetric"):
        _load_vmec_boozer_splines(wout)


def test_the_wout_is_float64_in_a_float32_session(tmp_path: Path) -> None:
    before = bool(jax.config.read("jax_enable_x64"))
    try:
        jax.config.update("jax_enable_x64", False)
        single = _wout(desc_to_wout(QA, tmp_path / "a.nc", ns=6))
        assert not jax.config.read("jax_enable_x64")  # the caller's precision is kept
        eq = read_desc(QA)  # float64 coefficients; the evaluators follow the session
        assert eq.series["R"][1].dtype == np.float64
        assert desc_fields(eq, [0.5], [0.0], [0.0])["B"].dtype == jnp.float32
        jax.config.update("jax_enable_x64", True)
        assert desc_fields(eq, [0.5], [0.0], [0.0])["B"].dtype == jnp.float64
        jax.config.update("jax_enable_x64", True)
        double = _wout(desc_to_wout(QA, tmp_path / "b.nc", ns=6))
    finally:
        jax.config.update("jax_enable_x64", before)
    for key in ("rmnc", "zmns", "lmns", "bmnc", "iotas"):
        np.testing.assert_array_equal(single[key], double[key])


def test_unreadable_paths_name_the_file(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError, match="is a directory, not a DESC"):
        read_desc(tmp_path)
    (tmp_path / "x.h5").write_text("not hdf5")
    with pytest.raises(ValueError, match=r"x\.h5 is not a DESC output"):
        read_desc(tmp_path / "x.h5")
    with pytest.raises(FileNotFoundError, match="nope.h5 does not exist"):
        read_desc(tmp_path / "nope.h5")
