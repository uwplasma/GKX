"""Unit contracts: differentiable geometry objectives."""

from __future__ import annotations


# ---- test_differentiable_geometry_bridge.py ----

from contextlib import contextmanager
import sys
import types
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4
import numpy as np
import pytest

import gkx.geometry.autodiff_checks as diff_autodiff
import gkx.geometry.differentiable as diff_geom
import gkx.geometry.vmec_boozer_core as vmec_boozer_core
import gkx.geometry.vmec_tensor_mapping as vmec_tensor_mapping
from gkx.geometry.backend_discovery import (
    _find_importable_module,
    _is_traced,
)
from gkx.geometry.autodiff_checks import finite_difference_jacobian
from gkx.geometry.differentiable import (
    booz_xform_spectral_sensitivity_report,
    geometry_inverse_design_report,
    geometry_sensitivity_report,
)
from gkx.geometry.flux_tube_contract import (
    flux_tube_geometry_from_mapping,
    flux_tube_geometry_observables,
    geometry_observable_names,
)
from gkx.geometry.numerics import (
    _interp_radial,
    _radial_derivative_array,
    _radial_derivative_profile,
)
from support.helpers import by_precision
from support.reference_physics import (
    _array_parity_metrics,
    _scalar_parity_metrics,
)
from gkx.geometry.vmec_field_line_sampling import _vmec_splines
from gkx.geometry.vmec_boozer_core import (
    flux_tube_geometry_from_vmec_boozer_state,
    vmex_boozer_equal_arc_core_profiles_from_state,
)


@contextmanager
def _restored_backend_imports():
    """Backend discovery may intentionally replace modules and prepend paths."""

    def optional(name):
        return any(
            name == root or name.startswith(root + ".")
            for root in ("vmex", "booz_xform_jax")
        )

    modules = {name: module for name, module in sys.modules.items() if optional(name)}
    paths = sys.path.copy()
    try:
        yield
    finally:
        sys.path[:] = paths
        for name in list(sys.modules):
            if optional(name):
                sys.modules.pop(name)
        sys.modules.update(modules)


@pytest.fixture(autouse=True)
def _isolate_backend_imports():
    with _restored_backend_imports():
        yield


def _sample_mapping() -> dict[str, object]:
    theta = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    ones = np.ones_like(theta)
    zeros = np.zeros_like(theta)
    return {
        "theta": theta,
        "gradpar": 0.7 * ones,
        "bmag": 1.0 + 0.05 * np.cos(theta),
        "bgrad": 0.05 * np.sin(theta),
        "gds2": ones,
        "gds21": zeros,
        "gds22": ones,
        "cvdrift": 0.2 * np.cos(theta),
        "gbdrift": 0.2 * np.cos(theta),
        "cvdrift0": zeros,
        "gbdrift0": zeros,
        "jacobian": ones,
        "grho": ones,
        "q": 1.7,
        "s_hat": 0.4,
        "R0": 1.5,
        "nfp": 5,
    }


def test_flux_tube_geometry_from_mapping_builds_solver_contract() -> None:
    geom = flux_tube_geometry_from_mapping(_sample_mapping(), source_model="vmex:test")

    assert geom.source_model == "vmex:test"
    assert geom.theta.shape == (8,)
    assert geom.nfp == 5
    assert geom.gradpar() == pytest.approx(0.7)
    assert np.allclose(
        np.asarray(geom.bmag(jnp.asarray(geom.theta))), np.asarray(geom.bmag_profile)
    )
    observables = np.asarray(flux_tube_geometry_observables(geom))
    assert observables.shape == (len(geometry_observable_names()),)
    assert np.all(np.isfinite(observables))


def test_flux_tube_geometry_from_vmec_boozer_state_wraps_in_memory_bridge(
    monkeypatch,
) -> None:
    assert flux_tube_geometry_from_vmec_boozer_state is (
        vmec_boozer_core.flux_tube_geometry_from_vmec_boozer_state
    )
    calls: list[dict[str, object]] = []

    def fake_core_profiles(state, static, indata, wout, **kwargs):  # noqa: ANN001, ANN202
        calls.append(
            {
                "state": state,
                "static": static,
                "indata": indata,
                "wout": wout,
                **kwargs,
            }
        )
        return _sample_mapping()

    monkeypatch.setattr(
        vmec_boozer_core,
        "vmex_boozer_equal_arc_core_profiles_from_state",
        fake_core_profiles,
    )

    geom = flux_tube_geometry_from_vmec_boozer_state(
        "state",
        "static",
        "indata",
        "wout",
        surface_index=3,
        torflux=0.42,
        alpha=0.25,
        ntheta=16,
        mboz=21,
        nboz=23,
        jit=True,
        surface_stencil_width=5,
        reference_length=1.7,
        reference_b=2.3,
        source_model="unit-test-vmec-boozer",
    )

    assert geom.source_model == "unit-test-vmec-boozer"
    assert geom.theta.shape == (8,)
    assert len(calls) == 1
    assert calls[0]["surface_index"] == 3
    assert calls[0]["torflux"] == 0.42
    assert calls[0]["alpha"] == 0.25
    assert calls[0]["ntheta"] == 16
    assert calls[0]["mboz"] == 21
    assert calls[0]["nboz"] == 23
    assert calls[0]["jit"] is True
    assert calls[0]["surface_stencil_width"] == 5
    assert calls[0]["reference_length"] == 1.7
    assert calls[0]["reference_b"] == 2.3


def test_flux_tube_geometry_from_mapping_rejects_bad_contracts() -> None:
    bad = _sample_mapping()
    bad.pop("bmag")
    with pytest.raises(ValueError, match="bmag"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bad["gds2"] = np.ones((2, 2))
    with pytest.raises(ValueError, match="gds2"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    gradpar = np.asarray(bad["gradpar"]).copy()
    gradpar[-1] = 0.9
    bad["gradpar"] = gradpar
    with pytest.raises(ValueError, match="gradpar"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bad["gds21"] = np.ones(7)
    with pytest.raises(ValueError, match="length"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bad["q"] = np.ones(2)
    with pytest.raises(ValueError, match="q"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bmag = np.asarray(bad["bmag"]).copy()
    bmag[2] = np.nan
    bad["bmag"] = bmag
    with pytest.raises(ValueError, match="non-finite"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bad["q"] = np.nan
    with pytest.raises(ValueError, match="q.*non-finite"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    bad["nfp"] = 0
    with pytest.raises(ValueError, match="nfp"):
        flux_tube_geometry_from_mapping(bad)

    bad = _sample_mapping()
    for key, value in list(bad.items()):
        if isinstance(value, np.ndarray):
            bad[key] = value[:0]
    with pytest.raises(ValueError, match="theta"):
        flux_tube_geometry_from_mapping(bad)


def _vacuum_torus_mapping(gradpar: float) -> dict[str, object]:
    """Large-aspect vacuum torus, B = B0 R0 / R (epsilon = 0.1).

    With iota = 0 the field is purely toroidal, so b.grad(theta) = 0 exactly.
    """

    mapping = _sample_mapping()
    theta = np.asarray(mapping["theta"])
    mapping["bmag"] = 1.0 / (1.0 + 0.1 * np.cos(theta))
    mapping["gradpar"] = gradpar * np.ones_like(theta)
    return mapping


def test_flux_tube_geometry_from_mapping_refuses_vanishing_gradpar() -> None:
    # gradient_measurements 2.6: gradpar 3e-14 at iota near 0 was accepted silently.
    with pytest.raises(ValueError, match="gradpar"):
        flux_tube_geometry_from_mapping(_vacuum_torus_mapping(0.0))

    def observables(gradpar):
        mapping = _vacuum_torus_mapping(0.0)
        mapping["gradpar"] = gradpar * jnp.ones_like(jnp.asarray(mapping["theta"]))
        geom = flux_tube_geometry_from_mapping(mapping, validate_finite=False)
        return jnp.append(flux_tube_geometry_observables(geom), geom.gradpar_value)

    traced = jax.jit(observables)
    assert np.all(np.isnan(np.asarray(traced(0.0))))
    # Seeded QA mapping of the same report: gradpar = 0.0345 is unchanged.
    out = np.asarray(traced(0.0345))
    assert np.all(np.isfinite(out))
    assert out[-1] == pytest.approx(0.0345, rel=1e-6)
    geom = flux_tube_geometry_from_mapping(_vacuum_torus_mapping(0.0345))
    assert geom.gradpar() == pytest.approx(0.0345, rel=by_precision(1e-12, 1e-6))


def test_vmex_discovery_finds_a_checkout_named_after_the_repository(
    tmp_path: Path, monkeypatch
) -> None:
    # `git clone https://github.com/uwplasma/VMEX` creates VMEX/; a lowercase
    # vmex/ from an older clone must keep working, and on a case-insensitive
    # file system the two names must not list the same checkout twice. Where
    # both directories can exist, vmex comes first, as before the rename.
    import gkx.geometry.backend_discovery as discovery

    checkout = tmp_path / "local" / "VMEX"
    checkout.mkdir(parents=True)
    expected = [checkout]
    if not (tmp_path / "local" / "vmex").exists():
        (tmp_path / "local" / "vmex").mkdir()
        expected.insert(0, tmp_path / "local" / "vmex")
    monkeypatch.setattr(discovery.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(discovery, "_find_importable_module", lambda name, paths: None)
    monkeypatch.delenv("GKX_VMEX_PATH", raising=False)

    paths = discovery.discover_differentiable_geometry_backends()["vmex_paths"]

    assert [Path(path) for path in paths if Path(path).is_relative_to(tmp_path)] == [
        path.resolve() for path in expected
    ]


def test_vmex_discovery_keeps_a_vmex_imported_from_a_lowercase_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    # An older clone lives in vmex/. Re-importing vmex drops its pytree
    # registrations, so discovery must keep the module it already imported,
    # including on a case-insensitive file system where VMEX also reaches it.
    import gkx.geometry.backend_discovery as discovery

    checkout = tmp_path / "local" / "vmex"
    (checkout / "vmex").mkdir(parents=True)
    (checkout / "vmex" / "__init__.py").write_text("", encoding="utf-8")
    source = tmp_path / "local" / "GKX" / "src" / "gkx" / "geometry" / "discovery.py"
    monkeypatch.setattr(discovery, "__file__", str(source))
    monkeypatch.setattr(discovery.Path, "home", lambda: tmp_path)
    monkeypatch.delenv("GKX_VMEX_PATH", raising=False)
    for name in [m for m in sys.modules if m == "vmex" or m.startswith("vmex.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.syspath_prepend(str(checkout))
    imported = __import__("vmex")
    monkeypatch.setitem(sys.modules, "vmex", imported)

    paths = discovery.discover_differentiable_geometry_backends()["vmex_paths"]

    assert [Path(path).samefile(checkout) for path in paths] == [True]
    assert sys.modules["vmex"] is imported


def test_differentiable_backend_path_helpers_prefer_configured_checkout(
    tmp_path: Path, monkeypatch
) -> None:
    installed_root = tmp_path / "installed"
    local_root = tmp_path / "local_vmec"
    installed_pkg = installed_root / "vmex"
    local_pkg = local_root / "vmex"
    installed_pkg.mkdir(parents=True)
    local_pkg.mkdir(parents=True)
    (installed_pkg / "__init__.py").write_text(
        "marker = 'installed'\n", encoding="utf-8"
    )
    (local_pkg / "__init__.py").write_text("marker = 'local'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(installed_root))
    sys.modules.pop("vmex", None)

    installed = __import__("vmex")
    assert installed.marker == "installed"

    module = _find_importable_module("vmex", [local_root])

    assert module is not None
    assert module.marker == "local"
    assert str(local_pkg) in str(module.__file__)


def test_booz_xform_spectral_sensitivity_report_is_bounded_when_available() -> None:
    for name in ("booz_xform_jax", "booz_xform_jax.jax_api"):
        sys.modules.pop(name, None)

    # float32: a step near eps32^(1/3) keeps the centred difference out of rounding.
    step = by_precision(2.0e-5, 3.0e-3)
    report = booz_xform_spectral_sensitivity_report(ripple=0.05, fd_step=step)

    assert "available" in report
    if not report["available"]:
        assert report["objective"] is None
        return

    assert float(report["objective"]) > 0.0
    assert float(report["max_abs_ad_fd_error"]) < by_precision(1.0e-7, 1.0e-4)
    assert np.asarray(report["bmnc_b"]).shape == (1, 2)


def test_from_vmex_preserves_geometry_vjp(monkeypatch) -> None:
    """The thin public adapter must not sever VMEX array derivatives."""

    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)
    ones = jnp.ones_like(theta)

    def gk_fieldline_geometry(state, _runtime, **_kwargs):
        return {
            "theta": theta,
            "gradpar": 0.5 * ones,
            "bmag": 1.0 + state * jnp.cos(theta),
            "bgrad": state * jnp.sin(theta),
            "gds2": 1.1 * ones,
            "gds21": -0.2 * ones,
            "gds22": 0.9 * ones,
            "cvdrift": 0.3 * ones,
            "cvdrift0": 0.0 * ones,
            "gbdrift": 0.25 * ones,
            "gbdrift0": 0.0 * ones,
            "grho": ones,
            "jacobian": 1.2 * ones,
            "nfp": 1,
            "vmex": {"L_ref": 1.5, "B_ref": 2.0},
        }

    monkeypatch.setattr(
        vmec_tensor_mapping,
        "_import_vmex_turbulence",
        lambda: types.SimpleNamespace(gk_fieldline_geometry=gk_fieldline_geometry),
    )
    derivative = jax.grad(
        lambda amplitude: jnp.sum(
            vmec_tensor_mapping.from_vmex(
                amplitude, object(), ntheta=theta.size, validate_finite=False
            ).bmag_profile
            * jnp.cos(theta)
        )
    )(jnp.asarray(0.05))
    assert derivative == pytest.approx(float(jnp.sum(jnp.cos(theta) ** 2)))


def test_vmex_adapters_name_the_install_when_vmex_is_absent(monkeypatch) -> None:
    class Missing:  # these imports fail as for modules that are not installed
        names = {"vmex": "vmex"}  # import -> the module reported missing

        def find_spec(self, name, *args):
            if name in self.names:
                missing = self.names[name]
                raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

    for name in [n for n in sys.modules if n == "vmex" or n.startswith("vmex.")]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [Missing(), *sys.meta_path])
    calls = (
        lambda: vmec_tensor_mapping.from_vmex(object(), object()),
        lambda: vmec_tensor_mapping.from_vmex_mirror(object(), object(), object()),
    )
    for call in calls:
        with pytest.raises(ImportError, match="pip install vmex "):
            call()
    # VMEX present without the adapter modules, as an older release: upgrade.
    Missing.names = {"vmex.core": "vmex.core", "vmex.mirror": "vmex.mirror"}
    monkeypatch.setitem(sys.modules, "vmex", types.ModuleType("vmex"))
    sys.modules["vmex"].__path__ = []
    for call in calls:
        with pytest.raises(ImportError, match="pip install -U vmex"):
            call()
    # A dependency missing inside VMEX is reported as itself.
    Missing.names = {"vmex.core": "vmex_dep", "vmex.mirror": "vmex_dep"}
    for call in calls:
        with pytest.raises(ImportError, match="^No module named 'vmex_dep'$"):
            call()


def test_from_vmex_mirror_is_a_thin_lazy_adapter(monkeypatch) -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)
    ones, zeros = jnp.ones_like(theta), jnp.zeros_like(theta)
    calls = []

    def owner(*args, **kwargs):
        calls.append((args, kwargs))
        return {
            "theta": theta,
            "gradpar": 0.2 * ones,
            "bmag": 1.0 + 0.2 * jnp.cos(theta),
            "bgrad": -0.04 * jnp.sin(theta) / (1.0 + 0.2 * jnp.cos(theta)),
            "gds2": ones,
            "gds21": zeros,
            "gds22": ones,
            "cvdrift": 0.8 * ones,
            "gbdrift": 0.6 * ones,
            "cvdrift0": 0.4 * ones,
            "gbdrift0": 0.2 * ones,
        }

    original_import = vmec_tensor_mapping.importlib.import_module
    module = types.SimpleNamespace(gk_closed_fieldline_geometry=owner)
    monkeypatch.setattr(
        vmec_tensor_mapping.importlib,
        "import_module",
        lambda name: (
            module if name == "vmex.mirror.turbulence" else original_import(name)
        ),
    )
    inputs = (object(), object(), object())
    geometry = vmec_tensor_mapping.from_vmex_mirror(
        *inputs,
        axial_flux_derivative=0.02,
        radial_index=3,
        ntheta=16,
    )
    assert geometry.source_model == "vmex:mirror.turbulence"
    assert geometry.theta.shape == (16,)
    assert calls == [
        (
            inputs,
            {"axial_flux_derivative": 0.02, "radial_index": 3, "ntheta": 16},
        )
    ]
    np.testing.assert_allclose(geometry.bmag_profile, 1.0 + 0.2 * jnp.cos(theta))
    # VMEX's mapping has GS2's drifts, twice GKX's; from_vmex and from_vmex_wout
    # go through the same conversion.
    for name, value in (("cv", 0.4), ("gb", 0.3), ("cv0", 0.2), ("gb0", 0.1)):
        np.testing.assert_allclose(getattr(geometry, f"{name}_profile"), value)


def test_vmex_boozer_equal_arc_core_profiles_supports_surface_stencil(
    monkeypatch,
) -> None:
    boozer_tables_mod = types.ModuleType("vmex.core.boozer_tables")
    booz_api = types.ModuleType("booz_xform_jax.jax_api")
    captured: dict[str, list[int] | None] = {}

    def boozer_input_tables(state, runtime, j):
        return {
            "rmnc": jnp.asarray([2.0 + 0.02 * j, 0.03], dtype=jnp.float64),
            "zmns": jnp.asarray([0.0, 0.12], dtype=jnp.float64),
            "lmns": jnp.asarray([0.0, 0.01], dtype=jnp.float64),
            "bmnc": jnp.asarray([1.0 + 0.01 * j, 0.04], dtype=jnp.float64),
            "bsubumnc": jnp.asarray([0.08, 0.0], dtype=jnp.float64),
            "bsubvmnc": jnp.asarray([1.1, 0.0], dtype=jnp.float64),
            "iota": jnp.asarray(0.42 + 0.01 * j, dtype=jnp.float64),
            "G": jnp.asarray(1.1, dtype=jnp.float64),
            "I": jnp.asarray(0.08, dtype=jnp.float64),
            "xm": np.asarray([0, 1], dtype=np.int32),
            "xn": np.asarray([0, 0], dtype=np.int32),
        }

    def prepare_booz_xform_constants_from_inputs(*args, **kwargs):
        # the bridge takes the mode table from the grids, not from the output
        return object(), types.SimpleNamespace(xm_b=[0, 1], xn_b=[0, 0])

    def booz_xform_from_inputs(*, surface_indices=None, **kwargs):
        if surface_indices is None:
            idx = jnp.arange(5, dtype=jnp.int32)
            captured["surface_indices"] = None
        else:
            idx = jnp.asarray(surface_indices, dtype=jnp.int32)
            captured["surface_indices"] = [int(x) for x in np.asarray(idx)]
        s = idx.astype(jnp.float64)
        rows = idx.size
        return {
            "bmnc_b": jnp.stack((1.0 + 0.01 * s, 0.04 + 0.002 * s), axis=1),
            "rmnc_b": jnp.stack((2.0 + 0.02 * s, 0.03 + 0.001 * s), axis=1),
            "zmns_b": jnp.stack((jnp.zeros(rows), 0.12 + 0.003 * s), axis=1),
            "pmns_b": jnp.stack((jnp.zeros(rows), 0.01 + 0.001 * s), axis=1),
            "iota_b": 0.42 + 0.01 * s,
            "buco_b": 0.08 + 0.002 * s,
            "bvco_b": 1.1 + 0.01 * s,
            "ixm_b": jnp.asarray([0, 1], dtype=jnp.int32),
            "ixn_b": jnp.asarray([0, 0], dtype=jnp.int32),
            "ns_b": 5,
            "jlist": idx + 2,
        }

    boozer_tables_mod.boozer_input_tables = boozer_input_tables
    booz_api.prepare_booz_xform_constants_from_inputs = (
        prepare_booz_xform_constants_from_inputs
    )
    booz_api.booz_xform_from_inputs = booz_xform_from_inputs
    monkeypatch.setitem(sys.modules, "vmex.core.boozer_tables", boozer_tables_mod)
    monkeypatch.setitem(sys.modules, "booz_xform_jax.jax_api", booz_api)

    state = types.SimpleNamespace(R_cos=jnp.ones((6, 2), dtype=jnp.float64))
    runtime = object()  # no .resolution: forces the from-inputs constants path
    wout = types.SimpleNamespace(
        signgs=-1, Aminor_p=1.0, phi=np.asarray([0.0, -np.pi]), nfp=4
    )
    mapping = vmex_boozer_equal_arc_core_profiles_from_state(
        state,
        runtime,
        inp=object(),
        wout=wout,
        ntheta=8,
        surface_stencil_width=3,
    )

    assert captured["surface_indices"] == [1, 2, 3]
    assert mapping["surface_stencil_width"] == 3
    assert mapping["boozer_surface_indices"] == [1, 2, 3]
    assert np.all(np.isfinite(np.asarray(mapping["bmag"])))

    zero_flux_mapping = vmex_boozer_equal_arc_core_profiles_from_state(
        state,
        runtime,
        inp=object(),
        wout=types.SimpleNamespace(
            signgs=-1, Aminor_p=1.0, phi=np.asarray([0.0, 0.0]), nfp=4
        ),
        ntheta=8,
        surface_stencil_width=3,
        reference_b=1.0,
    )
    for key in ("gds2", "gds21", "gds22", "grho", "cvdrift", "gbdrift", "jacobian"):
        assert np.all(np.isfinite(np.asarray(zero_flux_mapping[key])))

    with pytest.raises(ValueError, match="surface_stencil_width"):
        vmex_boozer_equal_arc_core_profiles_from_state(
            state,
            runtime,
            inp=object(),
            wout=wout,
            ntheta=8,
            surface_stencil_width=2,
        )


def test_vmex_boozer_surface_stencil_indices_remain_static_under_ad() -> None:
    indices = vmec_boozer_core._surface_indices_for_stencil(
        surface_stencil_width=3, ns_full=6, torflux=0.5
    )

    assert isinstance(indices, np.ndarray)
    np.testing.assert_array_equal(indices, [1, 2, 3])
    derivative = jax.jit(jax.grad(lambda value: value * jnp.sum(jnp.asarray(indices))))(
        jnp.asarray(2.0)
    )
    np.testing.assert_allclose(derivative, 6.0)


@pytest.mark.parametrize(
    ("kwargs", "state_shape", "error", "match"),
    [
        (dict(ntheta=3), (6, 4), ValueError, "ntheta"),
        (dict(mboz=20), (6, 4), ValueError, "mboz and nboz"),
        (dict(nboz=20), (6, 4), ValueError, "mboz and nboz"),
        ({}, (6,), RuntimeError, "two-dimensional"),
        ({}, (2, 4), RuntimeError, "three radial"),
        (dict(surface_index=0), (6, 4), ValueError, "interior"),
        (dict(surface_index=5), (6, 4), ValueError, "interior"),
        (dict(torflux=1.0), (6, 4), ValueError, "torflux"),
        (dict(surface_stencil_width=2), (6, 4), ValueError, "stencil"),
        (dict(npol=0), (6, 4), ValueError, "npol"),
        (dict(npol=2.0), (6, 4), ValueError, "npol"),
    ],
)
def test_boozer_core_request_refuses_bad_resolution_and_surface(
    kwargs, state_shape, error, match
) -> None:
    base = dict(
        surface_index=None,
        torflux=None,
        ntheta=8,
        mboz=21,
        nboz=21,
        surface_stencil_width=None,
    )
    state = types.SimpleNamespace(R_cos=np.zeros(state_shape))
    with pytest.raises(error, match=match):
        vmec_boozer_core._resolve_boozer_core_request(state, **{**base, **kwargs})
    request = vmec_boozer_core._resolve_boozer_core_request(
        types.SimpleNamespace(R_cos=np.zeros((6, 4))), **base
    )
    assert (request.surface_index, request.ns_full) == (3, 6)
    assert request.torflux == pytest.approx(3.0 / 5.0)


def test_boozer_core_helpers_clamp_stencils_and_refuse_unsupported_inputs() -> None:
    core = vmec_boozer_core
    assert core._grid_mode_limits(8, 6) == (3, 2)
    assert core._grid_mode_limits(1, 1) == (0, 0)
    assert (
        core._surface_indices_for_stencil(
            surface_stencil_width=None, ns_full=6, torflux=0.5
        )
        is None
    )
    # A stencil wider than the half mesh shrinks to it; an edge target slides inward.
    np.testing.assert_array_equal(
        core._surface_indices_for_stencil(
            surface_stencil_width=9, ns_full=6, torflux=0.5
        ),
        np.arange(5),
    )
    np.testing.assert_array_equal(
        core._surface_indices_for_stencil(
            surface_stencil_width=3, ns_full=10, torflux=0.99
        ),
        [6, 7, 8],
    )
    lasym = types.SimpleNamespace(resolution=types.SimpleNamespace(lasym=True))
    with pytest.raises(NotImplementedError, match="symmetric"):
        core._boozer_xform_inputs_from_state(
            None, lasym, inp=None, wout=None, boozer_tables_mod=None, ns_full=6
        )
    for bmnc, match in ((np.zeros(4), "shape"), (np.zeros((1, 4)), "two radial")):
        with pytest.raises(RuntimeError, match=match):
            core._boozer_surface_grid(
                {"bmnc_b": bmnc}, base_dtype=jnp.float64, ns_full=6
            )
    with pytest.raises(ValueError, match="unknown VMEC/Boozer case"):
        core.resolve_vmex_case_input_path("no_such_case_anywhere")


def _nonuniform_phi(ns: int, aphi: tuple[float, ...]) -> np.ndarray:
    x = np.linspace(0.0, 1.0, ns)
    return -2.5 * sum(a * x ** (k + 1) for k, a in enumerate(aphi))


NONUNIFORM_APHI = ((0.5, 0.5), (0.2, 0.8), (0.6, 0.2, 0.2))


@pytest.mark.parametrize("aphi", NONUNIFORM_APHI)
@pytest.mark.parametrize("ns", (33, 65))
def test_boozer_rows_are_labelled_by_flux_on_a_nonuniform_vmec_mesh(ns, aphi) -> None:
    """Profiles linear in flux come back at the requested flux for any ``APHI``."""

    core, s = vmec_boozer_core, 0.375
    phi = _nonuniform_phi(ns, aphi)
    flux = core._flux_labels(phi, ns)
    half = 0.5 * (flux[:-1] + flux[1:])
    rows = np.arange(ns - 1)[3:-3]  # a stencil keeps only some of the rows
    zero = np.zeros((rows.size, 1))
    out = {k: zero for k in ("rmnc_b", "zmns_b", "pmns_b")}
    out |= {"bmnc_b": (1.0 + 0.2 * half[rows])[:, None], "jlist": rows + 2}
    out |= {
        "iota_b": 0.4 + 0.3 * half[rows],
        "buco_b": zero[:, 0],
        "bvco_b": zero[:, 0],
    }
    request = core._BoozerCoreRequest(
        8, 21, 21, jnp.zeros((ns, 1)), ns, ns // 2, s, flux=flux
    )
    _, s_half, spacing = core._boozer_surface_grid(
        out, base_dtype=jnp.float64, ns_full=ns, flux=flux
    )
    wout = types.SimpleNamespace(pres=np.r_[0.0, 10.0 - 4.0 * half])
    got = core._interpolate_boozer_radial_profiles(
        out, request, wout=wout, s_half=s_half, radial_spacing=spacing
    )
    iota = 0.4 + 0.3 * s
    assert float(got.iota) == pytest.approx(iota, rel=1e-12)
    assert float(got.s_hat) == pytest.approx(-2.0 * s * 0.3 / iota, rel=1e-12)
    assert float(got.d_bmnc_b_d_s[0]) == pytest.approx(0.2, rel=1e-12)
    assert float(got.d_pressure_ds) == pytest.approx(-4.0, rel=1e-12)
    picked = core._surface_indices_for_stencil(
        surface_stencil_width=3, ns_full=ns, torflux=s, flux=flux
    )
    assert half[picked[0]] < s < half[picked[-1]]


@pytest.mark.parametrize("aphi", NONUNIFORM_APHI)
def test_vmec_file_splines_are_labelled_by_flux(aphi) -> None:
    ns, s = 33, 0.375
    phi = _nonuniform_phi(ns, aphi)
    half = 0.5 * (phi[:-1] + phi[1:]) / phi[-1]
    file = netCDF4.Dataset("flux.nc", "w", diskless=True)
    file.createDimension("radius", ns)
    for name, value in dict(ns=ns, nfp=3, Aminor_p=1.0, raxis_cc=1.0).items():
        file.createVariable(name, "f8")[...] = value
    pres, iotas = 10.0 - 4.0 * half, 0.4 + 0.3 * half
    for name, rows in dict(phi=phi[1:], pres=pres, iotas=iotas).items():
        file.createVariable(name, "f8", ("radius",))[:] = np.r_[0.0, rows]
    mode = (1.0 + 0.2 * half)[None, :]
    names = ("rmnc_b", "zmns_b", "numns_b", "gmnc_b", "bmnc_b")
    booz = types.SimpleNamespace(
        **{k: mode for k in names}, Boozer_G=half, Boozer_I=half
    )
    booz.mnboz, booz.mboz, booz.nboz, booz.xm_b, booz.xn_b = 1, 1, 0, [0], [0]
    splines = _vmec_splines(file, booz)
    file.close()
    assert float(splines.iota(s)) == pytest.approx(0.4 + 0.3 * s, rel=1e-10)
    assert float(splines.d_iota_d_s(s)) == pytest.approx(0.3, rel=1e-8)
    assert float(splines.d_pressure_d_s(s)) == pytest.approx(-4.0, rel=1e-8)
    assert float(splines.d_bmnc_b_d_s[0](s)) == pytest.approx(0.2, rel=1e-8)


def test_flux_labels_leave_uniform_meshes_alone_and_warn_without_flux() -> None:
    labels = vmec_boozer_core._flux_labels
    uniform = _nonuniform_phi(33, (1.0,))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert labels(uniform, 33) is None
        assert labels(uniform.astype(np.float32), 33) is None
    backward = _nonuniform_phi(33, (2.0, -2.5))
    for phi in (None, "unread", uniform[:5], np.zeros(33), backward):
        with pytest.warns(UserWarning, match="uniform in flux"):
            assert labels(phi, 33) is None
    with pytest.raises(ValueError, match="static under a JAX trace"):
        jax.jit(lambda p: labels(p, 33) or p)(jnp.asarray(uniform))
    with pytest.raises(ValueError, match="not finite"):
        labels(np.r_[uniform[:-1], np.nan], 33)


def test_flux_labels_stay_static_in_a_derivative_by_the_edge_flux(monkeypatch) -> None:
    ns, x = 17, np.linspace(0.0, 1.0, 17)
    ring, zero = jnp.ones((ns, 1)), jnp.zeros((ns, 1))
    chain = types.SimpleNamespace(
        R_even=ring, R_odd=zero, dZ_dtheta_even=ring, dZ_dtheta_odd=zero
    )
    fields = types.SimpleNamespace(pressure=jnp.ones(ns))
    vmec = types.SimpleNamespace(_field_chain=lambda *_: (chain, 0, 0, fields, 0))
    monkeypatch.setitem(sys.modules, "vmex", types.ModuleType("vmex"))
    monkeypatch.setitem(sys.modules, "vmex.core", types.ModuleType("vmex.core"))
    monkeypatch.setitem(sys.modules, "vmex.core.statephysics", vmec)
    slope = jnp.asarray(np.r_[0.0, 0.2 + 1.6 * (x[1:] - 0.5 / (ns - 1))])

    def wout(phiedge, **aphi):
        setup = types.SimpleNamespace(phips=phiedge * slope, sqrts=x, signgs=1, **aphi)
        runtime = types.SimpleNamespace(
            setup=setup, trig=types.SimpleNamespace(wint=jnp.ones(1))
        )
        state = types.SimpleNamespace(R_cos=ring)
        return vmec_boozer_core.vmex_reference_wout_from_state(state, runtime, None)

    def edge(phiedge):
        out = wout(phiedge, aphi=(0.2, 0.8))
        return out.phi[-1], vmec_boozer_core._flux_labels(out.flux, ns)

    slope_of_edge, labels = jax.grad(edge, has_aux=True)(0.5)
    expected = 0.2 * x + 0.8 * x**2  # the flux that APHI = 0.2, 0.8 prescribes
    np.testing.assert_allclose(labels, expected, atol=1e-6)
    np.testing.assert_allclose(edge(0.5)[1], expected, atol=1e-6)
    assert float(slope_of_edge) == pytest.approx(2.0 * np.pi, rel=1e-6)
    with pytest.raises(ValueError, match="static under a JAX trace"):
        jax.grad(
            lambda p: vmec_boozer_core._flux_labels(wout(p).flux, ns) is None or p
        )(0.5)


@pytest.mark.parametrize("edge", (0.0, np.nan, np.inf))
def test_vmec_file_without_a_physical_edge_flux_is_refused(edge) -> None:
    file = netCDF4.Dataset("edge.nc", "w", diskless=True)
    file.createDimension("radius", 33)
    file.createVariable("ns", "i4")[...] = 33
    phi = np.r_[_nonuniform_phi(33, (1.0,))[:-1], edge]
    file.createVariable("phi", "f8", ("radius",))[:] = phi
    with pytest.raises(ValueError, match="invalid edge toroidal flux"):
        _vmec_splines(file, None)
    file.close()


def _differentiable_mapping(params: jnp.ndarray) -> dict[str, object]:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)
    ripple, elongation = params
    ones = jnp.ones_like(theta)
    shear = 0.35 + 0.1 * elongation
    bmag = 1.0 + ripple * jnp.cos(theta) + 0.03 * jnp.cos(2.0 * theta)
    return {
        "theta": theta,
        "gradpar": (0.8 + 0.02 * ripple) * ones,
        "bmag": bmag,
        "bgrad": -ripple * jnp.sin(theta),
        "gds2": 1.0 + (shear * theta - 0.2 * elongation * jnp.sin(theta)) ** 2,
        "gds21": -shear * (shear * theta - 0.2 * elongation * jnp.sin(theta)),
        "gds22": (shear * shear) * ones,
        "cvdrift": jnp.cos(theta) + 0.1 * elongation * jnp.sin(theta) ** 2,
        "gbdrift": jnp.cos(theta) + 0.1 * elongation * jnp.sin(theta) ** 2,
        "cvdrift0": -shear * jnp.sin(theta),
        "gbdrift0": -shear * jnp.sin(theta),
        "jacobian": 1.0 / ((0.8 + 0.02 * ripple) * bmag),
        "grho": ones,
        "q": 1.4 + 0.05 * elongation,
        "s_hat": shear,
        "epsilon": ripple,
        "R0": 1.0,
        "nfp": 5,
    }


def test_flux_tube_geometry_from_mapping_is_tracer_safe_for_geometry_sensitivities() -> (
    None
):
    x64_enabled = bool(jax.config.jax_enable_x64)
    fd_step = 2.0e-5 if x64_enabled else 1.0e-3
    abs_tol = 5.0e-6 if x64_enabled else 1.0e-3
    rel_tol = 5.0e-4 if x64_enabled else 2.0e-3
    params = jnp.asarray([0.08, 0.4], dtype=jnp.float64 if x64_enabled else jnp.float32)

    report = geometry_sensitivity_report(
        _differentiable_mapping, params, fd_step=fd_step
    )

    assert report["observable_names"] == list(geometry_observable_names())
    assert np.asarray(report["jacobian_ad"]).shape == (
        len(geometry_observable_names()),
        2,
    )
    assert np.asarray(report["jacobian_fd"]).shape == (
        len(geometry_observable_names()),
        2,
    )
    assert float(report["max_abs_ad_fd_error"]) < abs_tol
    assert float(report["max_rel_ad_fd_error"]) < rel_tol
    conditioning = report["conditioning"]
    assert conditioning["jacobian_shape"] == [len(geometry_observable_names()), 2]
    assert conditioning["finite_ad_jacobian"] is True
    assert conditioning["finite_fd_jacobian"] is True
    assert conditioning["sensitivity_map_rank"] == 2
    assert np.all(np.isfinite(conditioning["jacobian_singular_values"]))
    assert (
        conditioning["worst_abs_error"]["observable_name"]
        in geometry_observable_names()
    )
    assert conditioning["finite_difference_step_by_parameter"][0]["absolute_step"] == (
        pytest.approx(fd_step)
    )


def test_geometry_tracer_detection_recurses_through_containers() -> None:
    """Container tracer detection keeps validation JAX-transform safe."""

    assert bool(jax.jit(lambda x: _is_traced([x]))(jnp.asarray(1.0)))
    assert bool(jax.jit(lambda x: _is_traced({"x": x}))(jnp.asarray(1.0)))


def test_finite_difference_jacobian_matches_closed_form_linear_map() -> None:
    x64_enabled = bool(jax.config.jax_enable_x64)
    fd_step = 1.0e-5 if x64_enabled else 1.0e-3
    rtol = 1.0e-10 if x64_enabled else 2.0e-4
    atol = 1.0e-10 if x64_enabled else 2.0e-4

    def fn(params: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([2.0 * params[0] - params[1], params[0] + 3.0 * params[1]])

    jac = finite_difference_jacobian(fn, jnp.asarray([0.2, -0.5]), step=fd_step)

    np.testing.assert_allclose(
        np.asarray(jac), np.asarray([[2.0, -1.0], [1.0, 3.0]]), rtol=rtol, atol=atol
    )

    with pytest.raises(ValueError, match="one-dimensional"):
        finite_difference_jacobian(fn, jnp.ones((2, 1)))
    with pytest.raises(ValueError, match="step"):
        finite_difference_jacobian(fn, jnp.ones(2), step=0.0)


def test_observable_gradient_report_preserves_raw_relative_zero_scale_error() -> None:
    @jax.custom_jvp
    def observable(params: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([0.0, 2.0 * params[0]])

    @observable.defjvp
    def _observable_jvp(
        primals: tuple[jnp.ndarray],
        tangents: tuple[jnp.ndarray],
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        params = primals[0]
        tangent = tangents[0]
        return observable(params), jnp.asarray([5.0e-7 * tangent[0], 2.0 * tangent[0]])

    report = diff_autodiff.observable_gradient_validation_report(
        observable,
        jnp.asarray([0.25]),
        fd_step=1.0e-3,
        atol=1.0e-6,
        rtol=1.0e-4,
        condition_number_max=None,
    )

    assert report["passed"] is True
    assert float(report["max_rel_ad_fd_error"]) < 1.0e-4
    assert float(report["max_rel_ad_fd_error_raw"]) > 1.0
    zero_scale_check = report["gradient_checks"][0]
    assert zero_scale_check["passed"] is True
    assert float(zero_scale_check["abs_error"]) < 1.0e-6
    assert float(zero_scale_check["rel_error"]) > 1.0


def test_low_level_radial_and_sampling_helpers_cover_edge_contracts() -> None:
    s_grid = jnp.asarray([0.0, 0.5, 1.0])
    profile = jnp.asarray([1.0, 2.0, 5.0])
    modes = jnp.asarray([[1.0, 10.0], [2.0, 20.0], [5.0, 50.0]])

    assert float(_interp_radial(profile, s_grid, 0.25)) == pytest.approx(1.5)
    assert np.allclose(np.asarray(_interp_radial(modes, s_grid, 0.25)), [1.5, 15.0])
    with pytest.raises(ValueError, match="radial interpolation"):
        _interp_radial(jnp.ones((2, 2, 2)), s_grid[:2], 0.25)

    assert np.allclose(
        np.asarray(_radial_derivative_profile(profile, 0.5)), [2.0, 4.0, 6.0]
    )
    assert np.allclose(
        np.asarray(_radial_derivative_profile(jnp.asarray([3.0]), 0.5)), [0.0]
    )
    with pytest.raises(ValueError, match="one-dimensional"):
        _radial_derivative_profile(jnp.ones((2, 2)), 0.5)

    assert np.allclose(
        np.asarray(_radial_derivative_array(modes, 0.5)),
        [[2.0, 20.0], [4.0, 40.0], [6.0, 60.0]],
    )
    assert np.allclose(
        np.asarray(_radial_derivative_array(jnp.ones((1, 2)), 0.5)), [[0.0, 0.0]]
    )
    with pytest.raises(ValueError, match="two-dimensional"):
        _radial_derivative_array(jnp.ones(2), 0.5)


def test_parity_metric_helpers_report_shape_and_error_scales() -> None:
    mismatch = _array_parity_metrics(np.ones((2,)), np.ones((2, 1)))
    assert mismatch["shape_match"] is False
    assert mismatch["candidate_shape"] == [2]

    metrics = _array_parity_metrics(np.asarray([1.0, 3.0]), np.asarray([1.0, 2.0]))
    assert metrics["shape_match"] is True
    assert metrics["max_abs"] == pytest.approx(1.0)
    assert metrics["normalized_max_abs"] == pytest.approx(0.5)
    assert metrics["candidate_max"] == pytest.approx(3.0)

    scalar = _scalar_parity_metrics(3.0, 2.0)
    assert scalar["abs"] == pytest.approx(1.0)
    assert scalar["rel"] == pytest.approx(0.5)


def test_evaluate_boozer_bmag_on_field_line_matches_axisymmetric_series() -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)
    bmag, dbmag = diff_geom.evaluate_boozer_bmag_on_field_line(
        theta,
        bmnc_b=jnp.asarray([1.0, 0.2]),
        ixm_b=jnp.asarray([0, 1]),
        ixn_b=jnp.asarray([0, 0]),
        iota=0.41,
    )

    np.testing.assert_allclose(
        np.asarray(bmag),
        np.asarray(1.0 + 0.2 * jnp.cos(theta)),
        rtol=1.0e-6,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(dbmag),
        np.asarray(-0.2 * jnp.sin(theta)),
        rtol=1.0e-6,
        atol=1.0e-6,
    )


def test_geometry_sensitivity_report_rejects_nondesign_parameter_array() -> None:
    with pytest.raises(ValueError, match="params"):
        geometry_sensitivity_report(_differentiable_mapping, jnp.ones((2, 1)))


def test_geometry_inverse_design_report_recovers_selected_observables() -> None:
    x64_enabled = bool(jax.config.jax_enable_x64)
    dtype = jnp.float64 if x64_enabled else jnp.float32
    fd_step = 2.0e-5 if x64_enabled else 1.0e-3
    rel_tol = 5.0e-4 if x64_enabled else 3.0e-3
    initial = jnp.asarray([0.035, 0.12], dtype=dtype)
    target_params = jnp.asarray([0.085, 0.34], dtype=dtype)
    target_geom = flux_tube_geometry_from_mapping(
        _differentiable_mapping(target_params),
        validate_finite=False,
    )
    target = flux_tube_geometry_observables(target_geom)[jnp.asarray([1, 2])]

    report = geometry_inverse_design_report(
        _differentiable_mapping,
        initial,
        target,
        observable_indices=[1, 2],
        max_steps=6,
        damping=1.0e-8,
        fd_step=fd_step,
    )

    assert report["observable_names"] == [
        "relative_bmag_ripple",
        "metric_frobenius_rms",
    ]
    assert len(report["history"]) == 7
    assert float(report["final_residual_norm"]) < 1.0e-5
    assert float(report["max_rel_ad_fd_error"]) < rel_tol
    assert report["uq"]["sensitivity_map_rank"] == 2
    assert report["conditioning"]["sensitivity_map_rank"] == 2
    assert report["conditioning"]["worst_rel_error"]["observable_name"] in {
        "relative_bmag_ripple",
        "metric_frobenius_rms",
    }
    covariance = np.asarray(report["uq"]["covariance"])
    assert np.allclose(covariance, covariance.T)
    assert np.all(np.linalg.eigvalsh(covariance) >= -1.0e-16)
    assert float(report["uq"]["jacobian_condition_number"]) < 1.0e5


def test_geometry_inverse_design_report_rejects_invalid_contracts() -> None:
    with pytest.raises(ValueError, match="initial_params"):
        geometry_inverse_design_report(
            _differentiable_mapping,
            jnp.ones((2, 1)),
            jnp.ones(2),
            observable_indices=[1, 2],
        )
    with pytest.raises(ValueError, match="max_steps"):
        geometry_inverse_design_report(
            _differentiable_mapping,
            jnp.ones(2),
            jnp.ones(2),
            observable_indices=[1, 2],
            max_steps=-1,
        )
    with pytest.raises(ValueError, match="damping"):
        geometry_inverse_design_report(
            _differentiable_mapping,
            jnp.ones(2),
            jnp.ones(2),
            observable_indices=[1, 2],
            damping=-1.0,
        )
    with pytest.raises(ValueError, match="observable_indices"):
        geometry_inverse_design_report(
            _differentiable_mapping, jnp.ones(2), jnp.ones(2), observable_indices=[]
        )
    with pytest.raises(ValueError, match="target_observables"):
        geometry_inverse_design_report(
            _differentiable_mapping, jnp.ones(2), jnp.ones(1), observable_indices=[1, 2]
        )
    with pytest.raises(ValueError, match="out-of-range"):
        geometry_inverse_design_report(
            _differentiable_mapping, jnp.ones(2), jnp.ones(1), observable_indices=[99]
        )
