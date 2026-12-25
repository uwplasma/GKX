"""Minimum resolution (B.3) and the eleven probes of the code review of 2026-11.

Probes 2 to 5 live in ``test_runtime_config.py`` (species and geometry values at load:
``test_runtime_toml_rejects_bad_species_at_load`` and
``test_runtime_toml_rejects_non_finite_geometry_at_load``). Here: probe 1 (a baseline
Krylov point), 6 and 7 (below the resolution minimum), 8 (a run too short to fit),
9 (eager against jit), 10 (a fixed step far above the CFL bound) and 11 (misspelled
keys outside ``[[species]]``). All use the Cyclone deck at (Ny, ntheta) = (8, 8).
"""

from __future__ import annotations

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import gkx
from gkx.config import CycloneBaseCase, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import Species, build_linear_params
from gkx.solvers.linear.integrators import integrate_linear
from gkx.case_paths import (
    ResolutionWarning,
    resolution_shortfalls,
    warn_resolution_shortfalls,
)
from gkx.solvers.linear.krylov import EigenSolveStatus, eigen_status_payload
from gkx.workflows.runtime.startup import build_runtime_linear_params
from gkx.workflows.runtime.toml import load, load_runtime_from_toml
from support.paths import REPO_ROOT

DECK = REPO_ROOT / "examples/01_linear_tokamak/case.toml"
KY = 0.3


def _tiny(nz: int = 8):
    case = load(DECK)
    return case.replace(grid=replace(case.grid, Ny=8, Nz=nz, ntheta=nz, nperiod=1))


def _krylov(case, **options):
    """Solve one Krylov point; return the result and the ResolutionWarnings it raised."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gkx.solve(case, ky_target=KY, solver="krylov", **options)
    return result, [w for w in caught if issubclass(w.category, ResolutionWarning)]


@pytest.fixture(scope="module")
def reference():
    """Probe 1: the baseline point, (Nl, Nm) = (4, 8) on 8 field-line points."""
    result, caught = _krylov(_tiny(), Nl=4, Nm=8)
    return result, caught


def test_probe_1_baseline_point_is_certified_without_a_warning(reference) -> None:
    result, caught = reference
    summary = result.summary()
    assert summary["eigen_certified"] is True
    assert summary["resolution_below_minimum"] is False
    assert not caught
    assert result.gamma == pytest.approx(
        0.09552, rel=1e-3
    )  # float64, measured 0.0955172 (end layer on g; 0.0950404 damping h)


@pytest.mark.parametrize(
    ("label", "nz", "options", "named", "check"),
    [
        (
            "probe 6: (Nl, Nm) = (1, 1)",
            8,
            {"Nl": 1, "Nm": 1},
            ("Nl = 1", "Nm = 1"),
            "dead",
        ),
        ("probe 7: Nz = 2", 2, {"Nl": 4, "Nm": 8}, ("2 points < 8",), "shifted"),
        ("Nz one below", 7, {"Nl": 4, "Nm": 8}, ("7 points < 8",), None),
        ("Nm one below", 8, {"Nl": 2, "Nm": 3}, ("Nm = 3 < 4",), None),
        ("Nl one below", 8, {"Nl": 1, "Nm": 4}, ("Nl = 1 < 2",), None),
        ("exactly at the minimum", 8, {"Nl": 2, "Nm": 4}, (), None),
    ],
)
def test_below_minimum_resolution_warns_once_and_flags_the_eigenpair(
    reference, label, nz, options, named, check
) -> None:
    result, caught = _krylov(_tiny(nz), **options)
    summary = result.summary()
    assert summary["eigen_certified"] is True  # the pair is certified; the grid is not
    assert summary["resolution_below_minimum"] is bool(named), label
    assert len(caught) == (1 if named else 0), label
    for fragment in named:
        assert fragment in str(caught[0].message), label
    base = reference[0].gamma
    if (
        check == "dead"
    ):  # measured 2.3e-19 (float64) against 0.0950; float32 rounding gives more
        assert abs(result.gamma) < 1e-6 < base
    if check == "shifted":  # measured -5.0%
        assert 0.04 < abs(result.gamma / base - 1) < 0.06


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"Nl": 2, "Nm": 4, "Nz": 8}, ()),
        ({"Nl": 1, "Nm": 4, "Nz": 8}, ("[run] Nl = 1 < 2",)),
        ({"Nl": 2, "Nm": 3, "Nz": 8}, ("[run] Nm = 3 < 4",)),
        ({"Nl": 2, "Nm": 4, "Nz": 7}, ("7 points < 8",)),
        ({"Nl": 1, "Nm": 1, "Nz": 2}, ("Nl = 1", "Nm = 1", "2 points")),
        # the Laguerre axis holds mu-grid nodes: its coupling argument does not apply
        ({"Nl": 1, "Nm": 4, "Nz": 8, "nodal": True}, ()),
        ({"Nl": 1, "Nm": 3, "Nz": 8, "nodal": True}, ("Nm = 3",)),
        # per-species counts: a None keeps the state's count
        (
            {"Nl": 4, "Nm": 8, "Nz": 8, "moments": ((None, None, 20.0), (1, 2, 20.0))},
            ("[[species]] 2 Nl = 1", "[[species]] 2 Nm = 2"),
        ),
        ({"Nl": 4, "Nm": 8, "Nz": 8, "moments": ((2, 4, 20.0), (4, None, 20.0))}, ()),
    ],
)
def test_resolution_shortfalls_names_each_key_below_its_minimum(
    kwargs, expected
) -> None:
    found = resolution_shortfalls(**kwargs)
    assert len(found) == len(expected)
    for fragment, text in zip(expected, found):
        assert fragment in text


def test_species_moments_reach_the_check_from_a_deck() -> None:
    case = _tiny()
    species = replace(case.species[0], Nl=1, Nm=2)
    params = build_runtime_linear_params(case.replace(species=[species]), Nm=8)
    found = resolution_shortfalls(Nl=4, Nm=8, Nz=8, moments=params.moments)
    assert [text.split(" <")[0] for text in found] == [
        "[[species]] 1 Nl = 1",
        "[[species]] 1 Nm = 2",
    ]


def test_the_warning_class_is_filterable_and_one_warning_names_every_key() -> None:
    found = resolution_shortfalls(Nl=1, Nm=1, Nz=2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_resolution_shortfalls(found)
    assert len(caught) == 1
    assert all(
        key in str(caught[0].message) for key in ("Nl = 1", "Nm = 1", "2 points")
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # a -W error user is stopped...
        with pytest.raises(ResolutionWarning):
            warn_resolution_shortfalls(found)
        warnings.simplefilter(
            "ignore", ResolutionWarning
        )  # ...and can opt out of this one
        warn_resolution_shortfalls(found)
        with pytest.raises(RuntimeWarning, match="other"):
            warnings.warn("other", RuntimeWarning)


def test_status_payload_carries_the_flag_and_none_without_a_solve() -> None:
    status = EigenSolveStatus("m", "r", 0.0, 1.0, True, resolution_below_minimum=True)
    assert eigen_status_payload(status)["resolution_below_minimum"] is True
    assert (
        eigen_status_payload(replace(status, resolution_below_minimum=False))[
            "resolution_below_minimum"
        ]
        is False
    )
    assert eigen_status_payload(None)["resolution_below_minimum"] is None


def test_a_ky_scan_below_minimum_warns_once_not_once_per_ky() -> None:
    from gkx.runtime import run_runtime_scan

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_runtime_scan(_tiny(), [0.2, 0.3], Nl=1, Nm=1, solver="krylov")
    assert len([w for w in caught if issubclass(w.category, ResolutionWarning)]) == 1


def test_a_nonlinear_run_below_minimum_warns_once() -> None:
    case = load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gkx.solve(case, Nl=1, Nm=2, steps=2, diagnostics=False)
    shown = [w for w in caught if issubclass(w.category, ResolutionWarning)]
    assert len(shown) == 1
    assert "Nl = 1" in str(shown[0].message)


def test_probe_8_a_run_too_short_to_fit_says_the_fit_is_not_settled() -> None:
    case = _tiny(16)
    short = case.replace(time=replace(case.time, t_max=1.0, dt=0.01, sample_stride=10))
    with pytest.warns(RuntimeWarning, match="fit not settled"):
        result = gkx.solve(short, ky_target=KY, Nl=4, Nm=8, solver="time")
    assert result.summary()["fit_settled"] is False


def test_probe_9_eager_and_jitted_integration_agree() -> None:
    import jax
    import jax.numpy as jnp

    config = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=6.28))
    grid = build_spectral_grid(config.grid)
    geometry = SAlphaGeometry.from_config(config.geometry)
    params = build_linear_params([Species(1.0, 1.0, 1.0, 1.0, 2.49, 0.8)], tau_e=1.0)
    cache = build_linear_cache(grid, geometry, params, 2, 4)
    dtype = jnp.complex128 if jax.config.jax_enable_x64 else jnp.complex64
    g0 = jnp.zeros((2, 4, grid.ky.size, grid.kx.size, grid.z.size), dtype)
    g0 = g0.at[0, 0, 1, 0, :].set(1e-3)

    def run(g):
        return integrate_linear(
            g, grid, geometry, params, dt=0.05, steps=20, cache=cache
        )[1]

    jitted = np.asarray(jax.jit(run)(g0))
    with jax.disable_jit():
        eager = np.asarray(run(g0))
    tolerance = (
        1e-12 if jax.config.jax_enable_x64 else 1e-4
    )  # measured 3.8e-16 in float64
    assert np.max(np.abs(jitted - eager)) / np.max(np.abs(eager)) < tolerance


def test_probe_10_a_fixed_step_far_above_the_cfl_bound_does_not_report_success() -> (
    None
):
    case = load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    blown = case.replace(
        time=replace(case.time, method="rk4", dt=2.0, t_max=40.0, fixed_dt=True)
    )
    with pytest.warns(RuntimeWarning, match="the explicit CFL bound"):
        with pytest.raises(RuntimeError, match="non-finite diagnostics"):
            gkx.solve(blown, show_progress=False)


@pytest.mark.parametrize(
    ("section", "typo", "suggestion"),
    [("geometry", "s_hatt = 0.8", "s_hat"), ("time", "dtt = 0.01", "dt")],
)
def test_probe_11_misspelled_keys_outside_species_are_refused_at_load(
    tmp_path: Path, section: str, typo: str, suggestion: str
) -> None:
    deck = tmp_path / "case.toml"
    deck.write_text(f"[{section}]\n{typo}\n", encoding="utf-8")
    with pytest.raises(
        ValueError, match=rf"\[{section}\].*did you mean '{suggestion}'"
    ):
        load_runtime_from_toml(deck)


_DECKS = [
    path
    for path in sorted((REPO_ROOT / "examples").rglob("*.toml"))
    + sorted((REPO_ROOT / "benchmarks" / "cases").glob("*.toml"))
    if path.name != "reference_hsx_nonlinear_adiabatic_electrons.toml"
]


@pytest.mark.parametrize(
    "path", _DECKS, ids=[str(p.relative_to(REPO_ROOT)) for p in _DECKS]
)
def test_no_shipped_deck_is_below_the_minimum_resolution(path: Path) -> None:
    """The check is silent on every shipped deck at the counts the runtime resolves."""
    from gkx.workflows.runtime.startup import _resolve_runtime_hl_dims, _species_moments

    case = load(path)
    cfg, nl, nm = _resolve_runtime_hl_dims(
        case, Nl=None, Nm=None, nonlinear=case.physics.nonlinear
    )
    grid = cfg.grid
    nz = (
        grid.ntheta * (2 * grid.nperiod - 1)
        if grid.ntheta and grid.nperiod
        else grid.Nz
    )
    if cfg.geometry.model in {"vmec", "desc", "gvec"} and grid.ntheta:
        nz = grid.ntheta  # on a VMEC line ntheta counts the points of the whole line
    found = resolution_shortfalls(
        Nl=nl,
        Nm=nm,
        Nz=nz,
        moments=_species_moments(cfg, nm),
        nodal=cfg.run.mu_vperp_max is not None,
    )
    assert found == ()


@pytest.mark.parametrize("verified", [False, True])
def test_damped_krylov_value_warns_unless_dominance_is_shown(monkeypatch, verified):
    """A damped eigenvalue not shown to be the least damped is quoted with a warning."""

    import gkx.workflows.linear as wl

    solve = wl.dominant_eigenpair

    def damped(*args, **kwargs):
        _eig, vec, status = solve(*args, **kwargs)
        return -0.01 + 0.5j, vec, replace(status, dominance_verified=verified)

    monkeypatch.setattr(wl, "dominant_eigenpair", damped)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = gkx.solve(_tiny(), ky_target=KY, solver="krylov", Nl=4, Nm=8)
    flagged = [
        w for w in caught if "not established as the least damped" in str(w.message)
    ]
    assert result.gamma == pytest.approx(-0.01)
    assert result.summary()["eigen_dominance_verified"] is verified
    assert len(flagged) == (0 if verified else 1)
