"""Runtime execution layer: the unified runtime-configured linear and nonlinear runners, the adaptive chunk loop that drives them, and the restart gate that continues a run from a checkpoint."""

from __future__ import annotations

from support.helpers import patch_runtime
from support.helpers import patch_nonlinear_setup, zero_field_diag

from dataclasses import replace
import argparse
import json
from gkx.artifacts.io import load_netcdf_restart_state, write_netcdf_restart_state
from gkx.config import (
    CycloneBaseCase,
    GeometryConfig,
    GridConfig,
    InitializationConfig,
    TimeConfig,
)
from gkx.core_grid import build_spectral_grid
from gkx.core_ky_layout import source_ny_full
from gkx.diagnostics import SimulationDiagnostics, ResolvedDiagnostics
from gkx.solvers.linear.implicit import ImplicitSolveStats
from gkx.solvers.linear.krylov import EigenSolveStatus
from gkx.diagnostics.modes import ModeSelection
from gkx.geometry import (
    SAlphaGeometry,
    apply_geometry_grid_defaults,
    sample_flux_tube_geometry,
)
from gkx.operators.linear.cache_builder import (
    build_linear_cache,
    linked_chain_cover_mask,
)
from gkx.operators.linear.params import LinearParams
from gkx.runtime import (
    _build_initial_condition,
    RuntimeLinearResult,
    build_runtime_geometry,
    build_runtime_linear_params,
    build_runtime_linear_terms,
    prepare,
    run_runtime_linear,
    run_runtime_nonlinear,
    run_runtime_scan,
)
from gkx.workflows.runtime.startup import (
    _centered_glibc_random_pairs,
    _dealiased_initial_mode_pairs,
    _periodic_zp_from_grid,
)
from gkx.workflows.nonlinear import _infer_runtime_nonlinear_steps
from gkx.terms.assembly import compute_fields_cached
from gkx.terms.config import FieldState
from gkx.workflows.nonlinear import (
    _DiagnosticPolicy,
    _RunContext,
    _saturation_stop_condition,
)
from gkx.artifacts.spectral_layout import (
    _condense_kx,
    _condense_kykx,
    _restart_to_netcdf_layout,
)
from gkx.artifacts.io import load_nonlinear_netcdf_diagnostics
from gkx.workflows.runtime.artifacts import (
    run_runtime_nonlinear_with_artifacts,
    write_runtime_nonlinear_artifacts,
)
from gkx.workflows.runtime.chunks import (
    _next_elapsed_time,
    run_adaptive_runtime_chunk_loop,
)
from gkx.workflows.runtime.commands import (
    run_runtime_linear_command,
    run_runtime_nonlinear_command,
)
from gkx.workflows.runtime.diagnostic_arrays import (
    concat_runtime_diagnostics,
    slice_runtime_diagnostics,
    stride_runtime_diagnostics,
)
from gkx.config import (
    PARALLEL_STRATEGIES,
    RuntimeCollisionConfig,
    RuntimeConfig,
    RuntimeExpertConfig,
    RuntimeNormalizationConfig,
    RuntimeOutputConfig,
    RuntimeParallelConfig,
    RuntimePhysicsConfig,
    RuntimeSpeciesConfig,
    RuntimeTermsConfig,
)
from gkx.workflows.runtime.diagnostics import refit_runtime_linear_trajectory
from gkx.workflows.runtime.orchestration_scan import (
    _RuntimeScanOptions,
    _scan_worker_tasks,
    _worker_parallel_strategy,
    run_runtime_parameter_scan,
)
from gkx.workflows.runtime.results import RuntimeParameterScanResult
from gkx.workflows.runtime.toml import load_runtime_from_toml
from pathlib import Path
from support.helpers import by_precision, requires_paired_solvax, uniform_moments
from support.paths import REPO_ROOT
from types import SimpleNamespace
import gkx.workflows.runtime.startup as startup
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest


pytestmark = pytest.mark.integration


def _base_runtime_cfg() -> RuntimeConfig:
    return RuntimeConfig(
        grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=6.28, boundary="periodic"),
        time=TimeConfig(t_max=0.2, dt=0.01, method="rk2", sample_stride=1),
        geometry=GeometryConfig(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778),
        init=InitializationConfig(
            init_field="density", init_amp=1.0e-8, gaussian_init=False
        ),
        terms=RuntimeTermsConfig(hypercollisions=0.0, end_damping=0.0),
    )


def _ion_cfg(diagnostic_norm: str | None = None) -> RuntimeConfig:
    """Single kinetic ion, Cyclone normalization."""

    norm = (
        RuntimeNormalizationConfig(contract="cyclone")
        if diagnostic_norm is None
        else RuntimeNormalizationConfig(
            contract="cyclone", diagnostic_norm=diagnostic_norm
        )
    )
    return replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=norm,
    )


def _nonlinear_ion_cfg() -> RuntimeConfig:
    return replace(
        _ion_cfg(),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )


def _two_mode_case(
    kinetic_electrons: bool = False, ky_layout: str = "half", **time
) -> tuple[RuntimeConfig, np.ndarray]:
    """A small 2D box and a start whose nonlinear term acts from the first step.

    Two modes with different moments, at (ky, kx) indices (1, 0) and (1, 1). Their
    sum, (2, 1), starts empty, and only the nonlinear term can fill it.
    """
    base = _nonlinear_ion_cfg()
    cfg = replace(
        base,
        grid=replace(
            base.grid, Nx=8, Ny=8, Nz=16, Lx=62.8, Ly=62.8, ky_layout=ky_layout
        ),
        time=replace(base.time, **time),
    )
    if kinetic_electrons:
        cfg = replace(
            cfg,
            species=(_ion_species(), _electron_species()),
            physics=replace(cfg.physics, adiabatic_electrons=False),
        )
    grid = build_spectral_grid(cfg.grid)
    z = np.asarray(grid.z)
    shape = (len(cfg.species), 2, 4, grid.ky.size, grid.kx.size, z.size)
    state = np.zeros(shape, dtype=complex)
    state[0, 0, 0, 1, 0] = 5.0 + 1.5j * np.cos(z)
    state[0, 0, 1, 1, 1] = 3.0j + np.sin(z)
    state[0, 1, 0, 1, 1] = 2.0 + 0.5 * np.cos(z)
    if ky_layout == "full":  # the field is real: f(-ky, -kx) = conj(f(ky, kx))
        for kx in (0, 1):
            state[..., -1, -kx, :] = np.conj(state[..., 1, kx, :])
    return cfg, state


def _sum_mode(state) -> float:
    return float(np.abs(np.asarray(state)[..., 2, 1, :]).max())


def _assert_not_empty(heat_flux, state=None) -> None:
    """The run has a heat flux and, if given, a state at ky > 0 to compare."""
    assert np.abs(np.asarray(heat_flux)).max() > 1e-3
    if state is not None:
        assert np.abs(np.asarray(state)[..., 1:3, :, :]).max() > 1e-3
        assert _sum_mode(state) > 1e-3


def _rounding_of(values) -> float:
    """Absolute allowance for entries that are zero but for rounding."""
    return by_precision(1.0e-14, 1.0e-8) * float(np.abs(np.asarray(values)).max())


def _assert_close_to_scale(actual, desired) -> None:
    desired = np.asarray(desired)
    scale = float(np.abs(desired).max())
    np.testing.assert_allclose(actual, desired, rtol=1.0e-6, atol=1.0e-8 * scale)


def _patch_linear_start(monkeypatch, geom, grid) -> None:
    patch_runtime(monkeypatch, "build_runtime_geometry", lambda _cfg: geom)
    patch_runtime(
        monkeypatch,
        "_build_initial_condition",
        lambda *args, **kwargs: np.zeros(
            (1, 3, 4, 1, 1, grid.z.size), dtype=np.complex64
        ),
    )


def _patch_linear_fit_tail(monkeypatch, grid) -> None:
    patch_runtime(
        monkeypatch,
        "extract_eigenfunction",
        lambda *args, **kwargs: np.ones(grid.z.size, dtype=np.complex128),
    )
    patch_runtime(
        monkeypatch,
        "apply_diagnostic_normalization",
        lambda gamma, omega, **kwargs: (gamma, omega),
    )


def _patch_zero_integrator(monkeypatch, record) -> None:
    """Stub the diagnosed nonlinear integrator; ``record(kwargs)`` returns ``t``."""

    def _fake_integrator(G0, grid, *_args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        t = record(kwargs)
        return t, zero_field_diag(t), np.asarray(G0), None

    patch_runtime(
        monkeypatch, "integrate_nonlinear_explicit_diagnostics_state", _fake_integrator
    )


def _record_mode_selection(monkeypatch) -> dict[str, int]:
    captured: dict[str, int] = {}

    def _record(kwargs):
        captured["omega_ky_index"] = int(kwargs["omega_ky_index"])
        captured["omega_kx_index"] = int(kwargs["omega_kx_index"])
        return np.asarray([float(kwargs["dt"])], dtype=float)

    _patch_zero_integrator(monkeypatch, _record)
    return captured


def _ion_species(tprim: float = 2.49, fprim: float = 0.8) -> RuntimeSpeciesConfig:
    return RuntimeSpeciesConfig(
        name="ion",
        charge=1.0,
        mass=1.0,
        density=1.0,
        temperature=1.0,
        tprim=tprim,
        fprim=fprim,
    )


def _electron_species(tprim: float = 2.49, fprim: float = 0.8) -> RuntimeSpeciesConfig:
    return RuntimeSpeciesConfig(
        name="electron",
        charge=-1.0,
        mass=1.0 / 3670.0,
        density=1.0,
        temperature=1.0,
        tprim=tprim,
        fprim=fprim,
    )


def _kinetic_linked_cfg() -> RuntimeConfig:
    return replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=1,
            Ny=8,
            Nz=32,
            Lx=62.8,
            Ly=62.8,
            boundary="linked",
            y0=10.0,
            z_min=-3.0 * np.pi,
            z_max=3.0 * np.pi,
        ),
        time=TimeConfig(
            t_max=0.08, dt=0.02, method="rk4", sample_stride=1, fixed_dt=True
        ),
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(
            contract="kinetic", diagnostic_norm="none"
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        terms=RuntimeTermsConfig(end_damping=0.0, hypercollisions=0.0),
    )


def _linear(ky, gamma, omega, **extra) -> RuntimeLinearResult:
    return RuntimeLinearResult(
        ky=ky,
        gamma=gamma,
        omega=omega,
        selection=ModeSelection(ky_index=0, kx_index=0, z_index=0),
        **extra,
    )


def _write_root_eik_geometry(
    path: Path,
    sampled,
    dataset_type,
    *,
    drift_scale: float = 1.0,
    jacobian: float | None = None,
    drhodpsi: float | None = None,
    nfp: float | None = None,
) -> None:
    theta = np.asarray(sampled.theta)
    profiles = {
        "bmag": sampled.bmag_profile,
        "gds2": sampled.gds2_profile,
        "gds21": sampled.gds21_profile,
        "gds22": sampled.gds22_profile,
        "cvdrift": drift_scale * np.asarray(sampled.cv_profile),
        "gbdrift": drift_scale * np.asarray(sampled.gb_profile),
        "cvdrift0": drift_scale * np.asarray(sampled.cv0_profile),
        "gbdrift0": drift_scale * np.asarray(sampled.gb0_profile),
        "jacob": (
            sampled.jacobian_profile
            if jacobian is None
            else np.full(theta.size, jacobian)
        ),
        "grho": sampled.grho_profile,
        "gradpar": np.full(theta.size, sampled.gradpar_value),
    }
    scalars = {
        "q": sampled.q,
        "shat": sampled.s_hat,
        "Rmaj": sampled.R0,
        "kxfac": sampled.kxfac,
        "scale": sampled.theta_scale,
        "nfp": sampled.nfp if nfp is None else nfp,
        "alpha": sampled.alpha,
    }
    if drhodpsi is not None:
        scalars["drhodpsi"] = drhodpsi

    with dataset_type(path, "w") as root:
        root.createDimension("z", theta.size)
        root.createVariable("theta", "f8", ("z",))[:] = theta
        for name, values in profiles.items():
            root.createVariable(name, "f8", ("z",))[:] = np.asarray(values)
        for name, value in scalars.items():
            root.createVariable(name, "f8", ())[:] = value


def _glibc_random_pairs_reference(seed: int, count: int) -> np.ndarray:
    rand_max = float((1 << 31) - 1)
    seed_use = 1 if int(seed) == 0 else int(seed)
    state = np.zeros(344 + 2 * count, dtype=np.uint64)
    state[0] = np.uint64(seed_use)
    for i in range(1, 31):
        state[i] = np.uint64((16807 * int(state[i - 1])) % int(rand_max))
    for i in range(31, 34):
        state[i] = state[i - 31]
    for i in range(34, state.size):
        state[i] = (state[i - 31] + state[i - 3]) & np.uint64(0xFFFFFFFF)
    rand_vals = (state[344:] >> np.uint64(1)).astype(float, copy=False)
    half = 0.5 * rand_max
    inv = 1.0 / rand_max
    out = np.empty((count, 2), dtype=float)
    for i in range(count):
        out[i, 0] = (rand_vals[2 * i] - half) * inv
        out[i, 1] = (rand_vals[2 * i + 1] - half) * inv
    return out


def test_runtime_terms_and_params_follow_toggles() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(
            contract="cyclone", diagnostic_norm="rho_star"
        ),
        physics=RuntimePhysicsConfig(
            electrostatic=False,
            electromagnetic=True,
            use_apar=True,
            use_bpar=False,
            adiabatic_electrons=True,
            tau_e=1.0,
            beta=0.1,
            collisions=False,
            hypercollisions=False,
        ),
    )
    params = build_runtime_linear_params(cfg, Nm=6)
    terms = build_runtime_linear_terms(cfg)
    assert float(params.beta) == 0.1
    assert float(params.fapar) == 1.0
    assert terms.apar == 1.0
    assert terms.bpar == 0.0
    assert terms.collisions == 0.0
    assert terms.hypercollisions == 0.0


@pytest.mark.parametrize(
    ("collisions", "Nm", "expected"),
    [
        (RuntimeCollisionConfig(), 8, 4.0),
        (RuntimeCollisionConfig(), 16, 8.0),
        (RuntimeCollisionConfig(p_hyper_m=11.0), 8, 11.0),
    ],
)
def test_runtime_hypercollision_exponent(collisions, Nm, expected) -> None:
    """The default tracks the Hermite count; an explicit override is preserved."""

    cfg = replace(_base_runtime_cfg(), collisions=collisions)
    assert float(build_runtime_linear_params(cfg, Nm=Nm).p_hyper_m) == expected


@pytest.mark.parametrize("boundary", ["linked", "periodic"])
def test_runtime_end_damping_without_a_rate_takes_the_default(boundary) -> None:
    base = _base_runtime_cfg()
    cfg = replace(base, grid=replace(base.grid, boundary=boundary))
    params = build_runtime_linear_params(cfg, Nm=8)
    assert params.damp_ends_rate is None
    assert float(params.damp_ends_widthfrac) == pytest.approx(0.125)


@pytest.mark.parametrize("dt", [0.002, 0.2])
@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_runtime_explicit_end_damping_rate(dt, rate, tmp_path) -> None:
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    deck = tmp_path / "rate.toml"
    deck.write_text(f"[time]\ndt = {dt}\ndamp_ends_rate = {rate}\n")
    cfg, _ = load_runtime_from_toml(deck)
    params = build_runtime_linear_params(cfg, Nm=8)
    assert params.damp_ends_rate == rate
    assert cfg.to_dict()["time"]["damp_ends_rate"] == rate


@pytest.mark.parametrize("rate", [-0.1, float("inf"), float("nan")])
def test_runtime_end_damping_rejects_invalid_rate(rate) -> None:
    with pytest.raises(ValueError, match="finite and nonnegative"):
        replace(_base_runtime_cfg().time, damp_ends_rate=rate)


def test_runtime_startup_reduced_model_and_species_validation(monkeypatch) -> None:
    no_kinetic = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="adiabatic", kinetic=False),),
    )
    with pytest.raises(ValueError, match="kinetic species"):
        startup._species_to_linear(no_kinetic.species)

    unknown = replace(
        _base_runtime_cfg(), physics=RuntimePhysicsConfig(reduced_model="not-a-model")
    )
    with pytest.raises(ValueError, match="Unknown physics.reduced_model"):
        startup._resolve_runtime_hl_dims(unknown, Nl=None, Nm=None)
    with pytest.raises(ValueError, match="Unknown physics.reduced_model"):
        startup._require_full_gk_runtime_model(unknown)

    fake_geom = SimpleNamespace(s_hat=0.8, gradpar=lambda: 1.25)
    monkeypatch.setattr(startup, "build_runtime_geometry", lambda _cfg: fake_geom)
    ion_cfg = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion", charge=1.0, kinetic=True),),
    )
    params = startup.build_runtime_linear_params(ion_cfg, Nm=2)
    assert float(params.kpar_scale) == pytest.approx(1.25)

    conflict = replace(
        _base_runtime_cfg(),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        species=(
            RuntimeSpeciesConfig(name="ion", charge=1.0, kinetic=True),
            RuntimeSpeciesConfig(name="electron", charge=-1.0, kinetic=True),
        ),
    )
    with pytest.raises(ValueError, match="adiabatic_electrons"):
        startup.build_runtime_linear_params(conflict, Nm=2, geom=fake_geom)

    electron_cfg = replace(
        _base_runtime_cfg(),
        physics=RuntimePhysicsConfig(
            adiabatic_electrons=False, adiabatic_ions=True, tau_e=1.25
        ),
        species=(RuntimeSpeciesConfig(name="electron", charge=-1.0, kinetic=True),),
    )
    electron_params = startup.build_runtime_linear_params(
        electron_cfg, Nm=2, geom=fake_geom
    )
    assert float(electron_params.tau_e) == pytest.approx(1.25)

    kinetic_ion_conflict = replace(
        electron_cfg,
        species=(RuntimeSpeciesConfig(name="ion", charge=1.0, kinetic=True),),
    )
    with pytest.raises(ValueError, match="adiabatic_ions"):
        startup.build_runtime_linear_params(kinetic_ion_conflict, Nm=2, geom=fake_geom)

    double_adiabatic = replace(
        electron_cfg,
        physics=RuntimePhysicsConfig(
            adiabatic_electrons=True, adiabatic_ions=True, tau_e=1.0
        ),
    )
    with pytest.raises(ValueError, match="mutually exclusive"):
        startup.build_runtime_linear_params(double_adiabatic, Nm=2, geom=fake_geom)


@requires_paired_solvax("adaptive_eigenpair", "estimate_rk4_timestep")
def test_runtime_linear_cyclone_krylov_matches_time_solver_growth() -> None:
    """solver="krylov" must recover the ITG branch the time solver finds.

    Physics-anchored regression gate for the collisional cyclone example: the
    generic runtime Krylov default used to run an ungated propagator Arnoldi
    whose returned pair was unconverged (relative residual ~1) and silently
    reported damped, unphysical growth rates while ``solver="time"`` found the
    unstable ITG mode. The certified adaptive default must recover the exact
    dominant eigenvalue of the linear operator (dense ground truth) and agree
    with the time-solver branch, or raise from its residual gate -- a silently
    wrong eigenvalue is the defect.
    """

    from gkx.operators.linear.params import linear_terms_to_term_config
    from gkx.solvers.linear.krylov_algorithms import _apply_operator
    from gkx.core_grid import select_ky_grid
    from gkx.diagnostics.modes import select_ky_index

    # ky=0.15 is the largest positive row at Ny=8; 0.3 used to alias to a negative-ky row.
    runtime, _raw = load_runtime_from_toml(
        REPO_ROOT / "examples/01_linear_tokamak/case_full.toml"
    )
    runtime = replace(
        runtime, grid=replace(runtime.grid, Ny=8, ntheta=16, nperiod=1, Nz=16)
    )
    reference = run_runtime_linear(
        runtime, ky_target=0.15, Nl=8, Nm=8, solver="time", steps=20_000
    )
    krylov = run_runtime_linear(runtime, ky_target=0.15, Nl=8, Nm=8, solver="krylov")
    assert reference.ky == pytest.approx(krylov.ky)

    # Operator ground truth: the certified pair must be the exact dominant
    # eigenvalue of the discretized linear operator at this resolution.
    geom = build_runtime_geometry(runtime)
    grid_full = build_spectral_grid(apply_geometry_grid_defaults(geom, runtime.grid))
    grid = select_ky_grid(grid_full, select_ky_index(np.asarray(grid_full.ky), 0.15))
    params = build_runtime_linear_params(runtime, Nm=8, geom=geom)
    term_cfg = linear_terms_to_term_config(build_runtime_linear_terms(runtime))
    cache = build_linear_cache(grid, geom, params, 8, 8)
    shape = (1, 8, 8, grid.ky.size, grid.kx.size, grid.z.size)
    size = int(np.prod(shape))
    identity = np.eye(size, dtype=np.complex64)
    columns = [
        np.asarray(
            _apply_operator(
                jnp.asarray(identity[j].reshape(shape)), cache, params, term_cfg
            )
        ).reshape(-1)
        for j in range(size)
    ]
    eigenvalues = np.linalg.eigvals(np.stack(columns, axis=1).astype(np.complex128))
    dominant = eigenvalues[np.argmax(eigenvalues.real)]
    assert krylov.gamma == pytest.approx(float(dominant.real), abs=2.0e-3)
    assert krylov.omega == pytest.approx(float(-dominant.imag), abs=2.0e-3)

    # Same operator on both routes (one end-damping rate): measured 0.05406 /
    # 0.13083 (time) against 0.05402 / 0.13066 (Krylov), 0.1% apart.
    assert krylov.gamma > 0.0
    assert krylov.omega == pytest.approx(reference.omega, rel=0.01)
    assert krylov.gamma == pytest.approx(reference.gamma, rel=0.01)


def test_runtime_scan_batch_matches_serial() -> None:
    cfg = _ion_cfg("none")
    full_grid = build_spectral_grid(cfg.grid)
    # The second mode lies outside the nonlinear two-thirds mask. Linear batch
    # scans must retain it and match independent single-mode integrations.
    ky_vals = [float(full_grid.ky[1]), float(full_grid.ky[2])]
    serial = run_runtime_scan(
        cfg,
        ky_values=ky_vals,
        Nl=4,
        Nm=6,
        solver="time",
        method="rk2",
        dt=0.005,  # under the CFL bound 0.006
        steps=20,
        fit_signal="phi",
    )
    batched = run_runtime_scan(
        cfg,
        ky_values=ky_vals,
        Nl=4,
        Nm=6,
        solver="time",
        method="rk2",
        dt=0.005,  # under the CFL bound 0.006
        steps=20,
        fit_signal="phi",
        batch_ky=True,
    )
    assert np.allclose(serial.gamma, batched.gamma, rtol=5.0e-2, atol=1.0e-8)
    assert np.allclose(serial.omega, batched.omega, rtol=5.0e-2, atol=1.0e-8)


def test_a_scan_keeps_each_points_fit_quality_and_refuses_a_zero_signal() -> None:
    """A time-solver scan reports each k_y's fit R^2 and settled flag, as a single
    run does; a run whose mode signal is identically zero raises instead of
    reporting gamma = omega = 0."""

    cfg = _ion_cfg("none")
    ky_vals = [float(k) for k in build_spectral_grid(cfg.grid).ky[1:3]]
    kw = dict(Nl=4, Nm=6, solver="time", method="rk2", dt=0.005, steps=20)
    scan = run_runtime_scan(cfg, ky_values=ky_vals, fit_signal="phi", **kw)
    single = [
        run_runtime_linear(cfg, ky_target=k, fit_signal="phi", **kw) for k in ky_vals
    ]
    np.testing.assert_array_equal(scan.fit_r2, [r.fit_r2 for r in single])
    assert scan.fit_settled == tuple(r.fit_settled for r in single)
    unsettled = [k for k, r in zip(ky_vals, single) if r.fit_settled is False]
    assert scan.summary()["unsettled_ky"] == unsettled
    dead = replace(cfg, init=replace(cfg.init, init_amp=0.0))
    with pytest.raises(RuntimeError, match="identically zero"):
        run_runtime_linear(dead, ky_target=ky_vals[0], fit_signal="phi", **kw)


@pytest.mark.parametrize("solver", ["time", "auto"])
def test_a_batch_scan_fits_each_ky_as_the_serial_scan_does(solver) -> None:
    """The combined-k_y scan reports every point as the serial scan does: the
    single-run fit (window, signal choice, beat check, fit quality) and, for
    ``auto``, the Krylov fallback of a rejected fit. Example 01 at (Nl, Nm) =
    (4, 16) and 1500 steps (t = 12): at k_y 0.1 the trace is a beat of damped
    modes; the time fit reports the late-half rate -0.0182, not settled, and
    "auto" falls back to the eigenvalue 0.0306 (the batch fit was 0.0119)."""

    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    kw = dict(ky_values=[0.1, 0.3], Nl=4, Nm=16, steps=1500, solver=solver)
    serial = run_runtime_scan(cfg, **kw)
    batch = run_runtime_scan(cfg, batch_ky=True, **kw)
    np.testing.assert_allclose(batch.gamma, serial.gamma, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(batch.omega, serial.omega, rtol=1e-6, atol=1e-9)
    assert batch.fit_settled == serial.fit_settled
    np.testing.assert_allclose(batch.fit_r2, serial.fit_r2, rtol=1e-6)
    if solver == "time":
        assert batch.gamma[0] == pytest.approx(-0.0182, abs=5e-4)
        assert batch.fit_settled[0] is False
    else:
        assert batch.gamma[0] == pytest.approx(0.0306, abs=5e-4)


def test_runtime_linear_time_solver_can_return_state() -> None:
    cfg = _ion_cfg("none")
    res = run_runtime_linear(
        cfg,
        ky_target=1.0,  # the first finite row (spacing 1); 0.1 picks k_y = 0, phi = 0
        Nl=3,
        Nm=4,
        solver="time",
        method="sspx3",
        dt=0.01,
        steps=2,
        return_state=True,
    )
    assert res.state is not None
    assert res.state.ndim == 6
    assert res.state.shape[:3] == (1, 3, 4)
    assert res.state.shape[-1] == cfg.grid.Nz


def test_runtime_linear_records_fit_window_metadata() -> None:
    cfg = _ion_cfg("none")
    res = run_runtime_linear(
        cfg,
        ky_target=1.0,
        Nl=3,
        Nm=4,
        solver="time",
        method="rk2",
        dt=0.01,
        steps=10,
        fit_signal="phi",
        auto_window=False,
        tmin=0.02,
        tmax=0.08,
    )
    assert res.fit_signal_used == "phi"
    assert res.fit_window_tmin == pytest.approx(0.02)
    assert res.fit_window_tmax == pytest.approx(0.08)


def test_a_dt_override_keeps_the_deck_sample_interval_and_fit_window() -> None:
    """``sample_stride`` counts steps, so a new ``dt`` once moved the samples and the
    automatic window: an implicit run at 4.8x the step stored 48 samples and fit
    from t = 2, inside the transient. The deck's interval ``dt * sample_stride`` is
    kept instead, so halving or doubling ``dt`` fits the same window."""

    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=62.8),  # ky rows 0.1 apart
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        time=TimeConfig(t_max=8.0, dt=0.02, method="rk4", sample_stride=5),
    )
    runs = [
        run_runtime_linear(cfg, ky_target=0.3, Nl=2, Nm=4, solver="time", dt=dt)
        for dt in (0.02, 0.01, 0.05)
    ]
    assert runs[0].gamma > 0.05
    for run in runs[1:]:
        assert run.t == pytest.approx(runs[0].t)  # samples every 0.1
        assert (run.fit_window_tmin, run.fit_window_tmax) == pytest.approx(
            (runs[0].fit_window_tmin, runs[0].fit_window_tmax)
        )
        assert run.gamma == pytest.approx(runs[0].gamma, rel=1e-4)


def test_runtime_linear_explicit_time_rejects_return_state() -> None:
    cfg = _ion_cfg("none")
    with pytest.raises(ValueError, match="return_state"):
        run_runtime_linear(
            cfg,
            ky_target=0.1,
            Nl=3,
            Nm=4,
            solver="explicit_time",
            method="rk4",
            dt=0.01,
            steps=2,
            return_state=True,
        )


def test_runtime_linear_rejects_invalid_fit_signal() -> None:
    cfg = _ion_cfg("none")
    with pytest.raises(ValueError, match="fit_signal"):
        run_runtime_linear(
            cfg,
            ky_target=0.1,
            Nl=3,
            Nm=4,
            solver="time",
            fit_signal="bad-signal",
            dt=0.01,
            steps=2,
        )


def test_runtime_linear_auto_fit_prefers_density_signal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_cfg = _base_runtime_cfg()
    cfg = replace(
        base_cfg,
        species=(RuntimeSpeciesConfig(name="ion"),),
        time=replace(
            base_cfg.time, implicit_restart=7, implicit_preconditioner="hermite-line"
        ),
        normalization=RuntimeNormalizationConfig(
            contract="cyclone", diagnostic_norm="none"
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)

    _patch_linear_start(monkeypatch, geom, grid)
    diagnostic_kwargs = {}

    def _fake_integrate_linear_diagnostics(*args, **kwargs):
        diagnostic_kwargs.update(kwargs)
        return (
            np.zeros((1, 3, 4, 1, 1, grid.z.size), dtype=np.complex64),
            np.ones((3, 1, 1, grid.z.size), dtype=np.complex64),
            3.0 * np.ones((3, 1, 1, grid.z.size), dtype=np.complex64),
        )

    patch_runtime(
        monkeypatch, "integrate_linear_diagnostics", _fake_integrate_linear_diagnostics
    )
    patch_runtime(
        monkeypatch,
        "extract_mode_time_series",
        lambda arr, sel, method="project": (
            np.asarray([1.0, 1.1, 1.2], dtype=np.complex128)
            if np.max(np.abs(arr)) < 2.0
            else np.asarray([1.0, 2.0, 4.0], dtype=np.complex128)
        ),
    )
    patch_runtime(
        monkeypatch,
        "fit_growth_rate_auto_with_stats",
        lambda t, signal, **kwargs: (
            (0.05, -0.02, 0.01, 0.03, 1.0, 0.0)
            if np.max(np.abs(signal)) < 2.0
            else (0.2, -0.08, 0.01, 0.03, 2.0, 0.0)
        ),
    )
    _patch_linear_fit_tail(monkeypatch, grid)

    res = run_runtime_linear(
        cfg,
        ky_target=0.1,
        Nl=3,
        Nm=4,
        solver="time",
        fit_signal="auto",
        dt=0.01,
        steps=3,
    )

    assert res.fit_signal_used == "density"
    assert np.allclose(res.signal, np.array([1.0, 2.0, 4.0]))
    assert res.fit_window_tmin == pytest.approx(0.01)
    assert res.fit_window_tmax == pytest.approx(0.03)
    assert diagnostic_kwargs["implicit_restart"] == 7
    assert diagnostic_kwargs["implicit_preconditioner"] == "hermite-line"


@pytest.mark.parametrize("eig", [0.3 + 0.4j, -0.05 + 0.1j])
def test_runtime_linear_auto_solver_falls_back_to_krylov(
    monkeypatch: pytest.MonkeyPatch, eig: complex
) -> None:
    """A damped fallback eigenvalue answers require_positive with NaN, not a rate."""
    cfg = _ion_cfg("none")
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    status: list[str] = []

    _patch_linear_start(monkeypatch, geom, grid)
    patch_runtime(
        monkeypatch,
        "integrate_linear_from_config",
        lambda *args, **kwargs: (
            np.zeros((1, 3, 4, 1, 1, grid.z.size), dtype=np.complex64),
            np.ones((3, 1, 1, grid.z.size), dtype=np.complex64),
        ),
    )
    patch_runtime(
        monkeypatch,
        "extract_mode_time_series",
        lambda *args, **kwargs: np.asarray([1.0, 0.9, 0.8], dtype=np.complex128),
    )
    patch_runtime(
        monkeypatch,
        "fit_growth_rate_auto",
        lambda *args, **kwargs: (-0.1, 0.2, 0.01, 0.03),
    )
    patch_runtime(
        monkeypatch, "build_linear_cache", lambda *args, **kwargs: SimpleNamespace()
    )
    patch_runtime(
        monkeypatch,
        "dominant_eigenpair",
        lambda *args, **kwargs: (
            np.asarray(eig, dtype=np.complex64),
            np.zeros((1, 3, 4, 1, 1, grid.z.size), dtype=np.complex64),
            EigenSolveStatus("adaptive", "adaptive", 1.0e-12, 1.0e-9, True),
        ),
    )
    patch_runtime(
        monkeypatch,
        "apply_diagnostic_normalization",
        lambda gamma, omega, **kwargs: (gamma, omega),
    )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = run_runtime_linear(
            cfg,
            ky_target=0.1,
            Nl=3,
            Nm=4,
            solver="auto",
            fit_signal="phi",
            dt=0.01,
            steps=3,
            status_callback=status.append,
        )

    damped = [w for w in caught if "no growing mode" in str(w.message)]
    if eig.real > 0:
        assert (res.gamma, res.omega) == pytest.approx((0.3, -0.4)) and not damped
    else:
        assert np.isnan(res.gamma) and np.isnan(res.omega) and len(damped) == 1
    assert any("falling back to Krylov solve" in msg for msg in status)
    assert res.eigen_status is not None and res.eigen_status.route == "adaptive"
    assert res.summary()["eigen_certified"] is True
    assert res.summary()["implicit_converged"] is None


def _runtime_implicit_stats(unconverged: int) -> ImplicitSolveStats:
    residual = 3.0e-7 if unconverged == 0 else 0.25
    return ImplicitSolveStats(
        np.asarray(residual),
        np.asarray(5, dtype=np.int32),
        np.asarray(3, dtype=np.int32),
        np.asarray(unconverged, dtype=np.int32),
    )


@pytest.mark.parametrize("fit_signal", ["phi", "density"])
def test_runtime_linear_implicit_run_fails_closed_on_unconverged_solves(
    monkeypatch: pytest.MonkeyPatch, fit_signal: str
) -> None:
    """Both implicit time paths request solve stats and refuse an unconverged run."""

    cfg0 = _base_runtime_cfg()
    cfg = replace(
        cfg0,
        time=replace(
            cfg0.time, method="implicit", sample_stride=1, dt=0.01, t_max=0.03
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    state = np.zeros((1, 3, 4, 1, 1, grid.z.size), dtype=np.complex64)
    phi_t = np.ones((3, 1, 1, grid.z.size), dtype=np.complex64)
    captured: list[dict[str, object]] = []
    stats: list[ImplicitSolveStats] = []

    def _fake_from_config(*args, **kwargs):
        captured.append(kwargs)
        return state, phi_t, stats[-1]

    def _fake_diagnostics(*args, **kwargs):
        captured.append(kwargs)
        return state, phi_t, np.ones_like(phi_t), stats[-1]

    patch_runtime(monkeypatch, "build_runtime_geometry", lambda _cfg: geom)
    patch_runtime(monkeypatch, "_build_initial_condition", lambda *a, **k: state)
    patch_runtime(monkeypatch, "integrate_linear_from_config", _fake_from_config)
    patch_runtime(monkeypatch, "integrate_linear_diagnostics", _fake_diagnostics)
    patch_runtime(
        monkeypatch,
        "extract_mode_time_series",
        lambda *args, **kwargs: np.asarray([1.0, 1.1, 1.2], dtype=np.complex128),
    )
    patch_runtime(
        monkeypatch,
        "fit_growth_rate_auto",
        lambda *args, **kwargs: (0.05, -0.02, 0.01, 0.03),
    )
    _patch_linear_fit_tail(monkeypatch, grid)
    options = dict(
        ky_target=0.1,
        Nl=3,
        Nm=4,
        solver="time",
        fit_signal=fit_signal,
        mode_method="project",
    )

    stats.append(_runtime_implicit_stats(2))
    with pytest.raises(
        RuntimeError,
        match="linear implicit run: 2 of 3 implicit GMRES solves did not converge",
    ):
        run_runtime_linear(cfg, **options)
    assert captured[-1]["return_solve_stats"] is True

    if fit_signal == "phi":
        stats.append(_runtime_implicit_stats(0))
        res = run_runtime_linear(cfg, **options)
        assert res.implicit_solve is not None and res.implicit_solve.converged
        summary = res.summary()
        assert summary["implicit_converged"] is True
        assert summary["implicit_max_iterations"] == 5
        assert summary["implicit_unconverged_solves"] == 0
        assert summary["implicit_max_relative_residual"] == pytest.approx(3.0e-7)
        assert summary["eigen_route"] is None


def test_runtime_nonlinear_imex_final_state_fails_closed_on_unconverged_solves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _nonlinear_ion_cfg()
    cfg = replace(base, time=replace(base.time, method="imex", fixed_dt=True))
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    captured: dict[str, object] = {}
    stats: list[ImplicitSolveStats] = []

    patch_nonlinear_setup(
        monkeypatch, patch_runtime, geom, grid, make_params=SimpleNamespace
    )
    shape = (1, 3, 4, grid.ky.size, grid.kx.size, grid.z.size)

    def _fake_final_state(*args, **kwargs):
        captured.update(kwargs)
        captured["time_config"] = args[4]
        phi = np.ones((grid.ky.size, grid.kx.size, grid.z.size), dtype=np.complex64)
        return (
            np.zeros(shape, dtype=np.complex64),
            FieldState(phi=phi[None], apar=None, bpar=None),
            stats[-1],
        )

    patch_runtime(monkeypatch, "integrate_nonlinear_from_config", _fake_final_state)

    stats.append(_runtime_implicit_stats(1))
    with pytest.raises(
        RuntimeError,
        match="nonlinear IMEX run: 1 of 3 implicit GMRES solves did not converge",
    ):
        run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, diagnostics=False)
    assert captured["return_solve_stats"] is True

    stats.append(_runtime_implicit_stats(0))
    with pytest.raises(ValueError, match="needs Nl = 1"):
        run_runtime_nonlinear(
            cfg, ky_target=0.2, Nl=3, Nm=4, diagnostics=False, laguerre_mode="spectral"
        )
    out = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, diagnostics=False)
    assert out.implicit_solve is not None and out.implicit_solve.converged
    assert out.summary()["implicit_max_relative_residual"] == pytest.approx(3.0e-7)


@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("compressed_real_fft", [False, True])
@pytest.mark.parametrize("ky_layout", ["half", "full"])
def test_prepare_runtime_nonlinear_reuses_existing_execution_contract(
    monkeypatch, checkpoint, compressed_real_fft, ky_layout
) -> None:
    from unittest.mock import Mock
    from gkx.solvers.nonlinear import diagnostics as nd

    factory = Mock(wraps=nd.prepare_nonlinear_explicit_diagnostics)
    patch_runtime(monkeypatch, "prepare_nonlinear_explicit_diagnostics", factory)
    cfg, start = _two_mode_case(
        ky_layout=ky_layout,
        checkpoint=checkpoint,
        compressed_real_fft=compressed_real_fft,
    )
    options = dict(Nl=2, Nm=4, resolved_diagnostics=False, initial_state=start)
    simulation = prepare(cfg, steps=2, **options)
    assert factory.call_args.kwargs["checkpoint"] is checkpoint
    assert factory.call_args.kwargs["compressed_real_fft"] is compressed_real_fft
    if ky_layout == "half" and not compressed_real_fft:
        with pytest.raises(ValueError, match="full-complex bracket needs"):
            simulation.run()
        return
    t, diagnostics, state, _fields = simulation.run()
    direct = run_runtime_nonlinear(cfg, steps=2, return_state=True, **options)
    np.testing.assert_allclose(np.asarray(t), direct.t)
    assert direct.diagnostics is not None and direct.state is not None
    _assert_not_empty(direct.diagnostics.heat_flux_t, direct.state)
    np.testing.assert_allclose(diagnostics.heat_flux_t, direct.diagnostics.heat_flux_t)
    # Two compiled versions round differently where the state should be zero.
    np.testing.assert_allclose(state, direct.state, atol=_rounding_of(direct.state))
    assert prepare(cfg, steps=256, **options) is not None
    assert prepare(cfg, **options) is not None
    saturation = replace(cfg, time=replace(cfg.time, run_to="saturation", t_max=4.0))
    with pytest.raises(ValueError, match="cannot stop early at saturation"):
        prepare(saturation, **options)
    full_horizon = replace(cfg, time=replace(cfg.time, run_to="t_max"))
    with pytest.raises(ValueError, match="only support explicit methods"):
        prepare(full_horizon, steps=2, method="imex", **options)

    adaptive = replace(
        full_horizon,
        time=replace(
            full_horizon.time, t_max=0.1, dt_max=1.0, fixed_dt=False, cfl_fac=0.01
        ),
    )
    simulation = prepare(adaptive, **options)
    direct = run_runtime_nonlinear(adaptive, return_state=True, **options)
    _assert_not_empty(direct.diagnostics.heat_flux_t, direct.state)
    for _ in range(2):
        t, diagnostics, state, _fields = simulation.run()
        # the run ends on the first step at or past t_max, not on a shortened one
        assert len(t) > 1 and 0.1 <= float(t[-1]) < 0.1 + float(diagnostics.dt_t[-1])
        np.testing.assert_allclose(t, direct.t)
        np.testing.assert_allclose(state, direct.state)
        np.testing.assert_allclose(
            diagnostics.heat_flux_t, direct.diagnostics.heat_flux_t
        )
    with pytest.raises(ValueError, match="explicit steps"):
        simulation.run_arrays()
    with pytest.raises(ValueError, match="explicit steps for transformed execution"):
        jax.jit(lambda value: simulation.run(value)[2])(state)


def test_runtime_nonlinear_sampled_diagnostics_match_full_scan() -> None:
    cfg, start = _two_mode_case()

    full = run_runtime_nonlinear(
        cfg,
        initial_state=start,
        return_state=True,
        Nl=2,
        Nm=4,
        dt=0.01,
        steps=5,
        sample_stride=1,
        diagnostics_stride=1,
    )
    sampled = run_runtime_nonlinear(
        cfg,
        initial_state=start,
        return_state=True,
        Nl=2,
        Nm=4,
        dt=0.01,
        steps=5,
        sample_stride=2,
        diagnostics_stride=2,
    )

    assert full.diagnostics is not None
    assert sampled.diagnostics is not None
    _assert_not_empty(full.diagnostics.heat_flux_t, full.state)
    sample_idx = np.asarray([0, 2, 4], dtype=int)
    for name in ("t", "dt_t", "gamma_t", "omega_t", "Wg_t", "Wphi_t", "heat_flux_t"):
        _assert_close_to_scale(
            getattr(sampled.diagnostics, name),
            np.asarray(getattr(full.diagnostics, name))[sample_idx],
        )
    assert full.diagnostics.resolved is not None
    assert sampled.diagnostics.resolved is not None
    _assert_close_to_scale(
        sampled.diagnostics.resolved.Wphi_kyst,
        np.asarray(full.diagnostics.resolved.Wphi_kyst)[sample_idx],
    )


def test_runtime_nonlinear_compact_diagnostics_match_scalar_channels() -> None:
    cfg, start = _two_mode_case()

    full = run_runtime_nonlinear(
        cfg,
        initial_state=start,
        return_state=True,
        Nl=2,
        Nm=4,
        dt=0.01,
        steps=4,
        sample_stride=2,
        diagnostics_stride=2,
        resolved_diagnostics=True,
    )
    compact = run_runtime_nonlinear(
        cfg,
        initial_state=start,
        return_state=True,
        Nl=2,
        Nm=4,
        dt=0.01,
        steps=4,
        sample_stride=2,
        diagnostics_stride=2,
        resolved_diagnostics=False,
    )

    assert full.diagnostics is not None
    assert compact.diagnostics is not None
    assert full.diagnostics.resolved is not None
    assert compact.diagnostics.resolved is None
    _assert_not_empty(full.diagnostics.heat_flux_t, full.state)
    for name in (
        "t",
        "dt_t",
        "gamma_t",
        "omega_t",
        "Wg_t",
        "Wphi_t",
        "heat_flux_t",
        "particle_flux_t",
    ):
        _assert_close_to_scale(
            getattr(compact.diagnostics, name), getattr(full.diagnostics, name)
        )


def test_runtime_nonlinear_em_flux_channels_sum_to_total() -> None:
    ion, electron = _ion_species(1.0, 1.0), _electron_species(1.0, 1.0)
    cfg = replace(
        _base_runtime_cfg(),
        species=(ion, electron),
        normalization=RuntimeNormalizationConfig(
            contract="kbm", diagnostic_norm="none"
        ),
        physics=RuntimePhysicsConfig(
            adiabatic_electrons=False,
            electrostatic=False,
            electromagnetic=True,
            use_apar=True,
            use_bpar=True,
            nonlinear=True,
            beta=0.02,
            collisions=False,
            hypercollisions=False,
        ),
        init=InitializationConfig(
            init_field="all", init_amp=1.0e-8, gaussian_init=False
        ),
        terms=RuntimeTermsConfig(
            nonlinear=1.0, hypercollisions=0.0, end_damping=0.0, apar=1.0, bpar=1.0
        ),
    )

    res = run_runtime_nonlinear(
        cfg,
        ky_target=0.2,
        Nl=3,
        Nm=4,
        dt=0.01,
        steps=2,
        sample_stride=1,
        return_state=True,
    )

    assert res.diagnostics is not None
    assert isinstance(res.diagnostics.resolved, ResolvedDiagnostics)
    resolved = res.diagnostics.resolved
    assert resolved is not None
    for channel in ("HeatFlux", "ParticleFlux"):
        for suffix in ("kxst", "kyst", "kxkyst", "zst"):
            total, es, apar, bpar = (
                getattr(resolved, f"{channel}{part}_{suffix}")
                for part in ("", "ES", "Apar", "Bpar")
            )
            assert total is not None
            assert es is not None
            assert apar is not None
            assert bpar is not None
            np.testing.assert_allclose(
                np.asarray(total),
                np.asarray(es) + np.asarray(apar) + np.asarray(bpar),
                rtol=1.0e-5,
                atol=1.0e-6,
                err_msg=f"{channel}_{suffix}",
            )

    assert res.diagnostics.turbulent_heating_species_t is not None
    turb_heat_s = np.asarray(res.diagnostics.turbulent_heating_species_t)
    for suffix, axes in (("kxst", 2), ("kyst", 2), ("kxkyst", (2, 3)), ("zst", 2)):
        heating = getattr(resolved, f"TurbulentHeating_{suffix}")
        assert heating is not None
        np.testing.assert_allclose(
            np.asarray(heating).sum(axis=axes),
            turb_heat_s,
            rtol=1.0e-5,
            atol=1.0e-6,
            err_msg=suffix,
        )


@pytest.mark.parametrize(
    "method,fixed_dt", [("rk2", True), ("rk2", False), ("imex-ars3", True)]
)
def test_runtime_nonlinear_disable_diagnostics(method, fixed_dt, tmp_path) -> None:
    cfg, start = _two_mode_case(
        # The implicit factor refuses adiabatic electrons with a zonal kx != 0.
        kinetic_electrons=method == "imex-ars3",
        method="rk3",
        fixed_dt=fixed_dt,
    )
    options = dict(initial_state=start, Nl=2, Nm=4, dt=0.01, steps=3)
    res = run_runtime_nonlinear(cfg, method=method, diagnostics=False, **options)
    cfg = replace(cfg, time=replace(cfg.time, method=method))
    reference = run_runtime_nonlinear(cfg, return_state=True, **options)
    assert res.diagnostics is None and res.state is None
    _assert_not_empty(reference.diagnostics.heat_flux_t, reference.state)
    saved = json.loads(Path(res.save(tmp_path / "result")["summary"]).read_text())
    assert tuple(saved["n_state_shape"]) == reference.state.shape
    assert res.fields.phi.shape == reference.fields.phi.shape
    phi = reference.fields.phi
    # Two compiled versions round differently: rtol = 1e-7 allows nothing where phi is
    # zero and is just below float32 rounding.
    np.testing.assert_allclose(res.fields.phi, phi, atol=_rounding_of(phi))
    assert res.phi2 == pytest.approx(float(np.mean(np.abs(reference.fields.phi) ** 2)))


def test_runtime_nonlinear_final_state_refuses_collision_split() -> None:
    base = _nonlinear_ion_cfg()
    cfg = replace(
        base,
        species=(replace(base.species[0], nu=0.1),),
        time=replace(base.time, method="rk2", fixed_dt=True, collision_split=True),
    )
    with pytest.raises(
        ValueError, match="collision_split = true requires nonlinear diagnostic"
    ):
        run_runtime_nonlinear(
            cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.01, steps=3, diagnostics=False
        )


def test_runtime_nonlinear_validates_dt_steps_and_fixed_mode_contract() -> None:
    cfg = _nonlinear_ion_cfg()

    with pytest.raises(ValueError, match="dt must be > 0"):
        run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.0, steps=2)

    with pytest.raises(ValueError, match="steps must be >= 1"):
        run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.1, steps=0)

    fixed_cfg = replace(
        cfg, expert=RuntimeExpertConfig(fixed_mode=True, iky_fixed=None, ikx_fixed=None)
    )
    with pytest.raises(ValueError, match="expert.iky_fixed and expert.ikx_fixed"):
        run_runtime_nonlinear(fixed_cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.1, steps=2)


@pytest.mark.parametrize("mode,scale", [("replace", 2.5), ("add", 3.0)])
def test_runtime_init_file_modes(mode, scale, tmp_path) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(Nx=2, Ny=4, Nz=4, Lx=6.28, Ly=6.28, boundary="periodic"),
        init=InitializationConfig(
            init_field="density",
            init_amp=0.25 if mode == "add" else 1.0e-8,
            gaussian_init=False,
            init_single=mode == "add",
            init_file=str(tmp_path / "restart.bin"),
            init_file_scale=scale,
            init_file_mode=mode,
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    raw = np.full(
        (1, 3, 4, grid.ky.size, grid.kx.size, grid.z.size),
        1.0 if mode == "add" else 1.0 + 2.0j,
        dtype=np.complex64,
    )
    raw.tofile(cfg.init.init_file)
    g0 = _build_initial_condition(
        grid, geom, cfg, ky_index=1, kx_index=0, Nl=3, Nm=4, nspecies=1
    )
    expected = scale * raw
    if mode == "add":
        expected[0, 0, 0, 1, 0, :] += 0.25
    np.testing.assert_allclose(g0, expected)


@pytest.mark.parametrize(
    ("init_extra", "atol"),
    [
        pytest.param({}, 1.0e-8, id="gx-real-phase"),
        pytest.param({"kpar_init": 2.0}, 1.0e-6, id="gx-kpar-phase"),
    ],
)
def test_runtime_single_mode_init_matches_gx_phase(init_extra, atol) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        init=InitializationConfig(
            init_field="density",
            init_amp=0.25,
            gaussian_init=False,
            init_single=True,
            **init_extra,
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 1.0)))

    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=1
        )
    )

    z = np.asarray(grid.z, dtype=float)
    z_period = _periodic_zp_from_grid(z)
    expected = 0.25 * np.cos(float(cfg.init.kpar_init) * z / z_period)
    seeded = g0[0, 0, 0, ky_index, 0, :]
    assert np.allclose(seeded.real, expected, atol=atol)
    assert np.allclose(seeded.imag, 0.0)


@pytest.mark.parametrize(
    ("init_extra", "expected_profile"),
    [
        pytest.param(
            {"gaussian_init": False, "kpar_init": 1.0},
            lambda init, z: np.cos(
                float(init.kpar_init) * z / _periodic_zp_from_grid(z)
            ),
            id="cosine",
        ),
        pytest.param(
            {"gaussian_init": True, "gaussian_width": 1.0},
            lambda init, z: np.exp(-((z / init.gaussian_width) ** 2)),
            id="gaussian",
        ),
    ],
)
def test_runtime_phi_init_inverts_adiabatic_zonal_quasineutrality(
    init_extra, expected_profile
) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=4, Ny=4, Nz=16, Lx=2.0 * np.pi, Ly=2.0 * np.pi, boundary="periodic"
        ),
        init=InitializationConfig(
            init_field="phi", init_amp=0.25, init_single=True, **init_extra
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        species=(
            RuntimeSpeciesConfig(
                name="ion", charge=1.0, density=1.0, temperature=1.0, kinetic=True
            ),
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    ky_index = 0
    kx_index = 1

    g0 = _build_initial_condition(
        grid, geom, cfg, ky_index=ky_index, kx_index=kx_index, Nl=2, Nm=2, nspecies=1
    )
    params = build_runtime_linear_params(cfg, Nm=2, geom=geom)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
    fields = compute_fields_cached(jnp.asarray(g0), cache, params, use_custom_vjp=False)

    z = np.asarray(grid.z, dtype=float)
    expected_phi = cfg.init.init_amp * expected_profile(cfg.init, z)
    recovered_phi = np.asarray(fields.phi[ky_index, kx_index, :])
    seeded_density = np.asarray(g0)[0, 0, 0, ky_index, kx_index, :]

    assert np.allclose(recovered_phi.real, expected_phi, rtol=1.0e-5, atol=1.0e-6)
    assert np.allclose(recovered_phi.imag, 0.0, atol=1.0e-7)
    assert not np.allclose(seeded_density.real, expected_phi)


@pytest.mark.parametrize("boundary", ["periodic", "open"])
def test_runtime_phi_init_zonal_correction_follows_kx_value_not_index(
    boundary: str,
) -> None:
    base = _base_runtime_cfg()
    cfg = replace(
        base,
        geometry=(
            replace(base.geometry, s_hat=0.0) if boundary == "open" else base.geometry
        ),
        collisions=(
            replace(base.collisions, hypercollisions_kz=0.0)
            if boundary == "open"
            else base.collisions
        ),
        grid=GridConfig(Nx=4, Ny=4, Nz=16, Lx=62.8, Ly=2.0 * np.pi, boundary=boundary),
        init=InitializationConfig(
            init_field="phi",
            init_amp=0.25,
            init_single=True,
            gaussian_init=True,
            gaussian_width=1.0,
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        species=(
            RuntimeSpeciesConfig(
                name="ion", charge=1.0, density=1.0, temperature=1.0, kinetic=True
            ),
        ),
    )
    std = build_spectral_grid(cfg.grid)
    kx1 = float(std.kx[1])
    one_base = build_spectral_grid(replace(cfg.grid, Nx=1))
    one = replace(
        one_base,
        kx=np.asarray([kx1]),
        kx_grid=np.full_like(one_base.kx_grid, kx1),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = build_runtime_linear_params(cfg, Nm=2, geom=geom)

    g_std = _build_initial_condition(
        std, geom, cfg, ky_index=0, kx_index=1, Nl=2, Nm=2, nspecies=1
    )
    g_one = _build_initial_condition(
        one, geom, cfg, ky_index=0, kx_index=0, Nl=2, Nm=2, nspecies=1
    )
    cache_one = build_linear_cache(one, geom, params, Nl=2, Nm=2)
    fields_one = compute_fields_cached(
        jnp.asarray(g_one), cache_one, params, use_custom_vjp=False
    )

    z = np.asarray(one.z, dtype=float)
    expected_phi = cfg.init.init_amp * np.exp(-((z / cfg.init.gaussian_width) ** 2))
    np.testing.assert_allclose(
        np.asarray(g_one)[0, 0, 0, 0, 0, :],
        np.asarray(g_std)[0, 0, 0, 0, 1, :],
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fields_one.phi[0, 0, :]).real,
        expected_phi,
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fields_one.phi[0, 0, :]).imag, 0.0, atol=1.0e-7
    )

    algebra = startup._phi_moment_algebra(
        cache=cache_one, params=params, nspecies=1, ky_i=0, kx_i=0
    )
    phi_c = expected_phi.astype(np.complex64)
    uncorrected = algebra.denom.astype(np.complex64) * phi_c
    nbar_one = startup._density_average_for_target_phi(
        phi_c, algebra=algebra, cache=cache_one, ky_i=0, kx_i=0
    )
    if boundary == "open":
        assert cache_one.open_ends
        np.testing.assert_allclose(nbar_one, uncorrected, rtol=1.0e-6, atol=0.0)
        return

    assert not cache_one.open_ends
    assert not np.allclose(nbar_one, uncorrected)
    # Zero kx at a nonzero index keeps the uncorrected density average.
    zero_at_one = SimpleNamespace(
        ky=np.asarray([0.0]),
        kx=np.asarray([kx1, 0.0]),
    )
    nbar_zero = startup._density_average_for_target_phi(
        phi_c, algebra=algebra, cache=zero_at_one, ky_i=0, kx_i=1
    )
    np.testing.assert_allclose(nbar_zero, uncorrected, rtol=1.0e-6, atol=0.0)


def test_runtime_phi_init_tiny_nonzero_ky_skips_zonal_correction() -> None:
    base = _base_runtime_cfg()
    cfg = replace(
        base,
        geometry=replace(base.geometry, s_hat=0.0),
        grid=GridConfig(
            Nx=1,
            Ny=4,
            Nz=16,
            Lx=62.8,
            Ly=2.0 * np.pi * 1.0e9,
            boundary="periodic",
        ),
        init=InitializationConfig(
            init_field="phi",
            init_amp=0.25,
            init_single=True,
            gaussian_init=True,
            gaussian_width=1.0,
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        species=(
            RuntimeSpeciesConfig(
                name="ion", charge=1.0, density=1.0, temperature=1.0, kinetic=True
            ),
        ),
    )
    kx1 = 0.1
    one_base = build_spectral_grid(cfg.grid)
    one = replace(
        one_base,
        kx=np.asarray([kx1]),
        kx_grid=np.full_like(one_base.kx_grid, kx1),
    )
    assert float(one.ky[1]) != 0.0
    assert np.isclose(float(one.ky[1]), 0.0)

    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = build_runtime_linear_params(cfg, Nm=2, geom=geom)
    g_one = _build_initial_condition(
        one, geom, cfg, ky_index=1, kx_index=0, Nl=2, Nm=2, nspecies=1
    )
    cache_one = build_linear_cache(one, geom, params, Nl=2, Nm=2)
    fields_one = compute_fields_cached(
        jnp.asarray(g_one), cache_one, params, use_custom_vjp=False
    )

    z = np.asarray(one.z, dtype=float)
    expected_phi = cfg.init.init_amp * np.exp(-((z / cfg.init.gaussian_width) ** 2))
    algebra = startup._phi_moment_algebra(
        cache=cache_one, params=params, nspecies=1, ky_i=1, kx_i=0
    )
    phi_c = expected_phi.astype(np.complex64)
    nbar = startup._density_average_for_target_phi(
        phi_c, algebra=algebra, cache=cache_one, ky_i=1, kx_i=0
    )
    np.testing.assert_allclose(
        nbar, algebra.denom.astype(np.complex64) * phi_c, rtol=1.0e-6, atol=0.0
    )
    np.testing.assert_allclose(
        np.asarray(fields_one.phi[1, 0, :]).real,
        expected_phi,
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray(fields_one.phi[1, 0, :]).imag, 0.0, atol=1.0e-7
    )


def test_runtime_phi_init_rejects_masked_gauge_mode() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=4, Ny=4, Nz=8, Lx=2.0 * np.pi, Ly=2.0 * np.pi, boundary="periodic"
        ),
        init=InitializationConfig(
            init_field="phi", init_amp=0.25, gaussian_init=False, init_single=True
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)

    with pytest.raises(ValueError, match="gauge mode"):
        _build_initial_condition(
            grid, geom, cfg, ky_index=0, kx_index=0, Nl=2, Nm=2, nspecies=1
        )


def _seed_cache(*, Jl, mask0, ky: float) -> SimpleNamespace:
    return SimpleNamespace(
        Jl=Jl((1, 1, 1, 1, 3), dtype=float),
        jacobian=np.ones(3, dtype=float),
        mask0=mask0((1, 1, 3), dtype=bool),
        ky=np.asarray([ky]),
    )


def test_runtime_startup_phi_density_seed_validation_paths() -> None:
    cache = _seed_cache(Jl=np.ones, mask0=np.zeros, ky=0.2)
    params = LinearParams(
        charge_sign=np.asarray([1.0]),
        density=np.asarray([1.0]),
        tz=np.asarray([1.0]),
        tau_e=0.0,
    )
    phi = np.asarray([1.0, 0.5, 0.25], dtype=np.complex64)

    with pytest.raises(ValueError, match="at least one kinetic"):
        startup._density_moments_for_target_phi(
            phi, cache=cache, params=params, ky_i=0, kx_i=0, species_targets=()
        )
    with pytest.raises(ValueError, match="out of range"):
        startup._density_moments_for_target_phi(
            phi, cache=cache, params=params, ky_i=0, kx_i=0, species_targets=(1,)
        )

    bad_params = replace(params, density=np.asarray([np.nan]))
    with pytest.raises(ValueError, match="non-finite"):
        startup._density_moments_for_target_phi(
            phi, cache=cache, params=bad_params, ky_i=0, kx_i=0, species_targets=(0,)
        )

    zero_coupling_cache = _seed_cache(Jl=np.zeros, mask0=np.zeros, ky=0.2)
    tau_params = replace(params, tau_e=1.0)
    with pytest.raises(ValueError, match="cannot be represented"):
        startup._density_moments_for_target_phi(
            phi,
            cache=zero_coupling_cache,
            params=tau_params,
            ky_i=0,
            kx_i=0,
            species_targets=(0,),
        )

    zero_phi = np.zeros(3, dtype=np.complex64)
    masked_cache = _seed_cache(Jl=np.ones, mask0=np.ones, ky=0.0)
    seed = startup._density_moments_for_target_phi(
        zero_phi,
        cache=masked_cache,
        params=params,
        ky_i=0,
        kx_i=0,
        species_targets=(0,),
    )
    np.testing.assert_allclose(seed[0], zero_phi)

    assert startup._periodic_zp_from_grid(np.asarray([0.0])) == pytest.approx(1.0)
    assert startup._periodic_zp_from_grid(np.asarray([1.0, 1.0])) == pytest.approx(1.0)
    np.testing.assert_allclose(
        startup._as_runtime_species_array(2.0, 3, "density"), [2.0, 2.0, 2.0]
    )
    np.testing.assert_allclose(
        startup._as_runtime_species_array(np.asarray([1.0, 2.0]), 2, "density"),
        [1.0, 2.0],
    )
    with pytest.raises(ValueError, match="length 2"):
        startup._as_runtime_species_array(np.asarray([1.0, 2.0, 3.0]), 2, "density")

    z = np.linspace(-1.0, 1.0, 5)
    profile = dict(
        kx=0.1, ky=0.2, s_hat=0.8, width=1.0, envelope_constant=1.0, envelope_sine=0.0
    )
    direct_phi = startup._build_single_phi_gaussian_profile(z, **profile)
    delegated = startup._build_gaussian_profile(z, **profile)
    np.testing.assert_allclose(direct_phi, delegated)
    assert (
        startup._expand_ky(
            np.zeros((1, 1, 1, 2, 1, 1), dtype=np.complex64), ny_full=1
        ).shape[-3]
        == 2
    )
    # _expand_ky takes the grid's own Ny rather than inferring it from Nyc.
    # Inferring the even branch expanded a Nyc=5 block to 8 rows on a 9-row
    # grid; tests/unit/core/test_core_numerics.py owns the general statement.
    for ny_full in (8, 9):
        assert (
            startup._expand_ky(
                np.zeros((1, 1, 1, 5, 4, 1), dtype=np.complex64), ny_full=ny_full
            ).shape[-3]
            == ny_full
        )
    assert (
        startup._enforce_full_ky_hermitian(
            np.zeros((1, 1, 1, 2, 1, 1), dtype=np.complex64)
        ).shape[-3]
        == 2
    )


def test_runtime_startup_initial_condition_resolution_errors() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=4, Ny=4, Nz=8, Lx=2.0 * np.pi, Ly=2.0 * np.pi, boundary="periodic"
        ),
        init=InitializationConfig(
            init_field="qpar", init_amp=0.25, gaussian_init=False, init_single=True
        ),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    with pytest.raises(ValueError, match="moment exceeds"):
        _build_initial_condition(
            grid, geom, cfg, ky_index=1, kx_index=0, Nl=1, Nm=2, nspecies=1
        )

    phi_cfg = replace(cfg, init=replace(cfg.init, init_field="phi"))
    with pytest.raises(ValueError, match="requires at least one"):
        _build_initial_condition(
            grid, geom, phi_cfg, ky_index=1, kx_index=0, Nl=0, Nm=1, nspecies=1
        )


@pytest.mark.parametrize("method", ["rk2", "rk4-pi"])
def test_runtime_nonlinear_adaptive_dt(method, monkeypatch) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        time=TimeConfig(
            t_max=0.2,
            dt=0.01,
            method=method,
            sample_stride=1,
            fixed_dt=False,
            dt_min=1.0e-5,
            dt_max=0.02,
            cfl=0.5,
        ),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )
    res = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.01, steps=4)
    assert res.diagnostics is not None
    t_arr = np.asarray(res.diagnostics.t)
    assert np.all(np.diff(t_arr) > 0)

    import gkx.solvers.nonlinear.diagnostics as backend

    prepare = backend.prepare_nonlinear_explicit_diagnostics
    calls = []

    def observe(*args, **kwargs):
        calls.append(kwargs)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(backend, "prepare_nonlinear_explicit_diagnostics", observe)
    cfg = replace(
        cfg,
        time=replace(cfg.time, t_max=0.3, dt=0.001, dt_max=0.001, run_to="t_max"),
    )
    res = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4)
    assert len(calls) == 1 and len(res.t) >= 300  # three chunks, one compiled scan
    assert np.all(np.diff(res.t) > 0)
    assert res.t[-1] == pytest.approx(0.3)


def test_runtime_nonlinear_adaptive_default_steps_match_integrator_dt_cap() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        time=TimeConfig(
            t_max=0.2,
            dt=0.01,
            method="rk3",
            sample_stride=1,
            diagnostics_stride=1,
            fixed_dt=False,
            dt_min=1.0e-5,
            dt_max=None,
            cfl=1.0,
        ),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )

    steps_val = _infer_runtime_nonlinear_steps(cfg, dt=0.01, steps=None)

    assert steps_val == 20


def test_runtime_gaussian_init_populates_multiple_modes_when_not_single() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=6,
            Ny=8,
            Nz=16,
            Lx=6.28,
            Ly=6.28,
            boundary="linked",
            y0=10.0,
            ntheta=16,
            nperiod=1,
        ),
        init=InitializationConfig(
            init_field="density",
            init_amp=1.0e-8,
            gaussian_init=True,
            gaussian_width=0.5,
            init_single=False,
        ),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 1.0)))
    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=ky_index, kx_index=0, Nl=2, Nm=2, nspecies=1
        )
    )
    amp_kykx = np.max(np.abs(g0[0, 0, 0, ...]), axis=-1)
    nonzero = amp_kykx > 0.0
    assert int(np.count_nonzero(nonzero)) > 1


def test_runtime_full_ky_initial_condition_mirrors_negative_ky_block() -> None:
    """The two-sided seed writes each mode's conjugate partner as well.

    Named as a two-sided case because that is its whole subject: a half
    axis stores no negative row to mirror onto, so the rule this pins is
    inapplicable there rather than merely unnecessary.
    """

    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=10,
            Ny=22,
            Nz=16,
            Lx=1.25,
            Ly=6.28,
            boundary="linked",
            y0=0.2,
            ntheta=16,
            nperiod=1,
            ky_layout="full",
        ),
        init=InitializationConfig(
            init_field="density",
            init_amp=1.0,
            gaussian_init=True,
            gaussian_width=0.5,
            init_single=True,
            init_electrons_only=True,
        ),
        species=(
            RuntimeSpeciesConfig(name="ion", charge=1.0, kinetic=True),
            RuntimeSpeciesConfig(name="electron", charge=-1.0, kinetic=True),
        ),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 5.0)))

    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=2
        )
    )

    neg_ky = g0.shape[3] - ky_index
    kx_neg = np.concatenate(([0], np.arange(g0.shape[4] - 1, 0, -1)))
    expected = np.conj(g0[1, 0, 0, ky_index, :, :])[kx_neg, :]
    assert np.allclose(g0[1, 0, 0, neg_ky, :, :], expected)
    assert np.allclose(g0[0], 0.0)


def test_runtime_nonlinear_dealias_toggle_executes() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        time=TimeConfig(
            t_max=0.03,
            dt=0.01,
            method="rk2",
            sample_stride=1,
            diagnostics_stride=1,
            nonlinear_dealias=False,
        ),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )
    res = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=3, Nm=4, steps=3)
    assert res.diagnostics is not None
    assert np.all(np.isfinite(res.diagnostics.Wphi_t))


def test_runtime_init_species_targets_all_vs_electrons_only() -> None:
    cfg_all = replace(
        _base_runtime_cfg(),
        grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=6.28, boundary="periodic"),
        species=(
            RuntimeSpeciesConfig(name="ion", charge=1.0),
            RuntimeSpeciesConfig(name="electron", charge=-1.0, mass=1.0 / 3670.0),
        ),
        init=InitializationConfig(
            init_field="density",
            init_amp=1.0e-8,
            gaussian_init=False,
            init_single=True,
            init_electrons_only=False,
        ),
    )
    geom = SAlphaGeometry.from_config(cfg_all.geometry)
    grid = build_spectral_grid(cfg_all.grid)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 1.0)))
    g_all = np.asarray(
        _build_initial_condition(
            grid, geom, cfg_all, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=2
        )
    )
    assert np.max(np.abs(g_all[0])) > 0.0
    assert np.max(np.abs(g_all[1])) > 0.0

    cfg_e = replace(cfg_all, init=replace(cfg_all.init, init_electrons_only=True))
    g_e = np.asarray(
        _build_initial_condition(
            grid, geom, cfg_e, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=2
        )
    )
    assert np.max(np.abs(g_e[0])) == 0.0
    assert np.max(np.abs(g_e[1])) > 0.0


def test_runtime_initial_condition_accepts_sampled_geometry_contract() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        init=InitializationConfig(
            init_field="density", init_amp=1.0e-8, gaussian_init=False, init_single=True
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = sample_flux_tube_geometry(SAlphaGeometry.from_config(cfg.geometry), grid.z)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 1.0)))
    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=1
        )
    )
    assert g0.shape == (1, 3, 4, grid.ky.size, grid.kx.size, grid.z.size)
    assert np.all(np.isfinite(g0))


def test_runtime_linear_accepts_gx_netcdf_geometry(tmp_path) -> None:
    netcdf4 = pytest.importorskip("netCDF4")
    Dataset = netcdf4.Dataset

    cfg = replace(
        _ion_cfg("none"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
    )
    grid = build_spectral_grid(cfg.grid)
    theta = np.asarray(grid.z, dtype=float)
    path = tmp_path / "geom.out.nc"
    with Dataset(path, "w") as root:
        root.createDimension("theta", theta.size)
        grids = root.createGroup("Grids")
        geom = root.createGroup("Geometry")
        grids.createVariable("theta", "f8", ("theta",))[:] = theta
        analytic = SAlphaGeometry.from_config(cfg.geometry)
        sampled = sample_flux_tube_geometry(analytic, grid.z)
        for name, values in {
            "bmag": np.asarray(sampled.bmag_profile),
            "bgrad": np.asarray(sampled.bgrad_profile),
            "gds2": np.asarray(sampled.gds2_profile),
            "gds21": np.asarray(sampled.gds21_profile),
            "gds22": np.asarray(sampled.gds22_profile),
            "cvdrift": np.asarray(sampled.cv_profile),
            "gbdrift": np.asarray(sampled.gb_profile),
            "cvdrift0": np.asarray(sampled.cv0_profile),
            "gbdrift0": np.asarray(sampled.gb0_profile),
            "jacobian": np.asarray(sampled.jacobian_profile),
            "grho": np.asarray(sampled.grho_profile),
        }.items():
            geom.createVariable(name, "f8", ("theta",))[:] = values
        for name, value in {
            "gradpar": sampled.gradpar_value,
            "q": sampled.q,
            "shat": sampled.s_hat,
            "rmaj": sampled.R0,
            "aminor": sampled.epsilon * sampled.R0,
        }.items():
            geom.createVariable(name, "f8", ())[:] = value

    cfg_nc = replace(
        cfg,
        geometry=replace(
            cfg.geometry, model="imported-netcdf", geometry_file=str(path)
        ),
    )
    # ky = 1 is the first finite row of this grid; 0.2 would select the
    # undriven (0, 0) mode, whose spectrum is all neutral.
    out = run_runtime_linear(cfg_nc, ky_target=1.0, Nl=4, Nm=6, solver="krylov")

    assert np.isfinite(out.gamma)
    assert np.isfinite(out.omega)


def _write_sampled_root_eik(tmp_path, cfg, name: str = "geom.eik.nc") -> Path:
    netcdf4 = pytest.importorskip("netCDF4")
    theta = np.linspace(-3.0 * np.pi, 3.0 * np.pi, cfg.grid.Nz + 1)
    path = tmp_path / name
    sampled = sample_flux_tube_geometry(SAlphaGeometry.from_config(cfg.geometry), theta)
    _write_root_eik_geometry(path, sampled, netcdf4.Dataset)
    return path


def _adiabatic_ion_cfg(**overrides) -> RuntimeConfig:
    return replace(
        _ion_cfg("none"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, tau_e=1.0),
        **overrides,
    )


@pytest.mark.parametrize(
    ("solver", "time_overrides"),
    [
        ("krylov", {}),
        ("explicit_time", {"dt": 0.008, "t_max": 0.08, "sample_stride": 1}),
    ],
)
def test_runtime_linear_accepts_root_level_gx_eik_geometry(
    tmp_path, solver, time_overrides
) -> None:
    cfg = _adiabatic_ion_cfg(time=replace(_base_runtime_cfg().time, **time_overrides))
    path = _write_sampled_root_eik(tmp_path, cfg)

    cfg_nc = replace(
        cfg,
        geometry=replace(
            cfg.geometry, model="imported-netcdf", geometry_file=str(path)
        ),
    )
    # A finite row (ky = 1): ky = 0.2 selects the all-neutral (0, 0) mode, whose
    # phi is zero and has no growth rate.
    out = run_runtime_linear(cfg_nc, ky_target=1.0, Nl=4, Nm=6, solver=solver)

    assert np.isfinite(out.gamma)
    assert np.isfinite(out.omega)


def test_runtime_linear_secondary_slab_example_runs() -> None:
    cfg_path = REPO_ROOT / "benchmarks" / "cases" / "secondary_slab.toml"
    cfg, _ = load_runtime_from_toml(cfg_path)

    out = run_runtime_linear(cfg, ky_target=0.1, Nl=3, Nm=8, solver="explicit_time")

    assert np.isfinite(out.gamma)
    assert np.isfinite(out.omega)


def test_runtime_linear_explicit_time_root_level_geometry_matches_analytic_reference(
    tmp_path,
) -> None:
    netcdf4 = pytest.importorskip("netCDF4")
    Dataset = netcdf4.Dataset

    cfg = _kinetic_linked_cfg()
    theta = np.linspace(-3.0 * np.pi, 3.0 * np.pi, cfg.grid.Nz + 1)
    path = tmp_path / "geom.eik.nc"
    analytic = SAlphaGeometry.from_config(cfg.geometry)
    sampled = sample_flux_tube_geometry(analytic, theta)
    _write_root_eik_geometry(
        path, sampled, Dataset, drift_scale=2.0, jacobian=7.0, drhodpsi=1.0
    )

    cfg_nc = replace(
        cfg,
        geometry=replace(
            cfg.geometry, model="imported-netcdf", geometry_file=str(path)
        ),
    )

    analytic_out = run_runtime_linear(
        cfg, ky_target=0.2, Nl=4, Nm=6, solver="explicit_time"
    )
    imported_out = run_runtime_linear(
        cfg_nc, ky_target=0.2, Nl=4, Nm=6, solver="explicit_time"
    )

    assert imported_out.gamma == pytest.approx(
        analytic_out.gamma, rel=2.0e-3, abs=1.0e-6
    )
    assert imported_out.omega == pytest.approx(
        analytic_out.omega, rel=2.0e-3, abs=1.0e-6
    )


def test_runtime_linear_explicit_time_root_level_geometry_matches_analytic_reference_from_toml(
    tmp_path,
) -> None:
    netcdf4 = pytest.importorskip("netCDF4")
    Dataset = netcdf4.Dataset

    theta = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 33)
    path = tmp_path / "geom.eik.nc"
    analytic = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778, alpha=0.0)
    sampled = sample_flux_tube_geometry(analytic, theta)
    _write_root_eik_geometry(
        path, sampled, Dataset, drift_scale=2.0, jacobian=7.0, drhodpsi=1.0
    )

    toml = f"""
[[species]]
name = "ion"
charge = 1.0
mass = 1.0
density = 1.0
temperature = 1.0
tprim = 3.0
fprim = 1.0
kinetic = true

[grid]
Nx = 1
Ny = 8
Nz = 32
Lx = 62.8
Ly = 62.8
boundary = "linked"
y0 = 10.0
z_min = {-3.0 * np.pi}
z_max = {3.0 * np.pi}

[time]
t_max = 0.08
dt = 0.02
method = "rk4"
sample_stride = 1
fixed_dt = true

[geometry]
model = "imported-netcdf"
geometry_file = "{path}"

[physics]
adiabatic_electrons = true
tau_e = 1.0
electromagnetic = false

[terms]
end_damping = 0.0
hypercollisions = 0.0

[normalization]
contract = "kinetic"
diagnostic_norm = "none"
"""
    cfg_path = tmp_path / "runtime_w7x.toml"
    cfg_path.write_text(toml, encoding="utf-8")

    cfg_loaded, _ = load_runtime_from_toml(cfg_path)
    cfg_ref = _kinetic_linked_cfg()

    loaded_out = run_runtime_linear(
        cfg_loaded, ky_target=0.2, Nl=4, Nm=6, solver="explicit_time"
    )
    analytic_out = run_runtime_linear(
        cfg_ref, ky_target=0.2, Nl=4, Nm=6, solver="explicit_time"
    )

    assert loaded_out.gamma == pytest.approx(analytic_out.gamma, rel=2.0e-3, abs=1.0e-6)
    assert loaded_out.omega == pytest.approx(analytic_out.omega, rel=2.0e-3, abs=1.0e-6)


@pytest.mark.parametrize(
    ("grid_config", "init_config"),
    [
        pytest.param(
            None,
            InitializationConfig(
                init_field="all", init_amp=1.0, gaussian_init=False, init_single=True
            ),
            id="single-mode",
        ),
        pytest.param(
            GridConfig(
                Nx=6,
                Ny=8,
                Nz=16,
                Lx=6.28,
                Ly=6.28,
                boundary="linked",
                y0=10.0,
                ntheta=16,
                nperiod=1,
            ),
            InitializationConfig(
                init_field="all",
                init_amp=1.0,
                gaussian_init=True,
                gaussian_width=0.5,
                init_single=False,
            ),
            id="multimode-gaussian",
        ),
        pytest.param(
            GridConfig(Nx=6, Ny=8, Nz=16, Lx=6.28, Ly=6.28, boundary="periodic"),
            InitializationConfig(
                init_field="all",
                init_amp=1.0,
                gaussian_init=False,
                init_single=False,
                random_seed=7,
            ),
            id="multimode-random",
        ),
    ],
)
def test_runtime_init_all_preserves_hermite_moment_normalization(
    grid_config: GridConfig | None, init_config: InitializationConfig
) -> None:
    overrides = {"init": init_config}
    if grid_config is not None:
        overrides["grid"] = grid_config
    cfg = replace(_base_runtime_cfg(), **overrides)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    ky_index = int(np.argmin(np.abs(np.asarray(grid.ky) - 1.0)))
    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=ky_index, kx_index=0, Nl=3, Nm=4, nspecies=1
        )
    )[0]

    amp_density = np.max(np.abs(g0[0, 0, ...]))
    amp_tpar = np.max(np.abs(g0[0, 2, ...]))
    amp_qpar = np.max(np.abs(g0[0, 3, ...]))
    assert amp_density > 0.0
    assert np.isclose(amp_tpar / amp_density, 1.0 / np.sqrt(2.0))
    assert np.isclose(amp_qpar / amp_density, 1.0 / np.sqrt(6.0))


def test_runtime_random_multimode_init_matches_glibc_random_sequence() -> None:
    """The seeded pattern is pinned against a two-sided expectation array.

    The glibc draw order is the same on both axes -- it runs over the
    dealiased positive rows, which are the same rows -- but the expectation
    below is written out for the two-sided grid, conjugate partners included,
    so the grid it is compared against has to be that one.
    """

    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=6, Ny=8, Nz=8, Lx=6.28, Ly=6.28, boundary="periodic", ky_layout="full"
        ),
        init=InitializationConfig(
            init_field="density",
            init_amp=1.0,
            gaussian_init=False,
            init_single=False,
            random_seed=7,
        ),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=1, kx_index=0, Nl=1, Nm=1, nspecies=1
        )
    )[0, 0, 0]

    z = np.asarray(grid.z, dtype=float)
    z_period = _periodic_zp_from_grid(z)
    z_phase = np.cos(float(cfg.init.kpar_init) * z / z_period)
    active_modes = _dealiased_initial_mode_pairs(grid)
    expected = np.zeros_like(g0)
    for (kx_i, ky_i), (ra, rb) in zip(
        active_modes,
        cfg.init.init_amp
        * _glibc_random_pairs_reference(int(cfg.init.random_seed), len(active_modes)),
        strict=True,
    ):
        vals = ((rb + 1j * ra) if kx_i == 0 else (ra + 1j * rb)) * z_phase
        expected[ky_i, kx_i, :] = vals
        if kx_i != 0:
            expected[ky_i, expected.shape[1] - kx_i, :] = (rb + 1j * ra) * z_phase
    ny = expected.shape[0]
    nyc = ny // 2 + 1
    neg_hi = nyc - 1 if (ny % 2) == 0 else nyc
    neg = np.conj(expected[1:neg_hi])[::-1]
    kx_neg = np.concatenate(([0], np.arange(expected.shape[1] - 1, 0, -1)))
    expected[nyc:] = neg[:, kx_neg, :]

    assert np.allclose(g0, expected, atol=1.0e-6)


def test_runtime_dealiased_initial_mode_pairs_match_dealiased_loop_bounds() -> None:
    grid = build_spectral_grid(
        GridConfig(Nx=96, Ny=96, Nz=8, Lx=6.28, Ly=6.28, boundary="periodic")
    )
    active_modes = _dealiased_initial_mode_pairs(grid)

    assert active_modes[0] == (0, 1)
    assert active_modes[-1] == (31, 31)
    assert len(active_modes) == 32 * 31
    assert all(0 <= kx_i <= 31 for kx_i, _ in active_modes)
    assert all(1 <= ky_i <= 31 for _, ky_i in active_modes)


def test_runtime_centered_glibc_random_pairs_match_glibc_reference() -> None:
    vals = _centered_glibc_random_pairs(22, 5)
    ref = _glibc_random_pairs_reference(22, 5)

    assert np.allclose(vals, ref)


def test_runtime_random_multimode_zero_kx_matches_reference_overwrite_order() -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(Nx=6, Ny=8, Nz=4, Lx=6.28, Ly=6.28, boundary="periodic"),
        init=InitializationConfig(
            init_field="density",
            init_amp=1.0,
            gaussian_init=False,
            init_single=False,
            random_seed=22,
        ),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    g0 = np.asarray(
        _build_initial_condition(
            grid, geom, cfg, ky_index=1, kx_index=0, Nl=1, Nm=1, nspecies=1
        )
    )[0, 0, 0]

    ra, rb = _glibc_random_pairs_reference(22, 1)[0]
    assert np.allclose(g0[1, 0, :], (rb + 1j * ra) * np.ones_like(g0[1, 0, :]))


@pytest.mark.parametrize(
    "init_extra",
    [
        pytest.param({"gaussian_init": False, "random_seed": 7}, id="random"),
        pytest.param({"gaussian_init": True, "gaussian_width": 0.35}, id="gaussian"),
    ],
)
def test_runtime_multimode_init_does_not_depend_on_diagnostic_ky(init_extra) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(Nx=6, Ny=8, Nz=8, Lx=6.28, Ly=6.28, boundary="periodic"),
        init=InitializationConfig(
            init_field="density", init_amp=1.0, init_single=False, **init_extra
        ),
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    grid = build_spectral_grid(cfg.grid)
    g0_ky0, g0_ky1 = (
        np.asarray(
            _build_initial_condition(
                grid, geom, cfg, ky_index=ky, kx_index=1, Nl=1, Nm=1, nspecies=1
            )
        )
        for ky in (0, 1)
    )

    assert np.allclose(g0_ky0, g0_ky1)


def test_runtime_nonlinear_mode_selection_honors_kx_target(monkeypatch) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=5, Ny=5, Nz=8, Lx=12.0, Ly=62.8, boundary="periodic", y0=10.0
        ),
        time=TimeConfig(
            t_max=0.02,
            dt=0.01,
            method="rk3",
            sample_stride=1,
            diagnostics_stride=1,
            nonlinear_dealias=False,
        ),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        physics=RuntimePhysicsConfig(adiabatic_electrons=True, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )

    captured = _record_mode_selection(monkeypatch)
    _res = run_runtime_nonlinear(
        cfg, ky_target=0.1, kx_target=-1.1, Nl=3, Nm=4, steps=1
    )

    assert captured["omega_ky_index"] == 1
    assert captured["omega_kx_index"] == 3


def test_linear_kx_beyond_the_linked_cutoff_is_refused() -> None:
    base = _base_runtime_cfg()
    box = dict(Nx=8, Ny=8, Nz=16, Lx=62.8, Ly=62.8)
    run = dict(ky_target=0.1, Nl=2, Nm=2, solver="time", dt=0.01, steps=20)
    linked = replace(base, grid=GridConfig(**box, boundary="linked"))
    periodic = replace(base, grid=GridConfig(**box, boundary="periodic"))

    with pytest.raises(ValueError, match=r"kx=0\.3017 .* usable \|kx\| is 0\.2012\."):
        run_runtime_linear(linked, kx_target=0.3, **run)
    assert np.isfinite(run_runtime_linear(linked, kx_target=0.2, **run).gamma)
    assert np.isfinite(run_runtime_linear(periodic, kx_target=0.3, **run).gamma)


def test_run_command_uses_toml_output_path_for_a_linear_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    base = _base_runtime_cfg()
    cfg = replace(base, output=replace(base.output, path=str(tmp_path / "linear_case")))

    def fake_load_runtime_from_toml(_path):
        return cfg, {"run": {"ky": 0.2, "Nl": 4, "Nm": 6, "solver": "krylov"}}

    def fake_run_runtime_linear(*_args, **_kwargs):
        return _linear(0.2, 0.1, 0.2)

    patch_runtime(monkeypatch, "load_runtime_from_toml", fake_load_runtime_from_toml)
    patch_runtime(monkeypatch, "run_runtime_linear", fake_run_runtime_linear)

    args = argparse.Namespace(
        config=str(tmp_path / "dummy.toml"), out=None, plots=False
    )
    rc = run_runtime_linear_command(args)

    assert rc == 0
    assert (tmp_path / "linear_case.summary.json").exists()


@pytest.mark.parametrize(
    ("strategy", "axis"),
    [("velocity", "hermite"), ("velocity", "species_hermite"), ("state", "ky")],
)
def test_removed_linear_routes_are_refused_by_name(
    tmp_path: Path, strategy: str, axis: str
) -> None:
    """The removed Hermite, species x Hermite and state routes name what to use."""

    cfg_path = tmp_path / "velocity_auto.toml"
    cfg_path.write_text(
        f"""
[grid]
Nx = 1
Ny = 4
Nz = 4
Lx = 6.28
Ly = 62.8318530718
boundary = "periodic"

[time]
t_max = 0.02
dt = 0.01
method = "rk2"
sample_stride = 1

[geometry]
model = "s-alpha"
q = 1.4
s_hat = 0.8
epsilon = 0.18
R0 = 2.77778

[init]
init_field = "density"
init_amp = 1.0e-8
gaussian_init = false

[physics]
adiabatic_electrons = true
electrostatic = true
collisions = false
hypercollisions = false
use_apar = false
use_bpar = false
beta = 0.0

[terms]
collisions = 0.0
hypercollisions = 0.0
hyperdiffusion = 0.0
end_damping = 0.0
apar = 0.0
bpar = 0.0

[parallel]
strategy = "{strategy}"
axis = "{axis}"
backend = "auto"
num_devices = 1

[run]
ky = 0.1
Nl = 2
Nm = 3
solver = "time"

[fit]
fit_signal = "phi"
""",
        encoding="utf-8",
    )
    import gkx

    with pytest.raises(ValueError, match="was removed.*scan --workers"):
        gkx.load(cfg_path)
    with pytest.raises(ValueError, match="was removed.*axis='species'"):
        RuntimeParallelConfig(strategy=strategy, axis=axis)
    deck = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(
        deck.replace(f'strategy = "{strategy}"', 'strategy = "velocity"')
        .replace(f'axis = "{axis}"', 'axis = "species"')
        .replace('backend = "auto"', 'backend = "streaming_only"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="removed deck key.*backend = .*thread"):
        gkx.load(cfg_path)


def test_run_command_uses_toml_output_path_for_a_nonlinear_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import gkx.runtime as runtime

    base = _base_runtime_cfg()
    cfg = replace(
        base, output=replace(base.output, path=str(tmp_path / "nonlinear_case"))
    )
    t = np.asarray([0.0, 0.1], dtype=float)
    diag = SimulationDiagnostics(
        t=t,
        dt_t=t + 0.1,
        dt_mean=0.1,
        gamma_t=np.asarray([0.0, 0.1], dtype=float),
        omega_t=np.asarray([0.0, 0.2], dtype=float),
        Wg_t=np.asarray([1.0, 1.1], dtype=float),
        Wphi_t=np.asarray([2.0, 2.1], dtype=float),
        Wapar_t=np.asarray([0.0, 0.0], dtype=float),
        heat_flux_t=np.asarray([4.0, 4.2], dtype=float),
        particle_flux_t=np.asarray([5.0, 5.2], dtype=float),
        energy_t=np.asarray([3.0, 3.2], dtype=float),
    )

    def fake_load_runtime_from_toml(_path):
        return cfg, {"run": {"ky": 0.2, "Nl": 4, "Nm": 6}, "time": {"dt": 0.1}}

    captured: dict[str, object] = {}

    def fake_run_runtime_nonlinear_with_artifacts(*_args, **_kwargs):
        captured.update(_kwargs)
        summary = tmp_path / "nonlinear_case.summary.json"
        diag_path = tmp_path / "nonlinear_case.diagnostics.csv"
        summary.write_text("{}\n", encoding="utf-8")
        diag_path.write_text(
            "t,dt,gamma,omega,Wg,Wphi,Wapar,energy,heat_flux,particle_flux\n",
            encoding="utf-8",
        )
        return (
            runtime.RuntimeNonlinearResult(
                t=t, diagnostics=diag, ky_selected=0.2, kx_selected=0.0
            ),
            {"summary": str(summary), "diagnostics": str(diag_path)},
        )

    patch_runtime(monkeypatch, "load_runtime_from_toml", fake_load_runtime_from_toml)
    patch_runtime(
        monkeypatch,
        "run_runtime_nonlinear_with_artifacts",
        fake_run_runtime_nonlinear_with_artifacts,
    )

    args = argparse.Namespace(
        config=str(tmp_path / "dummy.toml"), out=None, plots=False
    )
    rc = run_runtime_nonlinear_command(args)

    assert rc == 0
    assert captured["out"] == str(tmp_path / "nonlinear_case")
    assert (tmp_path / "nonlinear_case.summary.json").exists()
    assert (tmp_path / "nonlinear_case.diagnostics.csv").exists()


def test_run_runtime_scan_batch_ky_rejects_krylov() -> None:
    cfg = _ion_cfg()
    with pytest.raises(ValueError):
        run_runtime_scan(cfg, ky_values=[0.1, 0.2], solver="krylov", batch_ky=True)


# ---- which [parallel] strategies a per-ky worker may inherit ----
# strategy="batch" once reached the worker's own solve and killed the shipped
# examples/11_parallel_scan deck with NotImplementedError, because a linear
# solve splits only with strategy="velocity". combined_ky (on the axes where
# it does not route to the combined-ky solver) was then measured failing in that
# worker with the identical error. These pin the classification that keeps both
# out of the inner solve, and that keeps the solver-level strategies in it.

_SCAN_LEVEL_STRATEGIES = ("batch", "combined_ky")
_SOLVER_LEVEL_STRATEGIES = ("serial", "shard_map", "velocity")


def _scan_worker_strategies(cfg: RuntimeConfig, ky_values: list[float]) -> list[str]:
    """Return the strategy each per-ky worker would actually solve with."""

    tasks = _scan_worker_tasks(
        cfg,
        np.asarray(ky_values, dtype=float),
        Nl=2,
        Nm=3,
        solver="time",
        krylov_cfg=None,
        options=_RuntimeScanOptions(
            method="rk2",
            dt=None,
            steps=None,
            sample_stride=None,
            auto_window=True,
            tmin=None,
            tmax=None,
            window_fraction=0.4,
            min_points=4,
            start_fraction=0.2,
            growth_weight=0.2,
            require_positive=False,
            min_amp_fraction=0.0,
            window_method="stationary",
            mode_method="project",
            fit_signal="phi",
            show_progress=False,
        ),
    )
    return [str(task["cfg"].parallel.strategy) for task in tasks]


@pytest.mark.parametrize("strategy", _SOLVER_LEVEL_STRATEGIES)
def test_solver_level_strategy_reaches_the_per_ky_worker_untouched(
    strategy: str,
) -> None:
    """A solver-level strategy must be honoured or refused by the solve itself.

    Rewriting these to "serial" would answer a sharding request with an
    unsharded run and still report success.
    """

    cfg = replace(
        _ion_cfg(), parallel=RuntimeParallelConfig(strategy=strategy, axis="species")
    )

    assert _scan_worker_strategies(cfg, [0.15, 0.35]) == [strategy, strategy]


@pytest.mark.parametrize(
    ("strategy", "axis"),
    [("velocity", "species"), ("shard_map", "species_hermite")],
)
def test_explicit_time_refuses_a_sharded_linear_request(strategy, axis) -> None:
    """The CFL-controlled integrator has no sharded route; it must not run serial."""

    parallel = RuntimeParallelConfig(strategy=strategy, axis=axis)
    cfg = replace(_ion_cfg(), parallel=parallel)
    with pytest.raises(NotImplementedError, match="explicit_time"):
        run_runtime_linear(
            cfg, ky_target=0.3, Nl=2, Nm=3, solver="explicit_time", fit_signal="phi"
        )


@pytest.mark.parametrize(
    "parallel", [RuntimeParallelConfig(), RuntimeParallelConfig(auto=True)]
)
def test_explicit_time_accepts_serial_and_auto_placement(parallel) -> None:
    from gkx.workflows.linear import _validate_parallel_linear_time_path

    cfg = replace(_ion_cfg(), parallel=parallel)
    ctx = SimpleNamespace(cfg=cfg, solver_key="explicit_time", fit_key="phi")
    assert _validate_parallel_linear_time_path(ctx, None) is None


def test_every_allowed_parallel_strategy_is_classified_for_ky_workers() -> None:
    """A strategy added to the deck vocabulary cannot reach a worker unclassified."""

    classified = set(_SCAN_LEVEL_STRATEGIES) | set(_SOLVER_LEVEL_STRATEGIES)
    assert classified == set(PARALLEL_STRATEGIES)


def test_an_unclassified_strategy_fails_closed_instead_of_guessing() -> None:
    """Neither default is safe, so an unclassified strategy raises."""

    with pytest.raises(NotImplementedError, match="not classified as scan-level"):
        _worker_parallel_strategy("some_future_strategy")


def test_scan_level_strategy_solves_every_ky_point_exactly_like_serial() -> None:
    """The regression gate: a real scan, no mocks, matching the serial answer.

    Deliberately the time solver with fit_signal="phi": that is the path whose
    RHS reads cfg.parallel, so a forwarded strategy raises there. The krylov
    solver never reads it, so a krylov scan would pass either way and gate
    nothing.

    combined_ky is excluded because at axis="ky" it is routed to the combined-ky
    solver, so it is a different scan rather than a differently dispatched one.
    Its fall-through axis is covered by the test below.
    """

    strategy = "batch"
    cfg = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
    )
    ky_values = [1.0, 2.0]  # rows 1 apart: 0.2 and 0.4 both picked k_y = 0
    shared = dict(
        Nl=2,
        Nm=4,
        solver="time",
        method="rk4",
        dt=0.025,  # under the CFL step 0.029 at k_y = 2
        steps=400,
        sample_stride=4,
        fit_signal="phi",
    )

    serial = run_runtime_scan(cfg, ky_values=ky_values, **shared)
    dispatched = run_runtime_scan(
        replace(
            cfg,
            parallel=RuntimeParallelConfig(
                strategy=strategy, axis="ky", num_devices=2, backend="thread"
            ),
        ),
        ky_values=ky_values,
        **shared,
    )

    np.testing.assert_array_equal(dispatched.ky, serial.ky)
    np.testing.assert_array_equal(dispatched.gamma, serial.gamma)
    np.testing.assert_array_equal(dispatched.omega, serial.omega)
    assert dispatched.parallel["strategy"] == strategy


def test_combined_ky_on_its_fall_through_axis_still_reaches_the_worker() -> None:
    """combined_ky routes away only for axis="ky"; the other axes land here.

    So its place in the scan-level set is load-bearing, not defensive: with
    axis="hermite" the scan runs the independent-worker path, and forwarding
    the strategy raised in the worker exactly like batch did.
    """

    cfg = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
    )
    ky_values = [1.0, 2.0]  # rows 1 apart: 0.2 and 0.4 both picked k_y = 0
    shared = dict(
        Nl=2,
        Nm=4,
        solver="time",
        method="rk4",
        dt=0.025,  # under the CFL step 0.029 at k_y = 2
        steps=400,
        sample_stride=4,
        fit_signal="phi",
    )
    dispatched = run_runtime_scan(
        replace(
            cfg, parallel=RuntimeParallelConfig(strategy="combined_ky", axis="hermite")
        ),
        ky_values=ky_values,
        **shared,
    )

    # parallel is populated by the independent-worker path and left unset by the
    # combined-ky solver, so this is the assertion that the fall-through is real.
    assert dispatched.parallel is not None
    assert dispatched.parallel["strategy"] == "combined_ky"
    serial = run_runtime_scan(cfg, ky_values=ky_values, **shared)
    np.testing.assert_array_equal(dispatched.gamma, serial.gamma)
    np.testing.assert_array_equal(dispatched.omega, serial.omega)


def test_process_scan_workers_match_a_serial_scan_bitwise() -> None:
    """The default on a CPU: two spawned workers give the serial digits."""

    cfg = replace(
        _base_runtime_cfg(),
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
    )
    shared = dict(
        ky_values=[1.0, 2.0], Nl=2, Nm=4, solver="time", method="rk4",
        dt=0.025, steps=400, sample_stride=4, fit_signal="phi",
    )  # fmt: skip
    serial = run_runtime_scan(cfg, **shared)
    spawned = run_runtime_scan(cfg, workers=2, parallel_executor="process", **shared)
    np.testing.assert_array_equal(spawned.gamma, serial.gamma)
    np.testing.assert_array_equal(spawned.omega, serial.omega)


def test_a_process_scan_says_what_it_runs(monkeypatch, capsys) -> None:
    """Worker processes cannot call back: the scan names the work, they print."""

    import gkx.workflows.runtime.orchestration_scan as scan

    point = SimpleNamespace(gamma=0.1, omega=0.2, quasilinear=None)
    seen: list[dict] = []
    fake = lambda _fn, tasks, **_kw: seen.extend(tasks) or [point] * 2  # noqa: E731
    monkeypatch.setattr(scan, "independent_map", fake)
    lines: list[str] = []
    run_runtime_scan(
        _base_runtime_cfg(),
        ky_values=[0.2, 0.4],
        Nl=2,
        Nm=4,
        workers=2,
        parallel_executor="process",
        status_callback=lines.append,
    )
    assert lines == ["2 ky values on 2 worker processes"]
    assert all(task["status"] is scan._say for task in seen)
    scan._say("ky=0.2000 (1/2) started")
    assert capsys.readouterr().out == "scan: ky=0.2000 (1/2) started\n"


def test_run_runtime_scan_parallel_config_batch_rejects_non_ky_axis() -> None:
    cfg = replace(
        _ion_cfg(),
        parallel=RuntimeParallelConfig(strategy="batch", axis="kx", num_devices=2),
    )

    with pytest.raises(ValueError, match="axis='ky'"):
        run_runtime_scan(cfg, ky_values=[0.15, 0.35], solver="time")


def test_run_runtime_scan_batch_empty_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _ion_cfg()

    patch_runtime(monkeypatch, "build_runtime_geometry", lambda _cfg: object())
    patch_runtime(monkeypatch, "apply_geometry_grid_defaults", lambda _geom, grid: grid)
    patch_runtime(
        monkeypatch,
        "build_spectral_grid",
        lambda _grid: SimpleNamespace(
            ky=np.array([0.0, 0.2]), z=np.array([0.0]), kx=np.array([0.0])
        ),
    )
    patch_runtime(
        monkeypatch,
        "build_runtime_linear_params",
        lambda _cfg, **_kwargs: SimpleNamespace(rho_star=1.0),
    )
    patch_runtime(monkeypatch, "build_runtime_linear_terms", lambda _cfg: object())

    with pytest.raises(ValueError):
        run_runtime_scan(cfg, ky_values=[], solver="time", batch_ky=True)


def test_runtime_parameter_scan_updates_config_and_continues_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = replace(
        _base_runtime_cfg(),
        physics=RuntimePhysicsConfig(beta=0.0),
        species=(RuntimeSpeciesConfig(name="ion"),),
    )
    states = [np.full((1, 1), value) for value in (1.0, 2.0, 3.0)]
    calls: list[tuple[float, dict[str, object]]] = []

    def fake_run(point_cfg, **kwargs):
        index = len(calls)
        calls.append((point_cfg.physics.beta, kwargs))
        return _linear(
            float(kwargs["ky_target"]),
            float(point_cfg.physics.beta + 1.0),
            float(-point_cfg.physics.beta),
            state=states[index],
        )

    patch_runtime(monkeypatch, "run_runtime_linear", fake_run)
    result = run_runtime_parameter_scan(
        cfg,
        [0.01, 0.02, 0.04],
        parameter_name="beta",
        update_config=lambda base, value, _index: replace(
            base, physics=replace(base.physics, beta=value)
        ),
        ky_target=0.25,
        linear_options={"solver": "krylov"},
        continuation=True,
    )

    assert isinstance(result, RuntimeParameterScanResult)
    np.testing.assert_allclose(result.gamma, [1.01, 1.02, 1.04])
    np.testing.assert_allclose(result.omega, [-0.01, -0.02, -0.04])
    assert "initial_state" not in calls[0][1]
    assert calls[1][1]["initial_state"] is states[0]
    assert calls[2][1]["initial_state"] is states[1]


def test_runtime_parameter_scan_rejects_invalid_contracts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = _base_runtime_cfg()

    def identity(base, _value, _index):
        return base

    with pytest.raises(ValueError, match="parameter_name"):
        run_runtime_parameter_scan(
            cfg, [1.0], parameter_name=" ", update_config=identity
        )
    with pytest.raises(ValueError, match="one-dimensional"):
        run_runtime_parameter_scan(
            cfg, [], parameter_name="beta", update_config=identity
        )
    with pytest.raises(TypeError, match="RuntimeConfig"):
        run_runtime_parameter_scan(
            cfg, [1.0], parameter_name="beta", update_config=lambda *_args: object()
        )

    patch_runtime(
        monkeypatch,
        "run_runtime_linear",
        lambda *_args, **_kwargs: _linear(0.3, 0.0, 0.0),
    )
    with pytest.raises(ValueError, match="return state"):
        run_runtime_parameter_scan(
            cfg,
            [1.0, 2.0],
            parameter_name="beta",
            update_config=identity,
            continuation=True,
        )


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_runtime_linear_validates_initial_state_shape_and_preserves_dtype(
    monkeypatch, dtype
) -> None:
    from jax import enable_x64

    cfg = _ion_cfg()
    with pytest.raises(ValueError, match="initial_state shape"):
        run_runtime_linear(
            cfg,
            ky_target=0.3,
            Nl=2,
            Nm=2,
            solver="time",
            steps=1,
            initial_state=np.zeros((1, 2, 2, 1, 1, 1)),
        )
    state = np.full((1, 2, 2, 1, 1, 16), 1.0 + 0.25j, dtype=dtype)

    def check_state(actual, *_args, **_kwargs):
        assert actual.dtype == state.dtype
        np.testing.assert_array_equal(actual, state)
        raise RuntimeError("precision checked before eigensolve")

    patch_runtime(monkeypatch, "dominant_eigenpair", check_state)
    with enable_x64(), pytest.raises(RuntimeError, match="precision checked"):
        run_runtime_linear(
            cfg, ky_target=0.3, Nl=2, Nm=2, solver="krylov", initial_state=state
        )


def test_runtime_trajectory_can_be_refit_without_integration() -> None:
    t = np.linspace(0.01, 2.0, 200)
    z = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    mode = 1.0 + 0.2 * np.cos(z)
    history = np.exp((0.25 - 0.6j) * t)[:, None, None, None] * mode[None, None, None, :]
    result = RuntimeLinearResult(
        ky=0.3,
        gamma=0.0,
        omega=0.0,
        selection=ModeSelection(ky_index=0, kx_index=0, z_index=4),
        t=t,
        z=z,
        field_history=history,
    )

    refit = refit_runtime_linear_trajectory(
        result, mode_method="svd", auto_window=False, tmin=0.4, tmax=1.8
    )
    assert refit.gamma == pytest.approx(0.25, rel=1.0e-6)
    assert abs(refit.omega) == pytest.approx(0.6, rel=1.0e-6)
    assert refit.field_history is history
    assert refit.eigenfunction is not None

    with pytest.raises(ValueError, match="field_history"):
        refit_runtime_linear_trajectory(
            replace(result, field_history=None), mode_method="project"
        )


def test_run_runtime_scan_warm_start_seeds_neighbours_and_restores_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A warm scan walks ky in monotone order but reports the requested order."""

    cfg = _ion_cfg()
    calls: list[dict[str, object]] = []

    def fake_run(_cfg, **kwargs):
        ky = float(kwargs["ky_target"])
        calls.append({"ky": ky, "initial_state": kwargs.get("initial_state")})
        return _linear(ky, ky, -ky, state=np.full((2, 2), ky, dtype=np.complex64))

    patch_runtime(monkeypatch, "run_runtime_linear", fake_run)
    out = run_runtime_scan(
        cfg, ky_values=[0.5, 0.1, 0.3], solver="krylov", warm_start=True
    )

    assert [call["ky"] for call in calls] == [0.1, 0.3, 0.5]
    assert calls[0]["initial_state"] is None
    # Each later point is seeded from its neighbour, rescaled to unit norm.
    for call, source in zip(calls[1:], (0.1, 0.3)):
        seed = np.asarray(call["initial_state"])
        assert seed.shape == (2, 2)
        np.testing.assert_allclose(seed / np.linalg.norm(seed), 0.5 * np.ones((2, 2)))
        assert np.all(np.isclose(seed.real / source, seed.real[0, 0] / source))
    np.testing.assert_allclose(out.ky, [0.5, 0.1, 0.3])
    np.testing.assert_allclose(out.gamma, [0.5, 0.1, 0.3])
    np.testing.assert_allclose(out.omega, [-0.5, -0.1, -0.3])
    assert out.warm_start == {
        "enabled": True,
        "visit_order": [1, 2, 0],
        "warm_points": 2,
        "cold_points": 1,
    }


def test_run_runtime_scan_warm_start_matches_cold_growth_rates() -> None:
    """The correctness gate: warm and cold must report the same physics."""

    base = _base_runtime_cfg()
    cfg = replace(
        base,
        grid=replace(base.grid, Ny=16, Ly=62.8),  # ky = 0.1 n: the scan is on the grid
        species=(RuntimeSpeciesConfig(name="ion", tprim=3.0, fprim=1.0),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
    )
    ky_values = [0.2, 0.3, 0.4]
    shared = dict(Nl=2, Nm=4, solver="krylov")

    cold = run_runtime_scan(cfg, ky_values=ky_values, warm_start=False, **shared)
    warm = run_runtime_scan(cfg, ky_values=ky_values, warm_start=True, **shared)

    assert warm.warm_start["warm_points"] == 2
    np.testing.assert_allclose(warm.ky, ky_values, rtol=2.0e-3)
    assert np.all(cold.gamma > 0.1)  # unstable ITG, not the neutral zonal mode
    np.testing.assert_allclose(warm.gamma, cold.gamma, rtol=2.0e-3, atol=1.0e-6)
    np.testing.assert_allclose(warm.omega, cold.omega, rtol=2.0e-3, atol=1.0e-6)


def test_runtime_parameter_scan_warm_start_declines_a_large_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Opportunistic reuse stops where the parameter stops being a neighbour."""

    cfg = replace(
        _base_runtime_cfg(),
        physics=RuntimePhysicsConfig(beta=0.0),
        species=(RuntimeSpeciesConfig(name="ion"),),
    )
    calls: list[dict[str, object]] = []

    def fake_run(point_cfg, **kwargs):
        calls.append(dict(kwargs))
        return _linear(
            0.3,
            float(point_cfg.physics.beta),
            0.0,
            state=np.full((2,), float(point_cfg.physics.beta) + 1.0),
        )

    patch_runtime(monkeypatch, "run_runtime_linear", fake_run)
    result = run_runtime_parameter_scan(
        cfg,
        [0.01, 0.011, 1.0],
        parameter_name="beta",
        update_config=lambda base, value, _index: replace(
            base, physics=replace(base.physics, beta=value)
        ),
        warm_start=True,
        warm_start_max_step=0.25,
    )

    assert "initial_state" not in calls[0]
    # 0.010 -> 0.011 is a 9% step, so the state carries.
    assert calls[1]["initial_state"] is not None
    # 0.011 -> 1.0 is a 99% step, so it does not.
    assert "initial_state" not in calls[2]
    assert all(call["return_state"] is True for call in calls)
    np.testing.assert_allclose(result.gamma, [0.01, 0.011, 1.0])


def test_multimode_seed_fills_a_ky_selected_grid_and_leaves_the_zonal_mode_alone() -> (
    None
):
    """A linear scan point seeds the one k_y it selected, not nothing at all.

    The dealiased startup loop skips binormal index 0 because on a full grid
    that index is the zonal mode. A linear run selects its k_y first, so its
    grid holds a single *nonzero* binormal entry at index 0; skipping by
    position gave `range(1, 1)`, an all-zero state, and an eigensolver handed a
    null seed. The skip has to test the k_y value. Both halves are pinned here:
    the selected grid seeds, and the full grid still leaves the zonal mode out.
    """

    from gkx.core_grid import select_ky_grid
    from gkx.diagnostics.modes import select_ky_index

    cfg = _base_runtime_cfg()
    grid_full = build_spectral_grid(cfg.grid)

    # Full grid: index 0 is k_y = 0 and stays unseeded.
    assert float(np.asarray(grid_full.ky)[0]) == 0.0
    assert all(ky_i != 0 for _kx_i, ky_i in _dealiased_initial_mode_pairs(grid_full))

    # One selected k_y: index 0 is now a physical mode and must be seeded.
    target = float(np.asarray(grid_full.ky)[1])
    grid = select_ky_grid(grid_full, select_ky_index(np.asarray(grid_full.ky), target))
    assert np.asarray(grid.ky).size == 1
    assert float(np.asarray(grid.ky)[0]) != 0.0
    assert _dealiased_initial_mode_pairs(grid) == [(0, 0)]

    state = np.asarray(
        _build_initial_condition(
            grid,
            build_runtime_geometry(cfg),
            cfg,
            ky_index=0,
            kx_index=0,
            Nl=2,
            Nm=3,
            nspecies=1,
        )
    )
    assert np.max(np.abs(state)) > 0.0


# ---- from test_runtime_chunks.py ----


def _diag(times: list[float]) -> SimulationDiagnostics:
    t = np.asarray(times, dtype=float)
    zeros = np.zeros_like(t)
    ones = np.ones_like(t)
    return SimulationDiagnostics(
        t=t,
        dt_t=np.full_like(t, 0.1),
        dt_mean=np.asarray(0.1),
        gamma_t=zeros,
        omega_t=zeros,
        Wg_t=ones,
        Wphi_t=2.0 * ones,
        Wapar_t=zeros,
        heat_flux_t=zeros,
        particle_flux_t=zeros,
        energy_t=3.0 * ones,
    )


def _chunk(times: list[float], value: float):
    """One integrator chunk: its time axis, diagnostics, state, and fields."""

    return (
        np.asarray(times),
        _diag(times),
        np.asarray([value]),
        FieldState(phi=np.asarray([value + 0.0j])),
    )


def test_adaptive_chunk_time_helper_rejects_empty_or_stalled_chunks() -> None:
    with pytest.raises(RuntimeError, match="chunk 1 produced no time samples"):
        _next_elapsed_time(_diag([]), previous_elapsed=0.0, label="test", chunk_index=1)

    with pytest.raises(RuntimeError, match="chunk 1 moved time backwards"):
        _next_elapsed_time(
            _diag([0.5]), previous_elapsed=1.0, label="test", chunk_index=1
        )
    assert _next_elapsed_time(
        _diag([1.0]), previous_elapsed=1.0, label="test", chunk_index=1
    ) == pytest.approx(1.0)


def test_run_adaptive_runtime_chunk_loop_keeps_exact_terminal_sample_with_stride() -> (
    None
):
    chunks = iter([_chunk([0.4, 0.8], 1.0), _chunk([0.4], 2.0)])
    remaining: list[float] = []

    def integrate_chunk(_show_progress, remaining_time):
        remaining.append(remaining_time)
        return next(chunks)

    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=integrate_chunk,
        t_max=1.2,
        chunk_steps=8,
        label="test",
        diagnostics_stride=2,
    )

    np.testing.assert_allclose(np.asarray(result.diagnostics.t), [0.4, 1.2])
    np.testing.assert_allclose(remaining, [1.2, 0.4])
    np.testing.assert_allclose(np.asarray(result.state), [2.0])
    np.testing.assert_allclose(np.asarray(result.fields.phi), [2.0 + 0.0j])


@pytest.mark.parametrize(
    ("t_end", "t_max", "match"),
    [(0.8, 1.2, "must honor remaining_time"), (0.0, 1.0, "made no time-step progress")],
    ids=["horizon_overshoot", "stalled_time_progress"],
)
def test_run_adaptive_runtime_chunk_loop_rejects_bad_chunk_time(
    t_end: float, t_max: float, match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        run_adaptive_runtime_chunk_loop(
            integrate_chunk=lambda _show_progress, _remaining_time: _chunk(
                [t_end], 1.0 if t_end else 0.0
            ),
            t_max=t_max,
            chunk_steps=8,
            label="test",
        )


def test_run_adaptive_runtime_chunk_loop_retries_a_rejected_only_chunk() -> None:
    # rk4-pi keeps the state on a rejected step: a one-step chunk ends where it began.
    chunks = iter([_chunk([0.0], 1.0), _chunk([1.0], 2.0)])
    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show_progress, _remaining_time: next(chunks),
        t_max=1.0,
        chunk_steps=1,
        label="test",
    )
    np.testing.assert_allclose(np.asarray(result.diagnostics.t), [1.0])
    np.testing.assert_allclose(np.asarray(result.state), [2.0])


def test_run_adaptive_runtime_chunk_loop_counts_rejected_steps_before_striding() -> (
    None
):
    # A rejected rk4-pi step records dt = 0; striding keeps every other sample, so
    # the count has to come from the unstrided chunk.
    def chunk(times, dts, value):
        t, diag, state, fields = _chunk(times, value)
        return t, replace(diag, dt_t=np.asarray(dts)), state, fields

    chunks = iter(
        [
            chunk([0.2, 0.2, 0.4, 0.4], [0.2, 0.0, 0.2, 0.0], 1.0),
            chunk([0.2, 0.2, 0.4], [0.2, 0.0, 0.2], 2.0),
        ]
    )
    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show_progress, _remaining_time: next(chunks),
        t_max=0.8,
        chunk_steps=4,
        label="test",
        diagnostics_stride=2,
    )
    assert int(result.diagnostics.rejected_steps) == 3
    assert len(np.asarray(result.diagnostics.dt_t)) < 7


def _chunk_with_dt(times, dts, value):
    t, diag, state, fields = _chunk(times, value)
    return t, replace(diag, dt_t=np.asarray(dts)), state, fields


@pytest.mark.parametrize(
    ("times", "dts", "rows", "rejected"),
    [
        ([0.99, 0.99], [0.99, 0.0], 2, 1),  # a rejected attempt before the end
        ([np.nextafter(1.0, 0.0)] * 2, [1.0, 0.0], 2, 1),  # the same, one ulp before
        ([1.0, 1.0], [1.0, 0.0], 1, 0),  # an idle row after the end
        ([0.8, 1.0, 1.0], [0.8, 0.2, 0.0], 2, 0),
        ([0.8, 1.0, 1.2], [0.8, 0.2, 0.2], 3, 0),  # a step taken is never cut
    ],
)
def test_chunk_loop_cuts_only_idle_rows(times, dts, rows, rejected) -> None:
    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show, _remaining: _chunk_with_dt(times, dts, 1.0),
        t_max=1.0,
        chunk_steps=len(times),
        label="test",
        stop_condition=lambda *_: {"stop": True},
    )
    assert len(result.diagnostics.t) == rows
    assert result.diagnostics.rejected_steps == rejected


def test_chunk_loop_without_t_max_keeps_every_row_and_ends_on_the_stop() -> None:
    chunks = iter(
        [
            _chunk_with_dt([1.0, 1.0], [1.0, 0.0], 1.0),
            _chunk_with_dt([1.0, 2.0], [1.0, 1.0], 2.0),
        ]
    )
    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show, _remaining: next(chunks),
        t_max=float("inf"),
        progress_t_max=3.0,
        chunk_steps=2,
        label="test",
        stop_condition=lambda t, _q, final: {"stop": final or len(t) >= 4},
    )
    np.testing.assert_allclose(result.diagnostics.t, [1.0, 1.0, 2.0, 3.0])
    assert result.diagnostics.rejected_steps == 1


def _count_only_integrator(monkeypatch, dt) -> list[int]:
    """Replace the integrator by steps of ``dt`` on a float32 clock; list its chunks."""
    from gkx.workflows import nonlinear

    taken: list[int] = []

    def integrate(G, *_args, **kwargs):
        n = kwargs["steps"]
        taken.append(n)
        assert kwargs["time_horizon"] == float("inf")
        clock = np.cumsum(np.full(n, dt, dtype=np.float32), dtype=np.float32)
        diag = replace(_diag(clock), t=clock, dt_t=np.full(n, dt))
        fields = FieldState(phi=np.ones((1, 1, 1), dtype=complex))
        return diag.t, diag, G, fields

    monkeypatch.setattr(
        nonlinear, "integrate_nonlinear_explicit_diagnostics_state", integrate
    )
    return taken


@pytest.mark.parametrize("fixed_dt", [False, True])
def test_a_saturation_stop_ends_a_run_with_a_step_count(monkeypatch, fixed_dt) -> None:
    from gkx.workflows import nonlinear

    taken, finals = _count_only_integrator(monkeypatch, 0.05), []

    def check(t, _q, final):
        finals.append(final)
        return {"saturated": len(t) >= 256}

    monkeypatch.setattr(nonlinear, "_saturation_check", lambda *_a: check)
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=fixed_dt, dt=0.05, dt_max=0.05,
        run_to="saturation", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    out = run_runtime_nonlinear(
        replace(base, time=time), ky_target=0.2, Nl=2, Nm=4, steps=512
    )
    assert taken == [128, 128] and finals == [False, False]
    assert len(out.t) == 256 and out.saturation["saturated"]


@pytest.mark.parametrize("fixed_dt", [False, True])
@pytest.mark.parametrize(
    ("dt", "steps", "chunk"),
    [
        (0.05, 25123, 25122),  # the float32 clock reads steps * dt one step early
        (1.0, 2**20 + 1, 2**20),  # exact clock; one step is within its rounding
    ],
)
def test_a_step_count_is_not_cut_short_by_the_clock(
    monkeypatch, dt, steps, chunk, fixed_dt
) -> None:
    from gkx.workflows import nonlinear

    taken, progress = _count_only_integrator(monkeypatch, dt), []
    loop = nonlinear.run_adaptive_runtime_chunk_loop
    monkeypatch.setattr(
        nonlinear,
        "run_adaptive_runtime_chunk_loop",
        lambda **kw: progress.append(kw["progress_t_max"]) or loop(**kw),
    )
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=fixed_dt, dt=dt, dt_max=dt,
        chunk_steps=chunk, run_to="t_max", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="the run took")
        out = run_runtime_nonlinear(
            replace(base, time=time), ky_target=0.2, Nl=2, Nm=4, steps=steps
        )
    assert taken == [chunk, 1]
    assert len(out.t) == steps
    assert progress == [pytest.approx(steps * dt)]


def _count_rejected(chunks, t_max=0.4):
    chunks = iter(chunks)
    return run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show_progress, _remaining_time: next(chunks),
        t_max=t_max,
        chunk_steps=4,
        label="test",
    ).diagnostics


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        # No rejection: the field is present and 0.
        ([_chunk_with_dt([0.2, 0.4], [0.2, 0.2], 1.0)], 0),
        # A chunk of rejected steps only, then an accepted one: counted, not lost.
        (
            [
                _chunk_with_dt([0.0, 0.0], [0.0, 0.0], 1.0),
                _chunk_with_dt([0.2, 0.4], [0.2, 0.2], 2.0),
            ],
            2,
        ),
        # The count accumulates across chunks.
        (
            [
                _chunk_with_dt([0.2, 0.2], [0.2, 0.0], 1.0),
                _chunk_with_dt([0.2, 0.4], [0.0, 0.2], 2.0),
            ],
            2,
        ),
    ],
)
def test_adaptive_chunk_loop_rejected_count_edge_cases(chunks, expected) -> None:
    diag = _count_rejected(chunks)
    assert int(diag.rejected_steps) == expected
    # A second run (a restart) starts its own count: nothing carries over.
    again = _count_rejected([_chunk_with_dt([0.2, 0.4], [0.2, 0.2], 3.0)])
    assert int(again.rejected_steps) == 0


def _with_status(times, rejected, residual):
    return replace(_diag(times), rejected_steps=rejected, chain_residual=residual)


@pytest.mark.parametrize(
    "transform",
    [
        lambda d: slice_runtime_diagnostics(d, 2),
        lambda d: stride_runtime_diagnostics(d, stride=2),
        lambda d: concat_runtime_diagnostics([d]),
    ],
    ids=["slice", "stride", "concat"],
)
def test_runtime_diagnostics_transforms_keep_the_step_status(transform) -> None:
    out = transform(_with_status([0.1, 0.2, 0.3, 0.4], 3, 2.0e-3))
    assert (int(out.rejected_steps), float(out.chain_residual)) == (3, 2.0e-3)


@pytest.mark.parametrize(
    ("chunks", "expected"),
    [
        # Checkpoint chunks of one run: counts add, the worst residual stands.
        ([(2, 1.0e-9), (3, 2.0e-3)], (5, 2.0e-3)),
        ([(2, 2.0e-3), (3, 1.0e-9)], (5, 2.0e-3)),
        # A history loaded from a file carries neither: only this leg is reported.
        ([(None, None), (3, 2.0e-3)], (3, 2.0e-3)),
        ([(None, None), (None, None)], (None, None)),
        # A residual that is NaN in any chunk is NaN for the run.
        ([(1, float("nan")), (1, 1.0e-9)], (2, float("nan"))),
    ],
)
def test_concatenated_chunks_add_rejected_steps_and_keep_the_worst_residual(
    chunks, expected
) -> None:
    out = concat_runtime_diagnostics(
        [_with_status([0.1 * (i + 1)], *pair) for i, pair in enumerate(chunks)]
    )
    rejected, residual = expected
    assert out.rejected_steps == rejected
    if residual is None:
        assert out.chain_residual is None
    elif np.isnan(residual):
        assert np.isnan(out.chain_residual)
    else:
        assert out.chain_residual == pytest.approx(residual)


def test_a_single_chunk_run_keeps_the_chain_residual_through_the_terminal_slice() -> (
    None
):
    # The only chunk reaches t_max and idles for one row (dt 0), which is cut; the
    # residual measured when the factor was built must survive the slice.
    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _p, _r: (
            np.asarray([0.2, 0.4]),
            replace(
                _with_status([0.2, 0.4, 0.4], None, 2.0e-3),
                dt_t=np.asarray([0.2, 0.2, 0.0]),
            ),
            np.asarray([1.0]),
            FieldState(phi=np.asarray([1.0 + 0.0j])),
        ),
        t_max=0.4,
        chunk_steps=4,
        label="test",
    )
    assert result.diagnostics.t.tolist() == [0.2, 0.4]
    assert float(result.diagnostics.chain_residual) == pytest.approx(2.0e-3)
    assert int(result.diagnostics.rejected_steps) == 0


def test_adaptive_chunk_loop_gives_up_when_every_step_is_rejected() -> None:
    # Every step rejected until the step floor: the loop raises instead of spinning,
    # so no summary (and no count) is written for a run that never advanced.
    with pytest.raises(RuntimeError, match="no time-step progress"):
        run_adaptive_runtime_chunk_loop(
            integrate_chunk=lambda _p, _r: _chunk_with_dt([0.0], [0.0], 1.0),
            t_max=0.4,
            chunk_steps=1,
            label="test",
        )


def test_run_adaptive_runtime_chunk_loop_rejects_nonfinite_diagnostics() -> None:
    bad = replace(_diag([0.5]), Wphi_t=np.asarray([np.nan]))

    with pytest.raises(
        RuntimeError, match=r"non-finite diagnostics in Wphi_t at sample 0"
    ):
        run_adaptive_runtime_chunk_loop(
            integrate_chunk=lambda _show_progress, _remaining_time: (
                np.asarray([0.5]),
                bad,
                np.asarray([0.0]),
                FieldState(phi=np.asarray([0.0 + 0.0j])),
            ),
            t_max=1.0,
            chunk_steps=8,
            label="test",
        )


def test_run_adaptive_runtime_chunk_loop_stops_early_on_stop_condition() -> None:
    chunks = iter(
        [_chunk([0.5, 1.0], 1.0), _chunk([0.5, 1.0], 2.0), _chunk([0.5, 1.0], 3.0)]
    )
    seen: list[int] = []

    def stop_condition(t, heat_flux, final):
        # The check sees the accumulated unstrided traces on the global axis.
        np.testing.assert_allclose(t, 0.5 + 0.5 * np.arange(t.size))
        assert heat_flux.shape == t.shape
        assert not final
        seen.append(int(t.size))
        return {"stop": t.size >= 4, "saturated": t.size >= 4, "mean": 0.0}

    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=lambda _show_progress, _remaining_time: next(chunks),
        t_max=3.0,
        chunk_steps=8,
        label="test",
        stop_condition=stop_condition,
    )

    # Stopped after the second chunk, well before t_max.
    assert seen == [2, 4]
    np.testing.assert_allclose(np.asarray(result.diagnostics.t), [0.5, 1.0, 1.5, 2.0])
    np.testing.assert_allclose(np.asarray(result.state), [2.0])
    assert result.stop_decision is not None
    assert result.stop_decision["saturated"] is True


def _stop_policy_inputs(*, steps: int, diagnostics_on: bool = True):
    cfg = RuntimeConfig()
    ctx = _RunContext(
        geom=None,
        grid=None,
        params=None,
        terms=None,
        G0=None,
        ky_index=0,
        kx_index=0,
        dt=0.05,
        steps=steps,
        adaptive_chunked=False,
    )
    policy = _DiagnosticPolicy(
        diagnostics_on=diagnostics_on,
        sample_stride=1,
        diagnostics_stride=1,
        laguerre_mode="grid",
        fixed_mode_on=False,
        fixed_ky_index=None,
        fixed_kx_index=None,
        external_phi=None,
        resolved_diagnostics=diagnostics_on,
        return_state=False,
        show_progress=False,
    )
    return cfg, ctx, policy


def test_saturation_stop_condition_defaults_on_for_diagnosed_nonlinear_runs() -> None:
    cfg, ctx, policy = _stop_policy_inputs(steps=4000)

    assert cfg.time.run_to == "saturation"
    stop = _saturation_stop_condition(cfg, ctx, policy)
    assert stop is not None
    # The floor follows the default horizon: min(800, 0.95 * t_max) = 95 at t_max = 100
    # (make_saturation_check), so a trace that ends before it is too short.
    time = np.arange(0.0, 0.9 * cfg.time.t_max, 0.5)
    decision = stop(time, np.ones_like(time), False)
    assert decision["status"] == "too_short" and decision["stop"] is False
    # At the cap the verdict is reported with its reason, and the run ends.
    assert stop(time, np.ones_like(time), True)["status"] == "cap_reached:too_short"


@pytest.mark.parametrize(
    "override",
    [
        {"run_to": "t_max"},
        {"run_to": "SATURATION "},  # normalized, still on -- sanity for the parser
    ],
)
def test_saturation_stop_condition_follows_run_to(override: dict) -> None:
    cfg, ctx, policy = _stop_policy_inputs(steps=4000)
    cfg = replace(cfg, time=replace(cfg.time, **override))

    engaged = _saturation_stop_condition(cfg, ctx, policy) is not None
    assert engaged is (override["run_to"].strip().lower() == "saturation")


def test_saturation_stop_condition_rejects_unknown_run_to() -> None:
    cfg, ctx, policy = _stop_policy_inputs(steps=4000)
    cfg = replace(cfg, time=replace(cfg.time, run_to="forever"))

    with pytest.raises(ValueError, match="run_to"):
        _saturation_stop_condition(cfg, ctx, policy)


def test_saturation_stop_condition_off_without_diagnostics_or_enough_steps() -> None:
    # No heat-flux trace to test, so the run keeps the plain t_max horizon.
    cfg, ctx, policy = _stop_policy_inputs(steps=4000, diagnostics_on=False)
    assert _saturation_stop_condition(cfg, ctx, policy) is None

    # Too few steps to ever reach a decision: stay off the chunked route rather
    # than wrap the same integration in a loop that can only run out of steps.
    cfg, ctx, policy = _stop_policy_inputs(steps=255)
    assert _saturation_stop_condition(cfg, ctx, policy) is None
    # Adaptive steps is a chunk estimate, not a cap on accumulated samples.
    ctx = replace(ctx, steps=20, adaptive_chunked=True)
    assert _saturation_stop_condition(cfg, ctx, policy) is not None


# ---- from test_restart_gate.py ----


def _restart_base_cfg() -> RuntimeConfig:
    ion = _ion_species()
    return RuntimeConfig(
        grid=GridConfig(Nx=4, Ny=8, Nz=16, Lx=6.28, Ly=6.28, boundary="periodic"),
        time=TimeConfig(
            t_max=1.0,
            dt=0.02,
            method="rk2",
            fixed_dt=True,
            diagnostics=True,
            sample_stride=1,
            diagnostics_stride=1,
        ),
        geometry=GeometryConfig(
            model="s-alpha", q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778
        ),
        init=InitializationConfig(
            init_field="density", init_amp=1e-8, init_single=False, gaussian_init=False
        ),
        species=(ion,),
        physics=RuntimePhysicsConfig(
            linear=False,
            nonlinear=True,
            adiabatic_electrons=True,
            tau_e=1.0,
            electrostatic=True,
            electromagnetic=False,
            collisions=False,
            hypercollisions=False,
        ),
        normalization=RuntimeNormalizationConfig(
            contract="cyclone", diagnostic_norm="none"
        ),
        terms=RuntimeTermsConfig(nonlinear=1.0, end_damping=0.0, hypercollisions=0.0),
    )


def test_netcdf_restart_roundtrips_zonal_radial_modes(tmp_path: Path) -> None:
    nc = pytest.importorskip("netCDF4")

    state = np.zeros((1, 3, 4, 8, 8, 6), dtype=np.complex64)
    state[0, 0, 0, 0, 1, :] = (1.0 + 0.25j) * np.arange(1, 7, dtype=np.float32)
    state[0, 1, 2, 0, 7, :] = (-0.5 + 0.75j) * np.arange(1, 7, dtype=np.float32)
    gx_state = _restart_to_netcdf_layout(state)

    path = tmp_path / "zonal_restart.nc"
    with nc.Dataset(path, "w") as root:
        root.createDimension("Nspecies", gx_state.shape[0])
        root.createDimension("Nm", gx_state.shape[1])
        root.createDimension("Nl", gx_state.shape[2])
        root.createDimension("Nz", gx_state.shape[3])
        root.createDimension("Nkx", gx_state.shape[4])
        root.createDimension("Nky", gx_state.shape[5])
        root.createDimension("ri", 2)
        root.createVariable(
            "G", "f4", ("Nspecies", "Nm", "Nl", "Nz", "Nkx", "Nky", "ri")
        )[:] = gx_state

    loaded = load_netcdf_restart_state(path, nspecies=1, Nl=3, Nm=4, ny=8, nx=8, nz=6)

    np.testing.assert_array_equal(loaded, state)


@pytest.mark.parametrize("steps", [8, None])
def test_free_energy_budget_columns_close_in_a_nonlinear_run(tmp_path, steps):
    """``[output] free_energy_budget``: fixed-step and adaptive-chunk runs write
    the ``budget_*`` columns. Each row is the budget of the step that ends on
    it; past the first row (the start-up transient, 3e-2 of the terms on the
    adaptive route) the residual is at most 1e-3 of the summed terms here.
    """

    from gkx.diagnostics_contract import FREE_ENERGY_BUDGET_LABELS

    base, _ = load_runtime_from_toml(
        REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml"
    )
    cfg = replace(
        base,
        time=replace(base.time, t_max=0.4, fixed_dt=steps is not None),
        output=replace(base.output, free_energy_budget=True, plots=False),
    )
    kw = dict(ky_target=0.3, Nl=2, Nm=4, dt=0.05, steps=steps, diagnostics_stride=2)
    result, paths = run_runtime_nonlinear_with_artifacts(
        cfg, out=tmp_path / "run", **kw
    )
    table = np.genfromtxt(paths["diagnostics"], delimiter=",", names=True)
    budget = np.stack([table[f"budget_{k}"] for k in FREE_ENERGY_BUDGET_LABELS], 1)
    np.testing.assert_array_equal(
        budget, np.asarray(result.diagnostics.free_energy_budget)
    )
    terms = np.abs(budget[:, 2:-1]).sum(axis=1)
    assert np.all(np.abs(budget[1:, -1]) < 1e-2 * terms[1:])


_RESTART_STEPS = (7, 9)
_RESTART_RUN = dict(
    ky_target=0.2,
    kx_target=0.0,
    Nl=4,
    Nm=6,
    dt=0.02,
    sample_stride=1,
    diagnostics_stride=1,
)


def _restart_full_and_first_leg(cfg: RuntimeConfig):
    """The continuous run and the first leg of the split run."""

    steps1, steps2 = _RESTART_STEPS
    full = run_runtime_nonlinear(
        cfg, steps=steps1 + steps2, return_state=True, **_RESTART_RUN
    )
    part1 = run_runtime_nonlinear(cfg, steps=steps1, return_state=True, **_RESTART_RUN)
    assert part1.state is not None
    assert full.state is not None
    return full, part1


def _restart_second_leg_state(cfg: RuntimeConfig, init_file) -> np.ndarray:
    cfg_restart = replace(
        cfg,
        init=replace(
            cfg.init,
            init_file=str(init_file),
            init_file_scale=1.0,
            init_file_mode="replace",
        ),
    )
    part2 = run_runtime_nonlinear(
        cfg_restart, steps=_RESTART_STEPS[1], return_state=True, **_RESTART_RUN
    )
    assert part2.state is not None
    return np.asarray(part2.state)


def test_restart_gate_nonlinear_matches_continuous(tmp_path: Path) -> None:
    cfg = _restart_base_cfg()
    full, part1 = _restart_full_and_first_leg(cfg)

    restart_path = tmp_path / "restart.bin"
    # A raw restart carries no header, so its size is what tells GKX's own
    # state order from the packed interchange order; ny_full is what keeps a
    # half-spectrum state out of the size the interchange form already owns.
    # Written in the run's own precision: bitwise only if the file is lossless.
    write_netcdf_restart_state(
        restart_path, np.asarray(part1.state), ny_full=int(cfg.grid.Ny)
    )

    np.testing.assert_array_equal(
        _restart_second_leg_state(cfg, restart_path), np.asarray(full.state)
    )


def test_restart_gate_nonlinear_matches_continuous_from_gx_netcdf(
    tmp_path: Path,
) -> None:
    pytest.importorskip("netCDF4")

    cfg = _restart_base_cfg()
    full, part1 = _restart_full_and_first_leg(cfg)
    paths = write_runtime_nonlinear_artifacts(tmp_path / "roundtrip.out.nc", part1, cfg)

    np.testing.assert_array_equal(
        _restart_second_leg_state(cfg, paths["restart"]), np.asarray(full.state)
    )


def test_restart_gate_append_on_restart_preserves_full_history(tmp_path: Path) -> None:
    pytest.importorskip("netCDF4")

    cfg = _restart_base_cfg()
    cfg = replace(
        cfg,
        output=RuntimeOutputConfig(
            path=str(tmp_path / "history.out.nc"),
            restart_if_exists=True,
            append_on_restart=True,
            save_for_restart=True,
            nsave=7,
        ),
    )
    steps1, steps2 = _RESTART_STEPS

    full = run_runtime_nonlinear(
        cfg, steps=steps1 + steps2, return_state=True, **_RESTART_RUN
    )
    out_path = tmp_path / "history.out.nc"

    part1, part1_paths = run_runtime_nonlinear_with_artifacts(
        cfg, out=out_path, steps=steps1, diagnostics=True, **_RESTART_RUN
    )
    assert part1.state is not None
    assert "restart" in part1_paths

    part2, _paths = run_runtime_nonlinear_with_artifacts(
        cfg, out=out_path, steps=steps2, diagnostics=True, **_RESTART_RUN
    )
    assert part2.state is not None
    assert full.state is not None

    np.testing.assert_array_equal(np.asarray(part2.state), np.asarray(full.state))
    loaded = load_nonlinear_netcdf_diagnostics(out_path)
    assert full.diagnostics is not None
    np.testing.assert_allclose(
        np.asarray(loaded.t), np.asarray(full.diagnostics.t), rtol=1.0e-6, atol=1.0e-8
    )
    assert full.diagnostics.turbulent_heating_t is not None
    for name in (
        "Wg_t",
        "Wphi_t",
        "Wapar_t",
        "heat_flux_t",
        "particle_flux_t",
        "turbulent_heating_t",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(loaded, name)),
            np.asarray(getattr(full.diagnostics, name)),
            rtol=1.0e-6,
            atol=1.0e-6,
            err_msg=name,
        )
    assert loaded.resolved is not None
    assert full.diagnostics.resolved is not None
    for name in ("Phi_zonal_line_kxt", "Phi_zonal_mode_kxt"):
        np.testing.assert_allclose(
            np.asarray(getattr(loaded.resolved, name)),
            _condense_kx(np.asarray(getattr(full.diagnostics.resolved, name))),
            rtol=1.0e-6,
            atol=1.0e-8,
            err_msg=name,
        )
    np.testing.assert_allclose(
        np.asarray(loaded.resolved.Phi2_kxkyt),
        # The published block is the dealiased ky >= 0 rows of the *two-sided*
        # axis, so the count comes from Ny however many rows the run stored.
        _condense_kykx(
            np.asarray(full.diagnostics.resolved.Phi2_kxkyt), ny_full=int(cfg.grid.Ny)
        ),
        rtol=1.0e-6,
        atol=1.0e-8,
    )


@pytest.mark.parametrize(("method", "fixed_dt"), [("rk3", True), ("rk4-pi", False)])
def test_resume_with_same_deck_stops_at_absolute_t_max(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], method: str, fixed_dt: bool
) -> None:
    """``t_max`` is the end time of a resumed run, not a further interval.

    A run to t = 5 resumed with the same deck and t_max = 10 ends at t = 10;
    a further call has nothing left to run. Tolerance: half a step, so that
    the round-off of a split fixed-step end time (9.99999999999998 against
    10.000000000000007 uninterrupted) neither adds nor drops a step.
    """

    pytest.importorskip("netCDF4")
    out_path = tmp_path / "resume.out.nc"
    dt = 0.1
    cfg = _restart_base_cfg()
    cfg = replace(
        cfg,
        init=replace(cfg.init, init_single=True),  # the (0, 0) row: dt = 0.1 is stable
        time=replace(
            cfg.time,
            t_max=5.0,
            dt=dt,
            dt_max=dt,
            method=method,
            fixed_dt=fixed_dt,
            run_to="t_max",
        ),
        output=RuntimeOutputConfig(
            path=str(out_path), restart_if_exists=True, append_on_restart=True
        ),
    )
    run = dict(ky_target=0.2, kx_target=0.0, Nl=4, Nm=6, diagnostics=True)

    first, _ = run_runtime_nonlinear_with_artifacts(cfg, out=out_path, **run)
    assert abs(float(np.asarray(first.t)[-1]) - 5.0) <= 0.5 * dt

    cfg = replace(cfg, time=replace(cfg.time, t_max=10.0))
    second, _ = run_runtime_nonlinear_with_artifacts(cfg, out=out_path, **run)
    t_end = float(np.asarray(second.t)[-1])
    assert abs(t_end - 10.0) <= 0.5 * dt, f"resumed run ended at t = {t_end!r}"
    saved = np.asarray(load_nonlinear_netcdf_diagnostics(out_path).t)
    assert abs(float(saved[-1]) - 10.0) <= 0.5 * dt

    capsys.readouterr()
    third, paths = run_runtime_nonlinear_with_artifacts(cfg, out=out_path, **run)
    assert paths == {} and third.diagnostics is None
    assert "nothing to run" in capsys.readouterr().out
    assert np.asarray(load_nonlinear_netcdf_diagnostics(out_path).t).size == saved.size


def test_resumed_saturation_check_keeps_the_absolute_horizon() -> None:
    """A run resumed at t = 900 with t_max = 1000 keeps the floor and window of
    the uninterrupted run (shortest window 250), so a flat 100-long tail is not
    called saturated; checked against the remaining interval it would be."""

    from gkx.workflows.nonlinear import _saturation_check

    base = _base_runtime_cfg()
    full = replace(base, time=replace(base.time, t_max=1000.0, run_to="saturation"))
    left = replace(full, time=replace(full.time, t_max=100.0))  # as the runner resumes
    t = np.linspace(0.0, 100.0, 401)
    q = np.random.default_rng(0).lognormal(0.0, 0.1, t.size)

    resumed = _saturation_check(left, (900.0, 1000.0))(t, q, True)
    uninterrupted = _saturation_check(full)(t + 900.0, q, True)
    assert not resumed["saturated"]
    assert resumed["status"] == uninterrupted["status"]
    assert _saturation_check(left)(t, q, True)["saturated"]


def _linked_intake_cfg(boundary: str) -> RuntimeConfig:
    """A small linked (or periodic) deck whose chains leave kx rows uncovered."""

    return replace(
        _base_runtime_cfg(),
        grid=GridConfig(
            Nx=8,
            Ny=8,
            Nz=8,
            Lx=6.28,
            Ly=6.28,
            boundary=boundary,
            jtwist=1 if boundary == "linked" else None,
        ),
    )


def _intake_context(cfg: RuntimeConfig, initial_state):
    from gkx.workflows.linear import _prepare_linear_runtime_context

    return _prepare_linear_runtime_context(
        cfg,
        ky_target=float(np.asarray(build_spectral_grid(cfg.grid).ky)[1]),
        n_laguerre=2,
        n_hermite=3,
        solver="explicit_time",
        fit_signal="phi",
        return_state=True,
        initial_state=initial_state,
        status_callback=None,
    )


def _broadband_state(ctx, nspecies: int = 1, Nl: int = 2, Nm: int = 3) -> np.ndarray:
    rng = np.random.default_rng(1919)
    shape = (
        nspecies,
        Nl,
        Nm,
        int(np.asarray(ctx.grid.ky).size),
        int(np.asarray(ctx.grid.kx).size),
        int(np.asarray(ctx.grid.z).size),
    )
    return (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)


def test_supplied_initial_state_loses_its_off_chain_rows_on_a_linked_deck() -> None:
    """A user state's rows outside the linked chains are zeroed once, at intake.

    They are neutral there -- no growth-rate fit reads them -- but every
    free-energy and spectrum sum would, and on a nonlinear grid the bracket
    aliases them back onto the chain rows.
    """

    cfg = _linked_intake_cfg("linked")
    base = _intake_context(cfg, None)
    cover = np.asarray(
        linked_chain_cover_mask(base.grid, base.geom, base.params), dtype=bool
    )
    assert not cover.all(), "this deck must leave some rows outside the chains"

    supplied = _broadband_state(base)
    off = np.broadcast_to(~cover[:, :, None], supplied.shape)
    assert np.max(np.abs(supplied[off])) > 0.0

    state = np.asarray(_intake_context(cfg, supplied).initial_state)

    assert np.max(np.abs(state[off])) == 0.0
    np.testing.assert_array_equal(state[~off], supplied[~off])


def test_runtime_initial_condition_has_no_off_chain_rows_to_mask() -> None:
    """Intake-only is complete: nothing the runtime seeds is outside the chains."""

    cfg = _linked_intake_cfg("linked")
    ctx = _intake_context(cfg, None)
    cover = np.asarray(
        linked_chain_cover_mask(ctx.grid, ctx.geom, ctx.params), dtype=bool
    )
    seeded = np.asarray(ctx.initial_state)
    off = np.broadcast_to(~cover[:, :, None], seeded.shape)
    assert np.max(np.abs(seeded)) > 0.0
    assert np.max(np.abs(seeded[off])) == 0.0


def test_supplied_initial_state_is_untouched_on_a_periodic_deck() -> None:
    cfg = _linked_intake_cfg("periodic")
    base = _intake_context(cfg, None)
    assert linked_chain_cover_mask(base.grid, base.geom, base.params) is None

    supplied = _broadband_state(base)
    state = np.asarray(_intake_context(cfg, supplied).initial_state)

    np.testing.assert_array_equal(state, supplied)


def _restart_round_trip(tmp_path, cfg, grid, geom, seed: int):
    """Write a random state as a restart file and read it back as the seed."""

    rng = np.random.default_rng(seed)
    shape = (
        1,
        2,
        3,
        int(np.asarray(grid.ky).size),
        int(np.asarray(grid.kx).size),
        int(np.asarray(grid.z).size),
    )
    written = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
        np.complex64
    )
    path = tmp_path / "state.restart.bin"
    # The writer widens a half-spectrum state before it writes, so what
    # lands on disk is the two-sided form whose size the reader can read
    # unambiguously; a round trip through it has to come back bitwise on
    # either axis. The random state below is not Hermitian, and it does
    # not need to be: the widening and the narrowing are inverse on the
    # rows that are stored.
    write_netcdf_restart_state(path, written, ny_full=source_ny_full(grid))
    cfg_restart = replace(
        cfg, init=replace(cfg.init, init_file=str(path), init_file_mode="replace")
    )
    read_back = np.asarray(
        _build_initial_condition(
            grid, geom, cfg_restart, ky_index=1, kx_index=0, Nl=2, Nm=3, nspecies=1
        )
    )
    return written, read_back


def test_restart_round_trip_drops_off_chain_rows_and_keeps_the_rest(tmp_path) -> None:
    cfg = _linked_intake_cfg("linked")
    grid = build_spectral_grid(cfg.grid)
    geom = build_runtime_geometry(cfg)
    params = build_runtime_linear_params(cfg, Nm=3, geom=geom)
    cover = np.asarray(linked_chain_cover_mask(grid, geom, params), dtype=bool)

    written, read_back = _restart_round_trip(tmp_path, cfg, grid, geom, 2020)
    off = np.broadcast_to(~cover[:, :, None], written.shape)
    assert np.max(np.abs(written[off])) > 0.0

    assert read_back.shape == written.shape
    assert np.max(np.abs(read_back[off])) == 0.0
    np.testing.assert_array_equal(read_back[~off], written[~off])


def test_restart_round_trip_is_bitwise_on_a_periodic_deck(tmp_path) -> None:
    cfg = _linked_intake_cfg("periodic")
    grid = build_spectral_grid(cfg.grid)
    geom = build_runtime_geometry(cfg)

    written, read_back = _restart_round_trip(tmp_path, cfg, grid, geom, 2021)

    np.testing.assert_array_equal(read_back, written)


def test_runtime_state_dtype_follows_the_x64_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seed's width is the working precision, in both directions."""

    monkeypatch.setattr(startup, "_x64_enabled", lambda: False)
    assert startup.runtime_state_dtype() == np.dtype(np.complex64)
    monkeypatch.setattr(startup, "_x64_enabled", lambda: True)
    assert startup.runtime_state_dtype() == np.dtype(np.complex128)


def test_runtime_seed_is_built_in_the_working_precision() -> None:
    """``JAX_ENABLE_X64`` must reach the state the runtime actually evolves.

    The seed is assembled in ``complex64`` -- it is an arbitrary 1e-10
    perturbation, so its own rounding is immaterial -- and ``jnp.asarray`` does
    not promote, so before this widening a float64 run stayed in ``complex64``
    end to end: the Krylov basis, the eigenvector, and therefore the
    certification gate, which ``certifiable_residual_tolerance`` floors at
    ``1e3 * eps(dtype)`` and so applied 1.19e-4 where the run had asked for
    1e-9. The shipped Cyclone deck's own header tells the reader to run it under
    ``JAX_ENABLE_X64`` for parity reproduction, and that instruction had no
    effect on the returned pair's gate.

    Measured on that deck at its own resolution (Nl=16, Nm=48, ky=0.3): the
    eigenvalue does not move -- float32 returns gamma=0.09309106,
    omega=0.28203276 against the float64-certified 0.0930912, 0.2820327, which
    agree to seven significant figures -- but the residual the run may report as
    certified does, from 5.55e-6 against a 1.19e-4 gate to 4.0e-15 against 1e-9.

    The assertion is written against ``runtime_state_dtype`` rather than a
    literal so that it holds in both CI precision lanes and still fails on the
    unwidened source, where the seed is ``complex64`` in the float64 lane.
    """

    cfg = _base_runtime_cfg()
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    g0 = _build_initial_condition(
        grid, geom, cfg, ky_index=0, kx_index=0, Nl=3, Nm=4, nspecies=1
    )
    assert np.asarray(g0).dtype == startup.runtime_state_dtype()


@pytest.mark.parametrize(
    ("solver", "fixed_dt", "expect_warning"),
    [
        ("time", True, True),
        ("explicit_time", True, True),
        ("explicit_time", False, False),
    ],
)
def test_over_cfl_fixed_step_is_refused_on_every_linear_path(
    solver: str, fixed_dt: bool, expect_warning: bool
) -> None:
    """The fixed-step CFL hint must not skip ``explicit_time``.

    ``explicit_time`` is the one linear path that advances a fixed step
    explicitly, and it was the only one excluded from the hint, so it overflowed
    with nothing said. Measured on the shipped Cyclone deck at
    ``(Nz,Nl,Nm)=(96,4,8)`` with the ``TimeConfig`` defaults (rk2, dt=0.1,
    ``fixed_dt=True``): ``solver="time"`` warned that dt=0.1 exceeds the
    CFL-stable 0.01281 and then raised ``FloatingPointError``;
    ``solver="explicit_time"`` raised the same error with no warning.

    The third case pins the other side: with ``fixed_dt=False`` the adaptive
    controller chooses its own step, so ``dt`` is only an initial guess and
    warning about it would be a false positive. On that deck and dt the
    adaptive run converges (rk2 gamma 0.10126899, rk4 0.10125984, against the
    certified 0.10128645).
    """

    cfg = replace(
        _base_runtime_cfg(),
        time=TimeConfig(
            t_max=0.02, dt=5.0, method="rk2", sample_stride=1, fixed_dt=fixed_dt
        ),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if expect_warning:
            # dt = 5 is far past 1.5x the bound: refused before any step, naming the stable dt.
            with pytest.raises(ValueError, match="CFL-stable step 0.1094"):
                run_runtime_linear(cfg, Nl=2, Nm=4, solver=solver)
        else:
            try:
                run_runtime_linear(cfg, Nl=2, Nm=4, solver=solver)
            except Exception:  # noqa: BLE001 - an over-CFL step may also overflow
                pass
    assert not [w for w in caught if "exceeds the estimated" in str(w.message)]


def test_zero_species_nu_admits_declared_custom_collisions() -> None:
    """#324: zero built-in rates must not silently drop a custom operator."""
    from types import SimpleNamespace as NS

    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import LinearParams, LinearTerms
    from gkx.operators.linear.rhs import linear_rhs_cached

    world = CycloneBaseCase(grid=GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    grid = build_spectral_grid(world.grid)
    geom = SAlphaGeometry.from_config(world.geometry)
    params = LinearParams()
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)
    G = jnp.ones((1, 2, grid.ky.size, 2, 4), dtype=jnp.complex64)

    class Custom:
        def apply(self, context):
            return -3 * context.distribution

    def rhs(terms):
        return np.asarray(
            linear_rhs_cached(
                G, cache, params, terms=terms, collision_operator=Custom()
            )[0]
        )

    def cfg(on):
        physics = NS(electromagnetic=False, collisions=on, hypercollisions=False)
        time = NS(collision_operator="landau")
        return NS(
            physics=physics, species=(NS(nu=0.0),), terms=LinearTerms(), time=time
        )

    builtin = build_runtime_linear_terms(cfg(True))
    custom = build_runtime_linear_terms(cfg(True), custom_collisions=True)
    disabled = build_runtime_linear_terms(cfg(False), custom_collisions=True)
    assert builtin.collisions == 0.0 and disabled.collisions == 0.0
    assert custom.collisions == 1.0
    np.testing.assert_array_equal(rhs(disabled), rhs(builtin))
    np.testing.assert_allclose(
        rhs(custom) - rhs(builtin), -3 * np.asarray(G), rtol=1e-6
    )


def test_runtime_linear_kinetic_electron_time_route_step_limits() -> None:
    # No dt: the time route used dt = 0.1, far over the electron CFL (~700), and
    # overflowed; it takes the CFL-stable step. nperiod 1: the deck's 2 is unsettled by t=12.
    cfg, _ = load_runtime_from_toml(
        REPO_ROOT / "examples/05_kinetic_electrons/case.toml"
    )
    cfg = uniform_moments(cfg)
    cfg = replace(
        cfg,
        time=TimeConfig(t_max=12.0, sample_stride=10, damp_ends_rate=0.1),
        physics=replace(cfg.physics, linear=True, nonlinear=False),
        # One poloidal turn: the deck's two (#478) leave a slow mode within 20% of the
        # dominant one, which the 6 <= t <= 12 window has not yet shed (gamma 0.161
        # against the eigenvalue 0.202; the dt does not matter, 0.001 gives the same).
        grid=replace(cfg.grid, Nx=1, Ny=22, Nz=16, nperiod=1),
    )
    kw = dict(ky_target=0.3, Nl=2, Nm=4, auto_window=False, tmin=6.0, tmax=12.0)
    time = run_runtime_linear(cfg, solver="time", **kw)
    krylov = run_runtime_linear(cfg, solver="krylov", **kw)
    assert np.isfinite(time.gamma)
    assert time.gamma == pytest.approx(krylov.gamma, rel=0.08)
    # Backward Euler is A-stable: dt = 0.026, 20x the measured streaming step 1.3e-3,
    # is refused for rk2. The raw fit is off by the shift 1/(1 - dt lambda) (+0.3%,
    # +1.6%); inverting it, lambda = (1 - exp(-dt lambda_fit))/dt, leaves 0.12%, 0.16%.
    big = replace(cfg.time, dt=0.026, fixed_dt=True, sample_stride=1)
    with pytest.raises(ValueError, match="CFL-stable step 0.001757"):
        run_runtime_linear(replace(cfg, time=replace(big, method="rk2")), **kw)
    implicit = run_runtime_linear(
        replace(cfg, time=replace(big, method="implicit")), **kw
    )
    # Without dt, implicit doubles the CFL step while GMRES converges, then
    # halves it while the mapped rate moves by more than 0.15% at dt / 2.
    auto = run_runtime_linear(
        replace(cfg, time=replace(cfg.time, method="implicit")), **kw
    )
    assert auto.implicit_dt > 10 * 1.3e-3
    for run in (implicit, auto):
        assert run.gamma == pytest.approx(time.gamma, rel=3e-3)
        assert run.omega == pytest.approx(time.omega, rel=3e-3)
    # imex-ars3 without dt: streaming, fields and the electron mirror implicit,
    # the step set by the drifts (here the 0.1 cap, 27x rk4's); the same rate.
    chain = replace(cfg, time=replace(cfg.time, method="imex-ars3"))
    imex = run_runtime_linear(chain, solver="time", **kw)
    assert imex.gamma == pytest.approx(time.gamma, rel=1e-3)
    assert imex.omega == pytest.approx(time.omega, rel=1e-3)
    assert float(np.diff(imex.t)[0]) > 2 * float(
        np.diff(time.t)[0]
    )  # every step vs every 10th


def test_implicit_step_search_reuses_one_trace_for_trials_and_rate_fits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gkx.solvers.linear import implicit
    from gkx.workflows import linear

    ctx = SimpleNamespace(
        initial_state=None,
        grid=None,
        geom=None,
        params=LinearParams(),
        n_laguerre=1,
        n_hermite=1,
        terms=None,
        selection=SimpleNamespace(ky_index=0, kx_index=0, z_index=0),
    )
    traces = []

    def integrate(_state, _cache, _params, dt, steps, **options):
        assert isinstance(dt, jax.core.Tracer)
        traces.append(steps)
        rate_probe = options.get("rate_probe")
        active_steps = steps if rate_probe is None else rate_probe[0]
        # The mapped rate changes at dt=1/2 and is constant on either side.
        gamma = jnp.where(dt >= 0.5, 0.1, 0.05)
        index = jnp.arange(1, steps + 1)
        amplitude = jnp.where(
            index <= active_steps, jnp.exp(-index * jnp.log1p(-dt * gamma)), 0.0
        )
        samples = jnp.stack((amplitude, jnp.zeros_like(amplitude)), axis=-1)
        if options.get("return_solve_stats"):
            stats = ImplicitSolveStats(
                jnp.asarray(0.0),
                jnp.where(dt >= 1.0, 101, 100),
                jnp.asarray(active_steps),
                jnp.asarray(0),
            )
            return None, samples, stats
        return None, samples

    monkeypatch.setattr(linear, "build_linear_cache", lambda *_args: object())
    monkeypatch.setattr(implicit, "_integrate_linear_implicit_cached", integrate)
    tcfg = TimeConfig(t_max=2.0, method="implicit")

    # The iteration limit rejects 1, then the rate comparison rejects 1/2.
    assert linear._implicit_probe_dt(ctx, tcfg, dt_cfl=0.125, dt_cap=1.0) == 0.25
    assert traces == [16]


def test_implicit_runs_sample_at_most_every_second_step() -> None:
    """Two steps a sample keep the backward-Euler phase branch unique; a stride of
    10 becomes 2 with t_max rounded up to whole samples, other methods keep it."""

    from gkx.workflows.linear import _implicit_sampling

    deck = TimeConfig(t_max=1.1, dt=0.1, sample_stride=10, method="implicit")
    dense = _implicit_sampling(deck)
    assert dense.sample_stride == 2 and dense.t_max == pytest.approx(1.2)
    assert _implicit_sampling(replace(deck, sample_stride=2)).t_max == 1.1
    assert _implicit_sampling(replace(deck, method="rk4")).sample_stride == 10


def test_implicit_cyclone_rate_is_the_inverted_fit_in_runs_scans_and_files(
    tmp_path: Path,
) -> None:
    """Cyclone ITG at 40x its explicit step: backward Euler shifts the fit by
    1/(1 - dt lambda) (gamma -12%, numerics.rst); the reported rate is the
    inverted fit, within 0.3% of rk4, and the raw fit stays in the outputs. A
    scan without dt probes one step and inverts each point; at a fixed dt the
    combined-ky scan reports what the per-ky scan does."""

    from gkx.artifacts.io import write_runtime_linear_scan_artifacts
    from gkx.workflows.runtime.orchestration_scan import run_runtime_scan

    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=8), time=TimeConfig(t_max=48.0))
    kw = dict(Nl=4, Nm=8, solver="time", auto_window=False, tmin=24.0, tmax=48.0)
    ref = run_runtime_linear(cfg, ky_target=0.3, **kw)  # rk4, CFL controller
    big = TimeConfig(t_max=48.0, dt=0.4, method="implicit")
    run = run_runtime_linear(replace(cfg, time=big), ky_target=0.3, **kw)
    assert run.implicit_dt == 0.4
    assert run.gamma_uncorrected == pytest.approx(0.88 * ref.gamma, rel=0.03)
    assert run.gamma == pytest.approx(ref.gamma, rel=3e-3)
    assert run.omega == pytest.approx(ref.omega, rel=3e-3)
    assert run.summary()["gamma_uncorrected"] == run.gamma_uncorrected
    auto = replace(cfg, time=TimeConfig(t_max=48.0, method="implicit"))
    scan = run_runtime_scan(auto, [0.2, 0.3], **kw)
    assert scan.implicit_dt > 0.05
    assert scan.gamma[1] == pytest.approx(ref.gamma, rel=3e-3)
    assert np.all(scan.gamma_uncorrected < scan.gamma)
    paths = write_runtime_linear_scan_artifacts(tmp_path / "scan", scan)
    header = Path(paths["scan"]).read_text().splitlines()[0]
    assert header == "ky,gamma,omega,gamma_uncorrected,omega_uncorrected,fit_settled"
    assert scan.to_dataset()["data_vars"]["fit_settled"][0] == "ky"
    # One GMRES over both ky against one per ky: equal to the solve tolerance.
    per = run_runtime_scan(replace(cfg, time=big), [0.2, 0.3], **kw)
    both = run_runtime_scan(replace(cfg, time=big), [0.2, 0.3], batch_ky=True, **kw)
    for name in ("gamma", "omega", "gamma_uncorrected", "omega_uncorrected"):
        np.testing.assert_allclose(getattr(both, name), getattr(per, name), rtol=1e-6)
    assert both.fit_settled == per.fit_settled


def test_implicit_auto_falls_back_to_krylov_and_probes_the_run_operator() -> None:
    """Diagonal GMRES fails at dt 8 on Cyclone, about 1000x the explicit step,
    so solver = "time" refuses and solver = "auto" returns the Krylov eigenpair,
    in a single run and in a combined-ky scan.
    The probe's params_for_collision_operator is the identity on the runtime
    params for every built-in operator (the Sugama model and the zero rates of
    "none" are set at startup), so the probe and the run share one operator."""

    from jax.tree_util import tree_leaves, tree_structure

    from gkx.operators.linear.params import params_for_collision_operator
    from gkx.solvers.linear.implicit import ImplicitSolveError

    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    big = TimeConfig(
        t_max=48.0, dt=8.0, method="implicit", implicit_preconditioner="diagonal"
    )
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=8), time=big)
    kw = dict(Nl=4, Nm=8, ky_target=0.3)
    with pytest.raises(ImplicitSolveError, match="did not converge"):
        run_runtime_linear(cfg, solver="time", **kw)
    auto = run_runtime_linear(cfg, solver="auto", **kw)
    eig = run_runtime_linear(cfg, solver="krylov", **kw)
    assert auto.eigen_status is not None and auto.implicit_dt is None
    assert (auto.gamma, auto.omega) == pytest.approx((eig.gamma, eig.omega), rel=1e-9)
    # The combined-ky scan solves every ky in one GMRES: refused, or under "auto"
    # scanned ky by ky, each falling back to Krylov.
    scan_kw = dict(Nl=4, Nm=8, batch_ky=True)
    with pytest.raises(ImplicitSolveError, match="combined-ky"):
        run_runtime_scan(cfg, [0.3], solver="time", **scan_kw)
    scan = run_runtime_scan(cfg, [0.3], solver="auto", **scan_kw)
    assert scan.gamma[0] == pytest.approx(eig.gamma, rel=1e-9)
    cfg = replace(cfg, species=[replace(sp, nu=0.01) for sp in cfg.species])
    for op in ("none", "sugama", "improved_sugama", "landau"):
        deck = replace(cfg, time=replace(big, collision_operator=op))
        params = build_runtime_linear_params(deck, Nm=8)
        probe = params_for_collision_operator(params, op)
        assert tree_structure(probe) == tree_structure(params)
        for a, b in zip(tree_leaves(probe), tree_leaves(params)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_combined_ky_scan_refuses_a_fixed_dt_over_the_cfl_step() -> None:
    """rk4 at dt 1 on Cyclone is far over the explicit CFL estimate: the per-ky
    scan refuses it at startup, and the combined-ky scan now does too."""

    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    time = TimeConfig(t_max=2.0, dt=1.0, method="rk4")
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=8), time=time)
    for batch_ky in (False, True):
        with pytest.raises(ValueError, match="CFL-stable step"):
            run_runtime_scan(cfg, [0.3], Nl=2, Nm=4, solver="time", batch_ky=batch_ky)


def test_combined_ky_scan_passes_the_deck_implicit_options(monkeypatch) -> None:
    """[time] implicit_restart and implicit_preconditioner reach the combined-ky
    integrator, as they reach the single-run one (TimeConfig carries no other
    implicit option)."""

    import gkx.workflows.runtime.orchestration_scan as scan_mod

    seen: dict = {}

    def capture(*args, **kwargs):
        seen.update(kwargs)
        raise LookupError("captured")

    monkeypatch.setattr(scan_mod, "integrate_linear_diagnostics", capture)
    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    time = TimeConfig(t_max=1.0, dt=0.5, method="implicit", implicit_restart=7)
    time = replace(time, implicit_preconditioner="hermite-line")
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=8), time=time)
    with pytest.raises(LookupError, match="captured"):
        run_runtime_scan(cfg, [0.3], Nl=2, Nm=4, solver="time", batch_ky=True)
    assert seen["implicit_restart"] == 7
    assert seen["implicit_preconditioner"] == "hermite-line"


def test_runtime_imex_chunks_share_one_scan_and_end_past_t_max() -> None:
    # A chunk after the first reused no scan, rebuilt its own factor and then
    # failed on the retuned one (UnexpectedTracerError) from the third chunk on.
    cfg, _ = load_runtime_from_toml(
        REPO_ROOT / "examples/05_kinetic_electrons/case.toml"
    )
    cfg = uniform_moments(cfg)
    cfg = replace(cfg, grid=replace(cfg.grid, Nx=4, Ny=4, Nz=8))
    # The weak layer the deck used to pin: the default rate makes the factor too
    # ill-conditioned for the 1e-3 chunk comparison below.
    cfg = replace(cfg, time=replace(cfg.time, damp_ends_rate=0.1))

    def run(t_max: float, chunk_steps: int):
        time = replace(cfg.time, t_max=t_max, dt_max=0.1, chunk_steps=chunk_steps)
        return run_runtime_nonlinear(
            replace(cfg, time=time), Nl=2, Nm=4, return_state=True
        )

    one, two = run(0.6, 6), run(0.6, 3)  # the step stays 0.1: same steps
    # Equal to rounding (2e-12 of the peak in float64; the factor is ill-conditioned).
    peak = float(np.abs(one.state).max())
    np.testing.assert_allclose(two.state, one.state, rtol=0, atol=1e-3 * peak)
    # The step grows 0.1 -> 0.14 -> 0.22 between chunks; the last chunk ends on
    # its first whole step at or past t_max, as every adaptive run does.
    adaptive = replace(cfg.time, t_max=2.0, chunk_steps=4)
    short = run_runtime_nonlinear(
        replace(cfg, time=adaptive), Nl=2, Nm=4, return_state=True
    )
    last = float(short.t[-1])
    assert last >= 2.0 - 1e-12 > last - float(short.diagnostics.dt_t[-1])
    assert np.isfinite(short.state).all()
    # The factor's build residual and the rejected count reach the chunked summary.
    assert short.summary()["status"] == "ok"
    # complex64 leaves cond * eps of a factor that is ill-conditioned here: 8e-4
    # (macOS CPU) and 3e-4 (A100) measured; float64 stays at its own gate.
    assert short.summary()["chain_factor_residual"] < by_precision(1.0e-6, 5.0e-3)
    assert short.summary()["rejected_steps"] == 0


def test_chunked_nonlinear_run_ends_at_its_step_cap_or_at_t_max(monkeypatch) -> None:
    # A capped adaptive run counts its horizon as steps * dt, but its CFL steps are
    # shorter: the budget ran out first and the next chunk, given no steps, raised
    # "produced no time samples" (the Cyclone deck's stale [run] steps did this
    # from the CLI, which reads it as --steps, at t = 16 of t_max = 400).
    import gkx.workflows.nonlinear as nonlinear
    import gkx.workflows.runtime.chunks as chunks

    deck = REPO_ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml"
    cfg, _ = load_runtime_from_toml(deck)
    time = replace(cfg.time, t_max=1.0, chunk_steps=4, run_to="t_max")
    cfg = replace(cfg, grid=replace(cfg.grid, Nx=8, Ny=8, Nz=8, ntheta=8), time=time)
    capped = run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=6, dt=1.0)
    assert 0.0 < capped.t[-1] < 1.0  # six CFL steps, far short of 6 * dt
    full = run_runtime_nonlinear(cfg, Nl=2, Nm=4)  # ends on the step reaching t_max
    assert 1.0 <= full.t[-1] < 1.0 + full.diagnostics.dt_t[-1]
    # Steps longer than dt (rk4-pi without dt_max): the run ends at steps * dt.
    short = run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=6, dt=1.0e-3)
    assert short.t[-1] == pytest.approx(6.0e-3)
    # One step, rejected: the run ends where it started, as the single scan does.
    assert run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=1, dt=1.0).t[-1] == 0.0

    # A budget spent by a chunk whose steps were all rejected ends the run there.
    shift, calls = chunks._offset_chunk_diagnostics_time, []

    def reject_second_chunk(diag, *, offset):
        calls.append(offset)
        if len(calls) == 2:  # every sample at the chunk's start time, dt 0
            diag = replace(diag, t=0 * diag.t, dt_t=0 * diag.dt_t)
        return shift(diag, offset=offset)

    monkeypatch.setattr(chunks, "_offset_chunk_diagnostics_time", reject_second_chunk)
    stalled = run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=8, dt=1.0)
    assert len(calls) == 2 and stalled.t[-1] == pytest.approx(calls[1])
    monkeypatch.undo()

    # A spent budget is not a saturation verdict; a detector stop before the
    # budget still is. Stand-in detector: saturated once t >= t_sat.
    def detector(t_sat):
        return lambda t, q, final: {"saturated": t[-1] >= t_sat, "stop": t[-1] >= t_sat}

    sat_cfg = replace(cfg, time=replace(time, run_to="saturation"))
    for t_sat, saturated in ((99.0, False), (0.05, True)):
        monkeypatch.setattr(
            nonlinear, "_saturation_stop_condition", lambda *a: detector(t_sat)
        )
        out = run_runtime_nonlinear(sat_cfg, Nl=2, Nm=4, steps=12, dt=1.0)
        assert bool(out.saturation["saturated"]) is saturated
        # the 12-step budget reaches t ~ 0.8; a stop ends the 4-step chunk past t_sat
        assert bool(out.t[-1] < 0.4) is saturated
    # Progress lines show the detector, but a t_max run never reports its verdict.
    monkeypatch.undo()
    monkeypatch.setattr(nonlinear, "_saturation_check", lambda *a: detector(0.0))
    status = type(
        "Status", (), {"__call__": lambda *a: None, "update": lambda *a: None}
    )
    out = run_runtime_nonlinear(
        cfg, Nl=2, Nm=4, steps=12, dt=1.0, status_callback=status()
    )
    assert out.saturation is None and out.t[-1] > 0.1


@pytest.mark.parametrize(
    ("method", "fixed_dt", "dt_max"),
    [
        *((m, True, None) for m in ("rk2", "rk3", "rk4", "sspx3")),
        *((m, True, None) for m in ("lawson-rk3", "lawson-rk4", "imex-ark3")),
        *((m, False, None) for m in ("rk3", "rk4", "rk4-pi", "lawson-rk4-pi")),
        *((m, False, 0.02) for m in ("rk4", "rk4-pi")),
    ],
)
def test_progress_does_not_change_a_run_with_a_step_count(method, fixed_dt, dt_max):
    # Showing progress must change neither the steps taken nor where the run ends.
    cfg, start = _two_mode_case(
        # The implicit factor refuses adiabatic electrons with a zonal kx != 0.
        kinetic_electrons=method == "imex-ark3",
        method=method, fixed_dt=fixed_dt, dt=0.01, dt_max=dt_max,
        t_max=0.2, sample_stride=1, diagnostics_stride=1, run_to="t_max",
    )  # fmt: skip
    quiet = _assert_same_run(cfg, steps=8, initial_state=start)
    linear = run_runtime_nonlinear(
        replace(cfg, terms=replace(cfg.terms, nonlinear=0.0)),
        Nl=2, Nm=4, steps=8, initial_state=start, return_state=True,
    )  # fmt: skip
    assert _sum_mode(linear.state) == 0.0
    assert _sum_mode(quiet.state) > 1e-3
    assert np.abs(quiet.state - start)[..., 1, :, :].max() > 1e-3
    # The documented end: ``steps`` steps or steps * dt_max (dt), whichever is first.
    assert 0.0 < quiet.t[-1] <= 8 * (dt_max or 0.01) * (1 + 1e-6)
    assert len(quiet.t) <= 8


def _assert_equal_runs(quiet, shown, *, exact) -> None:
    """Bit for bit, or to float32 rounding when two loops take the same fixed steps."""
    pairs = [
        (quiet.t, shown.t),
        (quiet.state, shown.state),
        # On its own: a large constant ky = 0 part would hide an error here.
        (quiet.state[..., 1:, :, :], shown.state[..., 1:, :, :]),
        (quiet.diagnostics.heat_flux_t, shown.diagnostics.heat_flux_t),
    ]
    for a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        scale = float(np.abs(a).max())
        if exact:
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-5 * scale)
    # The single scan of a fixed step has no count, the chunk loop reports 0.
    counts = [run.diagnostics.rejected_steps for run in (quiet, shown)]
    assert counts[0] == counts[1] if exact else not any(counts)
    assert quiet.dt_next == shown.dt_next


def _assert_same_run(cfg, **options):
    """Run without and with progress; adaptive runs must agree bit for bit."""
    quiet, shown = (
        run_runtime_nonlinear(
            cfg, Nl=2, Nm=4, return_state=True, show_progress=show, **options
        )
        for show in (False, True)
    )
    # A fixed step runs one scan, or chunks of it when progress is shown.
    one_scan = cfg.time.collision_interval != 1
    _assert_equal_runs(quiet, shown, exact=one_scan or not cfg.time.fixed_dt)
    return quiet


@pytest.mark.parametrize(
    ("dt", "initial_dt", "dt_max", "rows"),
    [
        (0.01, 0.076, None, 2),  # 0.004 left after the first step
        (0.01, 0.079, None, 2),  # 0.001 left, a tenth of dt
        (1.0e-7, 1.0e-7, None, None),  # the whole run is below float32 eps
        (0.01, 0.079, 1000.0, 8),  # the count ends the run, far from 8 * dt_max
    ],
)
def test_adaptive_step_count_returns_time_state_and_next_step_together(
    dt, initial_dt, dt_max, rows
) -> None:
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk4-pi", fixed_dt=False, dt=dt, dt_max=dt_max,
        t_max=50.0, run_to="t_max", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    cfg = replace(base, time=time, init=replace(base.init, init_amp=1.0e-2))
    whole, single = (
        _assert_same_run(
            replace(cfg, time=replace(time, chunk_steps=chunk)),
            steps=8, ky_target=0.2, initial_dt=initial_dt,
        )
        for chunk in (None, 1)
    )  # fmt: skip
    for run in (whole, single):
        # The steps stored are all the steps the state has taken.
        assert run.t[-1] == pytest.approx(float(np.sum(run.diagnostics.dt_t)), rel=1e-5)
        if dt_max is None:
            assert run.t[-1] == pytest.approx(8 * dt, rel=1e-5)
        if rows is not None:
            assert len(run.t) == rows
    # One step per chunk returns the state and controller after every step.
    np.testing.assert_allclose(whole.t, single.t, rtol=1e-5)
    scale = float(np.abs(single.state).max())
    np.testing.assert_allclose(whole.state, single.state, rtol=0, atol=1e-5 * scale)
    assert whole.dt_next == pytest.approx(single.dt_next, rel=1e-3)


@pytest.mark.parametrize("stride", [3, 50])
@pytest.mark.parametrize(("method", "fixed_dt"), [("rk3", True), ("rk4", False)])
def test_progress_does_not_change_the_stored_rows(method, fixed_dt, stride) -> None:
    # 130 steps cross the 128-step chunk edge and are no multiple of either stride.
    cfg, start = _two_mode_case(
        method=method, fixed_dt=fixed_dt, dt=0.01, dt_max=None,
        sample_stride=stride, diagnostics_stride=1, run_to="t_max",
    )  # fmt: skip
    out = _assert_same_run(cfg, steps=130, initial_state=start)
    assert _sum_mode(out.state) > 1e-2
    # The prepared run is one uninterrupted scan with its own row selection.
    t, diag, state, _ = prepare(cfg, Nl=2, Nm=4, steps=130).run(
        jnp.asarray(start, dtype=out.state.dtype)
    )
    np.testing.assert_allclose(out.t, t, rtol=1e-5)
    assert out.t[-1] == pytest.approx(1.3, rel=1e-5)
    np.testing.assert_allclose(out.diagnostics.Wg_t, diag.Wg_t, rtol=1e-4)
    np.testing.assert_allclose(out.diagnostics.Wphi_t, diag.Wphi_t, rtol=1e-4)
    scale = float(np.abs(state).max())
    np.testing.assert_allclose(out.state, state, rtol=0, atol=1e-5 * scale)


def test_progress_does_not_change_the_steps_inferred_from_t_max() -> None:
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=True, dt=0.1, dt_max=None, t_max=0.34,
        run_to="t_max", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    # Fixed steps come in whole dt: 0.34 / 0.1 rounds to 3.
    out = _assert_same_run(replace(base, time=time))
    np.testing.assert_allclose(out.t, [0.1, 0.2, 0.3], rtol=1e-5)


def test_progress_does_not_change_a_step_count_that_replaces_t_max() -> None:
    base = _nonlinear_ion_cfg()
    time = replace(base.time, method="rk4-pi", fixed_dt=False, dt=0.01, dt_max=None)
    ends = [
        _assert_same_run(
            replace(base, time=replace(time, t_max=t_max, run_to="t_max")), steps=8
        ).t[-1]
        for t_max in (0.02, 50.0)
    ]
    assert ends[0] == ends[1] == pytest.approx(0.08)


@pytest.mark.parametrize("steps", [1, 12])
def test_progress_does_not_change_a_run_with_rejected_steps(steps) -> None:
    deck = REPO_ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml"
    cfg, _ = load_runtime_from_toml(deck)
    time = replace(cfg.time, t_max=1.0, run_to="t_max")
    grid = replace(cfg.grid, Nx=8, Ny=8, Nz=8, ntheta=8)
    out = _assert_same_run(replace(cfg, grid=grid, time=time), steps=steps, dt=1.0)
    assert out.diagnostics.rejected_steps >= 1  # a rejected step counts as a step
    assert bool(out.t[-1] == 0.0) == (steps == 1)


@pytest.mark.parametrize("show", [False, True])
def test_progress_does_not_change_the_refusal_of_adaptive_imex_steps(show) -> None:
    base = _nonlinear_ion_cfg()
    time = replace(base.time, method="imex-ark3", fixed_dt=False, run_to="t_max")
    with pytest.raises(ValueError, match="set fixed_dt = true"):
        run_runtime_nonlinear(
            replace(base, time=time), Nl=2, Nm=4, steps=8, show_progress=show
        )


def test_progress_does_not_change_a_run_with_a_collision_interval() -> None:
    # Needs the single fixed-step scan, also when progress is shown.
    two_mode, start = _two_mode_case()
    cfg = replace(_collision_interval_cfg(), grid=two_mode.grid)
    out = _assert_same_run(cfg, steps=6, initial_state=start)
    assert len(out.t) == 6 and _sum_mode(out.state) > 1e-3


@pytest.mark.parametrize("show", [False, True])
@pytest.mark.parametrize(
    ("method", "dt_max", "warned"),
    [
        ("rk4-pi", None, 1),
        ("lawson-rk4-pi", None, 1),
        ("rk4-pi", 1000.0, 0),
        ("rk4", None, 0),
    ],
)
def test_a_run_that_ends_before_its_step_count_warns_once(
    method, dt_max, warned, show
) -> None:
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method=method, fixed_dt=False, dt=0.01, dt_max=dt_max,
        t_max=50.0, run_to="t_max", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    cfg = replace(base, time=time)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = run_runtime_nonlinear(
            cfg, ky_target=0.2, Nl=2, Nm=4, steps=8, show_progress=show
        )
    text = [str(w.message) for w in caught if "of steps = 8" in str(w.message)]
    assert len(text) == warned
    if warned:
        assert f"took {len(out.t)} of steps = 8 steps" in text[0]
        assert "steps * dt = 0.08" in text[0] and len(out.t) < 8
    else:
        assert len(out.t) == 8


def test_each_checkpoint_leg_that_ends_early_warns(tmp_path) -> None:
    from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk4-pi", fixed_dt=False, dt=0.01, dt_max=None,
        t_max=50.0, run_to="t_max", nstep_restart=4,
    )  # fmt: skip
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_runtime_nonlinear_with_artifacts(
            replace(base, time=time), out=tmp_path / "run.out.nc",
            ky_target=0.2, Nl=2, Nm=4, steps=8,
        )  # fmt: skip
    assert sum("of steps = 4 steps" in str(w.message) for w in caught) == 2


def test_adaptive_sheared_run_warns_that_steps_is_ignored() -> None:
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=False, dt=0.01, dt_max=0.01, t_max=0.05,
        run_to="t_max",
    )  # fmt: skip
    cfg = replace(base, time=time, physics=replace(base.physics, exb_shear=0.05))
    with pytest.warns(RuntimeWarning, match="steps is ignored with exb_shear"):
        out = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=2, Nm=4, steps=2)
    assert out.t[-1] >= 0.05 * (1 - 1e-6)


def test_progress_does_not_change_a_restarted_leg(tmp_path) -> None:
    netcdf4 = pytest.importorskip("netCDF4")
    from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk4-pi", fixed_dt=False, dt=0.01, dt_max=None,
        t_max=50.0, run_to="t_max", sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    output = replace(base.output, save_for_restart=True, restart_if_exists=True)
    cfg = replace(base, time=time, output=output)
    legs = {}
    out = tmp_path / "short" / "run.out.nc"
    # The first step, about 0.098, ends within a quarter of dt of 8 * dt = 0.1.
    short, _ = run_runtime_nonlinear_with_artifacts(
        replace(cfg, time=replace(time, dt=0.0125)),
        out=out, ky_target=0.2, Nl=2, Nm=4, steps=8, show_progress=True,
    )  # fmt: skip
    assert len(short.t) == 2
    with netcdf4.Dataset(tmp_path / "short" / "run.restart.nc") as root:
        assert float(root["time"][...]) == pytest.approx(0.1)
    two_mode, start = _two_mode_case()
    start.astype(np.complex64).tofile(tmp_path / "start.bin")
    init = replace(base.init, init_file=str(tmp_path / "start.bin"))
    cfg = replace(cfg, grid=two_mode.grid, init=init)
    for show in (False, True):
        out = tmp_path / str(show) / "run.out.nc"
        legs[show] = [
            run_runtime_nonlinear_with_artifacts(
                cfg, out=out, ky_target=0.2, Nl=2, Nm=4, steps=5, show_progress=show
            )[0]
            for _ in range(2)
        ]
    for quiet, shown in zip(legs[False], legs[True], strict=True):
        np.testing.assert_array_equal(quiet.t, shown.t)
        np.testing.assert_array_equal(quiet.state, shown.state)
        assert quiet.dt_next == shown.dt_next
        assert _sum_mode(quiet.state) > 1e-3
    first, second = (float(leg.t[-1]) for leg in legs[False])
    assert first == pytest.approx(0.05)
    # The second leg's count and end start at the restart time.
    assert second == pytest.approx(0.1)


@pytest.mark.parametrize("resume", [False, True])
def test_progress_does_not_change_a_saturation_stop_in_the_second_leg(
    monkeypatch, tmp_path, resume
) -> None:
    """The heat flux grows in the first leg of 512 steps and is flat with noise in
    the second. With t_max = 1000 the shortest window is 250, so the stop comes
    once the second leg holds it, shown or quiet."""

    pytest.importorskip("netCDF4")
    from gkx.workflows import nonlinear
    from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

    dt, leg = 0.75, 512
    noise = np.random.default_rng(0).lognormal(0.0, 0.1, 4 * leg)
    flux = np.where(np.arange(4 * leg) < leg, np.exp(0.01 * np.arange(4 * leg)), noise)
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=False, dt=dt, dt_max=dt, t_max=1000.0,
        run_to="saturation", saturation_t_min=50.0, chunk_steps=32,
        nstep_restart=None if resume else leg, sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    output = replace(
        base.output, save_for_restart=True, restart_if_exists=True,
        append_on_restart=False,
    )  # fmt: skip
    cfg = replace(base, time=time, output=output)

    def run(show: bool):
        taken = 0

        def integrate(G, *_args, **kwargs):
            nonlocal taken
            n = kwargs["steps"]
            t = dt * np.arange(1, n + 1)
            q = flux[taken : taken + n]
            taken += n
            diag = replace(_diag(t), dt_t=np.full(n, dt), heat_flux_t=q)
            return t, diag, G, FieldState(phi=jnp.zeros(G.shape[-3:], G.dtype))

        monkeypatch.setattr(
            nonlinear, "integrate_nonlinear_explicit_diagnostics_state", integrate
        )
        steps = [leg, 3 * leg] if resume else [4 * leg]
        for count in steps:
            out, _ = run_runtime_nonlinear_with_artifacts(
                cfg, out=tmp_path / str(show) / "run.out.nc", ky_target=0.2,
                Nl=2, Nm=4, steps=count, show_progress=show,
            )  # fmt: skip
        return taken, out

    (quiet_steps, quiet), (shown_steps, shown) = run(False), run(True)
    assert quiet.saturation["saturated"] and shown.saturation == quiet.saturation
    assert leg < quiet_steps < 2 * leg and shown_steps == quiet_steps
    np.testing.assert_array_equal(shown.t, quiet.t)


def test_a_slow_fixed_step_instability_stops_every_route_at_the_same_step(
    monkeypatch, tmp_path
) -> None:
    """Wg grows 1 % per step above the allowed rate and is 100 times too large after
    461 steps: without progress (one scan), with it (chunks of 128), in shorter
    chunks and in checkpoint legs. A restart from a file starts a new sum."""

    pytest.importorskip("netCDF4")
    from gkx.workflows import nonlinear
    from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

    dt, taken = 0.01, 0

    def integrate(G, *_args, **kwargs):
        nonlocal taken
        n = kwargs["steps"]
        wg = np.exp((0.25 * dt + 0.01) * np.arange(taken, taken + n))
        taken += n
        diag = _diag(dt * np.arange(1, n + 1))
        diag = replace(diag, dt_t=np.full(n, dt), Wg_t=wg)
        return diag.t, diag, G, FieldState(phi=jnp.zeros(G.shape[-3:], G.dtype))

    monkeypatch.setattr(
        nonlinear, "integrate_nonlinear_explicit_diagnostics_state", integrate
    )
    monkeypatch.setattr(nonlinear, "_report_nonlinear_cfl_margin", lambda *a, **k: 1.0)
    base = _nonlinear_ion_cfg()
    time = replace(
        base.time, method="rk3", fixed_dt=True, dt=dt, run_to="t_max",
        sample_stride=1, diagnostics_stride=1,
    )  # fmt: skip
    output = replace(
        base.output, save_for_restart=True, restart_if_exists=True,
        append_on_restart=False,
    )  # fmt: skip

    def run(name, steps=1024, show=False, **options):
        nonlocal taken
        taken = 0
        cfg = replace(base, time=replace(time, **options), output=output)
        return run_runtime_nonlinear_with_artifacts(
            cfg, out=tmp_path / name / "run.out.nc", ky_target=0.2, Nl=2, Nm=4,
            steps=steps, show_progress=show,
        )  # fmt: skip

    routes = {
        "scan": {},
        "shown": {"show": True},
        "chunks": {"chunk_steps": 50},
        "legs": {"nstep_restart": 100},
        "shown legs": {"nstep_restart": 100, "show": True},
    }
    messages = set()
    for name, options in routes.items():
        with pytest.raises(RuntimeError, match="to sample 461 ") as raised:
            run(name, **options)
        messages.add(str(raised.value))
    assert len(messages) == 1

    for _ in range(2):  # 600 steps in all, 300 for each sum
        result, _paths = run("resumed", steps=300)
    assert result.growth.sample == 299 and result.growth.total == pytest.approx(2.99)


def test_chain_imex_accepted_above_the_float64_gate_is_reported_uncertified(
    monkeypatch,
) -> None:
    # The Cyclone adiabatic-electron deck of the numerics report (examples/01, Nx 4,
    # linked): float64 refuses the chain factor at dt 0.025 (structural residual 4.6e-2
    # on the full deck, 2.6e-2 on this reduced box); float32 accepts it under its 5e-2
    # gate. The reduced box is built under the float32 gate, so the run is accepted and
    # must say the residual is above the float64 gate.
    from gkx.solvers.nonlinear import imex

    build = imex.build_chain_implicit_linear
    monkeypatch.setattr(
        imex,
        "build_chain_implicit_linear",
        lambda *a, **k: build(*a, **{**k, "check_tol": 5.0e-2}),
    )
    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    cfg = replace(
        cfg,
        grid=replace(cfg.grid, Nx=4, Nz=8, ntheta=4),
        terms=replace(cfg.terms, nonlinear=0.0),
        physics=replace(cfg.physics, nonlinear=True, linear=False),
        time=replace(
            cfg.time,
            method="imex-ark3",
            dt=0.025,
            dt_max=0.025,
            fixed_dt=True,
            t_max=0.1,
            run_to="t_max",
        ),
    )
    summary = run_runtime_nonlinear(cfg, steps=4, Nl=2, Nm=4).summary()
    assert 1.0e-6 < summary["chain_factor_residual"] < 5.0e-2
    assert summary["status"] == "uncertified"
    assert summary["rejected_steps"] == 0


@pytest.mark.parametrize("floor", [0.03, 0.0])
def test_refused_imex_retries_smaller_then_falls_back_and_says_so(
    monkeypatch, floor
) -> None:
    # A factor refused at the deck's first step (float32, large dt) is retried at
    # dt/4, dt/16 and only then replaced by rk4-pi, with a warning and the stepper
    # that ran in the summary. 0.1 -> 0.025 passes the floor; 0.0 refuses all.
    from gkx.workflows import nonlinear as workflow

    cfg, _ = load_runtime_from_toml(
        REPO_ROOT / "examples/05_kinetic_electrons/case.toml"
    )
    cfg = uniform_moments(cfg)
    cfg = replace(cfg, grid=replace(cfg.grid, Nx=4, Ny=4, Nz=8))
    time = replace(cfg.time, t_max=0.1, dt_max=0.1, damp_ends_rate=0.1, run_to="t_max")
    original, seen = workflow._run_diagnostics, []

    def refuse(cfg, ctx, policy, **kw):
        seen.append((kw["method"], ctx.dt))
        if kw["method"] == "imex-ark3" and ctx.dt > floor:
            raise ValueError("structured implicit factor residual 1e+00 > 5e-02")
        return original(cfg, ctx, policy, **kw)

    monkeypatch.setattr(workflow, "_run_diagnostics", refuse)
    request = replace(cfg, time=replace(time, method="imex-ark3"))
    if floor:
        result = run_runtime_nonlinear(request, Nl=2, Nm=4)
    else:
        with pytest.warns(RuntimeWarning, match="using rk4-pi"):
            result = run_runtime_nonlinear(request, Nl=2, Nm=4)
    steppers = [m for m, _ in seen]
    assert steppers[0] == "imex-ark3"
    assert result.summary()["integrator"] == ("imex-ark3" if floor else "rk4-pi")
    assert steppers.count("imex-ark3") == (2 if floor else 3)


def _collision_interval_cfg() -> RuntimeConfig:
    base = _nonlinear_ion_cfg()
    return replace(
        base,
        time=replace(
            base.time,
            fixed_dt=True,
            run_to="t_max",
            collision_interval=3,
            collision_split=True,
        ),
        terms=replace(base.terms, hypercollisions=1.0),
    )


@pytest.mark.parametrize(
    "time_options,steps,error",
    [
        ({"fixed_dt": False}, 6, "single fixed-step diagnostic scan"),
        ({"chunk_steps": 2}, 6, "single fixed-step diagnostic scan"),
        ({"diagnostics_interval": 0.01}, 6, "single fixed-step diagnostic scan"),
        ({"run_to": "saturation"}, 6, "single fixed-step diagnostic scan"),
        ({"method": "imex-ark3"}, 6, "fixed-step explicit scan"),
        ({}, 4, "must divide the number of steps"),
        ({"collision_interval": 0}, 6, "positive integer"),
        ({"collision_interval": 2.5}, 6, "positive integer"),
        ({"collision_split": False}, 6, "active collision split"),
    ],
)
def test_collision_interval_rejects_unsupported_discrete_maps(
    time_options, steps, error
) -> None:
    cfg = _collision_interval_cfg()
    cfg = replace(cfg, time=replace(cfg.time, **time_options))
    with pytest.raises(ValueError, match=error):
        run_runtime_nonlinear(cfg, steps=steps, Nl=2, Nm=2)


def test_collision_interval_fixed_scan_rejects_horizon_override() -> None:
    two_mode, start = _two_mode_case()
    cfg = replace(_collision_interval_cfg(), grid=two_mode.grid)
    kwargs = dict(steps=6, Nl=2, Nm=4, initial_state=start, resolved_diagnostics=False)
    prepared = prepare(cfg, **kwargs)
    t, _, state, _ = prepared.run()
    direct = run_runtime_nonlinear(cfg, return_state=True, **kwargs)
    _assert_not_empty(direct.diagnostics.heat_flux_t, direct.state)
    np.testing.assert_allclose(t, np.arange(1, 7) * cfg.time.dt)
    np.testing.assert_allclose(state, direct.state)
    with pytest.raises(ValueError, match="does not support a time horizon"):
        prepared.run(time_horizon=0.025)


def test_collision_interval_rejects_checkpointing(tmp_path) -> None:
    cfg = _collision_interval_cfg()
    cfg = replace(cfg, time=replace(cfg.time, nstep_restart=2))
    with pytest.raises(ValueError, match="does not support checkpoint/restart"):
        run_runtime_nonlinear_with_artifacts(
            cfg, ky_target=0.2, Nl=2, Nm=2, steps=6, out=tmp_path / "test.out.nc"
        )


def test_solve_and_gkx_run_read_the_same_fit_table(tmp_path, monkeypatch) -> None:
    """``gkx.solve`` applies the deck's ``[fit]`` exactly as ``gkx run`` does."""

    import sys

    import gkx
    import gkx.workflows.runtime.commands as commands
    from gkx.cli import main
    from support.helpers import runtime_deck

    fit = '[run]\nky = 0.3\nNl = 2\nNm = 4\nsolver = "time"\n\n[fit]\n'
    fit += 'fit_signal = "phi"\nwindow_method = "fixed"\ntmin = 0.2\ntmax = 0.5\n'
    deck = tmp_path / "fit.toml"
    deck.write_text(runtime_deck(t_max=1.0, tail=fit), encoding="utf-8")
    case = gkx.load(deck)
    assert dict(case.fit)["window_method"] == "fixed"

    seen = []
    real = commands.run_runtime_linear
    monkeypatch.setattr(
        commands,
        "run_runtime_linear",
        lambda *a, **k: seen.append(real(*a, **k)) or seen[-1],
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys, "argv", ["gkx", "run", "--config", str(deck), "--no-plots"]
    )
    assert main() == 0
    solved = gkx.solve(case)
    assert (solved.gamma, solved.omega) == (seen[0].gamma, seen[0].omega)
    default = gkx.solve(case.replace(fit=()))
    assert default.gamma != solved.gamma  # the table changed the fit


def test_linear_deck_selects_imex_ars3_through_the_loader(tmp_path: Path) -> None:
    """A linear deck asking for imex-ars3 loads and solves (the loader's
    per-route method set lists it) and gives rk4's rate at 10x its step."""

    import gkx

    text = (REPO_ROOT / "examples/01_linear_tokamak/case.toml").read_text()
    text = text.replace("ntheta = 12", "ntheta = 8").replace(
        "nperiod = 2", "nperiod = 1"
    )
    text = text.replace("t_max = 96.0", "t_max = 24.0").replace("Nl = 16", "Nl = 2")
    text = text.replace("Nm = 48", "Nm = 4").replace(
        "sample_stride = 50", "sample_stride = 1"
    )
    runs = {}
    for method, dt in (("rk4", "0.01"), ("imex-ars3", "0.1")):
        deck = tmp_path / f"{method}.toml"
        deck.write_text(
            text.replace('method = "rk4"', f'method = "{method}"').replace(
                "dt = 0.008", f"dt = {dt}"
            )
        )
        case = gkx.load(deck)
        assert case.time.method == method
        runs[method] = gkx.solve(
            case, ky_target=0.3, auto_window=False, tmin=12.0, tmax=24.0
        )
    assert runs["imex-ars3"].gamma == pytest.approx(runs["rk4"].gamma, rel=2e-3)
    assert runs["imex-ars3"].omega == pytest.approx(runs["rk4"].omega, rel=2e-3)
