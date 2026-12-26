"""Executable linear runtime workflow."""

from __future__ import annotations

import functools
import math
import warnings
from dataclasses import dataclass, replace
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np

from gkx.benchmarking_shared import _midplane_index
from gkx.diagnostics.modes import (
    ModeSelection,
)
from gkx.case_paths import resolution_shortfalls, warn_resolution_shortfalls
from gkx.config import LINEAR_SOLVERS, RuntimeConfig
from gkx.operators.linear.cache_builder import (
    linked_chain_cover_mask,
    mask_off_chain_rows,
)
from gkx.core_grid import build_spectral_grid, select_ky_grid
from gkx.diagnostics.modes import select_ky_index
from gkx.diagnostics.normalization import apply_diagnostic_normalization
from gkx.geometry import apply_geometry_grid_defaults
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.solvers.linear.implicit import ImplicitSolveError
from gkx.solvers.linear.integrators import integrate_linear_diagnostics
from gkx.solvers.linear.krylov import KrylovConfig, dominant_eigenpair
from gkx.solvers.time_runners import integrate_linear_from_config
from gkx.workflows.runtime.diagnostics import (
    _fit_signal_key,
    finalize_runtime_linear_quasilinear,
    fit_runtime_linear_diagnostics,
)
from gkx.workflows.runtime.startup import (
    _build_initial_condition,
    _resolve_runtime_hl_dims,
    _runtime_default_krylov_config,
    build_runtime_geometry,
    build_runtime_linear_params,
    end_damping_status,
    build_runtime_linear_terms,
)
from gkx.workflows.runtime.results import (
    RuntimeLinearResult,
    checked_solve_summary,
    solve_stats_request,
)
from gkx.solvers.time_explicit import integrate_linear_explicit_from_config
from gkx.workflows.runtime.chunks import ProgressReporter
from gkx.workflows.runtime.parallel_nonlinear import print_serial_route


_StatusCallback = Callable[[str], None] | None


def _normalize_linear_solver_name(solver: str) -> str:
    solver_key = solver.strip().lower().replace("-", "_")
    if solver_key not in LINEAR_SOLVERS:  # a typo must not run another solver
        raise ValueError(f"solver must be one of {LINEAR_SOLVERS}, got {solver!r}")
    return solver_key


def _field_line(geom: Any, theta: Any) -> np.ndarray | None:
    """|B|, grad-B drift and curvature drift along the field line, shape (3, Nz).

    None for a sampled geometry whose own grid is not the solver's ``theta``.
    """

    try:
        cv, gb, _cv0, _gb0 = geom.drift_coeffs(theta)
        rows = (geom.bmag(theta), gb, cv)
    except ValueError:
        return None
    return np.stack(
        [np.broadcast_to(np.asarray(r, float), np.shape(theta)) for r in rows]
    )


@dataclass(frozen=True)
class _LinearRuntimeContext:
    cfg: RuntimeConfig
    geom: Any
    grid: Any
    params: Any
    terms: Any
    selection: ModeSelection
    initial_state: Any
    solver_key: str
    fit_key: str
    ql_enabled: bool
    return_state_requested: bool
    return_state_effective: bool
    n_laguerre: int
    n_hermite: int
    resolution_shortfalls: tuple[str, ...] = ()


@dataclass(frozen=True)
class _LinearFitPolicy:
    mode_method: str
    auto_window: bool
    tmin: float | None
    tmax: float | None
    window_fraction: float
    min_points: int
    start_fraction: float
    growth_weight: float
    require_positive: bool
    min_amp_fraction: float
    window_method: str = "stationary"


@dataclass(frozen=True)
class _LinearTrajectory:
    """Saved state and diagnostics from one linear time integration."""

    g_last: Any | None
    phi_t: Any
    density_t: Any | None
    t: Any | None = None
    implicit_solve: Any | None = None
    wall_flux_t: Any | None = None  # open lines: (t, quantity, wall, s, ky, kx)

    def as_numpy(self, time_config: Any) -> _LinearTrajectory:
        """Materialize saved diagnostics and infer fixed-step sample times."""

        phi_t = np.asarray(self.phi_t)
        density_t = None if self.density_t is None else np.asarray(self.density_t)
        times = (
            _linear_saved_sample_times(phi_t, time_config) if self.t is None else self.t
        )
        return _LinearTrajectory(
            g_last=self.g_last,
            phi_t=phi_t,
            density_t=density_t,
            t=np.asarray(times, dtype=float),
            implicit_solve=self.implicit_solve,
            wall_flux_t=None
            if self.wall_flux_t is None
            else np.asarray(self.wall_flux_t),
        )


def _status(callback: _StatusCallback, message: str) -> None:
    if callback is not None:
        callback(message)


def _prepare_linear_runtime_context(
    cfg: RuntimeConfig,
    *,
    ky_target: float,
    n_laguerre: int,
    n_hermite: int,
    solver: str,
    fit_signal: str,
    return_state: bool,
    initial_state: Any | None,
    status_callback: _StatusCallback,
    kx_target: float | None = None,
) -> _LinearRuntimeContext:
    ql_enabled = bool(getattr(cfg.quasilinear, "enabled", False))
    return_state_requested = bool(return_state)
    return_state_effective = return_state_requested or ql_enabled

    geom = build_runtime_geometry(cfg)
    _status(status_callback, "building spectral grid")
    grid_cfg = apply_geometry_grid_defaults(geom, cfg.grid)
    grid_full = build_spectral_grid(grid_cfg)
    _status(status_callback, "building runtime linear parameters")
    params = build_runtime_linear_params(cfg, Nm=n_hermite, geom=geom)
    terms = build_runtime_linear_terms(cfg)
    _status(status_callback, end_damping_status(params, grid_full, grid_cfg.boundary))

    ky_index = select_ky_index(np.asarray(grid_full.ky), ky_target)
    grid = select_ky_grid(grid_full, ky_index)
    kx = np.asarray(grid.kx, dtype=float)
    kx_index = 0 if kx_target is None else int(np.argmin(np.abs(kx - kx_target)))
    if kx_index and (cover := linked_chain_cover_mask(grid, geom, params)) is not None:
        usable = np.asarray(cover).reshape(-1, kx.size)[0]
        if not usable[kx_index]:  # no parallel derivative there: not a growth rate
            raise ValueError(
                f"kx={kx[kx_index]:.4g} is beyond the 2/3 cutoff of this linked grid "
                f"(Nx={kx.size}), where no parallel derivative acts; the largest usable "
                f"|kx| is {np.abs(kx[usable]).max():.4g}. Raise Nx or choose a smaller kx."
            )
    selection = ModeSelection(
        ky_index=0,
        kx_index=kx_index,
        z_index=_midplane_index(grid),
    )
    _status(
        status_callback,
        f"selected ky index {ky_index} at ky={float(grid.ky[selection.ky_index]):.4f}"
        + ("" if kx_target is None else f", kx={kx[kx_index]:.4f}"),
    )
    kinetic_species = max(len([s for s in cfg.species if s.kinetic]), 1)
    expected_shape = (
        kinetic_species,
        n_laguerre,
        n_hermite,
        int(grid.ky.size),
        int(grid.kx.size),
        int(grid.z.size),
    )
    if initial_state is None:
        _status(status_callback, "building initial condition")
        state = _build_initial_condition(
            grid,
            geom,
            cfg,
            ky_index=selection.ky_index,
            kx_index=selection.kx_index,
            Nl=n_laguerre,
            Nm=n_hermite,
            nspecies=kinetic_species,
        )
    else:
        state = jnp.asarray(initial_state)
        if tuple(state.shape) != expected_shape:
            raise ValueError(
                f"initial_state shape {tuple(state.shape)} does not match "
                f"runtime shape {expected_shape}"
            )
        # State this runtime did not build: on a linked deck it can carry rows
        # the chains never reach, which no growth-rate fit would read but every
        # free-energy and spectrum sum would. Zero them once, at intake.
        state = mask_off_chain_rows(state, grid, geom, params)

    return _LinearRuntimeContext(
        cfg=cfg,
        geom=geom,
        grid=grid,
        params=params,
        terms=terms,
        selection=selection,
        initial_state=state,
        solver_key=_normalize_linear_solver_name(solver),
        fit_key=_fit_signal_key(fit_signal),
        ql_enabled=ql_enabled,
        return_state_requested=return_state_requested,
        return_state_effective=return_state_effective,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        resolution_shortfalls=resolution_shortfalls(
            Nl=n_laguerre,
            Nm=n_hermite,
            Nz=int(grid.z.size),
            moments=getattr(params, "moments", None),
            nodal=getattr(params, "mu_vperp_max", None) is not None,
        ),
    )


def _valid_growth(gamma: float, omega: float, *, require_positive: bool) -> bool:
    return bool(
        np.isfinite(gamma)
        and np.isfinite(omega)
        and (not require_positive or gamma > 0.0)
    )


def _finalize_linear_result(
    result: RuntimeLinearResult,
    *,
    ctx: _LinearRuntimeContext,
    state_for_quasilinear: np.ndarray | None = None,
    status_callback: _StatusCallback,
) -> RuntimeLinearResult:
    return finalize_runtime_linear_quasilinear(
        result,
        enabled=ctx.ql_enabled,
        cfg=ctx.cfg,
        grid=ctx.grid,
        geom=ctx.geom,
        params=ctx.params,
        terms=ctx.terms,
        Nl=ctx.n_laguerre,
        Nm=ctx.n_hermite,
        solver_name=ctx.solver_key,
        species_names=tuple(s.name for s in ctx.cfg.species if s.kinetic),
        return_state_requested=ctx.return_state_requested,
        state_for_quasilinear=state_for_quasilinear,
        status_callback=lambda message: _status(status_callback, message),
    )


def _run_krylov_linear(
    ctx: _LinearRuntimeContext,
    *,
    krylov_cfg: Any | None,
    status_callback: _StatusCallback,
) -> tuple[float, float, np.ndarray, Any]:
    from gkx.solvers.time_explicit import _reject_unsupported_config_collision_operator

    # The eigen solve cannot carry a moment operator; refuse, don't run as LB.
    _reject_unsupported_config_collision_operator(
        ctx.cfg.time, "Krylov eigenvalue", remedy='set solver = "time"'
    )
    _status(status_callback, "starting Krylov solve")
    kcfg = krylov_cfg or _runtime_default_krylov_config(ctx.cfg)
    _status(status_callback, "building linear cache")
    cache = build_linear_cache(
        ctx.grid,
        ctx.geom,
        ctx.params,
        ctx.n_laguerre,
        ctx.n_hermite,
    )
    eig, vec, eigen_status = dominant_eigenpair(
        ctx.initial_state,
        cache,
        ctx.params,
        terms=ctx.terms,
        krylov_dim=kcfg.krylov_dim,
        restarts=kcfg.restarts,
        omega_min_factor=kcfg.omega_min_factor,
        omega_target_factor=kcfg.omega_target_factor,
        omega_cap_factor=kcfg.omega_cap_factor,
        omega_sign=kcfg.omega_sign,
        method=kcfg.method,
        power_iters=kcfg.power_iters,
        power_dt=kcfg.power_dt,
        shift=kcfg.shift,
        shift_tol=kcfg.shift_tol,
        shift_maxiter=kcfg.shift_maxiter,
        propagator_steps=kcfg.propagator_steps,
        shift_selection=kcfg.shift_selection,
        shift_outer_residual_tol=kcfg.shift_outer_residual_tol,
        mode_family=kcfg.mode_family,
        certify=kcfg.certify,
        status_callback=lambda message: _status(status_callback, message),
        return_status=True,
    )
    if eigen_status is not None:
        eigen_status = replace(
            eigen_status, resolution_below_minimum=bool(ctx.resolution_shortfalls)
        )
    gamma = float(jnp.real(eig))
    omega = float(-jnp.imag(eig))
    gamma, omega = apply_diagnostic_normalization(
        gamma,
        omega,
        rho_star=float(np.asarray(ctx.params.rho_star)),
        diagnostic_norm=ctx.cfg.normalization.diagnostic_norm,
    )
    if gamma < 0.0 and not (eigen_status and eigen_status.dominance_verified):
        message = (
            f"damped eigenvalue gamma={gamma:.6g} omega={omega:.6g}: an eigenvalue "
            "near the shift, not established as the least damped "
            "(eigen_dominance_verified is not true)"
        )
        _status(status_callback, message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    _status(
        status_callback, f"Krylov solve complete: gamma={gamma:.6f} omega={omega:.6f}"
    )
    return gamma, omega, np.asarray(vec), eigen_status


def _resolve_linear_time_config(
    ctx: _LinearRuntimeContext,
    *,
    method: str | None,
    dt: float | None,
    steps: int | None,
    sample_stride: int | None,
) -> Any:
    tcfg = ctx.cfg.time
    if method is not None:
        tcfg = replace(tcfg, method=str(method))
    if dt is not None and steps is None and tcfg.fixed_dt:
        if sample_stride in (None, tcfg.sample_stride):
            # The deck's sample interval dt * sample_stride is a time: a new dt
            # keeps it, so the auto fit window sees the same samples at any dt.
            interval = float(tcfg.dt) * int(tcfg.sample_stride)
            sample_stride = max(1, round(interval / float(dt)))
            n_samples = max(1, round(tcfg.t_max / (float(dt) * sample_stride)))
            tcfg = replace(tcfg, t_max=n_samples * sample_stride * float(dt))
    if dt is not None:
        tcfg = replace(tcfg, dt=float(dt))
    if steps is not None:
        tcfg = replace(tcfg, t_max=float(steps) * float(tcfg.dt))
    if sample_stride is not None:
        tcfg = replace(tcfg, sample_stride=int(sample_stride))
    if ctx.return_state_effective and ctx.solver_key == "explicit_time":
        raise ValueError(
            "return_state/quasilinear diagnostics are not supported with solver='explicit_time'"
        )
    return tcfg


def _warn_if_linear_dt_exceeds_cfl(
    ctx: _LinearRuntimeContext, tcfg: Any, measure: bool = False
) -> float | None:
    """Delegate the fixed-step CFL hint to the module that owns the bound."""

    from gkx.solvers.time_explicit import warn_if_fixed_dt_exceeds_cfl

    return warn_if_fixed_dt_exceeds_cfl(
        grid=ctx.grid,
        geom=ctx.geom,
        params=ctx.params,
        n_laguerre=ctx.n_laguerre,
        n_hermite=ctx.n_hermite,
        tcfg=tcfg,
        measure=measure,
    )


# Relative error of the mapped gamma and omega a probed implicit step may carry.
IMPLICIT_RATE_TOL = 3.0e-3


def _implicit_probe_dt(
    ctx: _LinearRuntimeContext, tcfg: Any, dt_cfl: float, dt_cap: float
) -> float:
    """Largest ``dt_cfl * 2**k`` that converges and keeps the rate accurate.

    Each doubled step runs three backward-Euler steps and stops at the first
    solve that fails or takes more than half the GMRES budget of 200.
    ``dt_cap`` keeps the samples the fit needs. The step is then halved while
    the mapped rate fitted over the second half of ``t_max``
    moves by more than ``IMPLICIT_RATE_TOL / 2`` between ``dt`` and ``dt / 2``:
    backward Euler's mapped rate is first order in ``dt`` for a mode mixture,
    so twice that change estimates its error. A better preconditioner therefore
    never buys a less accurate default step. Both checks share a compiled probe
    with traced ``dt`` and active step count. Deterministic for a given deck
    and platform.
    """

    import jax

    from gkx.diagnostics.growth_rates import invert_backward_euler
    from gkx.operators.linear.params import params_for_collision_operator
    from gkx.solvers.linear.implicit import (
        ImplicitSolveSummary,
        _integrate_linear_implicit_cached,
    )

    params = params_for_collision_operator(ctx.params, tcfg.collision_operator)
    cache = build_linear_cache(
        ctx.grid, ctx.geom, params, ctx.n_laguerre, ctx.n_hermite
    )

    capacity = max(4, round(float(tcfg.t_max) / dt_cfl))
    sel = ctx.selection

    @jax.jit
    def probe(dt: Any, steps: int) -> Any:
        _, samples, stats = _integrate_linear_implicit_cached(
            ctx.initial_state, cache, params, dt, capacity,
            terms=ctx.terms, implicit_maxiter=200,
            implicit_restart=int(tcfg.implicit_restart),
            implicit_preconditioner=tcfg.implicit_preconditioner,
            return_solve_stats=True,
            rate_probe=(jnp.asarray(steps), (sel.ky_index, sel.kx_index, sel.z_index)),
        )  # fmt: skip
        return samples, stats

    step = dt_cfl
    while 2.0 * step <= dt_cap:
        _, stats = probe(2.0 * step, 3)
        summary = ImplicitSolveSummary.from_stats(stats)
        if not summary.converged or summary.max_iterations > 100:
            break
        step *= 2.0

    @functools.lru_cache(maxsize=None)
    def rate(dt: float) -> np.ndarray:
        n = max(4, round(float(tcfg.t_max) / dt))
        samples, _ = probe(dt, n)
        norm, phase = np.asarray(samples)[n // 2 : n].T
        t = dt * np.arange(n // 2 + 1, n + 1)
        g = np.polyfit(t, np.log(norm), 1)[0]
        w = -np.polyfit(t, np.unwrap(phase), 1)[0]
        return np.asarray(invert_backward_euler(g, w, dt, dt)[:2])

    while step > dt_cfl:
        coarse, fine = rate(step), rate(step / 2.0)
        scale = np.maximum(np.abs(fine), 0.1 * np.hypot(*fine))
        if np.all(2.0 * np.abs(coarse - fine) <= IMPLICIT_RATE_TOL * scale):
            break
        step /= 2.0
    return step


def _implicit_auto_time_config(
    ctx: _LinearRuntimeContext,
    tcfg: Any,
    fit_policy: _LinearFitPolicy,
    dt_cfl: float,
    status_callback: _StatusCallback,
) -> Any:
    """Probed implicit step, snapped to ``t_max``; the sample spacing stays explicit
    up to two steps a sample (:func:`_implicit_sampling`)."""

    n_fit = math.ceil(fit_policy.min_points / fit_policy.window_fraction)
    step = _implicit_probe_dt(ctx, tcfg, dt_cfl, tcfg.t_max / n_fit)
    _status(status_callback, f"implicit step {step:.4g} ({step / dt_cfl:.0f}x CFL)")
    stride = min(2, max(1, round(int(tcfg.sample_stride) * dt_cfl / step)))
    n_chunks = math.ceil(tcfg.t_max / (step * stride))
    return replace(tcfg, dt=tcfg.t_max / (n_chunks * stride), sample_stride=stride)


def _implicit_sampling(tcfg: Any) -> Any:
    """At most two implicit steps a sample, ``t_max`` rounded up to whole samples.

    With ``s <= 2`` steps a sample the backward-Euler phase branch is unique
    (:func:`~gkx.diagnostics.growth_rates.invert_backward_euler`); a denser
    sampling costs output rows, not steps.
    """

    if tcfg.method != "implicit" or int(tcfg.sample_stride) <= 2:
        return tcfg
    samples = math.ceil(round(tcfg.t_max / tcfg.dt) / 2)
    return replace(tcfg, sample_stride=2, t_max=samples * 2 * float(tcfg.dt))


def implicit_scan_time_step(
    cfg: RuntimeConfig, ky: float, *, Nl: int, Nm: int, options: Any
) -> tuple[float, int]:
    """``(dt, sample_stride)`` an implicit run without ``dt`` takes at ``ky``.

    A ky scan probes once, at its largest ky (the stiffest drifts), and runs
    every point at that step.
    """

    ctx = _prepare_linear_runtime_context(
        cfg, ky_target=ky, n_laguerre=Nl, n_hermite=Nm, solver="time",
        fit_signal="phi", return_state=False, initial_state=None,
        status_callback=None,
    )  # fmt: skip
    tcfg = _resolve_linear_time_config(
        ctx, method=options.method, dt=None, steps=None,
        sample_stride=options.sample_stride,
    )  # fmt: skip
    dt_cfl = _warn_if_linear_dt_exceeds_cfl(ctx, replace(tcfg, dt=0.0), measure=True)
    policy = _LinearFitPolicy(
        mode_method="project", auto_window=True, tmin=None, tmax=None,
        window_fraction=options.window_fraction, min_points=options.min_points,
        start_fraction=0.0, growth_weight=0.0, require_positive=False,
        min_amp_fraction=0.0,
    )  # fmt: skip
    if dt_cfl is not None:
        tcfg = _implicit_auto_time_config(ctx, tcfg, policy, dt_cfl, None)
    return float(tcfg.dt), int(tcfg.sample_stride)


def _validate_parallel_linear_time_path(ctx: _LinearRuntimeContext, tcfg: Any) -> None:
    need_density = ctx.fit_key in {"density", "auto"}
    parallel_strategy = (
        str(getattr(ctx.cfg.parallel, "strategy", "serial")).lower().replace("-", "_")
    )
    if parallel_strategy == "serial":
        return
    explicit = parallel_strategy == "velocity" or (
        parallel_strategy == "shard_map"
        and not getattr(ctx.cfg.parallel, "auto", False)
    )  # auto=true also resolves to shard_map and may run on one device
    if ctx.solver_key == "explicit_time" and explicit:
        raise NotImplementedError(
            f"[parallel] strategy={parallel_strategy} needs solver=time; "
            "solver=explicit_time runs on one device"
        )
    if need_density:
        raise NotImplementedError(
            "parallel linear RHS runtime path currently requires fit_signal='phi'"
        )


def _integrate_linear_density_path(
    ctx: _LinearRuntimeContext,
    *,
    tcfg: Any,
    n_steps: int,
    show_progress: bool,
) -> _LinearTrajectory:
    from gkx.solvers.time_runners import _resolve_config_collision_operator

    # This is the executable's density-diagnostic path, so the TOML
    # collision_operator selection has to be resolved here as well as on the
    # cached-phi path.
    request = solve_stats_request(tcfg.method, kind="linear")
    diag = integrate_linear_diagnostics(
        ctx.initial_state,
        ctx.grid,
        ctx.geom,
        ctx.params,
        dt=tcfg.dt,
        steps=n_steps,
        method=tcfg.method,
        terms=ctx.terms,
        sample_stride=tcfg.sample_stride,
        species_index=0,
        record_hl_energy=False,
        show_progress=show_progress,
        implicit_restart=int(tcfg.implicit_restart),
        implicit_preconditioner=tcfg.implicit_preconditioner,
        collision_operator=_resolve_config_collision_operator(
            tcfg, ctx.params, ctx.initial_state
        ),
        **request,
    )
    return _LinearTrajectory(
        g_last=diag[0],
        phi_t=diag[1],
        density_t=diag[2] if len(diag) > 2 else None,
        implicit_solve=checked_solve_summary(
            diag, request, label="linear implicit run"
        ),
        wall_flux_t=diag[3] if len(diag) > 3 and not request else None,  # open lines
    )


def _integrate_linear_cached_phi_path(
    ctx: _LinearRuntimeContext,
    *,
    tcfg: Any,
    show_progress: bool,
) -> _LinearTrajectory:
    request = solve_stats_request(tcfg.method, kind="linear")
    g_last, phi_t, *extra = integrate_linear_from_config(
        ctx.initial_state,
        ctx.grid,
        ctx.geom,
        ctx.params,
        tcfg,
        terms=ctx.terms,
        show_progress=show_progress,
        parallel=ctx.cfg.parallel,
        **request,
    )
    return _LinearTrajectory(
        g_last=g_last,
        phi_t=phi_t,
        density_t=None,
        implicit_solve=checked_solve_summary(
            extra, request, label="linear implicit run"
        ),
    )


def _linear_saved_sample_times(phi_t: np.ndarray, tcfg: Any) -> np.ndarray:
    return (
        float(tcfg.dt)
        * float(tcfg.sample_stride)
        * (np.arange(phi_t.shape[0], dtype=float) + 1.0)
    )


def _integrate_linear_time_series(
    ctx: _LinearRuntimeContext,
    *,
    tcfg: Any,
    show_progress: bool,
    status_callback: _StatusCallback,
) -> _LinearTrajectory:
    need_density = ctx.fit_key in {"density", "auto"}
    n_steps = int(round(tcfg.t_max / tcfg.dt))
    if ctx.solver_key == "explicit_time":
        _status(status_callback, "running CFL-controlled explicit integrator")
        t_explicit, phi_t = integrate_linear_explicit_from_config(
            ctx.initial_state,
            ctx.grid,
            ctx.geom,
            ctx.params,
            tcfg,
            Nl=ctx.n_laguerre,
            Nm=ctx.n_hermite,
            terms=ctx.terms,
            z_index=ctx.selection.z_index,
            show_progress=show_progress,
        )
        trajectory = _LinearTrajectory(None, phi_t, None, t_explicit)
    elif need_density:
        _status(
            status_callback,
            f"running diagnostics integrator over {n_steps} steps with sample_stride={int(tcfg.sample_stride)} (the first call compiles)",
        )
        trajectory = _integrate_linear_density_path(
            ctx,
            tcfg=tcfg,
            n_steps=n_steps,
            show_progress=show_progress,
        )
    else:
        _status(
            status_callback,
            f"running cached linear integrator over {n_steps} steps with sample_stride={int(tcfg.sample_stride)} (the first call compiles)",
        )
        trajectory = _integrate_linear_cached_phi_path(
            ctx,
            tcfg=tcfg,
            show_progress=show_progress,
        )

    return trajectory.as_numpy(tcfg)


def _fit_linear_time_series(
    ctx: _LinearRuntimeContext,
    *,
    fit_policy: _LinearFitPolicy,
    trajectory: _LinearTrajectory,
    status_callback: _StatusCallback,
    implicit_dt: float | None = None,
) -> RuntimeLinearResult:
    times = trajectory.t
    if times is None:
        raise RuntimeError(
            "linear trajectory times must be materialized before fitting"
        )
    _status(
        status_callback,
        f"integration complete; fitting growth rate from {times.size} saved samples",
    )
    fit_result = fit_runtime_linear_diagnostics(
        t=times,
        phi_t=trajectory.phi_t,
        density_t=trajectory.density_t,
        selection=ctx.selection,
        z=np.asarray(ctx.grid.z, dtype=float),
        fit_signal=ctx.fit_key,
        mode_method=fit_policy.mode_method,
        auto_window=fit_policy.auto_window,
        tmin=fit_policy.tmin,
        tmax=fit_policy.tmax,
        window_fraction=fit_policy.window_fraction,
        min_points=fit_policy.min_points,
        start_fraction=fit_policy.start_fraction,
        growth_weight=fit_policy.growth_weight,
        require_positive=fit_policy.require_positive,
        min_amp_fraction=fit_policy.min_amp_fraction,
        window_method=fit_policy.window_method,
        implicit_dt=implicit_dt,
    )
    if not np.any(np.abs(np.asarray(fit_result.signal)) > 0.0):
        raise RuntimeError(
            f"the {fit_result.fit_signal_used} signal of the selected mode is "
            "identically zero, so it has no growth rate: check init_amp and the "
            "requested k_y"
        )
    if ctx.fit_key == "auto":
        _status(
            status_callback,
            f"automatic fit selected signal '{fit_result.fit_signal_used}'",
        )
    gamma, omega = apply_diagnostic_normalization(
        fit_result.gamma,
        fit_result.omega,
        rho_star=float(np.asarray(ctx.params.rho_star)),
        diagnostic_norm=ctx.cfg.normalization.diagnostic_norm,
    )
    gamma_stderr = fit_result.gamma_stderr
    omega_stderr = fit_result.omega_stderr
    if gamma_stderr is not None and omega_stderr is not None:
        # Standard errors transform with the same linear reporting scale.
        gamma_stderr, omega_stderr = apply_diagnostic_normalization(
            gamma_stderr,
            omega_stderr,
            rho_star=float(np.asarray(ctx.params.rho_star)),
            diagnostic_norm=ctx.cfg.normalization.diagnostic_norm,
        )
    raw: tuple[float | None, float | None] = (None, None)
    if fit_result.gamma_uncorrected is not None:
        raw = apply_diagnostic_normalization(
            fit_result.gamma_uncorrected,
            float(fit_result.omega_uncorrected or 0.0),
            rho_star=float(np.asarray(ctx.params.rho_star)),
            diagnostic_norm=ctx.cfg.normalization.diagnostic_norm,
        )
    note = " (fit not settled)" if fit_result.fit_settled is False else ""
    _status(status_callback, f"fit complete: gamma={gamma:.6f} omega={omega:.6f}{note}")
    return RuntimeLinearResult(
        ky=float(ctx.grid.ky[ctx.selection.ky_index]),
        gamma=float(gamma),
        omega=float(omega),
        selection=ctx.selection,
        t=times,
        signal=fit_result.signal,
        field_history=trajectory.phi_t,
        state=None
        if trajectory.g_last is None or not ctx.return_state_effective
        else np.asarray(trajectory.g_last),
        z=fit_result.z,
        eigenfunction=fit_result.eigenfunction,
        field_line=_field_line(ctx.geom, ctx.grid.z),
        fit_window_tmin=fit_result.fit_window_tmin,
        fit_window_tmax=fit_result.fit_window_tmax,
        fit_signal_used=fit_result.fit_signal_used,
        gamma_stderr=None if gamma_stderr is None else float(gamma_stderr),
        omega_stderr=None if omega_stderr is None else float(omega_stderr),
        fit_r2=fit_result.fit_r2,
        fit_settled=fit_result.fit_settled,
        implicit_solve=trajectory.implicit_solve,
        implicit_dt=implicit_dt,
        gamma_uncorrected=None if raw[0] is None else float(raw[0]),
        omega_uncorrected=None if raw[1] is None else float(raw[1]),
        wall_flux=trajectory.wall_flux_t,
    )


def _run_krylov_linear_runtime(
    ctx: _LinearRuntimeContext,
    *,
    krylov_cfg: Any | None,
    status_callback: _StatusCallback,
) -> RuntimeLinearResult:
    """Run the Krylov branch and finalize any requested quasilinear diagnostics."""
    gamma, omega, vec, eigen_status = _run_krylov_linear(
        ctx,
        krylov_cfg=krylov_cfg,
        status_callback=status_callback,
    )
    result = RuntimeLinearResult(
        ky=float(ctx.grid.ky[ctx.selection.ky_index]),
        gamma=gamma,
        omega=omega,
        selection=ctx.selection,
        state=vec if ctx.return_state_effective else None,
        eigen_status=eigen_status,
    )
    return _finalize_linear_result(
        result,
        ctx=ctx,
        state_for_quasilinear=vec,
        status_callback=status_callback,
    )


def _run_linear_runtime_branch(
    ctx: _LinearRuntimeContext,
    *,
    method: str | None,
    dt: float | None,
    steps: int | None,
    sample_stride: int | None,
    fit_policy: _LinearFitPolicy,
    krylov_cfg: Any | None,
    show_progress: bool,
    status_callback: _StatusCallback,
) -> RuntimeLinearResult:
    if ctx.solver_key == "krylov":
        return _run_krylov_linear_runtime(
            ctx,
            krylov_cfg=krylov_cfg,
            status_callback=status_callback,
        )

    _status(
        status_callback, f"starting time integration path with fit_signal={ctx.fit_key}"
    )
    time_config = _resolve_linear_time_config(
        ctx,
        method=method,
        dt=dt,
        steps=steps,
        sample_stride=sample_stride,
    )
    _validate_parallel_linear_time_path(ctx, time_config)
    # Apply CFL warnings to fixed-step explicit integration.
    fixed = bool(getattr(time_config, "fixed_dt", True))
    if dt is None and not fixed and ctx.solver_key != "explicit_time":
        # No dt chosen: this fixed-step route has no controller, so take the
        # CFL-stable step (the unclamped default 0.1 overflows with kinetic
        # electrons, whose streaming bound is ~700).
        dt_cfl = _warn_if_linear_dt_exceeds_cfl(
            ctx, replace(time_config, dt=0.0), measure=True
        )
        if dt_cfl is not None and time_config.method == "implicit":
            time_config = _implicit_auto_time_config(
                ctx, time_config, fit_policy, dt_cfl, status_callback
            )
        elif dt_cfl is not None and time_config.method in {"imex-ars3", "imex-ark3"}:
            # The drift-collision bound, not the deck's dt (often rk4's); its steps
            # are as long as rk4's samples, so each is kept.
            n_fit = math.ceil(fit_policy.min_points / fit_policy.window_fraction)
            n = math.ceil(time_config.t_max / min(dt_cfl, time_config.t_max / n_fit))
            time_config = replace(
                time_config, dt=time_config.t_max / n, sample_stride=1
            )
        elif dt_cfl is not None and dt_cfl < time_config.dt:
            stride = int(time_config.sample_stride)
            n_chunks = math.ceil(time_config.t_max / (dt_cfl * stride))
            time_config = replace(
                time_config, dt=time_config.t_max / (n_chunks * stride)
            )
    elif ctx.solver_key != "explicit_time" or fixed:
        _warn_if_linear_dt_exceeds_cfl(ctx, time_config)
    time_config = _implicit_sampling(time_config)
    try:
        trajectory = _integrate_linear_time_series(
            ctx,
            tcfg=time_config,
            show_progress=show_progress,
            status_callback=status_callback,
        )
    except ImplicitSolveError as exc:
        if ctx.solver_key != "auto":
            raise
        _status(status_callback, f"{exc}; falling back to Krylov solve")
        return _run_krylov_linear_runtime(
            ctx, krylov_cfg=krylov_cfg, status_callback=status_callback
        )
    result = _fit_linear_time_series(
        ctx,
        fit_policy=fit_policy,
        trajectory=trajectory,
        status_callback=status_callback,
        implicit_dt=time_config.dt if time_config.method == "implicit" else None,
    )
    if ctx.solver_key == "auto" and not _valid_growth(
        result.gamma,
        result.omega,
        require_positive=fit_policy.require_positive,
    ):
        _status(
            status_callback, "time-path result rejected; falling back to Krylov solve"
        )
        eigen = _run_krylov_linear_runtime(
            ctx,
            krylov_cfg=krylov_cfg,
            status_callback=status_callback,
        )
        if fit_policy.require_positive and not eigen.gamma > 0.0:
            # The fallback answers the time fit's question: no growing mode is NaN.
            warnings.warn(
                f"no growing mode at ky={eigen.ky:.4g}: the most unstable eigenvalue "
                f"is damped (gamma={eigen.gamma:.4g}, omega={eigen.omega:.4g}); "
                "reported as NaN under require_positive (pass require_positive=False "
                "to keep it)",
                stacklevel=2,
            )
            eigen = replace(eigen, gamma=float("nan"), omega=float("nan"))
        return eigen

    return _finalize_linear_result(
        result,
        ctx=ctx,
        status_callback=status_callback,
    )


def run_runtime_linear(
    cfg: RuntimeConfig,
    *,
    ky_target: float | None = None,
    Nl: int | None = None,
    Nm: int | None = None,
    solver: str | None = None,
    method: str | None = None,
    dt: float | None = None,
    steps: int | None = None,
    sample_stride: int | None = None,
    auto_window: bool = True,
    tmin: float | None = None,
    tmax: float | None = None,
    window_fraction: float = 0.4,
    min_points: int = 40,
    start_fraction: float = 0.2,
    growth_weight: float = 0.2,
    require_positive: bool = True,
    min_amp_fraction: float = 0.0,
    window_method: str = "stationary",
    krylov_cfg: KrylovConfig | None = None,
    mode_method: str = "project",
    fit_signal: str = "auto",
    return_state: bool = False,
    initial_state: Any | None = None,
    show_progress: bool = False,
    status_callback: Callable[[str], None] | None = None,
    kx_target: float | None = None,
    warn_resolution: bool = True,
) -> RuntimeLinearResult:
    """Run one linear point from a case-agnostic runtime config.

    ``kx_target`` picks the fitted kx (nearest grid value; default kx = 0); one that
    the 2/3 cutoff removes from a linked grid raises ``ValueError``.
    ``ky_target``, ``kx_target``, ``Nl``, ``Nm`` and ``solver`` default to the deck's ``[run]``
    block, then to 0.3, the runtime fallback and ``"auto"``. A resolution below the
    minimum warns once (``warn_resolution=False`` is for the later points of a scan).
    """
    if show_progress and status_callback is None:
        status_callback = ProgressReporter(heartbeat=True)
    ky_target = cfg.run.ky or 0.3 if ky_target is None else ky_target
    kx_target = cfg.run.kx if kx_target is None else kx_target
    solver = cfg.run.solver or "auto" if solver is None else solver
    if (
        cfg.time.chunk_steps is not None
        or cfg.time.diagnostics_interval is not None
        or cfg.output.time_interval is not None
    ):
        raise ValueError(
            "chunk_steps and physical-time intervals require nonlinear runtime execution"
        )

    cfg, Nl, Nm = _resolve_runtime_hl_dims(cfg, Nl=Nl, Nm=Nm)
    if show_progress:
        print_serial_route("linear")
    _status(status_callback, "building runtime geometry")

    ctx = _prepare_linear_runtime_context(
        cfg,
        ky_target=ky_target,
        kx_target=kx_target,
        n_laguerre=Nl,
        n_hermite=Nm,
        solver=solver,
        fit_signal=fit_signal,
        return_state=return_state,
        initial_state=initial_state,
        status_callback=status_callback,
    )
    if warn_resolution:
        warn_resolution_shortfalls(ctx.resolution_shortfalls)
    fit_policy = _LinearFitPolicy(
        mode_method=mode_method,
        auto_window=auto_window,
        tmin=tmin,
        tmax=tmax,
        window_fraction=window_fraction,
        min_points=min_points,
        start_fraction=start_fraction,
        growth_weight=growth_weight,
        require_positive=require_positive,
        min_amp_fraction=min_amp_fraction,
        window_method=window_method,
    )

    return _run_linear_runtime_branch(
        ctx,
        method=method,
        dt=dt,
        steps=steps,
        sample_stride=sample_stride,
        fit_policy=fit_policy,
        krylov_cfg=krylov_cfg,
        show_progress=show_progress,
        status_callback=status_callback,
    )
