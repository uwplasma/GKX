"""Executable nonlinear runtime workflow."""

from __future__ import annotations

import contextlib
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import tree_util
from jax.sharding import NamedSharding, PartitionSpec

from gkx.callbacks import local_cpu_device
from gkx.compilation_cache import enable_persistent_compilation_cache
from gkx.core_grid import SpectralGrid, build_spectral_grid
from gkx.diagnostics.modes import select_ky_index
from gkx.diagnostics_contract import SimulationDiagnostics
from gkx.diagnostics.saturation import SaturationStopConfig, make_saturation_check
from gkx.geometry import apply_geometry_grid_defaults
from gkx.operators.linear.linked import project_to_linked_cover
from gkx.operators.linear.dissipation import warn_unsunk_nyquist
from gkx.operators.nonlinear.brackets import refuse_spectral_laguerre
from gkx.operators.nonlinear.policies import bracket_cfl_rate
from gkx.parallel.integrators import host_copy
from gkx.solvers.nonlinear.imex import (
    ARS_TABLEAUX,
    IMEX_CHAIN_METHODS,
    ImexDtControl,
    refactor_chain_implicit_linear,
)
from gkx.solvers.time_explicit import (
    FIXED_DT_CFL_WARN_RATIO,
    _laguerre_velocity_max,
    _reject_unsupported_config_collision_operator,
)
from gkx.case_paths import warn_below_minimum_resolution
from gkx.config import (
    LAWSON_CAP_OVER_BOUND,
    LAWSON_DRIFT_SHARE,
    LAWSON_METHODS,
    RuntimeConfig,
    resolve_nonlinear_cfl_fac,
)
from gkx.solvers.nonlinear.diagnostics import (
    _continue_nonlinear_diagnostics,
    integrate_nonlinear_explicit_diagnostics_state,
    prepare_nonlinear_explicit_diagnostics,
)
from gkx.solvers.nonlinear.transport_window import (
    integrate_nonlinear_sheared_transport,
)
from gkx.solvers.time_runners import integrate_nonlinear_from_config
from gkx.workflows.runtime.chunks import (
    ProgressReporter,
    run_adaptive_runtime_chunk_loop,
)
from gkx.workflows.runtime.diagnostic_arrays import (
    validate_finite_runtime_diagnostics,
    validate_runtime_growth,
)
from gkx.workflows.runtime.parallel_nonlinear import (
    NonlinearParallelPlan,
    _integrate_species_hermite_final_state,
    _supports_species_hermite_final_state,
    _supports_species_hermite_policy,
    _species_hermite_diagnostic_rhs,
    assert_nonlinear_parallel_identity,
    resolve_nonlinear_parallel_plan,
    resolve_nonlinear_placement,
    resolve_species_hermite_mesh,
    shard_nonlinear_state,
)
from gkx.workflows.runtime.results import (
    RuntimeNonlinearResult,
    build_runtime_nonlinear_result,
    checked_solve_summary,
    solve_stats_request,
)
from gkx.artifacts.io import load_netcdf_restart_dt
from gkx.workflows.runtime.startup import (
    _build_initial_condition,
    _resolve_runtime_hl_dims,
    _species_to_linear,
    build_runtime_geometry,
    build_runtime_linear_params,
    end_damping_status,
    build_runtime_term_config,
)
from gkx.operators.nonlinear.rhs import zonal_flow_modes


def build_runtime_nonlinear_diagnostics_kwargs(
    cfg: RuntimeConfig,
    *,
    dt: float,
    steps: int,
    method: str | None,
    term_config: Any,
    sample_stride: int,
    diagnostics_stride: int,
    laguerre_mode: str,
    ky_index: int,
    kx_index: int,
    fixed_dt: bool,
    fixed_mode_ky_index: int | None,
    fixed_mode_kx_index: int | None,
    external_phi: float | None,
    resolved_diagnostics: bool,
    show_progress: bool,
    moments: int = 0,
) -> dict[str, Any]:
    """Keep fixed-window and adaptive diagnostic routes on one physics policy."""

    method_use = str(method or cfg.time.method)
    return dict(
        dt=float(dt),
        steps=int(steps),
        method=method_use,
        terms=term_config,
        checkpoint=bool(cfg.time.checkpoint),
        compressed_real_fft=bool(cfg.time.compressed_real_fft),
        compact_modes=bool(cfg.time.compact_modes),
        sample_stride=int(sample_stride),
        diagnostics_stride=int(diagnostics_stride),
        use_dealias_mask=bool(cfg.time.nonlinear_dealias),
        laguerre_mode=str(laguerre_mode),
        omega_ky_index=int(ky_index),
        omega_kx_index=int(kx_index),
        flux_scale=float(cfg.normalization.flux_scale),
        wphi_scale=float(cfg.normalization.wphi_scale),
        fixed_dt=bool(fixed_dt),
        dt_min=float(cfg.time.dt_min),
        dt_max=cfg.time.dt_max,
        cfl=float(cfg.time.cfl),
        cfl_fac=resolve_nonlinear_cfl_fac(method_use, cfg.time.cfl_fac, moments),
        collision_split=cfg.time.collision_split,
        collision_scheme=str(cfg.time.collision_scheme),
        collision_interval=cfg.time.collision_interval,
        implicit_restart=int(cfg.time.implicit_restart),
        implicit_preconditioner=cfg.time.implicit_preconditioner,
        fixed_mode_ky_index=fixed_mode_ky_index,
        fixed_mode_kx_index=fixed_mode_kx_index,
        external_phi=external_phi,
        free_energy_budget=bool(cfg.output.free_energy_budget),
        resolved_diagnostics=resolved_diagnostics,
        show_progress=show_progress,
    )


def _nearest_index_from_candidates(
    values: np.ndarray,
    target: float,
    candidates: np.ndarray,
) -> int:
    """Return the candidate index nearest to ``target`` in physical coordinates."""

    values_arr = np.asarray(values, dtype=float)
    candidate_arr = np.asarray(candidates, dtype=int)
    if values_arr.size == 0:
        raise ValueError("values must be non-empty")
    if candidate_arr.size == 0:
        raise ValueError("candidate indices must be non-empty")
    return int(
        candidate_arr[int(np.argmin(np.abs(values_arr[candidate_arr] - float(target))))]
    )


def _validate_dealias_mask_shape(
    mask: Any,
    *,
    ky_size: int,
    kx_size: int,
) -> np.ndarray:
    """Return a boolean dealias mask after validating it matches ky/kx axes."""

    mask_arr = np.asarray(mask, dtype=bool)
    expected = (int(ky_size), int(kx_size))
    if mask_arr.shape != expected:
        raise ValueError(
            "dealias_mask shape must match (ky, kx) grid sizes; "
            f"got {mask_arr.shape}, expected {expected}"
        )
    return mask_arr


def _active_ky_indices(mask: np.ndarray, ky_size: int) -> np.ndarray:
    """Return ky rows with at least one retained kx, falling back to all ky."""

    candidates = np.where(np.any(mask, axis=1))[0]
    if candidates.size == 0:
        return np.arange(int(ky_size), dtype=int)
    return candidates


def _active_kx_indices(mask: np.ndarray, ky_index: int, kx_size: int) -> np.ndarray:
    """Return retained kx entries for ``ky_index``, falling back to all kx."""

    candidates = np.where(mask[int(ky_index)])[0]
    if candidates.size == 0:
        return np.arange(int(kx_size), dtype=int)
    return candidates


def _select_nonlinear_mode_indices(
    grid: SpectralGrid,
    *,
    ky_target: float,
    kx_target: float | None,
    use_dealias_mask: bool,
) -> tuple[int, int]:
    ky = np.asarray(grid.ky, dtype=float)
    kx = np.asarray(grid.kx, dtype=float)
    kx_pick_target = 0.0 if kx_target is None else float(kx_target)
    if not use_dealias_mask:
        ky_pick = select_ky_index(ky, ky_target)
        kx_pick = _nearest_index_from_candidates(
            kx, kx_pick_target, np.arange(kx.size, dtype=int)
        )
        return ky_pick, kx_pick

    mask = _validate_dealias_mask_shape(
        grid.dealias_mask,
        ky_size=ky.size,
        kx_size=kx.size,
    )
    ky_pick = _nearest_index_from_candidates(
        ky, ky_target, _active_ky_indices(mask, ky.size)
    )
    kx_pick = _nearest_index_from_candidates(
        kx, kx_pick_target, _active_kx_indices(mask, ky_pick, kx.size)
    )
    return int(ky_pick), int(kx_pick)


def _infer_runtime_nonlinear_steps(
    cfg: RuntimeConfig,
    *,
    dt: float,
    steps: int | None,
) -> int:
    """Infer nonlinear explicit step counts with the same dt ceiling as the integrator."""

    if steps is not None:
        steps_val = int(steps)
    elif bool(cfg.time.fixed_dt):
        steps_val = int(np.round(float(cfg.time.t_max) / max(float(dt), 1.0e-12)))
    else:
        # Match the integrator's dt fallback when dt_max is unset.
        dt_cap = float(cfg.time.dt_max) if cfg.time.dt_max is not None else float(dt)
        steps_val = int(np.ceil(float(cfg.time.t_max) / max(dt_cap, 1.0e-12)))
    if steps_val < 1:
        why = f"t_max={cfg.time.t_max} < dt={dt}" if steps is None else f"got {steps}"
        raise ValueError(f"steps must be >= 1: {why}")
    return steps_val


def _runtime_external_phi(cfg: RuntimeConfig) -> float | None:
    """Return a runtime external-phi source if requested."""

    source = str(cfg.expert.source).strip().lower()
    if source in {"", "default"}:
        return None
    if source != "phiext_full":
        raise ValueError(
            f"unsupported expert.source={cfg.expert.source!r}; expected 'default' or 'phiext_full'"
        )
    return float(cfg.expert.phi_ext)


@dataclass(frozen=True)
class _RunContext:
    geom: Any
    grid: Any
    params: Any
    terms: Any
    G0: Any
    ky_index: int
    kx_index: int
    dt: float
    steps: int
    adaptive_chunked: bool
    progress: tuple[float, float] | None = None
    saturation_axis: tuple[float, float] | None = None  # leg start, run's t_max
    # The controller's next step read from a restart file; None without one.
    dt_restart: float | None = None
    gamma_max: float | None = None  # analytic CFL frequency of a fixed-step run
    growth: Any = None  # GrowthSum: the growth check after the previous leg
    placement: NonlinearParallelPlan | None = None


@dataclass(frozen=True)
class _DiagnosticPolicy:
    diagnostics_on: bool
    sample_stride: int
    diagnostics_stride: int
    laguerre_mode: str
    fixed_mode_on: bool
    fixed_ky_index: int | None
    fixed_kx_index: int | None
    external_phi: Any
    resolved_diagnostics: bool
    return_state: bool
    show_progress: bool

    @property
    def source_on(self) -> bool:
        return self.external_phi is not None

    @property
    def requires_diagnostic_path(self) -> bool:
        return (
            self.diagnostics_on
            or self.fixed_mode_on
            or self.return_state
            or self.source_on
        )


def _prepare_context(
    cfg: RuntimeConfig,
    *,
    ky_target: float,
    kx_target: float | None,
    Nl: int,
    Nm: int,
    dt: float | None,
    steps: int | None,
    status: Callable[[str], None],
    show_progress: bool = False,
    plan: NonlinearParallelPlan | None = None,
    untuned: _DiagnosticPolicy | None = None,
) -> tuple[_RunContext, RuntimeConfig]:
    geom = build_runtime_geometry(cfg)
    status("building spectral grid")
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    status("building runtime nonlinear parameters")
    params = build_runtime_linear_params(cfg, Nm=Nm, geom=geom, nonlinear=True)
    if (zonal := zonal_flow_modes(cfg.physics.zonal_flow, grid)) is not None:
        params = replace(params, zonal_flow=zonal)
    if getattr(params, "mu_vperp_max", None) is not None:
        raise NotImplementedError("[run] mu_vperp_max is linear only")
    terms = build_runtime_term_config(cfg)
    nspecies = len(_species_to_linear(cfg.species))
    plan = resolve_nonlinear_placement(
        plan, cfg, untuned, (nspecies, Nl, Nm), grid, params, terms, show_progress
    )
    mesh = plan if plan is not None and plan.axis == "species_hermite" else None
    sharded = plan is not None or cfg.time.state_sharding is not None
    warn_unsunk_nyquist(params, terms, int(grid.z.size))
    status(end_damping_status(params, grid, grid.boundary))
    ky_index, kx_index = _select_nonlinear_mode_indices(
        grid,
        ky_target=ky_target,
        kx_target=kx_target,
        use_dealias_mask=bool(cfg.time.nonlinear_dealias),
    )
    status(
        f"selected nonlinear mode ky={float(np.asarray(grid.ky[ky_index])):.6g} "
        f"kx={float(np.asarray(grid.kx[kx_index])):.6g}"
    )
    status("building initial condition")
    # On a mesh the state is built in host memory and each process places only
    # its own shards: no device holds the whole state.
    with (
        jax.default_device(local_cpu_device())
        if mesh is not None
        else contextlib.nullcontext()
    ):
        G0 = _build_initial_condition(
            grid,
            geom,
            cfg,
            ky_index=ky_index,
            kx_index=kx_index,
            Nl=Nl,
            Nm=Nm,
            nspecies=nspecies,
        )
    if mesh is not None:
        G0 = shard_nonlinear_state(G0, mesh)
    dt_val = float(cfg.time.dt if dt is None else dt)
    if dt_val <= 0.0:
        raise ValueError("dt must be > 0")
    ctx = _RunContext(
        geom=geom,
        grid=grid,
        params=params,
        terms=terms,
        G0=G0,
        ky_index=int(ky_index),
        kx_index=int(kx_index),
        dt=dt_val,
        steps=int(_infer_runtime_nonlinear_steps(cfg, dt=dt_val, steps=steps)),
        adaptive_chunked=steps is None and not bool(cfg.time.fixed_dt),
        placement=plan,
        dt_restart=(
            None
            if cfg.init.init_file is None
            else load_netcdf_restart_dt(cfg.init.init_file)
        ),
    )
    if cfg.time.method == "auto":
        pi = replace(cfg, time=replace(cfg.time, method="rk4-pi"))
        cap = float(cfg.time.dt_max or ctx.dt)
        margin = _nonlinear_cfl_margin(pi, ctx, Nl=Nl, Nm=Nm)
        cfg = _resolve_auto_stepper(
            cfg,
            None if margin is None else (margin[0], cap / margin[0], margin[2]),
            exact_drift_ok=not sharded and params.moments is None,
            status=status,
        )
    # Report an unsafe fixed step before integration.
    gamma_max = _report_nonlinear_cfl_margin(cfg, ctx, Nl=Nl, Nm=Nm, status=status)
    ctx = replace(ctx, gamma_max=gamma_max if cfg.time.fixed_dt else None)
    return ctx, cfg


def _diagnostic_policy(
    cfg: RuntimeConfig,
    *,
    diagnostics: bool | None,
    sample_stride: int | None,
    diagnostics_stride: int | None,
    laguerre_mode: str | None,
    resolved_diagnostics: bool,
    return_state: bool,
    show_progress: bool,
) -> _DiagnosticPolicy:
    fixed_mode_on = bool(cfg.expert.fixed_mode)
    fixed_ky: int | None = None
    fixed_kx: int | None = None
    if fixed_mode_on:
        if cfg.expert.iky_fixed is None or cfg.expert.ikx_fixed is None:
            raise ValueError(
                "expert.iky_fixed and expert.ikx_fixed must be set when expert.fixed_mode=true"
            )
        fixed_ky = int(cfg.expert.iky_fixed)
        fixed_kx = int(cfg.expert.ikx_fixed)
    return _DiagnosticPolicy(
        diagnostics_on=cfg.time.diagnostics
        if diagnostics is None
        else bool(diagnostics),
        sample_stride=cfg.time.sample_stride
        if sample_stride is None
        else int(sample_stride),
        diagnostics_stride=(
            cfg.time.diagnostics_stride
            if diagnostics_stride is None
            else int(diagnostics_stride)
        ),
        laguerre_mode=(
            cfg.time.laguerre_nonlinear_mode
            if laguerre_mode is None
            else str(laguerre_mode)
        ),
        fixed_mode_on=fixed_mode_on,
        fixed_ky_index=fixed_ky,
        fixed_kx_index=fixed_kx,
        external_phi=_runtime_external_phi(cfg),
        resolved_diagnostics=resolved_diagnostics,
        return_state=return_state,
        show_progress=show_progress,
    )


def _diagnostic_kwargs(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    steps: int,
    method: str | None,
    sample_stride: int,
    diagnostics_stride: int,
    fixed_dt: bool,
    show_progress: bool,
) -> dict[str, Any]:
    return build_runtime_nonlinear_diagnostics_kwargs(
        cfg,
        dt=ctx.dt,
        steps=steps,
        method=method,
        term_config=ctx.terms,
        sample_stride=int(sample_stride),
        diagnostics_stride=int(diagnostics_stride),
        laguerre_mode=policy.laguerre_mode,
        ky_index=ctx.ky_index,
        kx_index=ctx.kx_index,
        fixed_dt=fixed_dt,
        fixed_mode_ky_index=policy.fixed_ky_index,
        fixed_mode_kx_index=policy.fixed_kx_index,
        external_phi=policy.external_phi,
        resolved_diagnostics=policy.resolved_diagnostics,
        show_progress=show_progress,
        moments=int(ctx.G0.shape[-5] * ctx.G0.shape[-4]),
    )


_RUN_TO_VALUES = ("saturation", "t_max")
CFL_RETRY_FLOOR = 0.125  # at most three halvings of the CFL factor
RUNAWAY_RISE, RUNAWAY_ENERGY = 1e4, 1e3


def _chunk_runaway(wg: np.ndarray) -> bool:
    """Non-finite free energy, or a 1e4-fold rise from a positive start to above 1e3."""

    if not np.isfinite(wg).all():
        return True
    return bool(
        wg.size and wg[0] > 0 and wg.max() > max(RUNAWAY_RISE * wg[0], RUNAWAY_ENERGY)
    )


_MIN_SATURATION_STEPS = 256


def _saturation_stop_condition(
    cfg: RuntimeConfig, ctx: _RunContext, policy: _DiagnosticPolicy
) -> Callable[[Any, Any, bool], dict[str, Any]] | None:
    """Build a diagnostic stop check when the run can reach its sample floor."""

    run_to = str(cfg.time.run_to).strip().lower()
    if run_to not in _RUN_TO_VALUES:
        raise ValueError(f"unknown [time] run_to '{cfg.time.run_to}'")
    if run_to != "saturation" or not policy.diagnostics_on:
        return None
    # The chunked route records one diagnostic sample per step.
    if not ctx.adaptive_chunked and int(ctx.steps) < _MIN_SATURATION_STEPS:
        return None
    t_max = (ctx.saturation_axis or (0.0, float(cfg.time.t_max)))[1]
    t_min = cfg.time.saturation_t_min
    if t_min is not None and t_min > t_max:
        warnings.warn(
            f"[time] saturation_t_min={t_min:g} exceeds t_max={t_max:g}; "
            "the saturated verdict is only possible within the last 5% of t_max",
            stacklevel=2,
        )
    return _saturation_check(cfg, ctx.saturation_axis)


def _saturation_check(
    cfg: RuntimeConfig, axis: tuple[float, float] | None = None
) -> Callable[[Any, Any, bool], dict[str, Any]]:
    """Saturation check on the run's total time.

    A leg passes ``axis = (t_start, t_max of the whole run)``, progress shown or
    not. Only the leg's own samples are assessed, shifted by ``t_start``.
    """

    sat = SaturationStopConfig(
        rel_sem=float(cfg.time.saturation_rel_sem),
        drift_rel=float(cfg.time.saturation_drift_rel),
    )
    if cfg.time.saturation_t_min is not None:
        sat = replace(sat, t_min=float(cfg.time.saturation_t_min))
    t_start, t_max = axis or (0.0, float(cfg.time.t_max))
    check = make_saturation_check(sat, t_max)
    return lambda t, q, final: check(np.asarray(t) + t_start, q, final)


def _resolve_auto_stepper(
    cfg: RuntimeConfig,
    margin: tuple[float, float, np.ndarray] | None,
    *,
    exact_drift_ok: bool,
    status: Callable[[str], None],
) -> RuntimeConfig:
    """Replace ``method = "auto"`` by ``lawson-rk4-pi`` or ``rk4-pi``.

    ``margin`` is (``rk4-pi`` bound step, step cap over it, frequency bound ``(radial drift,
    binormal drift, streaming)``): the exact drift pays where it is most of the bound and
    the cap is well above the bound step.
    """

    share = cap_ratio = 0.0
    if margin is not None:
        share, cap_ratio = float(margin[2][:2].sum() / margin[2].sum()), margin[1]
    pays = share >= LAWSON_DRIFT_SHARE and cap_ratio >= LAWSON_CAP_OVER_BOUND
    method = "lawson-rk4-pi" if exact_drift_ok and pays else "rk4-pi"
    status(
        f"stepper auto: {method} (drift is {100 * share:.0f}% of the CFL bound, "
        f"step cap is {cap_ratio:.1f}x the bound step)"
        + ("" if exact_drift_ok or not pays else "; lawson-rk4-pi would pay but "
           "needs the whole Hermite axis on one device and uniform moments, so "
           "this run's steps differ from a serial auto run")
    )  # fmt: skip
    return replace(cfg, time=replace(cfg.time, method=method))


def _nonlinear_cfl_margin(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    *,
    Nl: int,
    Nm: int,
    skipped: list[str] | None = None,
) -> tuple[float, float, np.ndarray] | None:
    """Estimate the no-diamagnetic-drive CFL bound of the explicit terms.

    Every IMEX method steps streaming implicitly; a fixed explicit step adds the
    hypercollisions and the end absorber. If their estimate fails, the reason goes
    to ``skipped`` and the analytic bound is kept; without ``skipped`` there is no
    margin.
    """

    from gkx.geometry import ensure_flux_tube_geometry_data
    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.nonlinear.policies import (
        max_hypercollision_rate,
        measured_streaming_frequency,
    )
    from gkx.parallel.integrators import mesh_streaming_operator
    from gkx.solvers.time_explicit import _linear_frequency_bound

    try:
        geom = ensure_flux_tube_geometry_data(ctx.geom, ctx.grid.z)
        omega = np.asarray(
            _linear_frequency_bound(
                ctx.grid, geom, ctx.params, Nl, Nm, include_diamagnetic_drive=False
            ),
            dtype=float,
        )
        explicit = str(cfg.time.method) not in {"imex", *IMEX_CHAIN_METHODS}
        omega[2] *= explicit
    except Exception:
        return None
    hyper = 0.0 if cfg.time.collision_split else float(ctx.terms.hypercollisions)
    absorber = float(ctx.terms.end_damping) != 0.0
    if cfg.time.fixed_dt and explicit and (absorber or hyper != 0.0):
        try:  # without the estimate the analytic bound is still a margin
            cache = build_linear_cache(ctx.grid, geom, ctx.params, Nl=Nl, Nm=Nm)
            omega[2] = max(
                omega[2],
                measured_streaming_frequency(
                    ctx.params, cache, nl=Nl, nm=Nm, hypercollisions=hyper,
                    absorber_vs=float(omega[2]), absorber_only=True,
                    mesh_operator=mesh_streaming_operator(ctx.G0),
                ),
            )  # fmt: skip
            omega[2] = max(omega[2], max_hypercollision_rate(ctx.params, cache, hyper))
        except Exception as exc:
            if skipped is None:
                return None
            skipped.append(f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}")
    if str(cfg.time.method) in LAWSON_METHODS:  # the drift is advanced exactly
        omega[:2] = 0.0
    wmax = float(np.sum(omega))
    if not np.isfinite(wmax) or wmax <= 0.0:
        return None
    cfl_fac = resolve_nonlinear_cfl_fac(str(cfg.time.method), cfg.time.cfl_fac, Nl * Nm)
    bound = cfl_fac * float(cfg.time.cfl) / wmax
    return bound, float(ctx.dt) / bound, omega


def _report_nonlinear_cfl_margin(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    *,
    Nl: int,
    Nm: int,
    status: Callable[[str], None],
) -> float | None:
    """Report the CFL margin because fixed steps bypass adaptive enforcement.

    Keep unsafe deck choices visible in logs; return the analytic CFL frequency.
    """

    skipped: list[str] = []
    margin = _nonlinear_cfl_margin(cfg, ctx, Nl=Nl, Nm=Nm, skipped=skipped)
    if margin is None:
        return None
    bound, ratio, omega = margin
    total = float(np.sum(omega))
    status(
        f"CFL margin: dt={ctx.dt:.4g} bound={bound:.4g} ratio={ratio:.2f}x "
        f"(streaming {100.0 * float(omega[2]) / total:.0f}% of the bound)"
        + "".join(
            f"; streaming-frequency estimate not run ({s}), analytic bound"
            for s in skipped
        )
    )
    if skipped and bool(cfg.time.fixed_dt):
        warnings.warn(
            f"the measured streaming frequency (end absorber amplified by the field "
            f"solve) could not be computed ({skipped[0]}); the fixed-step CFL margin "
            f"uses the analytic bound {bound:.4g}, which can be too large",
            RuntimeWarning,
            stacklevel=2,
        )
    if not bool(cfg.time.fixed_dt) or ratio <= FIXED_DT_CFL_WARN_RATIO:
        return total
    warnings.warn(
        f"fixed dt={ctx.dt:.4g} is {ratio:.2f}x the explicit CFL bound "
        f"{bound:.4g} for this case (max linear frequency {total:.4g}, of which "
        f"parallel streaming is {float(omega[2]):.4g}). fixed_dt = true means "
        "nothing reduces the step; the run raises when the free energy grows "
        "faster than a stable step allows or turns non-finite. Reduce dt below "
        f"{bound:.3g}, or lower Nm: the streaming bound scales as sqrt(Nm)",
        RuntimeWarning,
        stacklevel=2,
    )
    return total


def _run_chunked_diagnostics(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    method: str | None,
    status: Callable[[str], None],
    stop_condition: Callable[[Any, Any, bool], dict[str, Any]] | None,
    rhs_factory: Callable[..., Any] | None = None,
    compile_cache: dict[Any, Any] | None = None,
    controller: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any, Any, dict[str, Any] | None]:
    """Run adaptive chunks or fixed-step saturation checks within the hard cap."""

    step_capped = not ctx.adaptive_chunked
    step_bound = ctx.dt if cfg.time.fixed_dt else float(cfg.time.dt_max or ctx.dt)
    chunk_steps = min(ctx.steps, cfg.time.chunk_steps or 128)
    G_chunk = ctx.G0
    steps_left = ctx.steps
    compile_cache = {} if compile_cache is None else compile_cache
    # Chain IMEX retunes its fixed factor between chunks.
    imex = ctx.adaptive_chunked and (method or cfg.time.method) in IMEX_CHAIN_METHODS
    if imex and ARS_TABLEAUX[method or cfg.time.method][4] is None:
        raise ValueError(
            "imex-ars3 has no embedded error estimate for fixed_dt = false: "
            "set fixed_dt = true or use imex-ark3"
        )
    control = {} if controller is None else controller
    control |= {
        "dt": min(ctx.dt, float(cfg.time.dt_max or ctx.dt)),
        "next_dt": jnp.asarray(ctx.dt_restart or 0.0, dtype=jnp.real(ctx.G0).dtype),
        "cfl_scale": 1.0,
        "growth": ctx.growth,
    }
    continue_pi = not cfg.time.fixed_dt and (method or cfg.time.method).endswith(
        "rk4-pi"
    )
    if imex:
        chunk_steps = cfg.time.chunk_steps or 32
    # N steps of at most step_bound reach N * step_bound only with the last one: the
    # count alone ends the run, because the rounded clock can be early by a step or
    # more. Only the rk4-pi methods without dt_max take longer steps.
    count_ends = step_capped and (cfg.time.dt_max is not None or not continue_pi)

    def integrate(G: Any, kwargs: dict[str, Any]) -> Any:
        if imex and "op" in control:
            for key, prepared in compile_cache.items():
                compile_cache[key] = prepared.with_chain(control["op"])
        if rhs_factory is not None:
            kwargs["_rhs_factory"] = rhs_factory
        if continue_pi or rhs_factory is not None:
            out, control["next_dt"] = _continue_nonlinear_diagnostics(
                G,
                ctx.grid,
                ctx.geom,
                ctx.params,
                initial_dt=control["next_dt"] if continue_pi else None,
                **kwargs,
            )
        else:
            out = integrate_nonlinear_explicit_diagnostics_state(
                G, ctx.grid, ctx.geom, ctx.params, **kwargs
            )
        if imex and "op" not in control:
            prepared = next(iter(compile_cache.values()))
            op = prepared.chain
            rate = bracket_cfl_rate(
                ctx.grid,
                ctx.params,
                prepared.cache,
                compressed_real_fft=bool(cfg.time.compressed_real_fft),
                real_dtype=jnp.real(jnp.asarray(G)).dtype,
                laguerre_velocity_max_fn=_laguerre_velocity_max,
            )
            control["op"] = op
            control["ctl"] = ImexDtControl(
                op, rate, dt_max=float(cfg.time.dt_max or 1.0), cfl=cfg.time.cfl
            )
        return out

    def run_chunk(chunk_show_progress: bool, remaining_time: float):
        nonlocal G_chunk, steps_left
        steps_now = min(chunk_steps, steps_left) if step_capped else chunk_steps
        dt_cap = control["dt"] if imex else float(cfg.time.dt_max or ctx.dt)
        # A horizon must never clip a chain step (it advances its factor's dt): a
        # chunk that would cross t_max takes whole steps to the first at or past it.
        crossing = imex and remaining_time < steps_now * dt_cap
        if crossing:
            steps_now = max(1, int(np.ceil(remaining_time / dt_cap - 1e-9)))
        kwargs = _diagnostic_kwargs(
            cfg,
            ctx,
            policy,
            steps=steps_now,
            method=method,
            sample_stride=1,
            diagnostics_stride=1,
            fixed_dt=bool(cfg.time.fixed_dt) or imex,
            show_progress=chunk_show_progress,
        )
        if crossing or count_ends:
            kwargs["time_horizon"] = float("inf")  # never clips a step
        else:
            kwargs["time_horizon"] = remaining_time
        kwargs["compile_cache"] = compile_cache
        kwargs["land_on_horizon"] = step_capped and not imex
        kwargs["cfl_fac"] *= control["cfl_scale"]
        next_dt = control["next_dt"]
        while True:
            if imex:
                kwargs["dt"] = control["dt"]
            t_chunk, diag_chunk, G_next, fields_next = integrate(G_chunk, kwargs)
            ok = bool(jnp.isfinite(G_next).all())
            if not imex:
                ok = ok and not _chunk_runaway(np.asarray(diag_chunk.Wg_t))
                control["growth"] = validate_runtime_growth(
                    diag_chunk, ctx.gamma_max, before=control["growth"]
                )
                if ok or cfg.time.fixed_dt:
                    break
                if control["cfl_scale"] <= CFL_RETRY_FLOOR:
                    warnings.warn(
                        "explicit chunk still unstable at the smallest cfl_fac "
                        f"{kwargs['cfl_fac']:.3g}; the result is unreliable",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    break
                control["cfl_scale"] *= 0.5  # redo the chunk at half the CFL factor
                kwargs["cfl_fac"] *= 0.5
                warnings.warn(
                    f"explicit chunk unstable; cfl_fac halved to {kwargs['cfl_fac']:.3g}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                control["next_dt"] = jnp.zeros_like(
                    next_dt
                )  # re-derive dt at the new CFL
                continue
            if ok:  # an end-of-chunk error estimate far over rtol: unstable
                dt_new = control["ctl"].propose(control["op"], G_next)
                ok = control["ctl"].last["err"] < 30.0
            if ok:
                break
            control["dt"] *= 0.5  # reject: redo the chunk at half the step
            control["op"] = refactor_chain_implicit_linear(
                control["op"], control["dt"], free=True
            )
        if imex:
            control["op"] = control["ctl"].retune(control["op"], dt_new)
            control["dt"] = float(control["op"].dt)
            status(
                "imex dt {:.3g} (error bound {dt_err:.3g}, CFL bound {dt_cfl:.3g}; "
                "bracket {bracket:.3g}, remainder {remainder:.3g})".format(
                    control["dt"], **control["ctl"].last
                )
            )
        G_chunk = G_next
        steps_left -= steps_now
        return t_chunk, diag_chunk, G_next, fields_next

    progress = getattr(status, "update", None)
    # Progress lines report the detector's verdict even when the run is not set
    # to stop at saturation.
    monitor = _saturation_check(cfg, ctx.saturation_axis) if progress else None
    check = stop_condition or monitor

    step_end, t_max = step_bound * ctx.steps, float(cfg.time.t_max)
    ended_early = 0  # steps taken by a run that reached step_bound * steps first

    def loop_stop(t: Any, q: Any, final: bool) -> dict[str, Any]:
        nonlocal ended_early
        if final and step_capped and len(t) < ctx.steps:
            ended_early = len(t)
        # Exhausting the step budget ends the run, short of step_bound * steps.
        final = final or (step_capped and steps_left <= 0)
        decision = {} if check is None else check(t, q, final)
        saturated = stop_condition is not None and bool(decision.get("saturated"))
        return {**decision, "stop": saturated or final}

    chunk_result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=run_chunk,
        t_max=float("inf") if count_ends else step_end if step_capped else t_max,
        chunk_steps=chunk_steps,
        label="nonlinear",
        show_progress=policy.show_progress,
        status_callback=status,
        diagnostics_stride=max(policy.sample_stride, policy.diagnostics_stride, 1),
        diagnostics_interval=cfg.time.diagnostics_interval,
        time_offset=0.0 if ctx.progress is None else ctx.progress[0],
        progress_t_max=ctx.progress[1]
        if ctx.progress is not None
        else (step_end if step_capped else t_max),
        progress=progress,
        monitor=monitor,
        # Opt-in disk spill for runs whose strided diagnostics still outgrow host
        # RAM. Off by default because it trades wall time for peak memory; set
        # GKX_CHUNK_SPILL_DIR to a path to turn it on.
        spill_dir=_chunk_spill_dir(),
        stop_condition=loop_stop if step_capped or stop_condition else None,
    )
    if ended_early:
        warnings.warn(
            f"the run took {ended_early} of steps = {ctx.steps} steps: it reached "
            f"steps * dt = {step_end:.6g} from its start. Set [time] "
            "dt_max above any step it takes to run all steps, or leave out steps and "
            "set [time] t_max to choose the end time.",
            RuntimeWarning,
            stacklevel=2,
        )
    diag = chunk_result.diagnostics
    return (
        jnp.asarray(diag.t),
        diag,
        chunk_result.state,
        chunk_result.fields,
        chunk_result.stop_decision if stop_condition else None,
    )


def _chunk_spill_dir() -> Path | None:
    """Resolve machine-specific diagnostic spilling independently of the case."""

    raw = os.environ.get("GKX_CHUNK_SPILL_DIR", "").strip()
    return Path(raw) if raw else None


def _run_diagnostics(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    method: str | None,
    status: Callable[[str], None],
    rhs_factory: Callable[..., Any] | None = None,
    controller: dict[str, Any],
) -> tuple[Any, Any, Any, Any, dict[str, Any] | None]:
    status(
        f"integrator={method or cfg.time.method} sample_stride={policy.sample_stride} "
        f"diagnostics_stride={policy.diagnostics_stride} laguerre_mode={policy.laguerre_mode}"
    )
    stop_condition = _saturation_stop_condition(cfg, ctx, policy)
    # Every adaptive run takes the chunk loop, so a progress reporter changes neither
    # its steps nor its end. A collision interval needs the single fixed-step scan.
    if cfg.time.collision_interval == 1 and (
        not cfg.time.fixed_dt
        or stop_condition is not None
        or cfg.time.chunk_steps is not None
        or cfg.time.diagnostics_interval is not None
        or ctx.progress is not None
        or hasattr(status, "update")
    ):
        if stop_condition is not None:
            status(
                "run_to=saturation: physical-time heat-flux saturation "
                f"(t_min={cfg.time.saturation_t_min or 'auto'}, "
                f"rel_sem<={float(cfg.time.saturation_rel_sem):.6g})"
            )
        return _run_chunked_diagnostics(
            cfg,
            ctx,
            policy,
            method=method,
            status=status,
            stop_condition=stop_condition,
            rhs_factory=rhs_factory,
            controller=controller,
        )
    status(
        f"running nonlinear diagnostics integrator over {ctx.steps} steps with dt={ctx.dt:.6g}"
    )
    kwargs = _diagnostic_kwargs(
        cfg,
        ctx,
        policy,
        steps=ctx.steps,
        method=method,
        sample_stride=policy.sample_stride,
        diagnostics_stride=policy.diagnostics_stride,
        fixed_dt=bool(cfg.time.fixed_dt),
        show_progress=policy.show_progress,
    )
    if rhs_factory is None and (method or cfg.time.method).endswith("rk4-pi"):
        (t, diag, G_final, fields_final), controller["next_dt"] = (
            _continue_nonlinear_diagnostics(
                ctx.G0,
                ctx.grid,
                ctx.geom,
                ctx.params,
                initial_dt=jnp.asarray(
                    ctx.dt_restart or 0.0, dtype=jnp.real(ctx.G0).dtype
                ),
                compile_cache={},
                **kwargs,
            )
        )
    elif rhs_factory is None:
        t, diag, G_final, fields_final = integrate_nonlinear_explicit_diagnostics_state(
            ctx.G0,
            ctx.grid,
            ctx.geom,
            ctx.params,
            **kwargs,
        )
    else:
        t, named_diag, G_final, fields_final = prepare_nonlinear_explicit_diagnostics(
            ctx.G0, ctx.grid, ctx.geom, ctx.params, _rhs_factory=rhs_factory, **kwargs
        ).run()
        if named_diag is None:
            raise RuntimeError("named diagnosed integration requires diagnostics")
        diag = named_diag
    validate_finite_runtime_diagnostics(diag, label="fixed-step nonlinear run")
    controller["growth"] = validate_runtime_growth(
        diag, ctx.gamma_max, before=ctx.growth
    )
    return t, diag, G_final, fields_final, None


def _result(
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    t: Any,
    diagnostics: Any,
    fields: Any,
    state: Any,
    summarize_fields: bool,
    saturation: dict[str, Any] | None = None,
) -> RuntimeNonlinearResult:
    return build_runtime_nonlinear_result(
        t=np.asarray(t),
        diagnostics=diagnostics,
        fields=fields,
        state=host_copy(state) if policy.return_state else None,
        state_shape=tuple(state.shape),
        ky_selected=float(np.asarray(ctx.grid.ky[ctx.ky_index])),
        kx_selected=float(np.asarray(ctx.grid.kx[ctx.kx_index])),
        summarize_fields=summarize_fields,
        saturation=saturation,
    )


def _run_final_state(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    status: Callable[[str], None],
) -> tuple[RuntimeNonlinearResult, Any]:
    status(
        "diagnostics disabled; running final-state nonlinear integrator over "
        f"{ctx.steps} steps with dt={ctx.dt:.6g}"
    )
    time_cfg = replace(
        cfg.time,
        dt=ctx.dt,
        t_max=ctx.dt * ctx.steps,
        laguerre_nonlinear_mode=policy.laguerre_mode,
    )
    request = solve_stats_request(time_cfg.method, kind="nonlinear")
    options = dict(terms=ctx.terms, show_progress=policy.show_progress, **request)
    G_final, fields, *extra = integrate_nonlinear_from_config(
        ctx.G0, ctx.grid, ctx.geom, ctx.params, time_cfg, **options
    )
    fields = tree_util.tree_map(lambda value: value[-1], fields)
    solve = checked_solve_summary(extra, request, label="nonlinear IMEX run")
    status("completed nonlinear final-state integration")
    result = _result(
        ctx,
        policy,
        t=np.asarray([]),
        diagnostics=None,
        fields=fields,
        state=G_final,
        summarize_fields=True,
    )
    return (result if solve is None else replace(result, implicit_solve=solve)), G_final


def _diagnostic_run_result(
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    t: Any,
    diagnostics: Any,
    fields: Any,
    state: Any,
    saturation: dict[str, Any] | None,
    status: Callable[[str], None],
) -> RuntimeNonlinearResult:
    if policy.diagnostics_on:
        status(f"completed nonlinear run with {int(np.asarray(t).size)} saved samples")
    elif fields is None:
        raise RuntimeError("nonlinear runtime did not produce final fields")
    else:
        status("diagnostics disabled; returning final nonlinear field summary")
    return _result(
        ctx,
        policy,
        t=t if policy.diagnostics_on else np.asarray([]),
        diagnostics=diagnostics if policy.diagnostics_on else None,
        fields=fields,
        state=state,
        summarize_fields=not policy.diagnostics_on,
        saturation=saturation if policy.diagnostics_on else None,
    )


def _run_sheared(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    status: Callable[[str], None],
) -> tuple[RuntimeNonlinearResult, Any]:
    """Integrate with the equilibrium ExB shear ``[physics] exb_shear``.

    Shearing coordinates, rk2/rk3/imex (other methods run rk3). The run records
    time and heat flux, goes to ``t_max`` and does not stop at saturation.
    Adaptive steps run in fixed-size chunks. A restart (``[init] init_file``,
    set by the artifact layer from ``[output] restart``) enters through ``ctx.G0``
    and the shearing time restarts at 0.
    """

    if cfg.time.collision_split:
        raise NotImplementedError("exb_shear does not support collision_split")
    method = cfg.time.method if cfg.time.method in ("rk2", "rk3", "imex") else "rk3"
    fixed, t_max = bool(cfg.time.fixed_dt), float(cfg.time.t_max)
    status(f"ExB shear {cfg.physics.exb_shear:.6g} v_ti/a, {method}, fixed_dt={fixed}")
    run = partial(
        integrate_nonlinear_sheared_transport,
        grid=ctx.grid,
        geom=ctx.geom,
        params=ctx.params,
        shear_rate=cfg.physics.exb_shear,
        method=method,
        terms=ctx.terms,
        compressed_real_fft=bool(cfg.time.compressed_real_fft),
        flux_scale=float(cfg.normalization.flux_scale),
        differentiable=False,
        fixed_dt=fixed,
        dt_min=float(cfg.time.dt_min),
        dt_max=cfg.time.dt_max,
        cfl=float(cfg.time.cfl),
        cfl_fac=resolve_nonlinear_cfl_fac(
            method, cfg.time.cfl_fac, int(ctx.G0.shape[-5] * ctx.G0.shape[-4])
        ),
    )
    state, times, flux, t, dt = ctx.G0, [], [], 0.0, ctx.dt
    progress, steps_left = getattr(status, "update", None), ctx.steps
    while t < t_max * (1.0 - 1.0e-9) and (not fixed or steps_left > 0):
        steps_now = min(256, steps_left) if fixed else 256
        trace = run(state, dt=dt, steps=steps_now, initial_time=t, initial_dt=dt)
        steps_left -= steps_now
        state = trace.final_state
        times.append(np.asarray(trace.time))
        flux.append(np.asarray(trace.heat_flux))
        t = float(times[-1][-1])
        dt = float(np.diff(times[-1][-2:])[0]) if times[-1].size > 1 else dt
        if progress:
            progress(t, t_max, np.atleast_1d(flux[-1][-1]))
    t_arr = np.concatenate(times)
    q_s = np.concatenate(flux).reshape(t_arr.size, -1)
    zeros: dict[str, Any] = dict.fromkeys(
        (
            "gamma_t",
            "omega_t",
            "Wg_t",
            "Wphi_t",
            "Wapar_t",
            "particle_flux_t",
            "energy_t",
        ),
        np.zeros_like(t_arr),
    )
    diag = SimulationDiagnostics(
        t=t_arr,
        dt_t=np.gradient(t_arr),
        dt_mean=np.asarray(np.mean(np.diff(t_arr, prepend=0.0))),
        heat_flux_t=q_s.sum(axis=-1),
        heat_flux_species_t=q_s,
        particle_flux_species_t=np.zeros_like(q_s),
        turbulent_heating_t=np.zeros_like(t_arr),
        turbulent_heating_species_t=np.zeros_like(q_s),
        **zeros,
    )
    validate_finite_runtime_diagnostics(diag, label="sheared nonlinear run")
    result = _result(
        ctx,
        replace(policy, diagnostics_on=True),
        t=t_arr,
        diagnostics=diag,
        fields=None,
        state=state,
        summarize_fields=False,
    )
    return result, state


def _run_once(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    method: str | None,
    status: Callable[[str], None],
    rhs_factory: Callable[..., Any] | None = None,
) -> tuple[RuntimeNonlinearResult, Any]:
    if cfg.physics.exb_shear != 0.0:
        return _run_sheared(cfg, ctx, policy, status)
    if (
        not policy.requires_diagnostic_path
        and cfg.time.fixed_dt
        and cfg.time.method not in IMEX_CHAIN_METHODS
    ):
        result, G_final = _run_final_state(cfg, ctx, policy, status=status)
        return replace(result, integrator=cfg.time.method), G_final
    _reject_unsupported_config_collision_operator(
        cfg.time, "nonlinear diagnostic", remedy="[time] diagnostics = false"
    )

    if str(cfg.time.state_sharding or "none").lower() not in {"none", "off"}:
        raise ValueError(
            "state_sharding needs a fixed step and diagnostics off, and every device "
            "still does the whole step; [parallel] auto = true divides the work"
        )
    used, first = method or cfg.time.method, ctx
    controller: dict[str, Any] = {}
    while True:
        try:
            t, diag, G_final, fields_final, saturation = _run_diagnostics(
                cfg,
                first,
                policy,
                method=used,
                status=status,
                rhs_factory=rhs_factory,
                controller=controller,
            )
            break
        except ValueError as exc:
            if "implicit factor residual" not in str(exc) or cfg.time.fixed_dt:
                raise
            # The factor is built at the first step, the deck's dt, not at the step
            # the controller settles on: retry smaller before leaving the stepper.
            if first.dt > ctx.dt / 16:
                first = replace(first, dt=first.dt / 4)
                status(f"{used} refused ({exc}); retrying at dt={first.dt:.3g}")
                continue
            message = f"{used} refused ({exc}); using rk4-pi"
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            status(message)
            used, first = "rk4-pi", ctx
    result = _diagnostic_run_result(
        ctx,
        policy,
        t=t,
        diagnostics=diag,
        fields=fields_final,
        state=G_final,
        saturation=saturation,
        status=status,
    )
    if not cfg.time.fixed_dt and used.endswith("rk4-pi") and "next_dt" in controller:
        result = replace(result, dt_next=float(controller["next_dt"]))
    return replace(result, integrator=used, growth=controller.get("growth")), G_final


def _mesh_refusal(cfg, ctx, policy, method) -> list[str]:
    """The settings that sent a species x Hermite request to whole-state placement.

    Mirrors ``_run_sharded``: with diagnostics on or an adaptive dt only the
    policy check can refuse; with neither, the final-state check can too."""
    t, (nl, nm), m = cfg.time, ctx.G0.shape[1:3], method or cfg.time.method
    name = "rk4-pi" if t.method == "auto" else t.method
    why = [w for w, bad in (
        ("a fixed mode", policy.fixed_mode_on), ("a source", policy.source_on),
        ("checkpoint", t.checkpoint), ("collision_split", t.collision_split),
        ("state_sharding", t.state_sharding), (f"method='{m}'", m != t.method),
        (f"method='{t.method}'", name not in {"rk2", "rk3", "rk4", "sspx3", "rk4-pi"}),
        ("per-species Nl/Nm or closure", any(
            sp.Nl not in (None, nl) or sp.Nm not in (None, nm)
            or sp.hermite_closure != "hypercollision" for sp in cfg.species if sp.kinetic)),
        ("collisions with nu != 0", float(ctx.terms.collisions) != 0.0
            and bool(np.any(np.asarray(ctx.params.nu) != 0.0))),
    ) if bad]  # fmt: skip
    if not _supports_species_hermite_policy(
        cfg, policy, method=method, moments=(nl, nm), params=ctx.params, terms=ctx.terms
    ):
        return why or ["a setting the named mesh does not run"]
    if policy.diagnostics_on or not t.fixed_dt:
        return []  # the named diagnostic route ran
    final = [w for w, bad in (
        (f"method='{t.method}' (use a fixed-step method)", t.method in {"auto", "rk4-pi"}),
        (f"run_to='{t.run_to}' (set 't_max')", str(t.run_to).strip().lower() != "t_max"),
    ) if bad]  # fmt: skip
    return final if not _supports_species_hermite_final_state(cfg, policy) else []


def _run_sharded(
    cfg: RuntimeConfig,
    ctx: _RunContext,
    policy: _DiagnosticPolicy,
    *,
    method: str | None,
    status: Callable[[str], None],
    plan: NonlinearParallelPlan,
    prepare: Callable[..., Any] | None = None,
) -> Any:
    """Run the sharded nonlinear route and check it against the serial answer."""

    if plan.axis == "species_hermite":
        plan = resolve_species_hermite_mesh(ctx.G0, plan)
    status(f"routing nonlinear run through {plan.describe()}")
    if (
        (prepare is None or policy.diagnostics_on)
        and (policy.diagnostics_on or not cfg.time.fixed_dt)
        and plan.axis == "species_hermite"
        and _supports_species_hermite_policy(
            cfg,
            policy,
            method=method,
            moments=ctx.G0.shape[1:3],
            params=ctx.params,
            terms=ctx.terms,
        )
    ):
        rhs_factory = partial(
            _species_hermite_diagnostic_rhs,
            plan=plan,
            compressed_real_fft=cfg.time.compressed_real_fft,
            laguerre_mode=policy.laguerre_mode,
        )
        status("using named species-Hermite RHS with production post-step diagnostics")
        if prepare is not None:
            if plan.strict_identity:
                raise ValueError("parallel preparation requires strict_identity=False")
            return prepare(_rhs_factory=rhs_factory)
        result, sharded_state = _run_once(
            cfg, ctx, policy, method=method, status=status, rhs_factory=rhs_factory
        )
    else:
        named = _integrate_species_hermite_final_state(
            cfg, ctx, policy, method=method, plan=plan, status=status, prepare=prepare
        )
        if prepare is not None:
            if named is None:
                raise ValueError("unsupported fixed-step parallel preparation policy")
            return named
        if named is None:
            if plan.axis == "species_hermite":
                why = (
                    ", ".join(_mesh_refusal(cfg, ctx, policy, method))
                    or "these settings"
                )
                warnings.warn(
                    f"[parallel] asked for the species x Hermite mesh, but {why} route "
                    "the run to whole-state placement (correct, not the mesh)",
                    RuntimeWarning,
                    stacklevel=2,
                )
            status(
                "using whole-state placement; named collectives do not support these settings"
            )
            placed = shard_nonlinear_state(ctx.G0, plan)
            if (
                plan.axis == "species_hermite"
                and plan.mesh_shape[1] > 1
                and all(d.platform == "cpu" for d in plan.devices)
            ):
                # XLA:CPU lays out an SPMD all-gather on a non-leading axis with that
                # axis major, tripping fft_thunk (IsMonotonicWithDim0Major) on JAX 0.10.
                placed = jax.device_put(
                    host_copy(placed),
                    NamedSharding(placed.sharding.mesh, PartitionSpec()),
                )
            sharded_ctx = replace(ctx, G0=placed)
            result, sharded_state = _run_once(
                cfg, sharded_ctx, policy, method=method, status=status
            )
        else:
            sharded_state, fields = named
            result = _result(
                ctx,
                policy,
                t=np.asarray([]),
                diagnostics=None,
                fields=fields,
                state=sharded_state,
                summarize_fields=True,
            )
    if not plan.strict_identity:
        status("parallel strict_identity=false; skipping the serial identity gate")
        return result
    status("verifying sharded nonlinear identity against the serial route")
    whole = jnp.asarray(host_copy(ctx.G0))
    serial_result, serial_state = _run_once(
        cfg, replace(ctx, G0=whole), policy, method=method, status=status
    )
    assert_nonlinear_parallel_identity(
        serial_state=serial_state,
        sharded_state=sharded_state,
        serial_diagnostics=serial_result.diagnostics,
        sharded_diagnostics=result.diagnostics,
        plan=plan,
    )
    status("sharded nonlinear identity gate passed")
    return result


def prepare(case: RuntimeConfig, **options: Any) -> Any:
    """Prepare a reusable compiled nonlinear simulation; see its class docstring.

    With ``steps=N`` it takes exactly ``N`` steps; unlike ``solve(steps=N)``, an
    adaptive run does not also end at ``N * dt_max`` (``dt`` if unset).
    """
    if not case.physics.nonlinear:
        raise ValueError("prepare currently requires nonlinear physics")
    diagnostics = options.pop("diagnostics", True)
    if diagnostics is not True and (
        diagnostics is not False or case.parallel.strategy == "serial"
    ):
        raise ValueError("prepare requires diagnostics=True")
    return run_runtime_nonlinear(
        case, diagnostics=diagnostics, prepare_only=True, **options
    )


def run_runtime_nonlinear(
    cfg: RuntimeConfig,
    *,
    ky_target: float | None = None,
    kx_target: float | None = None,
    Nl: int | None = None,
    Nm: int | None = None,
    dt: float | None = None,
    steps: int | None = None,
    method: str | None = None,
    sample_stride: int | None = None,
    diagnostics_stride: int | None = None,
    laguerre_mode: str | None = None,
    diagnostics: bool | None = None,
    resolved_diagnostics: bool = True,
    return_state: bool = False,
    show_progress: bool = False,
    status_callback: Callable[[str], None] | None = None,
    prepare_only: bool = False,
    initial_state: Any = None,
    initial_dt: float | None = None,
    _progress: tuple[float, float] | None = None,
    _saturation_axis: tuple[float, float] | None = None,
    _growth: Any = None,
    _auto_place_untuned: bool = False,
    warn_resolution: bool = True,
) -> Any:
    """Run a nonlinear point using the unified runtime config path.

    ``steps`` replaces ``t_max``: the run ends after ``steps`` steps, rejected
    ones included; an adaptive run also ends at ``steps * dt_max`` (``dt`` if
    unset) if it gets there first. With ``exb_shear`` ``t_max`` still applies,
    checked every 256 steps, and an adaptive run ignores ``steps``.

    ``initial_state`` replaces the initial condition with a state held in
    memory, as the checkpoint loop passes one chunk's end to the next.

    ``prepare_only`` returns the compiled prepared simulation instead (the
    :func:`prepare` path). ``ky_target``, ``kx_target``, ``Nl`` and ``Nm`` default to the deck's
    ``[run]`` block, then to 0.3 and the runtime fallback.
    """

    enable_persistent_compilation_cache()
    ky_target = cfg.run.ky or 0.3 if ky_target is None else ky_target
    kx_target = cfg.run.kx if kx_target is None else kx_target
    if method is not None:
        cfg = replace(cfg, time=replace(cfg.time, method=method))
    cfg, Nl, Nm = _resolve_runtime_hl_dims(cfg, Nl=Nl, Nm=Nm, nonlinear=True)
    refuse_spectral_laguerre(laguerre_mode or cfg.time.laguerre_nonlinear_mode, Nl)
    if status_callback is not None:
        status_callback("building runtime geometry")

    # Resolved before any geometry or grid work so an unroutable [parallel]
    # request fails immediately instead of after a long serial run.
    plan = resolve_nonlinear_parallel_plan(cfg.parallel)
    if cfg.physics.exb_shear != 0.0 and (prepare_only or plan is not None):
        raise NotImplementedError("exb_shear runs through gkx.solve on one device")
    if np.size(cfg.physics.zonal_flow) and plan is not None:
        raise NotImplementedError("zonal_flow does not support [parallel] sharding")
    status = (
        status_callback
        if status_callback is not None
        else (ProgressReporter() if show_progress else lambda _message: None)
    )
    policy = _diagnostic_policy(
        cfg,
        diagnostics=diagnostics,
        sample_stride=sample_stride,
        diagnostics_stride=diagnostics_stride,
        laguerre_mode=laguerre_mode,
        resolved_diagnostics=resolved_diagnostics,
        return_state=return_state,
        show_progress=show_progress,
    )
    if (
        policy.requires_diagnostic_path
        or not cfg.time.fixed_dt
        or cfg.time.method in IMEX_CHAIN_METHODS
        or cfg.physics.exb_shear != 0.0
        or prepare_only
        or plan is not None
    ):
        # Only the final-state fixed-step run carries a moment operator; refuse
        # rather than run Lenard-Bernstein under its label.
        _reject_unsupported_config_collision_operator(
            cfg.time,
            "nonlinear diagnostic, adaptive, IMEX chain, sheared or sharded",
            remedy="[time] diagnostics = false, fixed_dt = true, an explicit method",
        )
    ctx, cfg = _prepare_context(
        cfg,
        ky_target=ky_target,
        kx_target=kx_target,
        Nl=Nl,
        Nm=Nm,
        dt=dt,
        steps=steps,
        status=status,
        show_progress=show_progress,
        plan=plan,
        untuned=policy if _auto_place_untuned else None,
    )
    if steps is not None and cfg.physics.exb_shear != 0.0 and not cfg.time.fixed_dt:
        warnings.warn(
            "steps is ignored with exb_shear and an adaptive step. The run checks "
            f"t_max = {cfg.time.t_max:.6g} only after each 256-step block and can "
            "overshoot it.",
            RuntimeWarning,
            stacklevel=2,
        )
    plan = ctx.placement
    mesh = plan if plan is not None and plan.axis == "species_hermite" else None
    if warn_resolution:
        warn_below_minimum_resolution(
            Nl=Nl,
            Nm=Nm,
            Nz=int(ctx.grid.z.size),
            moments=getattr(ctx.params, "moments", None),
        )
    if method == "auto":
        method = cfg.time.method
    ctx = replace(
        ctx, progress=_progress, saturation_axis=_saturation_axis, growth=_growth
    )
    if initial_state is not None:  # a restart is placed like the initial condition
        dtype = ctx.G0.dtype
        G0 = (
            jnp.asarray(initial_state, dtype=dtype)
            if mesh is None
            else shard_nonlinear_state(host_copy(initial_state).astype(dtype), mesh)
        )
        ctx = replace(ctx, G0=G0)
    if initial_dt is not None:
        ctx = replace(ctx, dt_restart=initial_dt)
    if cfg.time.collision_interval != 1 and (
        not cfg.time.fixed_dt
        or not policy.requires_diagnostic_path
        or cfg.time.chunk_steps is not None
        or cfg.time.diagnostics_interval is not None
        or str(cfg.time.run_to).strip().lower() != "t_max"
        or ctx.progress is not None
        or plan is not None
        or cfg.time.state_sharding is not None
    ):
        raise ValueError(
            "collision_interval other than 1 requires a single fixed-step diagnostic scan"
        )
    if not policy.diagnostics_on and (
        cfg.time.diagnostics_interval is not None or cfg.time.chunk_steps is not None
    ):
        raise ValueError(
            "chunk_steps and diagnostics_interval require nonlinear diagnostics"
        )
    status(
        f"nonlinear diagnostics={'on' if policy.diagnostics_on else 'off'} "
        f"fixed_mode={'on' if policy.fixed_mode_on else 'off'} source={cfg.expert.source}"
    )
    prepare_factory: Callable[..., Any] | None = None
    if prepare_only:
        if cfg.time.chunk_steps is not None and not ctx.adaptive_chunked:
            raise ValueError(
                "chunk_steps requires host chunked execution; prepare without it for a fixed window"
            )
        if _saturation_stop_condition(cfg, ctx, policy) is not None and steps is None:
            raise ValueError(
                "prepared execution cannot stop early at saturation: this deck "
                f"sets [time] run_to = {str(cfg.time.run_to).strip().lower()!r}, "
                "and a prepared simulation compiles one scan of a fixed length. "
                "Either pass an explicit length, gkx.prepare(case, steps=N), or "
                'set [time] run_to = "t_max" so the deck itself fixes it. '
                "Both give up saturation stopping for this object; run the case "
                "through gkx.solve or the CLI to keep it."
            )
        kwargs = _diagnostic_kwargs(
            cfg,
            ctx,
            policy,
            steps=min(ctx.steps, cfg.time.chunk_steps or 128)
            if ctx.adaptive_chunked
            else ctx.steps,
            method=method,
            sample_stride=1
            if ctx.adaptive_chunked or cfg.time.diagnostics_interval is not None
            else policy.sample_stride,
            diagnostics_stride=1
            if ctx.adaptive_chunked or cfg.time.diagnostics_interval is not None
            else policy.diagnostics_stride,
            fixed_dt=bool(cfg.time.fixed_dt),
            show_progress=show_progress,
        )
        if ctx.adaptive_chunked:
            kwargs["time_horizon"] = float(cfg.time.t_max)

        def prepare_window(**runtime_options):
            backend = prepare_nonlinear_explicit_diagnostics(
                ctx.G0, ctx.grid, ctx.geom, ctx.params, **kwargs, **runtime_options
            )
            if not ctx.adaptive_chunked:
                from gkx.workflows.runtime.diagnostic_arrays import (
                    _time_sample_runtime_diagnostics,
                )

                retain = (
                    None
                    if cfg.time.diagnostics_interval is None
                    else partial(
                        _time_sample_runtime_diagnostics,
                        interval=cfg.time.diagnostics_interval,
                    )
                )
                indices = None
                if cfg.time.fixed_dt and cfg.time.diagnostics_interval is not None:
                    from gkx.workflows.runtime.diagnostic_arrays import (
                        _physical_time_indices,
                    )

                    dtype = np.empty((), dtype=backend.initial_state.dtype).real.dtype
                    times = np.cumsum(np.full(ctx.steps, ctx.dt, dtype=dtype))
                    indices = tuple(
                        int(index)
                        for index in _physical_time_indices(
                            times, cfg.time.diagnostics_interval
                        )
                    )
                return replace(
                    backend,
                    _retention_interval=cfg.time.diagnostics_interval,
                    _retention_indices=indices,
                    _retain_diagnostics=retain,
                )
            cache = {
                (
                    min(ctx.steps, cfg.time.chunk_steps or 128),
                    False,
                    show_progress,
                ): backend
            }

            def run_to_horizon(initial_state, time_horizon):
                state = (
                    backend.initial_state if initial_state is None else initial_state
                )
                state = project_to_linked_cover(jnp.asarray(state), backend.cover_mask)
                config = (
                    cfg
                    if time_horizon is None
                    else replace(cfg, time=replace(cfg.time, t_max=float(time_horizon)))
                )
                return _run_chunked_diagnostics(
                    config,
                    replace(ctx, G0=state),
                    policy,
                    method=method,
                    status=status,
                    stop_condition=None,
                    rhs_factory=runtime_options.get("_rhs_factory"),
                    compile_cache=cache,
                )[:4]

            return replace(backend, _run_to_horizon=run_to_horizon)

        prepare_factory = prepare_window
    if plan is not None:
        return _run_sharded(
            cfg,
            ctx,
            policy,
            method=method,
            status=status,
            plan=plan,
            prepare=prepare_factory,
        )
    if prepare_factory is not None:
        return prepare_factory()
    return _run_once(cfg, ctx, policy, method=method, status=status)[0]


__all__ = [
    "prepare",
    "run_runtime_nonlinear",
]
