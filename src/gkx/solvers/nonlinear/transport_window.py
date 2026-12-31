"""Saturated-window heat flux and sheared-transport drivers for nonlinear runs."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable, Sequence
from gkx.config import method_error, resolve_nonlinear_cfl_fac
from gkx.core_grid import SpectralGrid, _gyrokinetic_moment_shape
from gkx.geometry import FluxTubeGeometryLike, ensure_flux_tube_geometry_data
from gkx.operators.collision import CollisionOperator, bind_collision_operator
from gkx.operators.fluxes import (
    heat_flux_species,
    heat_flux_total,
)
from gkx.operators.linear.cache_builder import (
    build_linear_cache,
    update_linear_cache_for_sheared_kx,
)
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.linked import (
    mask_supplied_state,
)
from gkx.operators.linear.params import LinearParams, _x64_enabled
from gkx.operators.moments import (
    fieldline_quadrature_weights,
)
from gkx.operators.nonlinear.policies import (
    _nonlinear_cfl_frequency_components,
    build_nonlinear_imex_operator,
    build_nonlinear_time_step_policy,
)
from gkx.operators.nonlinear.projection import (
    _make_hermitian_projector,
    advance_shearing_coordinates,
    hermitian_projector_for_signature,
    hermitian_projector_signature,
)
from gkx.operators.nonlinear.rhs import (
    nonlinear_em_term_cached_impl,
)
from gkx.solvers.linear.implicit import (
    ImplicitSolveStats,
    _build_implicit_operator,
    _empty_implicit_solve_stats,
)
from gkx.solvers.nonlinear.explicit import (
    advance_explicit_nonlinear_state,
    checkpointed_explicit_scan,
)
from gkx.solvers.nonlinear.imex import (
    solve_imex_step_with_stats,
)
from gkx.solvers.time_explicit import (
    _laguerre_velocity_max,
    _linear_frequency_bound,
)
from gkx.terms.assembly import (
    compute_fields_cached,
)
from gkx.terms.config import FieldState, TermConfig
from gkx.terms.nonlinear import nonlinear_em_contribution


from gkx.solvers.nonlinear.diagnostics import (
    ADJOINT_MEMORY_BUDGET_BYTES,
    DIVERGENCE_KNEE_STEPS,
    ShearedTransportTrace,
    _identity_state,
    _warn_if_window_exceeds_divergence_knee,
    nonlinear_rhs_cached,
)


@dataclass(frozen=True)
class _WindowOptions:
    dt: float
    count: int
    tail: int
    method: str
    term_cfg: TermConfig
    compressed_real_fft: bool
    laguerre_mode: str
    collision_operator: CollisionOperator | None
    checkpoint: bool
    projector_signature: tuple[int, bool, int] | None
    memory_budget_bytes: int | None


def _make_window_step(
    cache: LinearCache,
    params: LinearParams,
    bound_operator: CollisionOperator | None,
    options: _WindowOptions,
) -> tuple[
    Callable[[jnp.ndarray], tuple[jnp.ndarray, FieldState]],
    Callable[[jnp.ndarray], jnp.ndarray],
]:
    project_state: Callable[[jnp.ndarray], jnp.ndarray] = (
        _identity_state
        if options.projector_signature is None
        else hermitian_projector_for_signature(options.projector_signature)
    )
    active_collision = (
        options.collision_operator if bound_operator is None else bound_operator
    )

    def rhs(state: jnp.ndarray) -> tuple[jnp.ndarray, FieldState]:
        return nonlinear_rhs_cached(
            state,
            cache,
            params,
            options.term_cfg,
            compressed_real_fft=options.compressed_real_fft,
            laguerre_mode=options.laguerre_mode,
            collision_operator=active_collision,
            differentiable=True,
        )

    def step_fn(state: jnp.ndarray) -> jnp.ndarray:
        projected = project_state(state)
        derivative, _ = rhs(projected)
        return advance_explicit_nonlinear_state(
            projected,
            derivative,
            jnp.asarray(options.dt, dtype=jnp.real(projected).dtype),
            method=options.method,
            rhs_fn=rhs,
            project_state=project_state,
            state_dtype=projected.dtype,
        )

    return rhs, step_fn


@partial(jax.jit, static_argnames=("options",))
def _nonlinear_heat_flux_window_total(
    initial_state: jnp.ndarray,
    cache: LinearCache,
    grid: SpectralGrid,
    params: LinearParams,
    flux_factor: jnp.ndarray,
    initial_heat: jnp.ndarray,
    indices: jnp.ndarray,
    bound_operator: CollisionOperator | None = None,
    *,
    options: _WindowOptions,
) -> jnp.ndarray:
    """Compile a reusable heat-flux sum for fixed shapes and static options.

    Arrays are operands, not captured geometry constants. Keep ``total_heat /
    tail`` outside this graph to preserve float32 reference rounding.
    """

    rhs, step_fn = _make_window_step(cache, params, bound_operator, options)

    def advance(carry: tuple[jnp.ndarray, jnp.ndarray], index: jnp.ndarray):
        state, total_heat = carry
        next_state = step_fn(state)
        _, fields = rhs(next_state)
        zero = jnp.zeros_like(fields.phi)
        heat = heat_flux_total(
            next_state,
            fields.phi,
            zero if fields.apar is None else fields.apar,
            zero if fields.bpar is None else fields.bpar,
            cache,
            grid,
            params,
            flux_factor,
        )
        include = jnp.asarray(index >= options.count - options.tail, dtype=heat.dtype)
        return (next_state, total_heat + include * heat), None

    (_, total_heat), _ = checkpointed_explicit_scan(
        advance,
        (jax.lax.stop_gradient(initial_state), initial_heat),
        indices,
        checkpoint=options.checkpoint,
        memory_budget_bytes=options.memory_budget_bytes,
    )
    return total_heat


def _prepare_window_setup(
    state_shape: tuple[int, ...],
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    tail_steps: int | None,
    terms: TermConfig | None,
    method: str,
    checkpoint: bool,
    compressed_real_fft: bool,
    laguerre_mode: str,
    collision_operator: CollisionOperator | None,
    divergence_knee_steps: int | None,
    adjoint_memory_budget_bytes: int | None,
    state_label: str,
) -> tuple[LinearCache, jnp.ndarray, CollisionOperator | None, _WindowOptions]:
    count = int(steps)
    tail = count if tail_steps is None else int(tail_steps)
    if count < 1 or not 1 <= tail <= count:
        raise ValueError("steps must be positive and tail_steps must lie within it")
    _warn_if_window_exceeds_divergence_knee(count, divergence_knee_steps)
    if len(state_shape) not in (5, 6):
        raise ValueError(
            f"{state_label} must have shape (Nl, Nm, Ny, Nx, Nz) or "
            "(Ns, Nl, Nm, Ny, Nx, Nz)"
        )
    Nl, Nm = state_shape[len(state_shape) - 5 : len(state_shape) - 3]
    term_cfg = terms or TermConfig(nonlinear=1.0)
    geometry = ensure_flux_tube_geometry_data(geom, grid.z)
    cache = build_linear_cache(grid, geometry, params, Nl=Nl, Nm=Nm)
    _, flux_factor = fieldline_quadrature_weights(geometry, grid)
    proj_sig = (
        hermitian_projector_signature(
            np.asarray(grid.ky), int(np.asarray(grid.kx).size)
        )
        if compressed_real_fft
        else None
    )
    bound, op = None, collision_operator
    if hasattr(op, "bind"):
        bound, op = bind_collision_operator(op, cache), None
    budget = (
        None
        if adjoint_memory_budget_bytes is None
        else int(adjoint_memory_budget_bytes)
    )
    options = _WindowOptions(
        dt=dt,
        count=count,
        tail=tail,
        method=method,
        term_cfg=term_cfg,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        collision_operator=op,
        checkpoint=checkpoint,
        projector_signature=proj_sig,
        memory_budget_bytes=budget,
    )
    return cache, flux_factor, bound, options


def nonlinear_heat_flux_window(
    saturated_state: jnp.ndarray,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    terms: TermConfig | None = None,
    method: str = "rk2",
    tail_steps: int | None = None,
    checkpoint: bool = True,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
    divergence_knee_steps: int | None = DIVERGENCE_KNEE_STEPS,
    adjoint_memory_budget_bytes: int | None = ADJOINT_MEMORY_BUDGET_BYTES,
) -> jnp.ndarray:
    r"""Mean physical heat flux over a differentiable nonlinear window.

    ``saturated_state`` is detached: first run GKX to saturation, then
    differentiate this finite window through ``geom`` and ``params``. Reverse
    and forward AD follow the exact discrete Runge--Kutta map; block
    checkpointing retains :math:`O(\sqrt{N})` distribution states. Linked decks
    project ``saturated_state`` onto the chain cover before stepping. See
    ``docs/nonlinear_autodiff.rst`` for scope and divergence-knee guidance.
    """

    cache, flux_factor, bound, options = _prepare_window_setup(
        saturated_state.shape,
        grid,
        geom,
        params,
        dt,
        steps,
        tail_steps,
        terms,
        method,
        checkpoint,
        compressed_real_fft,
        laguerre_mode,
        collision_operator,
        divergence_knee_steps,
        adjoint_memory_budget_bytes,
        "saturated_state",
    )
    initial_state = jax.lax.stop_gradient(
        mask_supplied_state(jnp.asarray(saturated_state), cache)
    )
    heat_dtype = jnp.result_type(
        jnp.real(initial_state), flux_factor, *jax.tree_util.tree_leaves(params)
    )
    total_heat = _nonlinear_heat_flux_window_total(
        initial_state,
        cache,
        grid,
        params,
        flux_factor,
        jnp.zeros((), dtype=heat_dtype),
        jnp.arange(options.count),
        bound,
        options=options,
    )
    return total_heat / options.tail


def _stack_ensemble_states(
    saturated_states: jnp.ndarray | Sequence[jnp.ndarray],
) -> jnp.ndarray:
    if isinstance(saturated_states, (list, tuple)):
        if not saturated_states:
            raise ValueError("saturated_states must contain at least one state")
        items = [jnp.asarray(s) for s in saturated_states]
        if len(items[0].shape) not in (5, 6) or any(
            x.shape != items[0].shape for x in items[1:]
        ):
            raise ValueError("saturated_states elements must share one 5D or 6D shape")
        return jnp.stack(items, axis=0)
    stacked = jnp.asarray(saturated_states)
    if stacked.ndim not in (6, 7) or stacked.shape[0] < 1:
        raise ValueError(
            "saturated_states must have leading seed axis over 5D/6D states"
        )
    return stacked


def nonlinear_heat_flux_ensemble_window(
    saturated_states: jnp.ndarray | Sequence[jnp.ndarray],
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    weights: jnp.ndarray | Sequence[float] | None = None,
    terms: TermConfig | None = None,
    method: str = "rk2",
    tail_steps: int | None = None,
    checkpoint: bool = True,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
    divergence_knee_steps: int | None = DIVERGENCE_KNEE_STEPS,
    adjoint_memory_budget_bytes: int | None = ADJOINT_MEMORY_BUDGET_BYTES,
) -> jnp.ndarray:
    """Weighted ensemble mean heat flux over ``M`` detached saturated seeds.

    Reuses one compiled scan graph over seeds; when ``checkpoint=True`` and
    ``M > 1``, each seed body is checkpointed so reverse-mode temporary memory
    stays flat in ``M`` rather than scaling with the seed count. Differentiable
    through ``geom``, ``params``, and ``weights`` in reverse and forward AD.
    """

    states = _stack_ensemble_states(saturated_states)
    n_seeds = int(states.shape[0])
    cache, flux_factor, bound, options = _prepare_window_setup(
        states.shape[1:],
        grid,
        geom,
        params,
        dt,
        steps,
        tail_steps,
        terms,
        method,
        checkpoint,
        compressed_real_fft,
        laguerre_mode,
        collision_operator,
        divergence_knee_steps,
        adjoint_memory_budget_bytes,
        "saturated_states[i]",
    )
    projected = jax.lax.stop_gradient(
        jax.vmap(lambda s: mask_supplied_state(s, cache))(states)
    )
    heat_dtype = jnp.result_type(
        jnp.real(projected), flux_factor, *jax.tree_util.tree_leaves(params)
    )
    if weights is None:
        norm_w = jnp.full((n_seeds,), 1.0 / n_seeds, dtype=heat_dtype)
        weights_valid = jnp.asarray(True)
    else:
        w = jnp.asarray(weights, dtype=heat_dtype)
        if w.ndim != 1 or w.shape[0] != n_seeds:
            raise ValueError(f"weights must be a length-{n_seeds} 1D array")
        if not isinstance(w, jax.core.Tracer):
            w_np = np.asarray(w, dtype=float)
            if (
                not np.all(np.isfinite(w_np))
                or np.any(w_np < 0.0)
                or not np.any(w_np > 0.0)
            ):
                raise ValueError(
                    "weights must be finite, non-negative, and have positive sum"
                )
        zero_w = jnp.asarray(0.0, dtype=heat_dtype)
        one_w = jnp.asarray(1.0, dtype=heat_dtype)
        weights_valid = (
            jnp.all(jnp.isfinite(w)) & jnp.all(w >= zero_w) & jnp.any(w > zero_w)
        )
        w_max = jnp.max(jnp.where(jnp.isfinite(w) & (w > zero_w), w, zero_w))
        scale = jax.lax.stop_gradient(jnp.where(w_max > zero_w, w_max, one_w))
        scale_vec = jax.lax.optimization_barrier(jnp.broadcast_to(scale, w.shape))
        w_scaled = jax.lax.optimization_barrier(jax.lax.div(w, scale_vec))
        safe_denom = jnp.where(weights_valid, jnp.sum(w_scaled), one_w)
        norm_w = w_scaled / safe_denom

    zero_heat, indices = jnp.zeros((), dtype=heat_dtype), jnp.arange(options.count)

    def eval_seed(_carry: None, seed_state: jnp.ndarray) -> tuple[None, jnp.ndarray]:
        total = _nonlinear_heat_flux_window_total(
            seed_state,
            cache,
            grid,
            params,
            flux_factor,
            zero_heat,
            indices,
            bound,
            options=options,
        )
        return None, total

    seed_step = jax.checkpoint(eval_seed) if (checkpoint and n_seeds > 1) else eval_seed
    _, seed_totals = jax.lax.scan(seed_step, None, projected)
    result = jnp.sum(norm_w * seed_totals) / options.tail
    gate = jnp.where(
        weights_valid,
        jnp.asarray(1.0, dtype=result.dtype),
        jnp.asarray(jnp.nan, dtype=result.dtype),
    )
    return gate * result


@dataclass(frozen=True)
class TangentGrowthResult:
    """Finite-time Lyapunov exponent and tangent amplification over a window."""

    steps: int
    dt: float
    horizon: float
    log_amplification: float
    ftle: float
    log_amplification_trace: np.ndarray
    final_tangent: jnp.ndarray
    final_state: jnp.ndarray


@partial(jax.jit, static_argnames=("options",))
def _nonlinear_tangent_growth_scan(
    initial_state: jnp.ndarray,
    initial_tangent: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    bound_operator: CollisionOperator | None = None,
    *,
    options: _WindowOptions,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    _, step_fn = _make_window_step(cache, params, bound_operator, options)
    real_dtype = jnp.real(initial_state).dtype
    zero, one = jnp.zeros((), dtype=real_dtype), jnp.ones((), dtype=real_dtype)
    neg_inf = jnp.asarray(-jnp.inf, dtype=real_dtype)
    nan_real = jnp.asarray(jnp.nan, dtype=real_dtype)

    def advance(carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], _unused: None):
        state, tangent, cum_log = carry
        next_state, next_tangent = jax.jvp(step_fn, (state,), (tangent,))
        step_norm = jnp.linalg.norm(next_tangent)
        state_finite = jnp.all(jnp.isfinite(next_state))
        finite_pos = state_finite & jnp.isfinite(step_norm) & (step_norm > zero)
        exact_zero = state_finite & (step_norm == zero)
        safe_norm = jnp.where(finite_pos, step_norm, one)
        step_log = jnp.where(
            finite_pos, jnp.log(safe_norm), jnp.where(exact_zero, neg_inf, nan_real)
        )
        unit_tangent = jnp.where(
            finite_pos,
            next_tangent / safe_norm,
            jnp.where(exact_zero, next_tangent, jnp.full_like(next_tangent, jnp.nan)),
        )
        next_log = cum_log + step_log
        return (next_state, unit_tangent, next_log), next_log

    (final_state, final_tangent, _), trace = jax.lax.scan(
        advance, (initial_state, initial_tangent, zero), None, length=options.count
    )
    return final_state, final_tangent, trace


def nonlinear_window_tangent_growth(
    saturated_state: jnp.ndarray,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    perturbation: jnp.ndarray | None = None,
    seed: int = 0,
    terms: TermConfig | None = None,
    method: str = "rk2",
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
) -> TangentGrowthResult:
    """Track one perturbation direction in coefficient L2 norm via renormalized JVP.

    Returns cumulative log amplification and endpoint rate over ``steps * dt``.
    Because a single random start includes the initial transient, estimate an
    asymptotic growth rate from the post-transient slope of
    ``log_amplification_trace``. Non-finite states propagate ``NaN``.
    """

    if float(dt) <= 0.0:
        raise ValueError("dt must be positive")
    cache, _, bound, options = _prepare_window_setup(
        saturated_state.shape,
        grid,
        geom,
        params,
        float(dt),
        steps,
        None,
        terms,
        method,
        False,
        compressed_real_fft,
        laguerre_mode,
        collision_operator,
        None,
        None,
        "saturated_state",
    )
    project_state: Callable[[jnp.ndarray], jnp.ndarray] = (
        _identity_state
        if options.projector_signature is None
        else hermitian_projector_for_signature(options.projector_signature)
    )
    initial_state = project_state(
        mask_supplied_state(jnp.asarray(saturated_state), cache)
    )
    if perturbation is None:
        rng = np.random.default_rng(int(seed))
        raw = rng.standard_normal(initial_state.shape) + 1j * rng.standard_normal(
            initial_state.shape
        )
        raw_tangent = (
            jnp.asarray(raw, dtype=initial_state.dtype) * cache.dealias_mask[..., None]
        )
    else:
        raw_tangent = jnp.asarray(perturbation, dtype=initial_state.dtype)
        if raw_tangent.shape != initial_state.shape:
            raise ValueError("perturbation shape must match saturated_state")
    projected_tangent = project_state(mask_supplied_state(raw_tangent, cache))
    tangent_norm = float(jnp.linalg.norm(projected_tangent))
    if not np.isfinite(tangent_norm) or tangent_norm == 0.0:
        raise ValueError(
            "perturbation has zero or non-finite norm in the active subspace"
        )
    unit_tangent = projected_tangent / jnp.asarray(
        tangent_norm, dtype=jnp.real(initial_state).dtype
    )
    final_state, final_tangent, trace = _nonlinear_tangent_growth_scan(
        initial_state, unit_tangent, cache, params, bound, options=options
    )
    trace_np = np.asarray(trace, dtype=np.float64)
    horizon, log_amp = float(options.count) * float(dt), float(trace_np[-1])
    return TangentGrowthResult(
        steps=options.count,
        dt=float(dt),
        horizon=horizon,
        log_amplification=log_amp,
        ftle=log_amp / horizon,
        log_amplification_trace=trace_np,
        final_tangent=final_tangent,
        final_state=final_state,
    )


def _integrate_nonlinear_sheared_scan(
    G0: jnp.ndarray,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    shear_rate: jnp.ndarray | float,
    method: str = "rk2",
    cache: LinearCache | None = None,
    terms: TermConfig | None = None,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
    compressed_real_fft: bool = False,
    record_transport: bool = False,
    return_fields: bool = True,
    flux_scale: float = 1.0,
    differentiable: bool = False,
    fixed_dt: bool = True,
    dt_min: float = 1.0e-7,
    dt_max: float | None = None,
    cfl: float = 0.9,
    cfl_fac: float | None = None,
    initial_time: jnp.ndarray | float = 0.0,
    initial_dt: jnp.ndarray | float | None = None,
    implicit_tol: float = 1.0e-6,
    implicit_maxiter: int = 200,
    implicit_iters: int = 3,
    implicit_relax: float = 0.7,
    implicit_restart: int = 20,
    implicit_preconditioner: str | None = None,
) -> tuple[jnp.ndarray, Any, ImplicitSolveStats | None]:
    """Run the shared shearing-coordinate scan with optional transport output.

    Returns the final state, the scan output, and the implicit solve status of
    a ``method="imex"`` run (``None`` for the explicit methods, which take no
    implicit solve and so add no carry leaf).
    """

    if str(grid.boundary).lower() not in {"periodic", "linked"} or bool(grid.non_twist):
        raise NotImplementedError(
            "sheared integration requires a periodic or linked standard flux tube"
        )
    if steps < 1:
        raise ValueError("steps must be at least one")
    method_key = str(method).lower()
    if method_key not in {"rk2", "rk3", "imex"}:
        raise method_error(method, {"rk2", "rk3", "imex"})
    if not fixed_dt and not record_transport:
        raise ValueError("adaptive sheared integration requires a transport trace")
    if method_key == "imex" and not fixed_dt:
        raise ValueError("sheared IMEX integration currently requires fixed_dt=True")
    if hasattr(collision_operator, "bind"):
        raise NotImplementedError(
            "flow shear changes k_perp at every stage, so an operator evaluated "
            "once per run from the cache (coulomb_finite_kperp) cannot follow it; "
            "use collision_operator='landau'"
        )
    if method_key == "imex" and collision_operator is not None:
        raise NotImplementedError(
            "sheared IMEX does not yet support custom collision operators"
        )
    geom_eff = ensure_flux_tube_geometry_data(geom, grid.z)
    if cache is None:
        nl, nm = _gyrokinetic_moment_shape(G0)
        cache = build_linear_cache(grid, geom_eff, params, nl, nm)

    term_cfg = terms or TermConfig()
    linear_cfg = replace(term_cfg, nonlinear=0.0)
    base_complex_dtype = jnp.complex128 if _x64_enabled() else jnp.complex64
    state_dtype = jnp.result_type(G0, base_complex_dtype)
    real_dtype = jnp.real(jnp.empty((), dtype=state_dtype)).dtype
    dt_value = jnp.asarray(dt, dtype=real_dtype)
    initial_time_value = jnp.asarray(initial_time, dtype=real_dtype)
    initial_dt_value = jnp.asarray(
        dt if initial_dt is None else initial_dt, dtype=real_dtype
    )
    rho_star = jnp.asarray(params.rho_star, dtype=real_dtype)
    coordinate_kx = jnp.asarray(cache.kx, dtype=real_dtype)
    coordinate_ky = jnp.asarray(cache.ky, dtype=real_dtype)
    if int(coordinate_kx.size) > 1:
        coordinate_x0 = 1.0 / jnp.abs(coordinate_kx[1] - coordinate_kx[0])
    else:
        coordinate_x0 = jnp.asarray(grid.x0, dtype=real_dtype) / rho_star
    _, flux_fac = fieldline_quadrature_weights(geom_eff, grid)
    # Full-complex shearing coordinates must retain the real-field subspace.
    project_state = _make_hermitian_projector(
        np.asarray(grid.ky), int(np.asarray(grid.kx).size)
    )
    time_step_policy = None
    if not fixed_dt:
        time_step_policy = build_nonlinear_time_step_policy(
            grid,
            geom_eff,
            params,
            cache,
            method=method_key,
            dt=dt,
            steps=steps,
            fixed_dt=False,
            dt_min=dt_min,
            dt_max=dt_max,
            cfl=cfl,
            cfl_fac=cfl_fac,
            compressed_real_fft=compressed_real_fft,
            real_dtype=real_dtype,
            resolve_cfl_fac_fn=resolve_nonlinear_cfl_fac,
            linear_frequency_bound_fn=_linear_frequency_bound,
            laguerre_velocity_max_fn=_laguerre_velocity_max,
            cfl_frequency_components_fn=_nonlinear_cfl_frequency_components,
            hypercollisions=term_cfg.hypercollisions,
        )

    def coordinates(state: jnp.ndarray, time: jnp.ndarray, previous: jnp.ndarray):
        update = advance_shearing_coordinates(
            state,
            # The linked-boundary cache may adjust the radial spacing to close
            # the twist-shift chain. Working in the cache's normalized units
            # preserves both that adjustment and the periodic convention.
            kx=coordinate_kx,
            ky=coordinate_ky,
            x0=coordinate_x0,
            shear_rate=shear_rate,
            previous_time=previous,
            time=time,
            dealias_mask=grid.dealias_mask,
        )
        return update._replace(state=project_state(update.state))

    def cache_at(update):
        return update_linear_cache_for_sheared_kx(
            cache,
            grid,
            geom_eff,
            params,
            update.effective_kx,
        )

    def rhs_at(update):
        updated_cache = cache_at(update)
        derivative, fields = nonlinear_rhs_cached(
            update.state,
            updated_cache,
            params,
            term_cfg,
            compressed_real_fft=compressed_real_fft,
            laguerre_mode=laguerre_mode,
            collision_operator=collision_operator,
            radial_phase=update.phase,
            differentiable=differentiable,
        )
        return derivative, fields, updated_cache

    def sheared_fields(
        state,
        updated_cache,
        field_params,
        *,
        terms=None,
        external_phi=None,
    ):
        return compute_fields_cached(
            state,
            updated_cache,
            field_params,
            terms=terms,
            use_custom_vjp=not differentiable,
            external_phi=external_phi,
        )

    def fields_at(update):
        updated_cache = cache_at(update)
        fields = sheared_fields(
            update.state,
            updated_cache,
            params,
            terms=term_cfg,
        )
        return fields, updated_cache

    def advance(current, derivative, time, dt_local, solve_stats=None):
        """Advance one sheared step, folding any implicit solve into the status.

        ``solve_stats`` rides through the scan carry because a traced step
        cannot raise, as in the cached IMEX and implicit linear scans.
        Explicit methods pass ``None`` straight back, so they
        add no carry leaf and compile unchanged.
        """

        new_time = time + dt_local
        if method_key == "imex":
            current_cache = cache_at(current)
            nonlinear_term = nonlinear_em_term_cached_impl(
                current.state,
                current_cache,
                params,
                term_cfg,
                external_phi=None,
                compressed_real_fft=compressed_real_fft,
                laguerre_mode=laguerre_mode,
                radial_phase=current.phase,
                fields_fn=sheared_fields,
                nonlinear_contribution_fn=nonlinear_em_contribution,
            )
            endpoint_guess = coordinates(current.state, new_time, time)
            endpoint_rhs = coordinates(
                current.state + dt_local * nonlinear_term,
                new_time,
                time,
            )
            endpoint_cache = cache_at(endpoint_guess)
            operator = build_nonlinear_imex_operator(
                endpoint_guess.state,
                endpoint_cache,
                params,
                dt_local,
                terms=linear_cfg,
                implicit_preconditioner=implicit_preconditioner,
                compressed_real_fft=compressed_real_fft,
                build_implicit_operator_fn=_build_implicit_operator,
            )
            guess = jnp.asarray(endpoint_guess.state, dtype=operator.state_dtype)
            rhs = jnp.asarray(endpoint_rhs.state, dtype=operator.state_dtype)
            if operator.squeeze_species:
                guess = guess[None, ...]
                rhs = rhs[None, ...]
            solution, solve_stats = solve_imex_step_with_stats(
                guess,
                rhs,
                solve_stats,
                implicit_iters=implicit_iters,
                implicit_relax=implicit_relax,
                matvec=operator.matvec,
                shape=operator.shape,
                implicit_tol=implicit_tol,
                implicit_maxiter=implicit_maxiter,
                implicit_restart=implicit_restart,
                precond_op=operator.precond_op,
            )
            if operator.squeeze_species:
                solution = solution[0]
            return (
                endpoint_rhs._replace(state=project_state(solution)),
                new_time,
                solve_stats,
            )
        if method_key == "rk2":
            midpoint_time = time + 0.5 * dt_local
            midpoint = coordinates(
                current.state + 0.5 * dt_local * derivative,
                midpoint_time,
                time,
            )
            midpoint_derivative, _, _ = rhs_at(midpoint)
            derivative_in_step_basis = coordinates(
                midpoint_derivative,
                time,
                midpoint_time,
            ).state
            trial = current.state + dt_local * derivative_in_step_basis
        else:
            stage1_time = time + dt_local / 3.0
            stage1 = coordinates(
                current.state + (dt_local / 3.0) * derivative,
                stage1_time,
                time,
            )
            stage1_derivative, _, _ = rhs_at(stage1)
            stage1_derivative_base = coordinates(
                stage1_derivative,
                time,
                stage1_time,
            ).state
            stage2_time = time + 2.0 * dt_local / 3.0
            stage2 = coordinates(
                current.state + (2.0 * dt_local / 3.0) * stage1_derivative_base,
                stage2_time,
                time,
            )
            stage2_derivative, _, _ = rhs_at(stage2)
            stage2_derivative_base = coordinates(
                stage2_derivative,
                time,
                stage2_time,
            ).state
            trial = (
                current.state
                + 0.25 * dt_local * derivative
                + 0.75 * dt_local * (stage2_derivative_base)
            )
        return coordinates(trial, new_time, time), new_time, solve_stats

    def local_dt(current_fields, dt_previous):
        if time_step_policy is None:
            return dt_value
        return time_step_policy.update_dt(current_fields, dt_previous)

    # The status leaf exists only on the route that takes an implicit solve, so
    # the explicit sheared scans keep exactly the carry they had.
    carries_solve_stats = method_key == "imex"

    def _stats_of(carry, position: int):
        return carry[position] if carries_solve_stats else None

    def _stats_tail(solve_stats):
        return (solve_stats,) if carries_solve_stats else ()

    def state_only_step(carry: tuple[Any, ...], index: jnp.ndarray):
        state, adaptive_time, dt_previous = carry[:3]
        solve_stats = _stats_of(carry, 3)
        fixed_time = (
            initial_time_value + jnp.asarray(index, dtype=real_dtype) * dt_value
        )
        time = fixed_time if fixed_dt else adaptive_time
        current = coordinates(state, time, time)
        if method_key == "imex":
            derivative = jnp.zeros_like(current.state)
            current_fields = None
        else:
            derivative, current_fields, _ = rhs_at(current)
        dt_local = local_dt(current_fields, dt_previous)
        advanced, new_time, solve_stats = advance(
            current, derivative, time, dt_local, solve_stats
        )
        next_carry = (
            jnp.asarray(advanced.state, dtype=state_dtype),
            jnp.asarray(new_time, dtype=real_dtype),
            jnp.asarray(dt_local, dtype=real_dtype),
        ) + _stats_tail(solve_stats)
        return next_carry, None

    def endpoint_step(carry: tuple[Any, ...], index: jnp.ndarray):
        state, adaptive_time, dt_previous, derivative, current_fields = carry[:5]
        solve_stats = _stats_of(carry, 5)
        del index
        time = adaptive_time
        current = coordinates(state, time, time)
        dt_local = local_dt(current_fields, dt_previous)
        advanced, new_time, solve_stats = advance(
            current, derivative, time, dt_local, solve_stats
        )
        if method_key == "imex":
            next_derivative = jnp.zeros_like(advanced.state)
            fields, advanced_cache = fields_at(advanced)
        else:
            next_derivative, fields, advanced_cache = rhs_at(advanced)
        next_carry = (
            jnp.asarray(advanced.state, dtype=state_dtype),
            jnp.asarray(new_time, dtype=real_dtype),
            jnp.asarray(dt_local, dtype=real_dtype),
            jnp.asarray(next_derivative, dtype=state_dtype),
            fields,
        ) + _stats_tail(solve_stats)
        if not record_transport:
            return next_carry, fields
        apar = jnp.zeros_like(fields.phi) if fields.apar is None else fields.apar
        bpar = jnp.zeros_like(fields.phi) if fields.bpar is None else fields.bpar
        heat_flux = heat_flux_species(
            advanced.state,
            fields.phi,
            apar,
            bpar,
            advanced_cache,
            grid,
            params,
            flux_fac,
            use_dealias=True,
            flux_scale=flux_scale,
        )
        return next_carry, (new_time, heat_flux)

    initial_state_carry = (
        jnp.asarray(project_state(G0), dtype=state_dtype),
        initial_time_value,
        initial_dt_value,
    )
    initial_stats = (
        _empty_implicit_solve_stats(state_dtype) if carries_solve_stats else None
    )
    if not record_transport and not return_fields:
        state_final_carry, output = jax.lax.scan(
            state_only_step,
            initial_state_carry + _stats_tail(initial_stats),
            jnp.arange(steps),
        )
        return state_final_carry[0], output, _stats_of(state_final_carry, 3)

    initial_update = coordinates(
        initial_state_carry[0], initial_state_carry[1], initial_state_carry[1]
    )
    if method_key == "imex":
        initial_derivative = jnp.zeros_like(initial_update.state)
        initial_fields, _ = fields_at(initial_update)
    else:
        initial_derivative, initial_fields, _ = rhs_at(initial_update)
    # Some field-solve policies use a lower internal precision. Match the scan
    # carry to the requested state precision just as every subsequent step does.
    initial_endpoint_carry = (
        initial_state_carry
        + (
            jnp.asarray(initial_derivative, dtype=state_dtype),
            initial_fields,
        )
        + _stats_tail(initial_stats)
    )
    endpoint_final_carry, output = jax.lax.scan(
        endpoint_step, initial_endpoint_carry, jnp.arange(steps)
    )
    return endpoint_final_carry[0], output, _stats_of(endpoint_final_carry, 5)


def integrate_nonlinear_sheared(
    G0: jnp.ndarray,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    shear_rate: jnp.ndarray | float,
    method: str = "rk2",
    cache: LinearCache | None = None,
    terms: TermConfig | None = None,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
    compressed_real_fft: bool = False,
    differentiable: bool = False,
    return_fields: bool = True,
    implicit_tol: float = 1.0e-6,
    implicit_maxiter: int = 200,
    implicit_iters: int = 3,
    implicit_relax: float = 0.7,
    implicit_restart: int = 20,
    implicit_preconditioner: str | None = None,
    return_solve_stats: bool = False,
) -> tuple[Any, ...] | jnp.ndarray:
    """Integrate the standard-flux-tube shearing-coordinate foundation.

    This research path supports midpoint RK2, three-stage
    Heun RK3, and first-order IMEX. Stage states and derivatives are remapped to
    the stage coordinate basis before the RHS and back to the step basis before
    Runge--Kutta combinations. IMEX evaluates the explicit nonlinear term in the
    current basis and rebuilds the implicit linear operator in the endpoint
    basis. ``compressed_real_fft`` evaluates the nonlinear bracket in the
    equivalent canonical shearing-coordinate representation.

    ``return_solve_stats=True`` appends the implicit solve summary of a
    ``method="imex"`` run (:class:`~gkx.solvers.linear.implicit.ImplicitSolveStats`,
    ``None`` for the explicit methods). The traced scan cannot raise on a
    starved inner budget, so this is the convergence channel; a host-side caller
    turns it into a refusal with
    :func:`~gkx.solvers.linear.implicit.require_converged_implicit_solves`.
    """

    final_state, fields, solve_stats = _integrate_nonlinear_sheared_scan(
        G0,
        grid,
        geom,
        params,
        dt,
        steps,
        shear_rate=shear_rate,
        method=method,
        cache=cache,
        terms=terms,
        laguerre_mode=laguerre_mode,
        collision_operator=collision_operator,
        compressed_real_fft=compressed_real_fft,
        differentiable=differentiable,
        return_fields=return_fields,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        implicit_restart=implicit_restart,
        implicit_preconditioner=implicit_preconditioner,
    )
    head: tuple[Any, ...] = (final_state, fields) if return_fields else (final_state,)
    if return_solve_stats:
        return (*head, solve_stats)
    return head if return_fields else final_state


def integrate_nonlinear_sheared_transport(
    G0: jnp.ndarray,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    dt: float,
    steps: int,
    *,
    shear_rate: jnp.ndarray | float,
    method: str = "rk2",
    cache: LinearCache | None = None,
    terms: TermConfig | None = None,
    laguerre_mode: str = "grid",
    collision_operator: CollisionOperator | None = None,
    compressed_real_fft: bool = False,
    flux_scale: float = 1.0,
    differentiable: bool = True,
    fixed_dt: bool = True,
    dt_min: float = 1.0e-7,
    dt_max: float | None = None,
    cfl: float = 0.9,
    cfl_fac: float | None = None,
    initial_time: jnp.ndarray | float = 0.0,
    initial_dt: jnp.ndarray | float | None = None,
    implicit_tol: float = 1.0e-6,
    implicit_maxiter: int = 200,
    implicit_iters: int = 3,
    implicit_relax: float = 0.7,
    implicit_restart: int = 20,
    implicit_preconditioner: str | None = None,
    return_solve_stats: bool = False,
) -> ShearedTransportTrace:
    """Integrate a sheared run and record canonical heat flux at every step.

    With ``fixed_dt=False``, ``steps`` is the accepted-step budget and ``time``
    records the resulting nonuniform physical-time grid. ``initial_time`` and
    ``initial_dt`` continue a prior trace without resetting the shearing basis.

    ``return_solve_stats=True`` fills the trace's ``solve_stats`` field with the
    implicit solve summary of a ``method="imex"`` run; it stays ``None``
    otherwise, so a caller that does not ask reads and compiles exactly what it
    did before.
    """

    final_state, samples, solve_stats = _integrate_nonlinear_sheared_scan(
        G0,
        grid,
        geom,
        params,
        dt,
        steps,
        shear_rate=shear_rate,
        method=method,
        cache=cache,
        terms=terms,
        laguerre_mode=laguerre_mode,
        collision_operator=collision_operator,
        compressed_real_fft=compressed_real_fft,
        record_transport=True,
        flux_scale=flux_scale,
        differentiable=differentiable,
        fixed_dt=fixed_dt,
        dt_min=dt_min,
        dt_max=dt_max,
        cfl=cfl,
        cfl_fac=cfl_fac,
        initial_time=initial_time,
        initial_dt=initial_dt,
        implicit_tol=implicit_tol,
        implicit_maxiter=implicit_maxiter,
        implicit_iters=implicit_iters,
        implicit_relax=implicit_relax,
        implicit_restart=implicit_restart,
        implicit_preconditioner=implicit_preconditioner,
    )
    time, heat_flux = samples
    return ShearedTransportTrace(
        final_state, time, heat_flux, solve_stats if return_solve_stats else None
    )


__all__ = [
    "TangentGrowthResult",
    "integrate_nonlinear_sheared",
    "integrate_nonlinear_sheared_transport",
    "nonlinear_heat_flux_ensemble_window",
    "nonlinear_heat_flux_window",
    "nonlinear_window_tangent_growth",
]
