"""Core linear and quasilinear solver-objective evaluators."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any, Literal, get_args

import jax
import jax.numpy as jnp
import numpy as np

from gkx.config import CycloneBaseCase, GridConfig
from gkx.diagnostics import (
    fieldline_quadrature_weights,
    heat_flux_species,
    particle_flux_species,
)
from gkx.diagnostics.quasilinear_transport import (
    saturated_flux_from_linear_weight,
    spectral_phi_weights,
)
from gkx.core_grid import build_spectral_grid, select_ky_grid
from gkx.objectives.autodiff_validation import explicit_complex_operator_matrix
from gkx.objectives.eigen import dominant_eigenpair
from gkx.objectives.finite_time import (
    finite_time_growth_rate,
    finite_time_pair,
    free_energy_metric,
)
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
    _is_tracer,
    linear_terms_to_term_config,
)
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.linear.krylov import (
    adaptive_propagator_eigenpair,
    certifiable_residual_tolerance,
)
from gkx.solvers.linear.krylov_algorithms import build_shift_invert_preconditioner


SOLVER_OBJECTIVE_NAMES = (
    "gamma",
    "omega",
    "kperp_eff2",
    "linear_heat_flux_weight",
    "linear_particle_flux_weight",
    "mixing_length_heat_flux_proxy",
)
SolverScalarObjective = Literal[
    "growth",
    "gamma",
    "frequency",
    "omega",
    "kperp_eff2",
    "linear_heat_flux_weight",
    "linear_particle_flux_weight",
    "quasilinear_flux",
    "mixing_length_heat_flux_proxy",
]
LinearEigensolver = Literal["dense", "adaptive-propagator", "finite-time"]
PropagatorMetric = Literal["euclidean", "free_energy"]
_SOLVER_OBJECTIVE_INDEX = {
    name: index for index, name in enumerate(SOLVER_OBJECTIVE_NAMES)
}
_SOLVER_OBJECTIVE_ALIASES = {
    "growth": "gamma",
    "frequency": "omega",
    "quasilinear_flux": "mixing_length_heat_flux_proxy",
}


def _default_gradient_linear_params(geometry: Any | None = None) -> LinearParams:
    """Cyclone drive plus the Hermite closure a truncated basis requires.

    The drive is in the units the operator consumes, ``a/L``. The dissipation
    amplitudes are nonzero: without velocity-space dissipation the truncated
    Hermite spectrum sits on the imaginary axis at zero drive and the objective
    cannot report a stable design (``test_collision_physics`` pins the numbers).
    ``hypercollisions_kz`` acts on ``m > 2`` only: at ``n_hermite <= 3`` it is
    zero and the operator has no velocity-space dissipation.

    Hyperdiffusion must not be used for this. This path runs one selected ``k_y``
    with ``nx = 1``, so ``kperp^2_max`` *is* ``kperp^2`` in
    ``D_hyper (kperp^2/kperp^2_max)^p`` and the term is exactly
    ``-D_hyper * I`` -- a constant shift, replacing a floor at zero with a floor
    at ``-D_hyper``, which is worse because it looks physical.

    ``kpar_scale`` carries the parallel-derivative scaling into the closure, so
    it comes from the geometry when one is supplied; callers without one get 1.0,
    which across ``gradpar`` 0.5 to 0.067 moved magnitudes but not the ranking an
    optimizer follows.
    """

    kpar_scale = 1.0
    if geometry is not None:
        gradpar = geometry.gradpar()
        # A traced gradpar (jax.grad over geometry parameters) stays traced.
        kpar_scale = gradpar if _is_tracer(gradpar) else float(gradpar)
    return LinearParams(
        fprim=0.8,
        tprim=2.49,
        nu=0.0,
        nu_hyper=0.0,
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
        nu_hyper_m=1.0,
        p_hyper_m=4.0,
        kpar_scale=kpar_scale,
        D_hyper=0.0,
        beta=0.0,
        fapar=0.0,
    )


def _default_gradient_linear_terms() -> LinearTerms:
    """Term switches matching ``_default_gradient_linear_params``.

    ``hypercollisions`` is on because the closure above needs it: the amplitude
    and the switch are two halves of one setting, and either alone is an exact
    no-op.
    """

    return LinearTerms(
        collisions=0.0,
        hypercollisions=1.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )


@dataclass(frozen=True)
class _SolverGeometryContext:
    geometry: Any
    grid: Any
    linear_params: LinearParams
    linear_terms: LinearTerms
    cache: Any
    state_shape: tuple[int, ...]


@dataclass(frozen=True)
class _DominantLinearBranch:
    eigenvalue: jnp.ndarray
    state: jnp.ndarray
    phi: jnp.ndarray


@dataclass(frozen=True)
class _LinearTransportWeights:
    kperp_eff2: jnp.ndarray
    heat_flux_weight: jnp.ndarray
    particle_flux_weight: jnp.ndarray


@dataclass(frozen=True)
class AdaptiveLinearEigensolverConfig:
    """Settings for the differentiable matrix-free objective path; unconverged solves are rejected."""

    krylov_dim: int = 24
    restart_krylov_dim: int = 12
    candidate_count: int = 2
    max_restarts: int = 4
    # Gates the primal and adjoint relative residuals, so it is raised to the
    # working dtype's noise floor; the default is a float64 gate.
    tolerance: float = 1.0e-9
    chunk_horizon: float = 30.0
    stability_dimension: int = 12
    stability_probe_count: int = 2
    stability_safety: float = 0.9
    max_stability_retries: int = 2
    exponential_krylov_dim: int | None = None
    exponential_horizon: float = 5.0
    adjoint_krylov_dim: int = 24
    adjoint_max_restarts: int = 200
    # Gates the implicit-gradient linear solve, whose acceptance returns NaN on
    # rejection, so it carries the same working-dtype noise floor as ``tolerance``.
    sensitivity_rtol: float = 1.0e-8
    sensitivity_restart: int = 200
    sensitivity_max_restarts: int = 4
    sensitivity_solver: str = "propagator"
    sensitivity_krylov_dim: int = 16
    sensitivity_preconditioner: str = "field-corrected"
    condition_limit: float = 1.0e8
    branch_gap_floor: float = 1.0e-8

    def __post_init__(self) -> None:
        dimensions = (
            self.krylov_dim,
            self.restart_krylov_dim,
            self.stability_dimension,
            self.adjoint_krylov_dim,
        )
        if any(int(value) < 2 for value in dimensions):
            raise ValueError("all adaptive eigensolver dimensions must be at least two")
        if self.exponential_krylov_dim is not None and (
            self.exponential_krylov_dim < 2 or self.exponential_horizon <= 0.0
        ):
            raise ValueError(
                "exponential Krylov dimension and horizon must be positive"
            )
        if (
            self.max_restarts < 1
            or self.adjoint_max_restarts < 1
            or self.sensitivity_max_restarts < 1
            or self.sensitivity_krylov_dim < 1
        ):
            raise ValueError(
                "all primal, adjoint, and sensitivity limits must be positive"
            )
        if (
            not 1
            <= self.candidate_count
            <= min(
                self.krylov_dim,
                self.restart_krylov_dim,
            )
        ):
            raise ValueError("candidate_count must fit every Krylov subspace")
        if self.max_stability_retries < 0:
            raise ValueError("max_stability_retries must be non-negative")
        if self.tolerance <= 0.0 or self.sensitivity_rtol <= 0.0:
            raise ValueError("solver tolerances must be positive")
        if self.chunk_horizon <= 0.0:
            raise ValueError("chunk_horizon must be positive")
        if self.stability_probe_count < 1:
            raise ValueError("stability_probe_count must be positive")
        if not 0.0 < self.stability_safety < 1.0:
            raise ValueError("stability_safety must lie in (0, 1)")
        if self.condition_limit <= 1.0:
            raise ValueError("condition_limit must exceed one")
        if self.branch_gap_floor < 0.0:
            raise ValueError("branch_gap_floor must be non-negative")
        if self.sensitivity_preconditioner not in {
            "field-corrected",
            "hermite-line",
            "damping",
        }:
            raise ValueError(
                "sensitivity_preconditioner must be field-corrected, "
                "hermite-line, or damping"
            )
        if self.sensitivity_solver not in {"propagator", "gmres"}:
            raise ValueError("sensitivity_solver must be propagator or gmres")


def _solver_geometry_context(
    geom: Any,
    *,
    selected_ky_index: int | jnp.ndarray,
    n_laguerre: int,
    n_hermite: int,
    nx: int,
    ny: int,
    lx: float,
    ly: float,
    params_linear: LinearParams | None,
    terms: LinearTerms | None,
    spectral_grid: Any | None = None,
    npol: int = 1,
) -> _SolverGeometryContext:
    geometry = geom
    raw_ntheta = int(jnp.asarray(geometry.theta).shape[0])
    if raw_ntheta < 1:
        raise ValueError("geometry must expose at least one theta sample")
    n_laguerre_int = int(n_laguerre)
    n_hermite_int = int(n_hermite)
    if n_laguerre_int < 1 or n_hermite_int < 1:
        raise ValueError("n_laguerre and n_hermite must be positive")
    if isinstance(npol, bool) or not isinstance(npol, (int, np.integer)) or npol < 1:
        raise ValueError(f"npol must be a positive integer, got {npol!r}")
    if spectral_grid is not None and npol != 1:
        raise ValueError("npol sets the built grid; spectral_grid carries its own z")

    if spectral_grid is None:
        cfg = CycloneBaseCase(
            grid=GridConfig(
                Nx=int(nx),
                Ny=int(ny),
                Nz=raw_ntheta,
                Lx=float(lx),
                Ly=float(ly),
                z_min=-np.pi * int(npol),
                z_max=np.pi * int(npol),
            )
        )
        full_grid = build_spectral_grid(cfg.grid)
        # a traced index (a vmap over k_y) skips the host range check
        if not isinstance(selected_ky_index, jax.core.Tracer):
            selected_ky_index = int(selected_ky_index)
            if not 0 <= selected_ky_index < int(full_grid.ky.size):
                raise ValueError("selected_ky_index is outside the ky grid")
        grid = select_ky_grid(full_grid, selected_ky_index)
    else:
        grid = spectral_grid
        if int(grid.ky.size) != 1:
            raise ValueError("spectral_grid must already select exactly one ky")
        if (
            bool(getattr(geometry, "theta_closed_interval", False))
            and raw_ntheta == int(grid.z.size) + 1
        ):
            geometry = geometry.trim_terminal_theta_point()
    ntheta = int(jnp.asarray(geometry.theta).shape[0])
    if int(grid.z.size) != ntheta:
        raise ValueError("spectral_grid z size must match the geometry theta size")
    linear_params = params_linear or _default_gradient_linear_params(geometry)
    linear_terms = terms or _default_gradient_linear_terms()
    cache = build_linear_cache(
        grid,
        geometry,
        linear_params,
        n_laguerre_int,
        n_hermite_int,
    )
    density = jnp.asarray(linear_params.density)
    if density.ndim > 1:
        raise ValueError("linear species parameters must be scalar or one-dimensional")
    species_shape = () if density.ndim == 0 else (int(density.size),)
    state_shape = species_shape + (
        n_laguerre_int,
        n_hermite_int,
        int(grid.ky.size),
        int(grid.kx.size),
        int(grid.z.size),
    )
    return _SolverGeometryContext(
        geometry=geometry,
        grid=grid,
        linear_params=linear_params,
        linear_terms=linear_terms,
        cache=cache,
        state_shape=state_shape,
    )


def _linear_rhs_phi(
    state_arr: jnp.ndarray,
    context: _SolverGeometryContext,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    return linear_rhs_cached(
        state_arr,
        context.cache,
        context.linear_params,
        terms=context.linear_terms,
        use_jit=False,
        use_custom_vjp=False,
    )


def _solver_operator_matrix(context: _SolverGeometryContext) -> jnp.ndarray:
    return explicit_complex_operator_matrix(
        lambda state_arr: _linear_rhs_phi(state_arr, context)[0],
        context.state_shape,
    )


def _flat_operator(context: _SolverGeometryContext) -> Any:
    """``operator((cache, linear_params), x)``: the linear RHS on flat vectors."""

    shape, terms = context.state_shape, context.linear_terms

    def operator(params: Any, vector: jnp.ndarray) -> jnp.ndarray:
        image, _phi = linear_rhs_cached(
            vector.reshape(shape),
            params[0],
            params[1],
            terms=terms,
            use_jit=False,
            use_custom_vjp=False,
        )
        return image.reshape(-1)

    return operator


def _dominant_linear_branch(context: _SolverGeometryContext) -> _DominantLinearBranch:
    dtype = jnp.result_type(context.cache.Jl.dtype, jnp.complex64)
    size = int(np.prod(context.state_shape))
    params = (context.cache, context.linear_params)
    eigenvalue, eigenvector = dominant_eigenpair(
        _flat_operator(context), size, dtype, params
    )
    state_arr = jnp.reshape(eigenvector, context.state_shape)
    _rhs, phi = _linear_rhs_phi(state_arr, context)
    return _DominantLinearBranch(eigenvalue=eigenvalue, state=state_arr, phi=phi)


def _finite_time_branch(
    context: _SolverGeometryContext,
    horizon: Any,
    metric: PropagatorMetric = "euclidean",
) -> _DominantLinearBranch:
    """:func:`finite_time_pair` of the solver operator: every propagated column.

    ``metric="free_energy"`` measures the propagator in the free-energy norm
    (:func:`free_energy_metric`, electrostatic only).
    """

    p = None
    if metric == "free_energy":
        terms, beta = context.linear_terms, context.linear_params.beta
        if (float(terms.apar) or float(terms.bpar)) and (
            _is_tracer(beta) or np.any(beta)
        ):
            raise ValueError("the free-energy metric is electrostatic (beta = 0)")
        mask = context.grid.dealias_mask  # all True on the grids built here
        if not _is_tracer(mask) and not np.all(np.asarray(mask)):
            raise ValueError(
                "the free-energy metric needs every mode of the grid kept: "
                "dealias_mask has False entries, where the metric is singular"
            )
        vol_fac = fieldline_quadrature_weights(context.geometry, context.grid)[0]
        p = free_energy_metric(
            context.cache, context.linear_params, vol_fac, context.state_shape
        )
    elif metric != "euclidean":
        raise ValueError(f"metric must be 'euclidean' or 'free_energy', got {metric!r}")
    eigenvalue, block = finite_time_pair(_solver_operator_matrix(context), horizon, p)
    state = jnp.reshape(block.T, (-1, *context.state_shape))
    phi = jax.vmap(lambda column: _linear_rhs_phi(column, context)[1])(state)
    return _DominantLinearBranch(eigenvalue=eigenvalue, state=state, phi=phi)


def _matrix_free_dominant_linear_branch(
    context: _SolverGeometryContext,
    *,
    config: AdaptiveLinearEigensolverConfig,
) -> _DominantLinearBranch:
    """Return a residual-certified primal with an implicit eigenpair tangent."""

    try:
        from solvax import eigenpair_reverse, propagator_eigenpairs  # type: ignore[attr-defined]
    except ImportError as error:
        raise RuntimeError("SOLVAX differentiable eigenpair API is required") from error

    operator_size = int(np.prod(context.state_shape))
    if operator_size < 3:
        raise ValueError(
            "adaptive-propagator requires an operator of size at least three"
        )
    krylov_dim = min(config.krylov_dim, operator_size - 1)
    restart_krylov_dim = min(config.restart_krylov_dim, operator_size - 1)
    stability_dimension = min(config.stability_dimension, operator_size - 1)
    adjoint_krylov_dim = min(config.adjoint_krylov_dim, operator_size - 1)
    flat_index = jnp.arange(operator_size, dtype=jnp.float64)
    start = jnp.reshape(
        jnp.exp(1j * (flat_index + 1.0) * jnp.asarray(0.6180339887498948)),
        context.state_shape,
    )
    primal_solutions: list[Any] = []

    def build(cache: Any):
        def apply(state: jnp.ndarray) -> jnp.ndarray:
            return linear_rhs_cached(
                state,
                cache,
                context.linear_params,
                terms=context.linear_terms,
                use_jit=False,
                use_custom_vjp=False,
            )[0]

        return apply

    def primal_solver(
        cache: Any,
        _apply: Any,
        initial: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        with jax.default_matmul_precision("highest"):  # TF32 misses the 1e3 eps gate
            solution = adaptive_propagator_eigenpair(
                initial,
                cache,
                context.linear_params,
                terms=context.linear_terms,
                krylov_dim=krylov_dim,
                restart_krylov_dim=restart_krylov_dim,
                candidate_count=config.candidate_count,
                max_restarts=config.max_restarts,
                tol=config.tolerance,
                chunk_horizon=config.chunk_horizon,
                stability_dimension=stability_dimension,
                stability_probe_count=config.stability_probe_count,
                stability_safety=config.stability_safety,
                max_stability_retries=config.max_stability_retries,
                exponential_krylov_dim=config.exponential_krylov_dim,
                exponential_horizon=config.exponential_horizon,
            )
        if not bool(solution.stable) or not bool(solution.converged):
            raise RuntimeError(
                "adaptive dominant eigenpair did not certify the continuous "
                f"operator: stable={solution.stable}, "
                f"residual={float(np.asarray(solution.residual)):.3e}, "
                f"restarts={solution.restarts}"
            )
        growth_gap = float(np.asarray(solution.candidate_growth_gap))
        if growth_gap < config.branch_gap_floor:
            raise RuntimeError(
                "dominant-growth branch is not locally isolated: "
                f"certified candidate gap {growth_gap:.3e} is below "
                f"{config.branch_gap_floor:.3e}"
            )
        primal_solutions.append(solution)
        return solution.eigenvalue, solution.eigenvector

    def left_solver(
        _cache: Any,
        apply: Any,
        initial: jnp.ndarray,
        value: complex,
    ) -> jnp.ndarray:
        if not primal_solutions:
            raise RuntimeError("left solve requires a certified primal pair")
        primal = primal_solutions[-1]
        transpose = jax.linear_transpose(apply, initial)

        @jax.jit
        def adjoint(vector: jnp.ndarray) -> jnp.ndarray:
            return jnp.conj(transpose(jnp.conj(vector))[0])

        # The adjoint pair is certified by the same relative residual as the
        # primal one, so it needs the same precision floor. These calls reach
        # solvax directly and would otherwise keep the unreachable request.
        adjoint_tol = certifiable_residual_tolerance(config.tolerance, initial.dtype)
        with jax.default_matmul_precision("highest"):  # as the primal solve
            if config.exponential_krylov_dim is None:
                candidates = propagator_eigenpairs(
                    adjoint,
                    initial,
                    dt=primal.filter_dt,
                    steps=primal.filter_steps,
                    krylov_dim=adjoint_krylov_dim,
                    candidates=config.candidate_count,
                    tol=adjoint_tol,
                )
            else:
                from solvax import exponential_eigenpairs  # type: ignore[attr-defined]

                candidates = exponential_eigenpairs(
                    adjoint,
                    initial,
                    horizon=config.exponential_horizon,
                    inner_krylov_dim=min(config.exponential_krylov_dim, operator_size),
                    outer_krylov_dim=adjoint_krylov_dim,
                    candidates=config.candidate_count,
                    tol=adjoint_tol,
                    restarts=config.max_restarts,
                )
        converged = np.asarray(candidates.converged, dtype=bool)
        if not np.any(converged):
            raise RuntimeError(
                "adjoint propagator did not certify the primal branch: "
                f"minimum residual={float(np.min(np.asarray(candidates.residuals))):.3e}"
            )
        values = np.asarray(candidates.eigenvalues)
        distances = np.where(converged, np.abs(values - np.conj(value)), np.inf)
        selected = int(np.argmin(distances))
        return candidates.eigenvectors[selected]

    term_config = linear_terms_to_term_config(context.linear_terms)

    def tangent_preconditioner(
        cache: Any,
        value: complex,
        right: jnp.ndarray,
        left: jnp.ndarray,
    ):
        _diagonal, apply_flat = build_shift_invert_preconditioner(
            right,
            cache,
            context.linear_params,
            term_config,
            jnp.asarray(value, dtype=right.dtype),
            config.sensitivity_preconditioner,
        )
        if apply_flat is None:
            raise RuntimeError("failed to construct the bordered preconditioner")

        def base_inverse(vector: jnp.ndarray) -> jnp.ndarray:
            return apply_flat(vector.reshape(right.size)).reshape(right.shape)

        inverse_right = base_inverse(right)
        denominator = 1.0 + jnp.vdot(left, inverse_right)
        safe_denominator = jnp.where(
            jnp.abs(denominator) > jnp.finfo(jnp.real(right).dtype).eps,
            denominator,
            1.0 + 0.0j,
        )

        def apply_preconditioner(vector: jnp.ndarray) -> jnp.ndarray:
            inverse_vector = base_inverse(vector)
            correction = jnp.vdot(left, inverse_vector) / safe_denominator
            return inverse_vector - inverse_right * correction

        return apply_preconditioner

    def transpose_propagator_solver(
        _cache: Any,
        _value: complex,
        right: jnp.ndarray,
        left: jnp.ndarray,
        transpose_bordered: Any,
        rhs: jnp.ndarray,
    ) -> jnp.ndarray:
        """Invert the transposed reduced resolvent by stable time marching."""

        if not primal_solutions:
            raise RuntimeError("sensitivity solve requires a certified primal pair")
        primal = primal_solutions[-1]
        border_mode = jnp.conj(left)

        def bilinear_dot(left_vector: jnp.ndarray, right_vector: jnp.ndarray):
            return jnp.sum(left_vector * right_vector)

        def transpose_shifted(vector: jnp.ndarray) -> jnp.ndarray:
            border = border_mode * bilinear_dot(right, vector)
            return transpose_bordered(vector) - border

        border_coefficient = bilinear_dot(right, rhs)
        projected_rhs = rhs - border_mode * border_coefficient
        dt = jnp.asarray(primal.filter_dt, dtype=jnp.real(rhs).dtype)

        def project(vector: jnp.ndarray) -> jnp.ndarray:
            return vector - border_mode * bilinear_dot(right, vector)

        def homogeneous_step(_index: int, vector: jnp.ndarray) -> jnp.ndarray:
            k1 = transpose_shifted(vector)
            k2 = transpose_shifted(vector + 0.5 * dt * k1)
            k3 = transpose_shifted(vector + 0.5 * dt * k2)
            k4 = transpose_shifted(vector + dt * k3)
            return project(vector + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

        def affine_step(_index: int, vector: jnp.ndarray) -> jnp.ndarray:
            def action(state: jnp.ndarray) -> jnp.ndarray:
                return transpose_shifted(state) - projected_rhs

            k1 = action(vector)
            k2 = action(vector + 0.5 * dt * k1)
            k3 = action(vector + 0.5 * dt * k2)
            k4 = action(vector + dt * k3)
            return project(vector + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4))

        def propagate(vector: jnp.ndarray) -> jnp.ndarray:
            return jax.lax.fori_loop(
                0,
                primal.filter_steps,
                homogeneous_step,
                vector,
            )

        affine_source = jax.lax.fori_loop(
            0,
            primal.filter_steps,
            affine_step,
            jnp.zeros_like(rhs),
        )

        # Solve the fixed point of one stable propagator chunk rather than
        # waiting for stationary iteration. GMRES chooses the optimal
        # polynomial in the time-stepper, accelerating weakly damped modes
        # while retaining an O(n) matrix-free operator.
        from solvax import gmres

        # The acceptance below returns NaN on rejection, so an unreachable
        # threshold deletes the gradient. The
        # inner solve keeps aiming a decade tighter than the acceptance.
        accept_rtol = certifiable_residual_tolerance(config.sensitivity_rtol, rhs.dtype)
        solve_rtol = certifiable_residual_tolerance(
            0.1 * config.sensitivity_rtol, rhs.dtype
        )
        fixed_point = gmres(
            lambda vector: vector - propagate(vector),
            affine_source,
            restart=config.sensitivity_krylov_dim,
            rtol=solve_rtol,
            max_restarts=config.sensitivity_max_restarts,
        )
        reduced_solution = fixed_point.x
        rhs_norm = jnp.linalg.norm(rhs)
        threshold = accept_rtol * rhs_norm
        solution = reduced_solution + border_coefficient * border_mode
        full_residual = jnp.linalg.norm(rhs - transpose_bordered(solution))
        converged = fixed_point.converged & (full_residual <= threshold)
        return jnp.where(converged, solution, jnp.full_like(solution, jnp.nan))

    eigenvalue, state_arr = eigenpair_reverse(
        context.cache,
        build,
        start,
        primal_solver=primal_solver,
        left_solver=left_solver,
        tangent_preconditioner=(
            tangent_preconditioner
            if config.sensitivity_solver == "gmres"
            or config.exponential_krylov_dim is not None
            else None
        ),
        transpose_tangent_solver=(
            transpose_propagator_solver
            if config.sensitivity_solver == "propagator"
            and config.exponential_krylov_dim is None
            else None
        ),
        sensitivity_rtol=certifiable_residual_tolerance(
            config.sensitivity_rtol, start.dtype
        ),
        sensitivity_restart=config.sensitivity_restart,
        sensitivity_max_restarts=config.sensitivity_max_restarts,
        condition_limit=config.condition_limit,
    )
    _rhs, phi = _linear_rhs_phi(state_arr, context)
    return _DominantLinearBranch(eigenvalue=eigenvalue, state=state_arr, phi=phi)


def _linear_transport_weights(
    geom: Any,
    context: _SolverGeometryContext,
    branch: _DominantLinearBranch,
) -> _LinearTransportWeights:
    """Flux weights and ``kperp_eff2`` as ratios of sums over the branch's columns.

    One column for an eigenvector; for the propagated block of
    :func:`_finite_time_branch` the sums are traces, ``tr(X^H H X) / tr(X^H N
    X)``, with ``N`` the ``phi_rms`` norm of
    :func:`~gkx.diagnostics.quasilinear_transport.phi_norm2`. The norm is
    floored at 1e-30 after the sum over columns, so the traces stay invariant
    under a unitary mix of the columns; a block with ``phi = 0`` gives zero
    weights with derivatives up to 1e30.
    """

    vol_fac, flux_fac = fieldline_quadrature_weights(geom, context.grid)
    state, phi = branch.state, branch.phi
    if state.ndim == len(context.state_shape):
        state, phi = state[None], phi[None]

    def sums(state: jnp.ndarray, phi: jnp.ndarray) -> jnp.ndarray:
        cache, params, zero = context.cache, context.linear_params, jnp.zeros_like(phi)
        args = (state, phi, zero, zero, cache, context.grid, params, flux_fac)
        weights = spectral_phi_weights(phi, cache, vol_fac)
        return jnp.stack(
            [
                jnp.sum(weights),
                jnp.sum(cache.kperp2 * weights),
                jnp.real(jnp.sum(heat_flux_species(*args))),
                jnp.real(jnp.sum(particle_flux_species(*args))),
            ]
        )

    norm2, kperp, heat, particle = jnp.sum(jax.vmap(sums)(state, phi), axis=0)
    norm2 = jnp.maximum(norm2, 1.0e-30)
    return _LinearTransportWeights(
        kperp_eff2=kperp / norm2,
        heat_flux_weight=heat / norm2,
        particle_flux_weight=particle / norm2,
    )


def solver_scalar_objective_from_vector(
    objective_vector: jnp.ndarray | np.ndarray,
    objective: SolverScalarObjective = "growth",
) -> jnp.ndarray:
    """Select one scalar objective from ``SOLVER_OBJECTIVE_NAMES``.

    This tiny selector names the scalar being
    minimized and centralizes aliases used by the examples:
    ``growth -> gamma``, ``frequency -> omega``, and
    ``quasilinear_flux -> mixing_length_heat_flux_proxy``.
    """

    key = str(objective).strip()
    canonical = _SOLVER_OBJECTIVE_ALIASES.get(key, key)
    if canonical not in _SOLVER_OBJECTIVE_INDEX:
        valid = sorted(set(_SOLVER_OBJECTIVE_INDEX) | set(_SOLVER_OBJECTIVE_ALIASES))
        raise ValueError(
            f"unknown solver objective {objective!r}; expected one of {valid}"
        )
    vector = jnp.ravel(jnp.asarray(objective_vector))
    if int(vector.size) != len(SOLVER_OBJECTIVE_NAMES):
        raise ValueError(
            f"objective_vector must have length {len(SOLVER_OBJECTIVE_NAMES)}"
        )
    return vector[_SOLVER_OBJECTIVE_INDEX[canonical]]


def solver_linear_operator_matrix_from_geometry(
    geom: Any,
    *,
    spectral_grid: Any | None = None,
    selected_ky_index: int | jnp.ndarray = 1,
    n_laguerre: int = 2,
    n_hermite: int = 3,
    nx: int = 1,
    ny: int = 4,
    lx: float = 6.0,
    ly: float = 12.0,
    npol: int = 1,
    params_linear: LinearParams | None = None,
    terms: LinearTerms | None = None,
) -> jnp.ndarray:
    """Materialize the complex linear-RHS operator for one solver geometry.

    This helper exposes the exact matrix whose dominant eigenvalue is used by
    :func:`solver_growth_rate_from_geometry`. It is intended for branch
    locality and AD/finite-difference admission gates; production time
    integration should continue to call the RHS directly.
    """

    context = _solver_geometry_context(
        geom,
        spectral_grid=spectral_grid,
        selected_ky_index=selected_ky_index,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        nx=nx,
        ny=ny,
        lx=lx,
        ly=ly,
        npol=npol,
        params_linear=params_linear,
        terms=terms,
    )
    return _solver_operator_matrix(context)


def solver_objective_vector_from_geometry(
    geom: Any,
    *,
    spectral_grid: Any | None = None,
    selected_ky_index: int | jnp.ndarray = 1,
    n_laguerre: int = 2,
    n_hermite: int = 3,
    nx: int = 1,
    ny: int = 4,
    lx: float = 6.0,
    ly: float = 12.0,
    npol: int = 1,
    params_linear: LinearParams | None = None,
    terms: LinearTerms | None = None,
    eigensolver: LinearEigensolver = "dense",
    adaptive_config: AdaptiveLinearEigensolverConfig | None = None,
    horizon: float = 8.0,
    propagator_metric: PropagatorMetric = "euclidean",
) -> jnp.ndarray:
    """Evaluate dominant linear/quasilinear observables from geometry.

    This is a reusable value-level objective builder for optimization drivers
    and examples. It builds the production linear RHS on the supplied
    solver-ready flux-tube geometry, selects the maximum-growth eigenbranch,
    and returns the ordered ``SOLVER_OBJECTIVE_NAMES`` vector.

    ``eigensolver="adaptive-propagator"`` avoids materializing the dense
    operator, certifies the continuous residual, and differentiates the
    eigenpair implicitly. It remains explicit opt-in until branch-continuity
    gates admit a production optimization. The default dense path preserves
    established results. Pass a runtime ``spectral_grid`` that has already
    selected one ky to preserve linked stellarator boundary conditions;
    otherwise a periodic single-ky grid is built from the scalar grid options.
    One-dimensional species parameters add the leading multi-species state
    axis automatically. ``eigensolver="finite-time"`` selects no eigenpair: it
    evaluates the same observables as traces over every state propagated over
    ``horizon`` (:func:`_finite_time_branch`) in the norm ``propagator_metric``
    names (:func:`finite_time_pair`). ``npol`` is the number of
    poloidal turns the geometry's theta samples span: the built grid covers
    ``[-pi npol, pi npol)`` with periodic ends.
    """

    context = _solver_geometry_context(
        geom,
        spectral_grid=spectral_grid,
        selected_ky_index=selected_ky_index,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        nx=nx,
        ny=ny,
        lx=lx,
        ly=ly,
        npol=npol,
        params_linear=params_linear,
        terms=terms,
    )
    if propagator_metric not in get_args(PropagatorMetric):
        raise ValueError(
            f"metric must be 'euclidean' or 'free_energy', got {propagator_metric!r}"
        )
    if eigensolver == "dense":
        branch = _dominant_linear_branch(context)
    elif eigensolver == "finite-time":
        branch = _finite_time_branch(context, horizon, propagator_metric)
    elif eigensolver == "adaptive-propagator":
        branch = _matrix_free_dominant_linear_branch(
            context,
            config=adaptive_config or AdaptiveLinearEigensolverConfig(),
        )
    else:
        raise ValueError(
            "eigensolver must be 'dense', 'adaptive-propagator' or 'finite-time', "
            f"got {eigensolver!r}"
        )
    weights = _linear_transport_weights(context.geometry, context, branch)
    gamma = jnp.real(branch.eigenvalue)
    omega = -jnp.imag(branch.eigenvalue)  # the runtime's sign: omega = -Im(lambda)
    kperp_for_flux = jnp.maximum(
        weights.kperp_eff2, jnp.asarray(1.0e-12, dtype=weights.kperp_eff2.dtype)
    )
    ql_proxy = saturated_flux_from_linear_weight(
        weights.heat_flux_weight,
        gamma,
        kperp_for_flux,
        include_stable_modes=True,
    )
    return jnp.asarray(
        [
            gamma,
            omega,
            weights.kperp_eff2,
            weights.heat_flux_weight,
            weights.particle_flux_weight,
            ql_proxy,
        ]
    )


def stack_flux_tube_geometries(geometries: Any) -> Any:
    """Stack same-shape tubes on a new leading axis, ready for the batched table.

    A leaf that is the same Python number in every tube (``bessel_bmag_power``,
    a fixed ``R0``) stays a Python number: the solver reads such leaves on the
    host, and a stacked copy would be a tracer inside the batch.
    """

    def stack(*leaves: Any) -> Any:
        first = leaves[0]
        if isinstance(first, (bool, int, float)) and all(x == first for x in leaves):
            return first
        return jnp.stack(leaves)

    return jax.tree.map(stack, *geometries)


def solver_objective_table_from_geometries(
    geometries: Any,
    ky_indices: Any,
    *,
    n_laguerre: int = 2,
    n_hermite: int = 3,
    nx: int = 1,
    ny: int = 4,
    lx: float = 6.0,
    ly: float = 12.0,
    npol: int = 1,
    params_linear: LinearParams | None = None,
    terms: LinearTerms | None = None,
    eigensolver: Literal["dense", "finite-time"] = "dense",
    horizon: Any = 8.0,
    propagator_metric: PropagatorMetric = "euclidean",
) -> jnp.ndarray:
    """Objective vectors of many tubes and ``k_y`` in one compiled call.

    ``geometries`` is one geometry whose array leaves carry a leading tube axis
    (:func:`stack_flux_tube_geometries`); every tube has the same number of
    points. The result has shape ``(tube, ky, len(SOLVER_OBJECTIVE_NAMES))`` and
    equals the Python loop over :func:`solver_objective_vector_from_geometry`
    to round-off. ``params_linear=None`` takes the default drive with the
    Hermite-closure scale from each tube's ``gradpar_value``; a supplied
    ``params_linear`` is used as given. ``eigensolver`` is ``"dense"`` or
    ``"finite-time"``, with ``horizon`` one number or one per (tube, ky) (any
    shape that reshapes to it, e.g. ``(surface, alpha, ky)``);
    ``propagator_metric`` as in :func:`solver_objective_vector_from_geometry`.
    """

    def vector(geom: Any, ky_index: jnp.ndarray, horizon: Any) -> jnp.ndarray:
        params = params_linear
        if params is None:
            params = dataclasses.replace(
                _default_gradient_linear_params(), kpar_scale=geom.gradpar_value
            )
        return solver_objective_vector_from_geometry(
            geom,
            selected_ky_index=ky_index,
            n_laguerre=n_laguerre,
            n_hermite=n_hermite,
            nx=nx,
            ny=ny,
            lx=lx,
            ly=ly,
            npol=npol,
            params_linear=params,
            terms=terms,
            eigensolver=eigensolver,
            horizon=horizon,
            propagator_metric=propagator_metric,
        )

    ky = jnp.atleast_1d(jnp.asarray(ky_indices))
    shape = (int(jnp.shape(geometries.theta)[0]), int(ky.size))
    horizons = np.asarray(horizon, dtype=float)  # one per (tube, ky), or one for all
    horizons = np.broadcast_to(
        horizons.reshape(-1, shape[1]) if horizons.ndim else horizons, shape
    )
    over_ky = jax.vmap(vector, in_axes=(None, 0, 0))
    axes = jax.tree.map(lambda leaf: 0 if hasattr(leaf, "shape") else None, geometries)
    return jax.vmap(over_ky, in_axes=(axes, None, 0))(
        geometries, ky, jnp.asarray(horizons)
    )


def solver_growth_rate_from_geometry(
    geom: Any,
    *,
    spectral_grid: Any | None = None,
    selected_ky_index: int | jnp.ndarray = 1,
    n_laguerre: int = 2,
    n_hermite: int = 3,
    nx: int = 1,
    ny: int = 4,
    lx: float = 6.0,
    ly: float = 12.0,
    npol: int = 1,
    params_linear: LinearParams | None = None,
    terms: LinearTerms | None = None,
    eigensolver: Literal["dense", "sparse-direct"] = "dense",
    shift: complex | None = None,
    candidates: int = 12,
) -> jnp.ndarray:
    """Evaluate the dominant linear growth rate, differentiable in both AD modes.

    The dense default differentiates in both modes through
    :func:`gkx.objectives.eigen.dominant_eigenpair`.

    ``eigensolver="sparse-direct"`` assembles the operator's exact sparse matrix
    from compressed products, factors ``A - shift I`` once on the host
    (``solvax.sparse_eigenvalue``) and returns the largest growth rate among the
    ``candidates`` eigenvalues nearest ``shift`` (a warm start such as the
    previous optimizer step's eigenvalue). Its gradient is one operator VJP at
    the right eigenvector, weighted by the left eigenvector from the same
    factorization. It needs a SOLVAX with ``sparse_eigenvalue``, returns NaN if
    either eigenpair misses a 1e-9 residual, and finds only eigenvalues near
    ``shift``: the dense default searches the whole spectrum.
    """

    context = _solver_geometry_context(
        geom,
        spectral_grid=spectral_grid,
        selected_ky_index=selected_ky_index,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        nx=nx,
        ny=ny,
        lx=lx,
        ly=ly,
        npol=npol,
        params_linear=params_linear,
        terms=terms,
    )
    if eigensolver == "dense":
        return jnp.real(_dominant_linear_branch(context).eigenvalue)
    if eigensolver != "sparse-direct":
        raise ValueError(
            f"eigensolver must be 'dense' or 'sparse-direct', got {eigensolver!r}"
        )
    if shift is None:
        raise ValueError("eigensolver='sparse-direct' requires a shift")
    return jnp.real(_sparse_direct_eigenvalue(context, complex(shift), candidates))


def solver_finite_time_growth_from_geometry(
    geom: Any,
    *,
    horizon: float,
    **operator_options: Any,
) -> jnp.ndarray:
    """:func:`finite_time_growth_rate` of the operator of :func:`solver_growth_rate_from_geometry`.

    ``operator_options`` are those of
    :func:`solver_linear_operator_matrix_from_geometry`.
    """

    matrix = solver_linear_operator_matrix_from_geometry(geom, **operator_options)
    return finite_time_growth_rate(matrix, horizon)


def _sparse_direct_eigenvalue(
    context: _SolverGeometryContext, shift: complex, candidates: int
) -> jnp.ndarray:
    from solvax import (
        CsrPattern,
        column_groups,
        csr_data_from_products,
        sparse_eigenvalue,
    )

    shape = context.state_shape
    nz = int(shape[-1])
    n = int(np.prod(shape))
    blocks = n // nz

    operator = _flat_operator(context)
    params = (context.cache, context.linear_params)
    # The sparsity pattern is structural, so it is probed on a concrete
    # stand-in: traced leaves (under jit/grad) are replaced by generic values.
    rng = np.random.default_rng(0)
    probe_params = jax.tree.map(
        lambda leaf: (
            jnp.asarray(rng.uniform(0.5, 1.5, leaf.shape), leaf.dtype)
            if isinstance(leaf, jax.core.Tracer)
            else leaf
        ),
        params,
    )
    with jax.ensure_compile_time_eval():
        probe = jax.jit(jax.vmap(lambda x: operator(probe_params, x)))
        # Moment graph: a unit at two z of each (moment) block shows which blocks it
        # reaches, and whether only at its own z (z-local) or along the whole chain.
        local = np.zeros((blocks, blocks), bool)
        chain = np.zeros((blocks, blocks), bool)
        for z0 in {nz // 3, (2 * nz) // 3}:
            seeds = np.zeros((blocks, blocks, nz))
            seeds[np.arange(blocks), np.arange(blocks), z0] = 1.0
            hit = np.abs(np.asarray(probe(jnp.asarray(seeds.reshape(blocks, n)))))
            hit = hit.reshape(blocks, blocks, nz) > 0
            away = np.delete(hit, z0, axis=2).any(axis=2)
            chain |= away.T
            local |= (hit[:, :, z0] & ~away).T
    local = (local | np.eye(blocks, dtype=bool)) & ~chain
    import scipy.sparse as sp

    mask = (
        sp.kron(sp.csr_matrix(local), sp.identity(nz))
        + sp.kron(sp.csr_matrix(chain), sp.csr_matrix(np.ones((nz, nz))))
    ).tocsr()
    mask.sort_indices()
    pattern = CsrPattern(mask.indptr, mask.indices, mask.shape)
    groups = column_groups(mask)
    seeds = np.zeros((len(groups), n))
    for g, columns in enumerate(groups):
        seeds[g, columns] = 1.0
    dtype = jnp.result_type(context.cache.Jl.dtype, jnp.complex64)
    products = jax.vmap(lambda x: operator(params, x))(jnp.asarray(seeds, dtype))
    values = csr_data_from_products(pattern, groups, products)
    return sparse_eigenvalue(
        operator,
        params,
        pattern,
        values,
        shift,
        candidates=min(candidates, n - 2),
        residual_tolerance=1.0e-9,
    ).value


__all__ = [
    "AdaptiveLinearEigensolverConfig",
    "LinearEigensolver",
    "PropagatorMetric",
    "SOLVER_OBJECTIVE_NAMES",
    "SolverScalarObjective",
    "finite_time_growth_rate",
    "_default_gradient_linear_params",
    "_default_gradient_linear_terms",
    "solver_finite_time_growth_from_geometry",
    "solver_growth_rate_from_geometry",
    "solver_linear_operator_matrix_from_geometry",
    "solver_objective_table_from_geometries",
    "solver_objective_vector_from_geometry",
    "solver_scalar_objective_from_vector",
    "stack_flux_tube_geometries",
]
