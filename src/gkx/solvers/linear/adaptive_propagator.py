"""Adaptive, residual-certified full-operator propagator eigensolve.

The Hermite-banded shift-invert (:func:`banded_ritz_pairs`) is the direct route
to the same eigenpairs and shares the file's eigenpair contract.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from functools import partial

from gkx.operators.linear.cache_arrays import keep_moments
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
    linear_terms_to_term_config,
)
from gkx.solvers.linear.krylov_algorithms import (
    _apply_operator,
    _linked_covered_mode_mask,
    _omega_scale,
    _project_to_linked_cover,
    _require_linked_cover_seed,
    dominant_eigenpair_propagator_cached,
    _advance_rk4,
    _arnoldi,
)
from gkx.terms.config import TermConfig


@partial(
    jax.jit,
    static_argnames=("krylov_dim", "propagator_steps", "candidates"),
)
def dominant_eigenpairs_propagator_cached(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: TermConfig,
    *,
    krylov_dim: int,
    dt: float,
    propagator_steps: int,
    candidates: int,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Extract several leading-growth candidates from one filtered subspace.

    Near a branch crossing, roundoff in ``|exp(T lambda)|`` can reverse two
    almost equal growth rates even when both eigenvectors are already resolved.
    Returning the leading projected candidates and ranking their continuous
    Rayleigh values avoids another propagator pass and makes the cold path
    branch-cluster aware.
    """

    if not 1 <= candidates <= krylov_dim:
        raise ValueError("candidates must lie in [1, krylov_dim]")
    if propagator_steps < 1:
        raise ValueError("propagator_steps must be positive")
    dt_val = jnp.asarray(dt, dtype=jnp.real(v0).dtype)

    def apply_prop(x, cache, params, term_cfg):
        return jax.lax.fori_loop(
            0,
            propagator_steps,
            lambda _index, state: _advance_rk4(
                state,
                cache,
                params,
                term_cfg,
                dt_val,
            ),
            x,
        )

    basis, projected = _arnoldi(
        v0,
        apply_prop,
        cache,
        params,
        term_cfg,
        krylov_dim,
    )
    eigenvalues, coefficients = jnp.linalg.eig(
        projected[:krylov_dim, :krylov_dim],
    )
    candidate_indices = jnp.argsort(jnp.abs(eigenvalues))[-candidates:][::-1]
    # Lift Ritz vectors with full contraction precision. Reduced-precision
    # matrix products can otherwise exceed the residual certification floor
    # before the lifted vectors reach the convergence check.
    lifted = jnp.tensordot(
        coefficients[:, candidate_indices].T,
        basis[:krylov_dim],
        axes=1,
        precision=jax.lax.Precision.HIGHEST,
    )
    flattened = lifted.reshape((candidates, -1))
    norms = jnp.linalg.norm(flattened, axis=1)
    safe_norms = jnp.where(norms > 0.0, norms, 1.0)
    vectors = (flattened / safe_norms[:, None]).reshape((candidates, *v0.shape))

    def certify(vector):
        image = _apply_operator(vector, cache, params, term_cfg)
        denominator = jnp.vdot(vector, vector)
        safe_denominator = jnp.where(
            denominator != 0.0,
            denominator,
            1.0 + 0.0j,
        )
        value = jnp.vdot(vector, image) / safe_denominator
        residual = jnp.linalg.norm(image - value * vector)
        residual = residual / jnp.maximum(
            jnp.abs(value) * jnp.linalg.norm(vector),
            jnp.finfo(jnp.real(vector).dtype).tiny,
        )
        return value, residual

    values, residuals = jax.vmap(certify)(vectors)
    return values, vectors, residuals


_RESIDUAL_NOISE_EPS = 1.0e3


def certifiable_residual_tolerance(tol: float, dtype: DTypeLike) -> float:
    """Raise a residual gate to the noise floor of the arithmetic feeding it.

    A relative residual bottoms out a few ``eps`` above zero at every precision,
    so an absolute gate that is comfortable in ``float64`` can sit below
    anything ``float32`` can ever produce. Such a gate certifies nothing and
    only burns restarts on an answer that is already as good as the dtype
    allows. A request the working precision can reach is honored unchanged.
    """

    return max(float(tol), _RESIDUAL_NOISE_EPS * float(np.finfo(np.dtype(dtype)).eps))


class AdaptivePropagatorSolution(NamedTuple):
    """Certified pair plus the branch-cluster diagnostics from its last restart."""

    eigenvalue: jax.Array
    eigenvector: jax.Array
    residual: jax.Array
    converged: bool
    stable: bool
    restarts: int
    operator_applications: int
    filter_dt: float
    filter_steps: int
    filter_horizon: float
    filter_growth_defect: float
    candidate_eigenvalues: jax.Array
    candidate_residuals: jax.Array
    candidate_growth_gap: jax.Array
    candidate_overlaps: jax.Array
    selected_candidate_index: int
    continuation_overlap: jax.Array
    selected_spectral_gap: jax.Array
    continued: bool
    continuation_passed: bool


def _certified_candidates(
    values: jax.Array,
    vectors: jax.Array,
    residuals: jax.Array,
    tol: float,
) -> jax.Array:
    """Reject zero and non-finite vectors even when their residual is zero."""

    norms = jnp.linalg.norm(vectors.reshape((vectors.shape[0], -1)), axis=1)
    finite = (
        jnp.isfinite(jnp.real(values))
        & jnp.isfinite(jnp.imag(values))
        & jnp.isfinite(residuals)
        & jnp.isfinite(norms)
    )
    return finite & (norms > jnp.sqrt(jnp.finfo(norms.dtype).eps)) & (residuals < tol)


def _candidate_overlap_scores(
    reference: jax.Array,
    vectors: jax.Array,
    *,
    anchor: jax.Array | None,
) -> jax.Array:
    """Return phase-invariant right or biorthogonal continuation scores."""

    reference_flat = jnp.reshape(reference, (-1,))
    vectors_flat = jnp.reshape(vectors, (vectors.shape[0], -1))
    numerator = jnp.abs(jnp.einsum("n,kn->k", jnp.conj(reference_flat), vectors_flat))
    vector_norms = jnp.linalg.norm(vectors_flat, axis=1)
    tiny = jnp.finfo(jnp.real(vectors).dtype).tiny
    if anchor is None:
        denominator = jnp.linalg.norm(reference_flat) * vector_norms
        return numerator / jnp.maximum(denominator, tiny)
    anchor_flat = jnp.reshape(anchor, (-1,))
    anchor_projection = jnp.abs(jnp.vdot(reference_flat, anchor_flat))
    anchor_projection /= jnp.maximum(jnp.linalg.norm(anchor_flat), tiny)
    normalized_projection = numerator / jnp.maximum(vector_norms, tiny)
    return normalized_projection / jnp.maximum(anchor_projection, tiny)


def adaptive_propagator_eigenpair(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None = None,
    *,
    krylov_dim: int = 16,
    max_restarts: int = 4,
    tol: float = 1.0e-10,
    chunk_horizon: float = 30.0,
    stability_dimension: int = 12,
    stability_probe_count: int = 2,
    stability_safety: float = 0.9,
    max_stability_retries: int = 2,
    restart_krylov_dim: int | None = None,
    candidate_count: int = 1,
    continuation_vector: jnp.ndarray | None = None,
    continuation_covector: jnp.ndarray | None = None,
    continuation_overlap_floor: float = 0.0,
    continuation_spectral_gap_floor: float = 0.0,
    exponential_krylov_dim: int | None = None,
    exponential_horizon: float = 5.0,
) -> AdaptivePropagatorSolution:
    """Adapt RK4 stability, horizon, and corrective-subspace cost.

    A supplied continuation covector selects the certified candidate maximizing
    ``|w_previous**H v_candidate|``. A right reference is the normalized-overlap
    fallback when a left vector is unavailable. This follows one physical mode
    through a growth-rate crossing instead of silently switching to the newly
    dominant branch.

    ``tol`` gates a relative residual built from operator applications in the
    dtype of ``v0``, so it is raised to that dtype's noise floor. The default
    is a strict ``float64`` gate; the same call certifies in ``float32`` at the
    tightest residual single precision can actually deliver.
    """

    from solvax import adaptive_eigenpair, estimate_rk4_timestep

    restart_dimension = (
        krylov_dim if restart_krylov_dim is None else int(restart_krylov_dim)
    )
    if chunk_horizon <= 0.0 or max_stability_retries < 0:
        raise ValueError("chunk_horizon must be positive and retries non-negative")
    if krylov_dim < 2 or restart_dimension < 2:
        raise ValueError("Krylov dimensions must be at least two")
    if not 1 <= candidate_count <= min(krylov_dim, restart_dimension):
        raise ValueError("candidate_count must fit every Krylov subspace")
    if continuation_vector is not None and continuation_vector.shape != v0.shape:
        raise ValueError("continuation_vector must have the same shape as v0")
    if continuation_covector is not None and continuation_covector.shape != v0.shape:
        raise ValueError("continuation_covector must have the same shape as v0")
    continued = continuation_covector is not None or continuation_vector is not None
    if continued and candidate_count < 2:
        raise ValueError("continuation requires at least two candidates")
    if continuation_overlap_floor < 0.0:
        raise ValueError("continuation_overlap_floor must be non-negative")
    if continuation_spectral_gap_floor < 0.0:
        raise ValueError("continuation_spectral_gap_floor must be non-negative")
    covered = _linked_covered_mode_mask(cache)
    if covered is not None:
        # Modes outside every linked chain are decoupled neutral drift waves;
        # a seed component there is never part of a chain eigenvector.
        v0 = _project_to_linked_cover(v0, covered)
        _require_linked_cover_seed(v0)
    tol = certifiable_residual_tolerance(tol, v0.dtype)
    selection_reference = (
        continuation_covector
        if continuation_covector is not None
        else continuation_vector
    )
    term_cfg = linear_terms_to_term_config(terms)

    def apply(state: jnp.ndarray) -> jnp.ndarray:
        return _apply_operator(state, cache, params, term_cfg)

    if exponential_krylov_dim is not None:
        from solvax import exponential_eigenpairs

        if continued:
            raise ValueError(
                "exponential cold discovery does not replace continuation selection"
            )
        inner_dimension = min(int(exponential_krylov_dim), v0.size)
        if inner_dimension < 2 or exponential_horizon <= 0.0:
            raise ValueError("exponential dimension and horizon must both be positive")
        modes = exponential_eigenpairs(
            apply,
            v0,
            horizon=exponential_horizon,
            inner_krylov_dim=inner_dimension,
            outer_krylov_dim=krylov_dim,
            candidates=candidate_count,
            tol=tol,
            restarts=max_restarts,
        )
        certified = _certified_candidates(
            modes.eigenvalues, modes.eigenvectors, modes.residuals, tol
        )
        selected_index = int(
            np.asarray(
                jnp.argmax(jnp.where(certified, jnp.real(modes.eigenvalues), -jnp.inf))
            )
        )
        selected_value = modes.eigenvalues[selected_index]
        ordered_growth = jnp.sort(
            jnp.where(certified, jnp.real(modes.eigenvalues), -jnp.inf)
        )[::-1]
        growth_gap = (
            jnp.where(
                jnp.sum(certified) >= 2,
                ordered_growth[0] - ordered_growth[1],
                jnp.inf,
            )
            if candidate_count >= 2
            else jnp.asarray(jnp.inf, dtype=jnp.real(selected_value).dtype)
        )
        indices = jnp.arange(candidate_count)
        spectral_gap = jnp.min(
            jnp.where(
                indices != selected_index,
                jnp.abs(modes.eigenvalues - selected_value),
                jnp.inf,
            )
        )
        return AdaptivePropagatorSolution(
            eigenvalue=selected_value,
            eigenvector=modes.eigenvectors[selected_index],
            residual=modes.residuals[selected_index],
            converged=bool(np.asarray(certified[selected_index])),
            stable=True,
            restarts=max_restarts,
            operator_applications=modes.operator_applications,
            filter_dt=exponential_horizon,
            filter_steps=1,
            filter_horizon=exponential_horizon,
            filter_growth_defect=0.0,
            candidate_eigenvalues=modes.eigenvalues,
            candidate_residuals=modes.residuals,
            candidate_growth_gap=growth_gap,
            candidate_overlaps=jnp.full(
                (candidate_count,),
                jnp.nan,
                dtype=jnp.real(selected_value).dtype,
            ),
            selected_candidate_index=selected_index,
            continuation_overlap=jnp.asarray(
                jnp.nan, dtype=jnp.real(selected_value).dtype
            ),
            selected_spectral_gap=spectral_gap,
            continued=False,
            continuation_passed=True,
        )

    estimate = estimate_rk4_timestep(
        apply,
        v0,
        dimension=min(max(stability_dimension, 2), v0.size - 1),
        probe_count=stability_probe_count,
        safety=stability_safety,
    )
    solution = None
    operator_applications = estimate.operator_applications
    candidate_records: list[
        tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
    ] = []
    for retry in range(max_stability_retries + 1):
        dt_limit = estimate.dt / 2**retry
        steps = max(int(np.ceil(chunk_horizon / dt_limit)), 1)
        dt = chunk_horizon / steps
        restart_dimensions: list[int] = []

        def restart_once(vector: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
            dimension = krylov_dim if not restart_dimensions else restart_dimension
            restart_dimensions.append(dimension)
            if candidate_count == 1:
                return dominant_eigenpair_propagator_cached(
                    vector,
                    v0,
                    cache,
                    params,
                    term_cfg,
                    krylov_dim=dimension,
                    restarts=1,
                    dt=dt,
                    propagator_steps=steps,
                    omega_min_factor=0.0,
                    omega_target_factor=0.0,
                    omega_cap_factor=2.0,
                    omega_sign=0,
                    select_overlap=False,
                )
            values, vectors, residuals = dominant_eigenpairs_propagator_cached(
                vector,
                cache,
                params,
                term_cfg,
                krylov_dim=dimension,
                dt=dt,
                propagator_steps=steps,
                candidates=candidate_count,
            )
            certified = _certified_candidates(values, vectors, residuals, tol)
            if selection_reference is None:
                scores = jnp.full(
                    (candidate_count,),
                    jnp.nan,
                    dtype=jnp.real(values).dtype,
                )
                ranking = jnp.real(values)
            else:
                scores = _candidate_overlap_scores(
                    selection_reference,
                    vectors,
                    anchor=(
                        continuation_vector
                        if continuation_covector is not None
                        else None
                    ),
                )
                ranking = scores
            admissible = jnp.where(certified, ranking, -jnp.inf)
            selected = jnp.where(jnp.any(certified), jnp.argmax(admissible), 0)
            candidate_records.append((values, residuals, scores, certified, selected))
            return values[selected], vectors[selected]

        solution = adaptive_eigenpair(
            apply,
            restart_once,
            v0,
            tol=tol,
            max_restarts=max_restarts,
            filter_dt=dt,
            filter_steps=steps,
            applications_per_restart=0,
            base_operator_applications=0,
        )
        operator_applications += (
            solution.operator_applications
            + (candidate_count - 1) * len(restart_dimensions)
            + 4 * steps * sum(restart_dimensions)
        )
        if solution.stable and solution.converged:
            break
    assert solution is not None
    if candidate_records:
        (
            candidate_values,
            candidate_residuals,
            candidate_overlaps,
            certified,
            selected_index_array,
        ) = candidate_records[-1]
        selected_index = int(np.asarray(selected_index_array))
    else:
        candidate_values = jnp.reshape(solution.eigenvalue, (1,))
        candidate_residuals = jnp.reshape(solution.residual, (1,))
        candidate_overlaps = jnp.full(
            (1,),
            jnp.nan,
            dtype=jnp.real(solution.eigenvalue).dtype,
        )
        certified = _certified_candidates(
            candidate_values,
            jnp.expand_dims(solution.eigenvector, 0),
            candidate_residuals,
            tol,
        )
        selected_index = 0
    certified_growth = jnp.where(
        certified,
        jnp.real(candidate_values),
        -jnp.inf,
    )
    ordered_growth = jnp.sort(certified_growth)[::-1]
    growth_gap = (
        jnp.where(
            jnp.sum(jnp.isfinite(certified_growth)) >= 2,
            ordered_growth[0] - ordered_growth[1],
            jnp.inf,
        )
        if candidate_count >= 2
        else jnp.asarray(jnp.inf, dtype=jnp.real(solution.eigenvalue).dtype)
    )
    candidate_indices = jnp.arange(candidate_values.size)
    selected_value = candidate_values[selected_index]
    spectral_distances = jnp.where(
        candidate_indices != selected_index,
        jnp.abs(candidate_values - selected_value),
        jnp.inf,
    )
    selected_spectral_gap = jnp.min(spectral_distances)
    continuation_overlap = (
        candidate_overlaps[selected_index]
        if continued
        else jnp.asarray(jnp.nan, dtype=jnp.real(solution.eigenvalue).dtype)
    )
    continuation_passed = bool(
        not continued
        or (
            float(np.asarray(continuation_overlap)) >= continuation_overlap_floor
            and float(np.asarray(selected_spectral_gap))
            >= continuation_spectral_gap_floor
        )
    )
    solution_valid = bool(
        np.asarray(
            _certified_candidates(
                jnp.reshape(solution.eigenvalue, (1,)),
                jnp.expand_dims(solution.eigenvector, 0),
                jnp.reshape(solution.residual, (1,)),
                tol,
            )[0]
        )
    )
    solution = solution._replace(
        converged=bool(solution.converged) and continuation_passed and solution_valid
    )
    return AdaptivePropagatorSolution._make(
        (
            *solution._replace(operator_applications=operator_applications),
            candidate_values,
            candidate_residuals,
            growth_gap,
            candidate_overlaps,
            selected_index,
            continuation_overlap,
            selected_spectral_gap,
            continued,
            continuation_passed,
        )
    )


# --- Hermite-banded shift-invert ---------------------------------------------
#
# Hermite-banded direct shift-invert for the single-ky linear operator.
#
# At one ky the operator couples Hermite m only to m +- 2 (streaming, mirror and
# A_par move m by one, the drifts by two, and the field response and collisions
# stay inside that band). Grouping m in pairs therefore makes it exactly block
# tridiagonal, with blocks of ``2 ns Nl Nz`` unknowns. The blocks are read off
# GKX's own operator in ``3 ceil(m / batch)`` batched products
# (:func:`solvax.block_tridiagonal_from_products`; the prototype matched the
# matrix-free operator to 4e-16), factored once per shift in complex64 by
# :func:`solvax.block_thomas_factor`, and one defect correction against the
# operator restores the working precision of each application. ARPACK runs
# shift-invert on that inverse; the caller certifies the Ritz pairs against the
# original operator.
#
# Without a shift, a dense eigensolve of a leading truncation (everything up to
# ``_DENSE_N`` unknowns, else Laguerre < ``_COARSE_NL`` of the first Hermite
# pairs) places it, and it follows the fastest-growing Ritz value while that
# moves. The accepted pair is then checked against the whole spectrum: the
# Cayley step ``x + 2h (A - (line + h))^{-1} x``, ``line`` the pair's growth
# rate, multiplies an eigenvalue by ``|lam - line + h| / |lam - line - h|``, more
# than one exactly when it lies right of ``line`` (the Cayley transform of
# Meerbergen, Spence and Roose, BIT 34, 409 (1994)). A state that grows over
# ``_CAYLEY`` steps refuses the pair and its Rayleigh quotient is the next shift.
# With ``h`` the drift frequency ``_omega_scale``, a mode ``d`` right of the line
# gains ``2 d h / (h^2 + omega^2)`` per step, so it is found when ``d`` exceeds a
# few ``(h^2 + omega^2) / (2 h _CAYLEY)``; a smaller gap is not resolved.
_COARSE_NL = 3  # Laguerre moments kept in the dense shift estimate
_DENSE_N = 3072  # unknowns of the largest dense estimate
_RITZ = 12  # eigenvalues asked of ARPACK around the shift
_PASSES = 4  # shifts tried while the fastest-growing Ritz value keeps moving
_RECENTER = 0.05  # that movement, in omega_scale, that starts another pass
_REFINE = 2  # defect corrections per application
_STEPS = 60  # backward-Euler steps of the shift estimate
_CAYLEY = 100  # Cayley steps of the dominance check
_TRIES = 3  # shifts tried before a pair that keeps failing the check is refused
_GROWTH_TOL = 1e-2  # Cayley growth per step that refuses the pair
_RESTARTS = 20  # ARPACK restarts allowed per shift before the route gives up
_OFFSET = 1.0e-3  # step (in omega_scale) from the estimate to the shift
_BAND_TOL = (
    1.0e-4  # relative mismatch of the blocks against the operator that is refused
)


class DenseSpectrum(NamedTuple):
    """Every eigenvalue of the whole operator's complex64 blocks, and their Frobenius norm."""

    values: np.ndarray
    norm: float


def _dense_estimate(
    lower, diag, upper, laguerre: np.ndarray, nl: int, nodal: bool = False
) -> tuple[complex, DenseSpectrum | None]:
    """Fastest-growing eigenvalue of a dense leading truncation of the blocks, and
    its :class:`DenseSpectrum` when that truncation is the whole operator.

    The whole operator if it has at most ``_DENSE_N`` unknowns, else Laguerre
    < ``_COARSE_NL`` of as many leading Hermite pairs (at least two) as fit.
    ``laguerre`` holds each block unknown's Laguerre index, padding above ``nl``.
    """

    cut = nl if nodal or (laguerre < nl).sum() <= _DENSE_N else _COARSE_NL
    rows = [np.flatnonzero(row < cut) for row in laguerre]
    fit = np.searchsorted(np.cumsum([r.size for r in rows]), _DENSE_N, side="right")
    rows = rows[: max(int(fit), 2)]
    edge = np.cumsum([0] + [r.size for r in rows])
    dense = np.zeros((edge[-1], edge[-1]), np.complex128)
    for b, r in enumerate(rows):
        span = slice(edge[b], edge[b + 1])
        dense[span, span] = np.asarray(diag[b])[np.ix_(r, r)]
        if b:
            dense[span, edge[b - 1] : edge[b]] = np.asarray(lower[b])[
                np.ix_(r, rows[b - 1])
            ]
        if b + 1 < len(rows):
            dense[span, edge[b + 1] : edge[b + 2]] = np.asarray(upper[b])[
                np.ix_(r, rows[b + 1])
            ]
    values = np.linalg.eigvals(dense)
    whole = cut == nl and len(rows) == len(laguerre)
    spectrum = DenseSpectrum(values, float(np.linalg.norm(dense))) if whole else None
    return complex(values[np.argmax(values.real)]), spectrum


_MATCH = 10.0  # separation, in match tolerances, of the rightmost from any other
_PAIR = float(np.sqrt(np.finfo(np.complex64).eps))  # largest residual taken as a pair


def dominance_shown(
    value: complex, residual: float, dense: DenseSpectrum | None, certified: bool
) -> bool | None:
    """Whether a pair is identified with the rightmost eigenvalue of a dense spectrum.

    ``None`` without a dense spectrum (no claim); false (not established, never
    disproved) for a truncation (no eigenvalues), an uncertified pair, a relative
    ``residual`` above ``_PAIR`` or any non-finite input. With the match tolerance
    ``e = residual |value| / (1 - residual) + eps_complex64 ||A||_F`` (the pair's
    error plus the rounding of the blocks), true only when ``value`` lies within ``e``
    of the rightmost dense eigenvalue, no other lies within ``_MATCH e`` of it, and
    the rightmost leads the next by more than ``_MATCH e``. ``e`` holds no eigenvalue
    condition number: for an ill-conditioned rightmost the flag is not guaranteed
    either way.
    """

    if dense is None:
        return None
    values = np.asarray(dense.values)
    inputs = np.array([value, residual, dense.norm], complex)
    if not (certified and values.size and np.isfinite(values).all()):
        return False  # a truncation, or a NaN/Inf dense eigenvalue that would sort anywhere
    if not (np.isfinite(inputs).all() and 0 <= residual <= _PAIR and dense.norm >= 0):
        return False
    eps = float(np.finfo(np.complex64).eps)
    e = residual * abs(value) / (1 - residual) + eps * dense.norm
    order = np.argsort(-values.real)
    lead = np.diff(values.real[order[:2]])  # empty for a single eigenvalue
    near = np.abs(values - complex(value)) <= _MATCH * e
    return bool(
        abs(values[order[0]] - complex(value)) <= e
        and near.sum() == 1
        and not np.any(-lead <= _MATCH * e)
    )


def _step_growth(
    step: Callable, v: np.ndarray, steps: int = _STEPS
) -> tuple[float, np.ndarray]:
    """Mean log amplification per step of a state, over its last quarter, and the state.

    After ``steps`` applications of ``step`` the state sits on the mode it
    amplifies most, up to the transient growth of a non-normal operator.
    """

    ratios = []
    for _ in range(steps):
        w = step(v)
        ratios.append(np.log(np.linalg.norm(w) / np.linalg.norm(v)))
        v = w / np.linalg.norm(w)
    return float(np.mean(ratios[-steps // 4 :])), v


def _rayleigh(apply: Callable, g: jnp.ndarray) -> complex:
    return complex(jnp.vdot(g, apply(g)) / jnp.vdot(g, g))


def banded_fits(shape: tuple[int, ...]) -> bool:
    """Whether the four complex64 block arrays fit in half the memory of a device this process owns."""

    nm = shape[-4]
    need = 8 * 4 * (nm // 2 + nm % 2) * (2 * int(np.prod(shape)) // nm) ** 2
    stats = jax.local_devices()[0].memory_stats() or {}
    limit = stats.get("bytes_limit") or os.sysconf("SC_PAGE_SIZE") * os.sysconf(
        "SC_PHYS_PAGES"
    )
    return nm >= 4 and need <= limit / 2


def banded_ritz_pairs(*args, **kwargs):
    """Eigenpairs near a shift from the Hermite-banded factor; see ``_banded_ritz_pairs``."""

    # TF32 matmuls on GPU would put the factor's error above what one correction removes.
    with jax.default_matmul_precision("highest"):
        return _banded_ritz_pairs(*args, **kwargs)


def _banded_ritz_pairs(
    v0: jnp.ndarray,
    cache,
    params,
    term_cfg,
    shift: complex | None,
    status: Callable[[str], None] | None,
) -> tuple[jnp.ndarray, jnp.ndarray, complex, DenseSpectrum | None]:
    """Return ``_RITZ`` eigenpairs of the operator nearest ``shift``, the shift, and
    the :class:`DenseSpectrum` a pair can be identified in (:func:`dominance_shown`).

    ``v0`` fixes the state shape ``(..., Nl, Nm, ky, kx, z)`` and dtype. On a
    linked cache only the chain modes are unknowns. Vectors come back in the
    full state shape; none is certified here. The last item is ``None`` for an
    explicit ``shift``; without one it is the dense estimate's spectrum when that
    was the whole operator, else one with no eigenvalues. Past a truncated estimate the
    Cayley check cannot stand in: a mode ``delta`` right of the pair
    at frequency ``omega`` gains at most ``asinh(delta / |omega|)`` per step for
    any real pole, under ``_GROWTH_TOL`` for every ``|omega| > 100 delta``.
    """

    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs
    from solvax import (
        block_thomas_factor,
        block_thomas_solve,
        block_tridiag_matvec,
        block_tridiagonal_from_products,
        iterative_refinement,
    )

    note = status or (lambda _message: None)
    shape, size = v0.shape, int(v0.size)
    nm = shape[-4]
    if nm < 4:
        raise ValueError("banded shift-invert requires Nm >= 4")
    covered = _linked_covered_mode_mask(cache)
    keep = np.ones(shape, bool)
    if covered is not None:
        keep = np.broadcast_to(np.asarray(covered)[:, :, None], shape)
    columns = np.moveaxis(keep, -4, 0)[0].reshape(-1)  # unknowns kept, per m

    def pairs(index: np.ndarray, pad: int) -> np.ndarray:
        """Hermite-moment-major ``index`` as ``(n_blocks, 2 * unknowns)``, padded if Nm is odd."""
        rows = np.moveaxis(index, -4, 0).reshape(nm, -1)[:, columns]
        rows = np.vstack([rows, np.full_like(rows[:1], pad)]) if nm % 2 else rows
        return rows.reshape(rows.shape[0] // 2, -1)

    blocks = pairs(np.arange(size).reshape(shape), -1)
    laguerre = pairs(np.indices(shape)[-5], size)
    safe = jnp.asarray(np.where(blocks < 0, size, blocks))
    # Gather complex values directly to avoid scatter overhead.
    position = np.full(size, blocks.size)
    position[blocks[blocks >= 0]] = np.flatnonzero(blocks >= 0)
    positions = jnp.asarray(position)
    mask = jnp.asarray(keep.reshape(-1))

    def apply(x):
        return (
            _apply_operator(x.reshape(shape), cache, params, term_cfg).reshape(-1)
            * mask
        )

    note(f"assembling {blocks.shape[0]} Hermite-pair blocks of {blocks.shape[1]}")
    lower, diag, upper = block_tridiagonal_from_products(
        apply, blocks, dtype=jnp.complex64
    )

    # The blocks are the operator only if it is Hermite-banded: compare on a random vector.
    # Slots a species does not keep are zero rows (eigenvalue 0): start off them.
    live = keep_moments(jnp.ones(shape), params.moments) * keep
    noise = np.random.default_rng(0).standard_normal((2, size)) * live.reshape(-1)
    probe = jnp.asarray(noise[0] + 1j * noise[1], v0.dtype)
    expected = jnp.append(apply(probe), 0)[safe]
    mismatch = jnp.linalg.norm(
        block_tridiag_matvec(lower, diag, upper, jnp.append(probe, 0)[safe]) - expected
    ) / jnp.linalg.norm(expected)
    if not mismatch < _BAND_TOL:
        raise ValueError(
            f"operator is not Hermite-banded (blocks miss it by {mismatch:.2g})"
        )

    scale = float(np.asarray(_omega_scale(cache, params)))
    auto_shift = shift is None
    if shift is None:
        # Dense eigenvalues of a leading truncation: everything if it is small, else
        # Laguerre < _COARSE_NL of as many Hermite pairs as fit in _DENSE_N unknowns.
        estimate, dense = _dense_estimate(
            lower, diag, upper, laguerre, shape[-5], getattr(cache, "mu_grid", False)
        )
        shift = estimate
        note(f"banded shift from a dense truncation: sigma={shift:.5g}")
    sigma = complex(shift)
    if not scale > 0:  # k_y = 0 or no gradient: take the spectrum's own scale
        scale = max(abs(sigma), 1.0)

    @jax.jit  # factors are an argument: closed over, XLA would bake them in as constants
    def inverse(factors, b, sigma):
        def bare(r):
            x = block_thomas_solve(
                factors, jnp.append(r, 0)[safe].astype(jnp.complex64)
            )
            return jnp.append(x.reshape(-1), 0)[positions].astype(v0.dtype)

        residual = lambda x: apply(x) - sigma * x  # noqa: E731
        # Widest float JAX has enabled; solvax's float64 default warns when x64 is off.
        wide = jnp.result_type(float)
        return iterative_refinement(
            residual, b, bare, iterations=_REFINE, residual_dtype=wide
        )[0].astype(v0.dtype)

    # A seeded random start: the seed state can be orthogonal to the fastest mode.
    start = np.asarray(probe)
    solves = [0]
    operator = LinearOperator(
        (size, size),
        matvec=lambda v: np.asarray(apply(jnp.asarray(v, v0.dtype))),
        dtype=np.complex128,
    )

    # Backward-Euler power iteration from the seeded state, with a step small
    # against the fastest plausible frequency: its Rayleigh quotient is a second
    # shift estimate (the truncation can sit far from the mode: TEM at (8, 24)
    # is 0.55 away, where ARPACK stalls).
    rayleigh = None
    if auto_shift:
        dt = 0.25 / max(2 * scale, 1.5 * abs(sigma.imag))
        be_factors = block_thomas_factor(
            lower, diag, upper, shift=1 / dt, normalized=True
        )
        _growth, grown = _step_growth(
            lambda x: (
                -np.asarray(inverse(be_factors, jnp.asarray(x, v0.dtype), 1 / dt)) / dt
            ),
            start.astype(np.complex128),
        )
        rayleigh = _rayleigh(apply, jnp.asarray(grown, v0.dtype))
        note(f"banded Rayleigh quotient of the stepped state: {rayleigh:.5g}")

    def cayley_growth(best: complex) -> tuple[float, np.ndarray]:
        """Growth per Cayley step with the line at ``best``'s growth rate, and the state."""

        h = max(scale, 1e-3 * abs(best))
        pole = complex(best.real + h)
        factors = block_thomas_factor(lower, diag, upper, shift=pole, normalized=True)
        return _step_growth(
            lambda x: (
                x + 2 * h * np.asarray(inverse(factors, jnp.asarray(x, v0.dtype), pole))
            ),
            start.astype(np.complex128),
            _CAYLEY,
        )

    def ritz_passes(sigma: complex):
        """ARPACK about ``sigma``, re-centred while the fastest Ritz value moves."""

        for _ in range(_PASSES):
            note(f"factoring the shifted blocks (complex64) at sigma={sigma:.5g}")
            factors = block_thomas_factor(
                lower, diag, upper, shift=sigma, normalized=True
            )

            def solve(v, factors=factors, sigma=sigma):
                solves[0] += 1
                return np.asarray(inverse(factors, jnp.asarray(v, v0.dtype), sigma))

            try:
                values, vectors = eigs(
                    operator,
                    k=_RITZ,
                    sigma=sigma,
                    OPinv=LinearOperator(
                        (size, size), matvec=solve, dtype=np.complex128
                    ),
                    v0=start,
                    tol=1.0e-10,
                    ncv=2 * _RITZ + 4,
                    maxiter=_RESTARTS,
                )
            except ArpackNoConvergence as error:
                # Keep what converged and re-centre on it: a shift off the mode by
                # more than the local spacing stalls ARPACK, a closer one does not.
                if not error.eigenvalues.size:
                    raise
                values, vectors = error.eigenvalues, error.eigenvectors
                note(f"ARPACK kept {values.size} of {_RITZ} Ritz values at {sigma:.5g}")
            best = complex(values[np.argmax(values.real)])
            # An explicit shift asks for the modes near it: do not walk away.
            if not auto_shift or abs(best - sigma) <= _RECENTER * scale:
                break  # the nearest Ritz values are the ones that converge first
            sigma = best + _OFFSET * scale  # the fastest Ritz value moved: follow it
        return values, vectors, sigma, best

    shift = sigma
    if auto_shift:
        assert rayleigh is not None
        shift = max(sigma, rayleigh, key=lambda z: z.real)
    refused = None
    for attempt in range(_TRIES):
        values, vectors, sigma, best = ritz_passes(shift + _OFFSET * scale * auto_shift)
        note(f"banded Arnoldi: {solves[0]} solves")
        if not auto_shift:
            break
        if refused is not None and abs(best - refused) <= 1e-3 * scale:
            # The grown state led back to the same pair: its growth was polynomial
            # (a defective or clustered pair), not a faster mode.
            note(f"banded dominance: the Cayley state returns {best:.4g}; accepted")
            break
        growth, grown = cayley_growth(best)
        note(f"banded dominance check past {best:.4g}: growth {growth:.3g} per step")
        if not np.isfinite(growth):
            raise RuntimeError(f"the Cayley check past {best:.4g} is not finite")
        if growth <= _GROWTH_TOL:
            break
        refused = best
        if attempt + 1 == _TRIES:
            raise RuntimeError(
                f"a faster mode than {best:.4g} is present (Cayley growth {growth:.3g} per step)"
            )
        shift = _rayleigh(apply, jnp.asarray(grown, v0.dtype))
        note(f"banded shift moved to the Cayley state's Rayleigh quotient {shift:.5g}")
    spectrum = None
    if auto_shift:
        spectrum = DenseSpectrum(np.zeros(0, complex), 0.0) if dense is None else dense
    return (
        jnp.asarray(values, v0.dtype),
        jnp.asarray(vectors.T, v0.dtype).reshape((-1, *shape)),
        sigma,
        spectrum,
    )


__all__ = [
    "AdaptivePropagatorSolution",
    "DenseSpectrum",
    "adaptive_propagator_eigenpair",
    "banded_fits",
    "banded_ritz_pairs",
    "certifiable_residual_tolerance",
    "dominance_shown",
    "dominant_eigenpairs_propagator_cached",
]
