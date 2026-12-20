"""Public facade preserving the API above independently tested eigenmode kernels."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping

import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
    linear_terms_to_term_config,
)
from gkx.solvers.linear.adaptive_propagator import (
    AdaptivePropagatorSolution as AdaptivePropagatorSolution,
    adaptive_propagator_eigenpair,
    banded_fits,
    banded_ritz_pairs,
    certifiable_residual_tolerance,
    dominance_shown,
)
from gkx.solvers.linear.krylov_algorithms import (
    _advance_imex2,
    _apply_operator,
    _assemble_rhs_cached_novjp,
    _compute_damping,
    _linked_covered_mode_mask,
    _normalize,
    _project_to_linked_cover,
    _require_linked_cover_seed,
)
from gkx.solvers.linear.krylov_algorithms import (
    _arnoldi,
    build_shift_invert_preconditioner,
    _mode_family_sign,
    _omega_scale,
    _physical_omega,
    _select_by_overlap,
    _select_by_target,
    dominant_eigenpair_cached,
    dominant_eigenpair_power,
    dominant_eigenpair_propagator_cached,
)


@dataclass(frozen=True)
class KrylovConfig:
    """Controls for the Krylov-based eigen solver.

    The default ``method="auto"`` runs the Hermite-banded direct shift-invert
    where its blocks fit in memory and the residual-certified ``adaptive``
    eigensolve otherwise or when the banded pair is rejected. Every method returns only a pair
    that passes an original-operator residual gate unless ``certify=False``.
    """

    krylov_dim: int = 24
    restarts: int = 2
    omega_min_factor: float = 0.0
    omega_target_factor: float = 0.0
    omega_cap_factor: float = 2.0
    omega_sign: int = 0
    method: str = "auto"
    # Share the iteration budget with dominant_eigenpair.
    power_iters: int = 40
    power_dt: float = 0.01
    propagator_steps: int = 1
    shift: complex | None = None
    shift_tol: float = 1.0e-4
    shift_maxiter: int = 50
    shift_selection: str = "targeted"
    # Certified against the original operator in the working dtype, so this is
    # raised to that dtype's noise floor; the default is a float64 gate.
    shift_outer_residual_tol: float = 1.0e-6
    mode_family: str = "auto"
    # Raw propagator, power and Arnoldi pairs have no convergence test of their
    # own; they are gated at the shift_outer_residual_tol outer gate and raise
    # on failure. False is the explicit opt-out that returns such a pair and
    # reports it as uncertified. Sparse, banded and adaptive always gate.
    certify: bool = True


@dataclass(frozen=True)
class EigenSolveStatus:
    """Host-side status of the pair ``dominant_eigenpair`` returned.

    ``residual`` is the original-operator relative residual
    ``||A v - lambda v|| / max(||A v||, |lambda| ||v||)`` of the returned pair,
    ``tolerance`` the gate its route applied and ``certified`` whether it passed.
    Every gate raises on failure, so ``certified`` is false only for a raw
    route called with ``certify=False``. ``route`` names the method that
    produced the pair.
    ``dominance_verified`` says whether the pair is shown to be the rightmost
    eigenvalue: true only when ``banded`` without a shift had the dense spectrum
    of the whole operator and the pair is its rightmost (``dominance_shown``);
    false (not established, never disproved) when ``auto``, ``banded`` or
    ``adaptive`` returned the fastest-growing pair without that evidence (a small
    residual is not it); ``None`` when no such claim is made.
    """

    method: str
    route: str
    residual: float
    tolerance: float
    certified: bool
    #: True when the run's (Nl, Nm) or Nz is below the minimum named by
    #: ``gkx.case_paths.resolution_shortfalls``; set by the caller that knows them.
    resolution_below_minimum: bool = False
    dominance_verified: bool | None = None


def eigen_status_payload(status: EigenSolveStatus | None) -> dict[str, Any]:
    """Flatten an eigen solve status into scalar keys; ``None`` when none ran.

    This is the one spelling of those keys. A runtime result's ``summary()``
    and the saved ``*.summary.json`` both read it, so a run held in memory and
    the same run read back from disk report the same status under the same
    names.
    """

    return {
        "eigen_route": None if status is None else status.route,
        "eigen_residual": None if status is None else status.residual,
        "eigen_tolerance": None if status is None else status.tolerance,
        "eigen_certified": None if status is None else status.certified,
        "eigen_dominance_verified": None
        if status is None
        else status.dominance_verified,
        "resolution_below_minimum": None
        if status is None
        else status.resolution_below_minimum,
    }


_StatusCallback = Callable[[str], None] | None

# Base residual gate for the certified adaptive branch. The effective gate is
# floored by certifiable_residual_tolerance at what the working precision can
# express, so a converged complex64 eigenpair is not rejected for failing an
# f64-only tolerance.
_ADAPTIVE_BASE_TOL = 1.0e-9


def _status(status_callback: _StatusCallback, message: str) -> None:
    if status_callback is not None:
        status_callback(message)


def _normalized_config(options: Mapping[str, Any]) -> KrylovConfig:
    """Normalize public options once at the dispatch boundary."""
    value = options.__getitem__
    mode_family = str(value("mode_family"))
    omega_sign = int(value("omega_sign"))
    mode_family_sign = _mode_family_sign(mode_family)
    omega_sign_eff = omega_sign if omega_sign != 0 else mode_family_sign
    return KrylovConfig(
        method=str(value("method")).strip().lower(),
        krylov_dim=max(int(value("krylov_dim")), 1),
        restarts=max(int(value("restarts")), 1),
        omega_min_factor=float(value("omega_min_factor")),
        omega_target_factor=float(value("omega_target_factor")),
        omega_cap_factor=float(value("omega_cap_factor")),
        omega_sign=omega_sign_eff,
        power_iters=max(int(value("power_iters")), 1),
        power_dt=float(value("power_dt")),
        propagator_steps=max(int(value("propagator_steps")), 1),
        shift=value("shift"),
        shift_tol=float(value("shift_tol")),
        shift_maxiter=max(int(value("shift_maxiter")), 1),
        shift_selection=str(value("shift_selection")),
        shift_outer_residual_tol=float(value("shift_outer_residual_tol")),
        mode_family=mode_family,
        certify=bool(value("certify")),
    )


def _power_branch(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    _status(
        status_callback,
        "running power iteration seed with "
        f"iterations={cfg.power_iters} dt={cfg.power_dt:.6g}",
    )
    return dominant_eigenpair_power(
        v0, cache, params, term_cfg, iterations=cfg.power_iters, dt=cfg.power_dt
    )


def _propagator_branch(
    v0: jnp.ndarray,
    v_ref: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
    *,
    restarts: int | None = None,
    select_overlap: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    restarts_use = cfg.restarts if restarts is None else max(int(restarts), 1)
    _status(
        status_callback,
        "running propagator Arnoldi with "
        f"dt={cfg.power_dt:.6g} steps={cfg.propagator_steps} "
        f"horizon={cfg.power_dt * cfg.propagator_steps:.6g} "
        f"dim={cfg.krylov_dim} restarts={restarts_use}",
    )
    return dominant_eigenpair_propagator_cached(
        v0,
        v_ref,
        cache,
        params,
        term_cfg,
        krylov_dim=cfg.krylov_dim,
        restarts=restarts_use,
        dt=cfg.power_dt,
        propagator_steps=cfg.propagator_steps,
        omega_min_factor=cfg.omega_min_factor,
        omega_target_factor=cfg.omega_target_factor,
        omega_cap_factor=cfg.omega_cap_factor,
        omega_sign=cfg.omega_sign,
        select_overlap=bool(select_overlap),
    )


def _arnoldi_branch(
    v0: jnp.ndarray,
    v_ref: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
    *,
    select_overlap: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    _status(
        status_callback,
        f"running plain Arnoldi with dim={cfg.krylov_dim} restarts={cfg.restarts}",
    )
    return dominant_eigenpair_cached(
        v0,
        v_ref,
        cache,
        params,
        term_cfg,
        krylov_dim=cfg.krylov_dim,
        restarts=cfg.restarts,
        omega_min_factor=cfg.omega_min_factor,
        omega_target_factor=cfg.omega_target_factor,
        omega_cap_factor=cfg.omega_cap_factor,
        omega_sign=cfg.omega_sign,
        select_overlap=bool(select_overlap),
    )


def _shift_selection_flags(shift_selection: str) -> tuple[bool, bool]:
    selection_key = shift_selection.strip().lower()
    select_targeted = selection_key in {"targeted", "target", "auto", "default"}
    select_growth = selection_key in {"targeted", "growth", "auto", "default"}
    return select_targeted, select_growth


def _eigenpair_relative_residual(
    eigenvalue: jnp.ndarray,
    eigenvector: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: Any,
) -> float:
    """Return the scale-invariant residual of one matrix-free eigenpair.

    A zero or non-finite eigenvector is never an eigenvector: its residual is
    infinite rather than the ``0 / floor`` a breakdown would otherwise report.
    """

    vector_norm = float(np.asarray(jnp.linalg.norm(eigenvector)))
    if not np.isfinite(vector_norm) or vector_norm == 0.0:
        return float("inf")
    operator_vec = _apply_operator(eigenvector, cache, params, term_cfg)
    numerator = jnp.linalg.norm(operator_vec - eigenvalue * eigenvector)
    denominator = jnp.maximum(
        jnp.maximum(
            jnp.linalg.norm(operator_vec),
            jnp.abs(eigenvalue) * jnp.linalg.norm(eigenvector),
        ),
        jnp.asarray(1.0e-30, dtype=jnp.real(eigenvector).dtype),
    )
    return float(np.asarray(numerator / denominator))


def _certify_raw_eigenpair(
    pair: tuple[jnp.ndarray, jnp.ndarray],
    cache: LinearCache,
    params: LinearParams,
    term_cfg: Any,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
) -> tuple[jnp.ndarray, jnp.ndarray, EigenSolveStatus]:
    """Gate a propagator, power or Arnoldi pair on its original-operator residual.

    These branches return a Rayleigh or Ritz pair without a convergence test, so
    a short subspace or horizon can return the wrong branch with a plausible
    growth rate. The pair is checked with the outer gate's relative
    residual and dtype-floored tolerance. A failing pair raises unless
    ``cfg.certify`` is false, in which case it is returned and reported as
    uncertified.
    """

    eigenvalue, eigenvector = pair
    residual = _eigenpair_relative_residual(
        eigenvalue, eigenvector, cache, params, term_cfg
    )
    tolerance = certifiable_residual_tolerance(
        cfg.shift_outer_residual_tol, eigenvector.dtype
    )
    eig_host = complex(np.asarray(eigenvalue))
    certified = bool(
        np.isfinite(eig_host) and np.isfinite(residual) and residual <= tolerance
    )
    detail = f"residual={residual:.6g}, tolerance={tolerance:.6g}"
    _status(
        status_callback,
        f"{cfg.method} solve finished with "
        f"eig={eig_host.real:.6g}{eig_host.imag:+.6g}j {detail} certified={certified}",
    )
    status = EigenSolveStatus(
        method=cfg.method,
        route=cfg.method,
        residual=residual,
        tolerance=tolerance,
        certified=certified,
    )
    if certified:
        return eigenvalue, eigenvector, status
    if not cfg.certify:
        _status(
            status_callback,
            f"returning an UNCERTIFIED {cfg.method} eigenpair (certify=False): {detail}",
        )
        return eigenvalue, eigenvector, status
    raise RuntimeError(
        f"{cfg.method} eigenpair failed the outer residual gate: {detail}; use "
        "method='adaptive' for a certified solve or pass certify=False to accept "
        "an uncertified pair"
    )


def _sparse_shift_invert_branch(
    v0: jnp.ndarray,
    v_ref: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
    *,
    select_overlap: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, EigenSolveStatus]:
    """Factor the exact sparse shifted operator when matrix-free cold solves stall.

    On a linked cache only the chain-mode columns are assembled; eigenvectors
    are returned in the full state shape with exact zeros elsewhere.
    """

    covered = _linked_covered_mode_mask(cache)
    size = int(v0.size)
    rows = (
        None
        if covered is None
        else jnp.asarray(
            np.flatnonzero(np.broadcast_to(np.asarray(covered)[:, :, None], v0.shape))
        )
    )
    n = size if rows is None else int(rows.size)
    if n < 3:
        raise ValueError(
            "sparse shift-invert requires an operator of size at least three"
        )
    if cfg.shift is None:
        raise ValueError("sparse shift-invert requires a supplied or coarse-grid shift")
    residual_tol = certifiable_residual_tolerance(
        cfg.shift_outer_residual_tol, v0.dtype
    )
    from scipy.sparse import eye
    from solvax import SpluFactorization
    from solvax import (  # type: ignore[attr-defined]
        sparse_eigenpairs,
        sparse_operator_matrix,
    )

    def apply(state):
        if rows is None:
            return _apply_operator(state, cache, params, term_cfg)
        full = jnp.zeros((size,), dtype=v0.dtype).at[rows].set(state)
        image = _apply_operator(full.reshape(v0.shape), cache, params, term_cfg)
        return image.reshape(size)[rows]

    prototype = v0 if rows is None else v0.reshape(size)[rows]
    _status(status_callback, "assembling sparse operator in bounded column batches")
    matrix = sparse_operator_matrix(
        apply, prototype, batch_size=64, drop_tolerance=1.0e-14
    )
    shift = complex(cfg.shift)
    scope = "" if rows is None else f" on linked-chain modes ({n} of {size} unknowns)"
    _status(
        status_callback,
        f"factoring coupled sparse operator n={matrix.shape[0]} nnz={matrix.nnz}"
        + scope,
    )
    factor = SpluFactorization(
        matrix - shift * eye(matrix.shape[0], format="csr", dtype=matrix.dtype)
    )
    modes = sparse_eigenpairs(
        matrix,
        candidates=min(6, n - 2),
        shift=shift,
        initial=prototype,
        tolerance=min(cfg.shift_tol, 1.0e-10),
        maxiter=max(cfg.shift_maxiter, 20_000),
        residual_tolerance=residual_tol,
        factorization=factor,
    )
    eigenvectors = modes.eigenvectors
    if rows is not None:
        eigenvectors = (
            jnp.zeros((eigenvectors.shape[0], size), dtype=eigenvectors.dtype)
            .at[:, rows]
            .set(eigenvectors)
        )
    return _pick_certified(
        modes.eigenvalues,
        eigenvectors.reshape((eigenvectors.shape[0], *v0.shape)),
        np.asarray(modes.converged),
        v_ref,
        cache,
        params,
        term_cfg,
        cfg,
        status_callback,
        shift=shift,
        select_overlap=select_overlap,
        route="sparse_shift_invert",
    )


_ROUNDING = 10.0  # multiple of eps ||A|| / |lambda| a certified residual may reach


def _pick_certified(
    values,
    vectors,
    converged,
    v_ref,
    cache,
    params,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
    *,
    shift: complex,
    select_overlap: bool,
    route: str,
    spectrum=None,
) -> tuple[jnp.ndarray, jnp.ndarray, EigenSolveStatus]:
    """Gate shift-invert candidates on the original operator and pick one.

    Candidates that converged and pass the outer residual gate compete on the
    overlap with ``v_ref``, on growth, or on distance to ``shift``, as
    ``cfg.shift_selection`` says. None certified raises.
    """

    residual_tol = certifiable_residual_tolerance(
        cfg.shift_outer_residual_tol, vectors.dtype
    )
    residuals = np.asarray(
        [
            _eigenpair_relative_residual(value, vector, cache, params, term_cfg)
            for value, vector in zip(values, vectors, strict=True)
        ]
    )
    # A pair's residual cannot fall below the rounding of A v: about eps ||A|| / |lambda|
    # relative (float32 TEM: the true pair sits at 0.9 of it, spurious ones at 25-80);
    # capped at sqrt(eps), half the working digits.
    eps = float(np.finfo(np.dtype(vectors.dtype)).eps)
    probe = jnp.asarray(np.random.default_rng(0).standard_normal(vectors.shape[1:]))
    probe = probe.astype(vectors.dtype)
    norm = float(
        jnp.linalg.norm(_apply_operator(probe, cache, params, term_cfg))
        / jnp.linalg.norm(probe)
    )
    with np.errstate(divide="ignore"):
        floor = _ROUNDING * eps * norm / np.abs(np.asarray(values))
    gates = np.maximum(residual_tol, np.minimum(floor, np.sqrt(eps)))
    certified = converged & np.isfinite(residuals) & (residuals <= gates)
    _targeted, select_growth = _shift_selection_flags(cfg.shift_selection)
    if select_overlap:
        scores = np.abs(
            np.asarray(vectors).reshape((vectors.shape[0], -1))
            @ np.asarray(v_ref).reshape(-1).conj()
        )
    elif select_growth:
        scores = np.asarray(values).real
    else:
        scores = -np.abs(np.asarray(values) - shift)
    if not np.any(certified):
        raise RuntimeError(
            f"{route} returned no original-operator-certified eigenpair "
            f"(best residual {np.nanmin(residuals):.3g}, tolerance {np.min(gates):.3g})"
        )
    selected = int(np.argmax(np.where(certified, scores, -np.inf)))
    _status(status_callback, f"{route} residual={residuals[selected]:.3g}")
    status = EigenSolveStatus(
        method=cfg.method,
        route=route,
        residual=float(residuals[selected]),
        tolerance=float(gates[selected]),
        certified=True,
        dominance_verified=dominance_shown(
            values[selected], residuals[selected], spectrum, certified[selected]
        ),
    )
    return values[selected], vectors[selected], status


def _adaptive_branch(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
) -> tuple[jnp.ndarray, jnp.ndarray, EigenSolveStatus]:
    """Run the residual-certified adaptive eigensolve; raise on rejection.

    Unlike the raw propagator/power/arnoldi branches, this path never returns
    an uncertified pair: the eigenvalue is either certified against the
    continuous operator by the adaptive solver's residual gate or the solve
    raises with the measured residual.
    """

    max_restarts = max(int(cfg.restarts), 4)
    tol = certifiable_residual_tolerance(_ADAPTIVE_BASE_TOL, v0.dtype)
    krylov_dim = max(min(int(cfg.krylov_dim), int(v0.size) - 1), 2)
    restart_krylov_dim = max(krylov_dim // 2, 2)
    candidate_count = min(2, krylov_dim, restart_krylov_dim)
    _status(
        status_callback,
        "running certified adaptive propagator with "
        f"dim={krylov_dim} max_restarts={max_restarts} tol={tol:.3g}",
    )
    solution = adaptive_propagator_eigenpair(
        v0,
        cache,
        params,
        terms,
        krylov_dim=krylov_dim,
        restart_krylov_dim=restart_krylov_dim,
        candidate_count=candidate_count,
        max_restarts=max_restarts,
        tol=tol,
    )
    eig_host = complex(np.asarray(solution.eigenvalue))
    residual = float(np.asarray(solution.residual))
    _status(
        status_callback,
        "adaptive solve finished with "
        f"eig={eig_host.real:.6g}{eig_host.imag:+.6g}j residual={residual:.3g} "
        f"converged={bool(solution.converged)} stable={bool(solution.stable)}",
    )
    if not (bool(solution.stable) and bool(solution.converged)):
        raise RuntimeError(
            "certified adaptive eigensolve rejected the dominant eigenpair: "
            f"stable={bool(solution.stable)} converged={bool(solution.converged)} "
            f"residual={residual:.6g} tolerance={tol:.6g}; refusing to report "
            "an uncertified growth rate"
        )
    # The adaptive gate divides by |lambda| ||v||; report the shared definition,
    # which is never larger, so a certified pair stays within its tolerance.
    status = EigenSolveStatus(
        method=cfg.method,
        route="adaptive",
        residual=_eigenpair_relative_residual(
            solution.eigenvalue,
            solution.eigenvector,
            cache,
            params,
            linear_terms_to_term_config(terms),
        ),
        tolerance=tol,
        certified=True,
        dominance_verified=False,  # its Krylov candidates are not the whole spectrum
    )
    return solution.eigenvalue, solution.eigenvector, status


def _dispatch_dominant_eigenpair(
    v0: jnp.ndarray,
    v_ref: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg,
    cfg: KrylovConfig,
    status_callback: _StatusCallback,
    *,
    select_overlap: bool,
) -> tuple[jnp.ndarray, jnp.ndarray, EigenSolveStatus]:
    if cfg.method == "sparse_shift_invert":
        return _sparse_shift_invert_branch(
            v0,
            v_ref,
            cache,
            params,
            term_cfg,
            cfg,
            status_callback,
            select_overlap=select_overlap,
        )
    if cfg.method == "banded":  # Hermite-banded direct shift-invert
        values, vectors, shift, spectrum = banded_ritz_pairs(
            v0, cache, params, term_cfg, cfg.shift, status_callback
        )
        return _pick_certified(
            values,
            vectors,
            np.ones(values.size, bool),
            v_ref,
            cache,
            params,
            term_cfg,
            cfg,
            status_callback,
            shift=shift,
            select_overlap=select_overlap,
            route="banded",
            spectrum=spectrum,
        )
    if cfg.method == "power":
        pair = _power_branch(v0, cache, params, term_cfg, cfg, status_callback)
    elif cfg.method == "propagator":
        pair = _propagator_branch(
            v0,
            v_ref,
            cache,
            params,
            term_cfg,
            cfg,
            status_callback,
            select_overlap=select_overlap,
        )
    elif cfg.method == "arnoldi":
        pair = _arnoldi_branch(
            v0,
            v_ref,
            cache,
            params,
            term_cfg,
            cfg,
            status_callback,
            select_overlap=select_overlap,
        )
    else:
        raise ValueError(
            f"unknown Krylov method {cfg.method!r}; choose auto, adaptive, banded, "
            "sparse_shift_invert (with shift=), propagator, power or arnoldi"
        )
    return _certify_raw_eigenpair(pair, cache, params, term_cfg, cfg, status_callback)


def dominant_eigenpair(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None = None,
    *,
    v_ref: jnp.ndarray | None = None,
    select_overlap: bool = False,
    krylov_dim: int = 24,
    restarts: int = 2,
    omega_min_factor: float = 0.0,
    omega_target_factor: float = 0.0,
    omega_cap_factor: float = 2.0,
    omega_sign: int = 0,
    method: str = "auto",
    power_iters: int = 40,
    power_dt: float = 0.01,
    propagator_steps: int = 1,
    shift: complex | None = None,
    shift_tol: float = 1.0e-4,
    shift_maxiter: int = 50,
    shift_selection: str = "targeted",
    shift_outer_residual_tol: float = 1.0e-6,
    mode_family: str = "auto",
    certify: bool = True,
    status_callback: Callable[[str], None] | None = None,
    return_status: bool = False,
) -> tuple[Any, ...]:
    """Python wrapper for cached matrix-free and sparse eigen solvers.

    No method returns a pair above its original-operator residual gate: the
    adaptive, banded and sparse routes raise on rejection, and the raw
    ``power``, ``propagator`` and ``arnoldi`` routes raise above
    ``certifiable_residual_tolerance(shift_outer_residual_tol, dtype)`` unless
    ``certify=False`` explicitly accepts an uncertified pair.

    Returns ``(eigenvalue, eigenvector)``; ``return_status=True`` appends the
    pair's :class:`EigenSolveStatus` (residual, gate and route).
    """
    cfg = _normalized_config(locals())
    term_cfg = linear_terms_to_term_config(terms)
    v_ref_use = v0 if v_ref is None else v_ref
    covered = _linked_covered_mode_mask(cache)
    if covered is not None:
        v0 = _project_to_linked_cover(v0, covered)
        v_ref_use = _project_to_linked_cover(v_ref_use, covered)
        _require_linked_cover_seed(v0)
    _status(
        status_callback,
        f"krylov method={cfg.method} dim={cfg.krylov_dim} restarts={cfg.restarts}",
    )
    solved = None
    if cfg.method == "auto" and banded_fits(v0.shape):
        try:  # like adaptive, the dominant pair: no overlap selection
            solved = _dispatch_dominant_eigenpair(
                v0,
                v_ref_use,
                cache,
                params,
                term_cfg,
                replace(cfg, method="banded"),
                status_callback,
                select_overlap=False,
            )
        except (ImportError, RuntimeError, ValueError) as error:
            _status(status_callback, f"banded route failed ({error}); using adaptive")
    if solved is not None:
        pass
    elif cfg.method in ("adaptive", "auto"):
        solved = _adaptive_branch(v0, cache, params, terms, cfg, status_callback)
    else:
        solved = _dispatch_dominant_eigenpair(
            v0,
            v_ref_use,
            cache,
            params,
            term_cfg,
            cfg,
            status_callback,
            select_overlap=select_overlap,
        )
    return solved if return_status else solved[:2]


def dominant_eigenvalue(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None = None,
    *,
    krylov_dim: int = 24,
    restarts: int = 2,
) -> jnp.ndarray:
    eig, _vec = dominant_eigenpair(
        v0,
        cache,
        params,
        terms,
        krylov_dim=krylov_dim,
        restarts=restarts,
    )
    return eig


__all__ = [
    "KrylovConfig",
    "_advance_imex2",
    "_apply_operator",
    "_arnoldi",
    "_assemble_rhs_cached_novjp",
    "build_shift_invert_preconditioner",
    "_compute_damping",
    "_mode_family_sign",
    "_normalize",
    "_omega_scale",
    "_physical_omega",
    "_select_by_overlap",
    "_select_by_target",
    "adaptive_propagator_eigenpair",
    "certifiable_residual_tolerance",
    "dominant_eigenpair",
    "dominant_eigenpair_cached",
    "dominant_eigenpair_power",
    "dominant_eigenpair_propagator_cached",
    "dominant_eigenvalue",
]
