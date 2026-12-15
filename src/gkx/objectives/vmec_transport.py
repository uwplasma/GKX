"""Differentiable VMEX transport objectives and sample reductions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
import importlib
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast, get_args
import jax
import jax.numpy as jnp
import numpy as np
from dataclasses import asdict

from gkx.geometry.backend_discovery import geometry_precision
from gkx.geometry.vmec_boozer_core import (
    flux_tube_geometry_from_vmec_boozer_state,
)
from gkx.diagnostics.quasilinear_transport import saturated_flux_from_linear_weight
from gkx.objectives.core import (
    SOLVER_OBJECTIVE_NAMES,
    _default_gradient_linear_params,
    solver_growth_rate_from_geometry,
    solver_objective_table_from_geometries,
    solver_objective_vector_from_geometry,
    stack_flux_tube_geometries,
)


PortfolioReduction = Literal["weighted_mean", "mean", "max"]


@dataclass(frozen=True)
class StellaratorObjectivePortfolioContract:
    """Static shape/weight contract for a reduced objective portfolio."""

    n_surfaces: int
    n_alphas: int
    n_ky: int
    n_objectives: int
    reduction: PortfolioReduction
    uses_sample_weights: bool
    uses_separable_sample_weights: bool
    uses_objective_weights: bool

    @property
    def row_shape(self) -> tuple[int, int, int, int]:
        """Expected objective-table shape ``(surface, alpha, ky, objective)``."""

        return (self.n_surfaces, self.n_alphas, self.n_ky, self.n_objectives)

    @property
    def sample_shape(self) -> tuple[int, int, int]:
        """Expected sample-weight shape ``(surface, alpha, ky)``."""

        return (self.n_surfaces, self.n_alphas, self.n_ky)

    @property
    def n_samples(self) -> int:
        """Number of surface/alpha/ky samples in the portfolio."""

        return self.n_surfaces * self.n_alphas * self.n_ky

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly representation."""

        payload = asdict(self)
        payload["row_shape"] = list(self.row_shape)
        payload["sample_shape"] = list(self.sample_shape)
        payload["n_samples"] = int(self.n_samples)
        return payload


def _is_real_numeric_dtype(dtype: jnp.dtype) -> bool:
    return bool(
        jnp.issubdtype(dtype, jnp.number)
        and not jnp.issubdtype(dtype, jnp.complexfloating)
    )


def _floating_dtype(*arrays: jnp.ndarray) -> jnp.dtype:
    return jnp.result_type(*(arrays + (jnp.asarray(1.0),)))


def _objective_rows(objective_rows: Any) -> jnp.ndarray:
    rows = jnp.asarray(objective_rows)
    if int(rows.ndim) != 4:
        raise ValueError(
            "objective_rows must have shape (n_surface, n_alpha, n_ky, n_objective)"
        )
    if any(int(size) < 1 for size in rows.shape):
        raise ValueError("objective_rows dimensions must all be positive")
    if not _is_real_numeric_dtype(rows.dtype):
        raise TypeError("objective_rows must be a real numeric array")
    return rows


def _concrete_numpy_array(value: jnp.ndarray | Any) -> np.ndarray | None:
    try:
        return np.asarray(value, dtype=float)
    except (
        Exception
    ) as exc:  # pragma: no cover - exercised by JAX tracers under jit/grad.
        class_name = type(exc).__name__
        if "Tracer" in class_name or "Concretization" in class_name:
            return None
        raise


def _validate_concrete_weights(weights: jnp.ndarray | Any, *, name: str) -> None:
    concrete = _concrete_numpy_array(weights)
    if concrete is None:
        return
    if not np.all(np.isfinite(concrete)):
        raise ValueError(f"{name} must be finite")
    if np.any(concrete < 0.0):
        raise ValueError(f"{name} must be non-negative")
    if float(np.sum(concrete)) <= 0.0:
        raise ValueError(f"{name} must have positive sum")


def _normalized_vector(
    weights: Any | None,
    *,
    size: int,
    name: str,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    if weights is None:
        return jnp.full((int(size),), 1.0 / float(size), dtype=dtype)
    array = jnp.asarray(weights, dtype=dtype)
    if int(array.ndim) != 1 or int(array.shape[0]) != int(size):
        raise ValueError(f"{name} must be a length-{int(size)} vector")
    _validate_concrete_weights(array, name=name)
    return array / jnp.sum(array)


def _normalized_sample_weights(
    objective_rows: jnp.ndarray,
    *,
    sample_weights: Any | None,
    surface_weights: Any | None,
    alpha_weights: Any | None,
    ky_weights: Any | None,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    n_surface, n_alpha, n_ky, _n_objective = (
        int(size) for size in objective_rows.shape
    )
    has_sample_weights = sample_weights is not None
    has_axis_weights = any(
        weight is not None for weight in (surface_weights, alpha_weights, ky_weights)
    )
    if has_sample_weights and has_axis_weights:
        raise ValueError(
            "provide either sample_weights or separable surface/alpha/ky weights, not both"
        )
    if has_sample_weights:
        array = jnp.asarray(sample_weights, dtype=dtype)
        if tuple(int(size) for size in array.shape) != (n_surface, n_alpha, n_ky):
            raise ValueError(
                "sample_weights must have shape (n_surface, n_alpha, n_ky)"
            )
        _validate_concrete_weights(array, name="sample_weights")
        return array / jnp.sum(array)

    surface = _normalized_vector(
        surface_weights, size=n_surface, name="surface_weights", dtype=dtype
    )
    alpha = _normalized_vector(
        alpha_weights, size=n_alpha, name="alpha_weights", dtype=dtype
    )
    ky = _normalized_vector(ky_weights, size=n_ky, name="ky_weights", dtype=dtype)
    return surface[:, None, None] * alpha[None, :, None] * ky[None, None, :]


def portfolio_sample_weight_tensor(
    objective_rows: Any,
    *,
    sample_weights: Any | None = None,
    surface_weights: Any | None = None,
    alpha_weights: Any | None = None,
    ky_weights: Any | None = None,
) -> jnp.ndarray:
    """Return normalized sample weights with shape ``(surface, alpha, ky)``."""

    rows = _objective_rows(objective_rows)
    dtype = _floating_dtype(rows)
    return _normalized_sample_weights(
        rows,
        sample_weights=sample_weights,
        surface_weights=surface_weights,
        alpha_weights=alpha_weights,
        ky_weights=ky_weights,
        dtype=dtype,
    )


def portfolio_objective_weight_vector(
    objective_rows: Any,
    *,
    objective_weights: Any | None = None,
) -> jnp.ndarray:
    """Return normalized objective-column weights."""

    rows = _objective_rows(objective_rows)
    dtype = _floating_dtype(rows)
    return _normalized_vector(
        objective_weights,
        size=int(rows.shape[-1]),
        name="objective_weights",
        dtype=dtype,
    )


def validate_objective_portfolio_contract(
    objective_rows: Any,
    *,
    sample_weights: Any | None = None,
    surface_weights: Any | None = None,
    alpha_weights: Any | None = None,
    ky_weights: Any | None = None,
    objective_weights: Any | None = None,
    reduction: PortfolioReduction = "weighted_mean",
) -> StellaratorObjectivePortfolioContract:
    """Validate row/weight shapes and concrete finite non-negative weights."""

    if reduction not in ("weighted_mean", "mean", "max"):
        raise ValueError("reduction must be one of 'weighted_mean', 'mean', or 'max'")
    if reduction == "mean" and any(
        weight is not None
        for weight in (
            sample_weights,
            surface_weights,
            alpha_weights,
            ky_weights,
            objective_weights,
        )
    ):
        raise ValueError("mean reduction does not accept weights; use weighted_mean")
    if reduction == "max" and any(
        weight is not None
        for weight in (sample_weights, surface_weights, alpha_weights, ky_weights)
    ):
        raise ValueError("max reduction does not accept sample weights")

    rows = _objective_rows(objective_rows)
    _ = portfolio_sample_weight_tensor(
        rows,
        sample_weights=sample_weights if reduction == "weighted_mean" else None,
        surface_weights=surface_weights if reduction == "weighted_mean" else None,
        alpha_weights=alpha_weights if reduction == "weighted_mean" else None,
        ky_weights=ky_weights if reduction == "weighted_mean" else None,
    )
    _ = portfolio_objective_weight_vector(
        rows,
        objective_weights=objective_weights
        if reduction in ("weighted_mean", "max")
        else None,
    )

    n_surface, n_alpha, n_ky, n_objective = (int(size) for size in rows.shape)
    return StellaratorObjectivePortfolioContract(
        n_surfaces=n_surface,
        n_alphas=n_alpha,
        n_ky=n_ky,
        n_objectives=n_objective,
        reduction=reduction,
        uses_sample_weights=sample_weights is not None and reduction == "weighted_mean",
        uses_separable_sample_weights=any(
            weight is not None
            for weight in (surface_weights, alpha_weights, ky_weights)
        )
        and reduction == "weighted_mean",
        uses_objective_weights=objective_weights is not None
        and reduction in ("weighted_mean", "max"),
    )


def aggregate_objective_portfolio(
    objective_rows: Any,
    *,
    sample_weights: Any | None = None,
    surface_weights: Any | None = None,
    alpha_weights: Any | None = None,
    ky_weights: Any | None = None,
    objective_weights: Any | None = None,
    reduction: PortfolioReduction = "weighted_mean",
    validate: bool = True,
) -> jnp.ndarray:
    """Reduce a ``(surface, alpha, ky, objective)`` table to one scalar.

    ``weighted_mean`` normalizes sample and objective weights; ``mean`` is
    unweighted, while ``max`` selects the worst objective-weighted sample.
    """

    if validate:
        validate_objective_portfolio_contract(
            objective_rows,
            sample_weights=sample_weights,
            surface_weights=surface_weights,
            alpha_weights=alpha_weights,
            ky_weights=ky_weights,
            objective_weights=objective_weights,
            reduction=reduction,
        )

    rows = _objective_rows(objective_rows)
    dtype = _floating_dtype(rows)
    values = rows.astype(dtype)

    if reduction == "mean":
        return jnp.mean(values)
    if reduction == "weighted_mean":
        sample = _normalized_sample_weights(
            values,
            sample_weights=sample_weights,
            surface_weights=surface_weights,
            alpha_weights=alpha_weights,
            ky_weights=ky_weights,
            dtype=dtype,
        )
        objective = _normalized_vector(
            objective_weights,
            size=int(values.shape[-1]),
            name="objective_weights",
            dtype=dtype,
        )
        return jnp.sum(values * sample[..., None] * objective)
    if reduction == "max":
        objective = _normalized_vector(
            objective_weights,
            size=int(values.shape[-1]),
            name="objective_weights",
            dtype=dtype,
        )
        return jnp.max(jnp.sum(values * objective, axis=-1))
    raise ValueError("reduction must be one of 'weighted_mean', 'mean', or 'max'")


# ---- Smooth reductions over the tubes of one surface (tubes on the last axis;
# leading axes batch surfaces). Pure and traceable; ``tau`` is a float frozen per
# optimization stage: solve it once on the seed table with ``solve_temperature``.
def _tube_weights(q: jnp.ndarray, weights: Any, volumes: Any) -> jnp.ndarray:
    """Quadrature weight times tube volume, normalized to sum to one."""

    w = jnp.ones(q.shape[-1], q.dtype) if weights is None else jnp.asarray(weights)
    if volumes is not None:
        w = w * jnp.asarray(volumes)
    return w / jnp.sum(w, axis=-1, keepdims=True)


def volume_weighted_mean(q: Any, weights: Any = None, volumes: Any = None):
    """Mean over tubes with weights ``w_i V_i`` (the surface mean of a flux)."""

    q = jnp.asarray(q)
    return jnp.sum(_tube_weights(q, weights, volumes) * q, axis=-1)


def smooth_max(q: Any, tau: float):
    """``tau log sum_i exp(q_i / tau)``, between ``max q`` and ``max q + tau log N``."""

    return tau * jax.scipy.special.logsumexp(jnp.asarray(q) / tau, axis=-1)


def effective_tubes(q: Any, tau: float):
    """``1 / sum_i p_i^2`` of the smooth-maximum weights ``p = softmax(q / tau)``."""

    p = jax.nn.softmax(jnp.asarray(q) / tau, axis=-1)
    return 1.0 / jnp.sum(p * p, axis=-1)


def solve_temperature(q: Any, target: float, *, tol: float = 1.0e-13) -> float:
    """The ``tau`` at which ``effective_tubes(q, tau) = target`` for a 1-D table.

    The effective number rises monotonically from 1 (``tau -> 0``) to N
    (``tau -> inf``) unless the tubes tie, so ``target`` must lie in (1, N) and
    the table must not be constant. Concrete values only: the result is a
    frozen float, never differentiated.
    """

    values = np.asarray(q, dtype=np.float64)
    n = values.size
    if values.ndim != 1 or not 1.0 < target < n:
        raise ValueError("q must be 1-D and target must lie strictly between 1 and N")
    spread = float(values.max() - values.min())
    if spread == 0.0:
        raise ValueError("a constant table has effective number N at every tau")

    def eff(tau: float) -> float:
        p = np.exp((values - values.max()) / tau)
        p /= p.sum()
        return 1.0 / float(np.sum(p * p))

    lo, hi = np.log(spread) - 40.0, np.log(spread) + 40.0
    if not eff(np.exp(lo)) < target < eff(np.exp(hi)):
        raise ValueError("target effective number is not bracketed by the table")
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if eff(np.exp(mid)) < target else (lo, mid)
        if hi - lo < tol:
            break
    return float(np.exp(0.5 * (lo + hi)))


def mean_smooth_max(
    q: Any,
    *,
    smooth_weight: float,
    temperature: float,
    weights: Any = None,
    volumes: Any = None,
    normalization: Any = None,
):
    """Surface term ``(1 - lambda) qbar + lambda S_tau(q)``.

    ``qbar`` is the weighted mean of :func:`volume_weighted_mean`; the smooth
    maximum takes every tube with weight one. ``normalization`` (the seed's
    surface mean, one number per surface) divides ``q`` first.
    """

    q = jnp.asarray(q)
    if normalization is not None:
        q = q / jnp.asarray(normalization)[..., None]
    mean = volume_weighted_mean(q, weights, volumes)
    return (1.0 - smooth_weight) * mean + smooth_weight * smooth_max(q, temperature)


def cvar(
    q: Any,
    *,
    level: float,
    temperature: float,
    weights: Any = None,
    volumes: Any = None,
    iterations: int = 80,
):
    """Smoothed conditional value at risk of the tubes (Rockafellar-Uryasev).

    ``min_eta eta + sum_i w_i softplus_tau(q_i - eta) / (1 - level)``. The
    minimizer is found by bisection and held fixed in the derivative, which is
    exact by the envelope theorem. ``tau -> 0`` gives the mean of the worst
    ``1 - level`` fraction of the weight; the smoothed value is above it.
    """

    q = jnp.asarray(q)
    w = _tube_weights(q, weights, volumes)
    tau = jnp.asarray(temperature, q.dtype)

    def slope(eta):  # derivative of the objective in eta
        return 1.0 - jnp.sum(w * jax.nn.sigmoid((q - eta[..., None]) / tau), -1) / (
            1.0 - level
        )

    def bisect(_, bounds):
        lo, hi = bounds
        mid = 0.5 * (lo + hi)
        up = slope(mid) > 0.0  # slope rises with eta: the minimum lies below mid
        return jnp.where(up, lo, mid), jnp.where(up, mid, hi)

    pad = 40.0 * tau
    lo, hi = jax.lax.stop_gradient(
        jax.lax.fori_loop(
            0,
            iterations,
            bisect,
            (jnp.min(q, -1) - pad, jnp.max(q, -1) + pad),
        )
    )
    eta = jax.lax.stop_gradient(0.5 * (lo + hi))
    excess = tau * jax.nn.softplus((q - eta[..., None]) / tau)
    return eta + jnp.sum(w * excess, axis=-1) / (1.0 - level)


def surface_sum(values: Any, surface_weights: Any):
    """``sum_j W_j F_j`` with the surface weights normalized to sum to one."""

    w = jnp.asarray(surface_weights)
    return jnp.sum(w / jnp.sum(w) * jnp.asarray(values), axis=-1)


VMEXTransportObjectiveKind = Literal[
    "growth",
    "quasilinear_flux",
    "nonlinear_window_heat_flux",
    "eigenvector_quasilinear_flux",
]
VMEXTransportObjectiveTransform = Literal["raw", "scaled", "log1p"]
VMEXTransportWeights = Literal["eigenvector", "geometric_heuristic", "propagator"]


def _smooth_positive(x: jnp.ndarray | float, *, beta: float = 18.0) -> jnp.ndarray:
    """Smooth positive part used to keep objectives differentiable near marginality."""

    arr = jnp.asarray(x)
    beta_arr = jnp.asarray(beta, dtype=arr.dtype)
    return jax.nn.softplus(beta_arr * arr) / beta_arr


@dataclass(frozen=True)
class StellaratorITGSampleSet:
    """Reduced multi-surface/multi-alpha/multi-``k_y`` ITG portfolio contract."""

    surfaces: tuple[float, ...] = (0.50, 0.64, 0.78)
    alphas: tuple[float, ...] = (0.0, 1.0471975511965976)
    ky_values: tuple[float, ...] = (0.10, 0.30, 0.50)
    surface_weights: tuple[float, ...] | None = None
    alpha_weights: tuple[float, ...] | None = None
    ky_weights: tuple[float, ...] | None = None
    reduction: PortfolioReduction = "weighted_mean"

    def __post_init__(self) -> None:
        for name, values in (
            ("surfaces", self.surfaces),
            ("alphas", self.alphas),
            ("ky_values", self.ky_values),
        ):
            arr = np.asarray(values, dtype=float)
            if arr.ndim != 1 or arr.size < 1 or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be a non-empty finite vector")
        if np.any(np.asarray(self.ky_values, dtype=float) <= 0.0):
            raise ValueError("ky_values must be positive")
        for name, weights, expected in (
            ("surface_weights", self.surface_weights, len(self.surfaces)),
            ("alpha_weights", self.alpha_weights, len(self.alphas)),
            ("ky_weights", self.ky_weights, len(self.ky_values)),
        ):
            if weights is None:
                continue
            arr = np.asarray(weights, dtype=float)
            if arr.ndim != 1 or arr.size != expected or not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} must be a finite length-{expected} vector")
            if np.any(arr < 0.0) or float(np.sum(arr)) <= 0.0:
                raise ValueError(f"{name} must be non-negative with positive sum")
        if self.reduction not in ("weighted_mean", "mean", "max"):
            raise ValueError("reduction must be weighted_mean, mean, or max")

    @property
    def n_samples(self) -> int:
        """Number of surface/alpha/ky samples in the rectangular portfolio."""

        return len(self.surfaces) * len(self.alphas) * len(self.ky_values)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""

        return {
            "surfaces": list(self.surfaces),
            "alphas": list(self.alphas),
            "ky_values": list(self.ky_values),
            "surface_weights": None
            if self.surface_weights is None
            else list(self.surface_weights),
            "alpha_weights": None
            if self.alpha_weights is None
            else list(self.alpha_weights),
            "ky_weights": None if self.ky_weights is None else list(self.ky_weights),
            "reduction": self.reduction,
            "n_samples": self.n_samples,
        }


def _module_search_root(module_name: str) -> Path | None:
    """Return the import root for an already importable optional backend."""

    try:
        with geometry_precision():  # importing vmex or booz_xform_jax sets x64
            module = importlib.import_module(module_name)
    except Exception:
        return None
    raw_file = getattr(module, "__file__", None)
    if raw_file is not None:
        return Path(str(raw_file)).resolve(strict=False).parent.parent
    raw_paths = getattr(module, "__path__", None)
    if raw_paths is None:
        return None
    for raw in raw_paths:
        path = Path(str(raw)).resolve(strict=False)
        if path.exists():
            return path
    return None


def _pin_current_optional_backend_paths() -> None:
    """Keep geometry discovery on the same optional backends already imported.

    The differentiable-geometry bridge intentionally prefers explicit local
    checkouts over globally installed packages.  When examples run from a fresh
    temporary clone while another vmex checkout exists in ``$HOME``, that
    preference can otherwise evict the vmex module that owns the traced
    optimization state.  Pinning the currently importable backend paths makes
    the vmex/GKX objective reproducible without requiring users to
    hand-set ``GKX_VMEX_PATH`` or ``GKX_BOOZ_XFORM_JAX_PATH``.
    """

    if not os.environ.get("GKX_VMEX_PATH"):
        root = _module_search_root("vmex")
        if root is not None:
            os.environ.setdefault("GKX_VMEX_PATH", str(root))
    if not os.environ.get("GKX_BOOZ_XFORM_JAX_PATH"):
        root = _module_search_root("booz_xform_jax")
        if root is not None:
            os.environ.setdefault("GKX_BOOZ_XFORM_JAX_PATH", str(root))


@dataclass(frozen=True)
class VMEXTransportObjectiveConfig:
    """Configuration for VMEX to GKX objective evaluation."""

    kind: VMEXTransportObjectiveKind = "nonlinear_window_heat_flux"
    sample_set: StellaratorITGSampleSet = field(default_factory=StellaratorITGSampleSet)
    objective_weights: tuple[float, ...] | None = None
    ntheta: int = 24
    mboz: int = 21
    nboz: int = 21
    n_laguerre: int = 2
    n_hermite: int = 3
    nx: int = 1
    ny: int = 4
    nonlinear_csat: float = 0.85
    nonlinear_saturation_floor: float = 1.0e-10
    reference_length: float | None = None
    reference_b: float | None = None
    objective_transform: VMEXTransportObjectiveTransform = "raw"
    objective_scale: float = 1.0
    surface_chunk_size: int = 0
    validate_finite: bool = True
    growth_softplus_beta: float | None = None
    # heat weight and kperp^2 of the flux kinds: the dominant eigenvector's, the
    # state propagated over propagator_horizon (no eigenpair selected), or the
    # earlier fixed formula of metric and drift moments (kept for comparison)
    transport_weights: VMEXTransportWeights = "eigenvector"
    propagator_horizon: float | tuple[Any, ...] = 8.0

    def __post_init__(self) -> None:
        if self.kind not in (
            "growth",
            "quasilinear_flux",
            "nonlinear_window_heat_flux",
            "eigenvector_quasilinear_flux",
        ):
            raise ValueError(f"unknown VMEX transport objective kind {self.kind!r}")
        if int(self.ntheta) < 4:
            raise ValueError("ntheta must be >= 4")
        if int(self.mboz) < 21 or int(self.nboz) < 21:
            raise ValueError(
                "mboz and nboz must be at least 21 for paper-facing QA optimization"
            )
        if int(self.n_laguerre) < 1 or int(self.n_hermite) < 1:
            raise ValueError("n_laguerre and n_hermite must be positive")
        if int(self.nx) < 1 or int(self.ny) < 3:
            raise ValueError("nx must be positive and ny must be at least 3")
        if float(self.nonlinear_csat) <= 0.0:
            raise ValueError("nonlinear_csat must be positive")
        if self.growth_softplus_beta is not None:
            if (
                not np.isfinite(self.growth_softplus_beta)
                or self.growth_softplus_beta <= 0.0
            ):
                raise ValueError("growth_softplus_beta must be positive and finite")
            if self.kind == "growth" or self.transport_weights == "geometric_heuristic":
                raise ValueError("growth_softplus_beta is not for growth or geometric")
        if self.transport_weights not in get_args(VMEXTransportWeights):
            raise ValueError(f"unknown transport_weights {self.transport_weights!r}")
        if not np.all(np.asarray(self.propagator_horizon, dtype=float) > 0.0):
            raise ValueError("propagator_horizon must be positive")
        if self.transport_weights != "eigenvector" and self.kind not in (
            "quasilinear_flux",
            "nonlinear_window_heat_flux",
        ):
            raise ValueError(
                f"transport_weights={self.transport_weights!r} applies to "
                "quasilinear_flux and nonlinear_window_heat_flux only"
            )
        if self.objective_transform not in ("raw", "scaled", "log1p"):
            raise ValueError(
                f"unknown VMEX transport objective transform {self.objective_transform!r}"
            )
        if float(self.objective_scale) <= 0.0:
            raise ValueError("objective_scale must be positive")
        if int(self.surface_chunk_size) < 0:
            raise ValueError("surface_chunk_size must be non-negative")
        if int(self.surface_chunk_size) > 0 and self.sample_set.reduction not in (
            "weighted_mean",
            "mean",
        ):
            raise ValueError(
                "surface_chunk_size currently supports only mean or weighted_mean reductions"
            )

    def objective_options(self) -> dict[str, Any]:
        """Return GKX solver options for this objective."""

        options: dict[str, Any] = {
            "ntheta": int(self.ntheta),
            "mboz": int(self.mboz),
            "nboz": int(self.nboz),
            "n_laguerre": int(self.n_laguerre),
            "n_hermite": int(self.n_hermite),
            "nx": int(self.nx),
            "ny": int(self.ny),
            "reference_length": self.reference_length,
            "reference_b": self.reference_b,
            "validate_finite": bool(self.validate_finite),
        }
        return {key: value for key, value in options.items() if value is not None}


def _reference_wout_from_context(ctx: Any) -> Any:
    """Return the minimal WOUT metadata needed by the VMEC/Boozer bridge."""

    cfg = getattr(getattr(ctx, "static", None), "cfg", None)
    nfp = int(getattr(cfg, "nfp", 1))
    return SimpleNamespace(
        signgs=int(getattr(ctx, "signgs", -1)),
        nfp=nfp,
        Aminor_p=1.0,
        phi=np.asarray([0.0, -np.pi], dtype=float),
    )


_SOLVER_OBJECTIVE_INDEX = {name: i for i, name in enumerate(SOLVER_OBJECTIVE_NAMES)}


def _solver_table_to_nonlinear_window_proxy(
    table: jnp.ndarray,
    config: VMEXTransportObjectiveConfig,
) -> jnp.ndarray:
    """Map linear solver rows to a smooth reduced nonlinear heat-flux proxy."""

    idx, beta = _SOLVER_OBJECTIVE_INDEX, _softplus_beta(config)
    gamma_plus = _smooth_positive(table[..., idx["gamma"]], beta=beta)
    kperp_eff2 = jnp.maximum(table[..., idx["kperp_eff2"]], 0.0)
    saturation = 1.0 + 2.2 * kperp_eff2 + 0.15 * gamma_plus
    floor = float(config.nonlinear_saturation_floor)
    mean_energy = 2.0 * gamma_plus / jnp.maximum(saturation, floor)
    # W sigmoid(beta W): smooth, and 0 for neutral modes; geometric W is >= 0.08
    weight = table[..., idx["linear_heat_flux_weight"]]
    if config.transport_weights != "geometric_heuristic":
        weight = weight * jax.nn.sigmoid(beta * weight)
    return float(config.nonlinear_csat) * weight * mean_energy


def _normalized_axis_weights(values: Sequence[float] | None, size: int) -> np.ndarray:
    """Return normalized static weights for one separable sample axis."""

    if int(size) <= 0:
        raise ValueError("axis size must be positive")
    if values is None:
        return np.full((int(size),), 1.0 / float(size), dtype=float)
    arr = np.asarray(tuple(float(value) for value in values), dtype=float)
    if arr.shape != (int(size),) or not np.all(np.isfinite(arr)):
        raise ValueError(f"weights must be a finite length-{int(size)} vector")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("weights must have positive sum")
    return arr / total


def _surface_chunk_sample_sets(
    sample_set: StellaratorITGSampleSet,
    *,
    chunk_size: int,
) -> tuple[tuple[StellaratorITGSampleSet, float], ...]:
    """Split a sample set by surface while preserving weighted-mean algebra."""

    surfaces = tuple(float(value) for value in sample_set.surfaces)
    if int(chunk_size) <= 0 or int(chunk_size) >= len(surfaces):
        return ((sample_set, 1.0),)
    if sample_set.reduction not in ("weighted_mean", "mean"):
        raise ValueError(
            "surface chunking currently supports only mean or weighted_mean reductions"
        )
    surface_weights = _normalized_axis_weights(
        sample_set.surface_weights, len(surfaces)
    )
    chunks: list[tuple[StellaratorITGSampleSet, float]] = []
    for start in range(0, len(surfaces), int(chunk_size)):
        indices = tuple(range(start, min(start + int(chunk_size), len(surfaces))))
        chunk_surfaces = tuple(surfaces[index] for index in indices)
        if sample_set.reduction == "mean":
            chunk_weight = float(len(indices) / len(surfaces))
            chunk_surface_weights = None
        else:
            chunk_weight = float(np.sum(surface_weights[list(indices)]))
            chunk_surface_weights = (
                None
                if sample_set.surface_weights is None
                else tuple(
                    float(sample_set.surface_weights[index]) for index in indices
                )
            )
        chunks.append(
            (
                StellaratorITGSampleSet(
                    surfaces=chunk_surfaces,
                    alphas=sample_set.alphas,
                    ky_values=sample_set.ky_values,
                    surface_weights=chunk_surface_weights,
                    alpha_weights=sample_set.alpha_weights,
                    ky_weights=sample_set.ky_weights,
                    reduction=sample_set.reduction,
                ),
                chunk_weight,
            )
        )
    return tuple(chunks)


def _static_grid_options_from_ky_values(
    ky_values: Sequence[float],
    *,
    min_ny: int,
) -> dict[str, Any]:
    """Resolve physical ``ky`` samples without creating traced JAX arrays."""

    values = np.asarray(tuple(float(value) for value in ky_values), dtype=float)
    if values.ndim != 1 or values.size < 1 or not np.all(np.isfinite(values)):
        raise ValueError("ky_values must be a finite non-empty vector")
    if np.any(values <= 0.0):
        raise ValueError("ky_values must be positive")
    base = float(np.min(values))
    ratios = values / base
    indices = np.rint(ratios).astype(int)
    if np.any(indices < 1) or not np.allclose(
        ratios, indices, rtol=5.0e-10, atol=5.0e-12
    ):
        raise ValueError(
            "ky_values must be positive integer multiples of their minimum value"
        )
    if len(set(int(item) for item in indices)) != int(indices.size):
        raise ValueError("ky_values map to duplicate selected ky indices")
    ny = max(int(min_ny), 2 * int(np.max(indices)) + 2)
    return {
        "ky_base": base,
        "ly": float(2.0 * np.pi / base),
        "ny": int(ny),
        "selected_ky_indices": tuple(int(item) for item in indices),
    }


def _solver_objective_row(gamma: jnp.ndarray) -> jnp.ndarray:
    row = jnp.zeros((len(SOLVER_OBJECTIVE_NAMES),), dtype=jnp.asarray(gamma).dtype)
    return row.at[_SOLVER_OBJECTIVE_INDEX["gamma"]].set(gamma)


def _geometric_heuristic_row(
    geom: Any, gamma: jnp.ndarray, *, selected_ky_index: int, ly: float
) -> jnp.ndarray:
    """Row of ``transport_weights="geometric_heuristic"``: fixed-formula weights.

    Heat weight ``0.08 + 0.35 ripple + 0.08 metric + 0.22 drift`` of
    Jacobian-weighted field-line moments, ``kperp^2 = ky^2 <gds2>`` and the
    signed flux ``gamma W / kperp^2``; no eigenvector enters and omega is 0.
    """

    theta = jnp.asarray(getattr(geom, "theta"))
    dtype = theta.dtype

    def profile(name: str, default: float) -> jnp.ndarray:
        value = getattr(geom, f"{name}_profile", jnp.full_like(theta, default))
        return jnp.asarray(value, dtype=dtype)

    jac = jnp.abs(profile("jacobian", 1.0))
    weights = jac / jnp.maximum(jnp.sum(jac), 1.0e-30)
    bmag, gds2 = profile("bmag", 1.0), profile("gds2", 1.0)
    mean_b = jnp.maximum(jnp.abs(jnp.sum(weights * bmag)), 1.0e-30)
    ripple = jnp.sqrt(jnp.sum(weights * (bmag / mean_b - 1.0) ** 2))
    gds21, gds22 = profile("gds21", 0.0), profile("gds22", 1.0)
    metric = jnp.sqrt(jnp.sum(weights * (gds2**2 + 2.0 * gds21**2 + gds22**2)))
    drift = jnp.sqrt(
        jnp.sum(
            weights
            * sum(profile(name, 0.0) ** 2 for name in ("cv", "gb", "cv0", "gb0"))
        )
    )
    ky = jnp.asarray(2.0 * np.pi * float(selected_ky_index) / float(ly), dtype=dtype)
    kperp = jnp.maximum(ky**2 * jnp.sum(weights * jnp.maximum(gds2, 1.0e-8)), 1.0e-8)
    heat_weight = 0.08 + 0.35 * ripple + 0.08 * metric + 0.22 * drift
    flux = gamma * heat_weight / jnp.maximum(kperp, 1.0e-12)
    weights = (heat_weight, 0.25 * heat_weight, flux)
    return jnp.stack([gamma, jnp.zeros_like(gamma), kperp, *weights])


def _tube_linear_params(geom: Any) -> Any:
    """Default drive with the closure scale from the tube, traced or not."""
    gradpar = getattr(geom, "gradpar_value", None)
    if gradpar is None:
        return None
    return replace(_default_gradient_linear_params(), kpar_scale=gradpar)


def _route(config: VMEXTransportObjectiveConfig) -> dict[str, Any]:
    route = {"eigensolver": "finite-time", "horizon": config.propagator_horizon}
    return route if config.transport_weights == "propagator" else {}


def _softplus_beta(config: VMEXTransportObjectiveConfig) -> float:
    return 18.0 if config.growth_softplus_beta is None else config.growth_softplus_beta


def _with_eigenvector_flux(
    rows: jnp.ndarray, config: VMEXTransportObjectiveConfig
) -> jnp.ndarray:
    """Set the flux column of eigenvector rows (last axis) for the configured kind.

    ``quasilinear_flux`` takes the smooth positive part of gamma and weights
    ``W_Q`` by ``sigmoid(beta W_Q)``, both with :func:`_softplus_beta`, so a
    stable mode or a transient with ``W_Q < 0`` adds almost nothing.
    ``eigenvector_quasilinear_flux`` keeps the signed gamma and ``W_Q`` unless
    ``growth_softplus_beta`` is given (then the signed ``W_Q``).
    """

    index = _SOLVER_OBJECTIVE_INDEX
    signed = config.kind == "eigenvector_quasilinear_flux"
    if signed and not config.growth_softplus_beta:
        return rows
    beta, weight = _softplus_beta(config), rows[..., index["linear_heat_flux_weight"]]
    if not signed:
        weight = weight * jax.nn.sigmoid(beta * weight)
    gamma = _smooth_positive(rows[..., index["gamma"]], beta=beta)
    kperp = jnp.maximum(rows[..., index["kperp_eff2"]], 1.0e-12)
    flux = saturated_flux_from_linear_weight(
        weight, gamma, kperp, include_stable_modes=True
    )
    return rows.at[..., index["mixing_length_heat_flux_proxy"]].set(flux)


def _transport_row_from_geometry(
    geom: Any,
    *,
    selected_ky_index: int,
    config: VMEXTransportObjectiveConfig,
    grid_options: dict[str, Any],
) -> jnp.ndarray:
    """Objective row of one (tube, k_y), the per-tube form of the batched table.

    ``growth`` and the geometric-heuristic weights take only the growth rate;
    otherwise the row is ``solver_objective_vector_from_geometry``: gamma, omega,
    and the eigenvector's ``kperp_eff2`` and flux weights.
    """

    options: dict[str, Any] = {
        "selected_ky_index": int(selected_ky_index),
        "n_laguerre": int(config.n_laguerre),
        "n_hermite": int(config.n_hermite),
        "nx": int(config.nx),
        "ny": int(grid_options["ny"]),
        "ly": float(grid_options["ly"]),
        "params_linear": _tube_linear_params(geom),
    }
    if config.kind == "growth" or config.transport_weights == "geometric_heuristic":
        gamma = solver_growth_rate_from_geometry(geom, **options)
        if config.kind == "growth":
            return _solver_objective_row(gamma)
        return _geometric_heuristic_row(
            geom, gamma, selected_ky_index=selected_ky_index, ly=options["ly"]
        )
    row = solver_objective_vector_from_geometry(geom, **options, **_route(config))
    return _with_eigenvector_flux(row, config)


def _transport_feature_table_from_state(
    state: Any,
    static: Any,
    indata: Any,
    wout_reference: Any,
    config: VMEXTransportObjectiveConfig,
    grid_options: dict[str, Any],
) -> jnp.ndarray:
    """Rows ``(surface, alpha, ky, objective)``; eigenvector rows vmap over tubes and ky.

    Each tube is its own Boozer transform, built in a Python loop.
    """

    samples = config.sample_set
    selected = cast(tuple[int, ...], grid_options["selected_ky_indices"])
    geometries = [
        flux_tube_geometry_from_vmec_boozer_state(
            state,
            static,
            indata,
            wout_reference,
            torflux=float(torflux),
            alpha=float(alpha),
            ntheta=int(config.ntheta),
            mboz=int(config.mboz),
            nboz=int(config.nboz),
            reference_length=config.reference_length,
            reference_b=config.reference_b,
            validate_finite=bool(config.validate_finite),
        )
        for torflux in samples.surfaces
        for alpha in samples.alphas
    ]
    if not geometries:
        raise RuntimeError("VMEX transport objective produced no sample rows")
    if config.kind == "growth" or config.transport_weights == "geometric_heuristic":
        rows = [
            _transport_row_from_geometry(
                geom, selected_ky_index=k, config=config, grid_options=grid_options
            )
            for geom in geometries
            for k in selected
        ]
        table = jnp.stack(rows)
    else:
        table = solver_objective_table_from_geometries(
            stack_flux_tube_geometries(geometries),
            jnp.asarray(selected),
            n_laguerre=int(config.n_laguerre),
            n_hermite=int(config.n_hermite),
            nx=int(config.nx),
            ny=int(grid_options["ny"]),
            ly=float(grid_options["ly"]),
            **_route(config),
        )
        table = _with_eigenvector_flux(table, config)
    shape = (len(samples.surfaces), len(samples.alphas), len(selected), -1)
    return jnp.reshape(table, shape)


def _apply_objective_transform(
    value: jnp.ndarray,
    config: VMEXTransportObjectiveConfig,
) -> jnp.ndarray:
    """Return a dimensionless transport residual with optional safe scaling."""

    raw = jnp.asarray(value)
    if config.objective_transform == "raw":
        return raw
    scale = jnp.asarray(float(config.objective_scale), dtype=raw.dtype)
    scaled = raw / jnp.maximum(scale, jnp.asarray(1.0e-30, dtype=raw.dtype))
    if config.objective_transform == "scaled":
        return scaled
    return jnp.sign(scaled) * jnp.log1p(jnp.abs(scaled))


def _transport_objective_raw_value_from_state(
    state: Any,
    static: Any,
    indata: Any,
    wout_reference: Any,
    cfg: VMEXTransportObjectiveConfig,
) -> jnp.ndarray:
    """Evaluate the untransformed scalar transport objective."""

    samples = cfg.sample_set
    solver_options = cfg.objective_options()
    grid_options = _static_grid_options_from_ky_values(
        samples.ky_values,
        min_ny=int(solver_options.get("ny", cfg.ny)),
    )
    solver_options["ny"] = int(grid_options["ny"])
    solver_options["ly"] = float(grid_options["ly"])
    table = _transport_feature_table_from_state(
        state,
        static,
        indata,
        wout_reference,
        cfg,
        grid_options,
    )
    if cfg.kind == "nonlinear_window_heat_flux":
        objective_table = _solver_table_to_nonlinear_window_proxy(table, cfg)[..., None]
    elif cfg.kind == "growth":
        objective_table = table[..., _SOLVER_OBJECTIVE_INDEX["gamma"]][..., None]
    else:
        objective_table = table[
            ..., _SOLVER_OBJECTIVE_INDEX["mixing_length_heat_flux_proxy"]
        ][..., None]
    weights = (1.0,) if cfg.objective_weights is None else cfg.objective_weights
    value = aggregate_objective_portfolio(
        objective_table,
        surface_weights=samples.surface_weights,
        alpha_weights=samples.alpha_weights,
        ky_weights=samples.ky_weights,
        objective_weights=weights,
        reduction=samples.reduction,
    )
    return jnp.asarray(value)


def _chunked_transport_objective_raw_value_from_state(
    state: Any,
    static: Any,
    indata: Any,
    wout_reference: Any,
    cfg: VMEXTransportObjectiveConfig,
) -> jnp.ndarray:
    """Evaluate a weighted-mean raw objective one surface chunk at a time."""

    raw_value = None
    for chunk_sample_set, chunk_weight in _surface_chunk_sample_sets(
        cfg.sample_set,
        chunk_size=int(cfg.surface_chunk_size),
    ):
        chunk_cfg = replace(
            cfg,
            sample_set=chunk_sample_set,
            surface_chunk_size=0,
            objective_transform="raw",
            objective_scale=1.0,
        )
        chunk_value = _transport_objective_raw_value_from_state(
            state,
            static,
            indata,
            wout_reference,
            chunk_cfg,
        )
        weighted = (
            jnp.asarray(float(chunk_weight), dtype=jnp.asarray(chunk_value).dtype)
            * chunk_value
        )
        raw_value = weighted if raw_value is None else raw_value + weighted
    if raw_value is None:
        raise RuntimeError("surface chunking produced no objective chunks")
    return jnp.asarray(raw_value)


def vmex_transport_objective_from_state(
    state: Any,
    static: Any,
    indata: Any,
    wout_reference: Any,
    config: VMEXTransportObjectiveConfig | None = None,
) -> jnp.ndarray:
    """Evaluate a scalar GKX transport objective from a VMEX state."""

    _pin_current_optional_backend_paths()
    cfg = config or VMEXTransportObjectiveConfig()
    if int(cfg.surface_chunk_size) > 0:
        value = _chunked_transport_objective_raw_value_from_state(
            state,
            static,
            indata,
            wout_reference,
            cfg,
        )
    else:
        value = _transport_objective_raw_value_from_state(
            state,
            static,
            indata,
            wout_reference,
            cfg,
        )
    return _apply_objective_transform(value, cfg)


@dataclass(frozen=True)
class VMEXGKXTransportObjective:
    """Evaluate a configured transport metric from a solved VMEX state."""

    config: VMEXTransportObjectiveConfig = field(
        default_factory=VMEXTransportObjectiveConfig
    )
    wout_reference: Any | None = None

    def J(self, ctx: Any, state: Any) -> jnp.ndarray:
        """Return the scalar transport objective for VMEX callbacks."""

        wout_ref = (
            self.wout_reference
            if self.wout_reference is not None
            else _reference_wout_from_context(ctx)
        )
        return vmex_transport_objective_from_state(
            state,
            ctx.static,
            ctx.indata,
            wout_ref,
            self.config,
        )


__all__ = [
    "VMEXGKXTransportObjective",
    "VMEXTransportObjectiveConfig",
    "VMEXTransportObjectiveKind",
    "VMEXTransportObjectiveTransform",
    "vmex_transport_objective_from_state",
    "PortfolioReduction",
    "StellaratorObjectivePortfolioContract",
    "aggregate_objective_portfolio",
    "portfolio_objective_weight_vector",
    "portfolio_sample_weight_tensor",
    "validate_objective_portfolio_contract",
    "volume_weighted_mean",
    "smooth_max",
    "effective_tubes",
    "solve_temperature",
    "mean_smooth_max",
    "cvar",
    "surface_sum",
]
