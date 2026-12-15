"""Finite-time propagator growth and the propagated state; no eigenpair is selected."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np


FiniteTimeEstimator = Literal["two-window", "single-window"]
HORIZON_CANDIDATES = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0)
_EXPM_NORM = 5.371920351148152 * 2.0**16  # expm's Pade-13 norm bound, 16 squarings


def finite_time_growth_rate(
    matrix: jnp.ndarray,
    horizon: float,
    *,
    start_columns: int = 1,
    estimator: FiniteTimeEstimator = "two-window",
) -> jnp.ndarray:
    """Growth rate of the linear propagator over a fixed horizon; no mode is picked.

    ``"single-window"``: ``log(||exp(T A) V||_F / ||V||_F) / T`` for a fixed
    start block ``V`` of ``start_columns`` columns with unit-modulus
    golden-ratio phases (the start of the adaptive propagator route).
    ``"two-window"`` (default): ``(log||G(2T)|| - log||G(T)||) / T`` with
    ``G(t) = exp(t A) V``, which cancels the ``log(start weight) / T`` offset of
    the single window and leaves ``O(exp(-2 gap T))`` and, at a Jordan block of
    size ``k``, ``(k - 1) log 2 / T``. No eigenvalue is selected, so either value
    is smooth where two branches swap dominance or merge, where the dominant
    ``Re(lambda)`` has a kink or a square-root branch point.

    One dense Pade ``expm`` of ``T (A - mu I)``, ``mu = Re(tr A) / n`` (no
    gradient; added back exactly), is applied twice, the second time to the
    unit-norm first image, so ``exp(2 T A)`` is never formed; images are scaled
    by their largest entry before squaring. Only ``T`` times the spread of
    ``Re(lambda)`` above ``mu`` must stay inside the float64 exponent range.
    """

    return _propagated_block(matrix, horizon, start_columns, estimator)[0]


def _propagated_block(
    matrix: jnp.ndarray, horizon: Any, start_columns: int, estimator: str
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Finite-time growth rate and the last image divided by its largest entry."""

    a = jnp.asarray(matrix)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square")
    concrete = not isinstance(horizon, jax.core.Tracer)
    if concrete and not np.all(np.asarray(horizon) > 0.0) or int(start_columns) < 1:
        raise ValueError("horizon and start_columns must be positive")
    if estimator not in ("two-window", "single-window"):
        raise ValueError("estimator must be 'two-window' or 'single-window'")
    dtype = jnp.result_type(a.dtype, jnp.complex64)
    phases = np.outer(np.arange(1, a.shape[0] + 1), np.arange(1, start_columns + 1))
    start = jnp.asarray(np.exp(1j * 0.6180339887498948 * phases), dtype)
    a, t = a.astype(dtype), jnp.asarray(horizon, jnp.real(jnp.zeros((), dtype)).dtype)
    mu = jax.lax.stop_gradient(jnp.real(jnp.trace(a)) / a.shape[0])
    propagator = jax.scipy.linalg.expm(t * (a - mu * jnp.eye(a.shape[0], dtype=dtype)))
    tiny = jnp.finfo(t.dtype).tiny

    def scaled(image):
        scale = jnp.maximum(jax.lax.stop_gradient(jnp.max(jnp.abs(image))), tiny)
        return image / scale, scale

    image, scale = scaled(propagator @ start)
    if estimator == "two-window":
        start = image / jnp.linalg.norm(image)  # differentiable unit norm
        image, scale = scaled(propagator @ start)
    ratio = jnp.sum(jnp.abs(image) ** 2) / jnp.sum(jnp.abs(start) ** 2)
    return mu + (jnp.log(scale) + 0.5 * jnp.log(ratio)) / t, image


def finite_time_pair(
    matrix: jnp.ndarray, horizon: Any
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(gamma_2 + i omega, G(2 T))`` for one start column, in place of an eigenpair.

    ``gamma_2`` is the two-window :func:`finite_time_growth_rate`, ``G(2 T)``
    the second image (scaled by its largest entry) and ``omega`` the imaginary
    part of its Rayleigh quotient. ``horizon`` is plain data and is not
    differentiated.
    """

    growth, image = _propagated_block(matrix, horizon, 1, "two-window")
    vector = image[:, 0]
    rayleigh = jnp.vdot(vector, matrix @ vector) / jnp.vdot(vector, vector)
    return growth + 1j * jnp.imag(rayleigh), vector


def efolding_growth(
    gamma: Any, horizon: Any, *, threshold: float = 2.0, sharpness: float = 2.0
) -> jnp.ndarray:
    """Growth counted by its e-folds over the window: ``N_e = gamma T``.

    ``log(1 + exp(a N_e)) / (a T) * sigmoid(a (N_e - N_0))`` with ``a =
    sharpness`` and ``N_0 = threshold``: half weight for a mode amplified
    ``e^N_0`` (``e^2``, about 7x, by default) over the window ``T``, full weight
    and slope 1 well above it, and a value below ``0.02 log 2 / (a T)`` with
    slope about 0.02 for a neutral sample (``N_e = 0``). Smooth everywhere;
    ``horizon`` is plain data, not differentiated.
    """

    gamma = jnp.asarray(gamma)
    horizon = jnp.asarray(horizon, dtype=gamma.dtype)
    efolds = gamma * horizon
    gate = jax.nn.sigmoid(sharpness * (efolds - threshold))
    return jax.nn.softplus(sharpness * efolds) / (sharpness * horizon) * gate


def finite_time_horizon(
    matrix: Any,
    *,
    flux_errors: Any = None,
    candidates: tuple[float, ...] = HORIZON_CANDIDATES,
    rtol: float = 0.02,
    marginal_growth: float = 5.0e-3,
    min_efolds: float = 4.0,
) -> tuple[float, str, float]:
    """Horizon of one sample from its dense spectrum, chosen once, outside any derivative.

    With ``gamma_1 > gamma_2 >= ...`` the real parts of the eigenvalues and ``gap
    = gamma_1 - gamma_2``, the status is

    - ``"marginal"``: ``gamma_1 < marginal_growth``. The sample keeps the largest
      candidate, where the e-folding weight gives it a small smooth contribution;
    - ``"converged"``: the smallest candidate with ``N_e = gamma_1 T >=
      min_efolds`` (4: :func:`efolding_growth` keeps 0.98 of the growth rate) and
      either ``gap T >= 3`` (``G(2 T)`` holds ``e^-6`` of the next mode) or
      ``flux_errors[i] <= rtol``, the relative flux error of the propagated state
      at candidate ``i`` (optional);
    - ``"mixed_modes"``: not converged and ``gap T < 2`` at the largest candidate.
      The propagated state stays a mixture of two nearly degenerate modes, a
      smooth stand-in for the eigenpair that swaps between them;
    - ``"unconverged"``: none of these (too few e-folds, or ``2 <= gap T < 3``
      with the flux still off); the largest candidate.

    Candidates with ``T (gamma_1 - mu) > 600`` (``mu = Re(tr A) / n``; the
    traced propagator would overflow) or ``T ||A - mu I||_1 > 5.37 * 2**16``
    (more squarings than ``jax.scipy.linalg.expm`` allows: it returns NaN) are
    skipped. If none is left, the sample is tested at the largest ``T`` inside
    both limits instead: a mode growing fast above a strongly damped one
    converges there in a fraction of the shortest candidate. Returns ``(T,
    status, gamma_1 T)``. Pass the horizons as ``propagator_horizon`` and keep
    them fixed while an optimizer searches: re-choosing them moves the
    objective in steps.
    """

    a = np.asarray(matrix, dtype=complex)
    real = np.sort(np.linalg.eigvals(a).real)[::-1]
    growth, gap = real[0], real[0] - real[1] if real.size > 1 else np.inf
    mu = float(np.real(np.trace(a))) / a.shape[0]
    spread, norm = growth - mu, float(np.abs(a - mu * np.eye(a.shape[0])).sum(0).max())
    errors = np.full(len(candidates), np.inf) if flux_errors is None else flux_errors
    allowed = [
        (t, e)
        for t, e in zip(candidates, errors)
        if t * spread <= 600.0 and t * norm <= _EXPM_NORM
    ] or [(min(600.0 / spread if spread > 0 else np.inf, _EXPM_NORM / norm), np.inf)]
    if growth >= marginal_growth:
        for horizon, error in allowed:
            if growth * horizon >= min_efolds and (gap * horizon >= 3 or error <= rtol):
                return float(horizon), "converged", growth * horizon
    horizon = float(allowed[-1][0])
    if growth < marginal_growth:
        status = "marginal"
    else:
        status = "mixed_modes" if gap * horizon < 2 else "unconverged"
    return horizon, status, growth * horizon


def finite_time_horizons(
    matrices: Any, *, flux_errors: Any = None, **options: Any
) -> dict[str, np.ndarray]:
    """:func:`finite_time_horizon` of every ``(..., n, n)`` matrix.

    ``flux_errors`` has the batch shape plus one trailing axis over the
    candidates. Returns ``horizon``, ``status`` and ``efolds`` with the batch
    shape.
    """

    stack = np.asarray(matrices)
    batch = stack.shape[:-2]
    errors = [None] * int(np.prod(batch))
    if flux_errors is not None:
        errors = list(np.asarray(flux_errors).reshape(len(errors), -1))
    rows = [
        finite_time_horizon(m, flux_errors=e, **options)
        for m, e in zip(stack.reshape(-1, *stack.shape[-2:]), errors)
    ]
    horizon, status, efolds = (np.asarray(v).reshape(batch) for v in zip(*rows))
    return {"horizon": horizon, "status": status, "efolds": efolds}
