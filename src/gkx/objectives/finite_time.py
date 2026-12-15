"""Finite-time propagator growth and the propagated state; no eigenpair is selected."""

from __future__ import annotations

from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np


FiniteTimeEstimator = Literal["two-window", "single-window"]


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
    candidates: tuple[float, ...] = (16.0, 32.0, 64.0, 128.0, 256.0, 512.0),
    rtol: float = 0.02,
    marginal_growth: float = 5.0e-3,
    marginal_horizon: float = 64.0,
    min_efolds: float = 4.0,
) -> tuple[float, bool, float]:
    """Two-window horizon for one sample, chosen once, outside any derivative.

    ``T`` doubles through ``candidates`` (``P <- P @ P``). With
    ``tol = rtol * max(|gamma_2|, marginal_growth)`` between successive
    candidates:

    - converged: ``gamma_2 >= marginal_growth``, it changed by ``<= tol``, and
      ``N_e = gamma_2 T >= min_efolds``. The default 4 is ``N_0 + log(49) / a``
      for the e-folding weight's defaults (``N_0 = 2``, ``a = 2``), where
      :func:`efolding_growth` keeps 0.98 of the growth rate; a gapped mode with
      fewer e-folds keeps doubling instead of being weighted down;
    - still rising: it grew by more than ``tol``; keep doubling (a mode emerging
      from a start vector that projects mostly on damped and neutral modes has a
      small but rising ``gamma_2`` at short ``T``);
    - capped: ``gamma_2 < marginal_growth``, not rising, and ``T >=
      marginal_horizon``. Near-marginal samples are capped and NOT converged: a
      mode a gap ``d`` above a neutral bath needs ``T`` of several ``1 / d``, and
      in between the derivative carries a beating term of size ``T exp(-d T)``.

    A sample that never converges returns the last candidate, also flagged.
    Returns ``(T, capped, N_e)`` with ``N_e = gamma_2 T``. Pass the horizons as
    the table's ``horizon`` (one per tube and ``ky``); changing them between
    optimizer steps makes the objective jump.
    """

    if any(b != 2.0 * a for a, b in zip(candidates, candidates[1:])):
        raise ValueError("candidates must double: P(2 T) is formed as P(T) @ P(T)")
    a = np.asarray(matrix, dtype=complex)
    mu = float(np.real(np.trace(a))) / a.shape[0]
    shift = a - mu * np.eye(a.shape[0])
    start = np.exp(1j * 0.6180339887498948 * np.arange(1, a.shape[0] + 1))
    tiny = np.finfo(float).tiny

    def rescaled(matrix: np.ndarray, log_scale: float) -> tuple[np.ndarray, float]:
        peak = max(float(np.max(np.abs(matrix))), tiny)
        return matrix / peak, log_scale + np.log(peak)

    # exp(T0 shift) by scaling and squaring, rescaled after every squaring, so a
    # wide spread of Re(lambda) about mu (T0 spread > 709) stays finite
    squarings = max(
        0, int(np.ceil(np.log2(max(candidates[0] * np.abs(shift).sum(0).max(), 1.0))))
    )
    propagator, log_scale = rescaled(
        np.asarray(jax.scipy.linalg.expm(candidates[0] / 2**squarings * shift)), 0.0
    )
    for _ in range(squarings):
        propagator, log_scale = rescaled(propagator @ propagator, 2.0 * log_scale)
    previous = None
    for index, horizon in enumerate(candidates):
        if index:  # P(2 T) = P(T)^2, rescaled to stay in range
            propagator, log_scale = rescaled(propagator @ propagator, 2.0 * log_scale)
        first = propagator @ start
        second = propagator @ (first / max(np.linalg.norm(first), tiny))
        norm = max(np.linalg.norm(second), tiny)
        growth = mu + (np.log(norm) + log_scale) / horizon
        if previous is not None:
            tol = rtol * max(abs(growth), marginal_growth)
            settled = abs(growth - previous) <= tol and growth * horizon >= min_efolds
            if growth >= marginal_growth and settled:
                return float(horizon), False, growth * horizon
            rising = growth - previous > tol
            if growth < marginal_growth and not rising and horizon >= marginal_horizon:
                return float(horizon), True, growth * horizon
        previous = growth
    return float(candidates[-1]), True, growth * candidates[-1]


def finite_time_horizons(
    matrices: Any, *, efold_threshold: float = 2.0, **options: Any
) -> dict[str, Any]:
    """:func:`finite_time_horizon` of every ``(..., n, n)`` matrix, with a summary.

    Returns the horizons, the capped flags and ``N_e`` with the batch shape (pass
    ``tuple(map(tuple, ...))``-style nested data as ``propagator_horizon``), and
    ``fraction_below``: the share of samples with ``N_e < efold_threshold``,
    which the e-folding weight mostly switches off.
    """

    stack = np.asarray(matrices)
    rows = [
        finite_time_horizon(m, **options) for m in stack.reshape(-1, *stack.shape[-2:])
    ]
    horizon, capped, efolds = (
        np.asarray(v).reshape(stack.shape[:-2]) for v in zip(*rows)
    )
    below = float(np.mean(efolds < efold_threshold))
    return {
        "horizon": horizon,
        "capped": capped,
        "efolds": efolds,
        "fraction_below": below,
    }
