"""Smooth reductions over the flux tubes of one surface.

Tubes are on the last axis; leading axes batch surfaces. Pure and traceable;
``tau`` is a float frozen per optimization stage: solve it once on the seed table
with :func:`solve_temperature`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np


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
