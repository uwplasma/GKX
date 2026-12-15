"""Finite-time propagator growth and the propagated block; no eigenpair is selected."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_SQUARINGS = 16


def finite_time_growth_rate(matrix: jnp.ndarray, horizon: Any) -> jnp.ndarray:
    """Growth rate of the whole propagator over a horizon; no mode or start vector is picked.

    With ``M(t) = exp(t A)``, ``(log ||M(2T)||_F - log ||M(T)||_F) / T``: the
    Frobenius norm takes every start direction with weight one, so the value
    is unchanged by a unitary change of basis and smooth where branches swap
    dominance, are degenerate or merge at an exceptional point. A mode ``Delta``
    below the top leaves ``O(exp(-2 Delta T))`` per mode (``n`` modes need
    ``Delta T`` above about ``log(n) / 2``); a Jordan block of size ``k``
    leaves ``(k - 1) log 2 / T``.

    ``exp(T (A - mu) / 2^16)``, ``mu = Re(tr A) / n`` (no gradient; added back
    exactly), is squared 16 times, each product divided by its largest entry
    (no gradient; the logarithm is added back exactly). The result is finite
    while ``T ||A - mu||_1 < 5.37 * 2^33`` (expm's own 16 squarings) and ``T
    (max Re(lambda) - mu) < 709 * 2^16`` (float64 ``exp``), about ``4.6e10`` and
    ``4.6e7``; beyond either it is NaN. ``exp(2 T A)`` is never formed: the
    second window applies ``M(T)`` to the unit-norm ``M(T)``.
    """

    return _propagated_block(matrix, horizon)[0]


def _propagated_block(
    matrix: jnp.ndarray, horizon: Any
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Growth rate and ``M(T) M(T) / ||M(T)||_F`` divided by its largest entry."""

    a = jnp.asarray(matrix)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError("matrix must be square")
    concrete = not isinstance(horizon, jax.core.Tracer)
    if concrete and not np.all(np.isfinite(horizon) & (np.asarray(horizon) > 0)):
        raise ValueError("horizon must be positive and finite")
    dtype = jnp.result_type(a.dtype, jnp.complex64)
    a, t = a.astype(dtype), jnp.asarray(horizon, jnp.real(jnp.zeros((), dtype)).dtype)
    tiny = jnp.finfo(t.dtype).tiny

    def scaled(image):
        scale = jnp.maximum(jax.lax.stop_gradient(jnp.max(jnp.abs(image))), tiny)
        return image / scale, jnp.log(scale)

    mu = jax.lax.stop_gradient(jnp.real(jnp.trace(a)) / a.shape[0])
    shifted = t / 2**_SQUARINGS * (a - mu * jnp.eye(a.shape[0], dtype=dtype))
    propagator, log_scale = scaled(jax.scipy.linalg.expm(shifted))
    for _ in range(_SQUARINGS):
        propagator, log_step = scaled(propagator @ propagator)
        log_scale = 2.0 * log_scale + log_step
    image, log_step = scaled(propagator @ (propagator / jnp.linalg.norm(propagator)))
    log_norm = log_scale + log_step + 0.5 * jnp.log(jnp.sum(jnp.abs(image) ** 2))
    return mu + log_norm / t, image


def finite_time_pair(
    matrix: jnp.ndarray, horizon: Any
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """``(gamma + i omega, X)`` in place of an eigenpair: the whole propagated block.

    ``gamma`` is :func:`finite_time_growth_rate`; the columns of ``X`` are
    ``M(2T) e_j`` (up to one common factor) for every basis vector ``e_j``, and
    ``omega = Im tr(X^H A X) / tr(X^H X)``. A quadratic observable ``x^H H x /
    x^H N x`` of a mode becomes ``tr(X^H H X) / tr(X^H N X)``: the
    leading mode's value once the gap is resolved, an ``exp(4 gamma_k T)``
    weighted mixture of a nearly degenerate cluster otherwise, and smooth
    across degeneracies and exceptional points. ``horizon`` is plain data
    and is not differentiated.
    """

    growth, block = _propagated_block(matrix, horizon)
    a = jnp.asarray(matrix, block.dtype)
    rayleigh = jnp.vdot(block, a @ block) / jnp.vdot(block, block)
    return growth + 1j * jnp.imag(rayleigh), block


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
