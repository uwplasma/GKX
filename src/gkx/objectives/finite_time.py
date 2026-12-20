"""Finite-time propagator growth and the propagated block; no eigenpair is selected."""

from __future__ import annotations

from typing import Any

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.params import _is_tracer
from gkx.operators.moments import _cached_hermitian_mode_weight
from gkx.terms.assembly import _species_arrays
from gkx.terms.fields import (
    _electrostatic_phi,
    _field_moments,
    _field_solve_coefficients,
)

_SQUARINGS = 16


def finite_time_growth_rate(matrix: jnp.ndarray, horizon: Any) -> jnp.ndarray:
    """Growth rate of the whole propagator over a horizon; no mode or start vector is picked.

    With ``M(t) = exp(t A)``, ``(log ||M(2T)||_F - log ||M(T)||_F) / T``: the
    Frobenius norm takes every start direction with weight one, so the value
    is unchanged by a change of basis unitary in the Euclidean norm of the
    stored coordinates (:func:`finite_time_pair` takes another norm) and
    smooth where branches swap dominance, are degenerate or merge at an
    exceptional point. A mode ``Delta`` below the top leaves
    ``O(exp(-2 Delta T))`` per mode (``n`` modes need ``Delta T`` above about
    ``log(n) / 2``); a Jordan block of size ``k`` leaves ``(k - 1) log 2 / T``.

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
    matrix: jnp.ndarray, horizon: Any, metric: jnp.ndarray | None = None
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

    These traces are invariant under changes of basis that are unitary in the
    norm they use. With ``metric = None`` that is the Euclidean norm of the
    stored coordinates. A Hermitian positive-definite ``metric`` ``P = R^H R``
    (Cholesky) measures growth in ``||g||_P^2 = g^H P g`` instead: the block is
    that of ``B = R A R^{-1}``, mapped back by ``R^{-1}``, so ``X X^H`` is
    ``M(2T) P^{-1} M(2T)^H`` up to a factor and ``omega`` is the
    ``P``-weighted Rayleigh quotient. Gradients reach ``metric`` too.
    """

    a = jnp.asarray(matrix)
    if metric is None:
        growth, block = _propagated_block(a, horizon)
        a = a.astype(block.dtype)
        rayleigh = jnp.vdot(block, a @ block) / jnp.vdot(block, block)
        return growth + 1j * jnp.imag(rayleigh), block
    solve = jax.scipy.linalg.solve_triangular
    r = jnp.linalg.cholesky(jnp.asarray(metric)).conj().T  # P = R^H R
    eigenvalue, block = finite_time_pair(r @ solve(r, a.T, trans="T").T, horizon)
    return eigenvalue, solve(r, block)  # B = R A R^{-1}; X = R^{-1} Y


def free_energy_metric(
    cache: Any, params: Any, vol_fac: jnp.ndarray, state_shape: tuple[int, ...]
) -> jnp.ndarray:
    """``P`` with ``g^H P g / 2`` the free energy ``W`` of ``free_energy_budget``.

    Electrostatic: ``W = 1/2 sum n_s T_s fac vol Re(H^* g)`` with ``H = g +
    delta_m0 J_l phi / tz_s``. ``P`` is the diagonal ``n_s T_s fac vol`` plus,
    on the ``m = 0`` moments, the Hermitian part of ``D^T K^H C``: ``D g`` is
    the charge density ``nbar`` (one value per ``(k_y, k_x, z)``), ``K`` the
    field solve ``nbar -> phi`` (with the zonal adiabatic-electron correction),
    and ``C g`` the weighted ``sum J_l g / tz_s`` it multiplies. ``K`` comes
    from one field solve per ``(k_y, k_x, z)`` point, not one per state.

    Every entry of ``cache.dealias_mask`` must be ``True`` (a ``False`` entry
    leaves a zero row and column, making the metric singular). When calling
    under ``jax.jit``, ``cache.dealias_mask`` must be static/concrete because
    traced arrays cannot be validated at trace time.
    """

    mask = getattr(cache, "dealias_mask", None)
    if mask is not None and not _is_tracer(mask) and not np.all(np.asarray(mask)):
        raise ValueError(
            "the free-energy metric needs every mode of the grid kept: "
            "dealias_mask has False entries, where the metric is singular"
        )
    shape = tuple(state_shape) if len(state_shape) == 6 else (1, *state_shape)
    ns, nl, nm = shape[:3]
    real = jnp.real(cache.Jl).dtype
    s = _species_arrays(params, ns, real)
    jl = jnp.reshape(cache.Jl, (ns, nl, *shape[3:]))
    zero, off = jnp.zeros(shape, jnp.result_type(real, jnp.complex64)), jnp.zeros(())
    coeffs = _field_solve_coefficients(
        zero, cache, params, charge=s.charge, density=s.density, temp=s.temp,
        mass=s.mass, tz=s.tz, vth=s.vth, fapar=off, w_bpar=off,
    )  # fmt: skip
    moments = _field_moments(zero, coeffs)
    nf = int(np.prod(shape[3:]))

    def phi_of(unit: jnp.ndarray) -> jnp.ndarray:
        nbar = jnp.reshape(unit, shape[3:]).astype(moments.nbar.dtype)
        return jnp.reshape(
            _electrostatic_phi(cache, coeffs, dataclasses.replace(moments, nbar=nbar)),
            -1,
        )

    k = jax.vmap(phi_of, out_axes=1)(jnp.eye(nf, dtype=real))  # phi = K nbar
    fac = _cached_hermitian_mode_weight(cache, use_dealias=True)
    vol = (fac[..., None] * jnp.asarray(vol_fac, real))[None, None, None]
    nt = (s.density * s.temp)[:, None, None, None, None, None]
    weight = jnp.broadcast_to(nt * vol, shape)
    zt = jnp.where(s.tz == 0.0, 0.0, 1.0 / s.tz)[:, None, None, None, None]
    m0 = (jnp.arange(nm) == 0)[None, None, :, None, None, None]
    c = jnp.where(m0, (weight[:, :, 0] * zt * jl)[:, :, None], 0.0).reshape(-1)
    d = (s.density * s.charge)[:, None, None, None, None] * jl
    d = jnp.where(m0, d[:, :, None], 0.0).reshape(-1)
    point = jnp.arange(c.size) % nf  # the (k_y, k_x, z) index of each state entry
    half = d[:, None] * jnp.conj(k.T)[point[:, None], point[None, :]] * c[None, :]
    return jnp.diag(weight.reshape(-1)) + 0.5 * (half + jnp.conj(half.T))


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
