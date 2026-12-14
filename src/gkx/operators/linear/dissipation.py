"""Linear collisional, hypercollisional, and damping term contributions."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

import numpy as np

import jax
import jax.numpy as jnp

from gkx.operators.collision import CollisionContext, CollisionOperator
from gkx.terms.config import FieldState
from gkx.terms.config import TermConfig
from gkx.operators.linear.cache_model import (
    HermiteWindow,
    hermite_index_of,
    hermite_total_of,
)
from gkx.operators.linear.streaming import (
    _real_fft_nyquist_derivative,
    abs_z_linked_fft,
    abs_z_periodic,
    shift_axis,
)


@dataclass(frozen=True)
class _HypercollisionCoefficients:
    vth: jnp.ndarray
    nu_hyper: jnp.ndarray
    nu_hyper_l: jnp.ndarray
    nu_hyper_m: jnp.ndarray
    nu_hyper_m_const: jnp.ndarray
    nu_hyper_lm: jnp.ndarray
    hyper_ratio: jnp.ndarray
    ratio_l: jnp.ndarray
    ratio_m: jnp.ndarray
    ratio_lm: jnp.ndarray
    hypercollisions_const: jnp.ndarray
    hypercollisions_kz: jnp.ndarray


@dataclass(frozen=True)
class _HypercollisionMasks:
    mask_const: jnp.ndarray
    mask_kz: jnp.ndarray
    m_pow: jnp.ndarray
    m_norm_kz_factor: jnp.ndarray
    kpar_scale: jnp.ndarray


@dataclass(frozen=True)
class _HypercollisionLinkedRoute:
    kz: jnp.ndarray
    linked_indices: tuple[jnp.ndarray, ...] | None
    linked_kz: tuple[jnp.ndarray, ...] | None
    linked_inverse_permutation: jnp.ndarray | None
    linked_full_cover: bool
    linked_gather_map: jnp.ndarray | None
    linked_gather_mask: jnp.ndarray | None
    linked_use_gather: bool
    ny_full: int | None = None
    ntft_m0: jnp.ndarray | None = None


class CollisionInvariantRates(NamedTuple):
    """Long-wavelength collisional rates of the conserved fluid moments."""

    density: jnp.ndarray
    parallel_momentum: jnp.ndarray
    thermal_energy: jnp.ndarray


class MultispeciesCollisionRates(NamedTuple):
    """Physical rates used to gate a species-coupled collision model."""

    particle_density: jnp.ndarray
    total_parallel_momentum: jnp.ndarray
    total_thermal_energy: jnp.ndarray


def _is_static_zero(value: Any, dtype: jnp.dtype | None = None) -> bool:
    """Report whether ``value`` is a switch the host can already see is off.

    Ask the stored value, never a ``jnp`` copy of it. Inside a trace every
    ``jnp`` call stages out, so ``jnp.asarray(0.0)`` is a tracer even though
    the operand is a Python zero, and a check made after that round trip
    answers "not statically zero" for every term of every jitted run. That
    turned off every fast path this predicate exists to select -- the
    electrostatic RHS for an electrostatic ``TermConfig`` above all -- exactly
    where it pays. ``numpy`` answers from the buffer, so only a traced switch is unknowable. ``dtype`` reproduces the cast the round trip
    applied, keeping an amplitude that underflows to zero in the operator's
    own precision a static zero here too.
    """

    if isinstance(value, jax.core.Tracer):
        return False
    return bool(np.all(np.asarray(value, dtype=dtype) == 0.0))


def _zeros_like_result(x: jnp.ndarray, *values: jnp.ndarray) -> jnp.ndarray:
    return jnp.zeros_like(x, dtype=jnp.result_type(x, *values))


def terms_without_builtin_collisions(
    terms: TermConfig,
    operator: CollisionOperator | None,
) -> TermConfig:
    """Disable built-in collisions when a custom operator owns the term."""

    if operator is None or _is_static_zero(terms.collisions):
        return terms
    return replace(terms, collisions=0.0)


def custom_collision_contribution(
    state: jnp.ndarray,
    fields: FieldState,
    cache: Any,
    parameters: Any,
    terms: TermConfig,
    operator: CollisionOperator | None,
    *,
    force_electrostatic_fields: bool = False,
) -> jnp.ndarray | None:
    """Evaluate a custom operator with the post-field Hamiltonian response."""

    if operator is None or _is_static_zero(terms.collisions):
        return None
    if getattr(parameters, "_nu_ei", None) is not None:
        raise NotImplementedError("electron_ion cannot use a custom collision operator")
    # Deferred to keep this low-level term module importable before operator facades.
    from gkx.operators.linear.moments import build_H

    apar = (
        None
        if force_electrostatic_fields
        or fields.apar is None
        or _is_static_zero(terms.apar)
        else fields.apar
    )
    bpar = (
        None
        if force_electrostatic_fields
        or fields.bpar is None
        or _is_static_zero(terms.bpar)
        else fields.bpar
    )
    hamiltonian = build_H(
        state,
        cache.Jl,
        fields.phi,
        jnp.asarray(parameters.tz),
        apar=apar,
        vth=jnp.asarray(parameters.vth),
        bpar=bpar,
        JlB=cache.JlB,
    )
    context = CollisionContext(state, hamiltonian, fields, cache, parameters)
    contribution = jnp.asarray(operator.apply(context))
    if contribution.shape != state.shape:
        raise ValueError(
            "collision operator must return the same state shape "
            f"(expected {state.shape}, got {contribution.shape})"
        )
    real_dtype = jnp.real(jnp.empty((), dtype=state.dtype)).dtype
    return jnp.asarray(terms.collisions, dtype=real_dtype) * contribution


def _hermite_mode_drive(
    template: jnp.ndarray,
    mode: int,
    drive: jnp.ndarray,
    *,
    hermite_window: HermiteWindow | None = None,
) -> jnp.ndarray:
    """Embed a single-Hermite-mode drive into a full state-shaped array.

    ``mode`` is always a *global* moment index. On a Hermite-sharded slab the
    local rows carry the global indices in ``hermite_window``, so a shard that
    does not own ``mode`` contributes exactly zero instead of driving its own
    local row of that number.
    """

    mask = hermite_index_of(hermite_window, template.shape[2])[
        None, None, :, None, None, None
    ]
    return (mask == int(mode)).astype(template.dtype) * drive[:, :, None, ...]


def _species_collision_frequency(
    nu: jnp.ndarray,
    *,
    ns: int,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Return one collision frequency per species."""

    nu_arr = jnp.asarray(nu, dtype=dtype).reshape(-1)
    if nu_arr.size == 1:
        return jnp.broadcast_to(nu_arr, (ns,))
    if int(nu_arr.size) != int(ns):
        raise ValueError(f"nu must have length {ns} (got {nu_arr.size})")
    return nu_arr


def _collision_magnetic_shift(
    b: jnp.ndarray | None,
    *,
    H_ndim: int,
    ns: int,
    dtype: jnp.dtype,
) -> jnp.ndarray | None:
    if b is None:
        return None
    b_s = jnp.asarray(b, dtype=dtype)
    if H_ndim == 6:
        if b_s.ndim == 3:
            b_s = jnp.broadcast_to(b_s, (ns,) + b_s.shape)
        return b_s[:, None, None, ...]
    if b_s.ndim == 4:
        b_s = b_s[0]
    return b_s[None, None, ...]


def _laguerre_collision_base(
    H: jnp.ndarray,
    *,
    nu: jnp.ndarray,
    lb_lam: jnp.ndarray,
    b: jnp.ndarray | None,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    lb_arr = jnp.asarray(lb_lam, dtype=dtype)
    if lb_arr.ndim == 2 and H.ndim == 6:
        ns = int(H.shape[0])
        nu_s = _species_collision_frequency(nu, ns=ns, dtype=dtype)[
            :, None, None, None, None, None
        ]
        base = nu_s * lb_arr[None, :, :, None, None, None]
        b_shift = _collision_magnetic_shift(b, H_ndim=H.ndim, ns=ns, dtype=dtype)
        return base if b_shift is None else base + nu_s * b_shift
    if lb_arr.ndim == 2:
        nu0 = _species_collision_frequency(nu, ns=1, dtype=dtype)[0]
        base = nu0 * lb_arr[:, :, None, None, None]
        b_shift = _collision_magnetic_shift(b, H_ndim=H.ndim, ns=1, dtype=dtype)
        return base if b_shift is None else base + nu0 * b_shift
    if lb_arr.ndim == 6:
        ns = int(lb_arr.shape[0])
        base = (
            _species_collision_frequency(nu, ns=ns, dtype=dtype)[
                :, None, None, None, None, None
            ]
            * lb_arr
        )
        return base[0] if H.ndim == 5 else base
    return jnp.asarray(nu, dtype=dtype) * lb_arr


def _collision_base_operator(
    H: jnp.ndarray,
    *,
    nu: jnp.ndarray,
    collision_lam: jnp.ndarray | None,
    lb_lam: jnp.ndarray | None,
    b: jnp.ndarray | None,
    dtype: jnp.dtype,
) -> jnp.ndarray | None:
    if collision_lam is not None:
        collision_arr = jnp.asarray(collision_lam, dtype=dtype)
        if collision_arr.size != 0:
            return collision_arr
    if _is_static_zero(nu, dtype):
        return None
    if lb_lam is None:
        return jnp.zeros_like(H, dtype=dtype)
    return _laguerre_collision_base(H, nu=nu, lb_lam=lb_lam, b=b, dtype=dtype)


def _laguerre_temperature_coupling(
    H_m0: jnp.ndarray,
    G_m2: jnp.ndarray,
    Jl: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    Jl_m1 = shift_axis(Jl, -1, axis=1)
    Jl_p1 = shift_axis(Jl, 1, axis=1)
    coeff_t = jnp.arange(Jl.shape[1], dtype=jnp.real(H_m0).dtype)[
        None, :, None, None, None
    ]
    coeff_t = coeff_t * Jl_m1 + 2.0 * coeff_t * Jl + (coeff_t + 1.0) * Jl_p1
    if int(Jl.shape[1]) == 1:
        t_bar = jnp.sqrt(2.0) * jnp.sum(Jl * G_m2, axis=1)
    else:
        t_bar = (jnp.sqrt(2.0) / 3.0) * jnp.sum(Jl * G_m2, axis=1) + (
            2.0 / 3.0
        ) * jnp.sum(coeff_t * H_m0, axis=1)
    return coeff_t, t_bar


def _collision_moment_correction(
    H: jnp.ndarray,
    *,
    G: jnp.ndarray,
    Jl: jnp.ndarray,
    JlB: jnp.ndarray,
    b: jnp.ndarray,
    nu: jnp.ndarray,
    nu_ei: jnp.ndarray | None = None,
) -> jnp.ndarray:
    nu_s = nu[:, None, None, None, None]
    b_s = jnp.asarray(b, dtype=jnp.real(H).dtype)
    H_m0 = H[:, :, 0, ...]
    Nm = H.shape[2]
    H_m1 = H[:, :, 1, ...] if Nm > 1 else jnp.zeros_like(H_m0)
    G_m2 = G[:, :, 2, ...] if Nm > 2 else jnp.zeros_like(H_m0)

    coeff_t, t_bar = _laguerre_temperature_coupling(H_m0, G_m2, Jl)
    uperp_moment = jnp.sum(JlB * H_m0, axis=1)
    upar_bar = jnp.sum(Jl * H_m1, axis=1)

    corr = jnp.zeros_like(H)
    corr_m0 = (
        nu_s * b_s[:, None, ...] * JlB * uperp_moment[:, None, ...]
        + nu_s * 2.0 * coeff_t * t_bar[:, None, ...]
    )
    corr = corr + _hermite_mode_drive(corr, 0, corr_m0)
    if Nm > 1:
        corr = corr + _hermite_mode_drive(corr, 1, nu_s * Jl * upar_bar[:, None, ...])
    if Nm > 2:
        corr = corr + _hermite_mode_drive(
            corr, 2, nu_s * jnp.sqrt(2.0) * Jl * t_bar[:, None, ...]
        )
    if nu_ei is not None:
        # Retain analytic J_(Nl) in the separate e-i temperature contraction.
        tail = -0.5 * b_s * Jl[:, -1]
        coeff_ei = coeff_t.at[:, -1].add(tail)
        t_ei = t_bar + (2.0 / 3.0) * tail * H_m0[:, -1]
        rate = nu_ei[:, None, None, None, None]
        corr = corr + _hermite_mode_drive(
            corr, 0, 2.0 * rate * coeff_ei * t_ei[:, None]
        )
        corr = corr + _hermite_mode_drive(
            corr, 2, jnp.sqrt(2.0) * rate * Jl * t_ei[:, None]
        )
    return corr


def _mu_conserving(base, H, Jl, JlB, b, nu, x):
    """``base`` plus the momentum, energy and perpendicular-flow terms of the Dougherty operator.

    The Laguerre formulas with ``(l J_{l-1} + 2 l J_l + (l+1) J_{l+1})`` replaced by the
    node weight ``(x_j - 1) J_j`` (the Laguerre coefficients of ``(x - 1) J``): identical
    to :func:`_collision_moment_correction` under the Gauss-Laguerre map, dissipative at
    finite ``k_perp`` where projections onto the ``b = 0`` invariants are not.
    """

    nu_s = nu[:, None, None, None, None]
    coeff_t = (x - 1.0) * Jl
    h0, h1, h2 = H[:, :, 0], H[:, :, 1], H[:, :, 2]
    t_bar = (jnp.sqrt(2.0) / 3.0) * jnp.sum(Jl * h2, axis=1) + (2.0 / 3.0) * jnp.sum(
        coeff_t * h0, axis=1
    )
    b_s = jnp.asarray(b, dtype=jnp.real(H).dtype)[:, None]
    uperp = jnp.sum(JlB * h0, axis=1)
    upar = jnp.sum(Jl * h1, axis=1)
    out = base.at[:, :, 0].add(
        nu_s * b_s * JlB * uperp[:, None] + 2.0 * nu_s * coeff_t * t_bar[:, None]
    )
    out = out.at[:, :, 1].add(nu_s * Jl * upar[:, None])
    return out.at[:, :, 2].add(nu_s * jnp.sqrt(2.0) * Jl * t_bar[:, None])


def collisions_contribution(
    H: jnp.ndarray,
    *,
    G: jnp.ndarray | None = None,
    Jl: jnp.ndarray | None = None,
    JlB: jnp.ndarray | None = None,
    b: jnp.ndarray | None = None,
    nu: jnp.ndarray,
    collision_lam: jnp.ndarray | None = None,
    lb_lam: jnp.ndarray | None = None,
    weight: jnp.ndarray,
    mu_grid: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    nu_ei: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """``mu_grid = (rate, x)`` selects the nodal perpendicular operator and energy weights."""

    # The beta=0 model fixes ion flow to zero: e-i restores energy, not flow.
    if nu_ei is not None and (
        mu_grid is not None
        or (collision_lam is not None and collision_lam.size)
        or G is None
        or Jl is None
        or JlB is None
        or b is None
        or H.shape[1] < 2
        or H.shape[2] < 3
    ):
        raise NotImplementedError(
            "electron_ion requires the Laguerre Dougherty operator"
        )
    total_nu = nu if nu_ei is None else nu + nu_ei
    real_dtype = jnp.real(H).dtype
    if _is_static_zero(weight, real_dtype):
        return jnp.zeros_like(H)
    collision_base = _collision_base_operator(
        H,
        nu=total_nu,
        collision_lam=collision_lam,
        lb_lam=lb_lam,
        b=b,
        dtype=real_dtype,
    )
    if collision_base is None:
        return jnp.zeros_like(H)

    if mu_grid is not None:
        perp = jnp.einsum("jkz,skmyxz->sjmyxz", mu_grid[0], H)
        base = -(H * collision_base) - nu[:, None, None, None, None, None] * perp
        return weight * _mu_conserving(base, H, Jl, JlB, b, nu, mu_grid[1])
    base = -(H * collision_base) * weight
    if G is None or Jl is None or JlB is None or b is None:
        return base

    corr = _collision_moment_correction(H, G=G, Jl=Jl, JlB=JlB, b=b, nu=nu, nu_ei=nu_ei)
    return base + weight * corr


def _collision_contribution_or_zero(
    H: jnp.ndarray,
    *,
    G: jnp.ndarray,
    Jl: jnp.ndarray,
    JlB: jnp.ndarray,
    b: jnp.ndarray,
    nu: jnp.ndarray,
    collision_lam: jnp.ndarray,
    lb_lam: jnp.ndarray,
    weight: jnp.ndarray,
    mu_grid: tuple[jnp.ndarray, jnp.ndarray] | None = None,
    nu_ei: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Skip the collision operator when the configured operator is exactly zero."""

    real_dtype = jnp.real(G).dtype

    if _is_static_zero(weight, real_dtype):
        return jnp.zeros_like(H)

    collision_nu = nu if nu_ei is None else nu + nu_ei
    no_preexpanded_operator = collision_lam.size == 0
    if no_preexpanded_operator and _is_static_zero(collision_nu, real_dtype):
        return jnp.zeros_like(H)

    zero_nu_operator = jnp.logical_and(
        no_preexpanded_operator, jnp.all(collision_nu == 0.0)
    )
    skip = jnp.logical_or(jnp.all(weight == 0.0), zero_nu_operator)

    return jax.lax.cond(
        skip,
        lambda _: jnp.zeros_like(H),
        lambda _: collisions_contribution(
            H,
            G=G,
            Jl=Jl,
            JlB=JlB,
            b=b,
            nu=nu,
            nu_ei=nu_ei,
            collision_lam=collision_lam,
            lb_lam=lb_lam,
            weight=weight,
            mu_grid=mu_grid,
        ),
        operand=None,
    )


def collision_invariant_rates(contribution: jnp.ndarray) -> CollisionInvariantRates:
    """Return density, parallel-momentum, and thermal-energy collision rates.

    The Hermite--Laguerre state must have ``(ell, m)`` axes first, optionally
    preceded by species.  These are the discrete long-wavelength invariants;
    finite-Larmor-radius operators require their full gyroaveraged moments.
    """

    value = jnp.asarray(contribution)
    if value.ndim not in {5, 6}:
        raise ValueError("collision state must have five or six dimensions")
    state = value[None, ...] if value.ndim == 5 else value
    if state.shape[1] < 2 or state.shape[2] < 3:
        raise ValueError("collision invariant rates require Nl >= 2 and Nm >= 3")
    return CollisionInvariantRates(
        density=state[:, 0, 0, ...],
        parallel_momentum=state[:, 0, 1, ...],
        thermal_energy=(
            jnp.sqrt(jnp.asarray(2.0, dtype=jnp.real(state).dtype))
            * state[:, 0, 2, ...]
            + 2.0 * state[:, 1, 0, ...]
        ),
    )


def multispecies_collision_invariant_rates(
    contribution: jnp.ndarray,
    *,
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
) -> MultispeciesCollisionRates:
    """Return particle, total-momentum, and total-energy collision rates.

    The Hermite--Laguerre coefficients are normalized separately for each
    species.  Particle density therefore carries a factor ``n_s``, parallel
    momentum carries ``n_s sqrt(m_s T_s)``, and thermal energy carries
    ``n_s T_s``.  A multispecies collision model must conserve particle number
    for every species and the sums of the latter two rates.
    """

    rates = collision_invariant_rates(contribution)
    ns = int(rates.density.shape[0])
    real_dtype = jnp.real(rates.density).dtype

    density_s = _species_vector(density, "density", ns=ns, dtype=real_dtype)
    mass_s = _species_vector(mass, "mass", ns=ns, dtype=real_dtype)
    temperature_s = _species_vector(temperature, "temperature", ns=ns, dtype=real_dtype)
    spatial_axes = (None,) * (rates.density.ndim - 1)
    particle_weight = density_s[(slice(None),) + spatial_axes]
    momentum_weight = (density_s * jnp.sqrt(mass_s * temperature_s))[
        (slice(None),) + spatial_axes
    ]
    energy_weight = (density_s * temperature_s)[(slice(None),) + spatial_axes]
    return MultispeciesCollisionRates(
        particle_density=particle_weight * rates.density,
        total_parallel_momentum=jnp.sum(
            momentum_weight * rates.parallel_momentum, axis=0
        ),
        total_thermal_energy=jnp.sum(energy_weight * rates.thermal_energy, axis=0),
    )


def _species_vector(
    value: jnp.ndarray, name: str, *, ns: int, dtype: jnp.dtype
) -> jnp.ndarray:
    vector = jnp.asarray(value, dtype=dtype).reshape(-1)
    if int(vector.size) != ns:
        raise ValueError(f"{name} must have length {ns} (got {vector.size})")
    return vector


def collision_quadratic_rate(
    state: jnp.ndarray,
    contribution: jnp.ndarray,
    *,
    weights: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Return ``Re <state, C[state]>`` in the discrete moment norm.

    A dissipative collision model has a non-positive rate.  Optional
    broadcastable ``weights`` can supply species and spatial quadrature factors.
    """

    state_arr = jnp.asarray(state)
    contribution_arr = jnp.asarray(contribution)
    if state_arr.shape != contribution_arr.shape:
        raise ValueError("state and collision contribution must have the same shape")
    product = jnp.real(jnp.conj(state_arr) * contribution_arr)
    if weights is not None:
        product = product * jnp.asarray(weights, dtype=product.dtype)
    return jnp.sum(product)


def hermite_closure_coefficient(hermite_count: int) -> float:
    r"""Return ``R_{M+1}`` for the reflectionless Hermite closure.

    Closing the hierarchy with ``g_{M+1} = 0`` makes the truncation a
    reflecting wall: the free-energy pulse that streams up in ``m`` bounces
    back and returns as recurrence. The outgoing (absorbing) condition is

    .. math:: g_{M+1} = -i\,\mathrm{sgn}(k_\parallel)\,R_{M+1}\,g_M,
       \qquad R_{M+1}=\frac{M}{\sqrt{2(M+1)}}\frac{\Gamma(M/2)}{\Gamma((M+1)/2)}

    which adds ``-R sqrt(M+1) v_th |k_par| G_M`` to the last moment. Since
    ``R > 0`` that is a strictly positive-definite sink -- it can only remove
    free energy. ``R -> 1 - 1/(4M)``, so the absorption becomes exact as the
    resolution grows, and ``R_3 = 0.921318`` reproduces the Hammett-Perkins
    three-pole coefficient exactly, the ``M = 2`` member of the same family.

    Reference: Kanekar, Schekochihin, Dorland & Loureiro, *J. Plasma Phys.*
    81, 305810104 (2015), equation (4.36).
    """

    order = int(hermite_count) - 1
    if order < 1:
        return 0.0
    # Gamma ratio through lgamma: math.gamma overflows from M = 344.
    ratio = math.exp(math.lgamma(order / 2.0) - math.lgamma((order + 1.0) / 2.0))
    return float(order / math.sqrt(2.0 * (order + 1.0)) * ratio)


def hermite_closure_profile(
    local_count: int, hermite_window: HermiteWindow | None = None
) -> jnp.ndarray:
    """Return ``R_{M+1} sqrt(M+1)`` on the last global Hermite moment, else 0.

    Shape ``(local_count, 1, 1, 1)``, aligned with the ``(m, ky, kx, z)`` axes.
    """

    total = hermite_total_of(hermite_window, local_count)
    scale = hermite_closure_coefficient(total) * math.sqrt(float(total))
    last = hermite_index_of(hermite_window, local_count) == total - 1
    return jnp.where(last, scale, 0.0)[:, None, None, None]


def _hypercollision_operator_is_static_zero(
    *,
    weight: jnp.ndarray,
    nu_hyper: jnp.ndarray,
    nu_hyper_l: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    nu_hyper_lm: jnp.ndarray,
    hypercollisions_const: jnp.ndarray,
    hypercollisions_kz: jnp.ndarray,
    dtype: jnp.dtype,
    nu_hyper_m_const: jnp.ndarray | None = None,
    closure: jnp.ndarray | float = 0.0,
) -> bool:
    const_nu_m = nu_hyper_m if nu_hyper_m_const is None else nu_hyper_m_const
    const_branch_zero = (
        _is_static_zero(weight * hypercollisions_const * nu_hyper_l, dtype)
        and _is_static_zero(weight * hypercollisions_const * const_nu_m, dtype)
        and _is_static_zero(weight * hypercollisions_const * nu_hyper_lm, dtype)
    )
    isotropic_branch_zero = _is_static_zero(weight * nu_hyper, dtype)
    kz_branch_zero = _is_static_zero(
        weight * hypercollisions_kz * nu_hyper_m, dtype
    ) and _is_static_zero(closure)
    return const_branch_zero and isotropic_branch_zero and kz_branch_zero


def _constant_hypercollision_contribution(
    G: jnp.ndarray,
    *,
    vth: jnp.ndarray,
    nu_hyper: jnp.ndarray,
    nu_hyper_l: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    nu_hyper_lm: jnp.ndarray,
    hyper_ratio: jnp.ndarray,
    ratio_l: jnp.ndarray,
    ratio_m: jnp.ndarray,
    ratio_lm: jnp.ndarray,
    mask_const: jnp.ndarray,
    hypercollisions_const: jnp.ndarray,
    weight: jnp.ndarray,
    hermite_window: HermiteWindow | None = None,
    nu_hyper_m_const: jnp.ndarray | None = None,
) -> jnp.ndarray:
    l_norm = jnp.asarray(max(G.shape[1], 1), dtype=ratio_l.dtype)
    m_norm = jnp.asarray(
        max(hermite_total_of(hermite_window, G.shape[2]), 1), dtype=ratio_m.dtype
    )
    scaled_nu_l = l_norm * nu_hyper_l
    scaled_nu_m = m_norm * (
        nu_hyper_m if nu_hyper_m_const is None else nu_hyper_m_const
    )
    vth_s = vth[:, None, None, None, None, None]
    const_term = -(
        vth_s * (scaled_nu_l * ratio_l + scaled_nu_m * ratio_m) + nu_hyper_lm * ratio_lm
    )
    dG = weight * hypercollisions_const * jnp.where(mask_const, const_term, 0.0) * G
    return dG - weight * nu_hyper * hyper_ratio * G


def _hypercollision_kz_source(
    G: jnp.ndarray,
    *,
    weight: jnp.ndarray,
    hypercollisions_kz: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    m_norm_kz_factor: jnp.ndarray,
    vth: jnp.ndarray,
    kpar_scale: jnp.ndarray,
    mask_kz: jnp.ndarray,
    m_pow: jnp.ndarray,
    closure: jnp.ndarray | None = None,
    hermite_window: HermiteWindow | None = None,
    ny_full: int | None = None,
) -> jnp.ndarray:
    """Return the pre-``|k_z|`` source used by hypercollisional damping.

    ``closure`` (per species, 1 = reflectionless) swaps the species' band of
    ``|k_z|`` hypercollisions for the single sink of
    :func:`hermite_closure_profile` on the last moment.

    With ``ny_full``, the z-Nyquist wave of the real rows (``ky = 0``) is damped on
    every moment but those :func:`nyquist_sink_spared` leaves alone (the current),
    at the top moment's rate: its parallel derivative is zero, so
    streaming never carries it to the damped moments, and turbulence otherwise piles
    free energy into it (docs/operators.rst, Hypercollisions). Like the band, this
    gives way to the closure's sink in proportion to ``closure``.
    """

    vth_s = vth[:, None, None, None, None, None]
    kz_weight = jnp.asarray(weight) * jnp.asarray(hypercollisions_kz)
    nu_hyp_m = nu_hyper_m * m_norm_kz_factor * 2.3 * vth_s * jnp.abs(kpar_scale)
    rate = kz_weight * jnp.where(mask_kz, -nu_hyp_m * m_pow, 0.0)
    top = rate + kz_weight * nu_hyp_m  # what the Nyquist wave's rate lacks
    if closure is not None:
        c = closure[:, None, None, None, None, None]
        profile = hermite_closure_profile(G.shape[-4], hermite_window)
        sink = jnp.asarray(weight) * jnp.abs(kpar_scale) * vth_s * profile
        rate, top = (1.0 - c) * rate - c * sink, (1.0 - c) * top
    if ny_full is None:
        return rate * G
    nyquist = (G - _real_fft_nyquist_derivative(G, ny_full)).at[..., 1:, :, :].set(0.0)
    spared = nyquist_sink_spared(hermite_window, G.shape[-4])
    top = jnp.where(spared[:, None, None, None], 0.0, top)
    return rate * G - top * nyquist  # ky = 0 only: Ny/2 is a reported ky > 0 row


def nyquist_sink_spared(
    hermite_window: HermiteWindow | None, local_count: int
) -> jnp.ndarray:
    """Return which rows of a Hermite slab the real-row z-Nyquist sink leaves alone.

    The current, global ``m = 1`` on every Laguerre moment: a sink there drives the
    ``k_y = 0`` electron omega_H wave unstable at a rate proportional to the sink
    (docs/operators.rst, Hypercollisions). Every consumer of the sink (explicit and
    Hermite-sharded right-hand sides, the implicit line inverse) takes the mask from
    here, on the global Hermite index.
    """

    return hermite_index_of(hermite_window, local_count) == 1


def warn_unsunk_nyquist(params: Any, terms: TermConfig, nz: int) -> None:
    """Warn when a collisionless species' real-row z-Nyquist wave has no sink.

    The sink is part of the ``|k_z|`` hypercollisions (:func:`_hypercollision_kz_source`).
    """
    try:
        nu = np.atleast_1d(np.asarray(params.nu, dtype=float)) * float(terms.collisions)
        closure = np.broadcast_to(np.asarray(params.closure, dtype=float), nu.shape)
        kz = (
            float(terms.hypercollisions) * params.hypercollisions_kz * params.nu_hyper_m
        )
    except AttributeError:  # partial parameter stand-ins
        return
    if nz % 2 == 0 and np.any((nu == 0.0) & ((float(kz) == 0.0) | (closure == 1.0))):
        warnings.warn(
            "A collisionless species has no |k_z| hypercollisions (hypercollisions "
            "off, hypercollisions_kz = 0, nu_hyper_m = 0 or the reflectionless "
            "closure), so nothing damps the z-Nyquist wave of the k_y = 0 row and a "
            "long nonlinear run can lose its flux to it; turn the |k_z| "
            "hypercollisions on or use an odd Nz.",
            stacklevel=2,
        )


def _apply_parallel_hypercollision(
    kz_source: jnp.ndarray,
    *,
    kz: jnp.ndarray,
    linked_indices: tuple[jnp.ndarray, ...] | None,
    linked_kz: tuple[jnp.ndarray, ...] | None,
    linked_inverse_permutation: jnp.ndarray | None,
    linked_full_cover: bool,
    linked_gather_map: jnp.ndarray | None,
    linked_gather_mask: jnp.ndarray | None,
    linked_use_gather: bool,
    ny_full: int | None = None,
    ntft_m0: jnp.ndarray | None = None,
) -> jnp.ndarray:
    if linked_indices and linked_kz:
        return abs_z_linked_fft(
            kz_source,
            linked_indices=linked_indices,
            linked_kz=linked_kz,
            linked_inverse_permutation=linked_inverse_permutation,
            linked_full_cover=linked_full_cover,
            linked_gather_map=linked_gather_map,
            linked_gather_mask=linked_gather_mask,
            linked_use_gather=linked_use_gather,
            ny_full=ny_full,
            ntft_m0=ntft_m0,
        )
    return abs_z_periodic(kz_source, kz=kz)


def _inactive_hypercollision_result(
    G: jnp.ndarray,
    *,
    weight: jnp.ndarray,
    nu_hyper: jnp.ndarray,
    nu_hyper_l: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    nu_hyper_lm: jnp.ndarray,
    hypercollisions_const: jnp.ndarray,
    hypercollisions_kz: jnp.ndarray,
    dtype: jnp.dtype,
    nu_hyper_m_const: jnp.ndarray | None = None,
    closure: jnp.ndarray | float = 0.0,
) -> jnp.ndarray | None:
    """Return a zero result when all hypercollision branches are statically off."""

    if _is_static_zero(weight, dtype) or _hypercollision_operator_is_static_zero(
        weight=weight,
        nu_hyper=nu_hyper,
        nu_hyper_l=nu_hyper_l,
        nu_hyper_m=nu_hyper_m,
        nu_hyper_lm=nu_hyper_lm,
        hypercollisions_const=hypercollisions_const,
        hypercollisions_kz=hypercollisions_kz,
        dtype=dtype,
        nu_hyper_m_const=nu_hyper_m_const,
        closure=closure,
    ):
        return _zeros_like_result(
            G,
            weight,
            nu_hyper,
            nu_hyper_l,
            nu_hyper_m,
            nu_hyper_lm,
            hypercollisions_const,
            hypercollisions_kz,
            *(() if nu_hyper_m_const is None else (nu_hyper_m_const,)),
        )
    return None


def _parallel_hypercollision_contribution(
    G: jnp.ndarray,
    *,
    weight: jnp.ndarray,
    hypercollisions_kz: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    m_norm_kz_factor: jnp.ndarray,
    vth: jnp.ndarray,
    kpar_scale: jnp.ndarray,
    mask_kz: jnp.ndarray,
    m_pow: jnp.ndarray,
    kz: jnp.ndarray,
    linked_indices: tuple[jnp.ndarray, ...] | None,
    linked_kz: tuple[jnp.ndarray, ...] | None,
    linked_inverse_permutation: jnp.ndarray | None,
    linked_full_cover: bool,
    linked_gather_map: jnp.ndarray | None,
    linked_gather_mask: jnp.ndarray | None,
    linked_use_gather: bool,
    ny_full: int | None = None,
    ntft_m0: jnp.ndarray | None = None,
    closure: jnp.ndarray | None = None,
    hermite_window: HermiteWindow | None = None,
) -> jnp.ndarray:
    """Compute the ``|k_z|`` hypercollision branch, including linked tubes."""

    kz_source = _hypercollision_kz_source(
        G,
        weight=weight,
        hypercollisions_kz=hypercollisions_kz,
        nu_hyper_m=nu_hyper_m,
        m_norm_kz_factor=m_norm_kz_factor,
        vth=vth,
        kpar_scale=kpar_scale,
        mask_kz=mask_kz,
        m_pow=m_pow,
        closure=closure,
        hermite_window=hermite_window,
        ny_full=ny_full,
    )
    return _apply_parallel_hypercollision(
        kz_source,
        kz=kz,
        linked_indices=linked_indices,
        linked_kz=linked_kz,
        linked_inverse_permutation=linked_inverse_permutation,
        linked_full_cover=linked_full_cover,
        linked_gather_map=linked_gather_map,
        linked_gather_mask=linked_gather_mask,
        linked_use_gather=linked_use_gather,
        ny_full=ny_full,
        ntft_m0=ntft_m0,
    )


def hypercollisions_contribution(
    G: jnp.ndarray,
    *,
    vth: jnp.ndarray,
    nu_hyper: jnp.ndarray,
    nu_hyper_l: jnp.ndarray,
    nu_hyper_m: jnp.ndarray,
    nu_hyper_lm: jnp.ndarray,
    hyper_ratio: jnp.ndarray,
    ratio_l: jnp.ndarray,
    ratio_m: jnp.ndarray,
    ratio_lm: jnp.ndarray,
    mask_const: jnp.ndarray,
    mask_kz: jnp.ndarray,
    m_pow: jnp.ndarray,
    m_norm_kz_factor: jnp.ndarray,
    kz: jnp.ndarray,
    kpar_scale: jnp.ndarray,
    hypercollisions_const: jnp.ndarray,
    hypercollisions_kz: jnp.ndarray,
    weight: jnp.ndarray,
    nu_hyper_m_const: jnp.ndarray | None = None,
    linked_indices: tuple[jnp.ndarray, ...] | None = None,
    linked_kz: tuple[jnp.ndarray, ...] | None = None,
    linked_inverse_permutation: jnp.ndarray | None = None,
    linked_full_cover: bool = False,
    linked_gather_map: jnp.ndarray | None = None,
    linked_gather_mask: jnp.ndarray | None = None,
    linked_use_gather: bool = False,
    ny_full: int | None = None,
    ntft_m0: jnp.ndarray | None = None,
    hermite_window: HermiteWindow | None = None,
    closure: jnp.ndarray | None = None,
) -> jnp.ndarray:
    coeffs = _HypercollisionCoefficients(
        vth=vth,
        nu_hyper=nu_hyper,
        nu_hyper_l=nu_hyper_l,
        nu_hyper_m=nu_hyper_m,
        nu_hyper_m_const=(nu_hyper_m if nu_hyper_m_const is None else nu_hyper_m_const),
        nu_hyper_lm=nu_hyper_lm,
        hyper_ratio=hyper_ratio,
        ratio_l=ratio_l,
        ratio_m=ratio_m,
        ratio_lm=ratio_lm,
        hypercollisions_const=hypercollisions_const,
        hypercollisions_kz=hypercollisions_kz,
    )
    masks = _HypercollisionMasks(
        mask_const, mask_kz, m_pow, m_norm_kz_factor, kpar_scale
    )
    route = _HypercollisionLinkedRoute(
        kz=kz,
        linked_indices=linked_indices,
        linked_kz=linked_kz,
        linked_inverse_permutation=linked_inverse_permutation,
        linked_full_cover=linked_full_cover,
        linked_gather_map=linked_gather_map,
        linked_gather_mask=linked_gather_mask,
        linked_use_gather=linked_use_gather,
        ny_full=ny_full,
        ntft_m0=ntft_m0,
    )
    real_dtype = jnp.real(G).dtype
    inactive_result = _inactive_hypercollision_result(
        G,
        weight=weight,
        nu_hyper=coeffs.nu_hyper,
        nu_hyper_l=coeffs.nu_hyper_l,
        nu_hyper_m=coeffs.nu_hyper_m,
        nu_hyper_lm=coeffs.nu_hyper_lm,
        hypercollisions_const=coeffs.hypercollisions_const,
        hypercollisions_kz=coeffs.hypercollisions_kz,
        dtype=real_dtype,
        nu_hyper_m_const=coeffs.nu_hyper_m_const,
        closure=0.0 if closure is None else closure,
    )
    if inactive_result is not None:
        return inactive_result

    dG = _constant_hypercollision_contribution(
        G,
        vth=coeffs.vth,
        nu_hyper=coeffs.nu_hyper,
        nu_hyper_l=coeffs.nu_hyper_l,
        nu_hyper_m=coeffs.nu_hyper_m,
        nu_hyper_lm=coeffs.nu_hyper_lm,
        hyper_ratio=coeffs.hyper_ratio,
        ratio_l=coeffs.ratio_l,
        ratio_m=coeffs.ratio_m,
        ratio_lm=coeffs.ratio_lm,
        mask_const=masks.mask_const,
        hypercollisions_const=coeffs.hypercollisions_const,
        weight=weight,
        hermite_window=hermite_window,
        nu_hyper_m_const=coeffs.nu_hyper_m_const,
    )
    if _is_static_zero(weight * coeffs.hypercollisions_kz, real_dtype) and (
        closure is None or _is_static_zero(closure)
    ):
        return dG
    return dG + _parallel_hypercollision_contribution(
        G,
        weight=weight,
        hypercollisions_kz=coeffs.hypercollisions_kz,
        nu_hyper_m=coeffs.nu_hyper_m,
        m_norm_kz_factor=masks.m_norm_kz_factor,
        vth=coeffs.vth,
        kpar_scale=masks.kpar_scale,
        mask_kz=masks.mask_kz,
        m_pow=masks.m_pow,
        kz=route.kz,
        linked_indices=route.linked_indices,
        linked_kz=route.linked_kz,
        linked_inverse_permutation=route.linked_inverse_permutation,
        linked_full_cover=route.linked_full_cover,
        linked_gather_map=route.linked_gather_map,
        linked_gather_mask=route.linked_gather_mask,
        linked_use_gather=route.linked_use_gather,
        ny_full=route.ny_full,
        ntft_m0=route.ntft_m0,
        closure=closure,
        hermite_window=hermite_window,
    )


def hyperdiffusion_contribution(
    G: jnp.ndarray,
    *,
    kx: jnp.ndarray,
    ky: jnp.ndarray,
    dealias_mask: jnp.ndarray,
    D_hyper: jnp.ndarray,
    p_hyper_kperp: jnp.ndarray,
    weight: jnp.ndarray,
    ny_full: int | None = None,
    ky_cut: jnp.ndarray | None = None,
    nx_full: int | None = None,
) -> jnp.ndarray:
    """Hyperdiffusion in k_perp following Laguerre-Hermite conventions.

    ``ny_full`` is the length of the two-sided ``ky`` axis, which is what the
    normalizing cutoff ``kperp2_max`` is a property of: the largest dealiased
    row is at index ``(Ny - 1) // 3`` in both layouts, and deriving it from the
    stored row count would halve the cutoff on a half-spectrum grid and inflate
    ``Dfac`` by ``4 ** p_hyper_kperp`` with no shape error to show for it.
    A row selection does not contain that row at all, so it passes the
    parent's ``|ky|`` there as ``ky_cut``; normalizing by the selected row's
    own ``ky`` would hand every scanned mode the full ``D_hyper``. ``nx_full``
    does the same for ``kx`` on the kept 2/3 block, whose column ``(Nx - 1) // 3``
    is the parent's.
    """

    real_dtype = jnp.real(G).dtype
    if _is_static_zero(weight, real_dtype) or _is_static_zero(D_hyper, real_dtype):
        return _zeros_like_result(G, weight, D_hyper)

    kx2 = kx * kx
    ky2 = ky * ky
    if kx2.ndim == 1:
        kperp2 = ky2[:, None] + kx2[None, :]
    elif kx2.ndim == 2 and tuple(kx2.shape) == (ky.size, dealias_mask.shape[1]):
        kperp2 = ky2[:, None] + kx2
    else:
        raise ValueError("kx must have shape (kx,) or (ky, kx)")

    nx = int(dealias_mask.shape[1])
    ny = int(ky.size)
    kx_idx = max(((nx if nx_full is None else int(nx_full)) - 1) // 3, 0)
    ky_idx = min(max(((ny if ny_full is None else int(ny_full)) - 1) // 3, 0), ny - 1)
    kx2_max = kx2[kx_idx] if kx2.ndim == 1 else kx2[ky_idx, kx_idx]
    ky2_max = ky2[ky_idx] if ky_cut is None else ky_cut * ky_cut
    kperp2_max = kx2_max + ky2_max
    kperp2_max = jnp.where(kperp2_max > 0.0, kperp2_max, 1.0)

    Dfac = D_hyper * (kperp2 / kperp2_max) ** p_hyper_kperp
    mask = dealias_mask.astype(Dfac.dtype)
    Dfac = Dfac * mask
    return -weight * Dfac[None, None, :, :, None] * G


def end_damping_contribution(
    G: jnp.ndarray,
    *,
    ky: jnp.ndarray,
    damp_profile: jnp.ndarray,
    linked_damp_profile: jnp.ndarray | None,
    damp_amp: jnp.ndarray,
    weight: jnp.ndarray,
) -> jnp.ndarray:
    """``-nu_end d(z) g`` in the end layers of every non-zonal chain.

    The layer damps ``g``, not ``h``: damping ``h = g + (Z/T) J0 phi F_M + ...``
    feeds back through the field solve and multiplies the rate by
    ``(sum_s Z^2 n/T + tau_e)/(sum_s Z^2 n/T (1 - Gamma_0) + tau_e)``, about
    ``2/b_i`` with kinetic electrons (docs/numerics.rst, end damping).
    """
    real_dtype = jnp.real(G).dtype
    if _is_static_zero(weight, real_dtype) or _is_static_zero(damp_amp, real_dtype):
        return _zeros_like_result(G, weight, damp_amp)

    if linked_damp_profile is not None and getattr(linked_damp_profile, "size", 0) != 0:
        damp = weight * damp_amp * linked_damp_profile[None, None, None, ...]
        return -(damp * G)
    damp = weight * damp_amp * damp_profile[None, None, None, None, None, :]
    # ``ky > 0`` is the non-zonal set in both layouts, and the rule is written
    # on the representatives: the zonal row carries no end damping, every other
    # physical mode does. On the two-sided axis that leaves the stored ``ky < 0``
    # rows undamped, which is invisible in every shipped route because they are
    # the conjugates of the damped ones and are rewritten from them; on a
    # half-spectrum state there are no such rows and the mask selects exactly
    # the non-zonal modes.
    ky_mask = (ky > 0.0).astype(damp.dtype)[None, None, None, :, None, None]
    return -(ky_mask * damp * G)


__all__ = [
    "CollisionInvariantRates",
    "collision_invariant_rates",
    "collision_quadratic_rate",
    "collisions_contribution",
    "end_damping_contribution",
    "hypercollisions_contribution",
    "hyperdiffusion_contribution",
]
