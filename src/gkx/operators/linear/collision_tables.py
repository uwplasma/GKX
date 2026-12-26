"""Tabulated collision matrices and differentiable wavelength interpolation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.collisions import (
    EqualSpeciesFiniteWavelengthSugamaOperator as EqualSpeciesFiniteWavelengthSugamaOperator,
    FiniteWavelengthCoulombOperator as FiniteWavelengthCoulombOperator,
    TabulatedMultispeciesCollisionOperator as TabulatedMultispeciesCollisionOperator,
    _chandrasekhar_safe,
    _positive,
    build_finite_wavelength_coulomb_operator as build_finite_wavelength_coulomb_operator,
    collision_operator_from_config as collision_operator_from_config,
    interpolate_collision_moment_matrix as interpolate_collision_moment_matrix,
)
from gkx.operators.linear.params import BLOCK_COLLISION_MODELS


# ---- Gyrokinetic (finite-k_perp) Coulomb operator ----
#
# Velocities of species s are in units of v_s = sqrt(2 T_s/m_s) and
# B_s = k_perp v_s / Omega_s = sign(Z_s) sqrt(2 b_s). The gyroaveraged linearized
# Landau operator of the ordered pair (a, b) acts on the nonadiabatic responses:
#     test   T_ij = < e^{-i q_a.v} psi_i, C_ab[F_a e^{i q_a.v} psi_j, F_b] >,
#     field  F_ij = < e^{-i q_a.v} psi_i, C_ab[F_a, F_b e^{i q_b.v'} psi_j] >.
# The adiabatic parts of the two species add -(Z_a/T_a + Z_b/T_b) e phi C_ab[F_a, F_b].
# It is zero for T_a = T_b and is neglected otherwise, together with the
# equilibrium heat exchange C_ab[F_a, F_b] it comes from (docs/operators.rst).
#
# Test part. Conjugating the divergence form of the test-particle operator by
# e^{-i q.x} adds terms linear in q, which vanish under the gyroangle average,
# and one quadratic term, so exactly
#     C_T(b) = C_T(0) + b K,  K_ij = -<psi_i psi_j [D_perp (1 + xi^2) + D_par (1 - xi^2)]>
# with D_par = G(x)/x and D_perp = [erf(x) - G(x)]/(2x).
#
# Field part. The Landau tensor is the Hessian of |g|, g = v - v', and
#     |g| = pi^(-1/2) int_0^inf dt t^-2 [1 - exp(-t^2 g^2)],
# so two integrations by parts leave int dt t^-2 < D_i exp(-t^2 g^2) R_j > with D_i
# and R_j the velocity divergences of the two flux factors. For fixed t the
# integrand is a Gaussian in (v, v') times plane waves, and it factorizes over the
# Cartesian components because L_l(x^2 + y^2) is a finite sum of H_2k(x) H_2(l-k)(y).
# Every one-dimensional overlap is a finite two-term recurrence. On the physical
# ray b_b/b_a = (rho_b/rho_a)^2 the result is, with sinh(s) proportional to t,
#     F(b_a) = sum_s sum_j W_j(s) (eps b_a)^j e^{-eps b_a} / j!,  j <= 2 Nl,
# exact in velocity space, with one integral over s. For Z_a/m_a = Z_b/m_b it has a
# layer at s = ln(b)/2 + O(1): a change of b only shifts it, so one trapezoidal
# rule, which converges exponentially, serves every b up to its last point.
# The host builds W_j and eps(s) once; the b dependence is JAX.

#: Points and step of the trapezoidal rule in s: round-off up to _FIELD_TESTED_B.
_FIELD_NODES, _FIELD_STEP = 160, 0.12
_FIELD_TESTED_B = 1.0e9
_FIELD_BATCH = 1024  # spatial points evaluated together


#: Deprecated, and no longer used: the bound B = sqrt(2 b) of the former expansion.
FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT = 8.0


def finite_wavelength_coulomb_degree(nl: int, nm: int, bessel_argument: float) -> int:
    """Deprecated: the degree the former field-part expansion needed up to ``B``."""

    warnings.warn(
        "finite_wavelength_coulomb_degree is deprecated: the field part no longer "
        "uses an expansion",
        DeprecationWarning,
        stacklevel=2,
    )
    if not 0.0 <= bessel_argument <= FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT:
        raise ValueError(
            "the former expansion resolved sqrt(2 b) up to "
            f"{FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT}, got {bessel_argument:.3g}"
        )
    return (nm - 1) + 2 * (nl - 1) + 8 + int(np.ceil(8.0 * bessel_argument))


def _moment_sign(nl: int, nm: int) -> np.ndarray:
    return np.tile((-1.0) ** np.arange(nl), nm)


@lru_cache(maxsize=32)
def finite_wavelength_test_kernel(
    nl: int, nm: int, mass_ratio: float = 1.0, temperature_ratio: float = 1.0
) -> np.ndarray:
    """Return ``K_ab``, the exact ``b_a``-coefficient of the gyrokinetic test part."""

    from scipy.special import roots_legendre

    degree = (nm - 1) + 2 * (nl - 1)
    s = float(np.sqrt(mass_ratio / temperature_ratio))
    x, wx = _composite_gauss(np.sqrt(4.0 * degree + 120.0), 1.0, min(1.0, s))
    xi, wxi = roots_legendre(degree + 4)
    radius, cosine = np.meshgrid(x, xi, indexing="ij")
    par, perp = radius * cosine, radius**2 * (1.0 - cosine**2)
    g_val, eg_val = _chandrasekhar_safe(radius / s)
    kernel = (eg_val / (2.0 * radius)) * (1 + cosine**2) + (g_val / radius) * (
        1 - cosine**2
    )
    hermite = _hermite_values(par, nm) * np.exp(-0.5 * par**2)
    laguerre = _laguerre_values(perp, nl, damped=True)
    basis = (hermite[:, None] * laguerre[None, :]).reshape(nl * nm, -1) * _moment_sign(
        nl, nm
    )[:, None]
    weight = 2 * np.pi**-0.5 * (wx[:, None] * x[:, None] ** 2 * wxi[None, :] * kernel)
    return -(basis * weight.ravel()) @ basis.T


def _hermite_overlaps(
    shape: tuple[int, int, int],
    ratio: float,
    weight: np.ndarray,
    slope_a: np.ndarray,
    slope_b: np.ndarray,
) -> np.ndarray:
    """Overlaps ``c[t, m, n, q]`` of two Hermite functions under ``exp(-t^2 (v - r y)^2)``.

    ``q`` is the power of ``sqrt(eps b_a)`` brought in by the plane waves. The factor
    ``(-i)^m i^n exp(-eps b_a)`` is left out, which makes every term real.
    """

    count_a, count_b, powers = shape
    c = np.zeros((weight.size, count_a, count_b, powers))
    c[:, 0, 0, 0] = 1.0
    two_w = 2.0 * weight[:, None, None]
    down = np.sqrt(0.5 * np.arange(max(count_a, count_b)))[:, None]
    for n in range(1, count_b):
        c[:, 0, n, 1:] = slope_b[:, None] * c[:, 0, n - 1, :-1]
        if n > 1:
            c[:, 0, n] += two_w[:, 0] * ratio**2 * down[n - 1] * c[:, 0, n - 2]
        c[:, 0, n] /= np.sqrt(2.0 * n)
    for m in range(1, count_a):
        c[:, m, :, 1:] = slope_a[:, None, None] * c[:, m - 1, :, :-1]
        c[:, m, 1:] += two_w * ratio * down[1:count_b] * c[:, m - 1, :-1]
        if m > 1:
            c[:, m] += two_w * down[m - 1] * c[:, m - 2]
        c[:, m] /= np.sqrt(2.0 * m)
    return c


@lru_cache(maxsize=32)
def _pair_field_factors(
    nl: int, nm: int, mass_ratio: float, temperature_ratio: float, bessel_ratio: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Host factors ``(eps, par, perp)`` of the field part of one ordered pair.

    ``bessel_ratio`` is ``B_b / B_a``, negative for charges of opposite sign.
    ``par`` is ``(4, t, p, p')`` and ``perp`` is ``(4, t, l, l', j)``.
    """

    from scipy.special import factorial

    tau, r = temperature_ratio, float(np.sqrt(mass_ratio / temperature_ratio))
    s2, drag = 1.0 + r * r, 1.0 - 1.0 / tau
    s = _FIELD_STEP * (np.arange(_FIELD_NODES) + 0.5)  # the integrand is even in s
    sine2, cosine2 = np.cosh(s) ** -2.0, np.tanh(s) ** 2
    qa, qb = np.sqrt(2.0), np.sqrt(2.0) * bessel_ratio  # B / sqrt(b_a)
    skew, total = r * qa - qb, qa + r * qb
    eps = (skew**2 + total**2 * sine2) / (4.0 * s2)
    w, zero = cosine2 / s2, np.zeros_like(s)
    powers = 4 * nl + 3
    # Powers are those of sqrt(eps b_a): 1 / eps^(2 Nl) alone would overflow.
    root = np.sqrt(eps)
    slopes = (
        (r * skew + total * sine2) / (s2 * root),
        (r * total * sine2 - skew) / (s2 * root),
    )
    qa, qb = (q / root[:, None, None, None] for q in (qa, qb))
    y = _hermite_overlaps((2 * nl, 2 * nl + 1, powers), r, w, *slopes)
    flat = _hermite_overlaps(
        (max(2 * nl, nm), max(2 * nl + 1, nm + 2), 1), r, w, zero, zero
    )[..., 0]

    even = 2 * np.arange(nl)
    up, down = np.sqrt((even + 1) / 2), np.sqrt(even / 2)
    up2 = -2.0 * drag * np.sqrt((even + 1.0) * (even + 2.0))

    def raised(values: np.ndarray, power: int) -> np.ndarray:
        out = np.zeros_like(values)
        out[..., power:] = values[..., :-power]
        return out

    def left(c: np.ndarray) -> np.ndarray:
        """Divergence on the test side, y component, for even first index."""

        out = -(qa**2) * raised(c[:, even], 2)
        out += 2 * qa * raised(up[:, None, None] * c[:, even + 1], 1)
        out[:, 1:] += 2 * qa * raised(down[1:, None, None] * c[:, even[1:] - 1], 1)
        return out

    def right(c: np.ndarray) -> np.ndarray:
        """Divergence on the field side, y component, for even second index."""

        out = -(qb**2) * raised(c[:, :, even], 2) + up2[:, None] * c[:, :, even + 2]
        out += 2 * qb * (1 + drag) * raised(up[:, None] * c[:, :, even + 1], 1)
        out[:, :, 1:] += (
            2 * qb * (1 - drag) * raised(down[1:, None] * c[:, :, even[1:] - 1], 1)
        )
        return out

    # psi_l = sum_k mix[l, k] h_2k(x) h_2(l-k)(y), an orthogonal expansion.
    fact = factorial(np.arange(2 * nl + 1))
    mix = np.zeros((nl, nl))
    for l, k in zip(*np.tril_indices(nl)):  # noqa: E741
        mix[l, k] = np.sqrt(fact[2 * k] * fact[2 * (l - k)]) / (
            2.0**l * fact[k] * fact[l - k]
        )

    def perpendicular(x: np.ndarray, c: np.ndarray) -> np.ndarray:
        c = c[..., : 4 * nl + 1 : 2]  # odd powers vanish, and the last even one too
        out = np.zeros((s.size, nl, nl, 2 * nl + 1))
        for k, q in np.ndindex(nl, nl):
            pair = mix[k:, k, None] * mix[q:, q] * x[:, k, q, None, None]
            out[:, k:, q:] += pair[..., None] * c[:, : nl - k, : nl - q]
        return out

    x0 = flat[:, even][:, :, even]
    x2 = up2 * flat[:, even][:, :, even + 2]
    row = 4.0 * np.arange(nl)[:, None, None]
    column = 4.0 * (1 - drag) * np.arange(nl)[:, None]
    y_even, y_left = y[:, even], left(y)
    none = perpendicular(x0, y_even[:, :, even])
    on_a = perpendicular(x0, y_left[:, :, even]) - row * none
    on_b = perpendicular(x0, right(y_even)) + perpendicular(x2, y_even[:, :, even])
    both = perpendicular(x0, right(y_left)) + perpendicular(x2, y_left[:, :, even])
    both -= row * on_b + column * on_a
    on_b -= column * none
    perp = np.stack([both, on_a, on_b, none])
    perp *= factorial(np.arange(2 * nl + 1))
    perp *= ((-1.0) ** np.add.outer(np.arange(nl), np.arange(nl)))[..., None]
    measure = _FIELD_STEP * sine2**2 / cosine2 * tau * np.sqrt(s2 / np.pi) / 2.0
    perp *= measure[:, None, None, None]

    p = np.arange(nm)
    gap = p - p[:, None]
    phase = np.where(gap % 2, 0.0, (-1.0) ** (gap // 2))
    z0 = phase * flat[:, :nm, :nm]
    z2 = -phase * np.sqrt((p + 1.0) * (p + 2.0)) * flat[:, :nm, 2 : nm + 2]
    z_b = 2.0 * drag * z2 - 2.0 * (1 - drag) * p * z0
    par = np.stack([z0, z_b, -2.0 * p[:, None] * z0, -2.0 * p[:, None] * z_b])
    for array in (eps, par, perp):
        array.setflags(write=False)
    return eps, par, perp


def _pair_field_matrices(
    b_a: jnp.ndarray,
    nl: int,
    nm: int,
    mass_ratio: float = 1.0,
    temperature_ratio: float = 1.0,
    bessel_ratio: float = 1.0,
) -> jnp.ndarray:
    """Field matrices ``(n, n) + b_a.shape`` of one ordered pair at every ``b_a``."""

    eps, par, perp = (
        jnp.asarray(factor, dtype=b_a.dtype)
        for factor in _pair_field_factors(
            nl, nm, mass_ratio, temperature_ratio, bessel_ratio
        )
    )
    exact = jax.lax.Precision.HIGHEST
    # Beyond this x every term is negligible, but the reverse pass would form
    # x^(2 Nl) / (2 Nl)! = inf times exp(-x) = 0. Below it x^j / j! < exp(x) is finite.
    cut = -float(np.log(np.finfo(b_a.dtype).tiny)) - 4.0

    def at_point(b: jnp.ndarray) -> jnp.ndarray:
        x = eps * b
        far = x >= cut  # false for NaN, which then propagates
        x = jnp.where(far, 0.0, x)
        terms = [jnp.where(far, 0.0, jnp.exp(-x))]
        for j in range(1, perp.shape[-1]):
            terms.append(terms[-1] * x / j)
        lines = jnp.einsum("ktlmj,jt->ktlm", perp, jnp.stack(terms), precision=exact)
        return jnp.einsum("ktpq,ktlm->plqm", par, lines, precision=exact)

    values = jax.lax.map(at_point, b_a.reshape(-1), batch_size=_FIELD_BATCH)
    return jnp.moveaxis(values, 0, -1).reshape((nl * nm, nl * nm) + b_a.shape)


def finite_wavelength_coulomb_matrices(
    b: jnp.ndarray, nl: int, nm: int, *, maximum_bessel_argument: float | None = None
) -> jnp.ndarray:
    r"""Gyrokinetic like-species Coulomb matrices at every point of ``b``.

    Returns ``C(b)`` with shape ``(Nl*Nm, Nl*Nm) + b.shape`` in Hermite-major
    order, signed-Laguerre convention, and GKX's collision frequency (at
    ``b = 0`` it is the drift-kinetic Landau matrix). ``b = k_perp^2 rho^2`` is
    tested up to 1e9, and value and derivative in ``b`` are exact at ``b = 0``.
    ``maximum_bessel_argument`` is deprecated and has no effect.
    """

    if maximum_bessel_argument is not None:
        warnings.warn(
            "maximum_bessel_argument is deprecated and no longer bounds anything: "
            "the field part is evaluated at every b",
            DeprecationWarning,
            stacklevel=2,
        )
    parts = finite_wavelength_coulomb_species_matrices(
        jnp.asarray(b)[None], nl, nm, 1.0, 1.0
    )
    return parts[0, 0, 0] + parts[1, 0, 0]


@lru_cache(maxsize=16)
def _finite_wavelength_species_test_factors(
    nl: int,
    nm: int,
    mass: tuple[float, ...],
    temperature: tuple[float, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Host ``(T0, K)`` arrays of shape ``(ns, ns, n, n)`` for ``C^T_ab(b_a) = T0_ab + b_a K_ab``."""

    ns, n = len(mass), nl * nm
    t0 = np.empty((ns, ns, n, n), dtype=float)
    k = np.empty((ns, ns, n, n), dtype=float)
    for a in range(ns):
        for s_b in range(ns):
            mu, tau = mass[a] / mass[s_b], temperature[a] / temperature[s_b]
            t0[a, s_b], _ = linearized_landau_pair_matrices(nl, nm, mu, tau)
            k[a, s_b] = finite_wavelength_test_kernel(nl, nm, mu, tau)
    t0.setflags(write=False)
    k.setflags(write=False)
    return t0, k


def _species_on_one_wavenumber(
    b: jnp.ndarray, mass: Any, temperature: Any, charge: Any
) -> tuple[jnp.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Checked ``(b, mass, temperature, B_s / k_perp)`` with one ``k_perp`` per point.

    ``b`` is rebuilt from its first species, so that ``F_ab`` and ``F_ba`` see the
    same wavenumber to round-off. The values of a traced ``b`` cannot be checked.
    """

    values = jnp.asarray(b)
    values = values.astype(jnp.result_type(values, float))
    masses = np.atleast_1d(np.asarray(mass, dtype=float))
    ns = int(masses.size)
    if values.ndim < 1 or int(values.shape[0]) != ns:
        raise ValueError(f"b must have leading axis {ns}, got {values.shape}")
    temps, charges = (
        np.broadcast_to(np.atleast_1d(np.asarray(value, dtype=float)), (ns,))
        for value in (temperature, 1.0 if charge is None else charge)
    )
    if not (_positive(masses) and _positive(temps) and _positive(np.abs(charges))):
        raise ValueError(
            "mass and temperature must be positive and charge nonzero, all finite"
        )
    bessel = np.sqrt(masses * temps) / charges
    scale = (bessel / bessel[0]) ** 2
    if not isinstance(values, jax.core.Tracer) and values.size:
        host = np.asarray(values, dtype=float)
        if not np.all((host >= 0.0) & np.isfinite(host)):
            raise ValueError("b must be finite and non-negative")
        ray = np.moveaxis(host, 0, -1) / scale
        tolerance = 64 * np.finfo(values.dtype).eps
        if np.any(np.ptp(ray, axis=-1) > tolerance * ray.max(axis=-1)):
            raise ValueError(
                "coulomb_finite_kperp needs b_s = k_perp^2 m_s T_s / Z_s^2 with one "
                "k_perp for all species; the gyroradii in b do not match mass, "
                "temperature and charge (cast these before forming b, not after)"
            )
        if host.max() > _FIELD_TESTED_B:
            warnings.warn(
                f"the Coulomb field part is tested up to b = {_FIELD_TESTED_B:g}, "
                f"got {host.max():.3g}",
                stacklevel=3,
            )
    axes = (ns,) + (1,) * (values.ndim - 1)
    ray_b = values[:1] * jnp.asarray(scale.reshape(axes), dtype=values.dtype)
    return ray_b, masses, temps, bessel


def _finite_wavelength_species_field_matrices(
    nl: int,
    nm: int,
    values: jnp.ndarray,
    masses: np.ndarray,
    temps: np.ndarray,
    bessel: np.ndarray,
) -> jnp.ndarray:
    """Field matrices ``(ns, ns, n, n) + b.shape[1:]`` from ``_species_on_one_wavenumber``."""

    return jnp.stack(
        [
            jnp.stack(
                [
                    _pair_field_matrices(
                        values[a],
                        nl,
                        nm,
                        float(masses[a] / masses[c]),
                        float(temps[a] / temps[c]),
                        float(bessel[c] / bessel[a]),
                    )
                    for c in range(masses.size)
                ]
            )
            for a in range(masses.size)
        ]
    )


def finite_wavelength_coulomb_species_matrices(
    b: jnp.ndarray, nl: int, nm: int, mass: Any, temperature: Any, *, charge: Any = None
) -> jnp.ndarray:
    r"""Gyrokinetic multi-species Coulomb ``(test, field)`` matrices ``(2, ns, ns, n, n) + b.shape[1:]``.

    Returns ``[test, field]`` in Hermite-major ``p*Nl + j`` order and
    signed-Laguerre convention for all ordered pairs ``(a, b)``. ``b`` has
    leading species axis ``ns`` and holds ``b_s = k_perp^2 rho_s^2`` with
    ``rho_s = sqrt(m_s T_s) / |q_s|`` and one ``k_perp`` per point. A concrete
    ``b`` that is negative, not finite or off that ray (beyond round-off of its
    dtype) is refused. A traced ``b`` is not checked: only its first species is
    used, and the others follow from it. ``b`` is tested up to 1e9. Derivatives
    are those along the ray, exact at ``b = 0`` too.
    """

    checked = _species_on_one_wavenumber(b, mass, temperature, charge)
    values, masses, temps, _ = checked
    t0, k = (
        jnp.asarray(factor, dtype=values.dtype)[(...,) + (None,) * (values.ndim - 1)]
        for factor in _finite_wavelength_species_test_factors(
            nl, nm, tuple(map(float, masses)), tuple(map(float, temps))
        )
    )
    field = _finite_wavelength_species_field_matrices(nl, nm, *checked)
    return jnp.stack([t0 + values[:, None, None, None] * k, field])


@lru_cache(maxsize=32)
def _pair_field_three_term_factors(
    nl: int,
    nm: int,
    mass_ratio: float,
    temperature_ratio: float,
    bessel_ratio: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Host static factors ``(eps, weights, perp, scale, offset)`` for the three-term field identity.

    Along each even Hermite anti-diagonal ``p + q = 2 h``, the parallel overlap
    factor scales as ``(-1)^p sqrt(C(2h, p)) r^(-p)`` with
    ``r^2 = mass_ratio / temperature_ratio``. Anchoring at the clamped peak
    ``p0 = clip(floor((2 h + 1) / (1 + r^2)), lo, hi)`` guarantees
    ``|scale[p, q]| <= 1`` with no large compensating factor, keeping float32
    intermediates finite even for ion-electron pairs at high ``nm``.
    """

    from scipy.special import gammaln

    eps, par, perp = _pair_field_factors(
        nl, nm, mass_ratio, temperature_ratio, bessel_ratio
    )
    r = float(np.sqrt(mass_ratio / temperature_ratio))
    log_r = float(np.log(r))
    h = np.arange(nm)
    lo = np.maximum(0, 2 * h - (nm - 1))
    hi = np.minimum(2 * h, nm - 1)
    p0 = np.clip(np.floor((2 * h + 1) / (1.0 + r * r)).astype(int), lo, hi)
    q0 = 2 * h - p0

    scale = np.zeros((nm, nm), dtype=float)
    offset = np.zeros((nm, nm), dtype=float)
    for diag in range(nm):
        p_idx = np.arange(lo[diag], hi[diag] + 1)
        q_idx = 2 * diag - p_idx
        dp = p_idx - p0[diag]
        log_mag = (
            0.5
            * (
                gammaln(p0[diag] + 1)
                + gammaln(q0[diag] + 1)
                - gammaln(p_idx + 1)
                - gammaln(q_idx + 1)
            )
            - dp * log_r
        )
        scale[p_idx, q_idx] = ((-1.0) ** dp) * np.exp(np.minimum(log_mag, 0.0))
        scale[p0[diag], q0[diag]] = 1.0
        offset[p_idx, q_idx] = dp.astype(float)

    # par channels: [z0, z_b, -2 p z0, -2 p z_b]; substitute p = p0 + d, q = q0 - d.
    z0, zb = par[0][:, p0, q0].T, par[1][:, p0, q0].T
    p0_col, two_over_tau = p0[:, None].astype(float), 2.0 / float(temperature_ratio)
    weights = np.zeros((nm, 3, 4, eps.size), dtype=float)
    weights[:, 0] = np.stack([z0, zb, -2.0 * p0_col * z0, -2.0 * p0_col * zb], axis=1)
    weights[:, 1, 1] = two_over_tau * z0
    weights[:, 1, 2] = -2.0 * z0
    weights[:, 1, 3] = -2.0 * (zb + two_over_tau * p0_col * z0)
    weights[:, 2, 3] = -(2.0 * two_over_tau) * z0

    for array in (weights, scale, offset):
        array.setflags(write=False)
    return eps, weights, perp, scale, offset


def finite_wavelength_coulomb_pair_three_term_coefficients(
    b_a: jnp.ndarray,
    nl: int,
    nm: int,
    mass_ratio: float = 1.0,
    temperature_ratio: float = 1.0,
    bessel_ratio: float = 1.0,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return compressed ``(coeffs, scale, offset)`` for one pair's field matrix.

    ``coeffs`` has shape ``(nm, 3, nl, nl) + b_a.shape`` storing ``(A_h, B_h, C_h)``
    along each even anti-diagonal ``p + q = 2 h``. Expects finite non-negative
    float32/float64 ``b_a``, uses the same exponential tail cutoff as
    :func:`_pair_field_matrices`, and evaluates pointwise so geometry derivatives
    stay exact when distinct points share equal ``b_a``.
    """

    if nl < 1 or nm < 1:
        raise ValueError(f"nl and nm must be positive, got ({nl}, {nm})")
    if not (_positive(mass_ratio) and _positive(temperature_ratio)):
        raise ValueError("mass_ratio and temperature_ratio must be finite and positive")
    if not np.isfinite(bessel_ratio):
        raise ValueError("bessel_ratio must be finite")
    b_values = jnp.asarray(b_a)
    b_values = b_values.astype(jnp.result_type(b_values, float))
    eps, weights, perp, scale, offset = (
        jnp.asarray(factor, dtype=b_values.dtype)
        for factor in _pair_field_three_term_factors(
            nl, nm, float(mass_ratio), float(temperature_ratio), float(bessel_ratio)
        )
    )
    exact = jax.lax.Precision.HIGHEST
    cut = -float(np.log(float(jnp.finfo(b_values.dtype).tiny))) - 4.0

    def at_point(b_pt: jnp.ndarray) -> jnp.ndarray:
        x = eps * b_pt
        far = x >= cut
        x = jnp.where(far, 0.0, x)
        terms = [jnp.where(far, 0.0, jnp.exp(-x))]
        for j in range(1, perp.shape[-1]):
            terms.append(terms[-1] * x / j)
        lines = jnp.einsum("ktlmj,jt->ktlm", perp, jnp.stack(terms), precision=exact)
        return jnp.einsum("hdkt,ktab->hdab", weights, lines, precision=exact)

    values = jax.lax.map(at_point, b_values.reshape(-1), batch_size=_FIELD_BATCH)
    coeffs = jnp.moveaxis(values, 0, -1).reshape((nm, 3, nl, nl) + b_values.shape)
    return coeffs, scale, offset


def finite_wavelength_coulomb_species_three_term_coefficients(
    b: jnp.ndarray,
    nl: int,
    nm: int,
    mass: Any,
    temperature: Any,
    *,
    charge: Any = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return multi-species three-term field factors ``(coeffs, scale, offset)``."""

    values, masses, temps, bessel = _species_on_one_wavenumber(
        b, mass, temperature, charge
    )
    ns = int(masses.size)
    grid = [
        [
            finite_wavelength_coulomb_pair_three_term_coefficients(
                values[a],
                nl,
                nm,
                float(masses[a] / masses[c]),
                float(temps[a] / temps[c]),
                float(bessel[c] / bessel[a]),
            )
            for c in range(ns)
        ]
        for a in range(ns)
    ]
    return (
        jnp.stack([jnp.stack([cell[0] for cell in row]) for row in grid]),
        jnp.stack([jnp.stack([cell[1] for cell in row]) for row in grid]),
        jnp.stack([jnp.stack([cell[2] for cell in row]) for row in grid]),
    )


def reconstruct_finite_wavelength_field_matrix(
    coeffs: jnp.ndarray, scale: jnp.ndarray, offset: jnp.ndarray
) -> jnp.ndarray:
    """Reconstruct dense field matrix ``(nm*nl, nm*nl) + spatial`` from three-term factors."""

    if scale.ndim == 4:
        return jax.vmap(jax.vmap(reconstruct_finite_wavelength_field_matrix))(
            coeffs, scale, offset
        )
    nm, _, nl, _ = coeffs.shape[:4]
    spatial = coeffs.shape[4:]
    h = (np.arange(nm)[:, None] + np.arange(nm)[None, :]) // 2
    powers = jnp.stack([scale, scale * offset, scale * offset * offset], axis=-1)
    dense = jnp.einsum(
        "pqm,pqmab...->paqb...",
        powers,
        coeffs[h],
        precision=jax.lax.Precision.HIGHEST,
    )
    return dense.reshape((nm * nl, nm * nl) + spatial)


def apply_finite_wavelength_field_three_term(
    coeffs: jnp.ndarray, scale: jnp.ndarray, offset: jnp.ndarray, state: jnp.ndarray
) -> jnp.ndarray:
    """Apply one pair's compressed field factors to ``state`` without dense materialization."""

    nm, _, nl, _ = coeffs.shape[:4]
    spatial = coeffs.shape[4:]
    if state.shape != (nm * nl,) + spatial:
        raise ValueError(
            f"state must have shape {(nm * nl,) + spatial}, got {state.shape}"
        )
    n_points = int(np.prod(spatial)) if spatial else 1
    is_complex = jnp.iscomplexobj(state)
    parts = jnp.stack([jnp.real(state), jnp.imag(state)]) if is_complex else state[None]
    g = parts.reshape((parts.shape[0], nm, nl, n_points))
    c_flat = coeffs.reshape((nm, 3, nl, nl, n_points))
    exact = jax.lax.Precision.HIGHEST

    p_idx = np.arange(nm)[None, :]
    q_raw = 2 * np.arange(nm)[:, None] - p_idx
    valid = (q_raw >= 0) & (q_raw < nm)
    q_safe = np.where(valid, q_raw, 0)
    mask = jnp.asarray(valid, dtype=scale.dtype)
    s_tab = scale[p_idx, q_safe] * mask
    d_tab = offset[p_idx, q_safe] * mask
    w_tab = jnp.stack([s_tab, s_tab * d_tab, s_tab * d_tab * d_tab], axis=1)
    q_tab = jnp.asarray(q_safe, dtype=jnp.int32)

    def step(acc: jnp.ndarray, item: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]):
        c_h, w_h, q_h = item
        g_h = g[:, q_h]
        for term in range(3):
            prod = jnp.einsum("abx,cpbx->cpax", c_h[term], g_h, precision=exact)
            acc = acc + w_h[term][None, :, None, None] * prod
        return acc, None

    acc_dtype = jnp.result_type(g, coeffs, scale, offset)
    out, _ = jax.lax.scan(
        step, jnp.zeros_like(g, dtype=acc_dtype), (c_flat, w_tab, q_tab)
    )
    result = jax.lax.complex(out[0], out[1]) if is_complex else out[0]
    return result.reshape((nm * nl,) + spatial)


def apply_finite_wavelength_species_field_three_term(
    coeffs: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    pair_frequency: jnp.ndarray,
    state: jnp.ndarray,
) -> jnp.ndarray:
    """Apply multi-species three-term field factors weighted by ``pair_frequency``."""

    if coeffs.ndim < 6:
        raise ValueError(f"coeffs must have at least 6 axes, got {coeffs.shape}")
    ns, ns_b, nm, _, nl, _ = coeffs.shape[:6]
    spatial = coeffs.shape[6:]
    freq = jnp.asarray(pair_frequency, dtype=coeffs.dtype)
    if ns != ns_b or freq.shape != (ns, ns):
        raise ValueError(f"pair_frequency must have shape {(ns, ns)}, got {freq.shape}")
    if state.shape != (ns, nm * nl) + spatial:
        raise ValueError(
            f"state must have shape {(ns, nm * nl) + spatial}, got {state.shape}"
        )

    def target_step(_: None, row: tuple[Any, ...]):
        c_row, s_row, o_row, f_row = row

        def source_step(acc: jnp.ndarray, item: tuple[Any, ...]):
            c_ab, s_ab, o_ab, f_ab, g_b = item
            return acc + f_ab * apply_finite_wavelength_field_three_term(
                c_ab, s_ab, o_ab, g_b
            ), None

        acc_dtype = jnp.result_type(state, coeffs, scale, offset)
        out_a, _ = jax.lax.scan(
            source_step,
            jnp.zeros_like(state[0], dtype=acc_dtype),
            (c_row, s_row, o_row, f_row, state),
        )
        return None, out_a

    _, stacked = jax.lax.scan(target_step, None, (coeffs, scale, offset, freq))
    return stacked


# ---- Linearized Landau operator at any Hermite-Laguerre resolution ----
#
# The like- and unlike-species linearized Landau operator is rotationally
# invariant, so in the orthonormal Legendre-Sonine basis
# S_lk = N_lk x^l L_k^{(l+1/2)}(x^2) P_l(xi) it is block diagonal in l. Each block
# is a pair of one-dimensional radial integrals (test part: weak form of the
# Rosenbluth diffusion; field part: multipole Rosenbluth potentials), evaluated
# by composite Gauss quadrature. An exact orthogonal map takes the Hermite-
# Laguerre box (p < Nm, j < Nl) into Legendre-Sonine functions of total degree
# l + 2k <= (Nm - 1) + 2 (Nl - 1). Velocities are in units of
# v_ta = sqrt(2 T_a / m_a); a unit pair frequency gives
# nu_D^ab(v) = [erf(x_b) - G(x_b)] / x_a^3, the GS2 ``vnewk`` convention.


def _hermite_values(x: np.ndarray, count: int) -> np.ndarray:
    values = np.zeros((count,) + x.shape)
    values[0] = 1.0
    if count > 1:
        values[1] = np.sqrt(2.0) * x
    for p in range(1, count - 1):
        values[p + 1] = (
            np.sqrt(2.0 / (p + 1)) * x * values[p]
            - np.sqrt(p / (p + 1)) * values[p - 1]
        )
    return values


def _laguerre_values(
    y: np.ndarray, count: int, alpha: float = 0.0, damped: bool = False
) -> np.ndarray:
    """Laguerre polynomials; ``damped`` returns ``exp(-y/2) L_k``, bounded at large ``y``."""

    values = np.zeros((count,) + y.shape)
    values[0] = np.exp(-0.5 * y) if damped else 1.0
    if count > 1:
        values[1] = (1.0 + alpha - y) * values[0]
    for k in range(1, count - 1):
        values[k + 1] = (
            (2 * k + 1 + alpha - y) * values[k] - (k + alpha) * values[k - 1]
        ) / (k + 1)
    return values


def _sonine_norm(l: int, k: np.ndarray) -> np.ndarray:  # noqa: E741
    from scipy.special import gammaln

    return np.exp(
        0.5
        * (
            0.5 * np.log(np.pi)
            + np.log(2 * l + 1)
            + gammaln(k + 1)
            - np.log(2.0)
            - gammaln(k + l + 1.5)
        )
    )


@lru_cache(maxsize=8)
def _hermite_laguerre_to_legendre_sonine(nl: int, nm: int) -> tuple[np.ndarray, tuple]:
    from scipy.special import roots_genlaguerre, roots_hermite

    degree = (nm - 1) + 2 * (nl - 1)
    t, wt = roots_hermite(degree + 2)
    y, wy = roots_genlaguerre(degree + 2, 0.0)
    par, perp = np.meshgrid(t, y, indexing="ij")
    weight = np.outer(wt, wy) / np.sqrt(np.pi)
    hl = (
        _hermite_values(par, nm)[:, None] * _laguerre_values(perp, nl)[None, :]
    ).reshape((nm * nl,) + par.shape)
    r2 = par**2 + perp
    solid = np.zeros((degree + 1,) + par.shape)  # x^l P_l(xi)
    solid[0] = 1.0
    if degree:
        solid[1] = par
    for l in range(1, degree):  # noqa: E741
        solid[l + 1] = ((2 * l + 1) * par * solid[l] - l * r2 * solid[l - 1]) / (l + 1)
    labels, sonine = [], []
    for l in range(degree + 1):  # noqa: E741
        count = (degree - l) // 2 + 1
        norm = _sonine_norm(l, np.arange(count))[:, None, None]
        sonine.append(norm * solid[l] * _laguerre_values(r2, count, l + 0.5))
        labels += [l] * count
    transform = np.einsum("aij,bij,ij->ab", hl, np.concatenate(sonine), weight)
    transform.setflags(write=False)
    return transform, tuple(labels)


def _composite_gauss(xmax: float, scale: float, fine: float):
    from scipy.special import roots_legendre

    edges = np.unique(
        np.concatenate(
            [
                [0.0],
                np.geomspace(1.0e-3 * fine, scale, 20)[:-1],
                np.arange(scale, xmax + scale, scale),
            ]
        )
    )
    nodes, weights = roots_legendre(16)
    lo, hi = edges[:-1, None], edges[1:, None]
    return ((hi - lo) / 2 * nodes + (hi + lo) / 2).ravel(), (
        (hi - lo) / 2 * weights
    ).ravel()


def _sonine_radial(x: np.ndarray, l: int, count: int, scale: float = 1.0):  # noqa: E741
    """Return N_lk u^l L_k(u^2) e^{-u^2/2} and its x-derivative, u = x/scale."""

    u = x / scale
    with np.errstate(divide="ignore"):
        # u**l overflows where exp(-u**2 / 2) has long underflowed: drop u > 60.
        base = (
            np.exp(l * np.log(np.minimum(u, 60.0))) * (u < 60.0)
            if l
            else np.ones_like(u)
        )
    lag = _laguerre_values(u**2, count + 1, l + 0.5, damped=True)[:count]
    dlag = np.zeros_like(lag)
    dlag[1:] = -_laguerre_values(u**2, count, l + 1.5, damped=True)[: count - 1]
    norm = _sonine_norm(l, np.arange(count))[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        l_over_u = np.where(u > 0, l / u, 0.0)
    value = norm * base * lag
    return value, norm * base * ((l_over_u - u) * lag + 2 * u * dlag) / scale


def linearized_landau_pair_matrices(
    nl: int,
    nm: int,
    mass_ratio: float = 1.0,
    temperature_ratio: float = 1.0,
    model: str = "landau",
) -> tuple[np.ndarray, np.ndarray]:
    """Return the dense ``(test, field)`` Hermite-Laguerre matrices of one pair."""

    convention, test, field = linearized_landau_factors(
        nl, nm, mass_ratio, temperature_ratio, model
    )
    return convention @ test @ convention.T, convention @ field @ convention.T


def linearized_landau_factors(
    nl: int,
    nm: int,
    mass_ratio: float = 1.0,
    temperature_ratio: float = 1.0,
    model: str = "landau",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return ``(T, test, field)`` of the ``model`` pair operator, ``T @ block @ T.T``.

    ``model`` is ``"landau"`` (:func:`_landau_parts`), ``"sugama"`` or
    ``"improved_sugama"`` (:func:`_sugama_parts`); all three are block diagonal
    in the Legendre index and share the runtime machinery.
    """

    mu, tau = float(mass_ratio), float(temperature_ratio)
    if mu <= 0.0 or tau <= 0.0:
        raise ValueError("mass_ratio and temperature_ratio must be positive")
    if model == "landau":
        return _landau_parts(nl, nm, mu, tau, True)
    if model not in ("sugama", "improved_sugama"):
        raise ValueError(f"unknown collision model {model!r}")
    transform, test, field = _sugama_parts(nl, nm, mu, tau)
    if model == "improved_sugama":
        # Sugama et al. (2019): exact Landau elements in the l = 1 heat-flux plane.
        labels = _hermite_laguerre_to_legendre_sonine(nl, nm)[1]
        plane = np.zeros(len(labels))
        first = labels.index(1)
        plane[first : first + min(2, labels.count(1))] = 1.0
        _, exact_test, exact_field = _landau_parts(nl, nm, mu, tau, True)
        test = test + plane[:, None] * (exact_test - test) * plane
        field = field + plane[:, None] * (exact_field - field) * plane
    return transform, test, field


@lru_cache(maxsize=32)
def _sugama_parts(
    nl: int, nm: int, mu: float, tau: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Sugama et al. (2009) ``(T, test, field)`` in the Legendre-Sonine blocks.

    With :math:`P` the projector on the momentum (``l=1, k=0``) and energy
    (``l=0, k=1``) functions, :math:`\theta_{ab} = (\tau + \chi^2)/(1 + \chi^2)`
    and :math:`\chi^2 = T_a m_b/(T_b m_a)`, the test part is
    :math:`C^T = \Lambda C^S \Lambda` with
    :math:`\Lambda = 1 + (\sqrt{\theta_{ab}} - 1)P`. The field part is rank one
    in each of the two functions, :math:`F = -\sum_i w_i\,C^T_{ab} e_i\,
    (C^T_{ba} e_i)^{\mathsf T}/(e_i^{\mathsf T} C^T_{ab} e_i)`, with weights
    :math:`w = T_a/T_b` (momentum) and :math:`\sqrt{m_aT_a/(m_bT_b)}` (energy)
    fixed by exact conservation of the pair sum.
    """

    labels = _hermite_laguerre_to_legendre_sonine(nl, nm)[1]
    if 1 not in labels or labels.count(0) < 2:
        raise ValueError("Sugama operators need (Nm - 1) + 2 (Nl - 1) >= 2")
    modes = (labels.index(1), labels.index(0) + 1)  # (l=1, k=0), (l=0, k=1)

    def tilted(mu: float, tau: float):
        transform, test, _ = _landau_parts(nl, nm, mu, tau, False)
        chi2 = tau / mu
        scale = np.ones(len(labels))
        scale[list(modes)] = np.sqrt((tau + chi2) / (1 + chi2))
        return transform, scale[:, None] * test * scale

    transform, test = tilted(mu, tau)
    back = tilted(1.0 / mu, 1.0 / tau)[1]
    field = np.zeros_like(test)
    for mode, weight in zip(modes, (tau, np.sqrt(mu * tau))):
        field -= weight * np.outer(test[:, mode], back[:, mode]) / test[mode, mode]
    return transform, test, field


@lru_cache(maxsize=32)
def _landau_parts(
    nl: int, nm: int, mass_ratio: float, temperature_ratio: float, exact: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return ``(T, test, field)``: the pair operator is ``T @ block @ T.T``.

    ``T`` maps the Hermite-Laguerre box onto Legendre-Sonine functions; it is
    block diagonal in the degree ``p + 2j = l + 2k`` because each Hermite-
    Laguerre function is orthogonal to every polynomial of lower degree. The
    Legendre-Sonine blocks are diagonal in ``l``.

    ``C_ab[f_a, f_b] = C(f_a, F_b) + C(F_a, f_b)`` with ``mass_ratio = m_a/m_b``
    and ``temperature_ratio = T_a/T_b``, linearized about Maxwellians. Rows are
    species-``a`` moments, columns the moments of the perturbed species (``a``
    for the test part, ``b`` for the field part), in the runtime's Hermite-major
    ``p*Nl + j`` order and signed-Laguerre convention. Particles, momentum and
    energy are conserved exactly by the pair sum; the like-species matrix is
    symmetric negative semidefinite (H-theorem). With ``T_a != T_b`` the
    operator still conserves but is no longer self-adjoint. ``exact=False`` drops
    the ``(1 - T_a/T_b)`` term of the test part and skips the field part: the
    Sugama test operator :math:`C^S`.
    """

    from scipy.special import erf, roots_legendre

    mu, tau = mass_ratio, temperature_ratio
    transform, labels = _hermite_laguerre_to_legendre_sonine(nl, nm)
    degree = (nm - 1) + 2 * (nl - 1)
    extent = np.sqrt(4.0 * degree + 120.0)
    s = np.sqrt(mu / tau)  # v_tb / v_ta
    x, w = _composite_gauss(extent, 1.0, min(1.0, s))
    y = x / s
    chandrasekhar = (erf(y) - 2 * y * np.exp(-y * y) / np.sqrt(np.pi)) / (2 * y * y)
    d_par, d_perp = 2 * chandrasekhar / x, (erf(y) - chandrasekhar) / x
    drift = 2 * chandrasekhar * (1.0 - tau) * exact  # vanishes at equal temperatures
    t, wt = roots_legendre(48)
    t, wt = (t + 1) / 2, wt / 2
    v, wv = _composite_gauss(s * extent, s, s)
    moment_l = np.asarray(labels)
    blocks = [np.zeros((moment_l.size, moment_l.size)) for _ in range(2)]
    for l in range(degree + 1):  # noqa: E741
        count = (degree - l) // 2 + 1
        c = 4 * np.pi / (2 * l + 1)
        r, dr = _sonine_radial(x, l, count)
        dpsi = dr + x * r
        outer = c * w * x**2 * np.pi**-1.5
        test = -np.einsum("x,kx,qx->kq", outer * 0.5 * d_par, dpsi, dpsi)
        test -= np.einsum(
            "x,kx,qx->kq", outer * 0.5 * d_perp * l * (l + 1) / x**2, r, r
        )
        test += np.einsum("x,kx,qx->kq", outer * drift, dpsi, r)

        if exact:

            def perturbed(points: np.ndarray) -> np.ndarray:
                radial = _sonine_radial(points.ravel(), l, count, s)[0]
                gauss = np.exp(-0.5 * (points.ravel() / s) ** 2) * np.pi**-1.5 / s**3
                return (radial * gauss).reshape((count,) + points.shape)

            # Rosenbluth multipoles as integrals of bounded kernel ratios.
            span = np.minimum(x, s * extent)[:, None]
            inner = span * t[None, :]
            below = perturbed(inner) * ((inner / x[:, None]) ** (l + 1) * inner * span)
            t1 = np.einsum("qxt,t->qx", below, wt)
            t2 = np.einsum("qxt,xt,t->qx", below, inner**2, wt)
            inner = x[:, None] + v[None, :]
            above = perturbed(inner) * ((x[:, None] / inner) ** l * inner)
            t3 = np.einsum("qxv,v->qx", above, wv)
            t4 = np.einsum("qxv,xv,v->qx", above, inner**2, wv)
            odd = 1.0 / (2 * l - 1)
            even = (l + 1) * (l + 2) / (2 * l + 3)
            potentials = c * (
                -2 * (t1 + t3)
                + 2 * (mu - 1) * (l * t3 - (l + 1) * t1)
                + 2 * (even * (t2 + x**2 * t3) - l * (l - 1) * odd * (x**2 * t1 + t4))
            )
            source = 4 * np.pi * mu * perturbed(x) + potentials
            field = np.einsum("x,kx,qx->kq", outer * np.exp(-0.5 * x**2), r, source)
        index = np.flatnonzero(moment_l == l)
        blocks[0][np.ix_(index, index)] = test
        if exact:
            blocks[1][np.ix_(index, index)] = field
    sign = (-1.0) ** (np.arange(nl * nm) % nl)
    return transform * sign[:, None], blocks[0], blocks[1]


def linearized_landau_species_matrices(
    nl: int, nm: int, mass: Any, temperature: Any, model: str = "landau"
) -> np.ndarray:
    """Stack the dense unit-frequency ``(test, field)`` pairs as ``(2, s, s, n, n)``."""

    masses = np.atleast_1d(np.asarray(mass, dtype=float))
    temps = np.broadcast_to(
        np.atleast_1d(np.asarray(temperature, dtype=float)), masses.shape
    )
    return np.stack(
        [
            np.stack(
                [
                    np.stack(
                        linearized_landau_pair_matrices(nl, nm, ma / mb, ta / tb, model)
                    )
                    for mb, tb in zip(masses, temps)
                ],
                axis=1,
            )
            for ma, ta in zip(masses, temps)
        ],
        axis=1,
    )


def _padded_batches(blocks: list, pads: tuple[int, ...], fill: tuple[int, ...]):
    """Group index blocks of similar size into zero-padded batches."""

    groups: dict = {}
    for block in blocks:
        key = tuple(-(-len(ix) // 4) * 4 for ix in block)
        groups.setdefault(key, []).append(block)
    del pads
    return [
        (
            key,
            [
                np.stack(
                    [
                        np.pad(ix, (0, n - len(ix)), constant_values=f)
                        for b in members
                        for ix in (b[a],)
                    ]
                )
                for a, (n, f) in enumerate(zip(key, fill))
            ],
            members,
        )
        for key, members in groups.items()
    ]


def linearized_landau_blocks(
    nl: int, nm: int, mass: Any, temperature: Any, model: str = "landau"
):
    """Build :class:`~gkx.operators.linear.collisions.LandauBlocks` for a species set."""

    from gkx.operators.linear.collisions import LandauBlocks

    masses = np.atleast_1d(np.asarray(mass, dtype=float))
    temps = np.broadcast_to(
        np.atleast_1d(np.asarray(temperature, dtype=float)), masses.shape
    )
    factors = [
        [
            linearized_landau_factors(nl, nm, ma / mb, ta / tb, model)
            for mb, tb in zip(masses, temps)
        ]
        for ma, ta in zip(masses, temps)
    ]
    transform = factors[0][0][0]
    n_hl, n_ls = transform.shape
    _, labels = _hermite_laguerre_to_legendre_sonine(nl, nm)
    ls_l = np.asarray(labels)
    ls_k = np.concatenate([np.arange(np.sum(ls_l == l)) for l in range(ls_l.max() + 1)])  # noqa: E741
    hl = np.arange(n_hl)
    hl_degree = (hl // nl) + 2 * (hl % nl)
    ls_degree = ls_l + 2 * ls_k
    degree_blocks = [
        (np.flatnonzero(hl_degree == d), np.flatnonzero(ls_degree == d))
        for d in range(int(hl_degree.max()) + 1)
        if np.any(hl_degree == d)
    ]
    rows, cols, mats = [], [], []
    for _, (r, c), members in _padded_batches(degree_blocks, (), (n_hl, n_ls)):
        rows.append(r)
        cols.append(c)
        mats.append(
            np.stack(
                [
                    np.pad(
                        transform[np.ix_(a, b)],
                        ((0, r.shape[1] - len(a)), (0, c.shape[1] - len(b))),
                    )
                    for a, b in members
                ]
            )
        )
    l_blocks = [(np.flatnonzero(ls_l == l),) for l in range(int(ls_l.max()) + 1)]  # noqa: E741
    index: list = []
    test: list = []
    field: list = []
    for _, (ix,), members in _padded_batches(l_blocks, (), (n_ls,)):
        index.append(ix)
        for out, part in ((test, 1), (field, 2)):
            out.append(
                np.stack(
                    [
                        np.stack(
                            [
                                np.stack(
                                    [
                                        np.pad(
                                            pair[part][np.ix_(b, b)],
                                            (0, ix.shape[1] - len(b)),
                                        )
                                        for (b,) in members
                                    ]
                                )
                                for pair in row
                            ]
                        )
                        for row in factors
                    ]
                )
            )
    diagonal = [
        np.asarray(
            [
                [
                    np.einsum("ia,ab,ib->i", transform, pair[part], transform)
                    for pair in row
                ]
                for row in factors
            ]
        )
        for part in (1, 2)
    ]
    return LandauBlocks(
        tuple(rows),
        tuple(cols),
        tuple(mats),
        tuple(index),
        tuple(test),
        tuple(field),
        diagonal[0],
        diagonal[1],
        int(n_ls),
    )


def landau_blocks_for(params: Any, nl: int, nm: int, dtype: Any):
    """Return the run's :class:`LandauBlocks` in ``dtype``, or ``None`` when unused.

    They are built unless the model is ``dougherty`` or every ``nu`` is a
    concrete zero.
    """

    nu = params.nu
    if params.collision_model not in BLOCK_COLLISION_MODELS or (
        not isinstance(nu, jax.core.Tracer) and not np.any(np.asarray(nu) != 0.0)
    ):
        return None
    blocks = linearized_landau_blocks(
        nl, nm, params.mass, params.temp, params.collision_model
    )
    return jax.tree_util.tree_map(
        lambda a: a.astype(dtype) if np.issubdtype(a.dtype, np.floating) else a, blocks
    )
