"""Tabulated collision matrices and differentiable wavelength interpolation."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np
import dataclasses

from gkx.operators.collision import (
    CollisionContext,
    CollisionOperator,
)
from gkx.operators.linear.collisions import (
    EqualSpeciesFiniteWavelengthSugamaOperator as EqualSpeciesFiniteWavelengthSugamaOperator,
    TabulatedMultispeciesCollisionOperator as TabulatedMultispeciesCollisionOperator,
    _bessel_table,
    _chandrasekhar_safe,
    _landau_pair_frequency,
    apply_multispecies_collision_moment_matrix,
    interpolate_collision_moment_matrix as interpolate_collision_moment_matrix,
)
from gkx.operators.linear.params import (
    BLOCK_COLLISION_MODELS,
    BUILTIN_COLLISION_OPERATORS,
    COLLISION_OPERATOR_NAMES,
)


# ---- Gyrokinetic (finite-k_perp) like-species Coulomb operator ----
#
# Velocities are in units of v_th = sqrt(2T/m) and B = k_perp v_th / Omega =
# sqrt(2 b). For one species the gyroaveraged linearized Landau operator acting
# on the nonadiabatic response H has the matrix elements
#     C_ij(b) = < e^{-i q.x} psi_i, C[F_M e^{-i q.x} psi_j] >,   |q| = B,
# because the adiabatic part of the particle-space perturbation is a
# perturbed-density Maxwellian, which the operator annihilates. C(b) is real
# and symmetric (self-adjointness and the x1 -> -x1 reflection) and negative
# semidefinite at every b.
#
# Test part. Conjugating the divergence form of the test-particle operator by
# e^{-i q.x} adds terms linear in q, which vanish under the gyroangle average,
# and one quadratic term, so exactly
#     C_T(b) = C_T(0) + b K,  K_ij = -<psi_i psi_j [D_perp (1 + xi^2) + D_par (1 - xi^2)]>
# with D_par = G(x)/x and D_perp = [erf(x) - G(x)]/(2x).
#
# Field part. The like-species field operator is rotationally invariant, so in
# the Sonine-harmonic basis S_lk(x) Y_lm it is block diagonal in l with the
# drift-kinetic radial block for every m. Its local term (4 pi F_M times the
# perturbation) does not depend on b. The nonlocal remainder N_l acts on the
# Sonine-harmonic expansion of e^{-i q.x} psi_j, truncated at total degree D.
# That expansion is taken in the cylindrical basis H_p(x_par) x_perp^m
# L_n^(m)(x_perp^2) e^{i m theta}, where e^{-i q.x} contributes only
# J_m(B x_perp) and the Hermite index is conserved, and is rotated to the
# Sonine-harmonic basis by a fixed orthogonal matrix per m. Everything that does
# not depend on b is built once on the host; the b-dependent part is JAX.

#: Largest Bessel argument B = sqrt(2 b) the field-part expansion resolves.
FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT = 8.0
_FINITE_WAVELENGTH_CHUNK = 64  # spatial points per batched field evaluation


def finite_wavelength_coulomb_degree(nl: int, nm: int, bessel_argument: float) -> int:
    """Sonine-harmonic degree that resolves the field part up to ``B``.

    The expansion of ``exp(-i q.x) psi_j`` needs a degree growing with ``B``.
    With this rule the field matrix converges to a relative 1e-9 at B <= 4 and
    1e-6 at B = 6 (``test_finite_wavelength_coulomb_field_part_converges``).
    """

    if not 0.0 <= bessel_argument <= FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT:
        raise ValueError(
            "coulomb_finite_kperp resolves k_perp v_th/Omega = sqrt(2 b) up to "
            f"{FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT}, but the run reaches "
            f"{bessel_argument:.3g}; reduce the largest k_perp of the run (kx, ky "
            "or the parallel extent of the line) or use collision_operator='landau'"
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


def _solid_harmonics(par: np.ndarray, perp: np.ndarray, degree: int) -> dict:
    """``x^l Y_lm`` without its ``exp(i m theta)``, for ``m <= l <= degree``."""

    r2 = par**2 + perp**2
    values = {}
    diagonal = np.full_like(par, np.sqrt(1 / (4 * np.pi)))
    for m in range(degree + 1):
        if m:
            diagonal = diagonal * np.sqrt((2 * m + 1) / (2 * m)) * perp
        values[m, m] = diagonal
        if m < degree:
            values[m + 1, m] = np.sqrt(2 * m + 3) * par * diagonal
        for l in range(m + 2, degree + 1):  # noqa: E741
            a = np.sqrt((4 * l * l - 1) / (l * l - m * m))
            b = np.sqrt((4 * (l - 1) ** 2 - 1) / ((l - 1) ** 2 - m * m))
            values[l, m] = a * (par * values[l - 1, m] - r2 * values[l - 2, m] / b)
    return values


def _cylindrical_radial(y: np.ndarray, m: int, count: int) -> np.ndarray:
    """Orthonormal ``y^(m/2) L_n^(m)(y) exp(-y/2)`` for ``n < count``."""

    from scipy.special import gammaln

    n = np.arange(count).reshape((count,) + (1,) * y.ndim)
    scale = np.exp(0.5 * (gammaln(n + 1) - gammaln(n + m + 1)) + 0.5 * m * np.log(y))
    return scale * _laguerre_values(y, count, float(m), damped=True)


@lru_cache(maxsize=8)
def _finite_wavelength_overlap_factors(
    nl: int, nm: int, degree: int
) -> tuple[np.ndarray, np.ndarray, tuple[tuple[np.ndarray, ...], ...]]:
    """Species-independent cylindrical/Sonine overlaps and Bessel-Laguerre weights."""

    from scipy.special import roots_hermite, roots_laguerre

    n_radial = degree // 2 + 1
    t, wt = roots_hermite(degree + 2)
    y, wy = roots_laguerre(degree // 2 + 2)
    par, perp2 = np.meshgrid(t, y, indexing="ij")
    weight = np.outer(wt * np.exp(t**2), wy * np.exp(y)) / np.sqrt(np.pi)
    solid = _solid_harmonics(par, np.sqrt(perp2), degree)
    hermite = _hermite_values(par, nm) * np.exp(-0.5 * par**2)
    sonine = [
        _sonine_norm(ell, np.arange((degree - ell) // 2 + 1))[:, None, None]
        * _laguerre_values(par**2 + perp2, (degree - ell) // 2 + 1, ell + 0.5, True)
        * np.sqrt(4 * np.pi / (2 * ell + 1))
        for ell in range(degree + 1)
    ]
    overlaps = []
    for m in range(degree + 1):
        cylinder = hermite[:, None] * _cylindrical_radial(perp2, m, n_radial)[None]
        for p in range(nm):
            cylinder[p, max(0, (degree - m - p) // 2 + 1) :] = 0.0
        weighted = cylinder * weight
        m_ov = tuple(
            np.tensordot(sonine[ell] * solid[ell, m], weighted, ([1, 2], [2, 3]))
            for ell in range(m, degree + 1)
        )
        for arr in m_ov:
            arr.setflags(write=False)
        overlaps.append(m_ov)

    y_nodes, y_weights = roots_laguerre(degree // 2 + 40)
    lag = (
        _laguerre_values(y_nodes, nl, damped=True) * ((-1.0) ** np.arange(nl))[:, None]
    )
    scaled = y_weights * np.exp(y_nodes)
    A = np.stack(
        [
            np.einsum(
                "ng,jg,g->njg", _cylindrical_radial(y_nodes, m, n_radial), lag, scaled
            )
            for m in range(degree + 1)
        ]
    )
    y_nodes.setflags(write=False)
    A.setflags(write=False)
    return y_nodes, A, tuple(overlaps)


@lru_cache(maxsize=32)
def _finite_wavelength_pair_field_factors(
    nl: int,
    nm: int,
    degree: int,
    mass_ratio: float = 1.0,
    temperature_ratio: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return ``(G, P_par, y_loc, W_loc, c_a, c_b)`` for ordered pair ``(mu, tau)``."""

    from scipy.special import roots_hermite, roots_laguerre

    mu, tau = float(mass_ratio), float(temperature_ratio)
    if tau == 1.0 and mu > 1.0:
        # Equal-temperature reciprocity C^F_{ba} = sqrt(m_b/m_a) (C^F_{ab})^T avoids heavy-on-light quadrature loss.
        g_r, p_r, y_loc, w_r, cb, ca = _finite_wavelength_pair_field_factors(
            nl, nm, degree, 1.0 / mu, 1.0
        )
        scale = float(np.sqrt(mu))
        G = scale * np.transpose(g_r, (0, 3, 4, 1, 2)).copy()
        P_par = p_r.T.copy()
        W_loc = scale * np.transpose(w_r, (1, 0, 2)).copy()
        for arr in (G, P_par, W_loc):
            arr.setflags(write=False)
        return G, P_par, y_loc, W_loc, ca, cb
    n_radial = degree // 2 + 1
    _, _, field = _landau_parts(1, degree + 1, mu, tau, True, include_local=False)
    labels = np.asarray(_hermite_laguerre_to_legendre_sonine(1, degree + 1)[1])
    nonlocal_blocks = [
        field[np.ix_(labels == e, labels == e)] for e in range(degree + 1)
    ]
    _, _, overlaps = _finite_wavelength_overlap_factors(nl, nm, degree)
    G = np.zeros((degree + 1, nm, n_radial, nm, n_radial))
    for m in range(degree + 1):
        for offset, o in enumerate(overlaps[m]):
            G[m] += np.tensordot(
                o, np.tensordot(nonlocal_blocks[m + offset], o, 1), (0, 0)
            )

    s = float(np.sqrt(mu / tau))
    c_a, c_b = s / float(np.sqrt(1.0 + s * s)), 1.0 / float(np.sqrt(1.0 + s * s))
    t_loc, wt_loc = roots_hermite(nm + 2)
    P_par = (_hermite_values(c_a * t_loc, nm) * wt_loc[None, :]) @ _hermite_values(
        c_b * t_loc, nm
    ).T
    y_loc, wy_loc = roots_laguerre(max(64, nl + 48))
    signs = ((-1.0) ** np.arange(nl))[:, None]
    la = _laguerre_values(c_a * c_a * y_loc, nl, damped=False) * signs
    lb = _laguerre_values(c_b * c_b * y_loc, nl, damped=False) * signs
    W_loc = (4.0 * mu / (np.pi * (1.0 + s * s) ** 1.5)) * np.einsum(
        "jg,kg,g->jkg", la, lb, wy_loc
    )
    for arr in (G, P_par, y_loc, W_loc):
        arr.setflags(write=False)
    return G, P_par, y_loc, W_loc, c_a, c_b


def _resolve_bessel_cap(
    values: jnp.ndarray, maximum_bessel_argument: float | None
) -> tuple[float, float]:
    cap = FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT
    if maximum_bessel_argument is not None:
        return float(maximum_bessel_argument), 0.5 * float(maximum_bessel_argument) ** 2
    if isinstance(values, jax.core.Tracer):
        return cap, 0.5 * cap**2
    resolved = min(
        max(float(np.max(np.asarray(values), initial=0.0)), 0.0), 0.5 * cap**2
    )
    return float(np.sqrt(2.0 * resolved)), resolved


def _pair_field_matrices(
    b_a: jnp.ndarray,
    b_b: jnp.ndarray,
    nl: int,
    nm: int,
    degree: int,
    resolved: float,
    max_bessel: float,
    mass_ratio: float,
    temp_ratio: float,
    sigma_ab: float,
    rho_ratio: float,
    like_pair: bool,
    real: Any,
) -> jnp.ndarray:
    """Evaluate ``C^F_{ab,GK}(b_a, b_b)`` on flat padded vectors with analytic ``b=0`` JVP."""

    y_nodes, A, _ = _finite_wavelength_overlap_factors(nl, nm, degree)
    G, P_par, y_loc, W_loc, c_a, c_b = _finite_wavelength_pair_field_factors(
        nl, nm, degree, mass_ratio, temp_ratio
    )
    cap, n, prec = (
        FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT,
        nl * nm,
        jax.lax.Precision.HIGHEST,
    )
    size = 2 ** int(np.ceil(np.log2(degree + 33 + max_bessel * np.sqrt(y_nodes[-1]))))
    size_loc = 2 ** int(
        np.ceil(np.log2(34 + np.sqrt(2.0) * max_bessel * np.sqrt(y_loc[-1])))
    )
    ms = np.arange(degree + 1)
    weights = jnp.asarray(np.where(ms == 0, 1.0, 2.0) * (sigma_ab**ms), dtype=real)
    A_j, G_j = jnp.asarray(A, dtype=real), jnp.asarray(G, dtype=real)
    P_par_j, W_loc_j = jnp.asarray(P_par, dtype=real), jnp.asarray(W_loc, dtype=real)
    root_y = jnp.asarray(np.sqrt(y_nodes), dtype=real)
    root_y_loc = jnp.asarray(np.sqrt(y_loc), dtype=real)

    def nonlocal_chunk(pair_args: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
        ba_c, bb_c = pair_args
        va = jnp.einsum(
            "mnjg,Pgm->Pmnj",
            A_j,
            _bessel_table(ba_c[:, None] * root_y, degree + 1, size),
            precision=prec,
        )
        vb = (
            va
            if like_pair
            else jnp.einsum(
                "mnjg,Pgm->Pmnj",
                A_j,
                _bessel_table(bb_c[:, None] * root_y, degree + 1, size),
                precision=prec,
            )
        )
        return jnp.einsum(
            "m,Pmnj,mpnqo,Pmok->Ppjqk", weights, va, G_j, vb, precision=prec
        ).reshape(ba_c.shape[0], n, n)

    def local_chunk(pair_args: tuple[jnp.ndarray, jnp.ndarray]) -> jnp.ndarray:
        ba_c, bb_c = pair_args
        j0 = _bessel_table(
            (c_a * ba_c - sigma_ab * c_b * bb_c)[:, None] * root_y_loc, 1, size_loc
        )[..., 0]
        perp = jnp.einsum("jkg,Pg->Pjk", W_loc_j, j0, precision=prec)
        return jnp.einsum("pq,Pjk->Ppjqk", P_par_j, perp, precision=prec).reshape(
            ba_c.shape[0], n, n
        )

    def eval_bessel(B_a: jnp.ndarray, B_b: jnp.ndarray) -> jnp.ndarray:
        ca, cb = (
            B_a.reshape(-1, _FINITE_WAVELENGTH_CHUNK),
            B_b.reshape(-1, _FINITE_WAVELENGTH_CHUNK),
        )
        nonloc = jax.lax.map(nonlocal_chunk, (ca, cb)).reshape(-1, n, n)
        return (
            nonloc
            if like_pair
            else nonloc + jax.lax.map(local_chunk, (ca, cb)).reshape(-1, n, n)
        )

    v0 = A_j[0].sum(-1)
    dv0 = -0.5 * (A_j[0] * jnp.asarray(y_nodes, dtype=real)).sum(-1)
    a1 = (A_j[1] * root_y).sum(-1)

    def contr(left, blk, right):
        return jnp.einsum("nj,pnqo,ok->pjqk", left, blk, right, precision=prec).reshape(
            n, n
        )

    slope_m1 = sigma_ab * contr(a1, G_j[1], a1)
    slope_a = contr(dv0, G_j[0], v0) + 0.5 * rho_ratio * slope_m1
    slope_b = contr(v0, G_j[0], dv0) + 0.5 / rho_ratio * slope_m1
    if not like_pair:
        w_y = jnp.einsum("jkg,g->jk", W_loc_j, jnp.asarray(y_loc, dtype=real))
        loc_y = jnp.einsum("pq,jk->pjqk", P_par_j, w_y).reshape(n, n)
        slope_a = slope_a - 0.5 * (c_a**2 - sigma_ab * c_a * c_b * rho_ratio) * loc_y
        slope_b = slope_b - 0.5 * (c_b**2 - sigma_ab * c_a * c_b / rho_ratio) * loc_y

    @jax.custom_jvp
    def field_of_b(fa: jnp.ndarray, fb: jnp.ndarray) -> jnp.ndarray:
        return eval_bessel(jnp.sqrt(2.0 * fa), jnp.sqrt(2.0 * fb))

    @field_of_b.defjvp
    def _field_jvp(primals, tangents):
        (fa, fb), (dfa, dfb) = primals, tangents
        Ba, Bb = jnp.sqrt(2.0 * fa), jnp.sqrt(2.0 * fb)
        ones, zeros = jnp.ones_like(Ba), jnp.zeros_like(Ba)
        if like_pair:
            val, dB = jax.jvp(eval_bessel, (Ba, Ba), (ones, ones))
            small = (Ba < 1.0e-5)[:, None, None]
            return val, jnp.where(
                small, slope_a + slope_b, dB / jnp.where(small, 1.0, Ba[:, None, None])
            ) * dfa[:, None, None]
        val, dBa = jax.jvp(eval_bessel, (Ba, Bb), (ones, zeros))
        _, dBb = jax.jvp(eval_bessel, (Ba, Bb), (zeros, ones))
        sa, sb = (Ba < 1.0e-5)[:, None, None], (Bb < 1.0e-5)[:, None, None]
        pa = jnp.where(sa, slope_a, dBa / jnp.where(sa, 1.0, Ba[:, None, None]))
        pb = jnp.where(sb, slope_b, dBb / jnp.where(sb, 1.0, Bb[:, None, None]))
        return val, pa * dfa[:, None, None] + pb * dfb[:, None, None]

    b_max = b_a if like_pair else jnp.maximum(b_a, b_b)
    nonneg = (b_a >= 0.0) & (b_b >= 0.0)
    inside = nonneg & (b_max <= resolved)
    beyond = nonneg & (b_max > 0.5 * cap**2) & (max_bessel >= cap)
    unresolved = jnp.where(inside | beyond, 0.0, jnp.nan)
    ratio = jnp.where(beyond, resolved / jnp.where(beyond, b_max, 1.0), 1.0)
    eval_a = jnp.where(inside, b_a, jnp.where(beyond, b_a * ratio, resolved))
    eval_b = (
        eval_a
        if like_pair
        else jnp.where(inside, b_b, jnp.where(beyond, b_b * ratio, resolved))
    )
    scale = jnp.where(inside, 1.0, jnp.where(beyond, ratio, 0.0)) + unresolved * b_max
    part = field_of_b(eval_a, eval_b)
    if like_pair or abs(c_a - sigma_ab * c_b * rho_ratio) < 1.0e-12:
        local_box = jnp.asarray(
            np.einsum("pq,jkg->pjqk", P_par, W_loc).reshape(n, n), dtype=real
        )
        return local_box + scale[:, None, None] * (
            part if like_pair else part - local_box
        )
    return scale[:, None, None] * part


def finite_wavelength_coulomb_matrices(
    b: jnp.ndarray, nl: int, nm: int, *, maximum_bessel_argument: float | None = None
) -> jnp.ndarray:
    r"""Gyrokinetic like-species Coulomb matrices at every point of ``b``."""

    values = jnp.asarray(b)
    real = jnp.result_type(values, float)
    values = values.astype(real)
    max_bessel, resolved = _resolve_bessel_cap(values, maximum_bessel_argument)
    degree = finite_wavelength_coulomb_degree(nl, nm, max_bessel)
    test, _ = linearized_landau_pair_matrices(nl, nm)
    kernel = finite_wavelength_test_kernel(nl, nm)
    flat = values.reshape(-1)
    count = int(flat.size)
    flat = jnp.concatenate(
        [flat, jnp.zeros((-count % _FINITE_WAVELENGTH_CHUNK,), dtype=real)]
    )
    field_part = _pair_field_matrices(
        flat, flat, nl, nm, degree, resolved, max_bessel, 1.0, 1.0, 1.0, 1.0, True, real
    )
    matrices = (
        jnp.asarray(test, dtype=real)
        + flat[:, None, None] * jnp.asarray(kernel, dtype=real)
        + field_part
    )[:count]
    return jnp.moveaxis(matrices, 0, -1).reshape((nl * nm, nl * nm) + values.shape)


def finite_wavelength_coulomb_species_matrices(
    b: jnp.ndarray,
    nl: int,
    nm: int,
    mass: Any,
    temperature: Any,
    *,
    charge: Any = None,
    maximum_bessel_argument: float | None = None,
) -> jnp.ndarray:
    r"""Gyrokinetic multi-species Coulomb ``(test, field)`` matrices ``(2, ns, ns, n, n) + b.shape[1:]``."""

    values = jnp.asarray(b)
    real = jnp.result_type(values, float)
    values = values.astype(real)
    masses = np.atleast_1d(np.asarray(mass, dtype=float))
    temps = np.broadcast_to(
        np.atleast_1d(np.asarray(temperature, dtype=float)), masses.shape
    )
    ns = int(masses.size)
    charges = (
        np.ones(ns)
        if charge is None
        else np.broadcast_to(np.atleast_1d(np.asarray(charge, dtype=float)), (ns,))
    )
    if values.ndim < 1 or int(values.shape[0]) != ns:
        raise ValueError(
            f"b must have leading species axis of size {ns}, got {values.shape}"
        )
    if np.any(masses <= 0.0) or np.any(temps <= 0.0) or np.any(charges == 0.0):
        raise ValueError("mass and temperature must be positive and charge nonzero")
    spatial_shape, n = values.shape[1:], nl * nm
    max_bessel, resolved = _resolve_bessel_cap(values, maximum_bessel_argument)
    degree = finite_wavelength_coulomb_degree(nl, nm, max_bessel)
    flat_all = values.reshape(ns, -1)
    count = int(flat_all.shape[1])
    padded = -count % _FINITE_WAVELENGTH_CHUNK
    if padded:
        flat_all = jnp.concatenate(
            [flat_all, jnp.zeros((ns, padded), dtype=real)], axis=1
        )
    rhos = np.sqrt(masses * temps) / np.abs(charges)
    test_rows, field_rows = [], []
    for a in range(ns):
        t_row, f_row = [], []
        for s_b in range(ns):
            mu, tau = float(masses[a] / masses[s_b]), float(temps[a] / temps[s_b])
            sig = float(np.sign(charges[a] * charges[s_b]))
            test_dk, _ = linearized_landau_pair_matrices(nl, nm, mu, tau)
            kernel = finite_wavelength_test_kernel(nl, nm, mu, tau)
            t_mat = (
                jnp.asarray(test_dk, dtype=real)
                + flat_all[a, :, None, None] * jnp.asarray(kernel, dtype=real)
            )[:count]
            f_mat = _pair_field_matrices(
                flat_all[a],
                flat_all[s_b],
                nl,
                nm,
                degree,
                resolved,
                max_bessel,
                mu,
                tau,
                sig,
                float(rhos[s_b] / rhos[a]),
                a == s_b,
                real,
            )[:count]
            t_row.append(jnp.moveaxis(t_mat, 0, -1).reshape((n, n) + spatial_shape))
            f_row.append(jnp.moveaxis(f_mat, 0, -1).reshape((n, n) + spatial_shape))
        test_rows.append(jnp.stack(t_row, axis=0))
        field_rows.append(jnp.stack(f_row, axis=0))
    return jnp.stack([jnp.stack(test_rows, axis=0), jnp.stack(field_rows, axis=0)])


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class FiniteWavelengthCoulombOperator:
    r"""Gyrokinetic Coulomb operator acting on ``H`` for one or more species."""

    pair_frequency: jnp.ndarray
    nl: int = 2
    nm: int = 4
    mass: tuple[float, ...] = (1.0,)
    temperature: tuple[float, ...] = (1.0,)
    charge: tuple[float, ...] = (1.0,)
    matrices: jnp.ndarray | None = None

    def tree_flatten(self):
        return (self.pair_frequency, self.matrices), (
            self.nl,
            self.nm,
            self.mass,
            self.temperature,
            self.charge,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        nl, nm, mass, temp, charge = aux_data
        return cls(
            children[0],
            nl,
            nm,
            mass=mass,
            temperature=temp,
            charge=charge,
            matrices=children[1],
        )

    def _evaluate(self, cache: Any) -> jnp.ndarray:
        b, ns = jnp.asarray(cache.b), len(self.mass)
        if b.ndim < 1 or int(b.shape[0]) != ns:
            raise ValueError(
                f"coulomb_finite_kperp built for {ns} species: b must have leading axis {ns}, got {b.shape}"
            )
        if ns == 1:
            return finite_wavelength_coulomb_matrices(b[0], self.nl, self.nm)
        return finite_wavelength_coulomb_species_matrices(
            b, self.nl, self.nm, self.mass, self.temperature, charge=self.charge
        )

    def bind(self, cache: Any) -> "FiniteWavelengthCoulombOperator":
        return (
            self
            if self.matrices is not None
            else dataclasses.replace(self, matrices=self._evaluate(cache))
        )

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        state, ns = jnp.asarray(context.hamiltonian), len(self.mass)
        state_ns = 1 if state.ndim == 5 else int(state.shape[0])
        if state_ns != ns:
            raise ValueError(
                f"coulomb_finite_kperp was built for {ns} species, got {state_ns}"
            )
        expanded = state if state.ndim == 5 else state[0]
        if tuple(expanded.shape[:2]) != (self.nl, self.nm):
            raise ValueError(
                f"coulomb_finite_kperp was built for (Nl, Nm) = ({self.nl}, {self.nm}), got {tuple(expanded.shape[:2])}"
            )
        matrices = (
            self.matrices
            if self.matrices is not None
            else self._evaluate(context.cache)
        )
        frequency = jnp.asarray(self.pair_frequency)
        if frequency.shape != (ns, ns):
            raise ValueError(f"pair_frequency must have shape {(ns, ns)}")
        if ns == 1:
            return apply_multispecies_collision_moment_matrix(
                state, (frequency[0, 0] * matrices)[None, None]
            )
        test, field = matrices[0], matrices[1]
        freq = frequency.reshape((ns, ns) + (1,) * (test.ndim - 2))
        eye = jnp.eye(ns, dtype=freq.dtype).reshape((ns, ns) + (1,) * (test.ndim - 2))
        return apply_multispecies_collision_moment_matrix(
            state, eye * jnp.sum(freq * test, axis=1, keepdims=True) + freq * field
        )


def build_finite_wavelength_coulomb_operator(
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
    nl: int = 2,
    nm: int = 4,
    *,
    charge: jnp.ndarray | None = None,
) -> FiniteWavelengthCoulombOperator:
    r"""Build the gyrokinetic FLR Coulomb operator for ``ns >= 1`` species."""

    density_s = jnp.atleast_1d(jnp.asarray(density))
    mass_s = jnp.atleast_1d(jnp.asarray(mass, dtype=jnp.result_type(density_s, float)))
    temp_s = jnp.atleast_1d(
        jnp.asarray(temperature, dtype=jnp.result_type(density_s, mass_s, float))
    )
    if mass_s.shape != density_s.shape or temp_s.shape != density_s.shape:
        raise ValueError("density, mass, and temperature must have equal length")
    for value, name in (
        (density_s, "density"),
        (mass_s, "mass"),
        (temp_s, "temperature"),
    ):
        if not isinstance(value, jax.core.Tracer) and np.any(np.asarray(value) <= 0.0):
            raise ValueError(f"{name} must be positive")
    ns = int(density_s.size)
    if ns < 1 or nl < 1 or nm < 1:
        raise ValueError("species count, Nl, and Nm must be positive")
    dtype = jnp.result_type(density_s, mass_s, temp_s, float)
    charge_s = (
        jnp.ones_like(density_s, dtype=dtype)
        if charge is None
        else jnp.atleast_1d(jnp.asarray(charge, dtype=dtype))
    )
    if charge_s.shape != density_s.shape:
        raise ValueError(
            "density, mass, temperature, and charge must have equal length"
        )
    if not isinstance(charge_s, jax.core.Tracer) and np.any(
        np.asarray(charge_s) == 0.0
    ):
        raise ValueError("charge must be nonzero")
    if ns > 1 and any(
        isinstance(v, jax.core.Tracer) for v in (mass_s, temp_s, charge_s)
    ):
        raise ValueError(
            "multispecies coulomb_finite_kperp requires concrete mass, temperature, and charge"
        )

    def to_host(arr):
        return (1.0,) if ns == 1 else tuple(float(v) for v in np.asarray(arr))

    freq = (
        density_s[None, :]
        * (charge_s[:, None] ** 2)
        * (charge_s[None, :] ** 2)
        / (jnp.sqrt(mass_s[:, None]) * temp_s[:, None] ** 1.5)
    )
    return FiniteWavelengthCoulombOperator(
        freq.astype(dtype),
        int(nl),
        int(nm),
        mass=to_host(mass_s),
        temperature=to_host(temp_s),
        charge=to_host(charge_s),
    )


def collision_operator_from_config(
    name: str,
    *,
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
    nu: jnp.ndarray | float = 1.0,
    nl: int = 2,
    nm: int = 4,
    charge: jnp.ndarray | None = None,
) -> CollisionOperator | None:
    """Resolve a TOML ``collision_operator`` name to a solver collision operator."""

    key = name.strip().lower()
    if key in BUILTIN_COLLISION_OPERATORS:
        return None
    if key != "coulomb_finite_kperp":
        raise ValueError(
            f"collision_operator must be one of {COLLISION_OPERATOR_NAMES}"
        )
    finite = build_finite_wavelength_coulomb_operator(
        density, mass, temperature, nl, nm, charge=charge
    )
    ns, dtype = len(finite.mass), finite.pair_frequency.dtype
    scale = jnp.asarray(nu, dtype=dtype)
    if scale.ndim > 1 or (scale.ndim == 1 and int(scale.size) not in {1, ns}):
        raise ValueError(
            f"nu must be a scalar or length-{ns} vector, got shape {scale.shape}"
        )
    density_s = jnp.atleast_1d(jnp.asarray(density, dtype=dtype))
    charge_s = (
        jnp.ones(ns, dtype=dtype)
        if charge is None
        else jnp.broadcast_to(jnp.atleast_1d(jnp.asarray(charge, dtype=dtype)), (ns,))
    )
    return dataclasses.replace(
        finite,
        pair_frequency=_landau_pair_frequency(scale, density_s, charge_s, ns, dtype),
    )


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


def _composite_gauss(xmax: float, scale: float, fine: float, order: int = 16):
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
    nodes, weights = roots_legendre(order)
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
    nl: int,
    nm: int,
    mass_ratio: float,
    temperature_ratio: float,
    exact: bool,
    include_local: bool = True,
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
    order = 24 if degree > 16 else 16
    x, w = _composite_gauss(extent, 1.0, min(1.0, s), order)
    y = x / s
    chandrasekhar = (erf(y) - 2 * y * np.exp(-y * y) / np.sqrt(np.pi)) / (2 * y * y)
    d_par, d_perp = 2 * chandrasekhar / x, (erf(y) - chandrasekhar) / x
    drift = 2 * chandrasekhar * (1.0 - tau) * exact  # vanishes at equal temperatures
    t, wt = roots_legendre(64 if degree > 16 else 48)
    t, wt = (t + 1) / 2, wt / 2
    v, wv = _composite_gauss(s * extent, s, s, order)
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
            source = (
                (4 * np.pi * mu * perturbed(x) + potentials)
                if include_local
                else potentials
            )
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
