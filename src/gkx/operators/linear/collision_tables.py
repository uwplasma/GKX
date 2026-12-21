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
    _FieldPytree,
    apply_multispecies_collision_moment_matrix,
    interpolate_collision_diagonal_table,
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


@lru_cache(maxsize=8)
def finite_wavelength_test_kernel(nl: int, nm: int) -> np.ndarray:
    """Return ``K``, the exact b-coefficient of the gyrokinetic test part."""

    from scipy.special import erf, roots_legendre

    degree = (nm - 1) + 2 * (nl - 1)
    x, wx = _composite_gauss(np.sqrt(4.0 * degree + 120.0), 1.0, 1.0)
    xi, wxi = roots_legendre(degree + 4)
    radius, cosine = np.meshgrid(x, xi, indexing="ij")
    par, perp = radius * cosine, radius**2 * (1.0 - cosine**2)
    chandrasekhar = (
        erf(radius) - 2 * radius * np.exp(-(radius**2)) / np.sqrt(np.pi)
    ) / (2 * radius**2)
    d_par = chandrasekhar / radius
    d_perp = (erf(radius) - chandrasekhar) / (2 * radius)
    kernel = d_perp * (1 + cosine**2) + d_par * (1 - cosine**2)
    hermite = _hermite_values(par, nm) * np.exp(-0.5 * par**2)
    laguerre = _laguerre_values(perp, nl, damped=True)
    basis = (hermite[:, None] * laguerre[None, :]).reshape(nl * nm, -1)
    basis = basis * _moment_sign(nl, nm)[:, None]
    weight = 2 * np.pi**-0.5 * (wx[:, None] * x[:, None] ** 2 * wxi[None, :] * kernel)
    return -(basis * weight.ravel()) @ basis.T


def _landau_local_field_blocks(degree: int) -> list[np.ndarray]:
    """Like-species Legendre-Sonine blocks of the local field term ``4 pi F_M f``."""

    x, w = _composite_gauss(np.sqrt(4.0 * degree + 120.0), 1.0, 1.0)
    blocks = []
    for l in range(degree + 1):  # noqa: E741
        radial = _sonine_radial(x, l, (degree - l) // 2 + 1)[0]
        weight = 4 * np.pi / (2 * l + 1) * w * x**2 * np.exp(-(x**2)) * 4 / np.pi**2
        blocks.append(np.einsum("x,kx,qx->kq", weight, radial, radial))
    return blocks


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
def _finite_wavelength_field_factors(
    nl: int, nm: int, degree: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(local, y, A, G)`` of the field part at Sonine-harmonic ``degree``.

    ``local`` is the b-independent local term in the Hermite-Laguerre box.
    The nonlocal part is ``sum_m c_m v_m^T G_m v_m`` with
    ``v_m[n, j] = sum_g A[m, n, j, g] J_m(B sqrt(y_g))``; ``c_0 = 1`` and
    ``c_m = 2`` otherwise, as ``+m`` and ``-m`` contribute equally.
    """

    from scipy.special import roots_hermite, roots_laguerre

    n_radial = degree // 2 + 1
    _, _, field = _landau_parts(1, degree + 1, 1.0, 1.0, True)
    labels = np.asarray(_hermite_laguerre_to_legendre_sonine(1, degree + 1)[1])
    local = _landau_local_field_blocks(degree)
    nonlocal_blocks = [
        field[np.ix_(labels == ell, labels == ell)] - local[ell]
        for ell in range(degree + 1)
    ]

    # Rotation between the cylindrical and Sonine-harmonic bases of each m:
    # Gauss rules exact for the polynomial degree 2 * degree of the overlaps.
    t, wt = roots_hermite(degree + 2)
    y, wy = roots_laguerre(degree // 2 + 2)
    par, perp2 = np.meshgrid(t, y, indexing="ij")
    weight = np.outer(wt * np.exp(t**2), wy * np.exp(y)) / np.sqrt(np.pi)
    perp = np.sqrt(perp2)
    solid = _solid_harmonics(par, perp, degree)
    hermite = _hermite_values(par, nm) * np.exp(-0.5 * par**2)
    sonine = [
        _sonine_norm(ell, np.arange((degree - ell) // 2 + 1))[:, None, None]
        * _laguerre_values(par**2 + perp2, (degree - ell) // 2 + 1, ell + 0.5, True)
        * np.sqrt(4 * np.pi / (2 * ell + 1))
        for ell in range(degree + 1)
    ]
    G = np.zeros((degree + 1, nm, n_radial, nm, n_radial))
    for m in range(degree + 1):
        radial = _cylindrical_radial(perp2, m, n_radial)  # (n, t, y)
        cylinder = hermite[:, None] * radial[None]  # (p, n, t, y)
        for p in range(nm):
            cylinder[p, max(0, (degree - m - p) // 2 + 1) :] = 0.0
        weighted = cylinder * weight  # (p, n, t, y)
        for ell in range(m, degree + 1):
            # Overlap (k, p, n) and its contraction with the block, as BLAS products.
            o = np.tensordot(sonine[ell] * solid[ell, m], weighted, ([1, 2], [2, 3]))
            G[m] += np.tensordot(o, np.tensordot(nonlocal_blocks[ell], o, 1), (0, 0))

    # Box local term: the drift-kinetic local blocks in the box's Legendre-Sonine map.
    transform, box_labels = _hermite_laguerre_to_legendre_sonine(nl, nm)
    box_degree = (nm - 1) + 2 * (nl - 1)
    box_local = _landau_local_field_blocks(box_degree)
    block = np.zeros((len(box_labels), len(box_labels)))
    box_labels_arr = np.asarray(box_labels)
    for l in range(box_degree + 1):  # noqa: E741
        index = np.flatnonzero(box_labels_arr == l)
        block[np.ix_(index, index)] = box_local[l]
    signed = transform * _moment_sign(nl, nm)[:, None]
    local_box = signed @ block @ signed.T

    # Gauss-Laguerre rule for the J_m overlaps, with weights folded into A.
    y_nodes, y_weights = roots_laguerre(degree // 2 + 40)
    lag = (
        _laguerre_values(y_nodes, nl, damped=True) * ((-1.0) ** np.arange(nl))[:, None]
    )
    scaled = y_weights * np.exp(y_nodes)
    A = np.stack(
        [
            np.einsum(
                "ng,jg,g->njg",
                _cylindrical_radial(y_nodes, m, n_radial),
                lag,
                scaled,
            )
            for m in range(degree + 1)
        ]
    )
    for array in (local_box, y_nodes, A, G):
        array.setflags(write=False)
    return local_box, y_nodes, A, G


def _bessel_table(z: jnp.ndarray, orders: int, size: int) -> jnp.ndarray:
    """``J_m(z)`` for ``m < orders`` from the Jacobi-Anger series of ``exp(i z sin t)``.

    The trapezoidal rule on ``size`` points aliases ``J_m`` with ``J_{size-m}``,
    which is negligible once ``size > orders + max(z) + 32``.
    """

    angle = 2 * jnp.pi * jnp.arange(size) / size
    series = jnp.fft.fft(jnp.exp(1j * z[..., None] * jnp.sin(angle)), axis=-1) / size
    return jnp.real(series[..., :orders])


def finite_wavelength_coulomb_matrices(
    b: jnp.ndarray,
    nl: int,
    nm: int,
    *,
    maximum_bessel_argument: float | None = None,
) -> jnp.ndarray:
    r"""Gyrokinetic like-species Coulomb matrices at every point of ``b``.

    Returns ``C(b)`` with shape ``(Nl*Nm, Nl*Nm) + b.shape`` in Hermite-major
    order, signed-Laguerre convention, and GKX's collision frequency (at
    ``b = 0`` it is the drift-kinetic Landau matrix). ``b = k_perp^2 rho^2``.

    The field part is expanded to the degree that resolves the largest
    ``B = sqrt(2 b)`` up to :data:`FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT`
    (``B_c``); with a traced ``b`` the degree follows
    ``maximum_bessel_argument`` (default ``B_c``). Beyond ``B_c`` the nonlocal
    field part decays like ``1/B^2`` and is taken as its value at ``B_c``
    times ``(B_c/B)^2``, next to the exact test part and local term. Points
    between a smaller ``maximum_bessel_argument`` and ``B_c`` are unresolved
    and return NaN, with a NaN derivative. Value and derivative in ``b`` are
    exact at ``b = 0``.
    """

    values = jnp.asarray(b)
    real = jnp.result_type(values, float)
    values = values.astype(real)
    cap = FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT
    if maximum_bessel_argument is None:
        if isinstance(values, jax.core.Tracer):
            maximum_bessel_argument = cap
            resolved = 0.5 * cap**2
        else:
            # Compare in b: sqrt(2 b)**2 / 2 can round below b.
            largest = float(np.max(np.asarray(values), initial=0.0))
            resolved = min(max(largest, 0.0), 0.5 * cap**2)
            maximum_bessel_argument = float(np.sqrt(2.0 * resolved))
    else:
        resolved = 0.5 * maximum_bessel_argument**2
    degree = finite_wavelength_coulomb_degree(nl, nm, maximum_bessel_argument)
    test, field = linearized_landau_pair_matrices(nl, nm)
    kernel = finite_wavelength_test_kernel(nl, nm)
    local, y_nodes, A, G = _finite_wavelength_field_factors(nl, nm, degree)
    size = 2 ** int(
        np.ceil(np.log2(degree + 33 + maximum_bessel_argument * np.sqrt(y_nodes[-1])))
    )
    weights = jnp.asarray(np.where(np.arange(degree + 1) == 0, 1.0, 2.0), dtype=real)
    A_j, G_j = jnp.asarray(A, dtype=real), jnp.asarray(G, dtype=real)
    root_y = jnp.asarray(np.sqrt(y_nodes), dtype=real)
    n = nl * nm
    precision = jax.lax.Precision.HIGHEST

    def contract(left: jnp.ndarray, right: jnp.ndarray) -> jnp.ndarray:
        out = jnp.einsum(
            "m,Pmnj,mpnqo,Pmok->Ppjqk", weights, left, G_j, right, precision=precision
        )
        return out.reshape(left.shape[0], n, n)

    def nonlocal_chunk(argument: jnp.ndarray) -> jnp.ndarray:
        j = _bessel_table(argument[:, None] * root_y, degree + 1, size)  # (P, g, m)
        v = jnp.einsum("mnjg,Pgm->Pmnj", A_j, j, precision=precision)
        return contract(v, v)

    def nonlocal_of_bessel(argument: jnp.ndarray) -> jnp.ndarray:
        chunks = argument.reshape(-1, _FINITE_WAVELENGTH_CHUNK)
        return jax.lax.map(nonlocal_chunk, chunks).reshape(-1, n, n)

    # d/db at b = 0: J_0(B r) = 1 - b r^2/2 and J_1(B r)^2 = b r^2/2 to first
    # order (B^2 = 2 b, r^2 = y); m >= 2 enters at O(b^m).
    v0 = A_j[0].sum(-1)
    dv0 = -0.5 * (A_j[0] * jnp.asarray(y_nodes, dtype=real)).sum(-1)
    a1 = (A_j[1] * root_y).sum(-1)

    def pair(left, block, right):
        return jnp.einsum("nj,pnqo,ok->pjqk", left, block, right, precision=precision)

    slope = (
        pair(dv0, G_j[0], v0) + pair(v0, G_j[0], dv0) + pair(a1, G_j[1], a1)
    ).reshape(n, n)

    @jax.custom_jvp
    def nonlocal_of_b(flat_b: jnp.ndarray) -> jnp.ndarray:
        return nonlocal_of_bessel(jnp.sqrt(2.0 * flat_b))

    @nonlocal_of_b.defjvp
    def _nonlocal_jvp(primals, tangents):
        (flat_b,), (flat_db,) = primals, tangents
        bessel = jnp.sqrt(2.0 * flat_b)
        value, d_bessel = jax.jvp(
            nonlocal_of_bessel, (bessel,), (jnp.ones_like(bessel),)
        )
        # dN/db = (dN/dB) / B, whose limit at B -> 0 is the analytic slope.
        small = (bessel < 1.0e-5)[:, None, None]
        per_b = jnp.where(
            small, slope, d_bessel / jnp.where(small, 1.0, bessel[:, None, None])
        )
        return value, per_b * flat_db[:, None, None]

    flat = values.reshape(-1)
    count = int(flat.size)
    padded = -count % _FINITE_WAVELENGTH_CHUNK
    flat = jnp.concatenate([flat, jnp.zeros((padded,), dtype=real)])
    inside = (flat >= 0.0) & (flat <= resolved)
    beyond = (flat > 0.5 * cap**2) & (maximum_bessel_argument >= cap)
    # Unresolved points get NaN times b, so their derivative is NaN too; where,
    # not clip, keeps the derivative at the end points one-sided.
    unresolved = jnp.where(inside | beyond, 0.0, jnp.nan)
    scale = (
        jnp.where(
            inside, 1.0, jnp.where(beyond, resolved / jnp.where(beyond, flat, 1.0), 0.0)
        )
        + unresolved * flat
    )
    nonlocal_part = nonlocal_of_b(jnp.where(inside, flat, resolved))
    matrices = (
        jnp.asarray(test + local, dtype=real)
        + flat[:, None, None] * jnp.asarray(kernel, dtype=real)
        + scale[:, None, None] * nonlocal_part
    )[:count]
    return jnp.moveaxis(matrices, 0, -1).reshape((n, n) + values.shape)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class FiniteWavelengthCoulombOperator:
    r"""Gyrokinetic like-species Coulomb operator acting on ``H``.

    The test part is the drift-kinetic one plus ``b K``, exact at every
    ``b``; the field part is evaluated at each point's ``b`` (see
    :func:`finite_wavelength_coulomb_matrices`). :meth:`bind` evaluates the
    matrices once for a cache, which the time integrators do before stepping;
    an unbound operator evaluates them on every call.
    """

    pair_frequency: jnp.ndarray
    nl: int = 2
    nm: int = 4
    matrices: jnp.ndarray | None = None

    def tree_flatten(self):
        return (self.pair_frequency, self.matrices), (self.nl, self.nm)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(children[0], *aux_data, matrices=children[1])

    def _species_b(self, cache: Any) -> jnp.ndarray:
        b = jnp.asarray(cache.b)
        if b.ndim < 1 or int(b.shape[0]) != 1:
            raise ValueError(
                "coulomb_finite_kperp is a like-species operator: b must have one "
                "species axis"
            )
        return b[0]

    def bind(self, cache: Any) -> "FiniteWavelengthCoulombOperator":
        """Evaluate the matrices at the cache's ``b`` once."""

        if self.matrices is not None:
            return self
        matrices = finite_wavelength_coulomb_matrices(
            self._species_b(cache), self.nl, self.nm
        )
        return dataclasses.replace(self, matrices=matrices)

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        """Apply ``pair_frequency * C(b)`` to the post-field Hamiltonian."""

        state = jnp.asarray(context.hamiltonian)
        if (1 if state.ndim == 5 else int(state.shape[0])) != 1:
            raise ValueError("coulomb_finite_kperp requires one species")
        expanded = state if state.ndim == 5 else state[0]
        if tuple(expanded.shape[:2]) != (self.nl, self.nm):
            raise ValueError(
                f"coulomb_finite_kperp was built for (Nl, Nm) = ({self.nl}, "
                f"{self.nm}), but the state has {tuple(expanded.shape[:2])}"
            )
        matrices = self.matrices
        if matrices is None:
            matrices = finite_wavelength_coulomb_matrices(
                self._species_b(context.cache), self.nl, self.nm
            )
        frequency = jnp.asarray(self.pair_frequency)
        if frequency.shape != (1, 1):
            raise ValueError("pair_frequency must have shape (1, 1)")
        return apply_multispecies_collision_moment_matrix(
            state, (frequency[0, 0] * matrices)[None, None]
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
    r"""Build the gyrokinetic (finite-Larmor-radius) Coulomb operator for one species.

    The exact gyroaveraged linearized Landau operator (Frei et al. 2021,
    arXiv:2104.11480, equations 3.47-3.50) in the ``(Nl, Nm)`` Hermite-Laguerre
    basis, at any resolution. ``pair_frequency`` is the like-species scaling
    :math:`n Z^4/(m^{1/2} T^{3/2})`. A multi-species request is refused.
    """

    density_s = jnp.atleast_1d(jnp.asarray(density))
    mass_s = jnp.atleast_1d(jnp.asarray(mass, dtype=jnp.result_type(density_s, float)))
    temperature_s = jnp.atleast_1d(
        jnp.asarray(temperature, dtype=jnp.result_type(density_s, mass_s, float))
    )
    if mass_s.shape != density_s.shape or temperature_s.shape != density_s.shape:
        raise ValueError("density, mass, and temperature must have equal length")
    for value, name in (
        (density_s, "density"),
        (mass_s, "mass"),
        (temperature_s, "temperature"),
    ):
        if not isinstance(value, jax.core.Tracer) and np.any(np.asarray(value) <= 0.0):
            raise ValueError(f"{name} must be positive")
    if int(density_s.size) != 1:
        raise ValueError(
            "coulomb_finite_kperp is a like-species operator, but "
            f"{int(density_s.size)} species were given; use "
            "collision_operator='sugama' or 'improved_sugama' for multispecies runs"
        )
    if nl < 1 or nm < 1:
        raise ValueError("Nl and Nm must be positive")
    dtype = jnp.result_type(density_s, mass_s, temperature_s, float)
    charge_s = jnp.ones_like(density_s, dtype=dtype)
    if charge is not None:
        charge_s = jnp.atleast_1d(jnp.asarray(charge, dtype=dtype))
        if charge_s.shape != density_s.shape:
            raise ValueError(
                "density, mass, temperature, and charge must have equal length"
            )
        if not isinstance(charge_s, jax.core.Tracer) and np.any(
            np.asarray(charge_s) == 0.0
        ):
            raise ValueError("charge must be nonzero")
    frequency = (
        density_s[0]
        * charge_s[0] ** 4
        / (jnp.sqrt(mass_s[0]) * temperature_s[0] ** 1.5)
    )
    return FiniteWavelengthCoulombOperator(
        jnp.reshape(frequency, (1, 1)).astype(dtype), int(nl), int(nm)
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class TabulatedMultispeciesCollisionOperator(_FieldPytree):
    """Finite-wavelength target/source collision matrices on a kperp grid.

    The table contains fully assembled collision-frequency-weighted blocks with
    shape ``(target, source, kperp, moment, moment)``. The runtime derives each
    target species' normalized ``kperp`` from ``sqrt(cache.b)`` and keeps the
    interpolation and matrix application inside JAX.
    """

    kperp_grid: jnp.ndarray
    matrices: jnp.ndarray

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        """Interpolate and apply the table to the post-field Hamiltonian."""

        table = jnp.asarray(self.matrices)
        if table.ndim != 5:
            raise ValueError(
                "tabulated multispecies collision matrices must have target, "
                "source, kperp, and two moment axes"
            )
        kperp = jnp.sqrt(jnp.maximum(jnp.asarray(context.cache.b), 0.0))
        matrix = interpolate_collision_moment_matrix(self.kperp_grid, table, kperp)
        return apply_multispecies_collision_moment_matrix(context.hamiltonian, matrix)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class EqualSpeciesFiniteWavelengthSugamaOperator(_FieldPytree):
    r"""Finite-wavelength original/improved-Sugama tables for one species.

    The tabulated test and field matrices implement Frei et al. (2021),
    equations (3.72) and (3.79), optionally augmented by the improved field
    correction of Frei, Ernst & Ricci (2022), on the post-field nonadiabatic
    response :math:`H`. Unlike the Coulomb table, these models have no
    separately tabulated electrostatic polarization vectors.
    """

    bessel_argument_grid: jnp.ndarray
    pair_frequency: jnp.ndarray
    test_table: jnp.ndarray
    field_table: jnp.ndarray

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        """Interpolate and apply the equal-species original-Sugama matrix."""

        state = jnp.asarray(context.hamiltonian)
        species_count = 1 if state.ndim == 5 else int(state.shape[0])
        if species_count != 1:
            raise ValueError(
                "equal-species finite-wavelength Sugama tables require one species"
            )
        bessel_argument = jnp.sqrt(2.0 * jnp.maximum(jnp.asarray(context.cache.b), 0.0))
        if bessel_argument.ndim < 1 or int(bessel_argument.shape[0]) != 1:
            raise ValueError("collision Bessel argument must have one species axis")
        test, field = (
            interpolate_collision_diagonal_table(
                self.bessel_argument_grid, table, bessel_argument[0]
            )
            for table in (self.test_table, self.field_table)
        )
        frequency = jnp.asarray(self.pair_frequency)
        if frequency.shape != (1, 1):
            raise ValueError("pair_frequency must have shape (1, 1)")
        matrix = (frequency[0, 0] * (test + field))[None, None, ...]
        return apply_multispecies_collision_moment_matrix(state, matrix)


def interpolate_collision_moment_matrix(
    kperp_grid: jnp.ndarray,
    matrices: jnp.ndarray,
    kperp: jnp.ndarray,
) -> jnp.ndarray:
    """Interpolate collision matrices onto a scalar or spatial ``kperp`` field.

    ``matrices`` may contain one shared table, one table per species, or one
    table per ordered target/source species pair. Their respective shapes are
    ``(kperp, modes, modes)``, ``(species, kperp, modes, modes)``, and
    ``(target, source, kperp, modes, modes)``. Values outside the tabulated
    interval use the nearest endpoint. The coefficient grid is validated on
    the host; interpolation and its derivative with respect to ``kperp``
    remain in JAX.
    """

    grid = jnp.asarray(kperp_grid)
    table = jnp.asarray(matrices)
    target = jnp.asarray(kperp, dtype=jnp.result_type(grid, table))
    if grid.ndim != 1 or int(grid.size) < 2:
        raise ValueError(
            "collision kperp grid must be one-dimensional with at least two points"
        )
    if table.ndim not in {3, 4, 5}:
        raise ValueError(
            "collision table must have shape (kperp, modes, modes) or "
            "(species, kperp, modes, modes), optionally with separate "
            "target/source species axes"
        )
    grid_axis = table.ndim - 3
    if int(table.shape[grid_axis]) != int(grid.size):
        raise ValueError("collision table kperp axis must match the coefficient grid")
    if int(table.shape[-1]) != int(table.shape[-2]):
        raise ValueError("collision table matrices must be square")
    if not isinstance(grid, jax.core.Tracer):
        host_grid = np.asarray(grid)
        if not np.all(np.isfinite(host_grid)) or not np.all(np.diff(host_grid) > 0.0):
            raise ValueError(
                "collision kperp grid must be finite and strictly increasing"
            )

    def interpolate_one(species_table: jnp.ndarray, values: jnp.ndarray) -> jnp.ndarray:
        clipped = jnp.clip(values, grid[0], grid[-1])
        left = jnp.clip(
            jnp.searchsorted(grid, clipped, side="right") - 1, 0, grid.size - 2
        )
        fraction = (clipped - grid[left]) / (grid[left + 1] - grid[left])
        interpolated = species_table[left] + fraction[..., None, None] * (
            species_table[left + 1] - species_table[left]
        )
        return jnp.moveaxis(interpolated, (-2, -1), (0, 1))

    if table.ndim == 3:
        return interpolate_one(table, target)
    species_count = int(table.shape[0])
    if table.ndim == 5:
        if int(table.shape[1]) != species_count:
            raise ValueError(
                "multispecies collision table must have equal target/source axes"
            )

        def interpolate_target_pairs(
            pair_tables: jnp.ndarray, values: jnp.ndarray
        ) -> jnp.ndarray:
            return jax.vmap(lambda pair_table: interpolate_one(pair_table, values))(
                pair_tables
            )

        if target.ndim == 0:
            return jax.vmap(lambda pairs: interpolate_target_pairs(pairs, target))(
                table
            )
        if int(target.shape[0]) != species_count:
            raise ValueError(
                "multispecies collision table requires scalar kperp or a "
                "target-species-leading kperp field"
            )
        return jax.vmap(interpolate_target_pairs)(table, target)
    if target.ndim == 0:
        return jax.vmap(lambda species_table: interpolate_one(species_table, target))(
            table
        )
    if int(target.shape[0]) != species_count:
        raise ValueError(
            "species collision table requires scalar kperp or a species-leading kperp field"
        )
    return jax.vmap(interpolate_one)(table, target)


def collision_operator_from_config(
    name: str,
    *,
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
    nu: jnp.ndarray | float = 1.0,
    nl: int = 2,
    nm: int = 4,
) -> CollisionOperator | None:
    """Resolve a TOML ``collision_operator`` name to a solver collision operator.

    ``"none"``, ``"lenard_bernstein"``, ``"landau"``, ``"sugama"``,
    and ``"improved_sugama"`` return ``None``: the linear
    RHS applies them from the cache at any ``(Nl, Nm)``. ``"coulomb_finite_kperp"``
    builds the gyrokinetic Coulomb operator (Frei et al. 2021) for the run's
    ``(nl, nm)``, which replaces the built-in term and runs on the fixed-step
    integrator. ``density``/``mass``/``temperature`` are the per-species
    normalizations and ``nu`` the collisionality that scales the operator.
    """

    key = name.strip().lower()
    if key in BUILTIN_COLLISION_OPERATORS:
        return None
    if key != "coulomb_finite_kperp":
        raise ValueError(
            f"collision_operator must be one of {COLLISION_OPERATOR_NAMES}"
        )
    finite = build_finite_wavelength_coulomb_operator(
        density, mass, temperature, nl, nm
    )
    scale = jnp.asarray(nu, dtype=finite.pair_frequency.dtype)
    if scale.ndim > 1:
        raise ValueError("nu must be a scalar or a per-species vector")
    if scale.ndim == 1 and int(scale.size) != 1:
        raise ValueError("coulomb_finite_kperp requires a single-species nu")
    return dataclasses.replace(finite, pair_frequency=jnp.reshape(scale, (1, 1)))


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
