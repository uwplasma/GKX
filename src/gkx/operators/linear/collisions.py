"""Linearized collision matrices, interpolation, and runtime application."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.collision import CollisionContext


# Every moment contraction here goes through _exact_einsum. An unpinned dot may be
# lowered to TF32 on recent NVIDIA GPUs, which breaks the conservation identities
# these matrices carry at ~1e-4. No CPU value reveals it; the operator tests do.
_exact_einsum = partial(jnp.einsum, precision=jax.lax.Precision.HIGHEST)


def parallel_electric_field_source(
    maximum_hermite_order: int,
    maximum_laguerre_order: int,
    normalized_field: jnp.ndarray,
) -> jnp.ndarray:
    r"""Return the linearized parallel-electric-field gyro-moment source.

    Frei, Ernst & Ricci (2022), equation (81), gives the force ladder
    :math:`E\sqrt{2p}N^{p-1,j}`.  Linearizing about a Maxwellian leaves only
    the ``(p, j) = (1, 0)`` source in ``dN/dt = C N + s``.  The normalized
    field is :math:`eE/(v_{Te}m_e)` in the equation's convention, including
    its sign; for electrons in a positive physical field it is positive and
    the source is negative.
    """

    if maximum_hermite_order < 1:
        raise ValueError("maximum_hermite_order must be >= 1")
    if maximum_laguerre_order < 0:
        raise ValueError("maximum_laguerre_order must be >= 0")
    field = jnp.asarray(normalized_field)
    if field.ndim != 0:
        raise ValueError("normalized_field must be a scalar")
    n_laguerre = maximum_laguerre_order + 1
    source = jnp.zeros(
        ((maximum_hermite_order + 1) * n_laguerre,),
        dtype=jnp.result_type(field, float),
    )
    return source.at[n_laguerre].set(-jnp.sqrt(2.0) * field)


def solve_driven_collision_response(
    collision_matrix: jnp.ndarray,
    source: jnp.ndarray,
    *,
    active_modes: tuple[int, ...],
) -> jnp.ndarray:
    r"""Solve the constrained steady response ``C N + source = 0``.

    ``active_modes`` removes exact collision invariants and any intentionally
    truncated moments before the dense solve.  The returned full vector is
    zero outside that subspace.  The solve remains in JAX so currents and
    transport coefficients can be differentiated with respect to collision
    coefficients, species parameters, and the applied drive.
    """

    matrix = jnp.asarray(collision_matrix)
    drive = jnp.asarray(source, dtype=jnp.result_type(matrix, source))
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("collision_matrix must be square")
    if drive.shape != (matrix.shape[0],):
        raise ValueError("source must match the collision-matrix dimension")
    if not active_modes:
        raise ValueError("active_modes must contain at least one mode")
    if len(set(active_modes)) != len(active_modes):
        raise ValueError("active_modes must be unique")
    if min(active_modes) < 0 or max(active_modes) >= matrix.shape[0]:
        raise ValueError("active_modes contains an out-of-range index")

    indices = jnp.asarray(active_modes, dtype=jnp.int32)
    reduced = matrix[indices[:, None], indices[None, :]]
    response = -jnp.linalg.solve(reduced, drive[indices])
    return jnp.zeros_like(drive).at[indices].set(response)


class _FieldPytree:
    """Flatten a frozen dataclass into its fields, in declaration order."""

    def tree_flatten(self):
        return tuple(getattr(self, f.name) for f in fields(self)), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        del aux_data
        return cls(*children)


def interpolate_collision_diagonal_table(
    bessel_argument_grid: jnp.ndarray,
    table: jnp.ndarray,
    bessel_argument: jnp.ndarray,
) -> jnp.ndarray:
    """Interpolate one equal-species vector or matrix table along its diagonal.

    ``table`` has shape ``(B, moment)`` or ``(B, output_moment, input_moment)``.
    Coefficient axes are moved before the spatial axes in the returned array.
    Values outside the tabulated interval use the nearest endpoint.
    """

    grid = jnp.asarray(bessel_argument_grid)
    coefficients = jnp.asarray(table)
    target = jnp.asarray(bessel_argument, dtype=jnp.result_type(grid, coefficients))
    if grid.ndim != 1 or int(grid.size) < 2:
        raise ValueError(
            "collision Bessel-argument grid must be one-dimensional with at least two points"
        )
    if coefficients.ndim not in {2, 3}:
        raise ValueError(
            "diagonal collision table must contain one vector or two matrix axes"
        )
    if int(coefficients.shape[0]) != int(grid.size):
        raise ValueError("diagonal collision table axis must match the grid")
    if coefficients.ndim == 3 and int(coefficients.shape[-1]) != int(
        coefficients.shape[-2]
    ):
        raise ValueError("diagonal collision matrices must be square")
    if not isinstance(grid, jax.core.Tracer):
        host_grid = np.asarray(grid)
        if not np.all(np.isfinite(host_grid)) or not np.all(np.diff(host_grid) > 0.0):
            raise ValueError(
                "collision Bessel-argument grid must be finite and strictly increasing"
            )

    clipped = jnp.clip(target, grid[0], grid[-1])
    left = jnp.clip(jnp.searchsorted(grid, clipped, side="right") - 1, 0, grid.size - 2)
    fraction = (clipped - grid[left]) / (grid[left + 1] - grid[left])
    coefficient_ndim = coefficients.ndim - 1
    weight = fraction[(...,) + (None,) * coefficient_ndim]
    interpolated = coefficients[left] + weight * (
        coefficients[left + 1] - coefficients[left]
    )
    spatial_ndim = target.ndim
    return jnp.moveaxis(
        interpolated,
        tuple(range(spatial_ndim, spatial_ndim + coefficient_ndim)),
        tuple(range(coefficient_ndim)),
    )


def apply_collision_moment_matrix(
    state: jnp.ndarray,
    matrix: jnp.ndarray,
    *,
    nu: jnp.ndarray,
    weight: jnp.ndarray | float = 1.0,
) -> jnp.ndarray:
    """Apply a dense drift-kinetic matrix in Hermite-major moment ordering."""

    value = jnp.asarray(state)
    if value.ndim not in {5, 6}:
        raise ValueError("collision state must have five or six dimensions")
    expanded = value[None, ...] if value.ndim == 5 else value
    ns, nl, nm = map(int, expanded.shape[:3])
    mode_count = nl * nm
    coefficients = jnp.asarray(matrix, dtype=jnp.result_type(value, matrix))
    spatial_shape = tuple(map(int, expanded.shape[3:]))
    static_shared = (mode_count, mode_count)
    static_species = {(1,) + static_shared, (ns,) + static_shared}
    spatial_shared = static_shared + spatial_shape
    spatial_species = {(1,) + spatial_shared, (ns,) + spatial_shared}
    if coefficients.shape == static_shared or coefficients.shape == spatial_shared:
        coefficients = coefficients[None, ...]
    if coefficients.shape not in static_species | spatial_species:
        raise ValueError(
            "collision matrix must have shape for a static or state-spatial operator, "
            "with an optional leading species axis"
        )
    coefficients = jnp.broadcast_to(coefficients, (ns,) + coefficients.shape[1:])
    packed = jnp.swapaxes(expanded, 1, 2).reshape((ns, mode_count) + expanded.shape[3:])
    applied = _exact_einsum("sij...,sj...->si...", coefficients, packed)
    result = jnp.swapaxes(applied.reshape((ns, nm, nl) + expanded.shape[3:]), 1, 2)
    real_dtype = jnp.real(expanded).dtype
    frequency = jnp.asarray(nu, dtype=real_dtype).reshape(-1)
    if frequency.size == 1:
        frequency = jnp.broadcast_to(frequency, (ns,))
    if int(frequency.size) != ns:
        raise ValueError(f"nu must have length {ns} (got {frequency.size})")
    scale = frequency[(slice(None),) + (None,) * (result.ndim - 1)]
    result = jnp.asarray(weight, dtype=real_dtype) * scale * result
    return result[0] if value.ndim == 5 else result


def apply_multispecies_collision_moment_matrix(
    state: jnp.ndarray,
    matrix: jnp.ndarray,
    *,
    weight: jnp.ndarray | float = 1.0,
) -> jnp.ndarray:
    """Apply a target/source-species collision matrix and sum source species."""

    value = jnp.asarray(state)
    if value.ndim not in {5, 6}:
        raise ValueError("collision state must have five or six dimensions")
    expanded = value[None, ...] if value.ndim == 5 else value
    ns, nl, nm = map(int, expanded.shape[:3])
    mode_count = nl * nm
    spatial_shape = tuple(map(int, expanded.shape[3:]))
    coefficients = jnp.asarray(matrix, dtype=jnp.result_type(value, matrix))
    allowed = {
        (ns, ns, mode_count, mode_count),
        (ns, ns, mode_count, mode_count) + spatial_shape,
    }
    if coefficients.shape not in allowed:
        raise ValueError(
            "multispecies collision matrix must have target/source species and "
            "square moment axes, optionally followed by the state spatial shape"
        )
    packed = jnp.swapaxes(expanded, 1, 2).reshape((ns, mode_count) + expanded.shape[3:])
    applied = _exact_einsum("stij...,tj...->si...", coefficients, packed)
    result = jnp.swapaxes(applied.reshape((ns, nm, nl) + expanded.shape[3:]), 1, 2)
    result = jnp.asarray(weight, dtype=jnp.real(expanded).dtype) * result
    return result[0] if value.ndim == 5 else result


def _landau_pair_frequency(nu: Any, density: Any, charge: Any, ns: int, dtype: Any):
    r"""Return :math:`\nu_{ab} = \nu_a n_b Z_b^2 / (n_a Z_a^2)` as ``(s, s)``.

    ``nu`` is each species' self-collision frequency; inter-species
    conservation is exact when the ``nu_a`` are mutually consistent
    (:math:`\nu_a \propto n_a Z_a^4 / (m_a^{1/2} T_a^{3/2})`).
    """

    rate = jnp.broadcast_to(jnp.asarray(nu, dtype=dtype).reshape(-1), (ns,))
    weight = jnp.broadcast_to(
        jnp.asarray(density, dtype=dtype).reshape(-1)
        * jnp.asarray(charge, dtype=dtype).reshape(-1) ** 2,
        (ns,),
    )
    return rate[:, None] * weight[None, :] / weight[:, None]


_HIGHEST = jax.lax.Precision.HIGHEST
# Largest slot count ``k = s Nl Nm`` applied as one dense matrix. Measured in
# float32, rebuild included: on one A4000 at 49 x 96 x 48 points the dense
# product is 6.4x faster than the blocks at k = 32, 5.8x at 72, 2.4x at 768,
# 1.6x at 1536 (25 x 48 x 48 points) and within 4% at 2048; on a 36-core CPU
# at 33 x 64 x 48 points it is 4.2x to 6.7x faster for k = 32 to 256 and 4.3x
# at 768.
DENSE_LANDAU_SLOTS = 1536


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LandauBlocks:
    """Block-sparse factors of the linearized Landau operator, ``T B T^T``.

    ``T`` (Hermite-Laguerre to Legendre-Sonine) is block diagonal in the degree
    ``p + 2j`` and ``B`` in the Legendre index ``l``, so the dense product is
    replaced by small batched ones: 4.1x fewer flops at ``(Nl, Nm) = (16, 48)``.
    Blocks of similar size share one padded batch; padded indices point at one
    extra zero row. ``*_diagonal`` hold the per-pair diagonal of the dense
    operator for preconditioners.
    """

    transform_rows: tuple  # per batch (blocks, R) Hermite-Laguerre indices
    transform_cols: tuple  # per batch (blocks, C) Legendre-Sonine indices
    transform: tuple  # per batch (blocks, R, C)
    block_index: tuple  # per batch (blocks, K) Legendre-Sonine indices
    block_test: tuple  # per batch (s, s, blocks, K, K)
    block_field: tuple  # per batch (s, s, blocks, K, K)
    test_diagonal: Any  # (s, s, n)
    field_diagonal: Any  # (s, s, n)
    sonine_count: int  # Legendre-Sonine functions, static

    def tree_flatten(self):
        return tuple(getattr(self, f.name) for f in fields(self))[
            :-1
        ], self.sonine_count

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, aux_data)

    def diagonal(self, **frequencies: Any) -> jnp.ndarray:
        """Return the ``(s, n)`` diagonal of the assembled operator."""

        ns = int(self.test_diagonal.shape[0])
        pair = _landau_pair_frequency(
            ns=ns, dtype=self.test_diagonal.dtype, **frequencies
        )[..., None]
        own = jnp.arange(ns)
        return (
            jnp.sum(pair * self.test_diagonal, axis=1)
            + (pair * self.field_diagonal)[own, own]
        )

    def apply(self, hamiltonian: jnp.ndarray, **frequencies: Any) -> jnp.ndarray:
        """Apply the operator to the ``(s, l, m, ...)`` response ``H``.

        With ``k = s Nl Nm`` velocity slots, the blocks applied to the ``k``
        unit vectors give the dense ``k x k`` operator, and one real matrix
        product applies it at every point. That is faster than the batched
        block products while ``k <= DENSE_LANDAU_SLOTS`` (see there) and there
        are more points than slots. The matrix is rebuilt on every call rather
        than cached: building it is one block application to ``k`` columns,
        ``k / points`` of the work on the state, and the frequencies it
        depends on may be traced.
        """

        state = jnp.asarray(hamiltonian)
        ns, nl, nm = map(int, state.shape[:3])
        k = ns * nl * nm
        if k > DENSE_LANDAU_SLOTS or k >= int(np.prod(state.shape[3:])):
            return self._apply_blocks(state, **frequencies)
        dtype = jnp.real(state).dtype
        unit = jnp.eye(k, dtype=dtype).reshape(ns, nl, nm, k)
        dense = self._apply_blocks(unit, **frequencies).reshape(k, k)

        def product(part: jnp.ndarray) -> jnp.ndarray:
            flat = part.reshape(k, -1)
            return jnp.matmul(dense, flat, precision=_HIGHEST).reshape(state.shape)

        if jnp.iscomplexobj(state):  # two real products, as in the block path
            return jax.lax.complex(product(state.real), product(state.imag))
        return product(state)

    def _apply_blocks(self, state: jnp.ndarray, **frequencies: Any) -> jnp.ndarray:
        """The batched block products ``T B T^T`` on a ``(s, l, m, ...)`` array."""

        ns, nl, nm = map(int, state.shape[:3])
        dtype = jnp.real(state).dtype
        # Real and imaginary parts as two real products; XLA otherwise promotes
        # the real factors and does four (1.7x slower in float64 on GPU).
        parts = (
            jnp.stack([state.real, state.imag], -1)
            if jnp.iscomplexobj(state)
            else state
        )
        flat = jnp.swapaxes(parts, 1, 2).reshape(ns, nl * nm, -1)
        flat = jnp.pad(flat, ((0, 0), (0, 1), (0, 0)))
        sonine = jnp.zeros((ns, self.sonine_count + 1, flat.shape[-1]), dtype)
        for rows, cols, matrix in zip(
            self.transform_rows, self.transform_cols, self.transform
        ):
            values = _exact_einsum(
                "brc,sbrp->sbcp", matrix.astype(dtype), flat[:, rows]
            )
            sonine = sonine.at[:, cols].add(values)
        pair = _landau_pair_frequency(ns=ns, dtype=dtype, **frequencies)
        eye = jnp.eye(ns, dtype=dtype)
        mixed = jnp.zeros_like(sonine)
        for index, test, field in zip(
            self.block_index, self.block_test, self.block_field
        ):
            weights = pair[:, :, None, None, None]
            operator = (
                weights * field.astype(dtype)
                + eye[:, :, None, None, None]
                * jnp.sum(weights * test.astype(dtype), axis=1)[:, None]
            )
            mixed = mixed.at[:, index].set(
                _exact_einsum("stbkq,tbqp->sbkp", operator, sonine[:, index])
            )
        result = jnp.zeros_like(flat)
        for rows, cols, matrix in zip(
            self.transform_rows, self.transform_cols, self.transform
        ):
            values = _exact_einsum(
                "brc,sbcp->sbrp", matrix.astype(dtype), mixed[:, cols]
            )
            result = result.at[:, rows].add(values)
        result = jnp.swapaxes(
            result[:, :-1].reshape((ns, nm, nl) + parts.shape[3:]), 1, 2
        )
        if jnp.iscomplexobj(state):
            return jax.lax.complex(result[..., 0], result[..., 1])
        return result


def apply_linearized_landau(
    hamiltonian: jnp.ndarray, blocks: LandauBlocks, **frequencies: Any
) -> jnp.ndarray:
    """Apply the linearized Landau operator (see :class:`LandauBlocks`)."""

    return blocks.apply(hamiltonian, **frequencies)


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
    """Interpolate collision matrices onto a scalar or spatial ``kperp`` field."""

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

        def interpolate_target_pairs(pair_tables: jnp.ndarray, values: jnp.ndarray):
            return jax.vmap(lambda t: interpolate_one(t, values))(pair_tables)

        if target.ndim == 0:
            return jax.vmap(lambda p: interpolate_target_pairs(p, target))(table)
        if int(target.shape[0]) != species_count:
            raise ValueError(
                "multispecies collision table requires scalar kperp or a "
                "target-species-leading kperp field"
            )
        return jax.vmap(interpolate_target_pairs)(table, target)
    if target.ndim == 0:
        return jax.vmap(lambda t: interpolate_one(t, target))(table)
    if int(target.shape[0]) != species_count:
        raise ValueError(
            "species collision table requires scalar kperp or a species-leading kperp field"
        )
    return jax.vmap(interpolate_one)(table, target)


def _chandrasekhar_safe(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(G(y), erf(y) - G(y))`` without cancellation at small ``y``."""

    from scipy.special import erf

    values = np.asarray(y, dtype=float)
    small = values < 1.0e-3
    safe = np.where(small, 1.0, values)
    g_std = (erf(safe) - 2.0 * safe * np.exp(-(safe**2)) / np.sqrt(np.pi)) / (
        2.0 * safe**2
    )
    y2, pref = values * values, (2.0 / np.sqrt(np.pi)) * values
    g_small = pref * (1.0 / 3.0 - y2 * (1.0 / 5.0 - y2 * (1.0 / 14.0 - y2 / 54.0)))
    eg_small = pref * (2.0 / 3.0 - y2 * (2.0 / 15.0 - y2 * (2.0 / 70.0 - y2 / 216.0)))
    return np.where(small, g_small, g_std), np.where(small, eg_small, erf(safe) - g_std)


def _bessel_table(z: jnp.ndarray, orders: int, size: int) -> jnp.ndarray:
    """``J_m(z)`` for ``m < orders`` from the Jacobi-Anger series of ``exp(i z sin t)``."""

    angle = 2 * jnp.pi * jnp.arange(size) / size
    series = jnp.fft.fft(jnp.exp(1j * z[..., None] * jnp.sin(angle)), axis=-1) / size
    return jnp.real(series[..., :orders])
