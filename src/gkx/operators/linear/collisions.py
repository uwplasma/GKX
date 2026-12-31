"""Linearized collision matrices, interpolation, and runtime application."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields
from functools import lru_cache, partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12

from gkx.operators.collision import CollisionContext, CollisionOperator
from gkx.operators.linear.params import (
    BUILTIN_COLLISION_OPERATORS,
    COLLISION_OPERATOR_NAMES,
)


# Every moment contraction here goes through _exact_einsum. An unpinned dot may be
# lowered to TF32 on recent NVIDIA GPUs, which breaks the conservation identities
# these matrices carry at ~1e-4. No CPU value reveals it; the operator tests do.
_exact_einsum = partial(jnp.einsum, precision=jax.lax.Precision.HIGHEST)


def reconstruct_finite_wavelength_field_matrix(
    coeffs: jnp.ndarray, scale: jnp.ndarray, offset: jnp.ndarray
) -> jnp.ndarray:
    """Reconstruct dense field matrix ``(nm*nl, nm*nl) + spatial`` from three-term factors."""

    if scale.ndim == 4:
        return jax.vmap(jax.vmap(reconstruct_finite_wavelength_field_matrix))(
            coeffs, scale, offset
        )
    nm, _, nl, _ = coeffs.shape[:4]
    p, q = np.indices((nm, nm))
    dense = jnp.einsum(
        "tpq,pqtab...->paqb...",
        jnp.stack([scale, scale * offset, scale * offset * offset]),
        coeffs[(p + q) // 2],
        precision=jax.lax.Precision.HIGHEST,
    )
    return dense.reshape((nm * nl, nm * nl) + coeffs.shape[4:])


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

    def apply(
        self,
        hamiltonian: jnp.ndarray,
        *,
        moments: tuple | None = None,
        **frequencies: Any,
    ) -> jnp.ndarray:
        """Apply the operator to the ``(s, l, m, ...)`` response ``H``.

        The rotationally invariant Landau/Sugama operator conserves Hermite
        parity ``m % 2``, so the dense matrix splits into two independent
        even/odd parity blocks. When ``moments`` is given, only each species'
        kept ``(Nl_s, Nm_s)`` slots enter the input columns and output rows;
        species with concrete ``nu == 0`` skip output rows entirely. The dense
        parity blocks are built from the active input columns while their count
        stays within ``DENSE_LANDAU_SLOTS`` and below the spatial point count.
        """

        state = jnp.asarray(hamiltonian)
        ns, nl, nm = map(int, state.shape[:3])
        k = ns * nl * nm
        nu = frequencies.get("nu")
        if nu is not None and not isinstance(nu, jax.core.Tracer):
            nu_host = np.broadcast_to(np.asarray(nu).reshape(-1), (ns,))
            active_out = [s for s in range(ns) if nu_host[s] != 0.0]
            if not active_out:
                return jnp.zeros_like(state)
        else:
            active_out = list(range(ns))
        in_p, out_p = _landau_parity_slots(ns, nl, nm, moments, active_out)
        active_pars = [par for par in (0, 1) if in_p[par].size and out_p[par].size]
        if not active_pars:
            return jnp.zeros_like(state)
        k_in = sum(int(in_p[par].size) for par in active_pars)
        if k_in > DENSE_LANDAU_SLOTS or k_in >= int(np.prod(state.shape[3:])):
            if moments is not None:
                state = _mask_species_moments(state, moments)
            out = self._apply_blocks(state, **frequencies)
            return _mask_species_moments(out, moments) if moments is not None else out
        dtype = jnp.real(state).dtype
        in_all = np.concatenate([in_p[par] for par in active_pars])
        unit = (
            jnp.zeros((k, k_in), dtype=dtype)
            .at[in_all, np.arange(k_in)]
            .set(1.0)
            .reshape(ns, nl, nm, k_in)
        )
        dense_cols = self._apply_blocks(unit, **frequencies).reshape(k, k_in)
        blocks = []
        col = 0
        for par in active_pars:
            width = int(in_p[par].size)
            blocks.append(
                (out_p[par], in_p[par], dense_cols[out_p[par], col : col + width])
            )
            col += width

        def product(part: jnp.ndarray) -> jnp.ndarray:
            flat = part.reshape(k, -1)
            out = jnp.zeros_like(flat)
            for o_idx, i_idx, d_mat in blocks:
                out = out.at[o_idx].set(
                    jnp.matmul(d_mat, flat[i_idx], precision=_HIGHEST)
                )
            return out.reshape(state.shape)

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


def _landau_parity_slots(
    ns: int,
    nl: int,
    nm: int,
    moments: tuple | None,
    active_out: list[int],
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return active flat ``(s, l, m)`` input/output slot indices split by ``m % 2``."""

    in_p: list[list[int]] = [[], []]
    out_p: list[list[int]] = [[], []]
    active_set = set(active_out)
    for s in range(ns):
        nl_s = nl if moments is None or moments[s][0] is None else int(moments[s][0])
        nm_s = nm if moments is None or moments[s][1] is None else int(moments[s][1])
        base = s * nl * nm
        for par in (0, 1):
            idx = [base + j * nm + m for j in range(nl_s) for m in range(par, nm_s, 2)]
            in_p[par].extend(idx)
            if s in active_set:
                out_p[par].extend(idx)
    return (
        [np.asarray(x, dtype=np.int32) for x in in_p],
        [np.asarray(x, dtype=np.int32) for x in out_p],
    )


def _mask_species_moments(state: jnp.ndarray, moments: tuple) -> jnp.ndarray:
    """Zero unkept moments of each species in a ``(Ns, Nl, Nm, ...)`` array."""

    for i, (nl_s, nm_s, _) in enumerate(moments):
        state = state.at[i, nl_s or state.shape[1] :].set(0)
        state = state.at[i, :, nm_s or state.shape[2] :].set(0)
    return state


def apply_linearized_landau(
    hamiltonian: jnp.ndarray,
    blocks: LandauBlocks,
    *,
    moments: tuple | None = None,
    **frequencies: Any,
) -> jnp.ndarray:
    """Apply the linearized Landau operator (see :class:`LandauBlocks`)."""

    return blocks.apply(hamiltonian, moments=moments, **frequencies)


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


def _positive(value: Any) -> bool:
    """Whether every entry of a concrete array is finite and positive."""

    host = np.asarray(value)
    return bool(np.all((host > 0.0) & np.isfinite(host)))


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


#: Share one matrix among the masked points only when one matrix per point would take
#: more bytes than this. A choice, not a measured crossover: sharing saves memory, and
#: a time step can be some 10 % slower with it on a CPU.
_SHARE_MASKED_ABOVE_BYTES = 2**30


def _zero_b_mask(cache: Any) -> tuple[tuple[int, ...], bytes] | None:
    """Grid shape and dealias mask, if ``b`` is known to vanish at every masked point.

    That is sufficient for one matrix to serve them all, because the matrices depend on
    ``b`` and the species only; it does not show how the cache was built. ``None`` for a
    single ky, for no masked point and for a traced ``b``, whose tangent may differ from
    point to point.
    """

    b, mask = cache.b, getattr(cache, "dealias_mask", None)
    if mask is None or any(isinstance(x, jax.core.Tracer) for x in (b, mask)):
        return None
    b, mask = np.asarray(b), np.asarray(mask, dtype=bool)
    if b.ndim != 4 or b.shape[1] <= 1 or mask.shape != b.shape[1:3]:
        return None
    if mask.all() or np.any(b[:, ~mask]):
        return None
    return b.shape[1:], mask.tobytes()


@lru_cache(maxsize=8)
def _masked_points_last(grid: tuple[int, ...], mask: bytes) -> tuple[np.ndarray, int]:
    """Flat grid points, the masked ones last, and the number of kept points."""

    kept = np.repeat(np.frombuffer(mask, dtype=bool), grid[2])
    return np.argsort(~kept, kind="stable").astype(np.int32), int(kept.sum())


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True, eq=False)
class FiniteWavelengthCoulombOperator:
    r"""Gyrokinetic Coulomb operator acting on ``H`` for one or more species.

    The test part is the drift-kinetic one plus ``b_a K_ab``, exact at every
    ``b_a`` and applied from compact ``(ns, ns, n, n)`` host factors without
    storing a per-grid test tensor. The field part is evaluated at each grid
    point's ``b`` (see :func:`finite_wavelength_coulomb_matrices` and
    :func:`finite_wavelength_coulomb_species_matrices`). :meth:`bind` evaluates
    the spatial matrices once for a cache, which the time integrators do before
    stepping; an unbound operator evaluates them on every call. If they would take more
    than 1 GiB, the points that the dealias mask removes from a concrete cache share
    one matrix when all have ``b = 0``: ``matrices`` then ends in one axis, the kept points followed by that
    matrix, and ``shared_mask`` holds the grid shape and the mask.
    """

    pair_frequency: jnp.ndarray
    nl: int = 2
    nm: int = 4
    matrices: jnp.ndarray | None = None
    mass: tuple[float, ...] = (1.0,)
    temperature: tuple[float, ...] = (1.0,)
    charge: tuple[float, ...] = (1.0,)
    shared_mask: tuple[tuple[int, ...], bytes] | None = None

    def tree_flatten(self):
        return (self.pair_frequency, self.matrices), (
            self.nl,
            self.nm,
            self.mass,
            self.temperature,
            self.charge,
            self.shared_mask,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        nl, nm, mass, temp, charge, shared_mask = aux_data
        return cls(
            children[0],
            nl,
            nm,
            children[1],
            mass=mass,
            temperature=temp,
            charge=charge,
            shared_mask=shared_mask,
        )

    def _checked(self, cache: Any) -> tuple:
        from gkx.operators.linear.collision_tables import _species_on_one_wavenumber

        return _species_on_one_wavenumber(
            cache.b, self.mass, self.temperature, self.charge
        )

    def _evaluate(self, checked: tuple) -> jnp.ndarray:
        from gkx.operators.linear import collision_tables

        return collision_tables._finite_wavelength_species_field_matrices(
            self.nl, self.nm, *checked
        )

    def bind(self, cache: Any) -> "FiniteWavelengthCoulombOperator":
        """Evaluate the field matrices at the cache's ``b`` once."""

        if self.matrices is not None:
            return self
        b, *species = self._checked(cache)
        size = (len(self.mass) * self.nl * self.nm) ** 2 * b[0].size * b.dtype.itemsize
        shared_mask = _zero_b_mask(cache) if size > _SHARE_MASKED_ABOVE_BYTES else None
        if shared_mask is not None:
            order, kept = _masked_points_last(*shared_mask)
            b = b.reshape(b.shape[0], -1)[:, order[: kept + 1]]
        return dataclasses.replace(
            self, matrices=self._evaluate((b, *species)), shared_mask=shared_mask
        )

    def _apply_field(self, matrices: jnp.ndarray, h: jnp.ndarray) -> jnp.ndarray:
        """Field part of ``(re/im, species, moment) + grid`` ``h``."""

        frequency = jnp.asarray(self.pair_frequency)
        weight = frequency.reshape(frequency.shape + (1,) * (matrices.ndim - 2))
        if self.shared_mask is None:
            # One fused loop over the grid; a dot product would transpose the matrices.
            return jnp.sum(weight * matrices * h[:, None, :, None], axis=(2, 4))
        order, kept = _masked_points_last(*self.shared_mask)
        flat = h.reshape(h.shape[:3] + (-1,))
        # The first masked point stays in the loop: slicing it off copies the matrices.
        inside = flat[..., order[: kept + 1]]
        inside = jnp.sum(weight * matrices * inside[:, None, :, None], axis=(2, 4))
        outside = _exact_einsum(
            "ab,abpq,cbqx->capx",
            frequency,
            matrices[..., kept],
            flat[..., order[kept + 1 :]],
        )
        out = jnp.zeros(flat.shape, inside.dtype)
        out = out.at[..., order].set(
            jnp.concatenate([inside, outside], axis=-1), unique_indices=True
        )
        return out.reshape(h.shape)

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        from gkx.operators.linear.collision_tables import (
            _finite_wavelength_species_test_factors,
        )

        state, ns = jnp.asarray(context.hamiltonian), len(self.mass)
        expanded = state[None] if state.ndim == 5 else state
        if int(expanded.shape[0]) != ns:
            raise ValueError(
                f"coulomb_finite_kperp was built for {ns} species, got {expanded.shape[0]}"
            )
        if tuple(expanded.shape[1:3]) != (self.nl, self.nm):
            raise ValueError(
                f"coulomb_finite_kperp was built for (Nl, Nm) = ({self.nl}, {self.nm}), got {tuple(expanded.shape[1:3])}"
            )
        checked = self._checked(context.cache)
        b = checked[0]
        if self.shared_mask is not None:
            grid = self.shared_mask[0]
            if b.shape[1:] != grid or expanded.shape[3:] != grid:
                raise ValueError(f"the operator was bound to a cache of grid {grid}")
        matrices = (
            self.matrices if self.matrices is not None else self._evaluate(checked)
        )
        frequency = jnp.asarray(self.pair_frequency)
        if frequency.shape != (ns, ns):
            raise ValueError(f"pair_frequency must have shape {(ns, ns)}")
        test, slope = (
            _exact_einsum("ab,abpq->apq", frequency, jnp.asarray(part, matrices.dtype))
            for part in _finite_wavelength_species_test_factors(
                self.nl, self.nm, self.mass, self.temperature
            )
        )
        # Hermite-major moments, real and imaginary parts apart: a complex product
        # would copy the stored matrices to complex on every call.
        packed = jnp.swapaxes(expanded, 1, 2).reshape((ns, -1) + expanded.shape[3:])
        h = jnp.stack([packed.real, packed.imag])
        out = _exact_einsum("apq,caq...->cap...", test, h) + b[:, None] * _exact_einsum(
            "apq,caq...->cap...", slope, h
        )
        out = out + self._apply_field(matrices, h)
        result = jax.lax.complex(out[0], out[1]) if jnp.iscomplexobj(state) else out[0]
        result = jnp.swapaxes(
            result.reshape((ns, self.nm, self.nl) + expanded.shape[3:]), 1, 2
        )
        return result[0] if state.ndim == 5 else result


def build_finite_wavelength_coulomb_operator(
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
    nl: int = 2,
    nm: int = 4,
    *,
    charge: jnp.ndarray | None = None,
) -> FiniteWavelengthCoulombOperator:
    r"""Build the gyrokinetic (finite-Larmor-radius) Coulomb operator for ``ns >= 1`` species.

    The exact gyroaveraged linearized Landau operator (Frei et al. 2021,
    arXiv:2104.11480, equations 3.47--3.50) in the ``(Nl, Nm)`` Hermite-Laguerre
    basis, at any resolution. ``pair_frequency`` is
    :math:`n_b Z_a^2 Z_b^2 / (m_a^{1/2} T_a^{3/2})`. For two or more species,
    ``mass``, ``temperature``, and ``charge`` must be concrete host inputs
    (usable inside ``jax.jit`` when passed as concrete NumPy arrays/tuples);
    ``density`` remains differentiable.
    """

    density_s = jnp.atleast_1d(jnp.asarray(density))
    ns = int(density_s.size)
    if ns < 1 or nl < 1 or nm < 1:
        raise ValueError("species count, Nl, and Nm must be positive")
    if ns > 1 and any(
        isinstance(v, jax.core.Tracer)
        for v in (mass, temperature) + (() if charge is None else (charge,))
    ):
        raise ValueError(
            "multispecies coulomb_finite_kperp requires concrete mass, temperature, and charge"
        )
    if ns > 1:
        mass_host = np.atleast_1d(np.asarray(mass, dtype=float))
        temp_host = np.atleast_1d(np.asarray(temperature, dtype=float))
        charge_host = (
            np.ones(ns, dtype=float)
            if charge is None
            else np.atleast_1d(np.asarray(charge, dtype=float))
        )
        if (
            mass_host.shape != (ns,)
            or temp_host.shape != (ns,)
            or charge_host.shape != (ns,)
        ):
            raise ValueError(
                "density, mass, temperature, and charge must have equal length"
            )
        if not _positive(mass_host):
            raise ValueError("mass must be positive")
        if not _positive(temp_host):
            raise ValueError("temperature must be positive")
        if not _positive(np.abs(charge_host)):
            raise ValueError("charge must be nonzero")
        if not isinstance(density_s, jax.core.Tracer) and not _positive(density_s):
            raise ValueError("density must be positive")
        dtype = jnp.result_type(density_s, float)
        mass_s = jnp.asarray(mass_host, dtype=dtype)
        temp_s = jnp.asarray(temp_host, dtype=dtype)
        charge_s = jnp.asarray(charge_host, dtype=dtype)
        mass_tuple = tuple(float(v) for v in mass_host)
        temp_tuple = tuple(float(v) for v in temp_host)
        charge_tuple = tuple(float(v) for v in charge_host)
    else:
        mass_s = jnp.atleast_1d(
            jnp.asarray(mass, dtype=jnp.result_type(density_s, float))
        )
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
            if not isinstance(value, jax.core.Tracer) and not _positive(value):
                raise ValueError(f"{name} must be positive")
        dtype = jnp.result_type(density_s, mass_s, temp_s, float)
        charge_s = (
            jnp.ones(ns, dtype=dtype)
            if charge is None
            else jnp.atleast_1d(jnp.asarray(charge, dtype=dtype))
        )
        if charge_s.shape != density_s.shape:
            raise ValueError(
                "density, mass, temperature, and charge must have equal length"
            )
        if not isinstance(charge_s, jax.core.Tracer) and not _positive(
            jnp.abs(charge_s)
        ):
            raise ValueError("charge must be nonzero")
        mass_tuple, temp_tuple, charge_tuple = (1.0,), (1.0,), (1.0,)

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
        mass=mass_tuple,
        temperature=temp_tuple,
        charge=charge_tuple,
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
    """Resolve a TOML ``collision_operator`` name to a solver collision operator.

    ``"none"``, ``"lenard_bernstein"``, ``"landau"``, ``"sugama"``,
    and ``"improved_sugama"`` return ``None``: the linear
    RHS applies them from the cache at any ``(Nl, Nm)``. ``"coulomb_finite_kperp"``
    builds the gyrokinetic Coulomb operator (Frei et al. 2021) for the run's
    ``(nl, nm)`` and species set, which replaces the built-in term and runs on
    the fixed-step integrator. ``density``/``mass``/``temperature``/``charge``
    are the per-species normalizations and ``nu`` the collisionality that scales
    the operator.
    """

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
