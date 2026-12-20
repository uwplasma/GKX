"""Linear-operator cache data model."""

from __future__ import annotations

from dataclasses import dataclass, field as dataclass_field, replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.core_ky_layout import kept_block, kept_rows


@dataclass(frozen=True)
class HermiteWindow:
    """Global Hermite coordinates of a locally held slab of moments.

    A Hermite-sharded route hands the serial kernels a slab that is a window
    onto the global ``m`` axis, optionally widened by ghost rows. Every operator
    whose coefficient is a function of the *global* moment index -- the field
    drives at ``m = 0..3``, the closure at the last moment, the hypercollision
    normalization -- needs the global coordinates rather than the slab's own
    ``arange``. ``index`` may be a tracer (the offset is a per-shard quantity),
    ``total`` is static because it selects Python branches.
    """

    index: jnp.ndarray
    total: int


def hermite_index_of(window: HermiteWindow | None, local_count: int) -> jnp.ndarray:
    """Return the global Hermite index of every row of a local slab."""

    if window is None:
        return jnp.arange(int(local_count), dtype=jnp.int32)
    return jnp.asarray(window.index, dtype=jnp.int32)


def hermite_total_of(window: HermiteWindow | None, local_count: int) -> int:
    """Return the global Hermite extent behind a local slab."""

    return int(local_count) if window is None else int(window.total)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class LinearCache:
    """Precomputed arrays for the linear operator."""

    Jl: jnp.ndarray
    b: jnp.ndarray
    kperp2: jnp.ndarray
    kperp2_bmag: bool
    bmag: jnp.ndarray
    omega_d: jnp.ndarray
    cv_d: jnp.ndarray
    gb_d: jnp.ndarray
    bgrad: jnp.ndarray
    jacobian: jnp.ndarray
    mask0: jnp.ndarray
    dz: jnp.ndarray
    kz: jnp.ndarray
    ky: jnp.ndarray
    kx: jnp.ndarray
    kx_grid: jnp.ndarray
    ky_grid: jnp.ndarray
    dealias_mask: jnp.ndarray
    kxfac: jnp.ndarray
    lb_lam: jnp.ndarray
    collision_lam: jnp.ndarray
    hyper_ratio: jnp.ndarray
    ratio_l: jnp.ndarray
    ratio_m: jnp.ndarray
    ratio_lm: jnp.ndarray
    mask_const: jnp.ndarray
    mask_kz: jnp.ndarray
    m_pow: jnp.ndarray
    m_norm_kz_factor: jnp.ndarray
    damp_profile: jnp.ndarray
    linked_damp_profile: jnp.ndarray
    l: jnp.ndarray  # noqa: E741 - public cache field for the Laguerre index.
    m: jnp.ndarray
    l4: jnp.ndarray
    sqrt_m: jnp.ndarray
    sqrt_m_p1: jnp.ndarray
    sqrt_p: jnp.ndarray
    sqrt_m_ladder: jnp.ndarray
    JlB: jnp.ndarray
    laguerre_to_grid: jnp.ndarray
    laguerre_to_spectral: jnp.ndarray
    laguerre_roots: jnp.ndarray
    laguerre_j0: jnp.ndarray
    laguerre_j1_over_alpha: jnp.ndarray
    kx_link_plus: jnp.ndarray
    kx_link_minus: jnp.ndarray
    kx_link_mask_plus: jnp.ndarray
    kx_link_mask_minus: jnp.ndarray
    linked_inverse_permutation: jnp.ndarray = dataclass_field(
        default_factory=lambda: jnp.asarray([], dtype=jnp.int32)
    )
    linked_gather_map: jnp.ndarray = dataclass_field(
        default_factory=lambda: jnp.asarray([], dtype=jnp.int32)
    )
    linked_gather_mask: jnp.ndarray = dataclass_field(
        default_factory=lambda: jnp.asarray([], dtype=bool)
    )
    linked_full_cover: bool = False
    linked_use_gather: bool = False
    linked_indices: tuple[jnp.ndarray, ...] = ()
    linked_kz: tuple[jnp.ndarray, ...] = ()
    use_twist_shift: bool = False
    #: ``grid.boundary = "open"``: walls at the line ends
    #: (:mod:`gkx.operators.linear.open_boundary`).
    open_ends: bool = False
    #: Sheath drop ``e phi_sh / T_e`` of ``grid.open_wall = "sheath"``; ``None``
    #: is the absorbing wall.
    sheath_lambda: float | None = None
    #: Whether ``nu`` (or an e-i rate) and ``beta`` were non-zero, or unknown,
    #: when the cache was built: static structure that ``pr3-cm`` reads when the
    #: parameters themselves are traced.
    rates_on: tuple[bool, bool] = (True, True)
    jtwist: int = 0
    #: Length of the two-sided ``ky`` axis behind ``ky``, or ``None`` when the
    #: cached rows are not a complete axis.  Carried from the grid because a
    #: half-spectrum block cannot say how long its own full axis is, and the
    #: reduction weight of an even grid's Nyquist row depends on the answer
    #: (:mod:`gkx.core_ky_layout`).
    ny_full: int | None = None
    #: The parent grid's hyperdiffusion ``ky`` cutoff in cache units, or
    #: ``None`` when ``ky`` holds that row itself (see
    #: :attr:`gkx.core_grid.SpectralGrid.ky_cut`).
    ky_cut: jnp.ndarray | None = None
    #: Length of the ``kx`` axis the bracket transforms, when the cache holds only
    #: the kept 2/3 block (:func:`compact_cache`); ``None`` otherwise.
    nx_full: int | None = None
    #: Non-twisting flux tube radial index shift ``m0(ky, z)``: row ``kx`` at
    #: ``z`` holds ballooning mode ``kx + m0``. ``None`` off that geometry.
    ntft_m0: jnp.ndarray | None = None
    #: Block-sparse unit-frequency linearized Landau factors
    #: (:class:`~gkx.operators.linear.collisions.LandauBlocks`); ``None`` when
    #: the run uses the Dougherty kernel.
    landau_pairs: Any = None
    #: True when the Laguerre axis holds nodes of the mu grid and
    #: ``laguerre_roots`` their ``mu_hat`` values (``LinearParams.mu_vperp_max``).
    mu_grid: bool = False
    #: Nodal Lenard-Bernstein perpendicular rate ``(Nmu, Nmu, Nz)`` (mu grid only).
    mu_lb: Any = None
    #: Per-species moment counts (``LinearParams.moments``): one exact-size cache per run of
    #: species sharing a ``(Nl, Nm)``, in species order; ``None`` when every species keeps
    #: the state's. The RHS runs each group at its own size.
    groups: tuple["LinearCache", ...] | None = None

    def tree_flatten(self):
        children = (
            self.Jl,
            self.b,
            self.kperp2,
            self.bmag,
            self.omega_d,
            self.cv_d,
            self.gb_d,
            self.bgrad,
            self.jacobian,
            self.mask0,
            self.dz,
            self.kz,
            self.ky,
            self.kx,
            self.kx_grid,
            self.ky_grid,
            self.dealias_mask,
            self.kxfac,
            self.lb_lam,
            self.collision_lam,
            self.hyper_ratio,
            self.ratio_l,
            self.ratio_m,
            self.ratio_lm,
            self.mask_const,
            self.mask_kz,
            self.m_pow,
            self.m_norm_kz_factor,
            self.damp_profile,
            self.linked_damp_profile,
            self.l,
            self.m,
            self.l4,
            self.sqrt_m,
            self.sqrt_m_p1,
            self.sqrt_p,
            self.sqrt_m_ladder,
            self.JlB,
            self.laguerre_to_grid,
            self.laguerre_to_spectral,
            self.laguerre_roots,
            self.laguerre_j0,
            self.laguerre_j1_over_alpha,
            self.kx_link_plus,
            self.kx_link_minus,
            self.kx_link_mask_plus,
            self.kx_link_mask_minus,
            self.linked_inverse_permutation,
            self.linked_gather_map,
            self.linked_gather_mask,
        )
        linked_idx = self.linked_indices or ()
        linked_kz = self.linked_kz or ()
        children = (
            children
            + tuple(linked_idx)
            + tuple(linked_kz)
            + (self.ky_cut, self.ntft_m0, self.landau_pairs, self.mu_lb, self.groups)
        )
        aux_data = (
            self.kperp2_bmag,
            self.use_twist_shift,
            self.jtwist,
            len(linked_idx),
            len(linked_kz),
            self.linked_full_cover,
            self.linked_use_gather,
            self.ny_full,
            self.mu_grid,
            self.nx_full,
            self.open_ends,
            self.sheath_lambda,
            self.rates_on,
        )
        return children, aux_data

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            kperp2_bmag,
            use_twist_shift,
            jtwist,
            n_linked_idx,
            n_linked_kz,
            linked_full_cover,
            linked_use_gather,
            ny_full,
            mu_grid,
            nx_full,
            open_ends,
            sheath_lambda,
            rates_on,
        ) = aux_data
        base_count = 50
        base_children = list(children[:base_count])
        base_children.insert(3, kperp2_bmag)
        linked_idx = tuple(children[base_count : base_count + n_linked_idx])
        linked_kz = tuple(
            children[
                base_count + n_linked_idx : base_count + n_linked_idx + n_linked_kz
            ]
        )
        return cls(
            *base_children,
            linked_indices=linked_idx,
            linked_kz=linked_kz,
            use_twist_shift=use_twist_shift,
            jtwist=jtwist,
            linked_full_cover=linked_full_cover,
            linked_use_gather=linked_use_gather,
            ny_full=ny_full,
            mu_grid=mu_grid,
            nx_full=nx_full,
            open_ends=open_ends,
            sheath_lambda=sheath_lambda,
            rates_on=rates_on,
            ky_cut=children[-5],
            ntft_m0=children[-4],
            landau_pairs=children[-3],
            mu_lb=children[-2],
            groups=children[-1],
        )


# Fields with a (ky, kx) pair as their last two axes or before the z axis.
_KYKX_FIELDS = (
    "Jl", "b", "kperp2", "omega_d", "cv_d", "gb_d", "mask0", "kx_grid", "ky_grid",
    "dealias_mask", "linked_damp_profile", "JlB", "laguerre_j0",
    "laguerre_j1_over_alpha",
)  # fmt: skip


def kept_block_chains(cache: LinearCache) -> tuple[tuple[Any, ...], Any, bool]:
    """Linked chains renumbered onto the kept block, flattened, and whether they cover it."""

    ny, nx = int(cache.ky.shape[0]), int(cache.kx.shape[0])
    rows, nkx = kept_rows(cache.ny_full or 0), 1 + 2 * ((nx - 1) // 3)
    linked = tuple(
        jnp.mod(i, ny)
        + rows * jnp.where(i // ny >= (nkx + 1) // 2, i // ny - (nx - nkx), i // ny)
        for i in (jnp.asarray(i, dtype=jnp.int32) for i in cache.linked_indices)
    )
    flat = jnp.concatenate([i.reshape(-1) for i in linked])
    traced = isinstance(flat, jax.core.Tracer)  # a jitted step: checked when built
    return (
        linked,
        flat,
        traced or bool(jnp.array_equal(jnp.sort(flat), jnp.arange(rows * nkx))),
    )


def compact_cache(cache: LinearCache) -> LinearCache:
    """The cache restricted to the kept 2/3 block of a half-``ky`` linked grid.

    Rows ``0 .. (Ny - 1) // 3`` and kx modes ``|n| <= (Nx - 1) // 3``: the modes
    the dealias mask keeps and the linked chains visit. The chain indices
    ``ky + Ny * kx`` are renumbered onto the block, which they cover exactly, so
    the chain output is a full-cover permutation. ``nx_full`` keeps the bracket
    transform length.
    """

    ny, nx = int(cache.ky.shape[0]), int(cache.kx.shape[0])
    if cache.ny_full is None:
        raise ValueError("compact_modes: the cache carries no half-ky layout")
    rows, nkx = kept_rows(cache.ny_full), 1 + 2 * ((nx - 1) // 3)

    def block(x: Any) -> Any:
        if x.size == 0:  # e.g. no linked damping profile on a periodic grid
            return x
        axis = x.ndim - 3 if x.ndim >= 3 else 0
        if tuple(x.shape[axis : axis + 2]) != (ny, nx):
            raise ValueError(f"cache field of shape {x.shape} is not on the grid")
        return kept_block(x, rows=rows, nkx=nkx, axis=axis)

    fields = {name: block(getattr(cache, name)) for name in _KYKX_FIELDS}
    if cache.groups is not None:  # per-species moment counts: one cache per group
        fields["groups"] = tuple(compact_cache(g) for g in cache.groups)
    if cache.linked_indices:  # a periodic boundary has no chains to renumber
        linked, flat, covers = kept_block_chains(cache)
        if not covers:
            raise ValueError(
                "compact_modes: the linked chains do not cover the kept block"
            )
        fields.update(
            linked_indices=linked,
            linked_inverse_permutation=jnp.argsort(flat).astype(jnp.int32),
            linked_full_cover=True,
            linked_use_gather=False,
            linked_gather_map=jnp.asarray([], dtype=jnp.int32),
            linked_gather_mask=jnp.asarray([], dtype=bool),
        )
    return replace(
        cache,
        **fields,
        ky=cache.ky[:rows],
        kx=kept_block(cache.kx[None], rows=None, nkx=nkx, axis=0)[0],
        nx_full=nx,
    )


def with_rates(cache: LinearCache, params: Any) -> LinearCache:
    """Record whether ``nu`` (or an e-i rate) and ``beta`` are non-zero; traced is on."""

    def on(x: Any) -> bool:
        return isinstance(x, jax.core.Tracer) or bool(np.any(np.asarray(x)))

    rates = (on(params.nu) or params._nu_ei is not None, on(params.beta))
    return replace(cache, rates_on=rates)
