"""Sharded fixed-step integrators for multi-device scaling experiments."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Callable, cast

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.fluxes import heat_flux_species, particle_flux_species
from gkx.operators.moments import (
    distribution_free_energy,
    electrostatic_field_energy,
)
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import (
    LinearParams,
    _SPECIES_PARAM_NAMES,
)
from gkx.config import method_error
from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached
from gkx.solvers.nonlinear.explicit import _explicit_stage_update, cached_jit
from gkx.core_ky_layout import source_ny_full
from gkx.operators.nonlinear.projection import _make_compressed_real_fft_projector
from gkx.terms.config import FieldState, TermConfig


_EXPLICIT_METHODS = frozenset({"rk2", "rk3", "rk4", "sspx3"})
pjit = jax.jit


_MEMORY_FRACTION = 0.9


def check_device_memory(
    compiled: Any, devices: Any, budget_bytes: int | None = None
) -> int | None:
    """Refuse a run whose compiled step needs more than 90% of a device's free memory.

    ``compiled.memory_analysis()`` reports the argument, output and temporary
    bytes of one device's partition of the program. The arguments are already on
    the device when this runs and are part of what ``bytes_in_use`` reports, so
    the need is the output plus temporary bytes. ``budget_bytes`` stands in for
    the free memory of every device (used by tests); otherwise each device
    reports ``bytes_limit - bytes_in_use`` through ``memory_stats()``. Backends
    that report neither (CPU) or no analysis are not checked. Returns the need
    in bytes, or ``None`` when it is unknown.
    """

    analysis = compiled.memory_analysis()
    if analysis is None:
        return None
    need = int(analysis.output_size_in_bytes + analysis.temp_size_in_bytes)
    for device in np.asarray(devices, dtype=object).ravel():
        if budget_bytes is not None:
            free = int(budget_bytes)
        else:
            # memory_stats() exists only for this process's devices; every
            # process of a multi-process mesh checks its own.
            if getattr(device, "process_index", 0) != jax.process_index():
                continue
            stats = device.memory_stats()
            if not stats or "bytes_limit" not in stats:
                continue
            free = int(stats["bytes_limit"]) - int(stats.get("bytes_in_use", 0))
        if need > _MEMORY_FRACTION * free:
            raise MemoryError(
                f"{device} needs {need} bytes (outputs and temporaries of "
                f"the compiled step) but has {free} bytes free; the limit is "
                f"{int(_MEMORY_FRACTION * 100)}% of the free memory. Reduce the grid "
                "or use more devices."
            )
    return need


def _dt_array(dt: float, state_dtype: jnp.dtype) -> jnp.ndarray:
    return jnp.asarray(dt, dtype=jnp.real(jnp.empty((), dtype=state_dtype)).dtype)


def _validate_steps(steps: int) -> None:
    if steps < 1:
        raise ValueError("steps must be >= 1")


def _validate_explicit_method(method: str) -> str:
    method_key = str(method).strip().lower()
    if method_key not in _EXPLICIT_METHODS:
        raise method_error(method, _EXPLICIT_METHODS)
    return method_key


@dataclass(frozen=True)
class _StateSplit:
    """Where the nonlinear state is split and how far it is padded.

    ``axis`` is the one state axis ``state_sharding`` splits over the mesh
    axis ``mesh_axis`` into ``count`` equal blocks. ``extent`` is the
    physical length of that axis, and ``padded`` is the length rounded up to
    a multiple of ``count``, the length of the array the scan carries.
    """

    axis: int
    mesh_axis: str
    count: int
    extent: int
    padded: int


def _resolve_state_split(shape: tuple[int, ...], sharding: Any) -> _StateSplit:
    """Return the split ``sharding`` asks for on a state of ``shape``.

    A JAX array is placed across devices only in equal shares, so an extent
    the device count does not divide cannot be ``device_put`` as it is. That
    is the normal case on the ``ky >= 0`` layout, whose ``Nyc = 1 + Ny//2``
    is odd whenever ``Ny % 4 == 0``. Such an extent is zero-padded up to a
    multiple of the device count. The padding is sliced off before every
    RHS and projector evaluation, so it never enters the physics.
    """

    spec = tuple(sharding.spec) + (None,) * (len(shape) - len(sharding.spec))
    split = [(axis, entry) for axis, entry in enumerate(spec[: len(shape)]) if entry]
    if len(split) != 1 or not isinstance(split[0][1], str):
        raise ValueError(
            "the sharded nonlinear integrator splits exactly one state axis over "
            f"one mesh axis; got the partition spec {sharding.spec} for a state "
            f"of shape {shape}"
        )
    axis, mesh_axis = split[0]
    count = int(sharding.mesh.shape[mesh_axis])
    extent = int(shape[axis])
    return _StateSplit(
        axis=axis,
        mesh_axis=mesh_axis,
        count=count,
        extent=extent,
        padded=extent + (-extent % count),
    )


@lru_cache(maxsize=64)
def _compiled_nonlinear_sharded_runner(
    *,
    pjit_fn: Callable[..., Any],
    rhs_fn: Callable[..., tuple[jnp.ndarray, FieldState]],
    method_key: str,
    steps: int,
    terms: TermConfig,
    state_sharding: Any | None,
    compressed_real_fft: bool,
    laguerre_mode: str,
    return_fields: bool,
    projector: Callable[[jnp.ndarray], jnp.ndarray] | None,
    split: _StateSplit | None = None,
) -> Callable[[jnp.ndarray, LinearCache, LinearParams, jnp.ndarray], Any]:
    """Compile one reusable nonlinear runner without capturing large arrays.

    With a ``state_sharding``, the scan carries the state split (and padded,
    see :func:`_resolve_state_split`). Each step gathers it once and runs the
    whole explicit step -- projector, every RHS stage and the stage
    arithmetic -- on the full state, and each device keeps its own block.
    """

    def run(
        G_init: jnp.ndarray,
        cache: LinearCache,
        params: LinearParams,
        dt_val: jnp.ndarray,
    ) -> tuple[jnp.ndarray, FieldState] | jnp.ndarray:
        state_dtype = jnp.result_type(G_init, jnp.complex64)

        def project(state: jnp.ndarray) -> jnp.ndarray:
            if projector is not None:
                state = projector(state)
            return jnp.asarray(state, dtype=state_dtype)

        def full_step(
            G: jnp.ndarray,
            cache: LinearCache,
            params: LinearParams,
            dt_val: jnp.ndarray,
        ) -> tuple[jnp.ndarray, FieldState | None]:
            def rhs(state: jnp.ndarray) -> tuple[jnp.ndarray, FieldState]:
                dG, fields = rhs_fn(
                    state,
                    cache,
                    params,
                    terms,
                    compressed_real_fft=compressed_real_fft,
                    laguerre_mode=laguerre_mode,
                )
                return jnp.asarray(dG, dtype=state_dtype), fields

            G = project(G)
            k1, _ = rhs(G)
            G_next = project(
                _explicit_stage_update(
                    G, k1, dt_val, method=method_key, rhs_fn=rhs, project_state=project
                )
            )
            if not return_fields:
                return G_next, None
            _dG_next, fields_next = rhs(G_next)
            return G_next, fields_next

        def step(
            G: jnp.ndarray, _unused: None
        ) -> tuple[jnp.ndarray, FieldState | None]:
            """Advance the carried (possibly split) state by one step.

            With a split, the step runs inside one manual region per step.
            Each device gathers the state along a leading axis, runs
            :func:`full_step` on the unpadded array, and keeps its own block.
            Leaving the step to the SPMD partitioner does not work on XLA:CPU.
            The partitioner all-gathers the operand of every FFT, even when
            only batch axes are split. XLA:CPU lays out an all-gather along a
            non-leading axis with that axis most major, and that layout can
            reach an FFT, whose thunk requires the default layout. The run
            then fails with ``RET_CHECK ... IsMonotonicWithDim0Major``.
            Gathering along a leading axis keeps the default layout. A single
            region per step matters on XLA:GPU. With one region per RHS and
            projector call, two regions fed each other inside a step and the
            ky-split result came out wrong, although each region alone was
            exact.
            """

            if split is None or state_sharding is None:
                return full_step(G, cache, params, dt_val)

            def local(
                block: jnp.ndarray,
                cache: LinearCache,
                params: LinearParams,
                dt_val: jnp.ndarray,
            ) -> tuple[jnp.ndarray, FieldState | None]:
                gathered = jax.lax.all_gather(
                    jnp.moveaxis(block, split.axis, 0),
                    split.mesh_axis,
                    axis=0,
                    tiled=True,
                )
                full = jax.lax.slice_in_dim(
                    jnp.moveaxis(gathered, 0, split.axis),
                    0,
                    split.extent,
                    axis=split.axis,
                )
                G_next, fields = full_step(full, cache, params, dt_val)
                pad = [(0, 0)] * G_next.ndim
                pad[split.axis] = (0, split.padded - split.extent)
                width = block.shape[split.axis]
                own = jax.lax.dynamic_slice_in_dim(
                    jnp.pad(G_next, pad),
                    jax.lax.axis_index(split.mesh_axis) * width,
                    width,
                    axis=split.axis,
                )
                return own, fields

            replicated = jax.sharding.PartitionSpec()
            G_next, fields = jax.shard_map(
                local,
                mesh=state_sharding.mesh,
                in_specs=(state_sharding.spec, replicated, replicated, replicated),
                out_specs=(state_sharding.spec, replicated),
                check_vma=False,
            )(G, cache, params, dt_val)
            return jax.lax.with_sharding_constraint(G_next, state_sharding), fields

        G_final, fields_t = jax.lax.scan(step, G_init, xs=None, length=steps)
        if return_fields:
            return G_final, cast(FieldState, fields_t)
        return G_final

    output_sharding = None if return_fields else state_sharding
    return pjit_fn(
        run,
        in_shardings=(state_sharding, None, None, None),
        out_shardings=output_sharding,
    )


def integrate_nonlinear_sharded(
    G0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    dt: float,
    steps: int,
    method: str = "rk2",
    terms: TermConfig | None = None,
    state_sharding: Any | None = None,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    return_fields: bool = True,
) -> tuple[jnp.ndarray, FieldState] | jnp.ndarray:
    """Integrate the nonlinear system with an explicit pjit-sharded scan.

    The state array can be partitioned along a ``resolve_state_sharding`` axis
    such as ``ky`` or ``kx``; an extent the device count does not divide is
    zero-padded while it is carried (:func:`_resolve_state_split`). Every
    device evaluates each step on the whole state, so only the carried state
    is split: this spreads memory between steps, not work. It is a
    diagnostic whole-state sharding primitive for identity gates and profiler
    localization, not a production nonlinear domain decomposition or speedup
    claim. Domain-sharding identity reports
    are metadata gates only; they do not authorize routing through this
    whole-state integrator.
    """

    _validate_steps(steps)
    method_key = _validate_explicit_method(method)
    state_dtype = jnp.result_type(G0, jnp.complex64)
    G_init = jnp.asarray(G0, dtype=state_dtype)
    projector = (
        _make_compressed_real_fft_projector(
            ny_full=source_ny_full(cache),
            nx=int(cache.kx.size),
            rows=int(cache.ky.size),
        )
        if compressed_real_fft
        else None
    )
    split = None
    if state_sharding is not None:
        split = _resolve_state_split(G_init.shape, state_sharding)
        pad = [(0, 0)] * G_init.ndim
        pad[split.axis] = (0, split.padded - split.extent)
        G_init = jax.device_put(jnp.pad(G_init, pad), state_sharding)
    runner = _compiled_nonlinear_sharded_runner(
        pjit_fn=pjit,
        rhs_fn=nonlinear_rhs_cached,
        method_key=method_key,
        steps=steps,
        terms=terms or TermConfig(),
        state_sharding=state_sharding,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        return_fields=return_fields,
        projector=projector,
        split=split,
    )
    out = runner(G_init, cache, params, _dt_array(dt, state_dtype))
    if split is None or split.padded == split.extent:
        return out
    if return_fields:
        G_final, fields = cast(tuple[jnp.ndarray, FieldState], out)
        return jax.lax.slice_in_dim(G_final, 0, split.extent, axis=split.axis), fields
    return jax.lax.slice_in_dim(
        cast(jnp.ndarray, out), 0, split.extent, axis=split.axis
    )


# ---------------------------------------------------------------------------
# Production species x Hermite shard_map route
# ---------------------------------------------------------------------------
#
# One device owns a species block and a Hermite block; the perpendicular plane,
# Laguerre and z stay whole. That choice is what keeps the shard-local kernels
# the *serial* kernels: every FFT in the bracket and in parallel streaming runs
# over an axis this mesh never splits, so a shard is a slab the production RHS
# already knows how to evaluate, and route overhead is structural rather than
# tuned. See docs/parallelization.rst for the evidence behind the choice.
#
# Collectives, and nothing else:
#   C1  psum   masked m = 0..3 moment head, then the species sum inside the
#              field solve            -> quasineutrality, Ampere, fluxes
#   C2  ppermute x2  one width-2 Hermite halo covering m+-1 (streaming, mirror)
#              and m+-2 (curvature) in a single exchange, only when m is split
#   C5  psum   scalar diagnostics, accumulated in the scan carry
# Any all-to-all in the HLO of this route is a bug, not a cost.

# Cache arrays carrying a species axis at dimension 0.
_SPECIES_CACHE_NAMES = ("Jl", "JlB", "b", "laguerre_j0", "laguerre_j1_over_alpha")

_DIAGNOSTIC_MOMENT_ROWS = 4


@dataclass(frozen=True)
class SpeciesHermiteRun:
    """Result of one sharded nonlinear trajectory."""

    state: jnp.ndarray
    traces: dict[str, jnp.ndarray]
    plan: Any
    mesh_shape: tuple[int, int]

    def describe(self) -> str:
        ns_chunks, nm_chunks = self.mesh_shape
        halo = int(self.plan.hermite_ghost_depth)
        collectives = "field psum" + (
            f" + width-{halo} Hermite ppermute" if nm_chunks > 1 else ""
        )
        return (
            f"species x Hermite mesh ({ns_chunks}, {nm_chunks}) on "
            f"{ns_chunks * nm_chunks} devices, shard "
            f"{tuple(self.plan.shard_shape)}, collectives: {collectives}"
        )


def _species_hermite_inputs(cache, params, ns, real_dtype, plan, hermite_count):
    """Return the sharded leaves and their specs for one mesh placement."""

    from jax.sharding import PartitionSpec
    from gkx.operators.linear.params import _as_species_array
    from gkx.parallel.velocity_hermite import (
        hermite_cache_partition_specs,
        hermite_window_cache_arrays,
        hermite_window_indices,
    )

    nm_chunks = int(plan.chunks.get("m", 1))
    indices = hermite_window_indices(
        hermite_count,
        chunks=nm_chunks,
        ghost_depth=int(plan.hermite_ghost_depth),
    )
    windowed = hermite_window_cache_arrays(cache, indices, hermite_count=hermite_count)
    window_specs = hermite_cache_partition_specs(windowed, "m")
    species_cache = {
        name: getattr(cache, name)
        for name in _SPECIES_CACHE_NAMES
        if getattr(cache, name, None) is not None
    }
    species_specs = {
        name: PartitionSpec("s", *([None] * (value.ndim - 1)))
        for name, value in species_cache.items()
    }
    species_params = {
        name: _as_species_array(getattr(params, name), ns, name).astype(real_dtype)
        for name in _SPECIES_PARAM_NAMES
    }
    return indices, windowed, window_specs, species_cache, species_specs, species_params


def _fused_scalar_diagnostics(
    local,
    head,
    fields,
    cache,
    params,
    grid,
    *,
    vol_fac,
    flux_fac,
    mesh_axes,
    global_species,
):
    """Return the four gated scalar traces from state the RHS already built.

    Fused: recomputing these outside the timed route costs up to
    118x the step because the observable path re-runs the bracket; here they are
    reductions over arrays that are already resident, followed by one scalar
    ``psum`` each. ``Wg`` reduces over both mesh axes (every shard owns a
    distinct slab of it); ``Wphi`` and the fluxes reduce over species only,
    because the head and the fields are already Hermite-complete on every shard.
    """

    zero = jnp.zeros_like(fields.phi)
    apar = fields.apar if fields.apar is not None else zero
    bpar = fields.bpar if fields.bpar is not None else zero

    def owner_sum(value):
        # The head and the fields are already Hermite-complete on every shard,
        # so every Hermite block holds the same species contribution. Masking to
        # one block and reducing over the whole mesh is exact -- the others add
        # a true zero -- and it leaves the result provably invariant over both
        # mesh axes, which a species-only psum does not.
        return jax.lax.psum(value * _mesh_owner_mask(mesh_axes, value), mesh_axes)

    wg = jax.lax.psum(distribution_free_energy(local, grid, params, vol_fac), mesh_axes)
    wphi = owner_sum(electrostatic_field_energy(fields.phi, cache, params, vol_fac))
    heat = jax.lax.psum(
        jnp.sum(
            heat_flux_species(
                head, fields.phi, apar, bpar, cache, grid, params, flux_fac
            )
        ),
        mesh_axes,
    )
    if int(global_species) == 1:
        particle = jnp.zeros((), dtype=jnp.real(fields.phi).dtype)
    else:
        particle = jax.lax.psum(
            jnp.sum(
                particle_flux_species(
                    head,
                    fields.phi,
                    apar,
                    bpar,
                    cache,
                    grid,
                    params,
                    flux_fac,
                    global_species=global_species,
                )
            ),
            mesh_axes,
        )
    return wg, wphi, heat, particle


def _mesh_owner_mask(mesh_axes, like):
    """Return 1 on the first Hermite block and 0 elsewhere, varying over the mesh.

    The trivially-true species factor makes the mask -- and so
    the masked scalar -- formally vary over both mesh axes, which is what lets a
    single ``psum`` over the whole mesh type-check for a quantity that is
    already Hermite-complete.
    """

    species_axis, hermite_axis = mesh_axes
    mask = (jax.lax.axis_index(hermite_axis) == 0) & (
        jax.lax.axis_index(species_axis) >= 0
    )
    return mask.astype(jnp.asarray(like).dtype)


def _unfused(value):
    """Keep ``value`` in its own kernel instead of the consumer's.

    Without a barrier, XLA can fuse the shifted linear terms with the
    nonlinear bracket's consumer, repeatedly reading the same local slab.
    Keeping the bracket separate bounds that fusion across shard shapes.

    ``optimization_barrier`` is an identity, so this cannot move the answer on
    its own; it can only change which multiply-adds XLA contracts, and the
    identity gates below cover that.
    """

    return jax.lax.optimization_barrier(value)


def _species_hermite_local_rhs(
    local,
    *,
    cache,
    params,
    term_cfg,
    linear_cfg,
    index,
    hermite_count,
    nm_chunks,
    ghost_depth,
    real_dtype,
    compressed_real_fft,
    laguerre_mode,
    head_rows=_DIAGNOSTIC_MOMENT_ROWS,
    static_ops=None,
):
    """Evaluate the production nonlinear RHS on one shard of the mesh."""

    from gkx.operators.linear.cache_model import HermiteWindow
    from gkx.parallel.velocity_hermite import (
        _hermite_local_moment_head,
        hermite_halo_extend,
        hermite_halo_interior,
    )
    from gkx.terms.assembly import assemble_rhs_cached_with_fields
    from gkx.terms.fields import _solve_fields_impl
    from gkx.terms.linear_terms import mu_energy
    from gkx.terms.nonlinear import nonlinear_em_contribution

    # ``index`` covers the *extended* slab; field and flux moments read the
    # rows the shard actually owns, i.e. the interior window.
    interior = (
        slice(ghost_depth, ghost_depth + local.shape[2])
        if nm_chunks > 1
        else slice(None)
    )
    # Reduce Laguerre (and local species) before the Hermite all-reduce so
    # collectives carry (Ny, Nx, Nz) spatial moments instead of (Ns, Nl, rows).
    fields = _solve_fields_impl(
        local,
        cache,
        params,
        charge=params.charge_sign,
        density=params.density,
        temp=params.temp,
        mass=params.mass,
        tz=params.tz,
        vth=params.vth,
        fapar=jnp.asarray(params.fapar, dtype=real_dtype),
        w_bpar=jnp.asarray(term_cfg.bpar, dtype=real_dtype),
        axis_name="s",
        hermite_index=index[interior] if nm_chunks > 1 else None,
        hermite_axis="m",
        static_ops=static_ops,
    )
    head = (
        _hermite_local_moment_head(
            local,
            index=index[interior],
            rows=head_rows if nm_chunks > 1 else min(head_rows, local.shape[2]),
            chunks=nm_chunks,
        )
        if head_rows > 0
        else None
    )
    extended = hermite_halo_extend(
        local, chunks=nm_chunks, ghost_depth=ghost_depth, axis_name="m"
    )
    window = HermiteWindow(index=index, total=hermite_count)
    dG = assemble_rhs_cached_with_fields(
        extended,
        cache,
        params,
        fields,
        terms=linear_cfg,
        force_electrostatic_fields=term_cfg.apar == 0.0 and term_cfg.bpar == 0.0,
        hermite_window=window,
    )
    dG = hermite_halo_interior(dG, chunks=nm_chunks, ghost_depth=ghost_depth)
    if term_cfg.nonlinear == 0.0:
        return dG, fields, head
    flutter_halo = nm_chunks > 1 and term_cfg.apar != 0.0
    bracket_state = extended if flutter_halo else local
    bracket_rows = slice(None) if flutter_halo else interior
    bracket = nonlinear_em_contribution(
        bracket_state,
        phi=fields.phi,
        apar=fields.apar if term_cfg.apar != 0.0 else None,
        bpar=fields.bpar if term_cfg.bpar != 0.0 else None,
        Jl=cache.Jl,
        JlB=cache.JlB,
        tz=params.tz,
        vth=params.vth,
        sqrt_m=cache.sqrt_m[:, bracket_rows],
        sqrt_m_p1=cache.sqrt_m_p1[:, bracket_rows],
        kx_grid=cache.kx_grid,
        ky_grid=cache.ky_grid,
        ny_full=getattr(cache, "ny_full", None),
        nx_full=getattr(cache, "nx_full", None),
        dealias_mask=cache.dealias_mask,
        kxfac=cache.kxfac,
        weight=jnp.asarray(term_cfg.nonlinear, dtype=real_dtype),
        apar_weight=float(term_cfg.apar),
        bpar_weight=float(term_cfg.bpar),
        laguerre_to_grid=cache.laguerre_to_grid,
        laguerre_to_spectral=cache.laguerre_to_spectral,
        laguerre_roots=(
            mu_energy(cache, 2)
            if getattr(cache, "mu_grid", False)
            else cache.laguerre_roots
        ),
        laguerre_j0=cache.laguerre_j0,
        laguerre_j1_over_alpha=cache.laguerre_j1_over_alpha,
        b=cache.b,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
    )
    if flutter_halo:
        bracket = hermite_halo_interior(
            bracket, chunks=nm_chunks, ghost_depth=ghost_depth
        )
    return dG + _unfused(bracket), fields, head


def stage_from_host(value: Any, sharding: Any) -> Any:
    """Reuse equivalent layouts; use host placement for true repartitioning.

    Direct device-to-mesh resharding of a committed single-device array failed
    the two-GPU identity gate. Keep host placement for true repartitioning.

    Equivalent layouts retain the same shards/devices. Normalizing only their
    metadata avoids host fetches after linked-cover projection, including across
    processes.
    """

    if isinstance(value, jax.core.Tracer):
        return value
    current = getattr(value, "sharding", None)
    if current == sharding:
        return value
    if current is not None and current.is_equivalent_to(sharding, value.ndim):
        # Same shards/devices: normalize metadata without a host round trip.
        local = {shard.device: shard for shard in value.addressable_shards}
        target = sharding.addressable_devices_indices_map(value.shape)
        arrays = []
        for device, index in target.items():
            shard = local[device]
            if shard.index != index:
                raise ValueError("equivalent placement changed a local shard index")
            arrays.append(shard.data)
        if not arrays:
            raise ValueError("placement normalization requires an addressable shard")
        return jax.make_array_from_single_device_arrays(value.shape, sharding, arrays)
    # Each process copies only its own shards from host memory: device_put of a
    # host array onto a mesh spanning processes held N + 1 whole copies per device.
    host = np.asarray(jax.device_get(value))
    return jax.make_array_from_callback(host.shape, sharding, host.__getitem__)


def host_copy(value: Any) -> np.ndarray:
    """Whole array in this process's host memory, one shard on the devices at a time.

    ``process_allgather`` (and slicing a global array under ``jit``) first
    replicate the whole array on every device; a state that only fits the mesh
    in shards would not fit there. Each shard is sent by its owner instead.
    """

    from jax.experimental.multihost_utils import broadcast_one_to_all

    if not isinstance(getattr(value, "sharding", None), jax.sharding.NamedSharding):
        if getattr(value, "is_fully_addressable", True):
            return np.asarray(value)
        from jax.experimental.multihost_utils import process_allgather

        return np.asarray(process_allgather(value, tiled=True))  # other shardings

    def key(index):  # slices are unhashable before Python 3.12
        return tuple(s.indices(n) for s, n in zip(index, value.shape, strict=True))

    mine = {key(shard.index): shard.data for shard in value.addressable_shards}
    owners: dict[Any, tuple[int, Any]] = {}
    for device, index in value.sharding.devices_indices_map(value.shape).items():
        owners.setdefault(key(index), (device.process_index, index))
    out = np.empty(value.shape, value.dtype)
    size = value.sharding.shard_shape(value.shape)
    for k, (owner, index) in sorted(owners.items()):
        here = owner == jax.process_index()
        piece = np.asarray(mine[k]) if here else np.zeros(size, value.dtype)
        out[index] = broadcast_one_to_all(piece, is_source=here)
    return out


def _reject_unsharded_hermite_terms(term_cfg, params, plan) -> None:
    """Raise on the one term family a split Hermite axis cannot serve yet.

    The conserving-collision correction reads the ``m = 0, 1, 2`` moments of the
    *local* slab. Those are the global moments only on the Hermite block that
    owns them, so with the Hermite axis split the operator would quietly become a
    different one on every other shard. Species sharding is unaffected -- and
    species-first factoring means a two-device box with two species never enters
    this branch.
    """

    if int(plan.chunks.get("m", 1)) < 2 or float(term_cfg.collisions) == 0.0:
        return
    nu = np.asarray(jax.device_get(getattr(params, "nu", 0.0)), dtype=float)
    if not np.any(nu != 0.0):
        return
    raise NotImplementedError(
        "conserving collisions need the m = 0, 1, 2 moments summed across the "
        "Hermite mesh axis, which this route does not yet reduce; run with "
        f"{int(plan.chunks.get('s', 1))} devices for a species-only mesh, or "
        "with terms.collisions = 0."
    )


def _resolve_species_hermite_placement(
    G0, cache, params, *, plan, devices, num_devices
):
    """Return the mesh, plan, and every sharded leaf for one placement."""

    from gkx.parallel.state import (
        build_species_hermite_mesh,
        species_hermite_state_spec,
    )
    from gkx.parallel.velocity_plan import build_species_hermite_mesh_plan
    from gkx.solvers.linear.parallel_common import _resolve_parallel_devices

    if G0.ndim != 6:
        raise ValueError(
            "the species x Hermite route requires a 6D (Ns, Nl, Nm, Nky, Nkx, Nz) state"
        )
    device_list = (
        list(devices)
        if devices is not None
        else list(_resolve_parallel_devices(num_devices=num_devices))
    )
    resolved = plan or build_species_hermite_mesh_plan(
        tuple(G0.shape), num_devices=len(device_list)
    )
    mesh = build_species_hermite_mesh(resolved, devices=device_list)
    return mesh, resolved, species_hermite_state_spec(6)


def _build_species_hermite_mapped(
    G0,
    cache,
    params,
    grid,
    *,
    term_cfg,
    plan,
    mesh,
    state_spec,
    compressed_real_fft,
    laguerre_mode,
    vol_fac,
    flux_fac,
    return_fields=False,
):
    """Return the shard-mapped step callable, static-field builder, and sharded args."""

    import jax.sharding as jsharding

    ns = int(G0.shape[0])
    hermite_count = int(G0.shape[2])
    real_dtype = jnp.real(jnp.empty((), dtype=G0.dtype)).dtype
    rate = params.end_damping_rate(cache.dz * cache.damp_profile.shape[-1], real_dtype)
    params = replace(params, damp_ends_rate=rate)  # fastest species, as in serial
    nm_chunks = int(plan.chunks.get("m", 1))
    ghost_depth = int(plan.hermite_ghost_depth)
    (
        indices,
        windowed,
        window_specs,
        species_cache,
        species_specs,
        species_params,
    ) = _species_hermite_inputs(cache, params, ns, real_dtype, plan, hermite_count)
    linear_cfg = replace(term_cfg, nonlinear=0.0)
    index_spec = jsharding.PartitionSpec("m")
    names = tuple(species_cache) + tuple(windowed) + tuple(_SPECIES_PARAM_NAMES)
    values = (
        tuple(species_cache.values())
        + tuple(windowed.values())
        + tuple(species_params[name] for name in _SPECIES_PARAM_NAMES)
    )
    specs = (
        tuple(species_specs[name] for name in species_cache)
        + tuple(window_specs[name] for name in windowed)
        + (jsharding.PartitionSpec("s"),) * len(_SPECIES_PARAM_NAMES)
    )
    n_cache = len(species_cache) + len(windowed)
    mesh_axes = ("s", "m")

    def _unpack_shard(leaves):
        shard_cache = replace(cache, **dict(zip(names[:n_cache], leaves[:n_cache])))
        shard_params = replace(
            params, **dict(zip(_SPECIES_PARAM_NAMES, leaves[n_cache:], strict=True))
        )
        return shard_cache, shard_params

    def static_field_ops(*leaves):
        from gkx.terms.fields import _precompute_static_field_operators

        shard_cache, shard_params = _unpack_shard(leaves)
        return _precompute_static_field_operators(
            shard_cache,
            shard_params,
            real_dtype=real_dtype,
            w_bpar=term_cfg.bpar,
            axis_name="s",
        )

    def local_step(local, index, *leaves, static_ops=None):
        shard_cache, shard_params = _unpack_shard(leaves)
        dG, fields, head = _species_hermite_local_rhs(
            local,
            cache=shard_cache,
            params=shard_params,
            term_cfg=term_cfg,
            linear_cfg=linear_cfg,
            index=index,
            hermite_count=hermite_count,
            nm_chunks=nm_chunks,
            ghost_depth=ghost_depth,
            real_dtype=real_dtype,
            compressed_real_fft=compressed_real_fft,
            laguerre_mode=laguerre_mode,
            head_rows=_DIAGNOSTIC_MOMENT_ROWS
            if vol_fac is not None and flux_fac is not None
            else 0,
            static_ops=static_ops,
        )
        scalars = (
            _fused_scalar_diagnostics(
                local,
                head,
                fields,
                shard_cache,
                shard_params,
                grid,
                vol_fac=vol_fac,
                flux_fac=flux_fac,
                mesh_axes=mesh_axes,
                global_species=ns,
            )
            if vol_fac is not None and flux_fac is not None
            else None
        )
        return dG, fields if return_fields else scalars

    sharded = tuple(
        stage_from_host(value, jsharding.NamedSharding(mesh, spec))
        for value, spec in zip(values, specs, strict=True)
    )
    index_array = jax.device_put(
        np.asarray(indices, dtype=np.int32),
        jsharding.NamedSharding(mesh, index_spec),
    )
    return (
        local_step,
        static_field_ops,
        (index_array,) + sharded,
        (index_spec,) + specs,
        state_spec,
    )


def _species_hermite_mapped(*args, **kwargs):
    """Return the shard-mapped step callable plus its sharded argument tuple."""

    local_step, _static_ops_fn, operands, specs, state_spec = (
        _build_species_hermite_mapped(*args, **kwargs)
    )
    return local_step, operands, specs, state_spec


_EXECUTABLES: dict[str, Any] = {}

# jax < 0.7 cannot join the field solve's lax.cond branches under vma checking.
_CHECK_VMA = jax.__version_info__ >= (0, 7)
_TRACE_NAMES = ("Wg_t", "Wphi_t", "heat_flux_t", "particle_flux_t")


def integrate_nonlinear_species_hermite(
    G0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    dt: float,
    steps: int,
    method: str = "rk2",
    terms: TermConfig | None = None,
    grid: Any | None = None,
    vol_fac: jnp.ndarray | None = None,
    flux_fac: jnp.ndarray | None = None,
    plan: Any | None = None,
    devices: Any | None = None,
    num_devices: int | None = None,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    device_budget_bytes: int | None = None,
) -> SpeciesHermiteRun:
    """Integrate the nonlinear system on a species x Hermite ``shard_map`` mesh.

    The whole trajectory is one jitted ``lax.scan`` on the mesh, and the scalar
    traces are stacked from inside that scan rather than recomputed afterwards.
    Supplying ``grid`` with ``vol_fac``/``flux_fac`` turns the traces on; without
    them the route is compute-only and returns an empty trace map.
    """

    return _prepare_nonlinear_species_hermite(**locals())(G0)


def _prepare_nonlinear_species_hermite(
    G0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    dt: float,
    steps: int,
    method: str = "rk2",
    terms: TermConfig | None = None,
    grid: Any | None = None,
    vol_fac: jnp.ndarray | None = None,
    flux_fac: jnp.ndarray | None = None,
    plan: Any | None = None,
    devices: Any | None = None,
    num_devices: int | None = None,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    device_budget_bytes: int | None = None,
    status_callback: Callable[[str], None] | None = None,
) -> Callable[[jnp.ndarray], SpeciesHermiteRun]:
    """Stage fixed model operands once and return the shared trajectory callable."""

    _validate_steps(steps)
    method_key = _validate_explicit_method(method)
    term_cfg = terms or TermConfig()
    state_dtype = jnp.result_type(G0, jnp.complex64)
    state = jnp.asarray(G0, dtype=state_dtype)
    mesh, resolved, state_spec = _resolve_species_hermite_placement(
        state, cache, params, plan=plan, devices=devices, num_devices=num_devices
    )
    _reject_unsharded_hermite_terms(term_cfg, params, resolved)
    record = grid is not None and vol_fac is not None and flux_fac is not None
    local_step, static_field_ops, leaves, specs, state_spec = (
        _build_species_hermite_mapped(
            state,
            cache,
            params,
            grid,
            term_cfg=term_cfg,
            plan=resolved,
            mesh=mesh,
            state_spec=state_spec,
            compressed_real_fft=compressed_real_fft,
            laguerre_mode=laguerre_mode,
            vol_fac=vol_fac if record else None,
            flux_fac=flux_fac if record else None,
        )
    )
    projector = (
        _make_compressed_real_fft_projector(
            ny_full=source_ny_full(cache),
            nx=int(cache.kx.size),
            rows=int(cache.ky.size),
        )
        if compressed_real_fft
        else None
    )
    dt_val = _dt_array(dt, state_dtype)
    scalar_spec = jax.sharding.PartitionSpec()

    def local_scan(local, index, *rest):
        static_ops = static_field_ops(*rest)

        def rhs(value):
            return local_step(value, index, *rest, static_ops=static_ops)

        def step(carry, _unused):
            value = _project_local(carry, projector, state_dtype)
            k1, scalars = rhs(value)
            nxt = _explicit_stage_update(
                value,
                k1,
                dt_val,
                method=method_key,
                rhs_fn=lambda arg: (rhs(arg)[0], None),
                project_state=lambda arg: _project_local(arg, projector, state_dtype),
            )
            nxt = _project_local(nxt, projector, state_dtype)
            return nxt, (scalars if record else None)

        final, stacked = jax.lax.scan(step, local, xs=None, length=steps)
        return (final, stacked) if record else (final, None)

    out_specs = (
        (state_spec, (scalar_spec,) * len(_TRACE_NAMES))
        if record
        else (state_spec, None)
    )
    mapped = jax.shard_map(
        local_scan,
        mesh=mesh,
        in_specs=(state_spec,) + specs,
        out_specs=out_specs,
        axis_names={"s", "m"},
        check_vma=_CHECK_VMA,
    )
    compiled = jax.jit(mapped)
    keyed = cached_jit(mapped)
    sharding = jax.sharding.NamedSharding(mesh, state_spec)

    def execute(model_operands, value):
        args = (
            stage_from_host(jnp.asarray(value, dtype=state_dtype), sharding),
            *model_operands,
        )
        if any(isinstance(a, jax.core.Tracer) for a in jax.tree_util.tree_leaves(args)):
            # Inside an outer jit or grad the step is compiled with its caller:
            # there is no executable of its own to check.
            final, stacked = compiled(*args)
        else:
            # One executable per graph, constants and devices, kept across calls.
            key = keyed.key(*args)
            if (executable := _EXECUTABLES.get(key)) is None:
                if status_callback is not None:
                    status_callback("compiling the sharded step")
                executable = compiled.lower(*args).compile()
                if status_callback is not None:
                    status_callback("compiled the sharded step")
                if key is not None:
                    if len(_EXECUTABLES) >= 16:
                        _EXECUTABLES.pop(next(iter(_EXECUTABLES)))
                    _EXECUTABLES[key] = executable
            # Free memory changes between calls, so every call is checked.
            check_device_memory(executable, mesh.devices, device_budget_bytes)
            final, stacked = executable(*args)
        traces = dict(zip(_TRACE_NAMES, stacked, strict=True)) if record else {}
        return SpeciesHermiteRun(
            state=final,
            traces=traces,
            plan=resolved,
            mesh_shape=(
                int(resolved.chunks.get("s", 1)),
                int(resolved.chunks.get("m", 1)),
            ),
        )

    return jax.tree_util.Partial(execute, leaves)


def _prepare_species_hermite_rhs(
    G0,
    cache,
    params,
    *,
    terms,
    plan,
    devices,
    compressed_real_fft=True,
    laguerre_mode="grid",
):
    """Return the staged named RHS and its global state placement."""
    mesh, resolved, state_spec = _resolve_species_hermite_placement(
        G0, cache, params, plan=plan, devices=devices, num_devices=None
    )
    _reject_unsharded_hermite_terms(terms, params, resolved)
    local, static_field_ops, leaves, specs, _ = _build_species_hermite_mapped(
        G0,
        cache,
        params,
        None,
        term_cfg=terms,
        plan=resolved,
        mesh=mesh,
        state_spec=state_spec,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        vol_fac=None,
        flux_fac=None,
        return_fields=True,
    )
    replicated = jax.sharding.PartitionSpec()
    static_ops = jax.shard_map(
        static_field_ops,
        mesh=mesh,
        in_specs=specs[1:],
        out_specs=replicated,
        axis_names={"s", "m"},
        check_vma=_CHECK_VMA,
    )(*leaves[1:])
    mapped = jax.shard_map(
        lambda state, ops, index, *rest: local(state, index, *rest, static_ops=ops),
        mesh=mesh,
        in_specs=(state_spec, replicated) + specs,
        out_specs=(state_spec, replicated),
        axis_names={"s", "m"},
        check_vma=_CHECK_VMA,
    )
    sharding = jax.sharding.NamedSharding(mesh, state_spec)

    def execute(operands, state):
        return mapped(stage_from_host(state, sharding), *operands)

    return jax.tree_util.Partial(execute, (static_ops,) + leaves), sharding


def mesh_streaming_operator(state: Any) -> Callable[..., Any] | None:
    """Apply the CFL streaming operator on ``state``'s species x Hermite mesh.

    Returns the ``mesh_operator`` of ``measured_streaming_frequency``, or ``None``
    off the mesh. Each device applies the run's named RHS to its own shards, so the
    31-vector Krylov basis is never whole on a device. Compiled once per deck and
    placement; the RHS operands span every process, so they are arguments.
    """

    from gkx.parallel.state import species_hermite_state_spec
    from gkx.parallel.velocity_plan import build_species_hermite_mesh_plan

    placed = not isinstance(state, jax.core.Tracer) and np.ndim(state) == 6
    sharding: Any = getattr(state, "sharding", None) if placed else None
    mesh: Any = getattr(sharding, "mesh", None)
    if getattr(mesh, "axis_names", None) != ("s", "m") or not sharding.is_equivalent_to(
        jax.sharding.NamedSharding(mesh, species_hermite_state_spec(6)), 6
    ):
        return None

    def build(keep, cache, params, terms, shape, dtype):
        rhs, _ = _prepare_species_hermite_rhs(
            jax.ShapeDtypeStruct(shape, dtype),
            cache,
            params,
            terms=terms,
            plan=build_species_hermite_mesh_plan(shape, num_devices=mesh.size),
            devices=list(mesh.devices.flat),
        )
        apply = cached_jit(lambda G, rhs: keep * rhs(keep * G)[0])
        return (lambda G: apply(G, rhs)), sharding

    return build


def _project_local(value, projector, dtype):
    """Apply the Hermitian projector to one shard, if the run uses one."""

    if projector is not None:
        value = projector(value)
    return jnp.asarray(value, dtype=dtype)


__all__ = [
    "SpeciesHermiteRun",
    "stage_from_host",
    "integrate_nonlinear_sharded",
    "integrate_nonlinear_species_hermite",
]
