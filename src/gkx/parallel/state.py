"""Helpers for multi-device sharding of GK state arrays."""

from __future__ import annotations

from typing import Any, Iterable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def _mesh_from_devices(
    devices: Iterable[jax.Device] | None,
    axis_name: str,
) -> Mesh | None:
    device_list = list(devices) if devices is not None else list(jax.devices())
    if len(device_list) < 2:
        return None
    return Mesh(np.array(device_list), (axis_name,))


def resolve_state_sharding(
    G0: jnp.ndarray,
    spec: str | None,
    *,
    axis_name: str = "d",
    devices: Iterable[jax.Device] | None = None,
) -> NamedSharding | None:
    """Return a NamedSharding for the packed state, or None if disabled.

    Parameters
    ----------
    G0 : jnp.ndarray
        Initial state array with shape (Nl, Nm, Ny, Nx, Nz) or
        (Ns, Nl, Nm, Ny, Nx, Nz).
    spec : str | None
        Sharding directive. Allowed values:
        - None / "none" / "off": disable sharding
        - "auto" or "ky": shard along ky (recommended default)
        - "kx", "z", "l", "m", "species": shard along the named axis
    axis_name : str
        Mesh axis name for the sharded dimension.
    devices : Iterable[jax.Device] | None
        Optional explicit device list (useful for tests).
    """

    if spec is None:
        return None
    key = str(spec).strip().lower()
    if key in {"", "none", "off", "false", "0"}:
        return None
    if key == "auto":
        key = "ky"

    axis_map = {
        "ky": "ky",
        "kx": "kx",
        "z": "z",
        "l": "l",
        "m": "m",
        "species": "s",
        "s": "s",
    }
    if key not in axis_map:
        raise ValueError(
            "state_sharding must be one of 'auto', 'ky', 'kx', 'z', 'l', 'm', 'species', or 'none'"
        )

    mesh = _mesh_from_devices(devices, axis_name)
    if mesh is None:
        return None

    if G0.ndim == 5:
        dims = ["l", "m", "ky", "kx", "z"]
    elif G0.ndim == 6:
        dims = ["s", "l", "m", "ky", "kx", "z"]
    else:
        raise ValueError("G0 must have 5 or 6 dimensions for sharding")

    target_dim = axis_map[key]
    if target_dim not in dims:
        raise ValueError(
            f"Cannot shard along '{target_dim}' for state with dims {dims}"
        )

    spec_list: list[str | None] = [None] * len(dims)
    spec_list[dims.index(target_dim)] = axis_name
    return NamedSharding(mesh, PartitionSpec(*spec_list))


SPECIES_MESH_AXIS = "s"
HERMITE_MESH_AXIS = "m"


def build_species_hermite_mesh(
    plan,
    *,
    devices: Iterable[jax.Device] | None = None,
) -> Mesh:
    """Return the 2-D ``(species, hermite)`` device mesh a plan asks for.

    Species vary slowest so that a species-only mesh keeps each species'
    devices adjacent, which makes the halo-free configuration the natural one
    on a two-GPU box.
    """

    device_list = list(devices) if devices is not None else list(jax.devices())
    ns_chunks = int(plan.chunks.get(SPECIES_MESH_AXIS, 1))
    nm_chunks = int(plan.chunks.get(HERMITE_MESH_AXIS, 1))
    needed = ns_chunks * nm_chunks
    if len(device_list) < needed:
        raise ValueError(
            f"the ({ns_chunks}, {nm_chunks}) species-Hermite mesh needs {needed} "
            f"devices, but {len(device_list)} are visible"
        )
    grid = np.array(device_list[:needed], dtype=object).reshape(ns_chunks, nm_chunks)
    return Mesh(grid, (SPECIES_MESH_AXIS, HERMITE_MESH_AXIS))


def species_hermite_state_spec(ndim: int) -> PartitionSpec:
    """Return ``P('s', None, 'm', None, None, None)`` for a packed state.

    ``(ky, kx)``, Laguerre and ``z`` stay replicated: every FFT in the bracket
    and in parallel streaming runs over one of them, so sharding any of them
    would put a distributed transpose inside the RHS.
    """

    if ndim == 6:
        return PartitionSpec(
            SPECIES_MESH_AXIS, None, HERMITE_MESH_AXIS, None, None, None
        )
    if ndim == 5:
        return PartitionSpec(None, HERMITE_MESH_AXIS, None, None, None)
    raise ValueError("packed state must have 5 or 6 dimensions")


def resolve_species_hermite_sharding(
    G0: jnp.ndarray,
    plan,
    *,
    devices: Iterable[jax.Device] | None = None,
    mesh: Mesh | None = None,
) -> NamedSharding:
    """Return the ``NamedSharding`` that places a packed state on the mesh."""

    resolved = (
        mesh if mesh is not None else build_species_hermite_mesh(plan, devices=devices)
    )
    return NamedSharding(resolved, species_hermite_state_spec(int(G0.ndim)))


def _pad_axis(a: jnp.ndarray, axis: int, pad: int) -> jnp.ndarray:
    if pad == 0:
        return a
    widths = [(0, 0)] * a.ndim
    widths[axis] = (0, pad)
    return jnp.pad(a, widths, mode="edge")


def _pad_factor(fac: tuple, pad: int) -> tuple:
    dinv, d, lo, up, el, eu, *dense = fac  # dense: optional inverse, chain axis 0
    return (
        _pad_axis(dinv, 1, pad),
        _pad_axis(d, 0, pad),
        _pad_axis(lo, 1, pad),
        _pad_axis(up, 1, pad),
        el,
        eu,
        *(_pad_axis(inv, 0, pad) for inv in dense),
    )


def _factor_spec(fac: tuple) -> tuple:
    _, _, _, _, el, eu, *dense = fac
    return (
        PartitionSpec(None, "c"),
        PartitionSpec("c"),
        PartitionSpec(None, "c"),
        PartitionSpec(None, "c"),
        PartitionSpec() if el is not None else None,
        PartitionSpec() if eu is not None else None,
        *(PartitionSpec("c") for _ in dense),
    )


def shard_chain_apply(
    local_apply: Any, g: Any, x: jnp.ndarray, devices: Any = None
) -> jnp.ndarray:
    """Apply ``local_apply`` over decoupled twist-shift chains across ``devices``.

    Without ``devices`` the chains are split only on a multi-process run, where
    the factors already sit on every device. One process with several GPUs
    keeps them on one: moving them per call cost 6 to 7 times the one-GPU
    solve (A100, 144 and 272 chains).
    """
    force = devices is not None
    dev_list = list(devices) if force else list(jax.devices())
    n_chains = int(x.shape[0])
    if not force and (jax.process_count() == 1 or n_chains < len(dev_list)):
        return local_apply(g.factors, g.bu, g.w, g.cap, g.dr, g.dc, x)
    pad = (-n_chains) % len(dev_list)
    mesh = Mesh(np.asarray(dev_list, dtype=object), ("c",))
    rep = NamedSharding(mesh, PartitionSpec())
    args = (
        tuple(_pad_factor(f, pad) for f in g.factors),
        tuple(_pad_axis(b, 0, pad) for b in g.bu),
        tuple(_pad_axis(wg, 0, pad) for wg in g.w),
        _pad_axis(g.cap, 0, pad),
        _pad_axis(g.dr, 0, pad),
        _pad_axis(g.dc, 0, pad),
        _pad_axis(x, 0, pad),
    )
    args = jax.tree_util.tree_map(
        lambda a: (
            jax.lax.with_sharding_constraint(a, rep) if isinstance(a, jax.Array) else a
        ),
        args,
    )
    in_specs = (
        tuple(_factor_spec(f) for f in g.factors),
        tuple(PartitionSpec("c") for _ in g.bu),
        tuple(PartitionSpec("c") for _ in g.w),
        PartitionSpec("c"),
        PartitionSpec("c"),
        PartitionSpec("c"),
        PartitionSpec("c"),
    )
    smap: Any = jax.shard_map
    out = smap(
        local_apply,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=PartitionSpec("c"),
        check_vma=False,
    )(*args)
    out = jax.lax.with_sharding_constraint(out, rep)
    return out[:n_chains]


def replicate_for_multiprocess(tree: Any) -> Any:
    """Promote local arrays to replicated global arrays on multi-process runs."""
    if jax.process_count() <= 1:
        return tree
    n_dev = jax.device_count()
    rep = NamedSharding(
        Mesh(np.asarray(jax.devices(), dtype=object), ("c",)), PartitionSpec()
    )
    return jax.tree_util.tree_map(
        lambda a: (
            jax.make_array_from_process_local_data(rep, np.asarray(a))
            if isinstance(a, jax.Array)
            and not isinstance(a, jax.core.Tracer)
            and a.sharding.num_devices < n_dev
            else a
        ),
        tree,
    )


__all__ = [
    "HERMITE_MESH_AXIS",
    "SPECIES_MESH_AXIS",
    "build_species_hermite_mesh",
    "resolve_species_hermite_sharding",
    "resolve_state_sharding",
    "species_hermite_state_spec",
]
