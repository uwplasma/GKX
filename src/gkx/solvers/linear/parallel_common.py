"""Device and term helpers of the species-parallel linear route and the species-Hermite mesh."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import (
    _SPECIES_PARAM_NAMES,
    LinearParams,
    LinearTerms,
)


def _is_electrostatic_slice_terms(terms: LinearTerms | None) -> bool:
    term_weights = terms if terms is not None else LinearTerms()
    return (
        float(term_weights.collisions) == 0.0
        and float(term_weights.hypercollisions) == 0.0
        and float(term_weights.hyperdiffusion) == 0.0
        and float(term_weights.end_damping) == 0.0
        and float(term_weights.apar) == 0.0
        and float(term_weights.bpar) == 0.0
    )


def _is_electrostatic_field_terms(terms: LinearTerms | None) -> bool:
    term_weights = terms if terms is not None else LinearTerms()
    return float(term_weights.apar) == 0.0 and float(term_weights.bpar) == 0.0


def _resolve_parallel_devices(
    *, num_devices: int | None = None, devices: Any | None = None
) -> list[Any]:
    """Return an explicit device list for opt-in parallel diagnostics."""

    if devices is None:
        device_list = list(jax.devices())
        if num_devices is not None:
            device_count = int(num_devices)
            if device_count < 1:
                raise ValueError("num_devices must be >= 1")
            if len(device_list) < device_count:
                raise ValueError(
                    f"requested {device_count} devices, but only {len(device_list)} are available"
                )
            device_list = device_list[:device_count]
    else:
        device_list = list(devices)
        if num_devices is not None and int(num_devices) != len(device_list):
            raise ValueError("num_devices must match the explicit devices list length")
    if not device_list:
        raise ValueError("at least one device is required")
    return device_list


def prepare_electrostatic_species_inputs(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    num_devices: int | None = None,
    devices: Any | None = None,
    replicate_cache: bool = True,
) -> tuple[jnp.ndarray, LinearCache, LinearParams]:
    """Place concrete inputs from host memory; preserve traced inputs for AD/JIT."""

    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from gkx.operators.linear.params import _as_species_array

    arr = jnp.asarray(G)
    if arr.ndim != 6:
        raise ValueError("species preparation requires a 6D multi-species state")
    ns = int(arr.shape[0])
    device_list = _resolve_parallel_devices(num_devices=num_devices, devices=devices)
    if len(device_list) != ns:
        raise ValueError("species preparation requires one device per species")

    mesh = Mesh(np.asarray(device_list), ("species",))
    state_sharding = NamedSharding(
        mesh, PartitionSpec("species", None, None, None, None, None)
    )
    jl_sharding = NamedSharding(mesh, PartitionSpec("species", None, None, None, None))
    b_sharding = NamedSharding(mesh, PartitionSpec("species", None, None, None))
    vector_sharding = NamedSharding(mesh, PartitionSpec("species"))
    replicated_sharding = NamedSharding(mesh, PartitionSpec())

    def from_host(value: Any, sharding: NamedSharding) -> jnp.ndarray:
        if isinstance(value, jax.core.Tracer):
            return value
        return jax.device_put(np.asarray(jax.device_get(value)), sharding)

    replicated_cache = (
        jax.tree.map(lambda value: from_host(value, replicated_sharding), cache)
        if replicate_cache
        else cache
    )
    prepared_cache = replace(
        replicated_cache,
        Jl=from_host(cache.Jl, jl_sharding),
        JlB=from_host(cache.JlB, jl_sharding),
        b=from_host(cache.b, b_sharding),
    )
    prepared_values: dict[str, Any] = {
        name: from_host(
            _as_species_array(getattr(params, name), ns, name), vector_sharding
        )
        for name in _SPECIES_PARAM_NAMES
    }
    prepared_params = replace(params, **prepared_values)
    return from_host(arr, state_sharding), prepared_cache, prepared_params


__all__ = [
    "_is_electrostatic_field_terms",
    "_is_electrostatic_slice_terms",
    "prepare_electrostatic_species_inputs",
    "_resolve_parallel_devices",
]
