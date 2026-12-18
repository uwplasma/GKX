"""Velocity-sharded electrostatic slice routes for the linear RHS."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.moments import build_H
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
    _SPECIES_PARAM_NAMES,
)
from gkx.solvers.linear.parallel_common import (
    _is_electrostatic_slice_terms,
    _resolve_parallel_devices,
)
from gkx.solvers.linear.parallel_streaming import (
    _streaming_electrostatic_from_phi_velocity_sharded,
)

_FUSED_ELECTROSTATIC_SLICE_KERNEL_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def _fused_electrostatic_route_setup(
    arr: jnp.ndarray,
    *,
    plan: Any,
    devices: Any,
    axis_name: str,
) -> SimpleNamespace:
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    dims = ("l", "m", "ky", "kx", "z")
    m_axis = dims.index("m")
    m_chunks = int(plan.chunks.get("m", 1))
    if m_chunks <= 1:
        raise ValueError("fused Hermite route requires more than one Hermite chunk")
    if int(arr.shape[m_axis]) % m_chunks != 0:
        raise ValueError("Hermite dimension must divide evenly across Hermite chunks")
    active_non_hermite = tuple(axis for axis in plan.active_axes if axis != "m")
    if active_non_hermite:
        raise NotImplementedError(
            "fused electrostatic slice route currently supports only an active 'm' axis"
        )

    device_list = list(devices)
    if len(device_list) < m_chunks:
        raise ValueError("not enough devices for the requested Hermite decomposition")

    mesh = Mesh(np.asarray(device_list[:m_chunks]), (axis_name,))
    spec_list: list[str | None] = [None] * arr.ndim
    spec_list[m_axis] = axis_name
    state_spec = PartitionSpec(*spec_list)
    return SimpleNamespace(
        m_axis=m_axis,
        m_chunks=m_chunks,
        local_m=int(arr.shape[m_axis]) // m_chunks,
        device_list=device_list,
        mesh=mesh,
        state_spec=state_spec,
        phi_spec=PartitionSpec(None, None, None),
        sharding=NamedSharding(mesh, state_spec),
        prev_pairs=tuple((idx, idx + 1) for idx in range(m_chunks - 1)),
        next_pairs=tuple((idx, idx - 1) for idx in range(1, m_chunks)),
    )


def _fused_electrostatic_constants(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    *,
    local_m: int,
) -> SimpleNamespace:
    from gkx.core_velocity import laguerre_gyroaverage_neighbors
    from gkx.parallel.velocity_drive import _normalise_single_species_b
    from gkx.operators.linear.streaming import (
        grad_z_periodic as operator_grad_z_periodic,
        shift_axis as operator_shift_axis,
    )

    real_dtype = jnp.real(arr).dtype
    root_b, ny_full = jnp.sqrt(cache.bmag), getattr(cache, "ny_full", None)
    jl = jnp.asarray(cache.Jl)
    if jl.ndim == 5:
        jl = jl[0]
    jl_m1, jl_p1 = laguerre_gyroaverage_neighbors(
        jl, _normalise_single_species_b(cache.b), axis=0
    )
    charge_s = jnp.asarray(params.charge_sign, dtype=real_dtype).reshape(-1)[0]
    density_s = jnp.asarray(params.density, dtype=real_dtype).reshape(-1)[0]
    tau = jnp.asarray(params.tau_e, dtype=real_dtype)
    tz_s = jnp.asarray(params.tz, dtype=real_dtype).reshape(-1)[0]
    zt = jnp.where(tz_s == 0.0, 0.0, 1.0 / tz_s)
    g0 = jnp.sum(jl * jl, axis=0)
    qneut = density_s * charge_s * zt * (1.0 - g0)
    denominator = tau + qneut
    ell = jnp.arange(arr.shape[0], dtype=real_dtype).reshape((arr.shape[0], 1, 1, 1, 1))
    return SimpleNamespace(
        real_dtype=real_dtype,
        jl=jl,
        charge_s=charge_s,
        density_s=density_s,
        tau=tau,
        tz_s=tz_s,
        zt=zt,
        vth_s=jnp.asarray(params.vth, dtype=real_dtype).reshape(-1)[0],
        den_safe=jnp.where(denominator == 0.0, jnp.inf, denominator),
        qneut=qneut,
        jacobian=getattr(cache, "jacobian", None),
        ky=getattr(cache, "ky", None),
        kx=getattr(cache, "kx", None),
        mask0=None if cache.mask0 is None else jnp.asarray(cache.mask0),
        ell=ell,
        ell_p1=ell + 1.0,
        bgrad=jnp.asarray(cache.bgrad, dtype=real_dtype).reshape(
            (1, 1, 1, 1, int(jnp.asarray(cache.bgrad).shape[-1]))
        ),
        cv=jnp.asarray(cache.cv_d, dtype=real_dtype).reshape(
            (1, 1) + tuple(jnp.asarray(cache.cv_d).shape)
        ),
        gb=jnp.asarray(cache.gb_d, dtype=real_dtype).reshape(
            (1, 1) + tuple(jnp.asarray(cache.gb_d).shape)
        ),
        omega_d_scale=jnp.asarray(params.omega_d_scale, dtype=real_dtype),
        kpar_scale=jnp.asarray(params.kpar_scale, dtype=real_dtype),
        imag=jnp.asarray(1j, dtype=arr.dtype),
        omega_star_s=(
            jnp.asarray(1j, dtype=arr.dtype)
            * jnp.asarray(params.omega_star_scale, dtype=real_dtype)
            * jnp.asarray(cache.ky, dtype=real_dtype)
        ).reshape((1, int(jnp.asarray(cache.ky).shape[0]), 1, 1)),
        tprim_s=jnp.asarray(params.tprim, dtype=real_dtype).reshape(-1)[0],
        fprim_s=jnp.asarray(params.fprim, dtype=real_dtype).reshape(-1)[0],
        jl_m1=jl_m1,
        jl_p1=jl_p1,
        l4=jnp.asarray(cache.l4, dtype=real_dtype).reshape((arr.shape[0], 1, 1, 1)),
        w_streaming=jnp.asarray(term_weights.streaming, dtype=real_dtype),
        w_mirror=jnp.asarray(term_weights.mirror, dtype=real_dtype),
        w_curv=jnp.asarray(term_weights.curvature, dtype=real_dtype),
        w_gradb=jnp.asarray(term_weights.gradb, dtype=real_dtype),
        w_diamag=jnp.asarray(term_weights.diamagnetic, dtype=real_dtype),
        local_m_index=jnp.arange(local_m, dtype=jnp.int32).reshape(
            (1, local_m, 1, 1, 1)
        ),
        # Skew-symmetric streaming derivative, see gkx.terms.linear_terms.
        grad_z=lambda value, **kw: (
            root_b * operator_grad_z_periodic(value / root_b, ny_full=ny_full, **kw)
        ),
        shift_axis=operator_shift_axis,
        kz=cache.kz,
    )


def _fused_hermite_shift(
    local: jnp.ndarray,
    *,
    offset: int,
    axis_name: str,
    prev_pairs: tuple[tuple[int, int], ...],
    next_pairs: tuple[tuple[int, int], ...],
) -> jnp.ndarray:
    depth = abs(int(offset))
    if depth == 0:
        return local
    if offset < 0:
        boundary = local[:, -depth:, ...]
        received = jax.lax.ppermute(boundary, axis_name, prev_pairs)
        return jnp.concatenate([received, local[:, :-depth, ...]], axis=1)
    boundary = local[:, :depth, ...]
    received = jax.lax.ppermute(boundary, axis_name, next_pairs)
    return jnp.concatenate([local[:, depth:, ...], received], axis=1)


def _fused_mode_coordinates(
    *,
    axis_name: str,
    local_m: int,
    local_m_index: jnp.ndarray,
    real_dtype: Any,
    local_dtype: Any,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    global_m = jax.lax.axis_index(axis_name) * local_m + local_m_index
    return global_m, global_m.astype(real_dtype), (global_m == 0).astype(local_dtype)


def _fused_electrostatic_phi(
    local: jnp.ndarray,
    data: SimpleNamespace,
    *,
    m0: jnp.ndarray,
    axis_name: str,
) -> jnp.ndarray:
    from gkx.terms.fields import _zonal_adiabatic_correction

    local_gm0 = jnp.sum(local * m0, axis=1)
    local_nbar = data.density_s * data.charge_s * jnp.sum(data.jl * local_gm0, axis=0)
    nbar = jax.lax.psum(local_nbar, axis_name)
    phi_avg = _zonal_adiabatic_correction(
        nbar,
        data.qneut,
        data.tau,
        jacobian=data.jacobian,
        ky=data.ky,
        charge=data.charge_s,
        kx=data.kx,
    )
    phi = (nbar + data.tau * phi_avg[..., None]) / data.den_safe
    return phi if data.mask0 is None else jnp.where(data.mask0, 0.0, phi)


def _fused_streaming_term(
    local: jnp.ndarray,
    phi: jnp.ndarray,
    data: SimpleNamespace,
    route: SimpleNamespace,
    *,
    global_m: jnp.ndarray,
    global_m_real: jnp.ndarray,
    axis_name: str,
) -> jnp.ndarray:
    dlocal_dz = data.grad_z(local, kz=data.kz)
    lower = _fused_hermite_shift(
        dlocal_dz,
        offset=-1,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    upper = _fused_hermite_shift(
        dlocal_dz,
        offset=1,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    streaming = -data.vth_s * (
        jnp.sqrt(global_m_real + 1.0) * upper + jnp.sqrt(global_m_real) * lower
    )
    field_drive_m1 = (global_m == 1).astype(local.dtype) * (
        -data.zt * data.vth_s * data.jl * phi
    )[:, None, ...]
    return streaming + data.kpar_scale * data.grad_z(field_drive_m1, kz=data.kz)


def _fused_distribution_with_field(
    local: jnp.ndarray,
    phi: jnp.ndarray,
    data: SimpleNamespace,
    *,
    m0: jnp.ndarray,
) -> jnp.ndarray:
    return local + m0 * (data.zt * data.jl * phi)[:, None, ...]


def _fused_mirror_term(
    h: jnp.ndarray,
    data: SimpleNamespace,
    route: SimpleNamespace,
    *,
    global_m_real: jnp.ndarray,
    axis_name: str,
) -> jnp.ndarray:
    h_m_p1 = _fused_hermite_shift(
        h,
        offset=1,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    h_m_m1 = _fused_hermite_shift(
        h,
        offset=-1,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    mirror_term = (
        -jnp.sqrt(global_m_real + 1.0) * (data.ell + 0.5) * h_m_p1
        - jnp.sqrt(global_m_real + 1.0) * data.ell * data.shift_axis(h_m_p1, -1, axis=0)
        + jnp.sqrt(global_m_real) * (data.ell + 0.5) * h_m_m1
        + jnp.sqrt(global_m_real) * data.ell_p1 * data.shift_axis(h_m_m1, 1, axis=0)
    )
    return -data.vth_s * data.bgrad * mirror_term


def _fused_curvature_gradb_terms(
    h: jnp.ndarray,
    data: SimpleNamespace,
    route: SimpleNamespace,
    *,
    global_m_real: jnp.ndarray,
    axis_name: str,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    h_m_p2 = _fused_hermite_shift(
        h,
        offset=2,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    h_m_m2 = _fused_hermite_shift(
        h,
        offset=-2,
        axis_name=axis_name,
        prev_pairs=route.prev_pairs,
        next_pairs=route.next_pairs,
    )
    curv_term = (
        jnp.sqrt((global_m_real + 1.0) * (global_m_real + 2.0)) * h_m_p2
        + (2.0 * global_m_real + 1.0) * h
        + jnp.sqrt(global_m_real * (global_m_real - 1.0)) * h_m_m2
    )
    gradb_term = (
        (data.ell + 1.0) * data.shift_axis(h, 1, axis=0)
        + (2.0 * data.ell + 1.0) * h
        + data.ell * data.shift_axis(h, -1, axis=0)
    )
    curvature = -(data.imag * data.tz_s * data.omega_d_scale * data.cv) * curv_term
    gradb = -(data.imag * data.tz_s * data.omega_d_scale * data.gb) * gradb_term
    return curvature, gradb


def _fused_diamagnetic_term(
    phi: jnp.ndarray,
    data: SimpleNamespace,
    *,
    global_m: jnp.ndarray,
    local_dtype: Any,
) -> jnp.ndarray:
    drive_m0 = (
        data.omega_star_s
        * phi
        * (
            data.jl_m1 * (data.l4 * data.tprim_s)
            + data.jl * (data.fprim_s + 2.0 * data.l4 * data.tprim_s)
            + data.jl_p1 * ((data.l4 + 1.0) * data.tprim_s)
        )
    )
    drive_m2 = (
        data.omega_star_s
        * phi
        * data.jl
        * (data.tprim_s / jnp.sqrt(jnp.asarray(2.0, dtype=data.real_dtype)))
    )
    diamagnetic = (global_m == 0).astype(local_dtype) * drive_m0[:, None, ...]
    return diamagnetic + (global_m == 2).astype(local_dtype) * drive_m2[:, None, ...]


def _fused_electrostatic_rhs_kernel(
    local: jnp.ndarray,
    data: SimpleNamespace,
    route: SimpleNamespace,
    *,
    axis_name: str,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    global_m, global_m_real, m0 = _fused_mode_coordinates(
        axis_name=axis_name,
        local_m=route.local_m,
        local_m_index=data.local_m_index,
        real_dtype=data.real_dtype,
        local_dtype=local.dtype,
    )
    phi = _fused_electrostatic_phi(local, data, m0=m0, axis_name=axis_name)
    streaming = _fused_streaming_term(
        local,
        phi,
        data,
        route,
        global_m=global_m,
        global_m_real=global_m_real,
        axis_name=axis_name,
    )
    h = _fused_distribution_with_field(local, phi, data, m0=m0)
    mirror = _fused_mirror_term(
        h,
        data,
        route,
        global_m_real=global_m_real,
        axis_name=axis_name,
    )
    curvature, gradb = _fused_curvature_gradb_terms(
        h,
        data,
        route,
        global_m_real=global_m_real,
        axis_name=axis_name,
    )
    diamagnetic = _fused_diamagnetic_term(
        phi,
        data,
        global_m=global_m,
        local_dtype=local.dtype,
    )
    rhs = (
        data.w_streaming * streaming
        + data.w_mirror * mirror
        + data.w_curv * curvature
        + data.w_gradb * gradb
        + data.w_diamag * diamagnetic
    )
    return rhs, phi


def _fused_electrostatic_cache_key(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    route: SimpleNamespace,
    axis_name: str,
) -> tuple[Any, ...]:
    return (
        "electrostatic_linear_slices_fused",
        tuple(int(x) for x in arr.shape),
        str(arr.dtype),
        id(cache),
        id(params),
        float(term_weights.streaming),
        float(term_weights.mirror),
        float(term_weights.curvature),
        float(term_weights.gradb),
        float(term_weights.diamagnetic),
        tuple(str(device) for device in route.device_list[: route.m_chunks]),
        axis_name,
    )


def _cached_fused_electrostatic_kernel(
    fused: Any,
    route: SimpleNamespace,
    cache_key: tuple[Any, ...],
    *,
    axis_name: str,
) -> tuple[Any, Any]:
    cached = _FUSED_ELECTROSTATIC_SLICE_KERNEL_CACHE.get(cache_key)
    if cached is None:
        mapped = jax.jit(
            jax.shard_map(
                fused,
                mesh=route.mesh,
                in_specs=route.state_spec,
                out_specs=(route.state_spec, route.phi_spec),
                axis_names={axis_name},
            )
        )
        cached = (mapped, route.sharding)
        _FUSED_ELECTROSTATIC_SLICE_KERNEL_CACHE[cache_key] = cached
    return cached


def _linear_rhs_electrostatic_slices_velocity_sharded_fused(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    *,
    plan: Any,
    devices: Any,
    axis_name: str = "m",
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fuse the current single-species periodic electrostatic shard-map route."""

    route = _fused_electrostatic_route_setup(
        arr,
        plan=plan,
        devices=devices,
        axis_name=axis_name,
    )
    data = _fused_electrostatic_constants(
        arr,
        cache,
        params,
        term_weights,
        local_m=route.local_m,
    )

    def fused(local):
        return _fused_electrostatic_rhs_kernel(local, data, route, axis_name=axis_name)

    cache_key = _fused_electrostatic_cache_key(
        arr,
        cache,
        params,
        term_weights,
        route,
        axis_name,
    )
    mapped, sharding = _cached_fused_electrostatic_kernel(
        fused,
        route,
        cache_key,
        axis_name=axis_name,
    )
    return mapped(jax.device_put(arr, sharding))


def _serial_electrostatic_phi(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    plan: Any,
    device_list: list[Any],
) -> jnp.ndarray:
    from gkx.parallel.velocity import electrostatic_phi_shard_map

    return electrostatic_phi_shard_map(
        arr,
        plan,
        Jl=cache.Jl,
        tau_e=params.tau_e,
        charge=params.charge_sign,
        density=params.density,
        tz=params.tz,
        mask0=cache.mask0,
        devices=device_list,
        jacobian=getattr(cache, "jacobian", None),
        ky=getattr(cache, "ky", None),
        kx=getattr(cache, "kx", None),
    )


def _serial_streaming_contribution(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    phi: jnp.ndarray,
    *,
    plan: Any,
    device_list: list[Any],
    real_dtype: Any,
) -> jnp.ndarray:
    if float(term_weights.streaming) == 0.0:
        return jnp.zeros_like(arr)
    streaming = _streaming_electrostatic_from_phi_velocity_sharded(
        arr,
        cache,
        params,
        phi=phi,
        plan=plan,
        devices=device_list,
    )
    return jnp.asarray(term_weights.streaming, dtype=real_dtype) * streaming


def _serial_electrostatic_distribution(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    phi: jnp.ndarray,
    *,
    real_dtype: Any,
) -> jnp.ndarray:
    return build_H(arr, cache.Jl, phi, jnp.asarray([params.tz], dtype=real_dtype))


def _serial_mirror_contribution(
    H: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    *,
    plan: Any,
    device_list: list[Any],
    real_dtype: Any,
) -> jnp.ndarray:
    from gkx.parallel.velocity import mirror_drift_shard_map

    if float(term_weights.mirror) == 0.0:
        return jnp.zeros_like(H)
    return mirror_drift_shard_map(
        H,
        plan,
        vth=jnp.asarray([params.vth], dtype=real_dtype),
        bgrad=cache.bgrad,
        ell=cache.l,
        sqrt_m=cache.sqrt_m,
        sqrt_m_p1=cache.sqrt_m_p1,
        weight=jnp.asarray(term_weights.mirror, dtype=real_dtype),
        devices=device_list,
    )


def _serial_curvature_gradb_contribution(
    H: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    *,
    plan: Any,
    device_list: list[Any],
    real_dtype: Any,
) -> jnp.ndarray:
    from gkx.parallel.velocity import curvature_gradb_drift_shard_map

    if float(term_weights.curvature) == 0.0 and float(term_weights.gradb) == 0.0:
        return jnp.zeros_like(H)
    return curvature_gradb_drift_shard_map(
        H,
        plan,
        tz=jnp.asarray([params.tz], dtype=real_dtype),
        omega_d_scale=params.omega_d_scale,
        cv_d=cache.cv_d,
        gb_d=cache.gb_d,
        ell=cache.l,
        m=cache.m,
        weight_curv=jnp.asarray(term_weights.curvature, dtype=real_dtype),
        weight_gradb=jnp.asarray(term_weights.gradb, dtype=real_dtype),
        devices=device_list,
    )


def _serial_diamagnetic_contribution(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    phi: jnp.ndarray,
    *,
    plan: Any,
    device_list: list[Any],
    real_dtype: Any,
) -> jnp.ndarray:
    from gkx.parallel.velocity import diamagnetic_drive_shard_map

    if float(term_weights.diamagnetic) == 0.0:
        return jnp.zeros_like(arr)
    return diamagnetic_drive_shard_map(
        arr,
        plan,
        phi=phi,
        Jl=cache.Jl,
        b=cache.b,
        l4=cache.l4,
        tprim=params.tprim,
        fprim=params.fprim,
        omega_star_scale=params.omega_star_scale,
        ky=cache.ky,
        weight=jnp.asarray(term_weights.diamagnetic, dtype=real_dtype),
        devices=device_list,
    )


def _linear_rhs_electrostatic_slices_velocity_sharded_serial(
    arr: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_weights: LinearTerms,
    *,
    plan: Any,
    device_list: list[Any],
) -> tuple[jnp.ndarray, jnp.ndarray]:
    real_dtype = jnp.real(arr).dtype
    phi = _serial_electrostatic_phi(
        arr, cache, params, plan=plan, device_list=device_list
    )
    dG = _serial_streaming_contribution(
        arr,
        cache,
        params,
        term_weights,
        phi,
        plan=plan,
        device_list=device_list,
        real_dtype=real_dtype,
    )
    H = _serial_electrostatic_distribution(
        arr, cache, params, phi, real_dtype=real_dtype
    )
    dG = dG + _serial_mirror_contribution(
        H,
        cache,
        params,
        term_weights,
        plan=plan,
        device_list=device_list,
        real_dtype=real_dtype,
    )
    dG = dG + _serial_curvature_gradb_contribution(
        H,
        cache,
        params,
        term_weights,
        plan=plan,
        device_list=device_list,
        real_dtype=real_dtype,
    )
    dG = dG + _serial_diamagnetic_contribution(
        arr,
        cache,
        params,
        term_weights,
        phi,
        plan=plan,
        device_list=device_list,
        real_dtype=real_dtype,
    )
    return dG, phi


def linear_rhs_electrostatic_slices_velocity_sharded(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None = None,
    *,
    num_devices: int | None = None,
    devices: Any | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute gated electrostatic streaming, drift, and diamagnetic slices."""

    from gkx.parallel.velocity import (
        build_velocity_sharding_plan,
    )

    term_weights = terms if terms is not None else LinearTerms()
    if not _is_electrostatic_slice_terms(term_weights):
        raise NotImplementedError(
            "electrostatic slice route allows only electrostatic linear terms"
        )
    arr = jnp.asarray(G)
    if arr.ndim != 5:
        raise NotImplementedError(
            "velocity-sharded electrostatic slice route currently supports single-species 5D states"
        )
    if bool(getattr(cache, "use_twist_shift", False)):
        raise NotImplementedError(
            "velocity-sharded electrostatic slice route currently requires a periodic z grid"
        )

    device_list = _resolve_parallel_devices(num_devices=num_devices, devices=devices)
    plan = build_velocity_sharding_plan(
        arr.shape, num_devices=len(device_list), axes=("hermite",)
    )
    if len(device_list) > 1:
        return _linear_rhs_electrostatic_slices_velocity_sharded_fused(
            arr,
            cache,
            params,
            term_weights,
            plan=plan,
            devices=device_list,
        )
    return _linear_rhs_electrostatic_slices_velocity_sharded_serial(
        arr,
        cache,
        params,
        term_weights,
        plan=plan,
        device_list=device_list,
    )


def linear_rhs_electrostatic_species_sharded(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: LinearTerms | None = None,
    *,
    num_devices: int | None = None,
    devices: Any | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Compute electrostatic linear terms with one species shard per device."""

    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from gkx.operators.linear.params import (
        _as_species_array,
        linear_terms_to_term_config,
    )
    from gkx.parallel.velocity import (
        build_velocity_sharding_plan,
        electrostatic_phi_shard_map,
    )
    from gkx.terms.assembly import assemble_rhs_cached_with_fields
    from gkx.terms.config import FieldState

    term_weights = terms if terms is not None else LinearTerms()
    if not _is_electrostatic_slice_terms(term_weights):
        raise NotImplementedError(
            "species-sharded route allows only electrostatic linear terms"
        )
    arr = jnp.asarray(G)
    if arr.ndim != 6:
        raise ValueError("species-sharded route requires a 6D multi-species state")
    ns = int(arr.shape[0])
    device_list = _resolve_parallel_devices(num_devices=num_devices, devices=devices)
    if len(device_list) != ns:
        raise ValueError("species-sharded route requires one device per species")
    arr_sharding = getattr(arr, "sharding", None)
    arr_spec = tuple(getattr(arr_sharding, "spec", ()))
    prepared = bool(arr_spec and arr_spec[0] == "species")
    if not isinstance(arr, jax.core.Tracer):
        if not prepared:
            arr, cache, params = prepare_electrostatic_species_inputs(
                arr, cache, params, devices=device_list
            )

        def compiled_route(value, dynamic_cache, dynamic_params):
            return linear_rhs_electrostatic_species_sharded(
                value,
                dynamic_cache,
                dynamic_params,
                terms=term_weights,
                devices=device_list,
            )

        return jax.jit(compiled_route)(arr, cache, params)
    plan = build_velocity_sharding_plan(arr.shape, num_devices=ns, axes=("species",))
    real_dtype = jnp.real(arr).dtype

    species_values = tuple(
        _as_species_array(getattr(params, name), ns, name).astype(real_dtype)
        for name in _SPECIES_PARAM_NAMES
    )
    phi = electrostatic_phi_shard_map(
        arr,
        plan,
        Jl=cache.Jl,
        tau_e=params.tau_e,
        charge=species_values[0],
        density=species_values[1],
        tz=species_values[_SPECIES_PARAM_NAMES.index("tz")],
        mask0=cache.mask0,
        devices=device_list,
        axis_name="species",
        jacobian=getattr(cache, "jacobian", None),
        ky=getattr(cache, "ky", None),
        kx=getattr(cache, "kx", None),
    )

    mesh = Mesh(np.asarray(device_list), ("species",))
    state_spec = PartitionSpec("species", None, None, None, None, None)
    jl_spec = PartitionSpec("species", None, None, None, None)
    b_spec = PartitionSpec("species", None, None, None)
    vector_spec = PartitionSpec("species")
    phi_spec = PartitionSpec(None, None, None)
    state_sharding = NamedSharding(mesh, state_spec)
    jl_sharding = NamedSharding(mesh, jl_spec)
    b_sharding = NamedSharding(mesh, b_spec)
    vector_sharding = NamedSharding(mesh, vector_spec)
    term_config = linear_terms_to_term_config(term_weights)

    def local_rhs(local_state, local_jl, local_jlb, local_b, local_phi, *local_species):
        local_cache = replace(cache, Jl=local_jl, JlB=local_jlb, b=local_b)
        local_params = replace(
            params, **dict(zip(_SPECIES_PARAM_NAMES, local_species, strict=True))
        )
        zero = jnp.zeros_like(local_phi)
        return assemble_rhs_cached_with_fields(
            local_state,
            local_cache,
            local_params,
            FieldState(phi=local_phi, apar=zero, bpar=zero),
            terms=term_config,
            force_electrostatic_fields=True,
            skip_dissipation=True,
        )

    mapped = jax.shard_map(
        local_rhs,
        mesh=mesh,
        in_specs=(state_spec, jl_spec, jl_spec, b_spec, phi_spec)
        + (vector_spec,) * len(_SPECIES_PARAM_NAMES),
        out_specs=state_spec,
        axis_names={"species"},
    )
    dG = mapped(
        jax.device_put(arr, state_sharding),
        jax.device_put(cache.Jl, jl_sharding),
        jax.device_put(cache.JlB, jl_sharding),
        jax.device_put(cache.b, b_sharding),
        phi,
        *(jax.device_put(value, vector_sharding) for value in species_values),
    )
    return dG, phi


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
    "_FUSED_ELECTROSTATIC_SLICE_KERNEL_CACHE",
    "_linear_rhs_electrostatic_slices_velocity_sharded_fused",
    "linear_rhs_electrostatic_species_sharded",
    "linear_rhs_electrostatic_slices_velocity_sharded",
    "prepare_electrostatic_species_inputs",
]
