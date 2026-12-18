"""Route nonlinear parallel policy without dropping requested behavior.

``species_hermite`` uses the production species x Hermite mesh, replicating
Laguerre, perpendicular and parallel spatial axes. Auto mode selects the
largest compatible subset of the device budget; explicit counts raise
when they cannot factor. Status reports selected and budgeted devices.

Named collectives serve explicit ``rk2``/``rk3``/``rk4``/``rk4-pi``/``sspx3``
runs with production diagnostics, adaptive chunks, saturation checks and progress.
Fixed-step diagnostics-off runs retain the final-state scan where supported.
Diagnosed preparation reuses the same backend with ``strict_identity=False``;
model overrides remain unsupported. Active collisions, sources, fixed modes,
checkpointing, additional state sharding, unequal species moment counts and
reflectionless closures retain the ordinary solver. Uniform moment stamps must
match the normalized state. Fallback reports whole-state placement and does not
imply distributed RHS work.

``ky`` is a single-process placement diagnostic with replicated work. FFT axes
remain local; unsupported strategies and axes raise with their reasons.

``strict_identity`` compares serial state and transport traces, accepting a
maximum absolute error within ``atol`` or maximum scaled relative error within
``rtol``. Multi-process callers must initialize JAX externally and enter on
every rank; the selected mesh must include each process. Explicit global state
returns gather the full array to every host. Identity checks compare local
shards and exchange only error scalars.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from functools import partial
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec
from jax.experimental.multihost_utils import process_allgather

from gkx.parallel.independent import _affinity
from gkx.parallel.state import resolve_state_sharding
from gkx.solvers.linear.parallel_common import _resolve_parallel_devices

SUPPORTED_NONLINEAR_STRATEGIES = ("serial", "shard_map")
SUPPORTED_NONLINEAR_AXES = ("ky", "species_hermite")

# ``species_hermite`` is the production decomposition: a 2-D device mesh with
# species factored first and Hermite second, the perpendicular plane, Laguerre
# and z replicated. Its aliases exist because the same mesh is the natural
# reading of "velocity space" and of an explicit "(s, m)".
_SPECIES_HERMITE_ALIASES = {
    "species_hermite",
    "velocity",
    "s_m",
    "species",
    "m",
    "hermite",
}

# Same convention as the device-z identity gates, so a nonlinear routing failure
# and a device-z gate failure mean the same thing.
IDENTITY_ATOL = 5.0e-6
IDENTITY_RTOL = 1.0e-4

_MESH_AXIS_NAME = "d"

_SUPPORT_SUMMARY = (
    "the nonlinear path supports [parallel] strategy='serial' and "
    "strategy='shard_map' with axis='species_hermite' (the production "
    "species x Hermite mesh; aliases 'velocity', 's_m', 'species', 'm') or "
    "axis='ky' (routing diagnostic)"
)

_Z_AXIS_REASON = (
    "[parallel] axis='z' has no nonlinear runtime route. The production "
    "parallel-streaming derivative is a spectral FFT along z, so a whole-state z "
    "shard does not survive SPMD partitioning, and the retired device_z pencil "
    "route evaluated a reduced diagnostic bracket operator with no streaming, "
    "mirror, curvature, collision, or species terms rather than the production "
    "nonlinear RHS. See docs/parallelization.rst. "
    + _SUPPORT_SUMMARY.capitalize()
    + "."
)

_IDENTITY_TRACE_FIELDS = ("Wg_t", "Wphi_t", "heat_flux_t", "particle_flux_t")


class NonlinearParallelRoutingError(NotImplementedError):
    """Raised when ``[parallel]`` asks for a nonlinear route that does not exist."""


class NonlinearPlacementMemoryError(MemoryError):
    """Raised before allocation when untuned placement cannot fit the workload."""


class NonlinearParallelIdentityError(RuntimeError):
    """Raised when a sharded nonlinear run does not reproduce the serial answer."""


@dataclass(frozen=True)
class NonlinearParallelPlan:
    """Resolved device plan for one sharded nonlinear runtime run."""

    axis: str
    devices: tuple[Any, ...]
    strict_identity: bool
    atol: float = IDENTITY_ATOL
    rtol: float = IDENTITY_RTOL
    mesh_plan: Any | None = None
    auto: bool = False
    #: ``[parallel] num_devices`` was set: auto keeps that count and skips the rule.
    forced: bool = False
    implicit: bool = False

    @property
    def device_count(self) -> int:
        return int(getattr(self.mesh_plan, "num_devices", len(self.devices)))

    @property
    def mesh_shape(self) -> tuple[int, int]:
        if self.mesh_plan is None:
            return (self.device_count, 1)
        return (
            int(self.mesh_plan.chunks.get("s", 1)),
            int(self.mesh_plan.chunks.get("m", 1)),
        )

    def describe(self) -> str:
        strict = "on" if self.strict_identity else "off"
        if self.mesh_plan is None:
            return (
                f"shard_map nonlinear route on axis='{self.axis}' across "
                f"{self.device_count} devices (strict_identity={strict})"
            )
        ns_chunks, nm_chunks = self.mesh_shape
        chosen = "auto-selected " if self.auto else ""
        halo = int(self.mesh_plan.hermite_ghost_depth)
        collectives = "field psum" + (
            f", width-{halo} Hermite ppermute" if nm_chunks > 1 else ", no halo"
        )
        return (
            f"shard_map nonlinear route on a {chosen}species x Hermite mesh "
            f"({ns_chunks} species x {nm_chunks} Hermite) across "
            f"{self.device_count} of {len(self.devices)} devices, shard "
            f"{tuple(self.mesh_plan.shard_shape)}, collectives: {collectives} "
            f"(strict_identity={strict})"
        )


def _normalized(value: Any, default: str) -> str:
    text = str(default if value is None else value).strip().lower()
    return text.replace("-", "_")


def _process_balanced_devices(devices: Any) -> tuple[Any, ...]:
    groups = [
        [device for device in devices if device.process_index == process]
        for process in range(jax.process_count())
    ]
    return tuple(device for group in zip(*groups) for device in group)


def _reject_independent_worker_options(parallel: Any) -> None:
    """Reject batching knobs that only apply to independent-scan strategies."""

    backend = _normalized(getattr(parallel, "backend", "auto"), "auto")
    if backend not in {"auto", ""}:
        raise NonlinearParallelRoutingError(
            f"[parallel] backend='{backend}' selects an independent worker pool, "
            "which orchestrates separate solver calls and cannot shard one "
            f"nonlinear run. {_SUPPORT_SUMMARY.capitalize()} and backend='auto'."
        )
    if getattr(parallel, "batch_size", None) is not None:
        raise NonlinearParallelRoutingError(
            "[parallel] batch_size applies to independent-scan batching, not to a "
            "single sharded nonlinear run; use num_devices to size the device mesh."
        )


def resolve_nonlinear_parallel_plan(parallel: Any) -> NonlinearParallelPlan | None:
    """Return the device plan for ``cfg.parallel``, or ``None`` for a serial run.

    Raises :class:`NonlinearParallelRoutingError` for any requested combination
    the nonlinear path cannot execute. Silently degrading to serial is the
    defect this function exists to remove.
    """

    if parallel is None:
        return None
    strategy = _normalized(getattr(parallel, "strategy", "serial"), "serial")
    if strategy == "serial":
        return None
    if strategy != "shard_map":
        raise NonlinearParallelRoutingError(
            f"[parallel] strategy='{strategy}' has no nonlinear runtime route. "
            "Independent-work strategies such as 'batch' and 'combined_ky' "
            "orchestrate separate solver calls for k_y scans and ensembles; they "
            "cannot shard a single nonlinear run. "
            f"{_SUPPORT_SUMMARY.capitalize()}."
        )

    axis = _normalized(getattr(parallel, "axis", ""), "")
    if axis == "z":
        raise NonlinearParallelRoutingError(_Z_AXIS_REASON)
    if axis in _SPECIES_HERMITE_ALIASES:
        axis = "species_hermite"
    if axis not in SUPPORTED_NONLINEAR_AXES:
        raise NonlinearParallelRoutingError(
            f"[parallel] axis='{axis}' has no nonlinear runtime route. "
            f"{_SUPPORT_SUMMARY.capitalize()}."
        )
    _reject_independent_worker_options(parallel)
    if axis == "ky" and jax.process_count() > 1:
        raise NonlinearParallelRoutingError(
            "axis='ky' is a single-process placement diagnostic"
        )

    try:
        devices = tuple(
            _resolve_parallel_devices(
                num_devices=getattr(parallel, "num_devices", None)
            )
        )
    except ValueError as exc:  # keep one catchable routing-error type
        raise NonlinearParallelRoutingError(
            f"[parallel] num_devices is not satisfiable: {exc}"
        ) from exc
    if bool(getattr(parallel, "auto", False)) and jax.process_count() > 1:
        devices = _process_balanced_devices(jax.devices())[: len(devices)]
    auto = bool(getattr(parallel, "auto", False))
    if len(devices) < 2 and not auto:  # auto falls back to serial on one device
        raise NonlinearParallelRoutingError(
            "the sharded nonlinear route needs at least two JAX devices, but "
            f"{len(devices)} is visible. Set [parallel] strategy='serial', or start "
            "the process with more devices (on CPU, "
            "XLA_FLAGS=--xla_force_host_platform_device_count=N)."
        )
    return NonlinearParallelPlan(
        axis=axis,
        devices=devices,
        strict_identity=bool(getattr(parallel, "strict_identity", True)),
        auto=auto,
        forced=getattr(parallel, "num_devices", None) is not None,
    )


# Measured with benchmarks/placement.py (docs/parallelization.rst, Placement).
# WORKING_SET: peak device bytes per byte of state during a step (12.5 to 12.7
# measured on A100 and A4000 for every regime and size). MEMORY_MARGIN: the
# share of a device the working set may fill before the rule splits the state.
WORKING_SET = 14.0
MEMORY_MARGIN = 0.9


def _device_name(device: Any) -> str:
    return f"{device.platform}:{device.id} ({getattr(device, 'device_kind', '')})"


_GPU_PLATFORMS = {"gpu", "cuda", "rocm"}


def _local_default_device() -> Any:
    device = jax.config.values["jax_default_device"]
    if device is None or isinstance(device, str):
        return jax.local_devices(backend=device)[0]
    return device


def _allocator_budget(device: Any) -> float | None:
    limit = (getattr(device, "memory_stats", lambda: None)() or {}).get("bytes_limit")
    return None if limit is None else MEMORY_MARGIN * limit


def choose_auto_placement(
    plan: NonlinearParallelPlan, shape: tuple[int, ...], itemsize: int = 16
) -> tuple[NonlinearParallelPlan | None, str]:
    """Pick the fastest route that fits memory; return it with the reason.

    ``None`` is the serial route on the default device. ``[parallel]
    num_devices`` skips the rule: ``1`` is serial, ``N`` an N-device mesh.
    Measured on A100 GPUs with NVLink, a species-Hermite mesh does not beat one
    device while the state fits it (0.6 to 1.04 times serial speed at 2 and 4
    devices, up to 52 million state elements), and logical CPU devices share the
    cores XLA already uses. Auto therefore runs serial and splits the state only
    when its working set does not fit one device, over the widest mesh in one
    process or the narrowest that fits across processes.
    """

    if plan.forced:
        n = len(plan.devices)
        return (None if n == 1 else plan), f"num_devices = {n} requested"
    serial = _local_default_device()
    if serial.platform == "cpu":
        return None, "CPU devices share their cores"

    elements = int(np.prod(shape))
    need = elements * int(itemsize) * WORKING_SET
    budget = _allocator_budget(serial)
    if budget is None:
        return None, "device memory limit unavailable"
    estimate = (
        f"estimated {need / 2**30:.3g} GiB working set, "
        f"{budget / 2**30:.3g} GiB single-device budget"
    )
    if need <= budget:
        return None, f"{estimate} (fits one device)"

    ns = shape[0] if len(shape) == 6 else 1
    nm = shape[2] if len(shape) == 6 else shape[1]
    from gkx.parallel.velocity_plan import (
        build_species_hermite_mesh_plan,
        species_hermite_device_counts,
    )

    processes = jax.process_count()
    counts = species_hermite_device_counts(ns, nm, limit=len(plan.devices))
    blocked_count: int | None = None
    if processes == 1:
        # Prefer the widest compatible local mesh, checking each member.
        local_budgets = tuple((dev, _allocator_budget(dev)) for dev in plan.devices)
        for count in sorted(counts, reverse=True):
            if count < 2:
                continue
            fitting = tuple(
                dev
                for dev, room in local_budgets
                if room is not None and need / count <= room
            )
            if len(fitting) < count:
                continue
            chosen = fitting[:count]
            if _hangs_in_one_process(
                build_species_hermite_mesh_plan(shape, num_devices=count).chunks,
                chosen,
            ):
                blocked_count = max(blocked_count or 0, count)
                continue
            return replace(plan, devices=chosen), (
                f"{estimate} (more than one device is needed)"
            )
    else:
        # Preserve the explicit distributed policy. Only local stats are available.
        for count in sorted(counts):
            if count >= 2 and count % processes == 0 and need / count <= budget:
                chosen = plan.devices[:count]
                if _hangs_in_one_process(
                    build_species_hermite_mesh_plan(shape, num_devices=count).chunks,
                    chosen,
                ):
                    blocked_count = max(blocked_count or 0, count)
                    continue
                return replace(plan, devices=chosen), (
                    f"{estimate} (more than one device is needed)"
                )

    if blocked_count is not None:
        why = (
            f"fitting {blocked_count}-GPU mesh splits both species and Hermite "
            "across GPUs sharing a process; run one process per GPU "
            f"(for example srun -n {blocked_count} --gpus-per-task=1 gkx run ...)"
        )
    elif len(plan.devices) < 2:
        why = "only one device is visible"
    else:
        why = f"no fitting mesh for Ns={ns}, Nm={nm} within the device budgets"
    if plan.implicit or blocked_count is not None:
        prefix = "Untuned" if plan.implicit else "Auto"
        raise NonlinearPlacementMemoryError(
            f"{prefix} nonlinear placement cannot fit: {estimate} ({why}). "
            "Reduce the resolution or expose more suitable GPUs. "
            "Set [parallel] strategy='serial' to force serial."
        )
    return None, f"{estimate} ({why})"


def untuned_gpu_plan() -> NonlinearParallelPlan | None:
    """Offer memory-fit placement within one process on GPU."""
    if jax.process_count() != 1:
        return None
    devices = tuple(jax.local_devices())
    if _local_default_device().platform not in _GPU_PLATFORMS:
        return None
    # The oversized case has no in-memory serial reference on this device.
    return NonlinearParallelPlan(
        "species_hermite", devices, strict_identity=False, auto=True, implicit=True
    )


def resolve_nonlinear_placement(
    plan: NonlinearParallelPlan | None,
    cfg,
    untuned_placement,
    velocity_shape: tuple[int, int, int],
    grid,
    params,
    terms,
    show_progress: bool,
) -> NonlinearParallelPlan | None:
    """Resolve the route before constructing the nonlinear initial state."""
    reason = "nonlinear runs use one device"
    if plan is None and untuned_placement is not None:
        if (
            cfg.physics.exb_shear == 0.0
            and not np.size(cfg.physics.zonal_flow)
            and cfg.time.collision_interval == 1
            and (
                untuned_placement.diagnostics_on
                or not cfg.time.fixed_dt
                or _supports_species_hermite_final_state(cfg, untuned_placement)
            )
            and _supports_species_hermite_policy(
                cfg,
                untuned_placement,
                method=None,
                moments=velocity_shape[1:],
                params=params,
                terms=terms,
            )
        ):
            plan = untuned_gpu_plan()
        else:
            reason = "named species–Hermite route unavailable for this workload"
    if plan is not None and plan.auto:
        shape = velocity_shape + tuple(np.size(a) for a in (grid.ky, grid.kx, grid.z))
        plan = place_auto(plan, shape, show_progress=show_progress)
    elif show_progress:
        if plan is not None:
            reason = "explicit [parallel] strategy"
        if str(cfg.time.state_sharding or "none").lower() in {"none", "off"}:
            print_nonlinear_placement(plan, reason)
    return plan


def print_nonlinear_placement(plan: NonlinearParallelPlan | None, reason: str) -> None:
    """Report the resolved route and ways to override it."""
    visible = jax.devices()
    if plan is None:
        device = _local_default_device()
        selected = (device,)
        route = f"serial on {_device_name(device)}"
    else:
        selected = plan.devices[: plan.device_count]
        ids = ", ".join(f"{device.platform}:{device.id}" for device in selected)
        route = (
            "species–Hermite mesh" if plan.axis == "species_hermite" else "ky placement"
        )
        route = f"{route} on {ids}"
    visible_gpus = sum(device.platform in _GPU_PLATFORMS for device in visible)
    selected_gpus = sum(device.platform in _GPU_PLATFORMS for device in selected)
    resources = (
        f"{selected_gpus}/{visible_gpus} GPUs"
        if visible_gpus
        else f"{len(selected)}/{len(visible)} devices"
    )
    affinity = _affinity()
    cpu = (
        "CPU affinity unavailable"
        if affinity is None
        else f"{len(affinity)} CPUs in affinity"
    )
    print(
        f"gkx placement: {route} ({resources} selected, {cpu}). "
        f"{reason}. Override with --cpu-threads N, [parallel] strategy='serial', "
        "or [parallel] auto=true (optional num_devices=N).",
        flush=True,
    )


_ROUTES_PRINTED: set[str] = set()


def print_serial_route(kind: str) -> None:
    """Print the serial route of a ``linear`` or ``nonlinear`` run once per process."""

    if kind in _ROUTES_PRINTED:
        return
    _ROUTES_PRINTED.add(kind)
    print(
        f"gkx placement: serial on {_device_name(_local_default_device())}: {kind} runs "
        "use one device. Pick the platform with JAX_PLATFORMS (cpu, cuda).",
        flush=True,
    )


def place_auto(
    plan: NonlinearParallelPlan, shape: tuple[int, ...], *, show_progress: bool
) -> Any:
    """Apply :func:`choose_auto_placement` and optionally print the route."""

    # The state does not exist yet: assume complex128 under x64, complex64 otherwise.
    itemsize = np.dtype(jax.dtypes.canonicalize_dtype(np.complex128)).itemsize
    chosen, why = choose_auto_placement(plan, shape, itemsize)
    if show_progress:
        print_nonlinear_placement(chosen, why)
    return chosen


def _hangs_in_one_process(chunks: Any, devices: Any) -> bool:
    """Both mesh axes split and one process driving more than one of its GPUs."""

    per_process = Counter(getattr(d, "process_index", 0) for d in devices)
    return (
        min(int(chunks.get("s", 1)), int(chunks.get("m", 1))) > 1
        and max(per_process.values(), default=0) > 1
        and any(getattr(d, "platform", "") in _GPU_PLATFORMS for d in devices)
    )


def resolve_species_hermite_mesh(
    state: Any, plan: NonlinearParallelPlan
) -> NonlinearParallelPlan:
    """Attach the requested mesh, selecting a feasible subset only in auto mode."""

    from gkx.parallel.velocity_plan import (
        build_species_hermite_mesh_plan,
        species_hermite_device_counts,
    )

    shape = tuple(int(x) for x in state.shape)
    if len(shape) not in (5, 6) or min(shape) < 1:
        raise NonlinearParallelRoutingError(
            f"expected a nonempty 5D or 6D state, got {shape}"
        )
    ns = shape[0] if len(shape) == 6 else 1
    nm = shape[2] if len(shape) == 6 else shape[1]
    balanced = plan.auto and not plan.forced and jax.process_count() > 1
    devices = _process_balanced_devices(plan.devices) if balanced else plan.devices
    count = len(devices)
    if plan.auto and not plan.forced:
        feasible = species_hermite_device_counts(ns, nm, limit=count)
        count = max(
            (
                n
                for n in feasible
                if n >= 2
                and (not balanced or n % jax.process_count() == 0)
                and not _hangs_in_one_process(
                    build_species_hermite_mesh_plan(shape, num_devices=n).chunks,
                    devices[:n],
                )
            ),
            default=count,
        )
    if jax.process_count() > 1 and {d.process_index for d in devices[:count]} != set(
        range(jax.process_count())
    ):
        raise NonlinearParallelRoutingError(
            "the nonlinear mesh must include a device from every initialized process"
        )
    try:
        mesh_plan = build_species_hermite_mesh_plan(shape, num_devices=count)
    except ValueError as exc:
        supported = species_hermite_device_counts(ns, nm)
        raise NonlinearParallelRoutingError(
            f"[parallel] axis='species_hermite' cannot factor "
            f"{count} devices over Ns={ns}, Nm={nm}: {exc}. "
            "Species are factored first and the Hermite remainder must divide "
            "Nm exactly, so this grid supports "
            f"{', '.join(str(count) for count in supported)} devices."
        ) from exc
    chunks = mesh_plan.chunks
    if _hangs_in_one_process(chunks, devices[:count]):
        raise NonlinearParallelRoutingError(
            f"a {chunks['s']} species x {chunks['m']} Hermite mesh with GPUs sharing a "
            "process can hang in XLA's first all-reduce ('Expected 2 threads to join "
            "the rendezvous'; 5 of 12 runs on A100 nodes); run one process per GPU (for "
            f"example srun -n {count} --gpus-per-task=1 gkx run ...), where the same mesh "
            f"runs, or set num_devices = {chunks['s']} to split only the species axis"
        )
    if plan.auto and jax.process_count() > 1:
        selected = tuple(sorted(devices[:count], key=lambda d: d.process_index))
        devices = selected + tuple(d for d in plan.devices if d not in selected)
    return replace(plan, mesh_plan=mesh_plan, devices=devices)


def shard_nonlinear_state(state: Any, plan: NonlinearParallelPlan) -> Any:
    """Return the initial nonlinear state placed on the plan's device mesh."""

    if plan.axis == "species_hermite":
        from gkx.parallel.integrators import stage_from_host
        from gkx.parallel.state import resolve_species_hermite_sharding

        resolved = (
            plan
            if plan.mesh_plan is not None
            else resolve_species_hermite_mesh(state, plan)
        )
        return stage_from_host(
            state,
            resolve_species_hermite_sharding(
                state, resolved.mesh_plan, devices=list(resolved.devices)
            ),
        )

    sharding = resolve_state_sharding(
        state,
        plan.axis,
        axis_name=_MESH_AXIS_NAME,
        devices=list(plan.devices),
    )
    if sharding is None:
        raise NonlinearParallelRoutingError(
            f"could not build a '{plan.axis}' sharding for a nonlinear state with "
            f"shape {tuple(state.shape)} on {plan.device_count} devices."
        )
    # ky is the third-from-last axis of both packed layouts. Its extent is
    # ``Ny`` on a two-sided axis and ``Nyc = 1 + Ny//2`` on a ``ky >= 0`` one
    # (gkx.core_ky_layout), and ``Nyc`` is odd whenever ``Ny`` is a multiple
    # of four. JAX places an array only in equal shares, so an extent the
    # devices do not divide enters replicated on the same mesh. The
    # integrator's initial-state projection hands the scan a replicated state
    # either way, so this route integrates the whole state on every device
    # whatever the extent (see the module docstring).
    if int(state.shape[-3]) % plan.device_count:
        return jax.device_put(state, NamedSharding(sharding.mesh, PartitionSpec()))
    return jax.device_put(state, sharding)


def _identity_pairs(
    *,
    serial_state: Any,
    sharded_state: Any,
    serial_diagnostics: Any | None,
    sharded_diagnostics: Any | None,
) -> list[tuple[str, Any, Any]]:
    pairs: list[tuple[str, Any, Any]] = [("final_state", serial_state, sharded_state)]
    if serial_diagnostics is None or sharded_diagnostics is None:
        return pairs
    for name in _IDENTITY_TRACE_FIELDS:
        serial_trace = getattr(serial_diagnostics, name, None)
        sharded_trace = getattr(sharded_diagnostics, name, None)
        if serial_trace is not None and sharded_trace is not None:
            pairs.append((name, serial_trace, sharded_trace))
    return pairs


def assert_nonlinear_parallel_identity(
    *,
    serial_state: Any,
    sharded_state: Any,
    serial_diagnostics: Any | None = None,
    sharded_diagnostics: Any | None = None,
    plan: NonlinearParallelPlan,
) -> None:
    """Raise unless the sharded nonlinear run reproduced the serial answer.

    Never returns a differing answer quietly: a violated tolerance is an
    exception naming every observable that drifted and by how much.
    """

    failures: list[str] = []
    for name, serial_value, sharded_value in _identity_pairs(
        serial_state=serial_state,
        sharded_state=sharded_state,
        serial_diagnostics=serial_diagnostics,
        sharded_diagnostics=sharded_diagnostics,
    ):
        reference = np.asarray(jax.device_get(jnp.asarray(serial_value)))
        candidate = jnp.asarray(sharded_value)
        errors = np.zeros(2)
        if reference.shape != candidate.shape:
            errors[:] = np.inf
        else:
            for shard in candidate.addressable_shards:
                local_reference = reference[shard.index]
                error = np.abs(np.asarray(shard.data) - local_reference)
                errors = np.maximum(
                    errors,
                    [
                        np.max(error),
                        np.max(error / np.maximum(np.abs(local_reference), plan.atol)),
                    ],
                )
        if jax.process_count() > 1:
            errors = np.max(process_allgather(errors).reshape(-1, 2), axis=0)
        abs_error, rel_error = map(float, errors)
        if not (abs_error <= float(plan.atol) or rel_error <= float(plan.rtol)):
            failures.append(
                f"{name} (max_abs={abs_error:.6e}, max_rel={rel_error:.6e})"
            )
    if not failures:
        return
    raise NonlinearParallelIdentityError(
        f"{plan.describe()} did not reproduce the serial nonlinear answer within "
        f"atol={plan.atol:.3e} rtol={plan.rtol:.3e}: "
        + ", ".join(failures)
        + ". The sharded result is discarded rather than returned."
    )


def _supports_species_hermite_policy(cfg, policy, *, method, moments, params, terms):
    """Check named-collective limits before or after allocating the state."""
    nl, nm = moments
    method_name = "rk4-pi" if cfg.time.method == "auto" else cfg.time.method
    return (
        not policy.fixed_mode_on
        and not policy.source_on
        and not cfg.time.checkpoint
        and not cfg.time.collision_split
        and not cfg.time.state_sharding
        and (method is None or method == cfg.time.method)
        and method_name in {"rk2", "rk3", "rk4", "sspx3", "rk4-pi"}
        and all(
            sp.Nl in (None, nl)
            and sp.Nm in (None, nm)
            and sp.hermite_closure == "hypercollision"
            for sp in cfg.species
            if sp.kinetic
        )
        and (float(terms.collisions) == 0.0 or not np.any(np.asarray(params.nu) != 0.0))
    )


def _supports_species_hermite_final_state(cfg, policy):
    return (
        not policy.diagnostics_on
        and cfg.time.fixed_dt
        and cfg.time.method not in {"auto", "rk4-pi"}
        and str(cfg.time.run_to).strip().lower() == "t_max"
    )


def _species_hermite_diagnostic_rhs(
    prepared, policies, params, *, plan, compressed_real_fft, laguerre_mode
):
    """Build the staged named RHS for the shared production diagnostic scan."""

    from gkx.parallel.integrators import _prepare_species_hermite_rhs

    return _prepare_species_hermite_rhs(
        prepared.G0,
        prepared.cache,
        params,
        terms=policies.collision_policy.rhs_terms,
        plan=plan.mesh_plan,
        devices=plan.devices,
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
    )


def _kept_block_carries(cfg: Any, cache: Any, G0: Any) -> bool:
    """Whether the kept 2/3 block holds this mesh run exactly, as for the serial step.

    Checked shard by shard (the plane is never split): no copy of the global
    state and no reduction across the mesh, only one flag per process.
    """

    from gkx.core_ky_layout import kept_rows

    ny_full = getattr(cache, "ny_full", None)
    if (
        not cfg.time.compact_modes
        or not cfg.time.nonlinear_dealias
        or not cfg.time.compressed_real_fft
        or ny_full is None
        or int(cache.ky.size) == int(ny_full)
        or getattr(cache, "ntft_m0", None) is not None
    ):
        return False
    rows, nx = kept_rows(ny_full), int(cache.kx.size)
    nkx = 1 + 2 * ((nx - 1) // 3)
    half = (nkx + 1) // 2

    def empty(x: Any) -> bool:
        return not bool(jnp.any(x[..., rows:, :, :])) and not bool(
            jnp.any(x[..., :rows, half : nx - (nkx - half), :])
        )

    shards = getattr(G0, "addressable_shards", None)
    local = all(empty(s.data) for s in shards) if shards else empty(G0)
    return bool(process_allgather(np.asarray(local)).all())


def _integrate_species_hermite_final_state(
    cfg: Any,
    ctx: Any,
    policy: Any,
    *,
    method: str | None,
    plan: NonlinearParallelPlan,
    status: Any,
    prepare: Callable[[], Any] | None = None,
) -> Any:
    """Use named collectives only when every requested policy is supported."""

    if (
        plan.axis != "species_hermite"
        or not _supports_species_hermite_final_state(cfg, policy)
        or (prepare is not None and plan.strict_identity)
        or not _supports_species_hermite_policy(
            cfg,
            policy,
            method=method,
            moments=ctx.G0.shape[1:3],
            params=ctx.params,
            terms=ctx.terms,
        )
    ):
        return None
    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.parallel.integrators import _prepare_nonlinear_species_hermite
    from gkx.terms.assembly import compute_fields_cached

    status("using named species-Hermite collectives for the fixed-step trajectory")
    prepared = prepare() if prepare is not None else None
    cache = (
        prepared.cache
        if prepared is not None
        else build_linear_cache(ctx.grid, ctx.geom, ctx.params, *ctx.G0.shape[1:3])
    )
    params, terms = ctx.params, ctx.terms
    step_cache, state, widen = cache, ctx.G0, None
    if prepared is None and _kept_block_carries(cfg, cache, ctx.G0):
        from gkx.core_ky_layout import kept_block, pad_kept_block
        from gkx.operators.linear.cache_model import compact_cache

        step_cache = compact_cache(cache)
        rows, nkx = int(step_cache.ky.size), int(step_cache.kx.size)
        nyc, nx = int(cache.ky.size), int(cache.kx.size)
        sharding = ctx.G0.sharding
        state = jax.jit(
            partial(kept_block, rows=rows, nkx=nkx), out_shardings=sharding
        )(ctx.G0)
        widen = jax.jit(
            partial(pad_kept_block, rows=nyc, nx=nx), out_shardings=sharding
        )

    advance = _prepare_nonlinear_species_hermite(
        state,
        step_cache,
        params,
        dt=ctx.dt,
        steps=ctx.steps,
        method=cfg.time.method,
        terms=terms,
        plan=plan.mesh_plan,
        devices=plan.devices,
        compressed_real_fft=cfg.time.compressed_real_fft,
        laguerre_mode=policy.laguerre_mode,
        status_callback=status,
    )

    if prepared is not None:
        from gkx.parallel.integrators import stage_from_host
        from gkx.parallel.state import resolve_species_hermite_sharding

        sharding = resolve_species_hermite_sharding(
            prepared.initial_state, plan.mesh_plan, devices=plan.devices
        )
        shape, dtype = prepared.initial_state.shape, prepared.initial_state.dtype

        @jax.jit
        def run_raw(state, advance):
            final = advance(state).state
            fields = compute_fields_cached(final, cache, params, terms=terms)
            empty = jnp.empty((0,), dtype=jnp.real(final).dtype)
            return final, (None, empty, empty), fields

        def execute(state, time_horizon=None):
            if time_horizon is not None or state.shape != shape:
                raise ValueError(
                    "parallel preparation requires its fixed shape and horizon"
                )
            state = jnp.asarray(state, dtype=dtype)
            return run_raw(stage_from_host(state, sharding), advance)

        def reject_dynamic(*_args):
            raise ValueError("parallel preparation does not support model overrides")

        return replace(
            prepared,
            initial_state=stage_from_host(prepared.initial_state, sharding),
            _run_raw=execute,
            _run_dynamic_raw=reject_dynamic,
        )
    sharded_state = advance(state).state
    if widen is not None:
        sharded_state = widen(sharded_state)
    # Shard by shard: a reduction over the global array allocated about the
    # whole state on each GPU of a mesh that holds it only in shards.
    shards = sharded_state.addressable_shards
    finite = all(bool(jnp.isfinite(shard.data).all()) for shard in shards)
    if not process_allgather(np.asarray(finite)).all():
        raise FloatingPointError(
            "species-Hermite integration produced a non-finite state"
        )
    fields = compute_fields_cached(sharded_state, cache, ctx.params, terms=ctx.terms)
    return sharded_state, fields


__all__ = [
    "IDENTITY_ATOL",
    "IDENTITY_RTOL",
    "SUPPORTED_NONLINEAR_AXES",
    "SUPPORTED_NONLINEAR_STRATEGIES",
    "NonlinearParallelIdentityError",
    "NonlinearParallelPlan",
    "NonlinearParallelRoutingError",
    "NonlinearPlacementMemoryError",
    "assert_nonlinear_parallel_identity",
    "choose_auto_placement",
    "place_auto",
    "print_nonlinear_placement",
    "print_serial_route",
    "resolve_nonlinear_parallel_plan",
    "resolve_nonlinear_placement",
    "resolve_species_hermite_mesh",
    "shard_nonlinear_state",
    "untuned_gpu_plan",
]
