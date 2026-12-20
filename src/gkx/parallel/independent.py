"""Ordered Python-task parallelism for UQ and optimization ensembles."""

from __future__ import annotations

from collections.abc import Callable, Iterable
import os
import sys
import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from functools import partial
import operator
from typing import Any

import jax
import numpy as np
import jax.numpy as jnp
from jax.sharding import Mesh
from solvax import chunk_map, map_independent
from collections import Counter
from collections.abc import Sequence
from typing import Literal, TypeVar


IndependentWorkload = Literal[
    "independent_ky_scan",
    "uq_ensemble",
    "optimization_ensemble",
]
DiagnosticWorkload = Literal["diagnostic_nonlinear_domain"]
DecompositionWorkload = IndependentWorkload | DiagnosticWorkload
ClaimLevel = Literal[
    "production_independent_batching",
    "diagnostic_nonlinear_domain_partition",
]

_INDEPENDENT_WORKLOADS: frozenset[str] = frozenset(
    {"independent_ky_scan", "uq_ensemble", "optimization_ensemble"}
)

T = TypeVar("T")


@dataclass(frozen=True)
class ShardAssignment:
    """A deterministic contiguous assignment of serial indices to one shard."""

    shard_id: int
    start: int
    stop: int
    indices: tuple[int, ...]
    label: str

    @property
    def size(self) -> int:
        """Number of serial items assigned to this shard."""

        return len(self.indices)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the assignment."""

        return asdict(self)


@dataclass(frozen=True)
class DecompositionContract:
    """Claim-scoped shard assignment contract for a parallelization path."""

    workload: DecompositionWorkload
    claim_level: ClaimLevel
    claim_label: str
    n_items: int
    requested_shards: int
    actual_shards: int
    shards: tuple[ShardAssignment, ...]
    independent_work: bool
    changes_solver_layout: bool
    state_shape: tuple[int, ...] | None = None
    axis: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the contract."""

        return asdict(self)


@dataclass(frozen=True)
class ReconstructionIdentityReport:
    """Serial reconstruction identity report for a decomposition contract."""

    workload: DecompositionWorkload
    claim_level: ClaimLevel
    claim_label: str
    n_items: int
    requested_shards: int
    actual_shards: int
    identity_passed: bool
    expected_indices: tuple[int, ...]
    reconstructed_indices: tuple[int, ...]
    missing_indices: tuple[int, ...]
    duplicate_indices: tuple[int, ...]
    out_of_range_indices: tuple[int, ...]
    out_of_order: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation of the report."""

        return asdict(self)


def _validate_count(name: str, value: int, *, allow_zero: bool) -> int:
    count = int(value)
    minimum = 0 if allow_zero else 1
    if count < minimum:
        qualifier = "non-negative" if allow_zero else ">= 1"
        raise ValueError(f"{name} must be {qualifier}")
    return count


def _balanced_assignments(
    *,
    workload: DecompositionWorkload,
    n_items: int,
    requested_shards: int,
    label_prefix: str,
) -> tuple[ShardAssignment, ...]:
    n = _validate_count("n_items", n_items, allow_zero=True)
    requested = _validate_count("requested_shards", requested_shards, allow_zero=False)
    if n == 0:
        return ()

    actual = min(requested, n)
    base, remainder = divmod(n, actual)
    assignments: list[ShardAssignment] = []
    start = 0
    for shard_id in range(actual):
        size = base + (1 if shard_id < remainder else 0)
        stop = start + size
        indices = tuple(range(start, stop))
        label = f"{label_prefix}:shard_{shard_id:03d}:items_{start:06d}_{stop:06d}"
        assignments.append(
            ShardAssignment(
                shard_id=shard_id,
                start=start,
                stop=stop,
                indices=indices,
                label=label,
            )
        )
        start = stop
    if start != n:  # pragma: no cover - defensive invariant check
        raise AssertionError(f"{workload} assignments did not cover all items")
    return tuple(assignments)


def _independent_claim_label(workload: IndependentWorkload) -> str:
    if workload == "independent_ky_scan":
        portfolio = "independent ky scan"
    elif workload == "uq_ensemble":
        portfolio = "independent UQ ensemble"
    elif workload == "optimization_ensemble":
        portfolio = "independent optimization ensemble"
    else:  # pragma: no cover - protected by caller validation
        raise ValueError(f"unknown independent workload: {workload}")
    return (
        f"production independent batching contract for {portfolio}; "
        "serial ordering and reconstruction identity only; "
        "not a nonlinear state-domain decomposition speedup claim"
    )


def build_independent_portfolio_decomposition(
    n_items: int,
    *,
    requested_shards: int,
    workload: IndependentWorkload,
) -> DecompositionContract:
    """Build a production independent-work decomposition contract.

    The assignment is deterministic, balanced, contiguous, and contains no
    empty shards. It covers release-ready independent portfolios only:
    ``independent_ky_scan``, ``uq_ensemble``, and
    ``optimization_ensemble``.
    """

    if workload not in _INDEPENDENT_WORKLOADS:
        raise ValueError(
            "workload must be 'independent_ky_scan', 'uq_ensemble', "
            "or 'optimization_ensemble'"
        )
    n = _validate_count("n_items", n_items, allow_zero=True)
    requested = _validate_count(
        "requested_shards",
        requested_shards,
        allow_zero=False,
    )
    shards = _balanced_assignments(
        workload=workload,
        n_items=n,
        requested_shards=requested,
        label_prefix=workload,
    )
    return DecompositionContract(
        workload=workload,
        claim_level="production_independent_batching",
        claim_label=_independent_claim_label(workload),
        n_items=n,
        requested_shards=requested,
        actual_shards=len(shards),
        shards=shards,
        independent_work=True,
        changes_solver_layout=False,
    )


def shard_sequence(
    values: Sequence[T],
    contract: DecompositionContract,
) -> tuple[tuple[T, ...], ...]:
    """Return values grouped according to a decomposition contract."""

    items = tuple(values)
    if len(items) != contract.n_items:
        raise ValueError("values length must match contract.n_items")
    return tuple(
        tuple(items[index] for index in shard.indices) for shard in contract.shards
    )


def reconstruct_serial(
    contract: DecompositionContract,
    shard_values: Sequence[Sequence[T]],
) -> tuple[T, ...]:
    """Reassemble shard values into serial index order."""

    if len(shard_values) != contract.actual_shards:
        raise ValueError("shard_values length must match contract.actual_shards")

    reconstructed: list[Any] = [None] * contract.n_items
    filled = [False] * contract.n_items
    for shard, values in zip(contract.shards, shard_values, strict=True):
        shard_tuple = tuple(values)
        if len(shard_tuple) != shard.size:
            raise ValueError("each shard value group must match its assignment size")
        for index, value in zip(shard.indices, shard_tuple, strict=True):
            if index < 0 or index >= contract.n_items:
                raise ValueError("shard assignment index out of range")
            if filled[index]:
                raise ValueError("shard assignments contain duplicate indices")
            reconstructed[index] = value
            filled[index] = True

    if not all(filled):
        raise ValueError("shard assignments do not cover all serial indices")
    return tuple(reconstructed)


def _coverage(
    contract: DecompositionContract,
) -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    bool,
]:
    expected = tuple(range(contract.n_items))
    reconstructed = tuple(index for shard in contract.shards for index in shard.indices)
    counts = Counter(reconstructed)
    missing = tuple(index for index in expected if counts[index] == 0)
    duplicates = tuple(index for index, count in sorted(counts.items()) if count > 1)
    out_of_range = tuple(
        index for index in reconstructed if index < 0 or index >= contract.n_items
    )
    out_of_order = reconstructed != expected
    return expected, reconstructed, missing, duplicates, out_of_range, out_of_order


def _default_equal(left: T, right: T) -> bool:
    if left is right:
        return True
    try:
        return bool(left == right)
    except (TypeError, ValueError):
        return False


def serial_reconstruction_identity_report(
    values: Sequence[T],
    contract: DecompositionContract,
    *,
    equal: Callable[[T, T], bool] | None = None,
) -> ReconstructionIdentityReport:
    """Check that contract sharding reassembles exactly to serial order."""

    items = tuple(values)
    shards = shard_sequence(items, contract)
    reconstructed_values = reconstruct_serial(contract, shards)
    (
        expected_indices,
        reconstructed_indices,
        missing,
        duplicates,
        out_of_range,
        out_of_order,
    ) = _coverage(contract)
    comparator = equal or _default_equal
    values_match = len(reconstructed_values) == len(items) and all(
        comparator(left, right)
        for left, right in zip(reconstructed_values, items, strict=True)
    )
    identity_passed = bool(
        values_match
        and not missing
        and not duplicates
        and not out_of_range
        and not out_of_order
    )
    return ReconstructionIdentityReport(
        workload=contract.workload,
        claim_level=contract.claim_level,
        claim_label=contract.claim_label,
        n_items=contract.n_items,
        requested_shards=contract.requested_shards,
        actual_shards=contract.actual_shards,
        identity_passed=identity_passed,
        expected_indices=expected_indices,
        reconstructed_indices=reconstructed_indices,
        missing_indices=missing,
        duplicate_indices=duplicates,
        out_of_range_indices=out_of_range,
        out_of_order=out_of_order,
    )


@dataclass(frozen=True)
class ParallelIdentityReport:
    """Numerical-identity report for an independent parallel execution path."""

    kind: str
    backend: str
    requested_workers: int
    actual_workers: int
    problem_size: int
    identity_passed: bool
    max_abs_error: float
    max_rel_error: float
    atol: float
    rtol: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable report for artifacts and CI gates."""

        return asdict(self)


def _tree_error_stats(reference: Any, observed: Any) -> tuple[float, float]:
    """Return max absolute and relative errors for matching pytrees."""

    ref_leaves, ref_tree = jax.tree_util.tree_flatten(reference)
    obs_leaves, obs_tree = jax.tree_util.tree_flatten(observed)
    if repr(ref_tree) != repr(obs_tree):
        raise ValueError("reference and observed pytrees have different structures")
    if not ref_leaves:
        return 0.0, 0.0

    max_abs = 0.0
    max_rel = 0.0
    for ref_leaf, obs_leaf in zip(ref_leaves, obs_leaves, strict=True):
        ref = np.asarray(ref_leaf)
        obs = np.asarray(obs_leaf)
        if ref.shape != obs.shape:
            raise ValueError(
                f"reference and observed leaf shapes differ: {ref.shape} != {obs.shape}"
            )
        delta = np.abs(obs - ref)
        abs_err = float(np.max(delta)) if delta.size else 0.0
        scale = float(np.max(np.abs(ref))) if ref.size else 0.0
        rel_err = abs_err / max(scale, np.finfo(float).tiny)
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)
    return max_abs, max_rel


def parallel_identity_report(
    reference: Any,
    observed: Any,
    *,
    kind: str,
    problem_size: int,
    requested_workers: int,
    actual_workers: int | None = None,
    backend: str | None = None,
    atol: float = 1e-12,
    rtol: float = 1e-10,
    metadata: dict[str, Any] | None = None,
) -> ParallelIdentityReport:
    """Build a numerical-identity report for serial-vs-parallel outputs."""

    requested = int(requested_workers)
    actual = int(requested if actual_workers is None else actual_workers)
    size = int(problem_size)
    tolerance_atol = float(atol)
    tolerance_rtol = float(rtol)
    if requested < 1:
        raise ValueError("requested_workers must be >= 1")
    if actual < 1 or actual > requested:
        raise ValueError("actual_workers must be in [1, requested_workers]")
    if size < 1:
        raise ValueError("problem_size must be >= 1")
    if tolerance_atol < 0.0 or tolerance_rtol < 0.0:
        raise ValueError("atol and rtol must be non-negative")

    max_abs, max_rel = _tree_error_stats(reference, observed)
    passed = bool(max_abs <= tolerance_atol or max_rel <= tolerance_rtol)
    return ParallelIdentityReport(
        kind=str(kind),
        backend=str(backend or jax.default_backend()),
        requested_workers=requested,
        actual_workers=actual,
        problem_size=size,
        identity_passed=passed,
        max_abs_error=max_abs,
        max_rel_error=max_rel,
        atol=tolerance_atol,
        rtol=tolerance_rtol,
        metadata=dict(metadata or {}),
    )


@dataclass(frozen=True)
class IndependentWorkerMetadata:
    """Resolved worker metadata for ordered independent Python tasks."""

    requested_workers: int
    actual_workers: int
    problem_size: int
    executor: str
    parallel_enabled: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable worker metadata payload."""

        return asdict(self)


@dataclass(frozen=True)
class IndependentEnsembleProvenanceReport:
    """Provenance gate for independent UQ/optimization ensembles."""

    kind: str
    workload: str
    executor: str
    requested_workers: int
    actual_workers: int
    problem_size: int
    passed: bool
    identity_passed: bool
    ordering_passed: bool
    worker_clipping_passed: bool
    reconstruction_identity_passed: bool
    exception_metadata_passed: bool
    serial_indices: tuple[int, ...]
    parallel_indices: tuple[int, ...]
    reconstructed_indices: tuple[int, ...]
    identity_report: ParallelIdentityReport
    reconstruction_report: dict[str, Any]
    exception_metadata: dict[str, Any]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable provenance payload."""

        return asdict(self)


class IndependentMapExecutionError(RuntimeError):
    """Worker failure annotated with independent-map execution metadata."""

    def __init__(
        self,
        index: int,
        executor: str,
        actual_workers: int,
        original_type: str,
        original_message: str,
    ) -> None:
        self.index = int(index)
        self.executor = str(executor)
        self.actual_workers = int(actual_workers)
        self.original_type = str(original_type)
        self.original_message = str(original_message)
        super().__init__(
            "independent_map task "
            f"{self.index} failed with executor='{self.executor}' "
            f"and actual_workers={self.actual_workers}: "
            f"{self.original_type}: {self.original_message}"
        )

    def __reduce__(self) -> tuple[type[IndependentMapExecutionError], tuple[Any, ...]]:
        """Keep process-pool transport picklable on worker exceptions."""

        return (
            type(self),
            (
                self.index,
                self.executor,
                self.actual_workers,
                self.original_type,
                self.original_message,
            ),
        )


def _normalize_independent_executor(executor: str) -> str:
    executor_key = str(executor).strip().lower()
    if executor_key in {"thread", "threads"}:
        return "thread"
    if executor_key in {"process", "processes"}:
        return "process"
    raise ValueError("executor must be 'thread' or 'process'")


def independent_worker_metadata(
    problem_size: int,
    *,
    workers: int = 1,
    executor: str = "thread",
) -> IndependentWorkerMetadata:
    """Resolve independent-task worker counts and normalized executor metadata."""

    size = int(problem_size)
    requested = int(workers)
    if size < 0:
        raise ValueError("problem_size must be non-negative")
    if requested < 1:
        raise ValueError("workers must be >= 1")
    executor_key = _normalize_independent_executor(executor)
    actual = min(requested, size) if size else 0
    return IndependentWorkerMetadata(
        requested_workers=requested,
        actual_workers=actual,
        problem_size=size,
        executor=executor_key,
        parallel_enabled=actual > 1,
    )


def _cpu_sort_key(cpu: int, sysfs: str = "/sys/devices/system/cpu") -> tuple[int, ...]:
    """Order CPUs by last-level cache, then physical core: shares stay cache-local."""

    def read(path: str) -> int:
        try:
            with open(f"{sysfs}/cpu{cpu}/{path}") as handle:
                return int(handle.read())
        except (OSError, ValueError):
            return -1

    return (read("cache/index3/id"), read("topology/core_id"), cpu)


def _affinity() -> list[int] | None:
    """This process's CPUs where the OS can pin them (Linux), else ``None``."""
    get = getattr(os, "sched_getaffinity", None)
    return sorted(get(0)) if get and hasattr(os, "sched_setaffinity") else None


def _set_cpus(cpus: list[int]) -> bool:
    """Pin and re-apply ``import gkx``'s Eigen guard; a refused call keeps the mask."""
    from gkx import _cpu_thread_defaults

    try:
        getattr(os, "sched_setaffinity")(0, cpus)
    except OSError as exc:
        print(f"gkx: CPU mask kept ({exc.strerror})", file=sys.stderr)
        return False
    _cpu_thread_defaults()
    return True


def worker_cpu_shares(
    cpus: Sequence[int],
    workers: int,
    key: Callable[[int], tuple[int, ...]] | None = None,
) -> list[list[int]]:
    """``workers`` disjoint contiguous shares of ``cpus`` in cache order: on an AMD
    EPYC 7763 eight workers get one L3 domain each, SMT siblings kept together."""
    ordered = sorted(cpus, key=key or _cpu_sort_key)
    count = max(1, min(int(workers), len(ordered)))
    return [[int(c) for c in share] for share in np.array_split(ordered, count)]


def _domains(cpus: Sequence[int]) -> list[list[int]]:
    """``cpus`` by last-level cache (all in one without sysfs), most CPUs first."""
    groups: dict[int, list[int]] = {}
    for c in sorted(cpus):
        groups.setdefault(_cpu_sort_key(c)[0], []).append(c)
    return sorted(groups.values(), key=lambda g: (-len(g), g[0]))


def _owns_host(cpus: Sequence[int], root: str = "/") -> bool:
    """Every CPU of the host, no Slurm binding, all of the node allocated, one
    launched rank and no cgroup CPU quota on this process or a parent (v2
    ``cpu.max``, v1 ``cpu.cfs_quota_us``): else the CPUs are someone else's."""
    env = os.environ.get
    names = ("SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "MV2_COMM_WORLD_SIZE")
    ranks = max([int(env(k) or 1) for k in names])
    node = int(env("SLURM_CPUS_ON_NODE") or len(cpus))  # non-exclusive jobs: fewer
    bound = env("SLURM_CPU_BIND_TYPE", "none").strip(",") not in ("", "none")
    full = len(cpus) == os.cpu_count() == node
    return full and not bound and ranks == 1 and not _cpu_quota(root)


def _cpu_quota(root: str = "/") -> bool:
    try:
        lines = Path(f"{root}proc/self/cgroup").read_text().splitlines()
    except OSError:
        return False
    for _, ctrl, path in (line.split(":", 2) for line in lines if line.count(":") >= 2):
        if ctrl and "cpu" not in ctrl.split(","):
            continue
        base = f"{root}sys/fs/cgroup" + (f"/{ctrl}" if ctrl else "")
        for group in (Path(path), *Path(path).parents):
            for name, free in (("cpu.max", "max"), ("cpu.cfs_quota_us", "-1")):
                file = Path(f"{base}{group}".rstrip("/") + f"/{name}")
                if file.is_file() and file.read_text().split()[:1] != [free]:
                    return True
    return False


def limit_cpu_threads(count: int) -> list[int] | None:
    """Keep this process on ``count`` CPUs of its mask, largest cache domain first
    (``--cpu-threads``); 0 keeps every CPU. Linux only, and only before the first
    JAX computation, when XLA:CPU sizes its pool from the mask; else ``None``."""
    if count < 0:
        raise ValueError(f"cpu_threads must be >= 0, got {count}")
    try:  # private; present in jax 0.6.2 through 0.12.1
        from jax._src.xla_bridge import backends_are_initialized as started
    except ImportError:
        return None
    if (cpus := _affinity()) is None or started():
        print("gkx: --cpu-threads has no effect here", file=sys.stderr)
        return None
    keep = [c for d in _domains(cpus) for c in d][: count or None]
    return keep if _set_cpus(keep) else None


def jax_runs_on_cpu() -> bool:
    """Whether JAX will pick its CPU backend, decided without starting one."""
    import importlib.util
    import pkgutil

    platforms = str(getattr(jax.config, "jax_platforms", None) or "").strip().lower()
    if platforms:
        return platforms.split(",")[0].strip() == "cpu"
    spec = importlib.util.find_spec("jax_plugins")  # accelerator plugins register here
    paths = list(spec.submodule_search_locations or []) if spec else []
    return not any(pkgutil.iter_modules(paths))


def scan_workers(args: Any, *, split: bool) -> dict[str, Any]:
    """Unset on an owned CPU host, a cold serial scan runs one pinned process per
    L3 domain; else one. Workers are processes on a CPU (pinned where it can), else
    threads: threads share one XLA:CPU pool."""
    on_cpu = jax_runs_on_cpu()
    cpus = _affinity() if on_cpu else None  # None: nothing to pin
    workers = getattr(args, "workers", None)
    if getattr(args, "cpu_threads", None) is not None:
        limit_cpu_threads(args.cpu_threads)
    elif workers is None and cpus and split and not getattr(args, "batch_ky", False):
        n = len(_domains(cpus))
        if n > 1 and _owns_host(cpus):
            workers = n
        elif n > 1 and not getattr(args, "no_progress", False):
            print(f"gkx: one scan process; opt in: --workers {n}", file=sys.stderr)
    executor = getattr(args, "parallel_executor", None) or ("thread", "process")[on_cpu]
    return {"workers": int(workers or 1), "parallel_executor": str(executor)}


_PINNED: list[int] = []


def _pin_worker_process(workers: int) -> None:
    """Pin a spawned worker to its own CPU share before its backend starts, which
    sizes the XLA:CPU pool from the mask (else each is machine-wide). Linux only."""
    import multiprocessing

    if _PINNED or (cpus := _affinity()) is None:
        return
    slot = (multiprocessing.current_process()._identity or (1,))[0] - 1
    shares = worker_cpu_shares(cpus, workers)  # the whole mask; fewer if few CPUs
    _PINNED.extend(share := shares[slot % len(shares)])  # tried once, kept or not
    _set_cpus(share)


def _run_indexed_independent_task(
    task: tuple[Callable[[Any], Any] | None, int, Any, str, int],
) -> tuple[int, Any]:
    fn, index, item, executor, actual_workers = task
    if fn is None:  # a process worker: pin, then unpickle
        _pin_worker_process(actual_workers)
        fn, item = pickle.loads(item)
    try:
        return index, fn(item)
    except Exception as exc:
        raise IndependentMapExecutionError(
            index,
            executor,
            actual_workers,
            type(exc).__name__,
            str(exc),
        ) from exc


def _run_provenance_indexed_task(
    task: tuple[Callable[[Any], Any], int, Any],
) -> tuple[int, Any]:
    fn, index, item = task
    return int(index), fn(item)


def _independent_exception_probe(value: str) -> str:
    if value == "fail":
        raise ValueError("provenance probe failure")
    return value


def _probe_exception_metadata(
    *,
    requested_workers: int,
    executor: str,
) -> tuple[bool, dict[str, Any]]:
    probe_workers = max(2, int(requested_workers))
    executor_key = _normalize_independent_executor(executor)
    expected_actual = 2
    try:
        independent_map(
            _independent_exception_probe,
            ["ok", "fail"],
            workers=probe_workers,
            executor=executor_key,
        )
    except IndependentMapExecutionError as exc:
        metadata = {
            "index": exc.index,
            "executor": exc.executor,
            "actual_workers": exc.actual_workers,
            "original_type": exc.original_type,
            "original_message": exc.original_message,
            "probe_workers": probe_workers,
        }
        passed = bool(
            exc.index == 1
            and exc.executor == executor_key
            and exc.actual_workers == expected_actual
            and exc.original_type == "ValueError"
            and "provenance probe failure" in exc.original_message
        )
        metadata["passed"] = passed
        return passed, metadata
    except Exception as exc:  # pragma: no cover - defensive failure path
        return False, {
            "passed": False,
            "unexpected_type": type(exc).__name__,
            "unexpected_message": str(exc),
            "probe_workers": probe_workers,
            "executor": executor_key,
        }
    return False, {
        "passed": False,
        "missing_exception": True,
        "probe_workers": probe_workers,
        "executor": executor_key,
    }


def _validate_ensemble_workload(workload: str) -> None:
    if workload not in {"uq_ensemble", "optimization_ensemble"}:
        raise ValueError("workload must be 'uq_ensemble' or 'optimization_ensemble'")


def _independent_map_tasks(
    fn: Callable[[Any], Any],
    items: tuple[Any, ...],
    worker_metadata: IndependentWorkerMetadata,
) -> tuple[tuple[Callable[[Any], Any] | None, int, Any, str, int], ...]:
    executor, workers = worker_metadata.executor, worker_metadata.actual_workers
    if executor == "process":
        # Unpickling ``fn`` imports its module, which may start JAX (the scan
        # task does); ship bytes so the worker pins its CPUs first.
        return tuple(
            (None, index, pickle.dumps((fn, item)), executor, workers)
            for index, item in enumerate(items)
        )
    return tuple(
        (fn, index, item, executor, workers) for index, item in enumerate(items)
    )


def _independent_identity_metadata(
    metadata: dict[str, Any] | None,
    worker_metadata: IndependentWorkerMetadata,
    reference: list[Any],
) -> dict[str, Any]:
    report_metadata = dict(metadata or {})
    report_metadata.update(
        {
            "executor": worker_metadata.executor,
            "parallel_enabled": worker_metadata.parallel_enabled,
            "worker_metadata": worker_metadata.to_dict(),
            "tree": str(jax.tree_util.tree_structure(reference)),
        }
    )
    return report_metadata


def independent_ensemble_provenance_gate(
    fn: Callable[[Any], Any],
    values: Iterable[Any],
    *,
    workers: int = 1,
    executor: str = "thread",
    workload: str = "uq_ensemble",
    atol: float = 1e-12,
    rtol: float = 1e-10,
    metadata: dict[str, Any] | None = None,
) -> IndependentEnsembleProvenanceReport:
    """Verify independent UQ/optimization ensemble batching provenance.

    The gate intentionally runs ``fn`` serially and through ``independent_map``.
    It verifies result identity, serial result ordering, worker clipping,
    deterministic shard reconstruction, and failure metadata for the same
    independent-map executor family.
    """

    _validate_ensemble_workload(workload)

    items = tuple(values)
    worker_metadata = independent_worker_metadata(
        len(items),
        workers=workers,
        executor=executor,
    )
    if worker_metadata.problem_size < 1:
        raise ValueError("values must contain at least one item")

    serial = tuple((index, fn(item)) for index, item in enumerate(items))
    parallel = tuple(
        independent_map(
            _run_provenance_indexed_task,
            ((fn, index, item) for index, item in enumerate(items)),
            workers=worker_metadata.requested_workers,
            executor=worker_metadata.executor,
        )
    )
    serial_indices = tuple(index for index, _ in serial)
    serial_results = [result for _, result in serial]
    parallel_indices = tuple(index for index, _ in parallel)
    parallel_results = [result for _, result in parallel]

    contract = build_independent_portfolio_decomposition(
        worker_metadata.problem_size,
        requested_shards=worker_metadata.requested_workers,
        workload=workload,  # type: ignore[arg-type]
    )
    reconstructed_indices = tuple(
        index
        for index, _ in reconstruct_serial(contract, shard_sequence(parallel, contract))
    )
    reconstruction_report = serial_reconstruction_identity_report(
        parallel_indices, contract
    )
    identity = parallel_identity_report(
        serial_results,
        parallel_results,
        kind="independent_ensemble_serial_identity",
        problem_size=worker_metadata.problem_size,
        requested_workers=worker_metadata.requested_workers,
        actual_workers=worker_metadata.actual_workers,
        backend=f"python:{worker_metadata.executor}",
        atol=atol,
        rtol=rtol,
        metadata={
            "executor": worker_metadata.executor,
            "worker_metadata": worker_metadata.to_dict(),
            "workload": workload,
            "tree": str(jax.tree_util.tree_structure(serial_results)),
        },
    )
    exception_passed, exception_metadata = _probe_exception_metadata(
        requested_workers=worker_metadata.requested_workers,
        executor=worker_metadata.executor,
    )
    ordering_passed = bool(serial_indices == parallel_indices == reconstructed_indices)
    worker_clipping_passed = bool(
        worker_metadata.actual_workers
        == min(worker_metadata.requested_workers, worker_metadata.problem_size)
    )
    reconstruction_passed = bool(
        reconstruction_report.identity_passed
        and reconstructed_indices == parallel_indices
    )
    report_metadata = dict(metadata or {})
    report_metadata.update(
        {
            "claim": (
                "independent ensemble batching preserves serial result ordering "
                "and does not change solver layout"
            ),
            "contract": contract.to_dict(),
        }
    )
    return IndependentEnsembleProvenanceReport(
        kind="independent_ensemble_provenance_gate",
        workload=workload,
        executor=worker_metadata.executor,
        requested_workers=worker_metadata.requested_workers,
        actual_workers=worker_metadata.actual_workers,
        problem_size=worker_metadata.problem_size,
        passed=bool(
            identity.identity_passed
            and ordering_passed
            and worker_clipping_passed
            and reconstruction_passed
            and exception_passed
        ),
        identity_passed=identity.identity_passed,
        ordering_passed=ordering_passed,
        worker_clipping_passed=worker_clipping_passed,
        reconstruction_identity_passed=reconstruction_passed,
        exception_metadata_passed=exception_passed,
        serial_indices=serial_indices,
        parallel_indices=parallel_indices,
        reconstructed_indices=reconstructed_indices,
        identity_report=identity,
        reconstruction_report=reconstruction_report.to_dict(),
        exception_metadata=exception_metadata,
        metadata=report_metadata,
    )


def independent_map(
    fn: Callable[[Any], Any],
    values: Iterable[Any],
    *,
    workers: int = 1,
    executor: str = "thread",
) -> list[Any]:
    """Map independent Python tasks while preserving serial result ordering.

    ``batch_map`` handles JAX-array workloads. This helper covers file-backed
    calibration, finite-difference, and UQ tasks whose individual units are
    independent Python calls. The acceptance contract is numerical identity
    with ``[fn(value) for value in values]``; timing is secondary.
    """

    items = tuple(values)
    worker_metadata = independent_worker_metadata(
        len(items),
        workers=workers,
        executor=executor,
    )
    if not items:
        return []
    if worker_metadata.actual_workers == 1:
        return [fn(item) for item in items]

    tasks = _independent_map_tasks(fn, items, worker_metadata)
    return [
        result
        for _, result in map_independent(
            _run_indexed_independent_task,
            tasks,
            workers=worker_metadata.actual_workers,
            executor=worker_metadata.executor,
        )
    ]


def independent_map_identity_report(
    fn: Callable[[Any], Any],
    values: Iterable[Any],
    *,
    workers: int = 1,
    executor: str = "thread",
    atol: float = 1e-12,
    rtol: float = 1e-10,
    metadata: dict[str, Any] | None = None,
) -> ParallelIdentityReport:
    """Compare ``independent_map`` against a serial list-comprehension run."""

    items = tuple(values)
    worker_metadata = independent_worker_metadata(
        len(items),
        workers=workers,
        executor=executor,
    )
    if worker_metadata.problem_size < 1:
        raise ValueError("values must contain at least one item")

    reference = [fn(item) for item in items]
    observed = independent_map(
        fn,
        items,
        workers=worker_metadata.requested_workers,
        executor=worker_metadata.executor,
    )
    return parallel_identity_report(
        reference,
        observed,
        kind="independent_map_serial_identity",
        problem_size=worker_metadata.problem_size,
        requested_workers=worker_metadata.requested_workers,
        actual_workers=worker_metadata.actual_workers,
        backend=f"python:{worker_metadata.executor}",
        atol=atol,
        rtol=rtol,
        metadata=_independent_identity_metadata(metadata, worker_metadata, reference),
    )


def split_evenly(values: np.ndarray, n_parts: int) -> list[np.ndarray]:
    """Split an array into nonempty, nearly equal chunks along axis zero."""

    arr = np.asarray(values)
    parts = int(n_parts)
    if parts < 1:
        raise ValueError("n_parts must be >= 1")
    if arr.shape[0] == 0:
        return []
    return [
        chunk
        for chunk in np.array_split(arr, min(parts, arr.shape[0]), axis=0)
        if chunk.shape[0] > 0
    ]


def pad_to_multiple(values: jnp.ndarray, multiple: int) -> tuple[jnp.ndarray, int]:
    """Pad axis zero by edge repetition so its length is divisible by ``multiple``."""

    arr = jnp.asarray(values)
    n = int(arr.shape[0])
    m = int(multiple)
    if m < 1:
        raise ValueError("multiple must be >= 1")
    if n == 0:
        raise ValueError("cannot pad an empty batch")
    remainder = n % m
    if remainder == 0:
        return arr, n
    pad = m - remainder
    tail = jnp.repeat(arr[-1:], pad, axis=0)
    return jnp.concatenate([arr, tail], axis=0), n


@partial(jax.jit, static_argnums=(1, 2, 3))
def _compiled_chunk_map(arr, fn, chunk_size, mesh):
    """One compiled program per ``(fn, chunk_size, mesh)``, reused across calls."""

    return chunk_map(fn, arr, chunk_size=chunk_size, mesh=mesh)


def batch_map(
    fn: Callable[[jnp.ndarray], Any],
    values: jnp.ndarray | np.ndarray,
    *,
    batch_size: int | None = None,
    devices: Iterable[jax.Device] | None = None,
) -> Any:
    """Map ``fn`` over independent inputs with optional multi-device batching.

    This helper is intended for embarrassingly parallel physics workloads such
    as linear ``k_y`` scans, parameter sweeps, and UQ ensembles. It is
    :func:`solvax.chunk_map`: ``batch_size`` items are mapped at a time
    (``None`` maps all of them in one ``vmap``), and with more than one device
    the leading axis is split over a one-axis device mesh, each device taking
    ``ceil(batch_size / n_devices)`` items per chunk. The map is compiled and
    equals ``jax.jit(jax.vmap(fn))`` to rounding: bitwise for elementwise ``fn``
    or ``batch_size=None``; a chunked contraction (a matrix product or solve) can
    differ in the last bit, on CPU in float32 and on GPU in both precisions.
    """

    arr = jnp.asarray(values)
    if arr.shape[0] == 0:
        raise ValueError("values must contain at least one item")
    if batch_size is not None:
        try:
            batch_size = operator.index(batch_size)
        except TypeError:
            raise TypeError(
                f"batch_size must be an integer or None, got {batch_size!r}"
            ) from None
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
    device_list = list(devices) if devices is not None else list(jax.devices())
    chunk, mesh = batch_size, None
    if len(device_list) > 1:
        chunk = None if batch_size is None else -(-batch_size // len(device_list))
        mesh = Mesh(np.asarray(device_list), ("batch",))
    try:
        hash(fn)
    except (
        TypeError
    ):  # e.g. an eq dataclass or a module holding arrays: compile per call
        return jax.jit(lambda a: chunk_map(fn, a, chunk_size=chunk, mesh=mesh))(arr)
    return _compiled_chunk_map(arr, fn, chunk, mesh)


def batch_map_identity_report(
    fn: Callable[[jnp.ndarray], Any],
    values: jnp.ndarray | np.ndarray,
    *,
    batch_size: int | None = None,
    devices: Iterable[jax.Device] | None = None,
    atol: float = 1e-12,
    rtol: float = 1e-10,
) -> ParallelIdentityReport:
    """Compare ``batch_map`` against compiled ``vmap``; return a CI-ready gate report."""

    arr = jnp.asarray(values)
    if arr.shape[0] == 0:
        raise ValueError("values must contain at least one item")
    device_list = list(devices) if devices is not None else list(jax.devices())
    requested = max(1, len(device_list))
    observed = batch_map(fn, arr, batch_size=batch_size, devices=device_list)
    reference = jax.jit(jax.vmap(fn))(arr)
    return parallel_identity_report(
        reference,
        observed,
        kind="batch_map_serial_identity",
        problem_size=int(arr.shape[0]),
        requested_workers=requested,
        actual_workers=min(requested, int(arr.shape[0])),
        backend=jax.default_backend(),
        atol=atol,
        rtol=rtol,
        metadata={
            "batch_size": None if batch_size is None else int(batch_size),
            "tree": str(jax.tree_util.tree_structure(reference)),
        },
    )


def ky_scan_batches(ky_values: np.ndarray, *, n_batches: int) -> list[np.ndarray]:
    """Return balanced ``k_y`` chunks for independent linear-scan execution."""

    ky = np.asarray(ky_values, dtype=float)
    if ky.ndim != 1:
        raise ValueError("ky_values must be one-dimensional")
    return split_evenly(ky, n_batches)


__all__ = [
    "ParallelIdentityReport",
    "parallel_identity_report",
    "batch_map",
    "batch_map_identity_report",
    "ky_scan_batches",
    "pad_to_multiple",
    "split_evenly",
    "IndependentEnsembleProvenanceReport",
    "IndependentMapExecutionError",
    "IndependentWorkerMetadata",
    "independent_ensemble_provenance_gate",
    "independent_map",
    "independent_map_identity_report",
    "independent_worker_metadata",
    "limit_cpu_threads",
    "worker_cpu_shares",
]
