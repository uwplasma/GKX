"""Unit contracts: parallel core."""

from __future__ import annotations

import os
import sys
from importlib import import_module
from types import SimpleNamespace


# ---- test_parallel.py ----

import jax
import jax.numpy as jnp
import numpy as np
import warnings

import pytest

import gkx
import gkx.parallel as parallel
import gkx.parallel.independent as parallel_batch
from dataclasses import dataclass, replace
import gkx.workflows.nonlinear as nonlinear_workflow
from gkx.core_grid import build_spectral_grid
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.config import GeometryConfig, GridConfig, InitializationConfig, TimeConfig
from gkx.runtime import (
    run_runtime_nonlinear,
)
from gkx.config import (
    RuntimeConfig,
    RuntimeNormalizationConfig,
    RuntimeParallelConfig,
    RuntimePhysicsConfig,
    RuntimeSpeciesConfig,
    RuntimeTermsConfig,
)
from gkx.workflows.runtime.parallel_nonlinear import (
    NonlinearParallelIdentityError,
    NonlinearParallelPlan,
    NonlinearParallelRoutingError,
    assert_nonlinear_parallel_identity,
    resolve_nonlinear_parallel_plan,
    shard_nonlinear_state,
)
from pathlib import Path
from support.helpers import by_precision
from support.paths import REPO_ROOT


def test_parallel_public_api_exports_are_stable() -> None:
    public_names = (
        "IndependentEnsembleProvenanceReport",
        "ParallelIdentityReport",
        "batch_map",
        "batch_map_identity_report",
        "independent_ensemble_provenance_gate",
        "independent_map",
        "ky_scan_batches",
        "parallel_identity_report",
    )

    assert set(public_names) <= set(parallel.__all__)
    assert not any(hasattr(gkx, name) for name in public_names)


def test_parallel_lazy_registry_matches_owner_exports() -> None:
    """Keep wheel-safe lazy exports synchronized with their numerical owners."""

    for module_name, expected_names in parallel._MODULE_EXPORTS.items():
        owner = import_module(f"gkx.parallel.{module_name}")
        assert tuple(owner.__all__) == expected_names


def test_ky_scan_batches_are_balanced_and_order_preserving() -> None:
    ky = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    chunks = parallel.ky_scan_batches(ky, n_batches=2)

    assert [chunk.tolist() for chunk in chunks] == [[0.1, 0.2, 0.3], [0.4, 0.5]]
    assert np.allclose(np.concatenate(chunks), ky)


def test_split_evenly_handles_multidimensional_batches_without_empty_chunks() -> None:
    values = np.arange(15).reshape(5, 3)
    chunks = parallel.split_evenly(values, n_parts=8)

    assert [chunk.shape for chunk in chunks] == [(1, 3)] * 5
    np.testing.assert_array_equal(np.concatenate(chunks, axis=0), values)


def test_batch_map_matches_vmap_on_single_device() -> None:
    values = jnp.linspace(0.0, 1.0, 7)

    def fn(x):
        return jnp.asarray([x, x**2 + 1.0])

    observed = parallel.batch_map(fn, values, batch_size=3, devices=[jax.devices()[0]])
    expected = jax.vmap(fn)(values)

    assert np.allclose(np.asarray(observed), np.asarray(expected))


def test_batch_map_matches_vmap_for_pytree_outputs_single_device() -> None:
    values = jnp.linspace(0.0, 1.0, 6)

    def fn(x):
        return {
            "features": jnp.asarray([x, x**2 + 1.0]),
            "moments": (x + 2.0, jnp.asarray([x - 1.0])),
        }

    observed = parallel.batch_map(fn, values, batch_size=2, devices=[jax.devices()[0]])
    expected = jax.vmap(fn)(values)

    jax.tree_util.tree_map(
        lambda obs, exp: np.testing.assert_allclose(np.asarray(obs), np.asarray(exp)),
        observed,
        expected,
    )


@pytest.mark.skipif(
    len(jax.devices()) < 2,
    reason="needs XLA_FLAGS=--xla_force_host_platform_device_count=4",
)
@pytest.mark.parametrize("batch_size", [None, 3, 5])
def test_batch_map_over_devices_is_vmap_with_a_nondividing_tail(batch_size) -> None:
    values = jnp.linspace(0.1, 0.9, 7)

    def fn(x):
        return {"mode": jnp.asarray([x, x**2, jnp.sin(x)]), "flux": x**3 + 0.5}

    observed = parallel.batch_map(fn, values, batch_size=batch_size)
    jax.tree_util.tree_map(
        lambda obs, exp: np.testing.assert_array_equal(
            np.asarray(obs), np.asarray(exp)
        ),
        observed,
        jax.jit(jax.vmap(fn))(values),
    )


def test_batch_map_takes_a_callable_that_cannot_be_hashed() -> None:
    @dataclass
    class Scale:  # eq=True leaves it unhashable, like a module holding arrays
        a: float

        def __call__(self, x):
            return self.a * x

    values = jnp.linspace(0.1, 0.9, 7)
    observed = parallel.batch_map(Scale(2.0), values, batch_size=3)
    np.testing.assert_array_equal(np.asarray(observed), np.asarray(2.0 * values))


def test_batch_map_takes_an_integer_batch_size_on_every_path() -> None:
    values = jnp.linspace(0.1, 0.9, 7)
    np.testing.assert_array_equal(
        np.asarray(parallel.batch_map(jnp.sin, values, batch_size=np.int64(3))),
        np.asarray(jax.jit(jax.vmap(jnp.sin))(values)),
    )
    for devices in (jax.devices()[:1], [object(), object()]):
        with pytest.raises(TypeError, match="integer"):
            parallel.batch_map(jnp.sin, values, batch_size=3.0, devices=devices)


def test_parallel_identity_report_records_tree_errors_and_metadata() -> None:
    reference = {
        "gamma": jnp.asarray([1.0, 2.0, 4.0]),
        "omega": (jnp.asarray([0.25]),),
    }
    observed = {
        "gamma": jnp.asarray([1.0, 2.0 + 1e-6, 4.0]),
        "omega": (jnp.asarray([0.25]),),
    }

    report = parallel.parallel_identity_report(
        reference,
        observed,
        kind="unit_identity",
        problem_size=3,
        requested_workers=2,
        actual_workers=2,
        backend="cpu",
        atol=1e-5,
        rtol=1e-5,
        metadata={"observable": "linear_scan"},
    )

    payload = report.to_dict()
    assert report.identity_passed is True
    assert payload["kind"] == "unit_identity"
    assert payload["backend"] == "cpu"
    assert payload["problem_size"] == 3
    assert payload["metadata"] == {"observable": "linear_scan"}
    assert payload["max_abs_error"] > 0.0


def test_parallel_identity_report_rejects_mismatched_pytrees_and_bad_counts() -> None:
    with pytest.raises(ValueError, match="different structures"):
        parallel.parallel_identity_report(
            {"a": jnp.asarray([1.0])},
            {"b": jnp.asarray([1.0])},
            kind="bad",
            problem_size=1,
            requested_workers=1,
        )
    with pytest.raises(ValueError, match="problem_size"):
        parallel.parallel_identity_report(
            jnp.asarray([1.0]),
            jnp.asarray([1.0]),
            kind="bad",
            problem_size=0,
            requested_workers=1,
        )
    with pytest.raises(ValueError, match="actual_workers"):
        parallel.parallel_identity_report(
            jnp.asarray([1.0]),
            jnp.asarray([1.0]),
            kind="bad",
            problem_size=1,
            requested_workers=1,
            actual_workers=2,
        )


def test_batch_map_identity_report_is_serial_vmap_identity_gate() -> None:
    values = jnp.linspace(0.1, 0.9, 9)

    def fn(x):
        return {
            "mode": jnp.asarray([x, x**2, jnp.sin(x)]),
            "flux_proxy": x**3 + 0.5,
        }

    report = parallel.batch_map_identity_report(
        fn,
        values,
        batch_size=4,
        devices=[jax.devices()[0]],
        atol=0.0,
        rtol=0.0,
    )

    assert report.kind == "batch_map_serial_identity"
    assert report.identity_passed is True
    assert report.problem_size == 9
    assert report.actual_workers == 1
    assert report.metadata["batch_size"] == 4


def test_pad_to_multiple_preserves_prefix_and_reports_original_size() -> None:
    padded, original_n = parallel.pad_to_multiple(jnp.asarray([1.0, 2.0, 3.0]), 4)

    assert original_n == 3
    assert np.allclose(np.asarray(padded), np.asarray([1.0, 2.0, 3.0, 3.0]))


def test_pad_to_multiple_preserves_batch_tail_for_multidimensional_values() -> None:
    values = jnp.arange(10, dtype=jnp.float32).reshape(5, 2)
    padded, original_n = parallel.pad_to_multiple(values, 4)

    assert original_n == 5
    assert padded.shape == (8, 2)
    np.testing.assert_array_equal(np.asarray(padded[:5]), np.asarray(values))
    np.testing.assert_array_equal(
        np.asarray(padded[5:]),
        np.repeat(np.asarray(values[-1:]), 3, axis=0),
    )


def test_pad_to_multiple_noops_when_already_aligned_and_split_empty() -> None:
    values = jnp.asarray([1.0, 2.0, 3.0, 4.0])
    padded, original_n = parallel.pad_to_multiple(values, 2)

    assert original_n == 4
    assert np.allclose(np.asarray(padded), np.asarray(values))
    assert parallel.split_evenly(np.asarray([]), 3) == []


def test_parallel_helpers_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        parallel.split_evenly(np.arange(3), 0)
    with pytest.raises(ValueError):
        parallel.ky_scan_batches(np.ones((2, 2)), n_batches=2)
    with pytest.raises(ValueError):
        parallel.batch_map(lambda x: x, jnp.asarray([]))
    with pytest.raises(ValueError):
        parallel.batch_map(lambda x: x, jnp.asarray([1.0]), batch_size=0)
    with pytest.raises(ValueError):
        parallel.pad_to_multiple(jnp.asarray([1.0]), 0)
    with pytest.raises(ValueError):
        parallel.pad_to_multiple(jnp.asarray([]), 2)
    with pytest.raises(ValueError):
        parallel.independent_map(lambda x: x, [1], workers=0)
    with pytest.raises(ValueError):
        parallel.independent_map(lambda x: x, [1], workers=2, executor="mpi")


def test_independent_map_preserves_serial_order_and_nested_outputs() -> None:
    values = [3, 1, 2]

    def fn(value: int) -> dict[str, int]:
        return {"x": value, "x2": value * value}

    serial = parallel.independent_map(fn, values, workers=1)
    threaded = parallel.independent_map(fn, values, workers=2)

    assert serial == [{"x": 3, "x2": 9}, {"x": 1, "x2": 1}, {"x": 2, "x2": 4}]
    assert threaded == serial
    assert parallel.independent_map(fn, [], workers=3) == []


def test_independent_worker_metadata_normalizes_aliases_and_empty_work() -> None:
    metadata = parallel.independent_worker_metadata(
        3,
        workers=8,
        executor="threads",
    )
    empty = parallel.independent_worker_metadata(
        0,
        workers=4,
        executor="processes",
    )

    assert metadata.to_dict() == {
        "requested_workers": 8,
        "actual_workers": 3,
        "problem_size": 3,
        "executor": "thread",
        "parallel_enabled": True,
    }
    assert empty.to_dict() == {
        "requested_workers": 4,
        "actual_workers": 0,
        "problem_size": 0,
        "executor": "process",
        "parallel_enabled": False,
    }
    with pytest.raises(ValueError, match="problem_size"):
        parallel.independent_worker_metadata(-1)


def test_independent_map_identity_report_records_worker_metadata() -> None:
    values = [0.1, 0.2, 0.4]

    def fn(value: float) -> dict[str, jnp.ndarray]:
        x = jnp.asarray(value)
        return {"mode": jnp.asarray([x, x**2]), "flux": jnp.asarray(x + 1.0)}

    report = parallel.independent_map_identity_report(
        fn,
        values,
        workers=5,
        executor="threads",
        atol=0.0,
        rtol=0.0,
        metadata={"case": "threaded_unit_gate"},
    )

    assert report.kind == "independent_map_serial_identity"
    assert report.backend == "python:thread"
    assert report.identity_passed is True
    assert report.problem_size == 3
    assert report.requested_workers == 5
    assert report.actual_workers == 3
    assert report.max_abs_error == 0.0
    assert report.metadata["case"] == "threaded_unit_gate"
    assert report.metadata["executor"] == "thread"
    assert report.metadata["parallel_enabled"] is True
    assert report.metadata["worker_metadata"] == {
        "requested_workers": 5,
        "actual_workers": 3,
        "problem_size": 3,
        "executor": "thread",
        "parallel_enabled": True,
    }


def test_independent_ensemble_provenance_gate_closes_uq_optimization_batching() -> None:
    values = [0.05, 0.2, 0.45, 0.8]

    def fn(value: float) -> dict[str, jnp.ndarray]:
        x = jnp.asarray(value)
        residual = x - 0.35
        return {
            "objective": jnp.asarray(residual * residual + 0.1 * x),
            "gradient_proxy": jnp.asarray([2.0 * residual + 0.1, x**2]),
            "uq_weight": jnp.asarray(1.0 / (1.0 + x * x)),
        }

    report = parallel.independent_ensemble_provenance_gate(
        fn,
        values,
        workers=99,
        executor="threads",
        workload="optimization_ensemble",
        atol=0.0,
        rtol=0.0,
        metadata={"case": "optimization_uq_batch"},
    )

    assert isinstance(report, parallel.IndependentEnsembleProvenanceReport)
    assert report.kind == "independent_ensemble_provenance_gate"
    assert report.workload == "optimization_ensemble"
    assert report.passed is True
    assert report.identity_passed is True
    assert report.ordering_passed is True
    assert report.worker_clipping_passed is True
    assert report.reconstruction_identity_passed is True
    assert report.exception_metadata_passed is True
    assert report.requested_workers == 99
    assert report.actual_workers == len(values)
    assert report.serial_indices == (0, 1, 2, 3)
    assert report.parallel_indices == report.serial_indices
    assert report.reconstructed_indices == report.serial_indices
    assert report.identity_report.max_abs_error == 0.0
    assert report.exception_metadata["index"] == 1
    assert report.exception_metadata["executor"] == "thread"
    assert report.exception_metadata["actual_workers"] == 2
    assert report.exception_metadata["original_type"] == "ValueError"
    assert report.metadata["case"] == "optimization_uq_batch"
    assert (
        report.metadata["contract"]["claim_level"] == "production_independent_batching"
    )
    assert report.to_dict()["passed"] is True


def test_independent_ensemble_provenance_gate_rejects_empty_and_bad_workloads() -> None:
    with pytest.raises(ValueError, match="at least one item"):
        parallel.independent_ensemble_provenance_gate(lambda x: x, [], workers=2)
    with pytest.raises(ValueError, match="workload"):
        parallel.independent_ensemble_provenance_gate(
            lambda x: x,
            [1.0],
            workload="independent_ky_scan",
        )


def test_independent_map_parallel_failures_include_worker_metadata() -> None:
    def fn(value: int) -> int:
        if value == 2:
            raise ValueError("bad ky point")
        return value

    with pytest.raises(
        parallel.IndependentMapExecutionError,
        match=(
            "independent_map task 1 failed with executor='thread' "
            "and actual_workers=2: ValueError: bad ky point"
        ),
    ) as exc_info:
        parallel.independent_map(fn, [1, 2, 3], workers=2, executor="thread")

    assert exc_info.value.index == 1
    assert exc_info.value.executor == "thread"
    assert exc_info.value.actual_workers == 2


@pytest.mark.gpu
def test_cpu_gpu_short_window_gate_matches_within_tolerance() -> None:
    import os
    from dataclasses import replace

    if os.environ.get("GKX_DEVICE_PARITY", "").strip() not in {
        "1",
        "true",
        "yes",
    }:
        pytest.skip("Set GKX_DEVICE_PARITY=1 to enable CPU/GPU parity gate.")

    try:
        cpu_devices = jax.devices("cpu")
    except Exception:
        cpu_devices = ()
    try:
        gpu_devices = jax.devices("gpu")
    except Exception:
        gpu_devices = ()

    cpu = cpu_devices[0] if cpu_devices else None
    gpu = gpu_devices[0] if gpu_devices else None
    if cpu is None or gpu is None:
        pytest.skip("No GPU backend detected for JAX.")

    from support.paths import load_repo_script
    from gkx.runtime import (
        run_runtime_nonlinear,
    )

    restart_helpers = load_repo_script(
        Path("tests/integration/runtime/test_runtime_runner.py"),
        module_name="runtime_restart_gate_helpers",
    )
    cfg = restart_helpers._restart_base_cfg()
    cfg = replace(cfg, time=replace(cfg.time, dt=0.02))

    def _run_on(device):
        with jax.default_device(device):
            out = run_runtime_nonlinear(
                cfg,
                ky_target=0.2,
                kx_target=0.0,
                Nl=4,
                Nm=6,
                dt=0.02,
                steps=6,
                sample_stride=1,
                diagnostics_stride=1,
                return_state=True,
            )
        assert out.state is not None
        return np.asarray(out.state)

    state_cpu = _run_on(cpu)
    state_gpu = _run_on(gpu)

    # GPU FFTs can introduce small roundoff differences; gate on a stable scalar.
    norm_cpu = float(np.linalg.norm(state_cpu.ravel()))
    norm_gpu = float(np.linalg.norm(state_gpu.ravel()))
    assert norm_cpu > 0.0
    assert norm_gpu > 0.0
    assert norm_gpu == pytest.approx(norm_cpu, rel=2.0e-4, abs=1.0e-7)


# ---- test_sharding.py ----

import gkx.parallel.state as sharding_mod
from gkx.parallel.state import resolve_state_sharding


def _state_5d():
    return jnp.zeros((2, 2, 4, 1, 8), dtype=jnp.complex64)


def _state_6d():
    return jnp.zeros((1, 2, 2, 4, 1, 8), dtype=jnp.complex64)


def test_state_sharding_disabled():
    G0 = _state_5d()
    assert resolve_state_sharding(G0, None) is None
    assert resolve_state_sharding(G0, "none") is None
    assert resolve_state_sharding(G0, "off") is None
    assert resolve_state_sharding(G0, "") is None
    assert resolve_state_sharding(G0, " false ") is None
    assert resolve_state_sharding(G0, "0") is None


def test_state_sharding_invalid():
    G0 = _state_5d()
    with pytest.raises(ValueError):
        resolve_state_sharding(G0, "banana")


def test_state_sharding_single_device_noop():
    G0 = _state_6d()
    sharding = resolve_state_sharding(G0, "ky", devices=[jax.devices()[0]])
    assert sharding is None


def test_state_sharding_builds_partition_specs_with_fake_mesh(monkeypatch):
    class FakeNamedSharding:
        def __init__(self, mesh, spec):
            self.mesh = mesh
            self.spec = spec

    monkeypatch.setattr(
        sharding_mod,
        "_mesh_from_devices",
        lambda devices, axis_name: f"mesh:{axis_name}",
    )
    monkeypatch.setattr(sharding_mod, "NamedSharding", FakeNamedSharding)

    ky_sharding = resolve_state_sharding(
        _state_5d(), "auto", axis_name="batch", devices=[object(), object()]
    )
    species_sharding = resolve_state_sharding(
        _state_6d(), "species", axis_name="batch", devices=[object(), object()]
    )

    assert ky_sharding.mesh == "mesh:batch"
    assert ky_sharding.spec == sharding_mod.PartitionSpec(
        None, None, "batch", None, None
    )
    assert species_sharding.spec == sharding_mod.PartitionSpec(
        "batch", None, None, None, None, None
    )

    with pytest.raises(ValueError, match="Cannot shard"):
        resolve_state_sharding(_state_5d(), "species", devices=[object(), object()])
    with pytest.raises(ValueError, match="5 or 6 dimensions"):
        resolve_state_sharding(jnp.zeros((2, 2)), "ky", devices=[object(), object()])


# ---- test_parallel_decomposition.py ----

from gkx.parallel.independent import (
    DecompositionContract,
    ReconstructionIdentityReport,
    ShardAssignment,
    build_independent_portfolio_decomposition,
    reconstruct_serial,
    serial_reconstruction_identity_report,
    shard_sequence,
)


ROOT = REPO_ROOT


def test_independent_ky_decomposition_is_deterministic_balanced_and_ordered() -> None:
    first = build_independent_portfolio_decomposition(
        7,
        requested_shards=3,
        workload="independent_ky_scan",
    )
    second = build_independent_portfolio_decomposition(
        7,
        requested_shards=3,
        workload="independent_ky_scan",
    )

    assert first == second
    assert first.independent_work is True
    assert first.changes_solver_layout is False
    assert first.actual_shards == 3
    assert [shard.indices for shard in first.shards] == [
        (0, 1, 2),
        (3, 4),
        (5, 6),
    ]
    assert [shard.size for shard in first.shards] == [3, 2, 2]
    assert [shard.start for shard in first.shards] == [0, 3, 5]
    assert [shard.stop for shard in first.shards] == [3, 5, 7]
    assert "production independent batching" in first.claim_label
    assert (
        "not a nonlinear state-domain decomposition speedup claim" in first.claim_label
    )
    assert first.to_dict()["workload"] == "independent_ky_scan"
    assert (
        first.shards[0].to_dict()["label"].startswith("independent_ky_scan:shard_000")
    )


def test_uq_decomposition_reconstructs_serial_identity() -> None:
    values = tuple(f"member-{idx}" for idx in range(8))
    contract = build_independent_portfolio_decomposition(
        len(values),
        requested_shards=4,
        workload="uq_ensemble",
    )

    shards = shard_sequence(values, contract)
    reconstructed = reconstruct_serial(contract, shards)
    report = serial_reconstruction_identity_report(values, contract)

    assert shards == (
        ("member-0", "member-1"),
        ("member-2", "member-3"),
        ("member-4", "member-5"),
        ("member-6", "member-7"),
    )
    assert reconstructed == values
    assert report == ReconstructionIdentityReport(
        workload="uq_ensemble",
        claim_level="production_independent_batching",
        claim_label=contract.claim_label,
        n_items=8,
        requested_shards=4,
        actual_shards=4,
        identity_passed=True,
        expected_indices=tuple(range(8)),
        reconstructed_indices=tuple(range(8)),
        missing_indices=(),
        duplicate_indices=(),
        out_of_range_indices=(),
        out_of_order=False,
    )
    assert report.to_dict()["identity_passed"] is True


def test_optimization_ensemble_decomposition_uses_production_independent_contract() -> (
    None
):
    values = tuple({"candidate": idx, "objective": idx * idx} for idx in range(5))
    contract = build_independent_portfolio_decomposition(
        len(values),
        requested_shards=8,
        workload="optimization_ensemble",
    )
    report = serial_reconstruction_identity_report(values, contract)

    assert contract.workload == "optimization_ensemble"
    assert contract.claim_level == "production_independent_batching"
    assert contract.actual_shards == 5
    assert contract.independent_work is True
    assert contract.changes_solver_layout is False
    assert "independent optimization ensemble" in contract.claim_label
    assert "not a nonlinear state-domain decomposition" in contract.claim_label
    assert report.identity_passed is True
    assert reconstruct_serial(contract, shard_sequence(values, contract)) == values


def test_decomposition_handles_empty_and_oversharded_portfolios_without_empty_shards() -> (
    None
):
    empty = build_independent_portfolio_decomposition(
        0,
        requested_shards=4,
        workload="uq_ensemble",
    )
    oversharded = build_independent_portfolio_decomposition(
        3,
        requested_shards=8,
        workload="independent_ky_scan",
    )

    assert empty.actual_shards == 0
    assert empty.shards == ()
    assert serial_reconstruction_identity_report((), empty).identity_passed is True
    assert oversharded.actual_shards == 3
    assert [shard.indices for shard in oversharded.shards] == [(0,), (1,), (2,)]
    assert all(shard.size == 1 for shard in oversharded.shards)
    assert reconstruct_serial(
        oversharded, shard_sequence(("a", "b", "c"), oversharded)
    ) == (
        "a",
        "b",
        "c",
    )


def test_decomposition_rejects_invalid_counts_workloads_and_mismatched_values() -> None:
    with pytest.raises(ValueError, match="requested_shards"):
        build_independent_portfolio_decomposition(
            3,
            requested_shards=0,
            workload="independent_ky_scan",
        )
    with pytest.raises(ValueError, match="n_items"):
        build_independent_portfolio_decomposition(
            -1,
            requested_shards=1,
            workload="uq_ensemble",
        )
    with pytest.raises(ValueError, match="workload"):
        build_independent_portfolio_decomposition(
            3,
            requested_shards=1,
            workload="diagnostic_nonlinear_domain",  # type: ignore[arg-type]
        )

    contract = build_independent_portfolio_decomposition(
        3,
        requested_shards=2,
        workload="uq_ensemble",
    )
    with pytest.raises(ValueError, match="values length"):
        shard_sequence(("only-one",), contract)
    with pytest.raises(ValueError, match="actual_shards"):
        reconstruct_serial(contract, (("a", "b"),))
    with pytest.raises(ValueError, match="assignment size"):
        reconstruct_serial(contract, (("a",), ("b",)))


def test_manual_bad_assignment_report_can_expose_claim_scoped_identity_failure() -> (
    None
):
    bad_contract = DecompositionContract(
        workload="diagnostic_nonlinear_domain",
        claim_level="diagnostic_nonlinear_domain_partition",
        claim_label="diagnostic nonlinear state-domain partition contract",
        n_items=3,
        requested_shards=2,
        actual_shards=2,
        shards=(
            ShardAssignment(
                shard_id=0,
                start=0,
                stop=2,
                indices=(0, 2),
                label="bad:0",
            ),
            ShardAssignment(
                shard_id=1,
                start=2,
                stop=3,
                indices=(1,),
                label="bad:1",
            ),
        ),
        independent_work=False,
        changes_solver_layout=True,
    )
    report = serial_reconstruction_identity_report(("a", "b", "c"), bad_contract)

    assert report.identity_passed is False
    assert report.missing_indices == ()
    assert report.duplicate_indices == ()
    assert report.out_of_range_indices == ()
    assert report.out_of_order is True
    assert report.reconstructed_indices == (0, 2, 1)


# ---- from test_parallel_nonlinear_routing.py ----
# Unit contracts: routing ``[parallel]`` into the nonlinear solver path.
#
# The multi-device cases need more than one JAX device. Run them with
# ``XLA_FLAGS=--xla_force_host_platform_device_count=4``; the wide-coverage
# runner supplies that through ``WIDE_COVERAGE_LOGICAL_CPU_DEVICES``. Without it
# they skip rather than silently passing on one device.


_RUN_KWARGS: dict[str, object] = {
    "ky_target": 0.2,
    "Nl": 3,
    "Nm": 4,
    "dt": 0.01,
    "steps": 3,
    "sample_stride": 1,
}


def _nonlinear_cfg(
    parallel: RuntimeParallelConfig | None = None, *, ky_layout: str = "full"
) -> RuntimeConfig:
    """Return a small periodic nonlinear case with ``Ny = 8``.

    The stored ky extent is 8 on the two-sided axis and ``Nyc = 5`` on the
    ``ky >= 0`` one, which no even device count divides.
    """

    cfg = RuntimeConfig(
        grid=GridConfig(
            Nx=1,
            Ny=8,
            Nz=16,
            Lx=6.28,
            Ly=6.28,
            boundary="periodic",
            ky_layout=ky_layout,
        ),
        time=TimeConfig(t_max=0.2, dt=0.01, method="rk2", sample_stride=1),
        geometry=GeometryConfig(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778),
        init=InitializationConfig(
            init_field="density", init_amp=1.0e-8, gaussian_init=False
        ),
        species=(RuntimeSpeciesConfig(name="ion"),),
        normalization=RuntimeNormalizationConfig(contract="cyclone"),
        physics=RuntimePhysicsConfig(linear=False, nonlinear=True),
        terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    )
    return cfg if parallel is None else replace(cfg, parallel=parallel)


def _live_cfg(
    parallel: RuntimeParallelConfig | None = None, *, ky_layout: str = "full"
) -> RuntimeConfig:
    """Return a deck of the same size whose state and fields actually evolve.

    :func:`_nonlinear_cfg` seeds a single mode that stays put (``phi`` is
    identically zero and the state does not change over the run), so an
    identity on it cannot fail. This one has ``Nx = 4``, a larger box and a
    multimode start at ``1e-2``; over 20 rk2 steps the state moves by about
    ``5e-4`` and ``max |phi|`` is about ``4e-3``.
    """

    cfg = _nonlinear_cfg(parallel, ky_layout=ky_layout)
    return replace(
        cfg,
        grid=replace(cfg.grid, Nx=4, Lx=31.4, Ly=31.4),
        init=replace(cfg.init, init_amp=1.0e-2, init_single=False),
    )


def _fake_plan(
    count: int = 2, *, strict_identity: bool = True
) -> NonlinearParallelPlan:
    """Return a plan with placeholder devices for host-only contract checks."""

    return NonlinearParallelPlan(
        axis="ky",
        devices=tuple(object() for _ in range(count)),
        strict_identity=strict_identity,
    )


def _require_devices(count: int) -> None:
    if len(jax.devices()) < count:
        pytest.skip(f"requires {count} logical CPU devices or accelerators")


# ---- plan resolution: nothing is accepted and then ignored ----


def test_serial_strategy_resolves_to_no_plan() -> None:
    assert resolve_nonlinear_parallel_plan(RuntimeParallelConfig()) is None
    assert resolve_nonlinear_parallel_plan(None) is None


@pytest.mark.parametrize(
    "strategy",
    ["batch", "combined_ky", "velocity"],
)
def test_unsupported_strategy_raises_instead_of_running_serial(strategy: str) -> None:
    """A strategy with no nonlinear route must fail, not quietly run serially."""

    axis = "species" if strategy == "velocity" else "ky"  # the one velocity axis left
    with pytest.raises(NonlinearParallelRoutingError) as excinfo:
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(strategy=strategy, axis=axis, num_devices=2)
        )
    message = str(excinfo.value)
    assert strategy in message
    assert "shard_map" in message and "axis='ky'" in message


def test_z_axis_is_rejected_with_the_measured_reason() -> None:
    """axis='z' names both blockers rather than pretending to be routable."""

    with pytest.raises(NonlinearParallelRoutingError) as excinfo:
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(strategy="shard_map", axis="z", num_devices=2)
        )
    message = str(excinfo.value)
    assert "spectral FFT along z" in message
    assert "device_z" in message
    assert "axis='ky'" in message


@pytest.mark.parametrize("axis", ["kx", "l", "laguerre"])
def test_unsupported_axis_raises(axis: str) -> None:
    with pytest.raises(NonlinearParallelRoutingError, match="axis='ky'"):
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(strategy="shard_map", axis=axis, num_devices=2)
        )


def test_auto_selects_the_species_hermite_mesh_and_says_which(monkeypatch) -> None:
    """``auto = true`` resolves the mesh from the devices and reports it."""

    _require_devices(2)
    from gkx.workflows.runtime.parallel_nonlinear import resolve_species_hermite_mesh

    plan = resolve_nonlinear_parallel_plan(
        RuntimeParallelConfig(auto=True, num_devices=2)
    )
    assert plan is not None and plan.axis == "species_hermite" and plan.auto
    resolved = resolve_species_hermite_mesh(
        jnp.zeros((2, 4, 16, 4, 4, 4), dtype=jnp.complex64), plan
    )
    assert resolved.mesh_shape == (2, 1)
    described = resolved.describe()
    assert "2 species x 1 Hermite" in described
    assert "auto-selected" in described
    assert "no halo" in described

    devices = tuple(
        SimpleNamespace(id=i, process_index=p) for i, p in enumerate((0, 0, 1, 1))
    )
    monkeypatch.setattr(jax, "devices", lambda: devices)
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    state = SimpleNamespace(shape=(1, 2, 4, 3, 4, 8))
    for num_devices in (None, 2):
        plan = resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(auto=True, num_devices=num_devices)
        )
        resolved = resolve_species_hermite_mesh(state, plan)
        assert resolved.device_count == 2
        assert [d.id for d in resolved.devices[:2]] == [0, 2]
    for invalid in (3, 4):
        plan = resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(auto=True, num_devices=invalid)
        )
        with pytest.raises(NonlinearParallelRoutingError, match=f"factor {invalid}"):
            resolve_species_hermite_mesh(state, plan)


def test_auto_conflicting_with_an_explicit_strategy_is_an_error() -> None:
    """``auto`` must not silently overrule an explicit request."""

    with pytest.raises(ValueError, match="conflicts with"):
        RuntimeParallelConfig(auto=True, strategy="batch")
    with pytest.raises(ValueError, match="conflicts with"):
        RuntimeParallelConfig(auto=True, axis="kx")


def test_indivisible_device_count_names_the_counts_that_work() -> None:
    """A rejected mesh reports its alternatives, not only its failure."""

    _require_devices(3)
    from gkx.workflows.runtime.parallel_nonlinear import resolve_species_hermite_mesh

    plan = resolve_nonlinear_parallel_plan(
        RuntimeParallelConfig(strategy="shard_map", axis="m", num_devices=3)
    )
    with pytest.raises(NonlinearParallelRoutingError) as excinfo:
        resolve_species_hermite_mesh(
            jnp.zeros((2, 4, 16, 4, 4, 4), dtype=jnp.complex64), plan
        )
    message = str(excinfo.value)
    assert "supports 1, 2, 4, 8, 16 devices" in message
    assert "divide" in message


@pytest.mark.parametrize("platform", ["gpu", "cuda", "rocm", "cpu"])
def test_one_process_two_axis_gpu_mesh_is_refused(platform) -> None:
    """2 species x 2 Hermite on GPUs of one process aborted in XLA's first
    all-reduce on A100s; refused there, kept on CPUs and for one split axis."""

    from gkx.workflows.runtime.parallel_nonlinear import (
        NonlinearParallelPlan,
        resolve_species_hermite_mesh,
    )

    devices = tuple(
        SimpleNamespace(platform=platform, process_index=0) for _ in range(4)
    )
    plan = NonlinearParallelPlan("species_hermite", devices, strict_identity=False)
    two_species = jnp.zeros((2, 2, 8, 3, 4, 4), dtype=jnp.complex64)
    if platform == "cpu":
        assert resolve_species_hermite_mesh(two_species, plan).mesh_shape == (2, 2)
    else:
        with pytest.raises(NonlinearParallelRoutingError, match="one process per GPU"):
            resolve_species_hermite_mesh(two_species, plan)
    one_species = jnp.zeros((1, 2, 8, 3, 4, 4), dtype=jnp.complex64)
    assert resolve_species_hermite_mesh(one_species, plan).mesh_shape == (1, 4)
    # Forced num_devices=3 with auto=True must validate 3 directly, not shrink to 2x1.
    with pytest.raises(NonlinearParallelRoutingError, match="cannot factor 3 devices"):
        resolve_species_hermite_mesh(
            two_species, replace(plan, devices=devices[:3], auto=True, forced=True)
        )
    if platform != "cpu":
        # Unforced auto mode falls back to the species-only split.
        auto = resolve_species_hermite_mesh(two_species, replace(plan, auto=True))
        assert auto.mesh_shape == (2, 1)
        # Explicit num_devices with auto=True honors the refusal instead of downgrading.
        with pytest.raises(NonlinearParallelRoutingError, match="one process per GPU"):
            resolve_species_hermite_mesh(
                two_species, replace(plan, auto=True, forced=True)
            )
        two_per_process = tuple(
            SimpleNamespace(platform=platform, process_index=i // 2) for i in range(4)
        )
        with pytest.raises(NonlinearParallelRoutingError, match="num_devices = 2"):
            resolve_species_hermite_mesh(
                two_species, replace(plan, devices=two_per_process)
            )


def test_auto_placement_accounts_for_one_process_two_axis_gpu_refusal(
    monkeypatch,
) -> None:
    """Auto placement skips a hanging one-process 2x2 GPU mesh before printing or
    committing to a mesh that would silently shrink to an OOM 2x1 split."""

    from gkx.workflows.runtime import parallel_nonlinear as pn

    devices = _fake_gpus(4, limit_gib=40.0, platform="cuda")
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: devices)
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    # 100.16 GiB working set: 25.04 GiB/GPU on 4 GPUs (fits, but 2x2 hangs),
    # 50.08 GiB/GPU on 2 GPUs (> 36.0 GiB budget).
    oversized = (2, 4, 32, 33, 192, 296)
    implicit_plan = NonlinearParallelPlan(
        "species_hermite", devices, strict_identity=False, auto=True, implicit=True
    )
    for plan in (implicit_plan, replace(implicit_plan, implicit=False)):
        with pytest.raises(
            pn.NonlinearPlacementMemoryError, match="srun -n 4 --gpus-per-task=1"
        ):
            pn.choose_auto_placement(plan, oversized, itemsize=16)
    with pytest.raises(
        pn.NonlinearPlacementMemoryError, match="srun -n 4 --gpus-per-task=1"
    ):
        pn.place_auto(
            replace(implicit_plan, implicit=False), oversized, show_progress=False
        )

    # When 2 GPUs fit (25.04 GiB/GPU <= 36.0 GiB), auto selects 2 GPUs directly.
    fits_two = (2, 4, 16, 33, 192, 296)
    chosen, why = pn.choose_auto_placement(implicit_plan, fits_two, itemsize=16)
    assert chosen is not None and len(chosen.devices) == 2 and "more than one" in why
    resolved = pn.resolve_species_hermite_mesh(SimpleNamespace(shape=fits_two), chosen)
    assert resolved.mesh_shape == (2, 1)

    # Multi-process with 2 GPUs per process: 4-GPU 2x2 hangs, 2-GPU 2x1 fits when small.
    stats = {"bytes_limit": int(40.0 * 2**30)}
    two_per_proc = tuple(
        SimpleNamespace(
            platform="cuda",
            id=i,
            process_index=i % 2,
            device_kind="A100",
            memory_stats=lambda: stats,
        )
        for i in range(4)
    )
    monkeypatch.setattr(jax, "local_devices", lambda *a, **k: two_per_proc[:2])
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    mp_plan = NonlinearParallelPlan(
        "species_hermite", two_per_proc, strict_identity=False, auto=True
    )
    with pytest.raises(
        pn.NonlinearPlacementMemoryError, match="srun -n 4 --gpus-per-task=1"
    ):
        pn.choose_auto_placement(mp_plan, oversized, itemsize=16)
    chosen, why = pn.choose_auto_placement(mp_plan, fits_two, itemsize=16)
    assert chosen is not None and len(chosen.devices) == 2 and "more than one" in why


def test_independent_worker_options_are_rejected() -> None:
    with pytest.raises(NonlinearParallelRoutingError, match="worker pool"):
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(
                strategy="shard_map", axis="ky", num_devices=2, backend="thread"
            )
        )
    with pytest.raises(NonlinearParallelRoutingError, match="batch_size"):
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(
                strategy="shard_map", axis="ky", num_devices=2, batch_size=2
            )
        )


def test_unsatisfiable_device_request_raises_a_routing_error() -> None:
    with pytest.raises(NonlinearParallelRoutingError, match="num_devices"):
        resolve_nonlinear_parallel_plan(
            RuntimeParallelConfig(
                strategy="shard_map", axis="ky", num_devices=len(jax.devices()) + 8
            )
        )


def test_plan_honours_num_devices() -> None:
    _require_devices(2)
    plan = resolve_nonlinear_parallel_plan(
        RuntimeParallelConfig(strategy="shard_map", axis="ky", num_devices=2)
    )
    assert plan is not None
    assert plan.device_count == 2
    assert plan.strict_identity is True
    assert "axis='ky'" in plan.describe()


def test_indivisible_ky_extent_is_placed_replicated_on_the_mesh() -> None:
    """JAX places arrays only in equal shares, so an uneven ky extent -- the
    ``ky >= 0`` axis's odd ``Nyc`` -- enters replicated on the same mesh."""

    _require_devices(2)
    plan = replace(_fake_plan(2), devices=tuple(jax.devices()[:2]))
    state = jnp.arange(12, dtype=jnp.complex64).reshape(1, 1, 3, 1, 4)
    placed = shard_nonlinear_state(state, plan)
    assert placed.sharding.is_fully_replicated
    assert placed.sharding.device_set == set(plan.devices)
    np.testing.assert_array_equal(np.asarray(placed), np.asarray(state))


def test_divisible_ky_extent_is_split_across_the_mesh() -> None:
    _require_devices(2)
    plan = replace(_fake_plan(2), devices=tuple(jax.devices()[:2]))
    state = jnp.zeros((1, 1, 4, 1, 4), dtype=jnp.complex64)
    placed = shard_nonlinear_state(state, plan)
    assert not placed.sharding.is_fully_replicated
    assert {shard.data.shape[-3] for shard in placed.addressable_shards} == {2}


# ---- fail-closed identity ----


def test_identity_gate_accepts_an_exact_match() -> None:
    state = jnp.ones((2, 2), dtype=jnp.complex64)
    assert_nonlinear_parallel_identity(
        serial_state=state, sharded_state=state, plan=_fake_plan()
    )


def test_identity_gate_raises_on_a_perturbed_state() -> None:
    serial = jnp.ones((2, 2), dtype=jnp.complex64)
    with pytest.raises(NonlinearParallelIdentityError) as excinfo:
        assert_nonlinear_parallel_identity(
            serial_state=serial,
            sharded_state=serial * 1.5,
            plan=_fake_plan(),
        )
    message = str(excinfo.value)
    assert "final_state" in message
    assert "discarded" in message


def test_identity_gate_raises_on_a_perturbed_diagnostic_trace() -> None:
    """A route that reproduces the state but not the traces still fails."""

    state = jnp.ones((2, 2), dtype=jnp.complex64)
    serial_diag = type("Diag", (), {"Wg_t": np.ones(4), "heat_flux_t": np.ones(4)})()
    sharded_diag = type(
        "Diag", (), {"Wg_t": np.ones(4), "heat_flux_t": np.full(4, 2.0)}
    )()
    with pytest.raises(NonlinearParallelIdentityError, match="heat_flux_t"):
        assert_nonlinear_parallel_identity(
            serial_state=state,
            sharded_state=state,
            serial_diagnostics=serial_diag,
            sharded_diagnostics=sharded_diag,
            plan=_fake_plan(),
        )


def test_identity_gate_reports_a_shape_mismatch_as_a_failure() -> None:
    with pytest.raises(NonlinearParallelIdentityError):
        assert_nonlinear_parallel_identity(
            serial_state=jnp.ones((2, 2), dtype=jnp.complex64),
            sharded_state=jnp.ones((2, 3), dtype=jnp.complex64),
            plan=_fake_plan(),
        )


# ---- end-to-end runtime routing ----


@pytest.mark.parametrize(
    ("axis", "num_devices", "ky_layout"),
    [
        pytest.param(
            axis,
            num_devices,
            ky_layout,
            # Over 60 s on a hosted runner; the other seven cases take under 30 s.
            marks=pytest.mark.slow
            if (axis, num_devices, ky_layout) == ("species_hermite", 2, "half")
            else (),
        )
        for ky_layout in ("full", "half")
        for num_devices in (2, 4)
        for axis in ("ky", "species_hermite")
    ],
)
def test_shard_map_nonlinear_run_matches_serial_diagnostics(
    num_devices: int, ky_layout: str, axis: str
) -> None:
    """A sharded nonlinear run reproduces the serial run's diagnostics.

    On ``"half"`` the stored extent is ``Nyc = 5``, which neither device count
    divides; the run is accepted rather than refused (SHARD-PAD, plan F.6).
    """

    _require_devices(num_devices)
    cfg = _live_cfg(ky_layout=ky_layout)
    cfg = replace(cfg, time=replace(cfg.time, run_to="t_max"))
    if axis == "species_hermite" and ky_layout == "half":
        cfg = replace(
            cfg,
            time=replace(cfg.time, method="rk4-pi", fixed_dt=False, dt_max=0.01),
            species=cfg.species
            + (RuntimeSpeciesConfig(name="electron", charge=-1.0, mass=0.1),),
            physics=replace(cfg.physics, adiabatic_electrons=False),
        )
    options = {
        **_RUN_KWARGS,
        "Nm": 8,
        "steps": 5,
        "sample_stride": 3,
        "diagnostics_stride": 2,
        "return_state": True,
    }
    serial = run_runtime_nonlinear(cfg, **options)
    messages = []
    parallel = RuntimeParallelConfig(
        strategy="shard_map", axis=axis, num_devices=num_devices
    )
    sharded = run_runtime_nonlinear(
        replace(cfg, parallel=parallel), status_callback=messages.append, **options
    )
    if axis == "species_hermite":
        assert any("RHS with production post-step diagnostics" in m for m in messages)
    np.testing.assert_allclose(sharded.t, [0.01, 0.04, 0.05])
    assert np.asarray(sharded.state).shape[-3] == (8 if ky_layout == "full" else 5)
    assert serial.diagnostics is not None and sharded.diagnostics is not None
    # The live deck's field energy is nonzero, so the comparison can fail.
    assert np.max(np.abs(np.asarray(serial.diagnostics.Wphi_t))) > 0.0
    np.testing.assert_allclose(
        np.asarray(sharded.state), np.asarray(serial.state), rtol=0.0, atol=5.0e-6
    )
    pairs = [
        (value, getattr(serial.diagnostics, name))
        for name, value in vars(sharded.diagnostics).items()
        if name != "resolved" and value is not None
    ]
    assert sharded.diagnostics.resolved is not None
    assert serial.diagnostics.resolved is not None
    pairs.extend(
        (value, getattr(serial.diagnostics.resolved, name))
        for name, value in vars(sharded.diagnostics.resolved).items()
    )
    for candidate, reference in pairs:
        np.testing.assert_allclose(candidate, reference, rtol=1.0e-4, atol=5.0e-6)
        if axis == "species_hermite":
            assert getattr(candidate, "is_fully_replicated", True)
    if axis == "species_hermite" and num_devices == 2 and ky_layout == "half":
        fixed = replace(cfg, time=replace(cfg.time, fixed_dt=True))
        opts = dict(Nl=3, Nm=8, steps=2, resolved_diagnostics=False)
        reference = gkx.prepare(fixed, **opts)
        named = gkx.prepare(
            replace(fixed, parallel=replace(parallel, strict_identity=False)), **opts
        )

        def loss(state, model, diagnostic):
            final, (traces, _, _), _ = model._backend.run_arrays(state)
            energy = jnp.real(jnp.vdot(final, final))
            return jnp.mean(traces[2]) if diagnostic else energy

        differentiate = jax.value_and_grad(loss)
        for diagnostic in (False, True):
            gradients = [
                differentiate(sharded.state, m, diagnostic) for m in (reference, named)
            ]
            for value, target in zip(*gradients):
                np.testing.assert_allclose(value, target, rtol=1e-4, atol=5e-6)
            assert float(jnp.linalg.norm(gradients[0][1])) > 0

        def model_loss(scale, model):
            backend = model._backend
            params = replace(backend.params, rho=backend.params.rho * (1 + 0.1 * scale))
            geometry = replace(
                backend.geometry,
                bmag_profile=backend.geometry.bmag_profile * (1 + 0.07 * scale),
            )
            cache = build_linear_cache(
                build_spectral_grid(cfg.grid), geometry, params, 3, 8
            )
            _, _, fields = backend.run_arrays(
                sharded.state, geometry=geometry, cache=cache, params=params
            )
            return jnp.real(jnp.vdot(fields.phi, fields.phi))

        model_gradients = [
            jax.value_and_grad(model_loss)(jnp.asarray(0.15), m)
            for m in (reference, named)
        ]
        for value, target in zip(*model_gradients):
            np.testing.assert_allclose(value, target, rtol=1e-5, atol=1e-10)
        fd = (model_loss(0.20, named) - model_loss(0.10, named)) / 0.10
        assert abs(float(model_gradients[1][1])) > 0
        np.testing.assert_allclose(model_gradients[1][1], fd, rtol=1e-3, atol=1e-10)


@pytest.mark.parametrize("fixed_dt", [True, False])
def test_mesh_never_holds_a_whole_state_on_one_device(monkeypatch, fixed_dt) -> None:
    """Initial state, the 31-vector CFL Krylov basis (inspected at its eigenvalue
    solve) and the run's arguments (at the compiled-step check) stay in shards.
    The linked deck's end absorber makes fixed and adaptive steps measure the CFL."""

    from gkx.operators.nonlinear import policies
    import gkx.parallel.integrators as integrators

    _require_devices(2)
    cfg = _linked_mesh_cfg(fixed_dt)
    before, seen = {id(a) for a in jax.live_arrays()}, []

    def sharded(where, value):
        whole = [
            a.shape for a in jax.live_arrays()
            if id(a) not in before and a.shape[1:3] == (3, 8) and a.ndim == 6
            and len(a.sharding.device_set) < 2
        ]  # fmt: skip
        assert not whole, f"{where}: whole states {whole}"
        return seen.append(where) or value

    eigvals, check = np.linalg.eigvals, integrators.check_device_memory
    monkeypatch.setattr(
        policies.np.linalg, "eigvals", lambda h: eigvals(sharded("krylov", h))
    )
    monkeypatch.setattr(integrators, "check_device_memory", lambda c, *a: check(sharded("run", c), *a))  # fmt: skip
    full = {
        str(n): None for n in range(16)
    }  # a full executable cache evicts its oldest
    monkeypatch.setattr(integrators, "_EXECUTABLES", full)
    local_devices = jax.local_devices

    def no_cpu_backend(
        backend=None,
    ):  # JAX_PLATFORMS without cpu: start built on device
        if backend == "cpu":
            raise RuntimeError("Unknown backend cpu")
        return local_devices(backend=backend)

    if not fixed_dt:
        monkeypatch.setattr(jax, "local_devices", no_cpu_backend)
    options = {**_RUN_KWARGS, "Nm": 8, "steps": None, "return_state": True}
    state = run_runtime_nonlinear(cfg, **options).state  # fmt: skip
    assert "krylov" in seen and ("run" in seen) == fixed_dt
    assert np.isfinite(np.asarray(state)).all()


@pytest.mark.parametrize("fixed_dt", [True, False])
def test_mesh_steps_the_kept_block_as_the_serial_run_does(
    monkeypatch, fixed_dt
) -> None:
    """Both mesh routes (fixed-step final state; adaptive with diagnostics) are
    handed the kept 2/3 block, as the serial step is, and end on its state."""
    import gkx.parallel.integrators as integrators

    _require_devices(2)
    mesh = RuntimeParallelConfig(
        strategy="shard_map", axis="species_hermite", num_devices=2, strict_identity=False
    )  # fmt: skip
    cfg = _live_cfg(mesh, ky_layout="half")
    cfg = replace(
        cfg,
        grid=replace(cfg.grid, boundary="linked"),
        time=replace(
            cfg.time, fixed_dt=fixed_dt, diagnostics=not fixed_dt, run_to="t_max"
        ),
    )
    shapes = []
    for name in ("_prepare_nonlinear_species_hermite", "_prepare_species_hermite_rhs"):
        real = getattr(integrators, name)

        def seen(G0, *args, _real=real, **kwargs):
            shapes.append(tuple(G0.shape[-3:-1]))
            return _real(G0, *args, **kwargs)

        monkeypatch.setattr(integrators, name, seen)
    options = {**_RUN_KWARGS, "Nm": 4, "return_state": True}
    sharded = run_runtime_nonlinear(cfg, **options).state
    serial = run_runtime_nonlinear(
        replace(cfg, parallel=RuntimeParallelConfig()), **options
    ).state
    # The stepping RHS gets 3 of 5 ky rows and 3 of 4 kx (the adaptive CFL probe
    # before it applies the named RHS to the whole start, as the serial one does).
    assert shapes and shapes[-1] == (3, 3), shapes
    ref = np.asarray(serial)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    assert np.max(np.abs(np.asarray(sharded) - ref)) <= tol * np.max(np.abs(ref))


def test_a_serial_run_keeps_the_callers_default_device(monkeypatch, capsys) -> None:
    _require_devices(2)
    seen, build = [], nonlinear_workflow._build_initial_condition

    def recorded(*args, **kwargs):
        seen.append(jnp.zeros(()).devices())
        return build(*args, **kwargs)

    monkeypatch.setattr(nonlinear_workflow, "_build_initial_condition", recorded)
    with jax.default_device(jax.devices()[1]):
        run_runtime_nonlinear(_nonlinear_cfg(), **_RUN_KWARGS, show_progress=True)
    assert seen == [{jax.devices()[1]}]
    chosen = jax.devices()[1]
    assert (
        f"gkx placement: serial on {chosen.platform}:{chosen.id}"
        in capsys.readouterr().out
    )


def _linked_mesh_cfg(fixed_dt: bool) -> RuntimeConfig:
    mesh = RuntimeParallelConfig(
        strategy="shard_map", axis="species_hermite", num_devices=2, strict_identity=False
    )  # fmt: skip
    cfg = _live_cfg(mesh)
    time = replace(
        cfg.time, fixed_dt=fixed_dt, diagnostics=not fixed_dt, run_to="t_max"
    )
    return replace(
        cfg,
        grid=replace(cfg.grid, boundary="linked"),
        terms=replace(cfg.terms, end_damping=1.0),
        time=time,
    )


def test_mesh_streaming_frequency_is_the_serial_one(monkeypatch) -> None:
    """The sharded Arnoldi (end absorber included) gives the serial eigenvalue."""
    from gkx.operators.nonlinear import policies

    _require_devices(2)
    pairs, measure = [], policies.measured_streaming_frequency

    def both(*args, mesh_operator=None, **kwargs):
        value = measure(*args, mesh_operator=mesh_operator, **kwargs)
        if mesh_operator is not None:
            pairs.append((value, measure(*args, **kwargs)))
        return value

    monkeypatch.setattr(policies, "measured_streaming_frequency", both)
    run_runtime_nonlinear(_linked_mesh_cfg(True), **{**_RUN_KWARGS, "Nm": 8, "steps": None})  # fmt: skip
    assert pairs and pairs[0][0] > 0
    np.testing.assert_allclose(*np.asarray(pairs).T, rtol=1e-10)


def test_a_non_finite_shard_stops_the_mesh_run(monkeypatch) -> None:
    import gkx.parallel.integrators as integrators

    _require_devices(2)
    prepare = integrators._prepare_nonlinear_species_hermite

    def poisoned(*args, **kwargs):
        run = prepare(*args, **kwargs)

        def nan_in_the_last_block(G):
            out = run(G)
            return replace(out, state=out.state.at[:, :, -1].set(jnp.nan))

        return nan_in_the_last_block

    monkeypatch.setattr(integrators, "_prepare_nonlinear_species_hermite", poisoned)
    with pytest.raises(FloatingPointError, match="non-finite state"):
        run_runtime_nonlinear(_linked_mesh_cfg(True), **{**_RUN_KWARGS, "Nm": 8, "steps": None})  # fmt: skip


_SHARD_TASK = """
import jax, numpy as np
jax.config.update("jax_cpu_collectives_implementation", "gloo")
jax.distributed.initialize()
from jax.sharding import Mesh, NamedSharding, PartitionSpec
from gkx.parallel.integrators import host_copy, stage_from_host
full = np.arange(96, dtype=np.complex64).reshape(1, 3, 8, 2, 1, 2)
mesh = Mesh(np.asarray(jax.devices()).reshape(1, 2), ("s", "m"))
state = stage_from_host(full, NamedSharding(mesh, PartitionSpec("s", None, "m")))
assert [x.data.shape for x in state.addressable_shards] == [(1, 3, 4, 2, 1, 2)]
assert np.array_equal(host_copy(state), full)
"""


def test_two_processes_place_and_gather_only_their_hermite_shards() -> None:
    """Each task copies its own half of the state to its device, and the whole
    state comes back to every host one shard at a time."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": ""}
    env = {k: v for k, v in env.items() if not k.startswith(("SLURM_", "OMPI_"))}
    step = {"SLURM_JOB_ID": str(40000 + os.getpid() % 20000), "SLURM_NTASKS": "2"}
    step |= {"SLURM_STEP_NUM_TASKS": "2", "SLURM_STEP_NUM_NODES": "1"}
    step |= {"SLURM_STEP_NODELIST": "localhost"}
    tasks = [
        subprocess.Popen(
            [sys.executable, "-c", _SHARD_TASK],
            env={**env, **step, "SLURM_PROCID": str(i), "SLURM_LOCALID": str(i)},
        )
        for i in range(2)
    ]
    assert [task.wait(timeout=120) for task in tasks] == [0, 0]


@pytest.mark.parametrize("axis", [None, "species_hermite"])
def test_a_chunked_run_compiles_one_chunk_scan(axis: str | None) -> None:
    """Three chunks and a short last one lower the chunk scan (``run_keyed``) once,
    serial and on the mesh; a persistent-cache hit cannot hide a lowering."""

    cfg = _live_cfg()
    time = replace(cfg.time, fixed_dt=True, run_to="t_max", chunk_steps=3)
    cfg = replace(cfg, grid=replace(cfg.grid, Nz=8), time=time)
    options = {**_RUN_KWARGS, "Nl": 2, "dt": 0.0125, "steps": 11, "return_state": True}
    if axis is not None:
        _require_devices(2)
        serial = run_runtime_nonlinear(cfg, **options)
        cfg = replace(
            cfg,
            parallel=RuntimeParallelConfig(
                strategy="shard_map", axis=axis, num_devices=2, strict_identity=False
            ),
        )
    lowered, counting = [], [True]

    def listen(event: str, _duration: float, **_kwargs: object) -> None:
        frame = sys._getframe()
        while frame is not None and frame.f_code.co_name != "run_keyed":
            frame = frame.f_back
        if counting and frame and event.endswith("jaxpr_to_mlir_module_duration"):
            lowered.append(event)

    jax.monitoring.register_event_duration_secs_listener(listen)
    chunked = run_runtime_nonlinear(cfg, **options)
    counting.clear()  # jax < 0.7 cannot unregister a listener
    assert len(lowered) == 1
    np.testing.assert_allclose(chunked.t, 0.0125 * np.arange(1, 12), atol=1.0e-12)
    if axis is not None:
        np.testing.assert_allclose(chunked.state, serial.state, rtol=0.0, atol=5.0e-6)


def _inject_shard_perturbation(monkeypatch) -> None:
    """Offset the sharded initial state far above the identity tolerance.

    The offset has to beat ``atol`` in absolute terms: the gate is an
    ``abs or rel`` test, so scaling a ``1e-8`` initial amplitude would stay
    inside the absolute tolerance and prove nothing.
    """

    original = nonlinear_workflow.shard_nonlinear_state

    def perturbed(state, plan):
        sharded = original(state, plan)
        return sharded + jnp.asarray(1.0e-3, dtype=sharded.dtype)

    monkeypatch.setattr(nonlinear_workflow, "shard_nonlinear_state", perturbed)


def test_a_refused_mesh_warns_and_names_the_setting() -> None:
    """run_to='saturation' (the default) keeps a diagnostics-off run off the mesh."""

    _require_devices(2)
    mesh = RuntimeParallelConfig(
        strategy="shard_map", axis="species_hermite", num_devices=2,
        strict_identity=False,
    )  # fmt: skip
    cfg = _nonlinear_cfg(mesh)
    with pytest.warns(RuntimeWarning, match="run_to='saturation'.*t_max"):
        run_runtime_nonlinear(cfg, diagnostics=False, **_RUN_KWARGS)
    fixed = replace(cfg, time=replace(cfg.time, run_to="t_max"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        run_runtime_nonlinear(fixed, diagnostics=False, **_RUN_KWARGS)


@pytest.mark.parametrize(
    ("diagnostics", "time", "nu", "expected"),
    [
        (False, {}, 0.0, ["run_to='saturation' (set 't_max')"]),
        (
            False,
            {"method": "rk4-pi", "run_to": "t_max"},
            0.0,
            ["method='rk4-pi' (use a fixed-step method)"],
        ),
        (False, {"fixed_dt": False}, 0.0, []),  # the named diagnostic route runs
        (True, {}, 0.0, []),
        (False, {"run_to": "t_max"}, 0.1, ["collisions with nu != 0"]),
        (True, {"checkpoint": True}, 0.0, ["checkpoint"]),
    ],
)
def test_mesh_refusal_names_only_what_refused(diagnostics, time, nu, expected):
    """The reasons follow the same predicates as the route choice in _run_sharded."""

    base = dict(
        method="rk2", fixed_dt=True, run_to="saturation", checkpoint=False,
        collision_split=False, state_sharding=None,
    )  # fmt: skip
    cfg = SimpleNamespace(time=SimpleNamespace(**{**base, **time}), species=())
    policy = SimpleNamespace(
        diagnostics_on=diagnostics, fixed_mode_on=False, source_on=False
    )
    ctx = SimpleNamespace(
        G0=np.zeros((1, 3, 4, 1, 1, 1)),
        params=SimpleNamespace(nu=nu),
        terms=SimpleNamespace(collisions=1.0),
    )
    assert nonlinear_workflow._mesh_refusal(cfg, ctx, policy, None) == expected


def test_strict_identity_raises_when_the_sharded_answer_drifts(monkeypatch) -> None:
    """Injecting a perturbation into the sharded state must fail the run."""

    _require_devices(2)
    _inject_shard_perturbation(monkeypatch)
    with pytest.raises(NonlinearParallelIdentityError, match="final_state"):
        run_runtime_nonlinear(
            _nonlinear_cfg(
                RuntimeParallelConfig(strategy="shard_map", axis="ky", num_devices=2)
            ),
            **_RUN_KWARGS,
        )


def test_strict_identity_false_skips_the_serial_reference(monkeypatch) -> None:
    """strict_identity is the only thing standing between the two behaviours."""

    _require_devices(2)
    _inject_shard_perturbation(monkeypatch)
    messages: list[str] = []
    result = run_runtime_nonlinear(
        _nonlinear_cfg(
            RuntimeParallelConfig(
                strategy="shard_map",
                axis="ky",
                num_devices=2,
                strict_identity=False,
            )
        ),
        status_callback=messages.append,
        **_RUN_KWARGS,
    )
    assert result.diagnostics is not None
    assert any("skipping the serial identity gate" in message for message in messages)


def test_unsupported_strategy_fails_the_runtime_run_before_any_work() -> None:
    with pytest.raises(NonlinearParallelRoutingError, match="shard_map"):
        run_runtime_nonlinear(
            _nonlinear_cfg(RuntimeParallelConfig(strategy="batch", axis="ky")),
            **_RUN_KWARGS,
        )


# ---- [time] state_sharding: real placement, results read back ----


def _live_context(monkeypatch, ky_layout: str):
    """Return the runtime context (initial state, grid, geometry, ...) of the live deck."""

    captured: dict = {}
    original = nonlinear_workflow._run_once

    def spy(cfg, ctx, *args, **kwargs):
        captured["ctx"] = ctx
        return original(cfg, ctx, *args, **kwargs)

    monkeypatch.setattr(nonlinear_workflow, "_run_once", spy)
    cfg = _live_cfg(ky_layout=ky_layout)
    run_runtime_nonlinear(cfg, **{**_RUN_KWARGS, "steps": 1})
    monkeypatch.setattr(nonlinear_workflow, "_run_once", original)
    return cfg, captured["ctx"]


@pytest.mark.parametrize(
    ("ky_layout", "spec", "num_devices"),
    [
        ("full", "ky", 2),
        ("full", "ky", 4),
        ("half", "ky", 2),
        ("half", "ky", 4),
        ("full", "kx", 4),
    ],
)
def test_time_state_sharding_matches_serial(
    monkeypatch, ky_layout: str, spec: str, num_devices: int
) -> None:
    """``[time] state_sharding`` runs on real devices and reproduces the serial run.

    Before the fix, the two-sided ky split failed on XLA:CPU with the FFT
    thunk's layout RET_CHECK, and the half layout (``Nyc = 5``) raised
    ``IndivisibleError`` from ``device_put``. The failure only surfaced when
    the result was read, so the test reads both outputs back.
    """

    import gkx.solvers.time_runners as runners
    from gkx.parallel.state import resolve_state_sharding

    _require_devices(num_devices)
    cfg, ctx = _live_context(monkeypatch, ky_layout)
    devices = jax.devices()[:num_devices]
    monkeypatch.setattr(
        runners,
        "resolve_state_sharding",
        lambda G0, name: resolve_state_sharding(G0, name, devices=devices),
    )

    def run(sharding: str | None):
        time_cfg = replace(
            cfg.time, dt=ctx.dt, t_max=20 * ctx.dt, state_sharding=sharding
        )
        return runners.integrate_nonlinear_from_config(
            jnp.array(ctx.G0, copy=True),
            ctx.grid,
            ctx.geom,
            ctx.params,
            time_cfg,
            terms=ctx.terms,
        )

    serial_state, serial_fields = run(None)
    state, fields = run(spec)
    serial_state = np.asarray(serial_state)
    assert np.asarray(state).shape == serial_state.shape
    assert serial_state.shape[-3] == (8 if ky_layout == "full" else 5)
    # The deck must be live, or the comparison below proves nothing.
    assert np.max(np.abs(serial_state - np.asarray(ctx.G0))) > 1.0e-5
    assert np.max(np.abs(np.asarray(serial_fields.phi))) > 1.0e-4
    # float32: the sharded FFTs round apart from the serial ones by a few ulp.
    atol = by_precision(1.0e-12, 1.0e-5 * np.max(np.abs(serial_state)))
    np.testing.assert_allclose(np.asarray(state), serial_state, rtol=0.0, atol=atol)
    phi = np.asarray(serial_fields.phi)
    atol = by_precision(1.0e-12, 1.0e-5 * np.max(np.abs(phi)))
    np.testing.assert_allclose(np.asarray(fields.phi), phi, rtol=0.0, atol=atol)


# ---- memory check before a two-device run ----

_MEMORY_CHECK_SCRIPT = """
import os, sys
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=2"
os.environ["JAX_PLATFORMS"] = "cpu"
from dataclasses import replace
import gkx.parallel.integrators as integrators
from gkx.config import (
    GeometryConfig, GridConfig, InitializationConfig, RuntimeConfig,
    RuntimeNormalizationConfig, RuntimeParallelConfig, RuntimePhysicsConfig,
    RuntimeSpeciesConfig, RuntimeTermsConfig, TimeConfig,
)
from gkx.runtime import run_runtime_nonlinear

cfg = RuntimeConfig(
    grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=6.28, boundary="periodic"),
    time=TimeConfig(
        t_max=0.2, dt=0.01, method="rk2", sample_stride=1,
        diagnostics=False, fixed_dt=True, run_to="t_max",
    ),
    geometry=GeometryConfig(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778),
    init=InitializationConfig(init_field="density", init_amp=1.0e-8, gaussian_init=False),
    species=(RuntimeSpeciesConfig(name="ion"),),
    normalization=RuntimeNormalizationConfig(contract="cyclone"),
    physics=RuntimePhysicsConfig(linear=False, nonlinear=True),
    terms=RuntimeTermsConfig(nonlinear=1.0, hypercollisions=0.0, end_damping=0.0),
    parallel=RuntimeParallelConfig(
        strategy="shard_map", axis="species_hermite", num_devices=2, strict_identity=False
    ),
)
run = lambda: run_runtime_nonlinear(
    cfg, ky_target=0.2, Nl=3, Nm=4, dt=0.01, steps=2, sample_stride=1
)
run()  # CPU reports no free memory and no budget is set: nothing is refused
needs = []
real = integrators.check_device_memory
integrators.check_device_memory = lambda c, d, budget_bytes=None: needs.append(real(c, d))
run()
captured = []
prepare = integrators._prepare_nonlinear_species_hermite
integrators._prepare_nonlinear_species_hermite = lambda *a, **k: (
    captured.append((prepare(*a, **k), a[0])) or captured[-1][0]
)
run()
# The prepared step keeps its executable but is checked again on every call.
seen = []
integrators.check_device_memory = lambda c, d, b=None: seen.append((id(c), real(c, d)))
advance, G0 = captured[-1]
advance(G0)
advance(G0)
assert len(seen) == 2 and seen[0] == seen[1], seen
integrators.check_device_memory = lambda c, d, b=None: real(c, d, 1000)
try:
    run()
except MemoryError as exc:
    print("REFUSED", needs[0], exc)
    sys.exit(0)
sys.exit("no refusal")
"""


def test_two_device_run_is_refused_when_the_step_exceeds_the_device_budget() -> None:
    """A budget below the compiled step's need stops the run before the first step.

    This runs in a subprocess with a timeout: a failure that left one device
    waiting in a collective would hang, and the hang must fail the test.
    """

    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _MEMORY_CHECK_SCRIPT],
        capture_output=True,
        text=True,
        timeout=120,
        env={**__import__("os").environ, "PYTHONPATH": str(REPO_ROOT / "src")},
    )
    assert result.returncode == 0, result.stderr[-2000:]
    assert "REFUSED" in result.stdout
    assert "bytes free" in result.stdout
    assert "sharded step" not in result.stdout


def test_check_device_memory_skips_backends_that_report_nothing() -> None:
    from types import SimpleNamespace as NS

    from gkx.parallel.integrators import check_device_memory

    stats = NS(
        argument_size_in_bytes=100, output_size_in_bytes=50, temp_size_in_bytes=50
    )
    quiet = NS(memory_stats=lambda: None)
    assert check_device_memory(NS(memory_analysis=lambda: stats), [quiet]) == 100
    assert check_device_memory(NS(memory_analysis=lambda: None), [quiet], 1) is None
    reporting = NS(memory_stats=lambda: {"bytes_limit": 1000, "bytes_in_use": 900})
    with pytest.raises(MemoryError, match="100 bytes.*100 bytes free"):
        check_device_memory(NS(memory_analysis=lambda: stats), [reporting])
    assert (
        check_device_memory(NS(memory_analysis=lambda: stats), [reporting], 112) == 100
    )
    # Another process's device cannot report memory (JAX raises); it is skipped,
    # the process's own devices are still checked, and no device checks nothing.
    remote = NS(process_index=1, memory_stats=lambda: 1 / 0)
    assert check_device_memory(NS(memory_analysis=lambda: stats), [remote]) == 100
    with pytest.raises(MemoryError):
        check_device_memory(NS(memory_analysis=lambda: stats), [remote, reporting])
    assert check_device_memory(NS(memory_analysis=lambda: stats), []) == 100


def _analysis(argument: int = 100, output: int = 50, temp: int = 50):
    from types import SimpleNamespace as NS

    return NS(
        memory_analysis=lambda: NS(
            argument_size_in_bytes=argument,
            output_size_in_bytes=output,
            temp_size_in_bytes=temp,
        )
    )


@pytest.mark.parametrize(
    ("stats", "budget", "refused"),
    [
        ({"bytes_limit": 1000, "bytes_in_use": 0}, None, False),
        ({"bytes_limit": 1000}, None, False),  # no bytes_in_use: all of it is free
        ({"bytes_limit": 112, "bytes_in_use": 0}, None, False),  # 100 <= 0.9 * 112
        ({"bytes_limit": 111, "bytes_in_use": 0}, None, True),  # 100 > 0.9 * 111
        ({"bytes_limit": 100, "bytes_in_use": 0}, None, True),  # exactly the need
        ({"bytes_limit": 100, "bytes_in_use": 400}, None, True),  # over-committed
        ({"bytes_in_use": 10**12}, None, False),  # no bytes_limit: skipped
        ({}, None, False),
        (None, 111, True),  # a budget stands in for the free memory
        ({"bytes_limit": 10**9}, 111, True),  # and replaces what the device reports
    ],
)
def test_check_device_memory_boundaries(stats, budget, refused) -> None:
    from types import SimpleNamespace as NS

    from gkx.parallel.integrators import check_device_memory

    device = NS(memory_stats=lambda: stats)
    if refused:
        with pytest.raises(MemoryError, match="needs 100 bytes"):
            check_device_memory(_analysis(), [device], budget)
    else:
        assert check_device_memory(_analysis(), [device], budget) == 100


def test_check_device_memory_the_smaller_device_decides() -> None:
    from types import SimpleNamespace as NS

    from gkx.parallel.integrators import check_device_memory

    roomy = NS(memory_stats=lambda: {"bytes_limit": 10**6}, name="roomy")
    tight = NS(memory_stats=lambda: {"bytes_limit": 105}, name="tight")
    quiet = NS(memory_stats=lambda: None, name="quiet")
    assert (
        check_device_memory(_analysis(), np.array([roomy, quiet], dtype=object)) == 100
    )
    for devices in (
        [roomy, tight],
        [tight, roomy],
        np.array([[roomy], [tight]], dtype=object),
    ):
        with pytest.raises(MemoryError, match="tight.*105 bytes free"):
            check_device_memory(_analysis(), devices)
    assert check_device_memory(_analysis(), []) == 100  # no devices: nothing to refuse


def test_chain_factors_of_a_multi_process_run_placed_in_process(monkeypatch) -> None:
    """The multi-process chain placement on this shard's logical devices, in process."""
    from unit.nonlinear.test_nonlinear import (
        test_chain_solve_inverts_the_stiff_linear_operator as chain_solve,
    )

    if len(jax.devices()) < 2:
        pytest.skip("needs several devices")
    chain_solve(monkeypatch)


def _epyc(cpu: int) -> tuple[int, int, int]:
    # EPYC 7763: threads c and c + 64 share core c % 64; 8 cores share an L3.
    return ((cpu % 64) // 8, cpu % 64, cpu)


def test_cpu_shares_and_pinning_keep_cache_domains(monkeypatch) -> None:
    import multiprocessing
    from types import SimpleNamespace
    from jax._src import xla_bridge

    # No sysfs topology reads as -1: one domain.
    assert parallel_batch._cpu_sort_key(5, sysfs="/nonexistent") == (-1, -1, 5)
    shares = parallel_batch.worker_cpu_shares
    eight, two = shares(range(128), 8, key=_epyc), shares(range(128), 2, key=_epyc)
    assert all(
        sorted(s) == [*range(8 * k, 8 * k + 8), *range(64 + 8 * k, 72 + 8 * k)]
        for k, s in enumerate(eight)
    )
    assert sorted(two[0] + two[1]) == list(range(128))  # --workers 2 uses the mask
    masks: list[list[int]] = []
    mask = set(range(6, 128))  # a login-node-like mask starting mid-domain
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: mask, raising=False)
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, c: masks.append(list(c)), raising=False
    )
    monkeypatch.setattr(parallel_batch, "_cpu_sort_key", _epyc)
    monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: False)
    limit = parallel_batch.limit_cpu_threads
    assert limit(8) == list(range(8, 16))  # a full domain, not the 6-7 sliver
    assert sorted(limit(0)) == sorted(mask)
    with pytest.raises(ValueError, match=">= 0"):
        limit(-1)
    # The third of three spawned workers takes the third share of the mask, once.
    monkeypatch.setattr(parallel_batch, "_PINNED", [])
    monkeypatch.setattr(
        multiprocessing, "current_process", lambda: SimpleNamespace(_identity=(3,))
    )
    parallel_batch._pin_worker_process(3)
    parallel_batch._pin_worker_process(3)
    assert masks[-1] == shares(sorted(mask), 3, key=_epyc)[2] and len(masks) == 3
    monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: True)
    assert limit(8) is None and len(masks) == 3
    monkeypatch.delattr(xla_bridge, "backends_are_initialized")
    assert limit(8) is None  # a JAX without the probe: leave the mask alone
    # A process task travels as bytes and is unpickled after the pin.
    meta = parallel_batch.independent_worker_metadata(2, workers=2, executor="process")
    tasks = parallel_batch._independent_map_tasks(abs, (-3, 4), meta)
    assert [parallel_batch._run_indexed_independent_task(t) for t in tasks] == [
        (0, 3),
        (1, 4),
    ]
    # JAX_PLATFORMS decides before any plugin.
    for platforms, cpu in (("cpu", True), ("cuda,cpu", False)):
        monkeypatch.setattr(
            parallel_batch,
            "jax",
            SimpleNamespace(config=SimpleNamespace(jax_platforms=platforms)),
        )
        assert parallel_batch.jax_runs_on_cpu() is cpu


def test_a_process_owns_its_host_only_when_nobody_placed_it(
    monkeypatch, tmp_path
) -> None:
    """Whole mask, the whole node allocated, no Slurm binding, one rank (the largest
    count any launcher sets), no CPU quota on this cgroup or a parent, v2 or v1."""

    for name in (
        "SLURM_CPU_BIND_TYPE",
        "SLURM_NTASKS",
        "SLURM_CPUS_ON_NODE",
        "OMPI_COMM_WORLD_SIZE",
        "PMI_SIZE",
        "MV2_COMM_WORLD_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    (tmp_path / "proc/self").mkdir(parents=True)
    cgroup = tmp_path / "proc/self/cgroup"
    v2, v1 = tmp_path / "sys/fs/cgroup", tmp_path / "sys/fs/cgroup/cpu,cpuacct"
    (v2 / "slice/job").mkdir(parents=True)
    (v1 / "docker/c").mkdir(parents=True)

    def owns(cpus=range(8)) -> bool:
        return parallel_batch._owns_host(list(cpus), f"{tmp_path}/")

    cgroup.write_text("0::/slice/job\n")
    (v2 / "slice/job/cpu.max").write_text("max 100000\n")
    assert owns() and not owns(range(7))
    (v2 / "slice/cpu.max").write_text("400000 100000\n")
    assert not owns()  # a quota on the parent cgroup
    cgroup.write_text("4:cpu,cpuacct:/docker/c\n1:memory:/docker/c\n")
    (v1 / "docker/c/cpu.cfs_quota_us").write_text("-1\n")
    assert owns()
    (v1 / "docker/c/cpu.cfs_quota_us").write_text("400000\n")
    assert not owns()  # docker --cpus=4 on a cgroup v1 host
    cgroup.write_text("1:memory:/docker/c\n")
    for name, value in (
        ("SLURM_CPU_BIND_TYPE", "mask_cpu:"),
        ("SLURM_CPUS_ON_NODE", "2"),  # a non-exclusive job sees the whole mask
        ("OMPI_COMM_WORLD_SIZE", "4"),  # mpirun inside sbatch -n 1
    ):
        assert owns()
        monkeypatch.setenv("SLURM_NTASKS", "1")
        monkeypatch.setenv(name, value)
        assert not owns()
        monkeypatch.delenv(name)


def test_cpu_placement_never_stops_a_run(monkeypatch, capsys) -> None:
    """A refused affinity call keeps the mask and says so; no affinity call at all
    (macOS) makes ``--cpu-threads`` say it has no effect; more workers than CPUs
    share them."""
    import multiprocessing
    from types import SimpleNamespace
    from jax._src import xla_bridge

    def refuse(pid, cpus):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(
        os, "sched_getaffinity", lambda pid: {0, 1, 2, 3}, raising=False
    )
    monkeypatch.setattr(os, "sched_setaffinity", refuse, raising=False)
    monkeypatch.setattr(xla_bridge, "backends_are_initialized", lambda: False)
    assert parallel_batch.limit_cpu_threads(2) is None
    assert "CPU mask kept (Operation not permitted)" in capsys.readouterr().err
    pinned: list[list[int]] = []
    monkeypatch.setattr(parallel_batch, "_cpu_sort_key", lambda c: (0, c, c))
    monkeypatch.setattr(
        os, "sched_setaffinity", lambda pid, c: pinned.append(list(c)), raising=False
    )
    for slot in range(1, 9):  # --workers 8 on a 4-CPU mask
        monkeypatch.setattr(parallel_batch, "_PINNED", [])
        monkeypatch.setattr(
            multiprocessing,
            "current_process",
            lambda: SimpleNamespace(_identity=(slot,)),
        )
        parallel_batch._pin_worker_process(8)
    assert pinned == [[0], [1], [2], [3]] * 2
    monkeypatch.setattr(parallel_batch, "_affinity", lambda: None)
    assert parallel_batch.limit_cpu_threads(2) is None
    assert "--cpu-threads has no effect here" in capsys.readouterr().err


_PLACE = """
import json, os, sys
import gkx.parallel.independent as ind
full = sorted(os.sched_getaffinity(0))
kept = ind.limit_cpu_threads(int(sys.argv[1]))
print(json.dumps([sorted(kept), sorted(os.sched_getaffinity(0)), full]))
"""


@pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="Linux affinity")
def test_cpu_threads_with_real_affinity_calls() -> None:
    """Real ``sched_setaffinity`` in fresh processes: ``--cpu-threads 1`` keeps one
    CPU of the mask, 0 keeps the mask; process workers, one more than the CPUs,
    each pin inside the mask and together use all of it."""

    import json
    import subprocess

    def run(count: int) -> list:
        out = subprocess.run(
            [sys.executable, "-c", _PLACE, str(count)], capture_output=True, text=True
        )
        return json.loads(out.stdout.splitlines()[-1])

    kept, mask, full = run(1)
    assert len(kept) == 1 and mask == kept and set(kept) <= set(full)
    kept, mask, full = run(0)
    assert kept == mask == full
    # Three process workers on a two-CPU mask: each pinned inside it, all of it used.
    two = sorted(os.sched_getaffinity(0))[:2]
    code = (
        f"import os, json; os.sched_setaffinity(0, {two}); "
        "import gkx.parallel.independent as p; m = p.independent_map("
        "os.sched_getaffinity, [0] * 3, workers=3, executor='process'); "
        "print(json.dumps([sorted(x) for x in m]))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    masks = json.loads(out.stdout.splitlines()[-1])
    assert len(masks) == 3 and all(m and set(m) <= set(two) for m in masks)
    assert sorted(set().union(*map(set, masks))) == two


def test_scan_workers_are_processes_on_a_cpu() -> None:
    """Pinned or not (macOS), ``--workers 4`` on a CPU is four processes."""

    import argparse

    args = argparse.Namespace(workers=4, cpu_threads=None, parallel_executor=None)
    assert parallel_batch.scan_workers(args, split=True) == {
        "workers": 4,
        "parallel_executor": "process"
        if parallel_batch.jax_runs_on_cpu()
        else "thread",
    }


def _fake_gpus(count: int, limit_gib: float = 40.0, platform: str = "gpu"):
    stats = {"bytes_limit": int(limit_gib * 2**30)}
    return tuple(
        SimpleNamespace(
            platform=platform, id=i, device_kind="A100", memory_stats=lambda: stats
        )
        for i in range(count)
    )


def test_auto_placement_picks_the_fastest_route_that_fits(monkeypatch) -> None:
    """Serial when one device is enough, a mesh only when it repays its exchange."""

    from gkx.workflows.runtime.parallel_nonlinear import (
        NonlinearPlacementMemoryError,
        choose_auto_placement,
    )

    def route(devices, shape, itemsize=16, **plan):
        monkeypatch.setattr(jax, "local_devices", lambda *a, **k: devices)
        found, why = choose_auto_placement(
            NonlinearParallelPlan(
                axis="species_hermite",
                devices=devices,
                strict_identity=False,
                auto=True,
                **plan,
            ),
            shape,
            itemsize,
        )
        return (None if found is None else len(found.devices)), why

    small, large = (1, 4, 8, 33, 64, 48), (2, 4, 16, 33, 64, 48)
    large_one_species = (1, 4, 32, 33, 64, 48)
    assert route(_fake_gpus(1), large)[0] is None
    assert route(_fake_gpus(4, platform="cpu"), large)[0] is None
    assert route(_fake_gpus(4), large)[0] is None  # fits one device: serial is fastest
    count, why = route(_fake_gpus(4, limit_gib=1.2), large_one_species)
    assert count == 4 and "more than one" in why
    with pytest.raises(NonlinearPlacementMemoryError, match="one process per GPU"):
        route(_fake_gpus(4, limit_gib=1.2), large)
    assert route(_fake_gpus(4, limit_gib=0.01), (1, 4, 3, 33, 64, 48))[0] is None
    assert (
        route(_fake_gpus(4), small, forced=True)[0] == 4
    )  # num_devices is the override
    assert route(_fake_gpus(1), small, forced=True)[0] is None
    # complex64 state (8 B) fits where complex128 (16 B) needs a mesh
    gpus = _fake_gpus(4, limit_gib=2)
    assert route(gpus, large_one_species, itemsize=16)[0] == 4
    assert route(gpus, large, itemsize=16)[0] == 2
    assert route(gpus, large, itemsize=8)[0] is None


def test_auto_placement_handles_missing_limits_and_distributed_budgets(monkeypatch):
    from gkx.workflows.runtime import parallel_nonlinear as pn

    devices = _fake_gpus(4, limit_gib=2.0)
    monkeypatch.setattr(jax, "local_devices", lambda backend=None: devices)
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    shape = (1, 8, 32, 33, 64, 24)
    plan = pn.untuned_gpu_plan()
    assert plan is not None and plan.devices == devices and plan.implicit

    memory_stats = devices[0].memory_stats
    devices[0].memory_stats = lambda: None
    selected, reason = pn.choose_auto_placement(plan, shape)
    assert selected is None and "memory limit unavailable" in reason

    devices[0].memory_stats = memory_stats
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    assert pn.untuned_gpu_plan() is None
    selected, _ = pn.choose_auto_placement(replace(plan, implicit=False), shape)
    assert selected is not None and selected.devices == devices[:2]


def test_auto_placement_checks_each_gpu_and_the_effective_serial_budget(monkeypatch):
    from gkx.workflows.runtime import parallel_nonlinear as pn

    shape = (1, 8, 32, 33, 64, 24)  # 2.71 GiB estimate in x64
    devices = _fake_gpus(3, limit_gib=2.0)
    devices[1].memory_stats = lambda: {"bytes_limit": int(0.5 * 2**30)}
    monkeypatch.setattr(pn, "_local_default_device", lambda: devices[0])
    plan = NonlinearParallelPlan(
        "species_hermite", devices, strict_identity=False, auto=True, implicit=True
    )
    with pytest.raises(pn.NonlinearPlacementMemoryError, match="no fitting mesh"):
        pn.choose_auto_placement(replace(plan, devices=devices[:2]), shape)
    selected, _ = pn.choose_auto_placement(plan, shape)
    assert selected is not None and selected.devices == (devices[0], devices[2])

    devices[0].memory_stats = lambda: {"bytes_limit": int(40 * 2**30)}
    monkeypatch.setattr(pn, "_local_default_device", lambda: devices[2])
    selected, _ = pn.choose_auto_placement(plan, shape)
    assert selected is not None and selected.devices == (devices[0], devices[2])


def _mock_untuned_gpu_limits(monkeypatch, fractions):
    """Use the actual placement rule with controlled budgets and logical devices."""
    from gkx.workflows.runtime import parallel_nonlinear as pn

    devices = tuple(jax.devices()[: len(fractions)])
    candidate = NonlinearParallelPlan(
        "species_hermite", devices, strict_identity=False, auto=True, implicit=True
    )
    monkeypatch.setattr(pn, "untuned_gpu_plan", lambda: candidate)
    choose = pn.choose_auto_placement

    def with_gpu_budget(plan, shape, itemsize):
        need_gib = np.prod(shape) * itemsize * pn.WORKING_SET / 2**30
        fake = _fake_gpus(len(fractions))
        for device, fraction in zip(fake, fractions, strict=True):
            limit = int(need_gib * fraction * 2**30)
            device.memory_stats = lambda limit=limit: {"bytes_limit": limit}
        with monkeypatch.context() as patch:
            patch.setattr(pn, "_local_default_device", lambda: fake[0])
            selected, reason = choose(replace(plan, devices=fake), shape, itemsize)
        if selected is None:
            return None, reason
        return replace(
            plan, devices=tuple(devices[dev.id] for dev in selected.devices)
        ), reason

    monkeypatch.setattr(pn, "choose_auto_placement", with_gpu_budget)


@pytest.mark.parametrize(
    ("limits", "why"),
    [((0.8,), "only one device is visible"), ((0.8, 0.2), "no fitting mesh")],
)
def test_untuned_over_budget_raises_before_allocating_initial_state(
    monkeypatch, limits, why
):
    from gkx.workflows.runtime import parallel_nonlinear as pn

    _require_devices(len(limits))
    _mock_untuned_gpu_limits(monkeypatch, limits)
    kwargs = {**_RUN_KWARGS, "steps": 1, "Nm": 8}
    cfg = _live_cfg(ky_layout="half")
    with monkeypatch.context() as patch:
        patch.setattr(
            nonlinear_workflow,
            "_build_initial_condition",
            lambda *a, **k: pytest.fail("initial state must not be allocated"),
        )
        with pytest.raises(pn.NonlinearPlacementMemoryError, match=why) as exc:
            run_runtime_nonlinear(cfg, **kwargs, _auto_place_untuned=True)
        assert "[parallel] strategy='serial'" in str(exc.value)
    explicit_serial = cfg.replace(parallel=RuntimeParallelConfig(strategy="serial"))
    result = run_runtime_nonlinear(explicit_serial, **kwargs)
    assert result.diagnostics is not None


def test_untuned_fixed_state_placement_is_independent_of_progress(monkeypatch, capsys):
    _require_devices(2)
    _mock_untuned_gpu_limits(monkeypatch, (0.8, 0.8))
    cfg = _live_cfg(ky_layout="half")
    cfg = cfg.replace(time=replace(cfg.time, fixed_dt=True, run_to="t_max"))
    kwargs = {**_RUN_KWARGS, "dt": 0.001, "steps": 1, "Nm": 8}
    states = []
    for show_progress in (False, True):
        messages = []
        result = run_runtime_nonlinear(
            cfg,
            **kwargs,
            diagnostics=False,
            return_state=True,
            status_callback=messages.append,
            show_progress=show_progress,
            _auto_place_untuned=True,
        )
        assert any("named species-Hermite collectives" in line for line in messages)
        assert result.diagnostics is None
        assert (
            "gkx placement: species–Hermite mesh" in capsys.readouterr().out
        ) is show_progress
        states.append(result.state)
    np.testing.assert_array_equal(*states)


@pytest.mark.parametrize(
    ("requested", "fits", "active_collisions", "expect_mesh"),
    [
        (None, True, False, False),
        (None, False, False, True),
        (None, False, True, False),
        ("serial", False, False, False),
        ("mesh", True, False, True),
    ],
)
def test_nonlinear_runtime_resolves_untuned_gpu_memory_before_building_state(
    monkeypatch, capsys, requested, fits, active_collisions, expect_mesh
):
    from gkx.workflows.runtime import parallel_nonlinear as pn

    _require_devices(2)
    fraction = 2 if fits else 0.8
    _mock_untuned_gpu_limits(monkeypatch, (fraction, fraction))
    monkeypatch.setattr(pn, "_affinity", lambda: [2, 5])
    cfg = _live_cfg(ky_layout="half")
    if requested == "mesh":
        cfg = cfg.replace(
            parallel=RuntimeParallelConfig(
                strategy="shard_map",
                axis="species_hermite",
                num_devices=2,
                strict_identity=False,
            )
        )
    if active_collisions:
        cfg = cfg.replace(species=(replace(cfg.species[0], nu=0.01),))
    messages = []
    result = run_runtime_nonlinear(
        cfg,
        **{**_RUN_KWARGS, "dt": 0.001, "steps": 1, "Nm": 8},
        return_state=True,
        resolved_diagnostics=False,
        show_progress=True,
        status_callback=messages.append,
        _auto_place_untuned=requested is None,
    )

    assert np.isfinite(result.state).all()
    named = any("using named species-Hermite RHS" in line for line in messages)
    assert named is expect_mesh
    placement = capsys.readouterr().out
    assert ("species–Hermite mesh" in placement) is expect_mesh
    assert "2 CPUs in affinity" in placement and "--cpu-threads N" in placement
    assert "auto=true (optional num_devices=N)" in placement
    if requested is None and not active_collisions:
        assert "single-device budget" in placement
        assert ("fits one device" in placement) is fits
    if named and requested is None:
        assert "strict_identity=false" in " ".join(messages)


def test_auto_placement_announces_its_route_and_falls_back_to_serial(capsys) -> None:
    """``auto`` on one device runs serial and says how to override the choice."""

    case = gkx.load(
        Path(__file__).parents[3] / "examples/03_nonlinear_tokamak/case.toml"
    )
    case = case.replace(
        parallel=RuntimeParallelConfig(auto=True),
        time=replace(case.time, t_max=0.05),
    )
    quiet = gkx.solve(case, show_progress=False)
    assert np.isfinite(float(quiet.diagnostics.Wg_t[-1]))
    assert "gkx placement:" not in capsys.readouterr().out
    gkx.solve(case, show_progress=True)
    out = capsys.readouterr().out
    assert "gkx placement: serial on " in out and "num_devices" in out
    from gkx.workflows.runtime import parallel_nonlinear as pn

    pn._ROUTES_PRINTED.clear()
    serial = case.replace(parallel=RuntimeParallelConfig())
    gkx.solve(serial, show_progress=False)
    assert "gkx placement:" not in capsys.readouterr().out
    gkx.solve(serial, show_progress=True)
    assert "nonlinear runs use one device" in capsys.readouterr().out


def test_linear_route_is_printed_serial(capsys) -> None:
    """Linear runs print their route: serial on the default device."""

    from gkx.workflows.runtime import parallel_nonlinear as pn

    pn._ROUTES_PRINTED.clear()
    pn.print_serial_route("linear")
    pn.print_serial_route("linear")  # once per process
    out = capsys.readouterr().out
    assert out.count("gkx placement: serial on ") == 1 and "linear runs" in out
