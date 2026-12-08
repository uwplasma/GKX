from __future__ import annotations

import ctypes
import gc
import os
import sys
from pathlib import Path

import pytest

# Test processes and the CLI subprocesses they start count as Slurm-bound, so
# ``gkx scan`` never spreads them over pinned workers on a many-domain runner.
os.environ.setdefault("SLURM_CPU_BIND_TYPE", "mask_cpu:")

# Tests compile in-process; a shared on-disk cache would only add cross-run state.
os.environ.setdefault("GKX_JAX_CACHE", "0")

TESTS_ROOT = Path(__file__).resolve().parent
ROOT = TESTS_ROOT.parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TESTS_ROOT) not in sys.path:
    sys.path.insert(0, str(TESTS_ROOT))

try:  # Python 3.11+
    import tomllib  # noqa: F401
except ModuleNotFoundError:  # Python 3.10: the tests import it by its stdlib name
    import tomli

    sys.modules["tomllib"] = tomli

import jax
import jax.experimental

if not hasattr(jax, "enable_x64"):  # jax < 0.7 spells it jax.experimental.enable_x64
    jax.enable_x64 = jax.experimental.enable_x64

#: The XLA:CPU FFT is only handed to a thread pool when this flag is true, and
#: the pool's reduction order is not reproducible run to run.
DETERMINISTIC_CPU_FFT_FLAG = "--xla_cpu_multi_thread_eigen=false"


def _pin_deterministic_cpu_fft() -> None:
    """Make the CPU FFT reproducible before any JAX backend is created.

    Several tests here assert *bitwise* equality rather than a tolerance --
    ``test_prepared_and_runtime_nonlinear_routes_are_bitwise_identical`` and
    the restart round trip among them -- and the research gates that compare a
    branch against ``main`` assert it across dozens of arrays.  Under the
    multithreaded XLA:CPU FFT thunk that is not a property the code controls:
    #248 measured two runs of *unmodified* ``main``, minutes apart, differing
    by 1.4e-10 on the float32 nonlinear RHS with no code change between them,
    and every such pair came back bitwise with this flag set.  Pinning it here
    keeps those gates measuring the code instead of the thread pool.

    The flag is only added when the caller has not already spoken about it, so
    an explicit ``XLA_FLAGS`` still wins.  ``conftest.py`` is imported before
    any test module, and JAX creates its CPU client lazily on first use, so the
    variable is in place before the flag is read.
    """

    flags = os.environ.get("XLA_FLAGS", "")
    if "xla_cpu_multi_thread_eigen" in flags:
        return
    os.environ["XLA_FLAGS"] = f"{flags} {DETERMINISTIC_CPU_FFT_FLAG}".strip()


_pin_deterministic_cpu_fft()


def _precision_environment() -> tuple[bool, list[str]]:
    """Return whether float64 is in force, and which switches are missing."""

    import os

    checks = (
        (
            "JAX_ENABLE_X64=true",
            os.environ.get("JAX_ENABLE_X64", "").strip().lower() in {"1", "true"},
        ),
        ("GKX_X64=1", os.environ.get("GKX_X64", "").strip() == "1"),
    )
    missing = [name for name, enabled in checks if not enabled]
    return not missing, missing


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--node-chunk",
        default=None,
        metavar="FILE:I/N",
        help="Keep only the I-th of N contiguous chunks of FILE's selected tests.",
    )


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items) -> None:
    """Split one test file into contiguous chunks for the CI shards.

    Runs after marker deselection, so the chunks partition exactly the selected
    tests of FILE: every test lands in one chunk, and a new test lands in one
    without anyone listing it. Tests of other files are left alone.
    """

    spec = config.getoption("--node-chunk")
    if not spec:
        return
    target, _, part = spec.rpartition(":")
    index, count = (int(value) for value in part.split("/"))
    if not 1 <= index <= count:
        raise pytest.UsageError(f"--node-chunk {spec}: need 1 <= I <= N")
    owned = [item for item in items if item.nodeid.split("::")[0] == target]
    base, extra = divmod(len(owned), count)
    start = (index - 1) * base + min(index - 1, extra)
    stop = start + base + (1 if index <= extra else 0)
    dropped = {id(item) for item in owned[:start] + owned[stop:]}
    if dropped:
        config.hook.pytest_deselected(
            items=[item for item in items if id(item) in dropped]
        )
        items[:] = [item for item in items if id(item) not in dropped]


#: Resident size above which a test process drops JAX's compiled programs.
#: A pytest-xdist worker otherwise keeps every program it compiled; cleared at
#: this size, three workers stay under 10 GB on a 16 GB runner.
WORKER_RESIDENT_LIMIT = 3 * 2**30


_CLEARED_AT = [0]  # resident size just after this process last cleared


def _resident() -> int | None:
    try:
        with open("/proc/self/statm", encoding="ascii") as statm:
            return int(statm.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return None


def pytest_runtest_logfinish(nodeid, location) -> None:
    """Clear JAX's caches once this process holds more than the limit.

    Runs after pytest has released the finished test's fixture values, which
    every ``pytest_runtest_teardown`` implementation still sees. Reads
    ``/proc/self/statm``, so it acts on Linux only (CI); elsewhere it is a
    no-op. ``malloc_trim`` returns the freed heap to the system. When a clear
    cannot bring the process under the limit (live arrays, fragmentation), the
    next clear waits for another 1 GB of growth instead of following every test
    (+38% suite time measured); that floor drops again once the process shrinks
    below it. Tests compile again what they need, from the persistent cache
    when one is configured.
    """

    resident = _resident()
    if resident is None:
        return
    _CLEARED_AT[0] = min(_CLEARED_AT[0], resident)
    if resident <= max(WORKER_RESIDENT_LIMIT, _CLEARED_AT[0] + 2**30):
        return
    jax.clear_caches()
    gc.collect()
    getattr(ctypes.CDLL(None), "malloc_trim", lambda pad: 0)(0)
    _CLEARED_AT[0] = _resident() or 0


def pytest_report_header(config) -> str:
    """Record which precision the suite ran at, for anyone reading the log."""

    enabled, missing = _precision_environment()
    if enabled:
        return "gkx precision: float64 (JAX_ENABLE_X64=true GKX_X64=1), as CI runs"
    return "gkx precision: DEFAULT (float32) -- missing " + " ".join(missing)


def _share_blas_threads(config) -> None:
    """Give each xdist worker its share of the CPUs for OpenBLAS.

    OpenBLAS sizes its pool from the CPUs the process may use and its threads
    spin between calls, so N workers ran N full pools on the same CPUs: the
    dense eigvals of the mirror tests took 2.7x longer at ``-n 2`` on four
    pinned Linux cores. Workers inherit this environment when xdist starts
    them, before their numpy loads; an explicit setting wins.
    """

    workers = getattr(config.option, "numprocesses", None)
    if not isinstance(workers, int) or workers < 2:
        return
    getaff = getattr(os, "sched_getaffinity", None)
    cpus = len(getaff(0)) if getaff else (os.cpu_count() or 1)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", str(max(1, cpus // workers)))


def pytest_configure(config) -> None:
    """Warn, unmissably, when the suite is about to run at the wrong precision.

    Parts of this suite assert float64-scale tolerances: Krylov preconditioner
    conditioning, the electromagnetic zonal solve. When this banner was added
    (#217), 17 tests failed at default precision on the format rather than on
    the physics, and they read as broken solvers to anyone who does not already
    know that. The nonlinear window AD/FD matrix was among them; it now checks
    its float32 adjoint against a float64 reference instead.

    This cannot go through ``pytest_report_header`` or a warning alone, because
    the pytest ``addopts`` pass ``-q --disable-warnings`` and a plain ``pytest`` run --
    exactly the one a newcomer types -- suppresses both. So it is written
    straight to stderr, and only when something is missing: a correctly
    configured run stays silent. Nothing is skipped or loosened.
    """

    _share_blas_threads(config)
    enabled, missing = _precision_environment()
    if enabled:
        return
    sys.stderr.write(
        "\n"
        "  gkx: running at DEFAULT (float32) precision -- missing "
        + " ".join(missing)
        + "\n"
        "  Tests asserting float64-scale tolerances (Krylov conditioning, the\n"
        "  EM zonal solve) will fail on precision, not on physics. CI runs:\n"
        "      MPLBACKEND=Agg JAX_ENABLE_X64=true GKX_X64=1 pytest\n"
        "\n"
    )


@pytest.fixture(autouse=True)
def _x64_unchanged():
    """Fail a test that leaves ``jax_enable_x64`` changed (an unguarded vmex or
    booz_xform_jax import does), and restore it so later tests keep theirs."""

    before = bool(jax.config.read("jax_enable_x64"))
    yield
    after = bool(jax.config.read("jax_enable_x64"))
    if after != before:
        jax.config.update("jax_enable_x64", before)
        pytest.fail(f"jax_enable_x64 changed {before} -> {after} during the test")
