"""``gkx doctor``: the environment report to paste into a support request.

It reads and reports; it installs, configures and writes nothing. The layout
follows ``vmex --doctor``: a header, the interpreter and machine, the packages,
the JAX devices, the environment, what ``[parallel] auto`` chooses here, a
seconds-long self-test on every device, then warnings or a status line. The
home directory, user name and host name never appear in it. The exit status
is 1 only when JAX cannot run the self-test.
"""

from __future__ import annotations

from importlib import metadata
import getpass
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from typing import Any

from gkx._version import __version__

_PACKAGES = (
    "gkx", "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin",
    "nvidia-nccl-cu12", "nvidia-nccl-cu13", "numpy", "scipy", "solvax",
    "equinox", "netCDF4", "booz_xform_jax", "matplotlib",
)  # fmt: skip
_ENV = re.compile(
    r"(XLA_|JAX_|GKX_|NCCL_|CUDA_VISIBLE_DEVICES$|"
    r"(OMP|MKL|OPENBLAS)_NUM_THREADS$|VECLIB_MAXIMUM_THREADS$)"
)
_SLURM = (
    "SLURM_JOB_NUM_NODES", "SLURM_NTASKS", "SLURM_STEP_NUM_TASKS",
    "SLURM_NTASKS_PER_NODE", "SLURM_PROCID", "SLURM_LOCALID",
    "SLURM_GPUS_PER_NODE", "SLURM_GPUS_PER_TASK", "SLURM_CPUS_PER_TASK",
)  # fmt: skip


def _version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"


def _install_kind() -> str:
    try:
        url = metadata.distribution("gkx").read_text("direct_url.json") or "{}"
    except metadata.PackageNotFoundError:
        return "source tree on PYTHONPATH"
    if json.loads(url).get("dir_info", {}).get("editable"):
        return "editable install"
    return "wheel"


def _cpu() -> tuple[str, str]:
    """Return the CPU model and the logical/physical/usable core counts."""

    model, physical = platform.processor() or platform.machine(), None
    if sys.platform == "darwin":

        def ask(key: str) -> str:
            out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
            return out.stdout.strip()

        model, physical = (
            ask("machdep.cpu.brand_string") or model,
            ask("hw.physicalcpu"),
        )
    elif Path("/proc/cpuinfo").exists():
        info = Path("/proc/cpuinfo").read_text()
        found = re.search(r"model name\s*:\s*(.+)", info)
        model = found[1].strip() if found else model
        cores = {
            tuple(re.findall(r"(?:physical|core) id\s*:\s*(\d+)", block))
            for block in info.split("\n\n")
            if "core id" in block
        }
        physical = str(len(cores)) if cores else None
    usable = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    quota = Path("/sys/fs/cgroup/cpu.max")
    if quota.exists() and not quota.read_text().startswith("max"):
        limit, period = quota.read_text().split()[:2]
        usable = min(usable or 10**6, max(1, int(limit) // int(period)))
    return model, (
        f"{os.cpu_count()} logical, {physical or '?'} physical, "
        f"{usable or os.cpu_count()} usable by this process"
    )


def _memory() -> str:
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    found = None
    if Path("/proc/meminfo").exists():
        found = re.search(r"MemAvailable:\s*(\d+)", Path("/proc/meminfo").read_text())
    free = f", {int(found[1]) / 2**20:.1f} GiB available" if found else ""
    return f"{total / 2**30:.1f} GiB total{free}"


def _cache_line() -> str:
    from gkx.compilation_cache import compilation_cache_enabled

    import jax

    directory = getattr(jax.config, "jax_compilation_cache_dir")
    if not compilation_cache_enabled() or not directory:
        return "off (GKX_JAX_CACHE=0 or a JAX setting)"
    path = Path(directory)
    files = [p for p in path.rglob("*") if p.is_file()] if path.exists() else []
    size = sum(p.stat().st_size for p in files) / 2**20
    writable = os.access(path if path.exists() else path.parent, os.W_OK)
    return (
        f"{directory}, {len(files)} entries, {size:.0f} MiB, "
        f"{'writable' if writable else 'NOT writable'}"
    )


def _nccl_plugin() -> str:
    """Name the NCCL network plugin a multi-node GPU run would load, if any."""

    named = os.environ.get("NCCL_NET_PLUGIN")
    paths = os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep)
    found = [p for d in paths if d for p in Path(d).glob("libnccl-net*.so*")]
    if found:
        return f"found ({found[0].name})"
    return f"named by NCCL_NET_PLUGIN={named}" if named else "not found"


def _auto_choice(deck: str | None, jax: Any) -> list[str]:
    """Report what an unset ``[parallel] auto`` does with ``deck`` here."""

    from gkx.workflows.runtime.parallel_nonlinear import default_nonlinear_plan

    gpus = [d for d in jax.local_devices() if d.platform != "cpu"]
    lines = [f"{len(gpus)} GPU(s) in this process, {jax.process_count()} process(es)"]
    if deck is None:
        return lines + ["pass a deck (gkx doctor case.toml) to see the choice for it"]
    from gkx.workflows.runtime.startup import _resolve_runtime_hl_dims
    from gkx.workflows.runtime.toml import load

    cfg = load(deck)
    cfg, nl, nm = _resolve_runtime_hl_dims(cfg, Nl=None, Nm=None, nonlinear=True)
    ns = sum(1 for sp in cfg.species if sp.kinetic)
    ctx = SimpleNamespace(
        G0=SimpleNamespace(shape=(ns, nl, nm, 1, 1, 1)),
        terms=SimpleNamespace(collisions=float(cfg.physics.collisions)),
        params=SimpleNamespace(nu=[sp.nu for sp in cfg.species]),
    )
    policy = SimpleNamespace(
        fixed_mode_on=False, source_on=cfg.expert.source != "default"
    )
    said: list[str] = []
    plan = default_nonlinear_plan(
        cfg, ctx, policy, method=None, status=said.append, devices=gpus
    )
    lines.append(f"deck: Ns = {ns}, Nl = {nl}, Nm = {nm}, method = {cfg.time.method}")
    if said:
        return lines + said
    reason = "auto is set in the deck or GKX_PARALLEL_AUTO"
    if getattr(cfg.parallel, "auto", None) is None:
        reason = "fewer than two GPUs in this process or several processes"
    return lines + [f"{'mesh' if plan else 'one device'} ({reason})"]


def _self_test(device: Any, jax: Any) -> str:
    """Solve a 3 x 3 system and differentiate it on ``device``; check both."""

    import numpy as np

    a = np.array([[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]])
    started = perf_counter()
    with jax.default_device(device):
        f = jax.jit(jax.value_and_grad(lambda b: jax.numpy.linalg.solve(a, b).sum()))
        value, grad = jax.block_until_ready(f(jax.numpy.ones(3)))
    expected = np.linalg.solve(a, np.ones(3)).sum(), np.linalg.solve(a.T, np.ones(3))
    if abs(float(value) - expected[0]) > 1e-5 or not np.allclose(
        grad, expected[1], 1e-5
    ):
        raise RuntimeError(f"wrong result {float(value)} on {device}")
    return f"solve and gradient on {device}: passed ({perf_counter() - started:.2f} s)"


def collect(deck: str | None = None) -> tuple[list[str], list[str], bool]:
    """Return the report lines, the warnings and whether the self-test passed."""

    warnings: list[str] = []
    model, cores = _cpu()
    lines = [
        "gkx installation doctor",
        "----------------------------",
        f"GKX:         {__version__} ({_install_kind()})",
        f"Python:      {platform.python_version()} ({platform.python_implementation()})",
        f"Platform:    {platform.system()} {platform.release()} {platform.machine()}",
        f"CPU:         {model}; {cores}",
        f"Memory:      {_memory()}",
        f"Virtualenv:  {'yes' if sys.prefix != sys.base_prefix else 'no'}",
        "",
        "Packages:",
        *(f"  {name:<18}{_version(name)}" for name in _PACKAGES),
        "",
    ]
    try:
        import jax

        import gkx  # noqa: F401 - installs the compilation cache as a run does
    except Exception as exc:  # the finding itself
        return lines + [f"JAX: import failed: {exc}"], [str(exc)], False
    lines += [
        f"JAX backend: {jax.default_backend()}, x64 {'on' if jax.config.read('jax_enable_x64') else 'off'}",
        "JAX devices:",
    ]
    for device in jax.devices():
        stats = (
            (device.memory_stats() or {})
            if device.process_index == jax.process_index()
            else {}
        )
        memory = (
            f", {stats['bytes_limit'] / 2**30:.1f} GiB limit, "
            f"{stats.get('bytes_in_use', 0) / 2**30:.2f} GiB in use"
            if "bytes_limit" in stats
            else ""
        )
        lines.append(f"  - {device} ({device.device_kind}{memory})")
    lines += ["", "Environment:"]
    lines += [f"  {k}={v}" for k, v in sorted(os.environ.items()) if _ENV.match(k)] or [
        "  (none of XLA_*, JAX_*, GKX_*, NCCL_*, CUDA_VISIBLE_DEVICES, *_NUM_THREADS)"
    ]
    slurm = [f"{k[6:].lower()}={os.environ[k]}" for k in _SLURM if k in os.environ]
    lines += [
        f"Slurm:       {', '.join(slurm) if slurm else 'not in a Slurm job'}",
        f"jax.distributed: {'initialized' if jax.process_count() > 1 else 'not initialized'}"
        " (GKX does not start it; a multi-process run initializes it before the solve)",
        f"NCCL network plugin: {_nccl_plugin()}",
        f"Compile cache: {_cache_line()}",
        "",
        "Parallel auto:",
        *(f"  {line}" for line in _auto_choice(deck, jax)),
        "",
        "Self-test:",
    ]
    passed = True
    for device in [
        jax.devices("cpu")[0],
        *(d for d in jax.local_devices() if d.platform != "cpu"),
    ]:
        try:
            lines.append(f"  {_self_test(device, jax)}")
        except Exception as exc:  # the finding itself
            passed = False
            lines.append(f"  {device}: FAILED: {exc}")
            warnings.append(f"the self-test failed on {device}")

    backend, version = (
        jax.default_backend(),
        tuple(int(x) for x in re.findall(r"\d+", jax.__version__)[:3]),
    )
    platforms = os.environ.get("JAX_PLATFORMS", "")
    if (
        backend == "cpu"
        and not (platforms and not re.search("cuda|gpu", platforms))
        and (shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists())
    ):
        plugin = any(
            _version(f"jax-cuda{v}-plugin") != "not installed" for v in (12, 13)
        )
        warnings.append(
            "an NVIDIA GPU is present but JAX runs on the CPU: "
            + (
                "the CUDA plugin is installed, so check the driver and CUDA_VISIBLE_DEVICES"
                if plugin
                else 'install the CUDA JAX wheel (pip install "jax[cuda12]" or "jax[cuda13]")'
            )
        )
    if (0, 5) <= version < (0, 8, 2) and backend == "cpu":
        warnings.append(
            f"JAX {jax.__version__} constant-folds some gathers to wrong values on "
            "CPU (jax-ml/jax#33479, fixed in 0.8.2); use JAX 0.8.2 or newer where the Python version allows"
        )
    if (
        backend != "cpu"
        and os.environ.get("XLA_PYTHON_CLIENT_PREALLOCATE", "") != "false"
    ):
        warnings.append(
            "JAX preallocates 75% of each GPU; set XLA_PYTHON_CLIENT_PREALLOCATE=false "
            "to share a GPU or read true peak memory"
        )
    per_node = re.findall(r"\d+", os.environ.get("SLURM_GPUS_PER_NODE", ""))
    hidden = len(jax.local_devices()) == 1 and backend != "cpu"
    if "SLURM_STEP_NUM_TASKS" in os.environ and (
        os.environ.get("SLURM_GPUS_PER_TASK") == "1"
        or (hidden and per_node and int(per_node[-1]) > 1)
    ):
        warnings.append(
            "this task sees one of the node's GPUs (srun --gpus-per-task=1 or a GPU bind); "
            "use --gpus-per-node=N --gpu-bind=none for collective GPU runs"
        )
    threads = [
        int(v)
        for k, v in os.environ.items()
        if k.endswith("_NUM_THREADS") and v.isdigit()
    ]
    if threads and max(threads) > (os.cpu_count() or 1):
        warnings.append(f"{max(threads)} threads requested on {os.cpu_count()} cores")
    if "NOT writable" in "\n".join(lines):
        warnings.append("the compile cache is not writable; every run recompiles")
    return lines, warnings, passed


def _anonymize(text: str) -> str:
    """Replace the home directory, user name and host name."""

    for value, label in (
        (str(Path.home()), "~"),
        (platform.node(), "<host>"),
        (getpass.getuser(), "<user>"),
    ):
        if len(value) > 1:
            text = text.replace(value, label)
    return text


def main(deck: str | None = None) -> int:
    """Print the report; return 1 only when the self-test cannot pass."""

    lines, warnings, passed = collect(deck)
    lines.append("")
    if warnings:
        lines += ["Warnings:", *(f"  - {w}" for w in warnings)]
    else:
        lines.append("Status: no obvious problems detected.")
    print(_anonymize("\n".join(lines)))
    return 0 if passed else 1
