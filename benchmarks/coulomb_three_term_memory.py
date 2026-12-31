"""Reproducible memory, runtime, and accuracy benchmark for the three-term
finite-wavelength Coulomb field identity.

Compares four regimes for table storage, isolated-process peak memory, build
time, apply time, and accuracy:
  - ``dense``: upstream ``_finite_wavelength_species_field_matrices`` field table
  - ``three_term``: pointwise three-term anti-diagonal factors + matrix-free apply
  - ``masked_dense``: fixed 2/3-mask sharing (kept points + 1 shared masked point)
    with dense matrices
  - ``masked_three_term``: three-term identity combined with fixed 2/3-mask sharing

Trade-off note: the factorized ``apply`` path targets memory reduction for an
opt-in low-memory path rather than runtime speedup. Where the dense table fits,
factorized ``apply`` is slower than the dense baseline on CPU (typically ~4-19x
depending on grid size) and on GPU (~2.2-3.5x); no solver-level runtime speedups
are claimed.

Relative accuracy metric (``--verify-accuracy``):
    ``max(abs(out - ref)) / max(abs(ref))`` (floored at ``1e-30`` in the
    denominator to avoid division by zero).

By default only ``small_4x16`` runs and each ``(case, mode)`` pair executes in a
fresh subprocess so peak memory is never inherited across modes and the parent
process does not initialize a JAX/GPU runtime:

    JAX_ENABLE_X64=true GKX_X64=1 python benchmarks/coulomb_three_term_memory.py

Larger presets and the exact single-species float32 GPU presets from the PR
table (``gpu_8x24``, ``gpu_16x32``, ``gpu_16x32_large``) are opt-in via
``--cases`` or ``--all-cases``. Pass ``--sample-nvidia-smi`` (enabled
automatically on CUDA/GPU backends when ``nvidia-smi`` is available) to record
per-process ``nvidia-smi`` peak memory and peak increase above baseline
alongside JAX ``peak_bytes_in_use``:

    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=false GKX_X64=0 \\
        python benchmarks/coulomb_three_term_memory.py \\
        --cases gpu_8x24 gpu_16x32 --modes dense three_term \\
        --species 1 --rounds 5 --sample-nvidia-smi

    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=false GKX_X64=0 \\
        python benchmarks/coulomb_three_term_memory.py \\
        --cases gpu_16x32_large --modes three_term \\
        --species 1 --rounds 5 --max-gib 12 --sample-nvidia-smi

    # Accuracy spot-check for gpu_16x32_large without building the 32 GiB dense table:
    XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=false GKX_X64=0 \\
        python benchmarks/coulomb_three_term_memory.py \\
        --cases gpu_16x32_large --species 1 --verify-accuracy --max-gib 4

Pass ``--verify-accuracy`` to run an isolated accuracy comparison against dense.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
import gc
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX fallback
    resource = None

DEFAULT_CASES: dict[str, tuple[int, int, int, int, int]] = {
    # name: (Nx, Ny, Nz, Nl, Nm); real-FFT spectral grid has Nky = Ny // 2 + 1.
    "small_4x16": (16, 16, 16, 4, 16),
    "med_8x16": (32, 32, 16, 8, 16),
    # Exact single-species float32 GPU table presets:
    # spectral shapes (16, 16, 32), (16, 16, 4), and (64, 64, 8).
    "gpu_8x24": (16, 30, 32, 8, 24),
    "gpu_16x32": (16, 30, 4, 16, 32),
    "gpu_16x32_large": (64, 126, 8, 16, 32),
    "large_8x24": (64, 64, 32, 8, 24),
    "large_16x32": (64, 64, 32, 16, 32),
}
ALL_MODES: tuple[str, ...] = (
    "dense",
    "three_term",
    "masked_dense",
    "masked_three_term",
)


def _dense_bytes(ns: int, nl: int, nm: int, n_pts: int, itemsize: int) -> int:
    return (ns * ns) * (nl * nm) ** 2 * n_pts * itemsize


def _three_term_bytes(ns: int, nl: int, nm: int, n_pts: int, itemsize: int) -> int:
    return (ns * ns) * (3 * nm * nl * nl * n_pts + 2 * nm * nm) * itemsize


def _row_failed(row: dict[str, Any]) -> bool:
    return row.get("status") in {"error", "non_finite"} or row.get("finite") is False


def _device_stats(jax_mod: Any) -> tuple[float | None, float | None]:
    """Return ``(bytes_in_use_gib, peak_bytes_in_use_gib)`` or RSS fallback."""

    stats = [d.memory_stats() or {} for d in jax_mod.local_devices()]
    live = [s.get("bytes_in_use") for s in stats if s and "bytes_in_use" in s]
    peak = [s.get("peak_bytes_in_use") for s in stats if s and "peak_bytes_in_use" in s]
    if live and peak:
        return round(max(live) / 2**30, 4), round(max(peak) / 2**30, 4)
    if resource is None:
        return None, None
    scale = 2**30 if sys.platform == "darwin" else 2**20
    return None, round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 4)


def _query_nvidia_smi_mib(pid: int) -> float | None:
    """Query used GPU memory in MiB for ``pid`` via ``nvidia-smi``."""

    if shutil.which("nvidia-smi") is None:
        return None
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None
    total = 0.0
    found = False
    for line in proc.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            if int(parts[0]) == pid:
                total += float(parts[1])
                found = True
        except ValueError:
            continue
    return total if found else None


class _NvidiaSmiSampler:
    """Sample current-process ``nvidia-smi`` GPU memory peak in a background thread."""

    def __init__(self, enabled: bool, interval_s: float = 0.05) -> None:
        self.enabled = enabled and shutil.which("nvidia-smi") is not None
        self.interval_s = interval_s
        self.pid = os.getpid()
        self.baseline_mib: float | None = None
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll_once(self) -> float | None:
        used = _query_nvidia_smi_mib(self.pid)
        if used is not None and (self.peak_mib is None or used > self.peak_mib):
            self.peak_mib = used
        return used

    def _loop(self) -> None:
        while not self._stop.wait(self.interval_s):
            self._poll_once()

    def __enter__(self) -> _NvidiaSmiSampler:
        if self.enabled:
            self.baseline_mib = self._poll_once()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)
            self._poll_once()

    def stats_gib(self) -> tuple[float | None, float | None]:
        """Return ``(smi_peak_gib, smi_peak_increase_gib)``."""

        if self.peak_mib is None:
            return None, None
        peak_gib = round(self.peak_mib / 1024.0, 4)
        if self.baseline_mib is None:
            return peak_gib, None
        inc_gib = round(max(0.0, self.peak_mib - self.baseline_mib) / 1024.0, 4)
        return peak_gib, inc_gib


def _prepare_case(
    spec: tuple[int, int, int, int, int], ns: int, dtype: Any
) -> dict[str, Any]:
    """Build physical ``b`` on an s-alpha grid, 2/3-mask ordering, and test state."""

    import jax.numpy as jnp
    import numpy as np

    from gkx.config import GridConfig
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry import SAlphaGeometry
    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import LinearParams

    nx, ny, nz, nl, nm = spec
    if ns == 1:
        masses = np.asarray([1.0], dtype=np.float64)
        temps = np.asarray([1.0], dtype=np.float64)
        charges = np.asarray([1.0], dtype=np.float64)
    else:
        masses = np.asarray([1.0 / 3670.0, 1.0], dtype=np.float64)
        temps = np.asarray([1.0, 1.0], dtype=np.float64)
        charges = np.asarray([-1.0, 1.0], dtype=np.float64)

    ones = np.ones(ns, dtype=np.float64)
    params = LinearParams(
        mass=jnp.asarray(masses),
        temp=jnp.asarray(temps),
        density=jnp.asarray(ones),
        charge_sign=jnp.asarray(charges),
        rho=jnp.asarray(np.sqrt(masses * temps) / np.abs(charges)),
        vth=jnp.asarray(np.sqrt(2.0 * temps / masses)),
        nu=jnp.asarray(0.1 * ones),
        fprim=jnp.asarray(ones),
        tprim=jnp.asarray(ones),
    )
    grid = build_spectral_grid(
        GridConfig(Nx=nx, Ny=ny, Nz=nz, Lx=6.0, Ly=6.0, boundary="periodic")
    )
    cache = build_linear_cache(
        grid,
        SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18),
        params,
        Nl=1,
        Nm=1,
    )
    mask_2d = np.asarray(cache.dealias_mask, dtype=bool)
    if dtype == jnp.float32:
        rho2 = (masses * temps / charges**2).astype(np.float32)
        b_ion = np.asarray(cache.b[-1:], dtype=np.float32) / rho2[-1]
        b_full = jnp.asarray(b_ion * rho2.reshape(-1, 1, 1, 1), dtype=jnp.float32)
    else:
        b_full = jnp.asarray(cache.b, dtype=dtype)

    kept_flat = np.repeat(mask_2d, nz).reshape(-1)
    n_total = int(b_full[0].size)
    order = np.argsort(~kept_flat, kind="stable").astype(np.int32)
    kept = int(kept_flat.sum())
    b_flat = b_full.reshape(ns, n_total)
    rng = np.random.default_rng(42)
    return {
        "grid": [nx, ny, nz],
        "nl": nl,
        "nm": nm,
        "n_total": n_total,
        "n_masked": kept + 1,
        "kept": kept,
        "itemsize": np.dtype(dtype).itemsize,
        "masses": masses,
        "temps": temps,
        "charges": charges,
        "b_flat": b_flat,
        "b_masked": b_flat[:, order[: kept + 1]],
        "order_j": jnp.asarray(order),
        "freq": jnp.ones((ns, ns), dtype=dtype),
        "state_flat": jnp.asarray(rng.normal(size=(ns, nl * nm, n_total)), dtype=dtype),
    }


def _dense_apply(field: Any, freq: Any, state: Any) -> Any:
    """Apply dense ``(ns, ns, n, n, X)`` field table to ``(ns, n, X)`` state."""

    import jax.numpy as jnp

    weight = freq.reshape(freq.shape + (1,) * (field.ndim - 2))
    return jnp.sum(weight * field * state[None, :, None, :, :], axis=(1, 3))


def _apply_masked(
    apply_inside: Callable[[Any], Any],
    shared_matrix: Any,
    freq: Any,
    state_flat: Any,
    order: Any,
    kept: int,
) -> Any:
    """Gather kept points, apply ``apply_inside``, share ``shared_matrix``, and scatter."""

    import jax
    import jax.numpy as jnp

    inside = apply_inside(state_flat[:, :, order[: kept + 1]])
    outside = jnp.einsum(
        "ab,abpq,bqx->apx",
        freq,
        shared_matrix,
        state_flat[:, :, order[kept + 1 :]],
        precision=jax.lax.Precision.HIGHEST,
    )
    out = jnp.zeros_like(state_flat)
    return out.at[:, :, order].set(
        jnp.concatenate([inside, outside], axis=-1), unique_indices=True
    )


def _build_mode(
    mode: str, b_in: Any, ctx: dict[str, Any]
) -> tuple[Callable[..., Any], tuple[Any, ...], int, bool, float]:
    """Build one storage regime and return ``(apply_fn, args, nbytes, finite, build_s)``."""

    import jax
    import jax.numpy as jnp

    from gkx.operators.linear.collision_tables import (
        _finite_wavelength_species_field_matrices,
        _species_on_one_wavenumber,
        apply_finite_wavelength_species_field_three_term,
        finite_wavelength_coulomb_species_three_term_coefficients,
        reconstruct_finite_wavelength_field_matrix,
    )

    is_masked = mode.startswith("masked_")
    is_tt = mode.endswith("three_term")
    nl, nm = ctx["nl"], ctx["nm"]
    order_j, kept = ctx["order_j"], ctx["kept"]
    freq, state_flat = ctx["freq"], ctx["state_flat"]

    t0 = time.perf_counter()
    if is_tt:
        coeffs, scale, offset = (
            finite_wavelength_coulomb_species_three_term_coefficients(
                b_in, nl, nm, ctx["masses"], ctx["temps"], charge=ctx["charges"]
            )
        )
        jax.block_until_ready(coeffs)
        build_s = time.perf_counter() - t0
        actual_bytes = int(coeffs.nbytes + scale.nbytes + offset.nbytes)
        table_finite = bool(
            jnp.all(jnp.isfinite(coeffs))
            and jnp.all(jnp.isfinite(scale))
            and jnp.all(jnp.isfinite(offset))
        )
        if is_masked:

            def _apply_masked_tt(c: Any, s: Any, o: Any, f: Any, g: Any) -> Any:
                return _apply_masked(
                    lambda st: apply_finite_wavelength_species_field_three_term(
                        c, s, o, f, st
                    ),
                    reconstruct_finite_wavelength_field_matrix(c[..., kept], s, o),
                    f,
                    g,
                    order_j,
                    kept,
                )

            apply_fn: Callable[..., Any] = _apply_masked_tt
        else:
            apply_fn = apply_finite_wavelength_species_field_three_term
        call_args: tuple[Any, ...] = (coeffs, scale, offset, freq, state_flat)
    else:
        checked = _species_on_one_wavenumber(
            b_in, ctx["masses"], ctx["temps"], ctx["charges"]
        )
        field = _finite_wavelength_species_field_matrices(nl, nm, *checked)
        jax.block_until_ready(field)
        build_s = time.perf_counter() - t0
        actual_bytes = int(field.nbytes)
        table_finite = bool(jnp.all(jnp.isfinite(field)))
        if is_masked:

            def _apply_masked_dense(m: Any, f: Any, g: Any) -> Any:
                return _apply_masked(
                    lambda st: _dense_apply(m, f, st), m[..., kept], f, g, order_j, kept
                )

            apply_fn = _apply_masked_dense
        else:
            apply_fn = _dense_apply
        call_args = (field, freq, state_flat)

    return apply_fn, call_args, actual_bytes, table_finite, build_s


def _time_apply(
    apply_fn: Callable[..., Any], call_args: tuple[Any, ...], rounds: int
) -> tuple[float, float, float, bool]:
    """Measure cold apply time, warm median/min apply times, and output finiteness."""

    import jax
    import jax.numpy as jnp
    import numpy as np

    t0 = time.perf_counter()
    out = apply_fn(*call_args)
    jax.block_until_ready(out)
    cold_ms = 1e3 * (time.perf_counter() - t0)
    finite = bool(jnp.all(jnp.isfinite(out)))

    warm_ms: list[float] = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        out = apply_fn(*call_args)
        jax.block_until_ready(out)
        warm_ms.append(1e3 * (time.perf_counter() - t0))
        finite = finite and bool(jnp.all(jnp.isfinite(out)))

    return (
        round(cold_ms, 3),
        round(float(np.median(warm_ms)), 3),
        round(float(np.min(warm_ms)), 3),
        finite,
    )


def run_benchmark(
    name: str,
    spec: tuple[int, int, int, int, int],
    *,
    ns: int,
    modes: list[str],
    rounds: int,
    max_gib: float,
    dtype: Any,
    sample_nvidia_smi: bool = False,
) -> list[dict[str, Any]]:
    """Measure table storage, peak memory, build time, and apply time."""

    import jax
    import numpy as np

    smi_enabled = sample_nvidia_smi or jax.default_backend() == "gpu"
    ctx = _prepare_case(spec, ns, dtype)
    nl, nm, itemsize = ctx["nl"], ctx["nm"], ctx["itemsize"]
    dense_full_bytes = _dense_bytes(ns, nl, nm, ctx["n_total"], itemsize)
    masked_dense_bytes = _dense_bytes(ns, nl, nm, ctx["n_masked"], itemsize)
    rows: list[dict[str, Any]] = []

    for mode in modes:
        is_masked = mode.startswith("masked_")
        is_tt = mode.endswith("three_term")
        n_stored = ctx["n_masked"] if is_masked else ctx["n_total"]
        table_bytes = (
            _three_term_bytes(ns, nl, nm, n_stored, itemsize)
            if is_tt
            else _dense_bytes(ns, nl, nm, n_stored, itemsize)
        )
        table_gib = round(table_bytes / 2**30, 4)
        row: dict[str, Any] = {
            "kind": "performance",
            "case": name,
            "mode": mode,
            "platform": jax.default_backend(),
            "dtype": str(np.dtype(dtype)),
            "ns": ns,
            "grid": ctx["grid"],
            "nl": nl,
            "nm": nm,
            "n_total": ctx["n_total"],
            "n_stored": n_stored,
            "max_gib": max_gib,
            "rounds": rounds,
            "table_gib": table_gib,
            "ratio_vs_masked_dense": round(masked_dense_bytes / table_bytes, 3),
            "ratio_vs_full_dense": round(dense_full_bytes / table_bytes, 3),
        }
        if table_gib > max_gib:
            row["status"] = f"skipped_exceeds_budget_{max_gib}GiB"
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue

        b_in = ctx["b_masked"] if is_masked else ctx["b_flat"]
        try:
            with _NvidiaSmiSampler(smi_enabled) as smi:
                apply_fn, call_args, actual_bytes, table_finite, build_s = _build_mode(
                    mode, b_in, ctx
                )
                cold_ms, warm_median_ms, warm_min_ms, out_finite = _time_apply(
                    jax.jit(apply_fn), call_args, rounds
                )
                live_with_table_gib, peak_gib = _device_stats(jax)
            smi_peak_gib, smi_peak_increase_gib = smi.stats_gib()
            del call_args
            gc.collect()

            finite = table_finite and out_finite
            row.update(
                status="ok" if finite else "non_finite",
                actual_table_gib=round(actual_bytes / 2**30, 4),
                build_s=round(build_s, 4),
                cold_apply_ms=cold_ms,
                warm_apply_median_ms=warm_median_ms,
                warm_apply_min_ms=warm_min_ms,
                finite=finite,
                live_with_table_gib=live_with_table_gib,
                peak_gib=peak_gib,
                smi_peak_gib=smi_peak_gib,
                smi_peak_increase_gib=smi_peak_increase_gib,
            )
        except Exception as exc:
            row.update(
                status="error",
                finite=False,
                error=f"{type(exc).__name__}: {str(exc)[:320]}",
            )

        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def run_accuracy(
    name: str,
    spec: tuple[int, int, int, int, int],
    *,
    ns: int,
    max_gib: float,
    spot_check_points: int,
    dtype: Any,
) -> dict[str, Any]:
    """Run an isolated accuracy comparison (full-grid or chunked spot-check)."""

    import jax
    import numpy as np

    ctx = _prepare_case(spec, ns, dtype)
    nl, nm, itemsize = ctx["nl"], ctx["nm"], ctx["itemsize"]
    dense_full_gib = _dense_bytes(ns, nl, nm, ctx["n_total"], itemsize) / 2**30
    masked_dense_gib = _dense_bytes(ns, nl, nm, ctx["n_masked"], itemsize) / 2**30
    row: dict[str, Any] = {
        "kind": "accuracy",
        "case": name,
        "platform": jax.default_backend(),
        "dtype": str(np.dtype(dtype)),
        "ns": ns,
        "grid": ctx["grid"],
        "nl": nl,
        "nm": nm,
        "n_total": ctx["n_total"],
        "max_gib": max_gib,
        "spot_check_points": spot_check_points,
    }

    def eval_mode(mode: str, b_in: Any, state_in: Any | None = None) -> np.ndarray:
        local_ctx = ctx if state_in is None else {**ctx, "state_flat": state_in}
        apply_fn, call_args, _, table_finite, _ = _build_mode(mode, b_in, local_ctx)
        out = np.asarray(apply_fn(*call_args))
        del call_args
        gc.collect()
        if not table_finite:
            out = np.full_like(out, np.nan)
        return out

    def rel_err(got: np.ndarray, ref: np.ndarray, denom: float) -> float:
        err = float(np.max(np.abs(got - ref)) / denom)
        if not np.isfinite(err):
            raise FloatingPointError("Non-finite relative error")
        return float(f"{err:.3e}")

    try:
        outputs: list[np.ndarray] = []
        if dense_full_gib <= max_gib:
            ref_out = eval_mode("dense", ctx["b_flat"])
            tt_out = eval_mode("three_term", ctx["b_flat"])
            md_out = eval_mode("masked_dense", ctx["b_masked"])
            mtt_out = eval_mode("masked_three_term", ctx["b_masked"])
            denom = max(float(np.max(np.abs(ref_out))), 1e-30)
            outputs.extend([ref_out, tt_out, md_out, mtt_out])
            row.update(
                scope="full_grid_vs_dense",
                three_term_max_rel=rel_err(tt_out, ref_out, denom),
                masked_dense_max_rel=rel_err(md_out, ref_out, denom),
                masked_three_term_max_rel=rel_err(mtt_out, ref_out, denom),
            )
        elif masked_dense_gib <= max_gib:
            md_out = eval_mode("masked_dense", ctx["b_masked"])
            mtt_out = eval_mode("masked_three_term", ctx["b_masked"])
            denom = max(float(np.max(np.abs(md_out))), 1e-30)
            outputs.extend([md_out, mtt_out])
            row.update(
                scope="full_grid_masked_three_term_vs_masked_dense",
                masked_three_term_vs_masked_dense_max_rel=rel_err(
                    mtt_out, md_out, denom
                ),
            )
        else:
            b_ion = np.asarray(ctx["b_flat"][-1])
            pick = np.argsort(b_ion)[
                np.unique(
                    np.linspace(0, ctx["n_total"] - 1, spot_check_points, dtype=int)
                )
            ]
            b_sub, st_sub = ctx["b_flat"][:, pick], ctx["state_flat"][:, :, pick]
            ref_out = eval_mode("dense", b_sub, st_sub)
            tt_out = eval_mode("three_term", b_sub, st_sub)
            denom = max(float(np.max(np.abs(ref_out))), 1e-30)
            outputs.extend([ref_out, tt_out])
            row.update(
                scope=f"unmasked_dense_spot_check_{pick.size}_points",
                spot_check_points=int(pick.size),
                b_ion_min=float(np.min(b_ion[pick])),
                b_ion_max=float(np.max(b_ion[pick])),
                three_term_max_rel=rel_err(tt_out, ref_out, denom),
            )

        finite = all(bool(np.all(np.isfinite(arr))) for arr in outputs)
        row.update(status="ok" if finite else "non_finite", finite=finite)
    except Exception as exc:
        row.update(
            status="error",
            finite=False,
            error=f"{type(exc).__name__}: {str(exc)[:320]}",
        )

    print(json.dumps(row), flush=True)
    return row


def _run_isolated_subprocess(case: str, mode: str, args: argparse.Namespace) -> int:
    """Invoke this script in a fresh process for one ``(case, mode)`` pair."""

    cmd = [
        sys.executable,
        os.path.abspath(__file__),
        "--in-process",
        "--cases",
        case,
        "--modes",
        mode,
        "--species",
        str(args.species),
        "--rounds",
        str(args.rounds),
        "--max-gib",
        str(args.max_gib),
    ]
    if args.sample_nvidia_smi:
        cmd.append("--sample-nvidia-smi")
    return subprocess.run(cmd, check=False).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=["small_4x16"],
        choices=list(DEFAULT_CASES),
        help="Grid/moment presets to benchmark (defaults to small_4x16 only).",
    )
    parser.add_argument(
        "--all-cases",
        action="store_true",
        help="Run all configured presets in DEFAULT_CASES.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=list(ALL_MODES),
        choices=list(ALL_MODES),
        help="Storage/apply regimes to measure.",
    )
    parser.add_argument("--species", type=int, default=2, choices=[1, 2])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--max-gib",
        type=float,
        default=64.0,
        help="Skip regimes whose analytical field table exceeds this GiB budget.",
    )
    parser.add_argument(
        "--verify-accuracy",
        action="store_true",
        help="Run isolated accuracy verification instead of performance timing.",
    )
    parser.add_argument(
        "--spot-check-points",
        type=int,
        default=64,
        help="Number of spatial points for chunked dense spot-check when full dense exceeds --max-gib.",
    )
    parser.add_argument(
        "--in-process",
        action="store_true",
        help="Run modes in the current process instead of isolating each mode in a fresh subprocess.",
    )
    parser.add_argument(
        "--sample-nvidia-smi",
        action="store_true",
        help="Sample current-process GPU memory with nvidia-smi (also enabled automatically on GPU backends).",
    )
    args = parser.parse_args(argv)
    cases = list(DEFAULT_CASES) if args.all_cases else args.cases
    failed = False

    if (
        not args.verify_accuracy
        and not args.in_process
        and (len(cases) > 1 or len(args.modes) > 1)
    ):
        for case in cases:
            for mode in args.modes:
                if _run_isolated_subprocess(case, mode, args) != 0:
                    failed = True
        return 1 if failed else 0

    import jax
    import jax.numpy as jnp

    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    for case in cases:
        if args.verify_accuracy:
            row = run_accuracy(
                case,
                DEFAULT_CASES[case],
                ns=args.species,
                max_gib=args.max_gib,
                spot_check_points=args.spot_check_points,
                dtype=dtype,
            )
            failed = failed or _row_failed(row)
        else:
            rows = run_benchmark(
                case,
                DEFAULT_CASES[case],
                ns=args.species,
                modes=args.modes,
                rounds=args.rounds,
                max_gib=args.max_gib,
                dtype=dtype,
                sample_nvidia_smi=args.sample_nvidia_smi,
            )
            failed = failed or any(_row_failed(row) for row in rows)

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
