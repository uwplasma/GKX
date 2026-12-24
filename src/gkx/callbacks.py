"""Host-side progress callbacks used by JAX-integrated loops."""

from __future__ import annotations

import math
import time
from typing import Any

import jax
import jax.numpy as jnp
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12


_PROGRESS_START: dict[str, float] = {}
_PROGRESS_LAST: dict[str, float] = {"wall": -math.inf, "t": 0.0, "amp": 0.0}
_PROGRESS_INTERVAL = 2.0  # seconds between printed lines; the host drops the rest
_TARGET_PROGRESS_UPDATES = 1000
_MIN_PROGRESS_STRIDE = 8  # a host callback on every step costs 50% on a GPU


def _format_duration(seconds: float) -> str:
    seconds_i = max(int(round(seconds)), 0)
    minutes, secs = divmod(seconds_i, 60)
    hours, minutes = divmod(minutes, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def progress_update_stride(
    steps: int, *, target_updates: int = _TARGET_PROGRESS_UPDATES
) -> int:
    """Return a bounded host-callback cadence for long integrations."""

    steps_i = max(int(steps), 1)
    target_i = max(int(target_updates), 1)
    return max((steps_i + target_i - 1) // target_i, _MIN_PROGRESS_STRIDE)


def should_emit_progress(
    idx: Any, steps: Any, *, target_updates: int = _TARGET_PROGRESS_UPDATES
) -> Any:
    """Return a JAX-friendly predicate for whether a progress update should fire."""

    idx_i = jnp.asarray(idx, dtype=jnp.int32)
    steps_i = jnp.maximum(jnp.asarray(steps, dtype=jnp.int32), 1)
    step_i = idx_i + 1
    target_i = jnp.asarray(max(int(target_updates), 1), dtype=jnp.int32)
    stride = jnp.maximum((steps_i + target_i - 1) // target_i, _MIN_PROGRESS_STRIDE)
    return (step_i == 1) | (step_i == steps_i) | ((step_i % stride) == 0)


def _emit_progress(
    idx: Any,
    steps: Any,
    gamma: Any,
    omega: Any,
    wphi: Any,
    wg: Any,
    sim_time: Any = None,
    sim_total: Any = None,
    metric_labels: tuple[str, str] = ("Wphi", "Wg"),
) -> None:
    idx_i = int(idx)
    steps_i = max(int(steps), 1)
    gamma_f = float(gamma)
    omega_f = float(omega)
    wphi_f = float(wphi)
    wg_f = float(wg)
    pct = 100.0 * float(idx_i + 1) / float(steps_i)
    key = f"steps={steps_i}"
    now = time.perf_counter()
    if idx_i <= 0 or key not in _PROGRESS_START:
        _PROGRESS_START[key] = now
        _PROGRESS_LAST.update(t=0.0, amp=0.0)
    start = _PROGRESS_START[key]
    if idx_i + 1 >= steps_i:
        del _PROGRESS_START[key]
    if 0.0 <= now - _PROGRESS_LAST["wall"] < _PROGRESS_INTERVAL:
        return
    elapsed = max(now - start, 0.0)
    rate = float(idx_i + 1) / elapsed if elapsed > 1.0e-12 else 0.0
    remaining_steps = max(steps_i - (idx_i + 1), 0)
    if remaining_steps == 0:
        eta = 0.0
    else:
        eta = remaining_steps / rate if rate > 1.0e-12 else float("inf")
    sim_text, t_now = "", float("nan")
    if sim_time is not None:
        t_now = float(sim_time)
        total = None if sim_total is None else float(sim_total)
        sim_text = f" t={t_now:.6g}"
        if total is not None and math.isfinite(total) and total > 0.0:
            sim_text += f"/{total:.6g}"
    rate_text = f"gamma={gamma_f:.6g} omega={omega_f:.6g}"
    if metric_labels[0].startswith("|"):  # a linear run: gamma from the amplitude
        dt_wall = t_now - _PROGRESS_LAST["t"]
        grow = (
            math.log(wphi_f / _PROGRESS_LAST["amp"]) / dt_wall
            if _PROGRESS_LAST["amp"] > 0.0 < wphi_f and dt_wall > 0.0
            else float("nan")
        )
        rate_text = f"gamma~{grow:.4g}" if math.isfinite(grow) else "gamma~--"
    _PROGRESS_LAST.update(wall=now, t=t_now, amp=wphi_f)
    print(
        f"[gkx:segment] step={idx_i + 1}/{steps_i} "
        f"progress={pct:5.1f}%{sim_text} elapsed={_format_duration(elapsed)} "
        f"eta={_format_duration(eta) if eta != float('inf') else '--:--'} "
        f"{rate_text} {metric_labels[0]}={wphi_f:.6g}"
        + (f" {metric_labels[1]}={wg_f:.6g}" if metric_labels[1] else ""),
        flush=True,
    )


def local_cpu_device() -> Any:
    """Return the host device available for callbacks and staging."""
    try:
        return next(iter(jax.local_devices(backend="cpu")), None)
    except RuntimeError:  # CPU excluded by JAX_PLATFORMS
        return None


def print_callback(
    state: Any,
    idx: Any,
    steps: Any,
    gamma: Any,
    omega: Any,
    wphi: Any,
    wg: Any,
    sim_time: Any = None,
    sim_total: Any = None,
    metric_labels: tuple[str, str] = ("Wphi", "Wg"),
) -> Any:
    """Emit a host-side progress update when JAX has a local CPU device."""
    if local_cpu_device() is None:
        return state

    def _callback(
        cb_idx: Any,
        cb_steps: Any,
        cb_gamma: Any,
        cb_omega: Any,
        cb_wphi: Any,
        cb_wg: Any,
        cb_sim_time: Any,
        cb_sim_total: Any,
    ) -> None:
        _emit_progress(
            cb_idx,
            cb_steps,
            cb_gamma,
            cb_omega,
            cb_wphi,
            cb_wg,
            cb_sim_time,
            cb_sim_total,
            metric_labels=metric_labels,
        )

    jax.debug.callback(
        _callback,
        idx,
        steps,
        gamma,
        omega,
        wphi,
        wg,
        sim_time,
        sim_total,
    )
    return state
