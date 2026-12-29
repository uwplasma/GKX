"""Runtime artifact writers, display, restart, and checkpoint handoff policies."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import jax
import numpy as np

from gkx.artifacts.io import (
    _condense_diagnostics_for_netcdf_output,
    _is_netcdf_output_target,
    _netcdf_bundle_base,
    _nonlinear_summary,
    _require_netcdf4,
    _resolve_restart_path,
    _write_json,
    load_nonlinear_netcdf_diagnostics,
    run_provenance,
    validate_finite_runtime_result,
    write_provenance_attributes,
    write_quasilinear_artifacts as write_quasilinear_artifacts,
    write_runtime_linear_artifacts as write_runtime_linear_artifacts,
    write_runtime_linear_scan_artifacts as write_runtime_linear_scan_artifacts,
    write_runtime_nonlinear_table_artifacts,
)
from gkx.artifacts.nonlinear_netcdf import _write_nonlinear_netcdf_outputs
from gkx.diagnostics import SimulationDiagnostics
from gkx.workflows.nonlinear import run_runtime_nonlinear
from gkx.workflows.runtime.diagnostic_arrays import concat_runtime_diagnostics
from gkx.workflows.runtime.results import RuntimeNonlinearResult


COMMAND_LINEAR_ARTIFACT_DISPLAY_KEYS = (
    "summary",
    "timeseries",
    "eigenfunction",
    "state",
    "quasilinear_summary",
    "quasilinear_species",
)
COMMAND_SCAN_ARTIFACT_DISPLAY_KEYS = ("summary", "scan", "quasilinear_spectrum")
COMMAND_QUASILINEAR_ARTIFACT_DISPLAY_KEYS = (
    "quasilinear_summary",
    "quasilinear_species",
)
COMMAND_NONLINEAR_ARTIFACT_DISPLAY_KEYS = (
    "summary",
    "diagnostics",
    "state",
    "out",
    "big",
    "restart",
)


def print_saved_paths(paths: Mapping[str, str], keys: Sequence[str]) -> None:
    """Print saved artifact paths in command-defined display order."""

    for key in keys:
        if key in paths:
            print(f"saved {paths[key]}")


def write_command_outputs(
    out_path: str | Path | None,
    payload: Any | None,
    *,
    writer: Callable[[str | Path, Any], dict[str, str]],
    display_keys: Sequence[str],
) -> dict[str, str]:
    """Write command artifacts when both destination and payload exist."""

    if out_path is None or payload is None:
        return {}
    if jax.process_index() != 0:  # one rank writes
        return {}
    paths = writer(out_path, payload)
    print_saved_paths(paths, display_keys)
    return paths


def write_linear_runtime_command_outputs(
    *,
    linear_out_path: str | Path | None,
    quasilinear_out_path: str | Path | None,
    result: Any,
    linear_writer: Callable[[str | Path, Any], dict[str, str]],
    quasilinear_writer: Callable[[str | Path, Any], dict[str, str]],
) -> dict[str, dict[str, str]]:
    """Write all optional artifacts produced by one linear runtime command."""

    linear_paths = write_command_outputs(
        linear_out_path,
        result,
        writer=linear_writer,
        display_keys=COMMAND_LINEAR_ARTIFACT_DISPLAY_KEYS,
    )
    ql_paths = write_command_outputs(
        quasilinear_out_path,
        getattr(result, "quasilinear", None),
        writer=quasilinear_writer,
        display_keys=COMMAND_QUASILINEAR_ARTIFACT_DISPLAY_KEYS,
    )
    return {"linear": linear_paths, "quasilinear": ql_paths}


def write_scan_runtime_command_outputs(
    out_path: str | Path | None,
    scan: Any,
    *,
    writer: Callable[[str | Path, Any], dict[str, str]],
) -> dict[str, str]:
    """Write optional artifacts produced by one linear-scan runtime command."""

    return write_command_outputs(
        out_path,
        scan,
        writer=writer,
        display_keys=COMMAND_SCAN_ARTIFACT_DISPLAY_KEYS,
    )


def print_linear_run_header(
    *,
    label: str,
    config_path: str,
    ky: float,
    Nl: int,
    Nm: int,
    solver: str,
    method: str,
    dt: float,
    steps: int,
    grid_shape: tuple[int, int, int],
    show_progress: bool,
    extra: str | None = None,
) -> None:
    """Print the standard executable header for linear initial-value runs."""

    print(f"starting {label}")
    print(
        f"config={config_path} ky={ky:.4f} Nl={Nl} Nm={Nm} "
        f"solver={solver} method={method} dt={dt:.6g} steps={steps}"
    )
    print(
        f"grid=Nx{grid_shape[0]} Ny{grid_shape[1]} Nz{grid_shape[2]} "
        f"progress={'on' if show_progress else 'off'}"
    )
    if extra is not None:
        print(extra)


def print_nonlinear_run_header(
    *,
    config_path: str,
    runtime_config: Any,
    ky: float,
    Nl: int,
    Nm: int,
    method: str,
    dt: float,
    steps: int | None,
    grid_shape: tuple[int, int, int],
    diagnostics: bool,
    show_progress: bool,
) -> None:
    """Print the standard executable header for nonlinear initial-value runs."""

    print("starting runtime nonlinear run")
    print(
        f"config={config_path} ky={ky:.4f} Nl={Nl} Nm={Nm} "
        f"method={method} dt={dt:.6g} "
        f"steps={'auto' if steps is None else steps}"
    )
    print(
        f"grid=Nx{grid_shape[0]} Ny{grid_shape[1]} Nz{grid_shape[2]} "
        f"diagnostics={'on' if diagnostics else 'off'} "
        f"progress={'on' if show_progress else 'off'}"
    )
    kinetic = (
        ",".join(
            f"{s.name}(a/L_T={s.tprim:g},a/L_n={s.fprim:g})"
            for s in runtime_config.species
            if s.kinetic
        )
        or "none"
    )
    adiabatic = (
        "electrons"
        if runtime_config.physics.adiabatic_electrons
        else "ions"
        if runtime_config.physics.adiabatic_ions
        else "none"
    )
    model = (
        "electromagnetic" if runtime_config.physics.electromagnetic else "electrostatic"
    )
    print(f"physics={model} kinetic={kinetic} adiabatic={adiabatic}")
    print("profiles: a/L_T=-a d(ln T)/dr; a/L_n=-a d(ln n)/dr")
    print(
        "signals: gamma=d ln|phi_k|/dt; omega=-d arg(phi_k)/dt (selected-mode diagnostics); Wphi=electrostatic field energy; Wg=distribution free energy; Q=radial heat flux/Q_gB (saturation uses Q/Wphi/Wg)"
    )


def print_nonlinear_run_summary(result: Any) -> bool:
    """Print final nonlinear diagnostics and return whether diagnostics exist."""

    diag = result.diagnostics
    if diag is None:
        print("nonlinear run completed")
        return False
    t_values = np.asarray(diag.t)
    t_last = float(t_values[-1]) if t_values.size else 0.0
    print(
        "nonlinear: "
        f"t={t_last:.6g} "
        f"ky_sel={result.ky_selected:.6g} "
        f"kx_sel={result.kx_selected:.6g} "
        f"dt_mean={float(diag.dt_mean):.6g} "
        f"Wg={float(diag.Wg_t[-1]):.6g} "
        f"Wphi={float(diag.Wphi_t[-1]):.6g} "
        f"Wapar={float(diag.Wapar_t[-1]):.6g}"
    )
    saturation = getattr(result, "saturation", None)
    if saturation is not None:
        print(_format_saturation_summary(saturation))
    return True


def _format_saturation_summary(saturation: Mapping[str, Any]) -> str:
    """Format the measured saturation window for the executable summary."""

    status = saturation.get("status", "unknown")
    if saturation.get("mean") is None:
        return f"saturation: {status} (no measurable window)"
    label = "stopped at saturation" if saturation.get("saturated") else status
    sem, rel_sem = saturation["sem"], saturation["rel_sem"]
    return (
        f"saturation: {label} "
        f"window=[{saturation['window_tmin']:.6g},{saturation['window_tmax']:.6g}] "
        f"heat_flux={saturation['mean']:.6g}+/-{'n/a' if sem is None else format(sem, '.6g')} "
        f"rel_sem={'n/a' if rel_sem is None else format(rel_sem, '.6g')} "
        f"tau_ac={saturation['tau_ac']:.6g}"
    )


def print_nonlinear_command_outputs(paths: Mapping[str, str], *, enabled: bool) -> None:
    """Print nonlinear artifact paths after diagnostics confirm a saved run."""

    if enabled:
        print_saved_paths(paths, COMMAND_NONLINEAR_ARTIFACT_DISPLAY_KEYS)


@dataclass(frozen=True)
class NonlinearArtifactPolicy:
    """Resolved nonlinear artifact/restart policy for a single handoff."""

    out_path: Path | None
    netcdf_output_target: bool
    diagnostics_on: bool
    restart_from: Path | None
    restart_to: Path | None
    resume_requested: bool
    remaining_steps: int | None
    checkpoint_steps: int | None


@dataclass(frozen=True)
class _NonlinearArtifactRunOptions:
    """Nonlinear runtime options forwarded unchanged to each checkpoint chunk."""

    ky_target: float
    kx_target: float | None
    Nl: int | None
    Nm: int | None
    dt: float | None
    method: str | None
    sample_stride: int | None
    diagnostics_stride: int | None
    laguerre_mode: str | None
    diagnostics: bool | None
    show_progress: bool
    status_callback: Any
    auto_place_untuned: bool


def resolve_nonlinear_artifact_policy(
    cfg: Any,
    *,
    out: str | Path | None,
    diagnostics: bool | None,
    steps: int | None,
    dt: float | None,
) -> NonlinearArtifactPolicy:
    """Resolve nonlinear output, restart, and checkpoint policy."""

    out_path = None if out is None else Path(out)
    netcdf_output_target = out_path is not None and _is_netcdf_output_target(out_path)
    diagnostics_on = bool(cfg.time.diagnostics if diagnostics is None else diagnostics)
    restart_from = None
    restart_to = None
    if netcdf_output_target:
        assert out_path is not None
        _require_netcdf4()  # before the run, not when it ends
        restart_from = _resolve_restart_path(out_path, cfg, for_write=False)
        restart_to = _resolve_restart_path(out_path, cfg, for_write=True)
    resume_requested = (
        bool(getattr(cfg.output, "restart", False)) or cfg.init.init_file is not None
    )
    if steps is not None:
        remaining_steps: int | None = int(steps)
    elif bool(cfg.time.fixed_dt):
        remaining_steps = int(
            round(float(cfg.time.t_max) / float(cfg.time.dt if dt is None else dt))
        )
    else:
        remaining_steps = None

    checkpoint_steps: int | None = None
    if (
        netcdf_output_target
        and remaining_steps is not None
        and bool(getattr(cfg.output, "save_for_restart", True))
    ):
        if (
            getattr(cfg.time, "nstep_restart", None) is not None
            and int(cfg.time.nstep_restart) > 0
        ):
            checkpoint_steps = int(cfg.time.nstep_restart)
        elif int(getattr(cfg.output, "nsave", 0)) > 0:
            checkpoint_steps = int(cfg.output.nsave)

    if cfg.time.collision_interval != 1 and (
        checkpoint_steps is not None or resume_requested
    ):
        raise ValueError(
            "collision_interval other than 1 does not support checkpoint/restart"
        )

    return NonlinearArtifactPolicy(
        out_path=out_path,
        netcdf_output_target=netcdf_output_target,
        diagnostics_on=diagnostics_on,
        restart_from=restart_from,
        restart_to=restart_to,
        resume_requested=resume_requested,
        remaining_steps=remaining_steps,
        checkpoint_steps=checkpoint_steps,
    )


def _restart_init_mode(cfg: Any) -> str:
    return (
        "add" if bool(getattr(cfg.output, "restart_with_perturb", False)) else "replace"
    )


def _apply_restart_input(cfg_run: Any, cfg: Any, restart_from: Path) -> Any:
    return replace(
        cfg_run,
        init=replace(
            cfg_run.init,
            init_file=str(restart_from),
            init_file_scale=float(getattr(cfg.output, "restart_scale", 1.0)),
            init_file_mode=_restart_init_mode(cfg),
        ),
    )


def _resolve_restart_run_config(
    cfg: Any,
    policy: NonlinearArtifactPolicy,
) -> tuple[Any, bool]:
    """Return the run config after restart/resume policy has been applied."""

    cfg_run = cfg
    resume_requested = policy.resume_requested
    if policy.netcdf_output_target and cfg.init.init_file is None:
        if (
            bool(getattr(cfg.output, "restart_if_exists", False))
            and policy.restart_from is not None
            and policy.restart_from.exists()
        ):
            resume_requested = True
            cfg_run = _apply_restart_input(cfg_run, cfg, policy.restart_from)
        elif (
            bool(getattr(cfg.output, "restart", False))
            and policy.restart_from is not None
        ):
            if not policy.restart_from.exists():
                raise FileNotFoundError(
                    f"restart file not found: {policy.restart_from}"
                )
            cfg_run = _apply_restart_input(cfg_run, cfg, policy.restart_from)
    elif cfg.init.init_file is not None and bool(
        getattr(cfg.output, "restart_with_perturb", False)
    ):
        cfg_run = replace(
            cfg_run,
            init=replace(
                cfg_run.init,
                init_file_scale=float(getattr(cfg.output, "restart_scale", 1.0)),
                init_file_mode="add",
            ),
        )
    return cfg_run, resume_requested


def _load_restart_history(
    cfg: Any,
    policy: NonlinearArtifactPolicy,
    *,
    resume_requested: bool,
) -> tuple[SimulationDiagnostics | None, bool]:
    """Load existing nonlinear diagnostic history when append-on-restart applies."""

    if not (
        policy.netcdf_output_target
        and resume_requested
        and bool(getattr(cfg.output, "append_on_restart", True))
        and cfg.physics.exb_shear == 0.0  # a sheared run records no resolved spectra
    ):
        return None, False
    assert policy.out_path is not None
    history_path = Path(f"{_netcdf_bundle_base(policy.out_path)}.out.nc")
    if not history_path.exists():
        return None, False
    return load_nonlinear_netcdf_diagnostics(history_path), True


def _next_runtime_chunk_steps(
    *,
    remaining_steps: int | None,
    checkpoint_steps: int | None,
) -> int | None:
    """Return the next nonlinear chunk length from restart/checkpoint policy."""

    if checkpoint_steps is None:
        return remaining_steps
    if remaining_steps is None:
        return checkpoint_steps
    return min(int(remaining_steps), checkpoint_steps)


def _advance_restart_run_config(cfg: Any, restart_to: Path | None) -> Any:
    """Return the config for the next checkpoint chunk.

    The next chunk starts from the previous chunk's state, handed over in
    memory, so the config names no ``init_file``: the restart file is written
    as a side effect and never read back between chunks.
    """

    if restart_to is None:
        return cfg
    return replace(
        cfg,
        init=replace(
            cfg.init, init_file=None, init_file_scale=1.0, init_file_mode="replace"
        ),
    )


def _merge_chunk_diagnostics(
    result_chunk: RuntimeNonlinearResult,
    *,
    cumulative_diag: SimulationDiagnostics | None,
    time_offset: float,
    history_from_file: bool,
    ny_full: int | None = None,
) -> tuple[RuntimeNonlinearResult, SimulationDiagnostics | None, float]:
    """Merge one chunk's diagnostics with loaded/runtime history."""

    if result_chunk.diagnostics is None:
        return result_chunk, cumulative_diag, time_offset

    diag_chunk = result_chunk.diagnostics
    if history_from_file:
        # ``ny_full`` is the deck's Ny, not the chunk's ky row count: the
        # loaded history sits on the dealiased block of the two-sided axis,
        # and a half-spectrum chunk has to be condensed onto the same block.
        diag_chunk = _condense_diagnostics_for_netcdf_output(
            diag_chunk, ny_full=ny_full
        )
    if time_offset != 0.0:
        diag_chunk = replace(diag_chunk, t=np.asarray(diag_chunk.t) + time_offset)
    cumulative_diag = (
        diag_chunk
        if cumulative_diag is None
        else concat_runtime_diagnostics([cumulative_diag, diag_chunk])
    )
    time_offset = (
        float(np.asarray(cumulative_diag.t)[-1])
        if np.asarray(cumulative_diag.t).size
        else time_offset
    )
    return (
        replace(
            result_chunk,
            diagnostics=cumulative_diag,
            t=np.asarray(cumulative_diag.t),
        ),
        cumulative_diag,
        time_offset,
    )


def _checkpoint_loop_done(
    *,
    policy: NonlinearArtifactPolicy,
    result_effective: RuntimeNonlinearResult,
    remaining_steps: int | None,
    time_offset: float,
    cfg: Any,
) -> bool:
    """Return whether checkpointed nonlinear handoff has completed."""

    if policy.checkpoint_steps is None:
        return True
    if remaining_steps is not None and remaining_steps <= 0:
        return True
    return bool(
        remaining_steps is None
        and (
            result_effective.diagnostics is None
            or time_offset >= float(cfg.time.t_max) - 1.0e-12
        )
    )


def _run_runtime_nonlinear_chunk(
    cfg_run: Any,
    *,
    policy: NonlinearArtifactPolicy,
    options: _NonlinearArtifactRunOptions,
    chunk_steps: int | None,
    progress: tuple[float, float] | None = None,
    saturation_axis: tuple[float, float] | None = None,
    initial_state: Any = None,
    initial_dt: float | None = None,
    growth: Any = None,
    warn_resolution: bool = True,
) -> RuntimeNonlinearResult:
    """Run one chunk and include compilation in its measured wall time."""

    wall_start = time.perf_counter()
    result_chunk = run_runtime_nonlinear(
        cfg_run,
        ky_target=options.ky_target,
        kx_target=options.kx_target,
        Nl=options.Nl,
        Nm=options.Nm,
        dt=options.dt,
        steps=chunk_steps,
        method=options.method,
        sample_stride=options.sample_stride,
        diagnostics_stride=options.diagnostics_stride,
        laguerre_mode=options.laguerre_mode,
        diagnostics=options.diagnostics,
        resolved_diagnostics=bool(cfg_run.output.resolved_diagnostics),
        return_state=policy.netcdf_output_target,
        initial_state=initial_state,
        initial_dt=initial_dt,
        show_progress=options.show_progress,
        status_callback=options.status_callback,
        _progress=progress,
        _saturation_axis=saturation_axis,
        _growth=growth,
        _auto_place_untuned=options.auto_place_untuned,
        warn_resolution=warn_resolution,
    )
    wall_seconds = max(time.perf_counter() - wall_start, 0.0)
    validate_finite_runtime_result(result_chunk, label="nonlinear runtime chunk")
    return replace(result_chunk, wall_seconds=wall_seconds)


def _write_nonlinear_artifacts_if_requested(
    policy: NonlinearArtifactPolicy,
    result_effective: RuntimeNonlinearResult,
    cfg: Any,
) -> dict[str, str]:
    """Write nonlinear artifacts when an output target was requested."""

    if policy.out_path is None or jax.process_index() != 0:  # one rank writes
        return {}
    return write_runtime_nonlinear_artifacts(policy.out_path, result_effective, cfg)


def _advance_checkpoint_or_stop(
    cfg: Any,
    *,
    policy: NonlinearArtifactPolicy,
    result_effective: RuntimeNonlinearResult,
    remaining_steps: int | None,
    time_offset: float,
) -> tuple[bool, Any]:
    """Return whether checkpointing is complete and the next run config."""

    if policy.checkpoint_steps is None:
        return True, cfg
    if _checkpoint_loop_done(
        policy=policy,
        result_effective=result_effective,
        remaining_steps=remaining_steps,
        time_offset=time_offset,
        cfg=cfg,
    ):
        return True, cfg
    if policy.restart_to is None:
        return True, cfg
    return False, _advance_restart_run_config(cfg, policy.restart_to)


def _run_artifact_checkpoint_loop(
    cfg: Any,
    cfg_run: Any,
    *,
    policy: NonlinearArtifactPolicy,
    options: _NonlinearArtifactRunOptions,
    cumulative_diag: SimulationDiagnostics | None,
    history_from_file: bool,
    start_time: float = 0.0,
) -> tuple[RuntimeNonlinearResult, dict[str, str]]:
    """Run all nonlinear chunks needed by the resolved artifact policy."""

    remaining_steps = policy.remaining_steps
    time_offset = start_time

    result_final: RuntimeNonlinearResult | None = None
    paths: dict[str, str] = {}
    wall_total = 0.0
    progress_t_max = time_offset + (
        float(remaining_steps) * float(options.dt or cfg.time.dt)
        if remaining_steps is not None
        else float(cfg_run.time.t_max)
    )
    carried_state = None
    carried_dt = None
    growth = None
    while True:
        chunk_steps = _next_runtime_chunk_steps(
            remaining_steps=remaining_steps,
            checkpoint_steps=policy.checkpoint_steps,
        )
        result_chunk = _run_runtime_nonlinear_chunk(
            cfg_run,
            policy=policy,
            options=options,
            chunk_steps=chunk_steps,
            initial_state=carried_state,
            initial_dt=carried_dt,
            growth=growth,
            warn_resolution=result_final is None,
            progress=(time_offset, progress_t_max)
            if policy.diagnostics_on
            and (options.show_progress or cfg.time.diagnostics_interval is not None)
            and (policy.checkpoint_steps is not None or time_offset != 0)
            else None,
            # Where a run stops must not depend on whether progress is shown.
            saturation_axis=(time_offset, float(cfg.time.t_max)),
        )
        wall_total += float(result_chunk.wall_seconds or 0.0)
        result_effective, cumulative_diag, time_offset = _merge_chunk_diagnostics(
            result_chunk,
            cumulative_diag=cumulative_diag,
            time_offset=time_offset,
            history_from_file=history_from_file,
            ny_full=int(cfg.grid.Ny),
        )
        if cfg.time.diagnostics_interval is not None and cumulative_diag is not None:
            from gkx.workflows.runtime.diagnostic_arrays import (
                _time_sample_runtime_diagnostics,
            )

            cumulative_diag = _time_sample_runtime_diagnostics(
                cumulative_diag, cfg.time.diagnostics_interval
            )
            result_effective = replace(
                result_effective,
                diagnostics=cumulative_diag,
                t=np.asarray(cumulative_diag.t),
            )
        result_effective = replace(result_effective, wall_seconds=wall_total)
        result_final = result_effective
        paths = _write_nonlinear_artifacts_if_requested(policy, result_effective, cfg)
        if remaining_steps is not None:
            assert chunk_steps is not None
            remaining_steps -= int(chunk_steps)
        stop, cfg_run = _advance_checkpoint_or_stop(
            cfg,
            policy=policy,
            result_effective=result_effective,
            remaining_steps=remaining_steps,
            time_offset=time_offset,
        )
        carried_state = result_chunk.state
        carried_dt = result_chunk.dt_next
        growth = result_chunk.growth
        saturation = getattr(result_chunk, "saturation", None)
        if stop or bool(saturation and saturation.get("saturated")):
            break

    if result_final is None:
        raise RuntimeError("nonlinear runtime produced no result")
    return result_final, paths


def run_runtime_nonlinear_with_artifacts(
    cfg: Any,
    *,
    out: str | Path | None,
    ky_target: float,
    kx_target: float | None = None,
    Nl: int | None = None,
    Nm: int | None = None,
    dt: float | None = None,
    steps: int | None = None,
    method: str | None = None,
    sample_stride: int | None = None,
    diagnostics_stride: int | None = None,
    laguerre_mode: str | None = None,
    diagnostics: bool | None = None,
    show_progress: bool = False,
    status_callback: Any = None,
    auto_place_untuned: bool = False,
) -> tuple[RuntimeNonlinearResult, dict[str, str]]:
    """Run nonlinear runtime chunks and hand results to artifact writers."""

    options = _NonlinearArtifactRunOptions(
        ky_target=ky_target,
        kx_target=kx_target,
        Nl=Nl,
        Nm=Nm,
        dt=dt,
        method=method,
        sample_stride=sample_stride,
        diagnostics_stride=diagnostics_stride,
        laguerre_mode=laguerre_mode,
        diagnostics=diagnostics,
        show_progress=show_progress,
        status_callback=status_callback,
        auto_place_untuned=auto_place_untuned,
    )
    policy = resolve_nonlinear_artifact_policy(
        cfg,
        out=out,
        diagnostics=diagnostics,
        steps=steps,
        dt=dt,
    )
    if policy.netcdf_output_target and not policy.diagnostics_on:
        raise ValueError("NetCDF nonlinear output artifacts require diagnostics output")

    cfg_run, resume_requested = _resolve_restart_run_config(cfg, policy)
    cumulative_diag, history_from_file = _load_restart_history(
        cfg,
        policy,
        resume_requested=resume_requested,
    )
    t_history = np.asarray([] if cumulative_diag is None else cumulative_diag.t)
    t_start = float(t_history[-1]) if t_history.size else 0.0
    resumed = cfg_run.init.init_file if cfg.init.init_file is None else None
    if resumed is not None and cfg.physics.exb_shear != 0.0:
        resumed = None  # a sheared run restarts its shearing origin at t = 0
    if not t_history.size and resumed is not None and Path(resumed).suffix == ".nc":
        # No output history to append to (deleted, or append_on_restart off):
        # the clock continues from the time the restart file holds.
        from netCDF4 import Dataset

        try:
            with Dataset(Path(resumed)) as root:
                stored = np.asarray(
                    root["time"][...] if "time" in root.variables else []
                )
            t_start = float(stored.reshape(-1)[-1]) if stored.size else 0.0
        except OSError:  # not a NetCDF restart file: the state reader reports it
            pass
    if steps is None and t_start > 0.0:
        # t_max is the end time on the appended history's axis; only an explicit
        # step count is relative. Fixed steps come in whole dt, so half a step or
        # less left runs nothing; an adaptive run stops short only by the
        # round-off of its float32 clock.
        dt_run = float(cfg.time.dt if dt is None else dt)
        t_max = float(cfg.time.t_max)
        t_left = t_max - t_start
        roundoff = 8.0 * float(np.finfo(np.float32).eps) * t_max
        short_of_half = bool(cfg.time.fixed_dt) and round(t_left / dt_run) < 1
        if t_left <= roundoff or short_of_half:
            reason = (
                f"which already reaches t_max = {t_max:.6g} (an end time, not a duration)"
                if t_left <= roundoff
                else f"which is within half a step (dt = {dt_run:.6g}) of t_max = {t_max:.6g}"
            )
            (status_callback or print)(
                f"the run resumes at t = {t_start:.6g}, {reason}; "
                "nothing to run: raise t_max, or pass steps to run that many more"
            )
            return RuntimeNonlinearResult(t=t_history, diagnostics=None), {}
        if bool(cfg.time.fixed_dt):
            policy = replace(policy, remaining_steps=round(t_left / dt_run))
        else:
            cfg_run = replace(cfg_run, time=replace(cfg_run.time, t_max=t_left))
    return _run_artifact_checkpoint_loop(
        cfg,
        cfg_run,
        policy=policy,
        options=options,
        cumulative_diag=cumulative_diag,
        history_from_file=history_from_file,
        start_time=t_start,
    )


def write_runtime_nonlinear_artifacts(
    out: str | Path, result: Any, cfg: Any | None = None
) -> dict[str, str]:
    """Write summary/diagnostics/state artifacts for a nonlinear runtime run."""

    saved_diag = None
    if cfg is not None and cfg.output.time_interval is not None:
        if result.diagnostics is None:
            raise ValueError("output.time_interval requires nonlinear diagnostics")
        from gkx.workflows.runtime.diagnostic_arrays import (
            _time_sample_runtime_diagnostics,
        )

        saved_diag = _time_sample_runtime_diagnostics(
            result.diagnostics, cfg.output.time_interval
        )
    out_path = Path(out)
    if _is_netcdf_output_target(out_path):
        if cfg is None:
            raise ValueError(
                "cfg is required to write nonlinear NetCDF output artifacts"
            )
        saved_result = (
            result
            if saved_diag is None
            else replace(result, diagnostics=saved_diag, t=np.asarray(saved_diag.t))
        )
        paths = _write_nonlinear_netcdf_outputs(out_path, saved_result, cfg)
        if "out" in paths:
            write_provenance_attributes(
                paths["out"], run_provenance(getattr(result, "wall_seconds", None))
            )
        # The sidecar records the saturation window, mean and uncertainty.
        summary_path = Path(f"{_netcdf_bundle_base(out_path)}.summary.json")
        _write_json(summary_path, _nonlinear_summary(result))
        paths["summary"] = str(summary_path)
        return paths
    return write_runtime_nonlinear_table_artifacts(
        out_path, result, _diagnostics=saved_diag
    )


__all__ = [
    "COMMAND_LINEAR_ARTIFACT_DISPLAY_KEYS",
    "COMMAND_NONLINEAR_ARTIFACT_DISPLAY_KEYS",
    "COMMAND_QUASILINEAR_ARTIFACT_DISPLAY_KEYS",
    "COMMAND_SCAN_ARTIFACT_DISPLAY_KEYS",
    "NonlinearArtifactPolicy",
    "print_nonlinear_command_outputs",
    "print_saved_paths",
    "resolve_nonlinear_artifact_policy",
    "run_runtime_nonlinear_with_artifacts",
    "write_runtime_nonlinear_artifacts",
    "write_command_outputs",
    "write_linear_runtime_command_outputs",
    "write_scan_runtime_command_outputs",
]
