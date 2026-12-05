"""A chunked run with ``nstep_restart`` equals the unchunked run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import gkx
from gkx.workflows.runtime import artifacts, startup
from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

STEPS = 6


def _case(**time_options):
    case = gkx.load("examples/03_nonlinear_tokamak/case.toml")
    return replace(
        case,
        grid=replace(case.grid, Nx=8, Ny=8, Nz=8, Lx=60.0, y0=3.333),
        time=replace(
            case.time,
            fixed_dt=True,
            dt=0.05,
            t_max=0.3,
            method="rk3",
            sample_stride=1,
            diagnostics_stride=1,
            **time_options,
        ),
        init=replace(case.init, init_single=False, gaussian_init=False, init_amp=1e-3),
        run=replace(case.run, Nl=2, Nm=4, ky=0.3, kx=0.0),
    )


def _relative(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _tolerance(state) -> float:
    """Six orders below what a float32 file gives, whatever the run's precision."""

    return 1e-14 if np.asarray(state).dtype == np.complex128 else 1e-6


def _run(tmp_path: Path, name: str, **time_options):
    return run_runtime_nonlinear_with_artifacts(
        _case(**time_options), out=tmp_path / f"{name}.out.nc", ky_target=0.3
    )


def test_chunked_run_equals_unchunked_run_and_never_reads_the_file(
    monkeypatch, tmp_path
):
    whole, _ = _run(tmp_path, "whole")

    def _no_read(*args, **kwargs):
        raise AssertionError("a checkpoint chunk read the restart file back")

    monkeypatch.setattr(startup, "_load_initial_state_from_file", _no_read)
    chunked, paths = _run(tmp_path, "chunked", nstep_restart=2)
    assert Path(paths["restart"]).exists()
    # Equal bit for bit where measured; the check leaves room for the rounding a
    # differently compiled scan length may add, six orders below a float32 file's 4e-8.
    tolerance = _tolerance(whole.state)
    assert _relative(chunked.state, whole.state) < tolerance
    assert (
        _relative(chunked.diagnostics.heat_flux_t, whole.diagnostics.heat_flux_t)
        < tolerance
    )


@pytest.mark.parametrize("every", [1, 4, 6, 10], ids=lambda n: f"nstep_restart={n}")
def test_checkpoint_length_does_not_change_the_run(tmp_path, every):
    """One step, a length that does not divide the steps, equal to them, and above them."""

    whole, _ = _run(tmp_path, "whole")
    chunked, paths = _run(tmp_path, "chunked", nstep_restart=every)
    assert Path(paths["restart"]).exists()
    assert _relative(chunked.state, whole.state) < _tolerance(whole.state)
    # The time axis is the unchunked one: no sample twice, none missing.
    np.testing.assert_allclose(np.asarray(chunked.t), np.asarray(whole.t), rtol=1e-12)
    assert np.asarray(chunked.t).size == STEPS


def test_checkpoint_file_is_a_resume_point(tmp_path):
    """A new run from the file the checkpoint wrote ends where the uninterrupted run ends."""

    whole, _ = _run(tmp_path, "whole")
    # The first run stops after four of the six steps; the file holds step 4.
    _run_steps(tmp_path, "resumed", 4, nstep_restart=2)
    rest, _ = _run_steps(
        tmp_path, "resumed", 2, nstep_restart=2, restart_if_exists=True
    )
    assert _relative(rest.state, whole.state) < _tolerance(whole.state)


def test_resume_without_the_output_file_continues_the_clock(tmp_path):
    """A restart whose output file is gone takes its time from the restart file (GX PR 41).

    The clock used to restart at zero: the new output and restart files then
    held t = 0.1 for the state at t = 0.3.
    """

    whole, _ = _run(tmp_path, "whole")
    _run_steps(tmp_path, "resumed", 4, nstep_restart=2)
    (tmp_path / "resumed.out.nc").unlink()
    rest, _ = _run_steps(
        tmp_path, "resumed", 2, nstep_restart=2, restart_if_exists=True
    )
    assert _relative(rest.state, whole.state) < _tolerance(whole.state)
    np.testing.assert_allclose(np.asarray(rest.t), [0.25, 0.3], rtol=1e-6)


def _run_steps(tmp_path, name, steps, *, restart_if_exists=False, **time_options):
    case = _case(**time_options)
    case = replace(
        case,
        output=replace(
            case.output, save_for_restart=True, restart_if_exists=restart_if_exists
        ),
    )
    return run_runtime_nonlinear_with_artifacts(
        case, out=tmp_path / f"{name}.out.nc", ky_target=0.3, steps=steps
    )


def test_failed_checkpoint_write_stops_the_run(monkeypatch, tmp_path):
    """A restart file that cannot be written fails the run, as it did when the file was read back."""

    real = artifacts.write_runtime_nonlinear_artifacts
    calls: list[int] = []

    def _fail_second(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise OSError("no space left on device")
        return real(*args, **kwargs)

    monkeypatch.setattr(artifacts, "write_runtime_nonlinear_artifacts", _fail_second)
    with pytest.raises(OSError, match="no space left"):
        _run(tmp_path, "chunked", nstep_restart=2)
    assert len(calls) == 2


def test_adaptive_checkpointed_run_equals_the_run_without_checkpoints(tmp_path):
    """The controller's step crosses a chunk boundary in memory, as the state does."""

    from gkx.artifacts.io import load_netcdf_restart_dt

    def run(name, **time_options):
        case = gkx.load("examples/03_nonlinear_tokamak/case.toml")
        case = replace(case, time=replace(case.time, **time_options))
        result, paths = run_runtime_nonlinear_with_artifacts(
            case,
            out=tmp_path / f"{name}.out.nc",
            ky_target=0.3,
            steps=12,
            method="rk4-pi",
            dt=0.5,
        )
        return np.asarray(result.state), load_netcdf_restart_dt(paths["restart"])

    whole = run("whole")
    chunked = run("chunked", nstep_restart=4)
    assert whole[1] is not None
    np.testing.assert_array_equal(chunked[0], whole[0])
    assert chunked[1] == whole[1]
