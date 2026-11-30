"""A chunked run with ``nstep_restart`` equals the unchunked run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

import gkx
from gkx.workflows.runtime import startup
from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts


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


def test_chunked_run_equals_unchunked_run_and_never_reads_the_file(
    monkeypatch, tmp_path
):
    whole, _ = run_runtime_nonlinear_with_artifacts(
        _case(), out=tmp_path / "whole.out.nc", ky_target=0.3
    )

    def _no_read(*args, **kwargs):
        raise AssertionError("a checkpoint chunk read the restart file back")

    monkeypatch.setattr(startup, "_load_initial_state_from_file", _no_read)
    chunked, paths = run_runtime_nonlinear_with_artifacts(
        _case(nstep_restart=2), out=tmp_path / "chunked.out.nc", ky_target=0.3
    )
    assert Path(paths["restart"]).exists()
    assert np.asarray(whole.state).dtype == np.complex128
    # Different scan lengths may compile to different float64 rounding, so the
    # check is a relative 1e-14, six orders below the 4e-8 a float32 file gives.
    assert _relative(chunked.state, whole.state) < 1e-14
    assert (
        _relative(chunked.diagnostics.heat_flux_t, whole.diagnostics.heat_flux_t)
        < 1e-14
    )
