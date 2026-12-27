"""The adaptive controller's next step in the restart file: edge cases of a split run."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from netCDF4 import Dataset
import numpy as np
import pytest

import gkx
from gkx.artifacts.io import load_netcdf_restart_dt
from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

DECK = "examples/03_nonlinear_tokamak/case.toml"


def _leg(
    tmp_path: Path,
    name: str,
    steps: int | None,
    *,
    method: str = "rk4-pi",
    dt: float | None = 0.5,
    deck: str = DECK,
    t_max: float | None = None,
    dt_max: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """One command-line-like leg that resumes from ``name``'s restart file if it exists."""

    cfg = gkx.load(deck)
    cfg = replace(
        cfg,
        output=replace(cfg.output, save_for_restart=True, restart_if_exists=True),
    )
    if t_max is not None:
        cfg = replace(cfg, time=replace(cfg.time, t_max=t_max))
    if dt_max is not None:
        cfg = replace(cfg, time=replace(cfg.time, dt_max=dt_max))
    run_runtime_nonlinear_with_artifacts(
        cfg,
        out=tmp_path / name / "run.out.nc",
        ky_target=0.3,
        steps=steps,
        method=method,
        dt=dt,
    )
    path = tmp_path / name / "run.restart.nc"
    with Dataset(path) as root:
        return np.array(root["G"][:]), load_netcdf_restart_dt(path)


def _set_dt_next(tmp_path: Path, name: str, value: float | None) -> None:
    """Rewrite the stored controller step, or drop the variable like an older file."""

    path = tmp_path / name / "run.restart.nc"
    with Dataset(path) as src, Dataset(f"{path}.new", "w") as dst:
        for key, dim in src.dimensions.items():
            dst.createDimension(key, len(dim))
        for key, var in src.variables.items():
            if key != "dt_next":
                dst.createVariable(key, var.dtype, var.dimensions)[:] = var[:]
        if value is not None:
            dst.createVariable("dt_next", "f8", ())[:] = value
    Path(f"{path}.new").replace(path)


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    """The uninterrupted 16-step run; its steps 15 and 16 are rejected ones."""

    return _leg(tmp_path_factory.mktemp("whole"), "run", 16)


@pytest.mark.parametrize(
    "legs",
    [(8, 8), (4, 4, 4, 4), (8, 4, 4), (14, 2)],
    ids=lambda legs: "+".join(map(str, legs)),
)
def test_split_run_equals_uninterrupted_run(tmp_path, whole, legs):
    """Two legs, many legs (a restart of a restart), and a second leg of two steps the controller rejects."""

    for steps in legs:
        G, dt_next = _leg(tmp_path, "run", steps)
    np.testing.assert_array_equal(G, whole[0])
    assert dt_next == whole[1]


def test_legs_ended_at_t_max_continue_the_uninterrupted_run(tmp_path):
    """Legs to t_max = 4/3, 8/3, 4 give the state of one run to 4, bit for bit.

    The last step of a leg is not shortened onto t_max, so the leg ends on a step
    of the uninterrupted run and the stored controller step is that run's next
    one. Shortening it (the earlier rule) left a 6% difference in the state.
    """

    whole, dt_whole = _leg(tmp_path, "whole", None, dt=None, t_max=4.0)
    for k in (1, 2, 3):
        G, dt_next = _leg(tmp_path, "legs", None, dt=None, t_max=4.0 * k / 3)
    np.testing.assert_array_equal(G, whole)
    assert dt_next == dt_whole


@pytest.mark.parametrize(
    "stored",
    [None, float("nan"), 0.0, -1.0, float("inf")],
    ids=["absent", "nan", "zero", "negative", "inf"],
)
def test_unusable_controller_step_is_ignored(tmp_path, stored):
    """A file from main or another code, or with a stored step that is no step, resumes as main does.

    The first step is then derived from the CFL limit, so every case here equals
    the file without the variable.
    """

    _leg(tmp_path, "run", 8)
    _leg(tmp_path, "ref", 8)
    _set_dt_next(tmp_path, "ref", None)
    _set_dt_next(tmp_path, "run", stored)
    assert load_netcdf_restart_dt(tmp_path / "run" / "run.restart.nc") is None
    resumed, _ = _leg(tmp_path, "run", 8)
    expected, _ = _leg(tmp_path, "ref", 8)
    assert np.isfinite(resumed).all()
    np.testing.assert_array_equal(resumed, expected)


def test_controller_step_above_the_cfl_limit_is_capped(tmp_path, whole):
    """A stored step far above the limit gives the step the CFL cap allows, not an unstable one."""

    _leg(tmp_path, "run", 8)
    _set_dt_next(tmp_path, "run", 1.0e6)
    G, _ = _leg(tmp_path, "run", 8)
    assert np.isfinite(G).all()
    np.testing.assert_array_equal(G, whole[0])


def test_other_stepper_and_other_dt_leave_the_stored_step_alone(tmp_path, whole):
    """rk3 ignores the stored step (and drops it from the file it writes); --dt does not change it.

    Without ``dt_max`` a leg ends at steps * dt, so ``dt_max`` is set far above
    the steps taken: the leg then takes its 8 steps whatever ``dt`` is.
    """

    _leg(tmp_path, "run", 8)
    _, dt_next = _leg(tmp_path, "run", 8, dt=0.2, dt_max=1000.0)
    assert dt_next == whole[1]  # the controller's step, not the deck's, sets the leg
    _leg(tmp_path, "rk3", 8)
    _, dt_next = _leg(tmp_path, "rk3", 8, method="rk3", dt=0.05)
    assert dt_next is None
    _, dt_next = _leg(tmp_path, "rk3", 8)  # an rk3 file resumed with rk4-pi
    assert dt_next is not None


def test_a_last_step_cut_short_is_not_stored_as_the_next_step(tmp_path):
    """A leg that ends at steps * dt = 0.04 cuts its last step short. The file stores
    the step the controller had chosen, about 0.24, and not one grown from the rest."""

    _leg(tmp_path, "run", 8)
    _, dt_next = _leg(tmp_path, "run", 8, dt=0.0051)
    assert dt_next is not None and 0.2 < dt_next < 0.31
