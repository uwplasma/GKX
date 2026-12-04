"""Edge cases of the resolved deck and the provenance block of ``gkx run``."""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import jax
import pytest

from gkx.artifacts.io import (
    run_provenance,
    write_provenance_attributes,
    write_resolved_deck,
)
from gkx.cli import main
from gkx.workflows.runtime import commands
from gkx.workflows.runtime.toml import extract_set_overrides, load_runtime_from_toml
from support.helpers import runtime_deck
from support.paths import REPO_ROOT

_DECKS = sorted(
    [
        *REPO_ROOT.glob("examples/**/case*.toml"),
        *REPO_ROOT.glob("benchmarks/cases/*.toml"),
    ]
)
_DECK_IDS = [str(p.relative_to(REPO_ROOT)) for p in _DECKS]
_FLAGS = dict(steps=None, dt=None, method=None, ky=None, Nl=None, Nm=None)


@pytest.fixture(autouse=True)
def _clean_set_overrides():
    extract_set_overrides([])
    yield
    extract_set_overrides([])


def _resolve(config: Path, out: Path, **flags):
    """Load ``config`` as ``gkx run`` does and write its resolved deck beside ``out``."""

    cfg, data = load_runtime_from_toml(config)
    args = SimpleNamespace(config=str(config), **{**_FLAGS, **flags})
    opts = commands._resolve_nonlinear_command_options(args, cfg, data.get("run", {}))
    commands._write_resolved_nonlinear_deck(args, data, opts, str(out))
    return cfg, opts, out.with_suffix("").with_suffix(".resolved.toml")


def _config_without_run_and_output(cfg):
    """The parts of a config that a rerun from the resolved deck must reproduce."""

    return dataclasses.replace(cfg, output=None, run=None, source_dir=None)


@pytest.mark.parametrize("deck", _DECKS, ids=_DECK_IDS)
def test_resolved_deck_round_trips_for_every_shipped_deck(deck: Path, tmp_path: Path):
    """Load, write the resolved deck, load it again: same config and same options."""

    try:
        load_runtime_from_toml(deck)
    except ValueError as exc:
        pytest.skip(f"gkx run does not accept this deck: {str(exc)[:80]}")
    cfg, opts, resolved = _resolve(deck, tmp_path / "a" / "x.out.nc")
    cfg2, data2 = load_runtime_from_toml(resolved)
    opts2 = commands._resolve_nonlinear_command_options(
        SimpleNamespace(config=str(resolved), **_FLAGS), cfg2, data2.get("run", {})
    )
    assert opts2 == opts
    assert _config_without_run_and_output(cfg2) == _config_without_run_and_output(cfg)
    first = resolved.read_text()
    _resolve(resolved, tmp_path / "a" / "x.out.nc")  # rerun in place: same text
    assert resolved.read_text() == first


def test_overrides_are_folded_into_the_resolved_deck(tmp_path: Path):
    deck = tmp_path / "case.toml"
    deck.write_text(runtime_deck(nonlinear=True), encoding="utf-8")
    extract_set_overrides(["--set", "grid.Nz=24", "--set", "physics.tau_e=2.0"])
    _, opts, resolved = _resolve(
        deck, tmp_path / "o" / "r.out.nc", steps=7, dt=0.05, method="rk3"
    )
    assert (opts.steps, opts.dt, opts.method) == (7, 0.05, "rk3")
    extract_set_overrides([])  # the rerun does not see the flags again
    cfg2, data2 = load_runtime_from_toml(resolved)
    assert cfg2.grid.Nz == 24 and cfg2.physics.tau_e == 2.0
    assert (data2["run"]["steps"], data2["run"]["dt"], data2["run"]["method"]) == (
        7,
        0.05,
        "rk3",
    )


@pytest.mark.parametrize(
    ("flag", "run_to"),
    [("until_saturated", "saturation"), ("no_until_saturated", "t_max")],
)
def test_run_to_flags_are_folded_into_the_resolved_deck(tmp_path: Path, flag, run_to):
    deck = tmp_path / "case.toml"
    deck.write_text(runtime_deck(nonlinear=True), encoding="utf-8")
    _, opts, resolved = _resolve(deck, tmp_path / "o" / "r.out.nc", **{flag: True})
    assert opts.run_to == run_to
    assert load_runtime_from_toml(resolved)[1]["time"]["run_to"] == run_to


def test_a_package_that_is_not_installed_is_recorded_as_such():
    from gkx.artifacts import io

    assert io._package_version("gkx") != "not installed"
    assert io._package_version("no-such-distribution-xyz") == "not installed"


def test_relative_paths_are_absolute_in_the_resolved_deck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A deck run from another directory still points at its own files."""

    where = tmp_path / "deck"
    where.mkdir()
    deck = where / "case.toml"
    text = runtime_deck(nonlinear=True)
    text = text.replace("[init]\n", '[init]\ninit_file = "seed.nc"\n')
    text = text.replace("q = 1.4", 'equilibrium_file = "wout.nc"\nq = 1.4')
    deck.write_text(text, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cfg, _, resolved = _resolve(Path("deck/case.toml"), tmp_path / "o" / "r.out.nc")
    monkeypatch.chdir(tmp_path / "o")
    data = load_runtime_from_toml(resolved)[1]
    for section, key in (
        ("geometry", "equilibrium_file"),
        ("init", "init_file"),
        ("output", "path"),
    ):
        assert Path(data[section][key]).is_absolute(), (section, key)
    assert data["geometry"]["equilibrium_file"] == str(where.resolve() / "wout.nc")
    assert load_runtime_from_toml(resolved)[0].geometry == cfg.geometry


def test_resolved_deck_is_overwritten_by_the_latest_call(tmp_path: Path):
    base = tmp_path / "r"
    assert write_resolved_deck({"run": {"steps": 1}}, config="a.toml", base=base)
    write_resolved_deck({"run": {"steps": 2}}, config="a.toml", base=base)
    assert "steps = 2" in (tmp_path / "r.resolved.toml").read_text()
    # the shorthand's own resolved deck is not written twice
    assert write_resolved_deck({}, config=tmp_path / "r.toml", base=base) is None


def test_command_line_is_recorded_as_given_except_for_the_home_directory(
    monkeypatch: pytest.MonkeyPatch,
):
    home = str(Path.home())
    argv = ["/opt/bin/gkx", "run", f"{home}/my deck.toml", "--set", "x.token=s3cret"]
    monkeypatch.setattr(sys, "argv", argv)
    command = run_provenance()["command"]
    assert command.startswith("gkx run ")
    assert "'~/my deck.toml'" in command  # spaces are quoted: the line can be pasted
    assert "x.token=s3cret" in command  # the command is recorded verbatim
    assert home not in command
    assert "/opt/bin" not in command  # only the script name, not its directory


def test_home_directory_root_does_not_rewrite_every_slash(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: Path("/")))
    monkeypatch.setattr(sys, "argv", ["gkx", "run", "/data/case.toml"])
    assert run_provenance()["command"] == "gkx run /data/case.toml"


def test_missing_load_average_does_not_stop_the_run(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delattr(os, "getloadavg")
    assert run_provenance()["loadavg"] is None

    def broken():
        raise OSError

    monkeypatch.setattr(os, "getloadavg", broken, raising=False)
    assert run_provenance()["loadavg"] is None


def test_attribute_types_read_back_in_netcdf4_and_xarray(tmp_path: Path):
    netcdf4 = pytest.importorskip("netCDF4")
    path = tmp_path / "p.out.nc"
    with netcdf4.Dataset(path, "w") as root:
        root.createDimension("t", 1)
    block = run_provenance(1.5)
    write_provenance_attributes(path, block)
    with netcdf4.Dataset(path) as root:
        attrs = {k: root.getncattr(k) for k in block if block[k] is not None}
    assert attrs["gkx_version"] == block["gkx_version"]
    assert attrs["jax_enable_x64"] in (0, 1) and attrs["device_count"] >= 1
    assert attrs["wall_seconds"] == 1.5
    assert list(attrs["loadavg"]) == pytest.approx(block["loadavg"])
    xarray = pytest.importorskip("xarray")
    with xarray.open_dataset(path) as ds:
        assert ds.attrs["device_kind"] == block["device_kind"]
        assert ds.attrs["wall_seconds"] == 1.5


def test_float32_run_records_x64_off():
    code = "import json; from gkx.artifacts.io import run_provenance as p; print(json.dumps(p()))"
    env = {
        k: v for k, v in os.environ.items() if k not in {"JAX_ENABLE_X64", "GKX_X64"}
    }
    env["PYTHONPATH"] = str(Path(__import__("gkx").__file__).parents[1])
    env["JAX_PLATFORMS"] = "cpu"
    out = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert json.loads(out.stdout.splitlines()[-1])["jax_enable_x64"] is False


def test_checkpointed_restart_run_records_the_latest_deck_and_total_wall_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Two chunks, then a restart: resolved deck and attributes follow the last call."""

    netcdf4 = pytest.importorskip("netCDF4")
    deck = tmp_path / "case.toml"
    deck.write_text(
        runtime_deck(
            nonlinear=True,
            time_extra="nstep_restart = 2",
            tail="[run]\nky = 0.2\nNl = 3\nNm = 4\n"
            "[output]\nsave_for_restart = true\nrestart_if_exists = true\n",
        ).replace("Nx = 1\nNy = 6", "Nx = 16\nNy = 16"),
        encoding="utf-8",
    )
    out = tmp_path / "o" / "run.out.nc"

    def call(steps: int) -> float:
        argv = ["gkx", "run", "--config", str(deck), "--steps", str(steps)]
        monkeypatch.setattr(sys, "argv", [*argv, "--out", str(out), "--no-plots"])
        start = time.perf_counter()
        assert main() == 0
        return time.perf_counter() - start

    elapsed = call(4)
    resolved = out.parent / "run.resolved.toml"
    assert "steps = 4" in resolved.read_text()
    with netcdf4.Dataset(out) as root:
        wall = float(root.getncattr("wall_seconds"))
    assert 0.0 < wall <= elapsed  # both chunks of this call, not the last one only
    call(2)
    assert "steps = 2" in resolved.read_text()  # the latest call's deck
    with netcdf4.Dataset(out) as root:
        assert "--steps 2" in root.getncattr("command")
        assert bool(root.getncattr("jax_enable_x64")) == jax.config.jax_enable_x64
    summary = json.loads((out.parent / "run.summary.json").read_text())
    assert "--steps 2" in summary["provenance"]["command"]


def test_unwritable_output_folder_fails_before_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys
):
    if os.geteuid() == 0:
        pytest.skip("root can write to a read-only folder")
    deck = tmp_path / "case.toml"
    deck.write_text(runtime_deck(nonlinear=True), encoding="utf-8")
    locked = tmp_path / "locked"
    locked.mkdir(mode=0o500)
    monkeypatch.setattr(
        sys,
        "argv",
        ["gkx", "run", "--config", str(deck), "--out", str(locked / "d" / "r.out.nc")],
    )
    try:
        assert main() == 2  # one line, before any compute, instead of a traceback
    finally:
        locked.chmod(0o700)
    assert "gkx: error:" in capsys.readouterr().err
