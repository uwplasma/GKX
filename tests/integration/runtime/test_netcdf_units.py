"""Every variable of the NetCDF bundle carries a table unit, whatever the switches."""

from __future__ import annotations

import re
import sys
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from gkx.artifacts.io import load_nonlinear_netcdf_diagnostics
from gkx.artifacts.spectral_layout import NETCDF_UNITS, write_netcdf_units
from gkx.cli import main
from gkx.workflows.runtime.diagnostic_arrays import concat_runtime_diagnostics
from support.paths import REPO_ROOT

netCDF4 = pytest.importorskip("netCDF4")

# Variables only a VMEC geometry writes; no tokamak run reaches them.
VMEC_ONLY = {"Rplot", "Zplot", "zeta_plot", "mboz", "nboz"}
_ELECTRON = (
    '\n[[species]]\nname = "electron"\ncharge = -1.0\nmass = 0.01\ndensity = 1.0\n'
    "temperature = 1.0\ntprim = 2.49\nfprim = 0.8\nkinetic = true\nNl = 2\nNm = 4\n"
)
_BASE = re.sub(
    r"^t_max = .*$",
    "t_max = 0.2",
    (REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml").read_text(),
    flags=re.M,
)
# name -> (extra deck text, --set overrides); the first case is the default run.
CASES = {
    "es_one_species": ("", ["output.restart_if_exists=true"]),
    "es_resolved_off": ("", ["output.resolved_diagnostics=false"]),
    "em_apar_bpar": (
        "",
        [
            "physics.electrostatic=false",
            "physics.use_apar=true",
            "physics.use_bpar=true",
            "physics.beta=0.01",
        ],
    ),
    "two_species": (
        _ELECTRON,
        [
            "physics.adiabatic_electrons=false",
            "time.method=rk3",
            "output.free_energy_budget=true",
        ],
    ),
}


def _variables(group, prefix=""):
    for name, var in group.variables.items():
        yield prefix + name, var
    for gname, sub in group.groups.items():
        yield from _variables(sub, f"{prefix}{gname}/")


def _run(case, folder, steps=2, extra=()):
    text, overrides = CASES[case]
    deck = folder / "case.toml"
    if not deck.exists():
        deck.write_text(_BASE + text)
    argv = ["gkx", "run", "--config", str(deck), "--out", str(folder / "run.out.nc")]
    argv += ["--steps", str(steps), "--no-plots", "--no-progress"]
    for item in (*overrides, *extra):
        argv += ["--set", item]
    return argv


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    """One two-step run per case; the folders of the finished bundles."""

    folders = {}
    for case in CASES:
        folders[case] = tmp_path_factory.mktemp(case)
        old = sys.argv
        sys.argv = _run(case, folders[case])
        try:
            assert main() == 0
        finally:
            sys.argv = old
    return folders


def _names(folder, suffix):
    with netCDF4.Dataset(folder / f"run.{suffix}.nc") as root:
        return {path: var.getncattr("units") for path, var in _variables(root)}


@pytest.mark.parametrize("case", CASES)
def test_every_variable_of_every_file_has_its_tabulated_unit(bundles, case) -> None:
    for suffix in ("out", "big"):
        seen = _names(bundles[case], suffix)
        assert len(seen) > 50
        for path, unit in seen.items():
            assert unit == NETCDF_UNITS[path.rsplit("/", 1)[-1]], (suffix, path)
    with netCDF4.Dataset(bundles[case] / "run.restart.nc") as root:
        assert all("units" not in v.ncattrs() for _, v in _variables(root))


def test_the_runs_together_write_every_table_name(bundles) -> None:
    """A table name no run writes is dead, or lives behind a switch not covered."""

    emitted = {
        path.rsplit("/", 1)[-1]
        for case in CASES
        for suffix in ("out", "big")
        for path in _names(bundles[case], suffix)
    }
    assert set(NETCDF_UNITS) - emitted == VMEC_ONLY


def test_optional_variables_follow_their_switches(bundles) -> None:
    """The union is larger than any one run: the cases differ in what they write."""

    sets = {
        case: {p.rsplit("/", 1)[-1] for s in ("out", "big") for p in _names(f, s)}
        for case, f in bundles.items()
    }
    assert sets["es_resolved_off"] < sets["es_one_species"]


def test_a_variable_missing_from_the_table_fails_loudly(tmp_path) -> None:
    path = tmp_path / "x.nc"
    with netCDF4.Dataset(path, "w") as root:
        root.createVariable("Phi2_t", "f4", ())
        sub = root.createGroup("Diagnostics").createGroup("Deeper")
        sub.createVariable("mystery", "f4", ())
    with pytest.raises(ValueError, match="Diagnostics/Deeper/mystery"):
        write_netcdf_units(path, netCDF4.Dataset)
    with netCDF4.Dataset(path) as root:  # the known variable still got its unit
        assert root["Phi2_t"].getncattr("units") == NETCDF_UNITS["Phi2_t"]


def test_files_written_without_units_still_restart_and_load(bundles) -> None:
    """A bundle from before the units existed is appended to, read and re-plotted."""

    folder = bundles["es_one_species"]
    for suffix in ("out", "big"):
        with netCDF4.Dataset(folder / f"run.{suffix}.nc", "a") as root:
            for _, var in _variables(root):
                var.delncattr("units")
    diag = load_nonlinear_netcdf_diagnostics(folder / "run.out.nc")
    n_before = len(diag.t)
    old = sys.argv
    sys.argv = _run("es_one_species", folder, steps=1)  # restart_if_exists = true
    try:
        assert main() == 0
    finally:
        sys.argv = old
    assert len(load_nonlinear_netcdf_diagnostics(folder / "run.out.nc").t) > n_before
    assert set(_names(folder, "out").values()) <= set(NETCDF_UNITS.values())
    sys.argv = ["gkx", "plot", str(folder / "run.out.nc")]
    try:
        assert main() == 0
    finally:
        sys.argv = old


def test_a_restart_appends_the_free_energy_budget(tmp_path) -> None:
    """A leg that switches the budget on appends NaN rows for the legs before it;
    the next leg keeps every recorded row."""

    old, on = sys.argv, ["output.free_energy_budget=true"]
    try:
        for extra in ((), on, on):
            sys.argv = _run("es_one_species", tmp_path, steps=2, extra=extra)
            assert main() == 0
            diag = load_nonlinear_netcdf_diagnostics(tmp_path / "run.out.nc")
            if not extra:
                assert diag.free_energy_budget is None
                assert diag.free_energy_budget_ky is None
                first = len(diag.t)
    finally:
        sys.argv = old
    budget = np.asarray(diag.free_energy_budget)
    assert budget.shape[0] == len(diag.t) > first
    assert np.isnan(budget[:first]).all() and np.isfinite(budget[first:, 0]).all()
    by_ky = np.asarray(diag.free_energy_budget_ky)
    assert by_ky.shape == (len(diag.t), np.size(diag.resolved.Wg_kyst, -1), 13)
    assert np.isnan(by_ky[:first]).all()
    np.testing.assert_allclose(by_ky[first:].sum(axis=1), budget[first:], rtol=1e-12)
    # a history written with the totals only
    older = replace(diag, free_energy_budget_ky=None)
    joined = concat_runtime_diagnostics([older, diag]).free_energy_budget_ky
    np.testing.assert_array_equal(joined[len(diag.t) :], by_ky)
    assert np.isnan(joined[: len(diag.t)]).all()


def test_units_table_and_outputs_page_list_the_same_names() -> None:
    page = (REPO_ROOT / "docs/outputs.rst").read_text()
    rows = re.findall(r'^   "``(\w+)``","``([^`]+)``"$', page, flags=re.M)
    assert [n for n, c in Counter(n for n, _ in rows).items() if c > 1] == []
    assert dict(rows) == NETCDF_UNITS  # order of the rows does not matter
    assert len(rows) == len(NETCDF_UNITS)
