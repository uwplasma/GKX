"""Every variable of the NetCDF bundle of a 16x16 run carries a table unit."""

from __future__ import annotations

import re
import sys

import pytest

from gkx.artifacts.spectral_layout import NETCDF_UNITS
from gkx.cli import main
from support.paths import REPO_ROOT

netCDF4 = pytest.importorskip("netCDF4")


def _variables(group, prefix=""):
    for name, var in group.variables.items():
        yield prefix + name, var
    for gname, sub in group.groups.items():
        yield from _variables(sub, f"{prefix}{gname}/")


def test_every_netcdf_variable_has_a_tabulated_unit(tmp_path, monkeypatch) -> None:
    deck = (REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml").read_text()
    case = tmp_path / "case.toml"
    case.write_text(re.sub(r"^t_max = .*$", "t_max = 0.2", deck, flags=re.M))
    out = tmp_path / "run.out.nc"
    monkeypatch.setattr(
        sys, "argv", ["gkx", "run", "--config", str(case), "--out", str(out)]
    )
    monkeypatch.setenv("MPLBACKEND", "Agg")
    main()

    emitted: set[str] = set()
    for suffix in ("out", "big"):
        with netCDF4.Dataset(tmp_path / f"run.{suffix}.nc") as root:
            seen = list(_variables(root))
            assert len(seen) > 50
            for path, var in seen:
                name = path.rsplit("/", 1)[-1]
                assert var.getncattr("units") == NETCDF_UNITS[name], path
                emitted.add(name)
    # only the VMEC-geometry line coordinates are not written by this run
    assert set(NETCDF_UNITS) - emitted == {"Rplot", "Zplot", "zeta_plot"}

    with netCDF4.Dataset(tmp_path / "run.restart.nc") as root:
        assert all("units" not in v.ncattrs() for _, v in _variables(root))


def test_units_table_and_outputs_page_list_the_same_names() -> None:
    page = (REPO_ROOT / "docs/outputs.rst").read_text()
    rows = re.findall(r'^   "``(\w+)``","``([^`]+)``"$', page, flags=re.M)
    assert dict(rows) == NETCDF_UNITS
