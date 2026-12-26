"""Smoke tests for the numbered example gallery under ``examples/NN_*``.

Every gallery script is executed top to bottom, the way a user runs it, in a
temporary working directory so its ``outputs/`` land there. Each run must
write a JSON summary whose numbers are all finite and a non-trivial figure.
Scripts run at their tutorial ``case.toml`` resolution; the few whose editable
constants set a longer calculation are turned down through those constants
(``SMOKE_KNOBS``), never through a hidden test-only switch. Scripts that need
an optional dependency or a multi-minute campaign are skipped with the reason
stated, so the gap shows in the run summary instead of disappearing.
"""

from __future__ import annotations

import ast
import contextlib
import importlib
import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

import pytest

from support.paths import REPO_ROOT

EXAMPLES = REPO_ROOT / "examples"
GROUPS = sorted(
    p.name for p in EXAMPLES.iterdir() if p.is_dir() and p.name[:2].isdigit()
)
QHS_WOUT = EXAMPLES / "vmec" / "wout_NuhrenbergZille_1988_QHS.nc"
QA_WOUT = EXAMPLES / "vmec" / "wout_LandremanPaul2021_QA_lowres.nc"


def _needs_vmex_or_wout(*wouts: Path) -> str | None:
    if all(w.exists() for w in wouts or (QHS_WOUT,)):
        return None
    if importlib.util.find_spec("vmex") is not None:
        return None
    return "needs the examples/vmec wouts or vmex to solve them (pip install vmex); CI installs neither"


def _needs_vmex() -> str | None:
    if importlib.util.find_spec("vmex") is not None:
        return None
    return "needs vmex (pip install vmex), which CI does not install"


# relative script -> (summary JSON, figure) it must write under outputs/.
SMOKE_OUTPUTS: dict[str, tuple[str, str]] = {
    "01_linear_tokamak/run.py": ("summary.json", "linear_tokamak.png"),
    "02_linear_stellarator/run.py": ("summary.json", "linear_stellarator.png"),
    "03_nonlinear_tokamak/run.py": ("summary.json", "nonlinear_tokamak.png"),
    "04_nonlinear_stellarator/run.py": ("summary.json", "nonlinear_stellarator.png"),
    "05_kinetic_electrons/run.py": ("summary.json", "kinetic_electrons.png"),
    "06_electromagnetic/run.py": ("summary.json", "electromagnetic.png"),
    "07_collisions/run.py": ("summary.json", "collisions.png"),
    "08_quasilinear/run.py": ("summary.json", "quasilinear.png"),
    "09_autodiff/run.py": ("summary.json", "autodiff.png"),
    "10_vmex_optimization/run.py": ("summary.json", "vmex_optimization.png"),
    "11_parallel_scan/run.py": ("summary.json", "parallel_scan.png"),
    "12_restart_and_analysis/run.py": ("summary.json", "restart_and_analysis.png"),
    "13_advanced_time_stepping/run.py": ("summary.json", "advanced_steppers.png"),
    "14_zonal_flows/run.py": ("summary.json", "zonal_flows.png"),
    "15_mirror/run.py": ("summary.json", "mirror.png"),
    "16_mirror_hybrid/run.py": ("summary.json", "mirror_hybrid.png"),
    "17_open_field_line/run.py": ("summary.json", "open_field_line.png"),
    "18_open_mirror/run.py": ("summary.json", "open_mirror.png"),
}

# Editable constants turned down for the smoke run (name -> Python expression).
SMOKE_KNOBS: dict[str, dict[str, str]] = {
    "01_linear_tokamak/run.py": {
        "KY": "[0.3]",
        "RESOLUTIONS": "[(4, 8)]",
        "SOLVERS": '("krylov",)',
        "SHAPES": '{"circular": {}, "delta 0.3": {"tri": 0.3}}',
    },
    "03_nonlinear_tokamak/run.py": {"SAT_T_MAX": "30.0", "SAT_T_MIN": "10.0"},
    "14_zonal_flows/run.py": {"T_MAX": "30.0", "OPERATORS": '("landau",)'},
    "02_linear_stellarator/run.py": {"KY": "[0.4, 1.2]", "QA_KY": "[0.6]"},
    "07_collisions/run.py": {
        "MODELS": '("sugama", "coulomb_finite_kperp")',
        "NU": "(0.05,)",
    },
    "06_electromagnetic/run.py": {"KBM_RESOLUTION": "(2, 4)"},
    "08_quasilinear/run.py": {"KY": "[0.2, 0.3]"},
    "09_autodiff/run.py": {"STEPS": "60", "GN_STEPS": "3"},
    "05_kinetic_electrons/run.py": {
        "T_MAX": "0.05",
        "GRID": '{"nperiod": 1, "Nx": 8, "Nz": 16, "ntheta": 16}',
    },
    "11_parallel_scan/run.py": {"KY": "[0.2, 0.3]"},
    "10_vmex_optimization/run.py": {
        "MPOL": "3",
        "NS": "7",
        "MAX_NFEV": "2",
        "FINER": "(2, 4, 24)",
    },
    "12_restart_and_analysis/run.py": {"STEPS_PER_LEG": "40"},
    "15_mirror/run.py": {"KY": "[0.1]"},
    "18_open_mirror/run.py": {"RATIOS": "[4.0]", "NU": "[0.1]"},
    "16_mirror_hybrid/run.py": {"KY": "[0.524]"},
}

# Scripts that cannot run in a bounded CPU lane (reason, or a callable that
# returns a reason when the requirement is missing and None when it is met).
SMOKE_SKIPS: dict[str, object] = {
    "02_linear_stellarator/run.py": lambda: _needs_vmex_or_wout(QHS_WOUT, QA_WOUT),
    "04_nonlinear_stellarator/run.py": _needs_vmex_or_wout,
    "10_vmex_optimization/run.py": _needs_vmex,
    "16_mirror_hybrid/run.py": _needs_vmex,
}


def _gallery_scripts() -> list[str]:
    return sorted(
        path.relative_to(EXAMPLES).as_posix()
        for group in GROUPS
        for path in (EXAMPLES / group).glob("*.py")
    )


def _skip_reason(relative: str) -> str | None:
    reason = SMOKE_SKIPS.get(relative)
    return reason() if callable(reason) else reason


def _with_knobs(source: str, knobs: dict[str, str], relative: str) -> str:
    """Return ``source`` with top-level ``NAME = ...`` assignments replaced."""

    tree = ast.parse(source)
    lines = source.splitlines()
    seen = set()
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in knobs:
                first, last = node.lineno - 1, node.end_lineno - 1
                lines[first : last + 1] = [f"{target.id} = {knobs[target.id]}"] + [
                    "" for _ in range(last - first)
                ]
                seen.add(target.id)
    missing = set(knobs) - seen
    assert not missing, f"{relative} no longer defines knobs {sorted(missing)}"
    return "\n".join(lines) + "\n"


def _finite_numbers(payload) -> list[float]:
    if isinstance(payload, bool) or payload is None or isinstance(payload, str):
        return []
    if isinstance(payload, (int, float)):
        return [float(payload)]
    if isinstance(payload, dict):
        return [x for value in payload.values() for x in _finite_numbers(value)]
    if isinstance(payload, (list, tuple)):
        return [x for value in payload for x in _finite_numbers(value)]
    return []


@pytest.fixture(autouse=True)
def _headless_matplotlib():
    import matplotlib

    previous = matplotlib.get_backend()
    matplotlib.use("Agg", force=True)
    try:
        yield
    finally:
        import matplotlib.pyplot as plt

        plt.close("all")
        with contextlib.suppress(Exception):
            matplotlib.use(previous, force=True)


#: Gallery runs over 60 s on a hosted runner (16: with its full drive-free
#: spectrum); they run in the slow tier.
SLOW_EXAMPLES = {
    "01_linear_tokamak/run.py",
    "05_kinetic_electrons/run.py",
    "16_mirror_hybrid/run.py",
}


@pytest.mark.parametrize(
    "relative",
    [
        pytest.param(relative, marks=pytest.mark.slow)
        if relative in SLOW_EXAMPLES
        else relative
        for relative in sorted(SMOKE_OUTPUTS)
    ],
)
def test_gallery_example_runs_and_writes_outputs(relative, tmp_path, monkeypatch):
    reason = _skip_reason(relative)
    if reason:
        pytest.skip(f"{relative}: {reason}")
    path = EXAMPLES / relative
    source = _with_knobs(
        path.read_text(encoding="utf-8"), SMOKE_KNOBS.get(relative, {}), relative
    )
    monkeypatch.chdir(tmp_path)
    # The script finds case.toml and ../vmec through __file__, so the edited
    # source runs under its original path.
    code = compile(source, str(path), "exec")
    namespace = {"__name__": "__gallery_smoke__", "__file__": str(path)}
    exec(code, namespace)

    summary_name, figure_name = SMOKE_OUTPUTS[relative]
    output = tmp_path / "outputs" / path.parent.name
    summary = json.loads((output / summary_name).read_text(encoding="utf-8"))
    numbers = _finite_numbers(summary)
    assert numbers, f"{relative} wrote a summary with no numbers"
    assert all(math.isfinite(x) for x in numbers), f"{relative} wrote non-finite values"
    figure = output / figure_name
    assert figure.is_file() and figure.stat().st_size > 10_000, (
        f"{relative} wrote no figure"
    )
    if relative == "02_linear_stellarator/run.py":
        assert summary["qa_ky"] == [0.6] and len(summary["gamma"]) == 2
        assert {len(gamma) for gamma in summary["qa_gamma"].values()} == {1}
    if relative == "10_vmex_optimization/run.py":
        # The autodiff Jacobian column matches central differences and the
        # optimizer step lowers the growth rate.
        assert summary["fd_relative_error"] < 1.0e-5
        assert summary["growth_rate_sum"][1] < summary["growth_rate_sum"][0]
    if relative == "16_mirror_hybrid/run.py":
        _assert_drive_free_floor(namespace, summary)


def _assert_drive_free_floor(namespace, summary):
    """The same operator with no gradients has no mode above 1% of gamma.

    A Krylov solve cannot certify a spectrum with nothing unstable in it, so the
    floor is the largest real part of the full spectrum of the deck's operator.
    """

    import numpy as np

    from gkx.objectives.core import solver_linear_operator_matrix_from_geometry
    from gkx.runtime import build_runtime_linear_params, build_runtime_linear_terms

    case, line = namespace["case"], namespace["line"]
    free = case.replace(species=[replace(case.species[0], tprim=0.0, fprim=0.0)])
    for ky, gamma in zip(summary["ky"], summary["gamma"]):
        matrix = solver_linear_operator_matrix_from_geometry(
            line,
            selected_ky_index=round(ky * case.grid.y0),
            n_laguerre=case.run.Nl,
            n_hermite=case.run.Nm,
            ny=case.grid.Ny,
            ly=2 * np.pi * case.grid.y0,
            params_linear=build_runtime_linear_params(free, Nm=case.run.Nm, geom=line),
            terms=build_runtime_linear_terms(free),
        )
        floor = np.linalg.eigvals(np.asarray(matrix)).real.max()
        assert floor < 0.01 * gamma, (ky, floor, gamma)


def test_every_gallery_script_is_smoked_or_skipped_with_a_reason():
    scripts = set(_gallery_scripts())
    classified = set(SMOKE_OUTPUTS) | set(SMOKE_SKIPS)
    assert scripts - classified == set(), (
        "new gallery scripts need a smoke entry or a skip reason"
    )
    assert classified - scripts == set(), "registry names scripts that no longer exist"
    assert set(SMOKE_KNOBS) <= set(SMOKE_OUTPUTS)


def test_gallery_layout_matches_the_numbered_groups():
    assert GROUPS == [
        "01_linear_tokamak",
        "02_linear_stellarator",
        "03_nonlinear_tokamak",
        "04_nonlinear_stellarator",
        "05_kinetic_electrons",
        "06_electromagnetic",
        "07_collisions",
        "08_quasilinear",
        "09_autodiff",
        "10_vmex_optimization",
        "11_parallel_scan",
        "12_restart_and_analysis",
        "13_advanced_time_stepping",
        "14_zonal_flows",
        "15_mirror",
        "16_mirror_hybrid",
        "17_open_field_line",
        "18_open_mirror",
    ]
    extra = {p.name for p in EXAMPLES.iterdir() if p.is_dir()} - set(GROUPS)
    # vmec/ holds the shared VMEC input decks, reference_inputs/ the every-key decks;
    # outputs/ is a user's run directory.
    assert extra <= {"vmec", "reference_inputs", "outputs", "__pycache__"}
    for group in GROUPS:
        assert (EXAMPLES / group / "run.py").is_file(), group
    index = (EXAMPLES / "README.md").read_text(encoding="utf-8")
    for group in GROUPS:
        assert f"{group}/" in index, f"examples/README.md does not list {group}"


@pytest.mark.parametrize("relative", _gallery_scripts())
def test_gallery_script_follows_the_example_style(relative):
    text = (EXAMPLES / relative).read_text(encoding="utf-8")
    tree = ast.parse(text)
    assert ast.get_docstring(tree), (
        f"{relative} needs a module docstring with runtime and device"
    )
    assert "argparse" not in text and "sys.argv" not in text
    names = {
        t.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert "OUTPUT" in names, f"{relative} needs an OUTPUT constant"
    functions = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert not functions & {"main", "_main"}, f"{relative} defines a main()"
    assert not any(
        isinstance(node, ast.If) and "__main__" in ast.dump(node.test)
        for node in tree.body
    ), f"{relative} hides its run behind a __main__ guard"
