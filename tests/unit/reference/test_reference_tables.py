"""Reference tables: every file has provenance, every constant a citation, units are stated.

Source of the checks: plan step 2.2 (sections 6.7 and 10.2). Pull-request tier, no JAX.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from support.literature import Published, all_published, theta_xc06
from support.paths import REPO_ROOT, TESTS_ROOT

DATA = TESTS_ROOT / "data"
GX_UNITS_PREFIX = "GX/GKX: v_th = sqrt(T/m), lengths in a"
FIGURE_JSON = REPO_ROOT / "docs" / "figures" / "four_code_comparison.json"


def _walk_numbers(node):
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk_numbers(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk_numbers(v)
    elif isinstance(node, (int, float)) and not isinstance(node, bool):
        yield node


def _load(path: Path):
    def reject(token: str):
        raise ValueError(f"{path.name}: non-finite number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _check_units(name: str, data: dict) -> str:
    units = data.get("meta", {}).get("units")
    assert isinstance(units, str) and units.strip(), (
        f"{name}: missing or empty meta.units (plan section 6.7 requires a units field)"
    )
    return units


def test_every_data_file_is_named_in_the_provenance_file() -> None:
    text = (DATA / "PROVENANCE.md").read_text(encoding="utf-8")
    files = [p for p in DATA.rglob("*") if p.is_file() and p.name != "PROVENANCE.md"]
    assert files, "tests/data holds no data file"
    missing = [p.relative_to(DATA).as_posix() for p in files if p.name not in text]
    assert not missing, f"tests/data files without a PROVENANCE.md entry: {missing}"


def test_every_literature_constant_has_a_citation_and_a_finite_value() -> None:
    constants = all_published()
    assert len(constants) >= 20
    for key, p in constants.items():
        assert isinstance(p, Published), key
        assert p.citation.strip(), f"{key}: empty citation"
        assert p.units.strip(), f"{key}: empty units"
        assert math.isfinite(p.value), f"{key}: non-finite value"
        assert p.kind in {"table", "equation", "text", "figure"}, key
        if p.kind == "figure":
            assert p.uncertainty is not None, (
                f"{key}: figure reading without uncertainty"
            )
        if p.uncertainty is not None:
            assert math.isfinite(p.uncertainty) and p.uncertainty >= 0.0, key


def test_literature_constants_reproduce_the_published_derived_numbers() -> None:
    # Xiao and Catto (2006) Eq. (16) at q = 1.4, eps = 0.18, k rho_p = 0.39: 0.1068 (plan T5).
    eps, q, krp = 0.18, 1.4, 0.39
    assert 1.0 / (1.0 + q**2 * theta_xc06(eps, krp) / eps**2) == pytest.approx(
        0.1068, abs=5e-4
    )


def test_four_code_linear_file_has_units_and_finite_numbers() -> None:
    data = _load(DATA / "four_code_linear.json")
    assert {"meta", "linear", "em"} <= data.keys()
    assert {"versions", "problem", "units"} <= data["meta"].keys()
    assert _check_units("four_code_linear.json", data).startswith(GX_UNITS_PREFIX)
    numbers = list(_walk_numbers(data))
    assert len(numbers) > 100
    assert all(math.isfinite(x) for x in numbers)


def test_four_code_extract_equals_the_figure_json_sections() -> None:
    if not FIGURE_JSON.exists():  # F.3 moves the figure file out of the tree
        pytest.skip("docs/figures/four_code_comparison.json no longer in the tree")
    figure = json.loads(FIGURE_JSON.read_text(encoding="utf-8"))
    extract = _load(DATA / "four_code_linear.json")
    assert extract["linear"] == figure["linear"]
    assert extract["em"] == figure["em"]
    for key in ("units", "problem", "versions", "date"):
        assert extract["meta"][key] == figure["meta"][key]


def test_gonzalez_jerez_file_has_units() -> None:
    path = DATA / "gonzalez_jerez_2022.json"
    if not path.exists():
        pytest.skip(
            "gonzalez_jerez_2022.json not added: licence of the supplementary data "
            "unstated, owner decision pending (tests/data/PROVENANCE.md)"
        )
    units = _check_units(path.name, _load(path))
    assert "sqrt(2T/m)" in units


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_loader_rejects_non_finite_numbers(tmp_path, bad) -> None:
    path = tmp_path / "x.json"
    path.write_text(
        '{"meta": {"units": "u"}, "v": [1.0, ' + bad + "]}", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="non-finite"):
        _load(path)


def test_missing_units_field_fails_with_a_clear_message() -> None:
    with pytest.raises(AssertionError, match="missing or empty meta.units"):
        _check_units("x.json", {"meta": {}})
    with pytest.raises(AssertionError, match="missing or empty meta.units"):
        _check_units("x.json", {"meta": {"units": "  "}})
