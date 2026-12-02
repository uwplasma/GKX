"""Cyclone base case, linear growth rates, against the four-code record.

Reference: ``tests/data/four_code_linear.json`` (GX, GS2 and stella runs of the repository owner, inputs in
``tests/data/four_code/``; provenance in ``tests/data/PROVENANCE.md``). The case is the circular Miller Cyclone
base case, r/a = 0.5, q = 1.4, s_hat = 0.8, R/a = 2.77778, a/L_T = 2.49, a/L_n = 0.8, T_i = T_e, with the decks
``benchmarks/cases/cyclone_miller_linear.toml`` (adiabatic electrons) and ``cyclone_miller_kinetic_linear.toml``
(kinetic electrons, m_e/m_i = 1/3670).

Units. GKX and GX use v_th = sqrt(T/m) and lengths in a. GS2 and stella use v_th = sqrt(2T/m), so their
k_y, gamma and omega are in different units: k_y(GKX) = k_y(code) / sqrt(2) and gamma(GKX) = gamma(code) * sqrt(2),
likewise omega (plan section 6.2). The stored GS2 and stella rows are already converted (``meta.units``); the
conversion is checked here on the inputs (``aky`` of the GS2 and stella inputs is sqrt(2) times the k_y of the
row) and by hand on one raw number: the GS2 kinetic-electron run at k_y = 0.3 wrote (omega, gamma) =
(0.15626, 0.16611) in its own units, and 0.16611 * sqrt(2) = 0.23492, the stored GS2 gamma.

Sign. omega > 0 is the ion diamagnetic direction at k_y > 0 in all four codes (plan section 6.3); the tests assert
the sign of every stored and computed omega.

Resolution of the pull-request point. (Nl, Nm) = (12, 24) against (12, 48) at k_y = 0.3, Nz = 96, float64,
Krylov: see ``test_the_pull_request_point_is_resolved_to_the_stated_tolerance`` for the measured difference.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

from support.paths import REPO_ROOT, TESTS_ROOT

DATA = TESTS_ROOT / "data"
INPUTS = DATA / "four_code"
AD_DECK = REPO_ROOT / "benchmarks" / "cases" / "cyclone_miller_linear.toml"
KE_DECK = REPO_ROOT / "benchmarks" / "cases" / "cyclone_miller_kinetic_linear.toml"
SQRT2 = math.sqrt(2.0)


@lru_cache(maxsize=1)
def _record() -> dict[str, Any]:
    return json.loads((DATA / "four_code_linear.json").read_text(encoding="utf-8"))


def _reference(case: str, code: str, ky: float) -> tuple[float, float]:
    """(gamma, omega) of ``code`` at ``ky`` in GKX units, from the record."""

    rows = _record()["linear"][case]["codes"][code]
    index = [abs(k - ky) < 1e-9 for k in rows["ky"]].index(True)
    return rows["gamma"][index], rows["omega"][index]


def _solve(deck: Path, ky: float, Nl: int, Nm: int, **grid: int):
    """Krylov eigenvalue of the deck's mode ``ky``; ``grid`` overrides ``ntheta``/``nperiod``.

    ``method="adaptive"``: the default ``auto`` route takes the Hermite-banded direct shift-invert, which
    returns the same eigenvalue to 1e-14 but on a CPU spends 5 to 6 times longer (measured at (12, 24), Nz = 96:
    328 s against 58 s on the laptop, 516 s against 117 s on the workstation), nearly all of it in the
    complex64 block factorization.
    """

    from gkx.workflows.runtime.toml import load_runtime_from_toml
    from gkx.runtime import run_runtime_linear
    from gkx.solvers.linear.krylov import KrylovConfig

    cfg, _ = load_runtime_from_toml(deck)
    if grid:
        g = replace(cfg.grid, **grid)
        nz = g.ntheta * (2 * g.nperiod - 1)
        cfg = replace(cfg, grid=replace(g, Nz=nz))
    return run_runtime_linear(
        cfg,
        ky_target=ky,
        Nl=Nl,
        Nm=Nm,
        solver="krylov",
        krylov_cfg=KrylovConfig(method="adaptive"),
    )


def _compare(
    case: str,
    code: str,
    kys: tuple[float, ...],
    gkx: dict[float, Any],
    tol_gamma: float,
    tol_omega: float | None,
) -> list[str]:
    """One line per k_y, ``GKX | reference | relative difference``; the lines that miss a tolerance."""

    failures, table = [], []
    for ky in kys:
        g, w = gkx[ky].gamma, gkx[ky].omega
        rg, rw = _reference(case, code, ky)
        dg, dw = g / rg - 1.0, w / rw - 1.0
        table.append(
            f"{code} ky={ky:.1f} gamma {g:.6f} | {rg:.5f} | {dg:+.3%}   omega {w:.6f} | {rw:.5f} | {dw:+.3%}"
        )
        if abs(dg) > tol_gamma or (tol_omega is not None and abs(dw) > tol_omega):
            failures.append(table[-1])
    print("\n".join(table))
    return failures


# ---- inputs of the four codes describe the problem of the decks --------------------------------------------


def _namelist(path: Path) -> dict[str, dict[str, Any]]:
    """Fortran namelist (GS2, stella) as {group: {key: value}}."""

    groups: dict[str, dict[str, Any]] = {}
    group = ""
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("!")[0].strip()
        if line.startswith("&"):
            group = line[1:].lower()
            groups[group] = {}
        elif "=" in line and group:
            key, value = (s.strip() for s in line.split("=", 1))
            value = value.strip('"')
            try:
                groups[group][key.lower()] = float(value)
            except ValueError:
                groups[group][key.lower()] = value
    return groups


def _toml(path: Path) -> dict[str, Any]:
    import tomllib

    return tomllib.loads(path.read_text(encoding="utf-8"))


def _gx_species(gx: dict[str, Any]) -> list[dict[str, float]]:
    s = gx["species"]
    n = gx["Dimensions"]["nspecies"]
    return [
        {k: s[k][i] for k in ("z", "mass", "tprim", "fprim", "temp", "dens")}
        for i in range(n)
    ]


@pytest.mark.parametrize(
    ("case", "deck", "gx", "gs2", "stella"),
    [
        (
            "cyclone_ad",
            AD_DECK,
            "gx_ad_ky0.3.in",
            "gs2_ad_ky0.3.in",
            "stella_ad_ky0.3.in",
        ),
        ("cyclone_ke", KE_DECK, "gx_ke.in", "gs2_ke_ky0.3.in", "stella_ke_ky0.3.in"),
    ],
)
def test_the_inputs_of_the_four_codes_describe_the_problem_of_the_deck(
    case, deck, gx, gs2, stella
) -> None:
    """Same species and geometry in every input; the k_y and mass of each code as the record states them."""

    from gkx.workflows.runtime.toml import load_runtime_from_toml

    _, data = load_runtime_from_toml(deck)
    geo = data["geometry"]
    species = data["species"]
    gx_in, gs2_in, st_in = (
        _toml(INPUTS / gx),
        _namelist(INPUTS / gs2),
        _namelist(INPUTS / stella),
    )

    # Geometry: the same circular Miller flux surface in all four.
    gx_geo = gx_in["Geometry"]
    gs2_geo, st_geo = gs2_in["theta_grid_parameters"], st_in["geometry_miller"]
    for want, got in (
        (geo["rhoc"], (gx_geo["rhoc"], gs2_geo["rhoc"], st_geo["rhoc"])),
        (geo["q"], (gx_geo["qinp"], gs2_geo["qinp"], st_geo["qinp"])),
        (geo["s_hat"], (gx_geo["shat"], gs2_geo["shat"], st_geo["shat"])),
        (geo["R0"], (gx_geo["Rmaj"], gs2_geo["rmaj"], st_geo["rmaj"])),
        (geo["R_geo"], (gx_geo["R_geo"], gs2_geo["r_geo"], st_geo["rgeo"])),
    ):
        assert got == (want,) * 3

    # Species: gradients and temperatures equal; the electron mass as written in each input.
    others = [
        _gx_species(gx_in),
        [gs2_in[f"species_parameters_{i + 1}"] for i in range(len(species))],
        [st_in[f"species_parameters_{i + 1}"] for i in range(len(species))],
    ]
    for code_species in others:
        assert len(code_species) == len(species)
        for mine, theirs in zip(species, code_species, strict=True):
            assert theirs["tprim"] == mine["tprim"] and theirs["fprim"] == mine["fprim"]
            assert theirs["temp"] == mine["temperature"]
            assert theirs["z"] == mine["charge"]
            # GX writes 2.7e-4 for the electron mass; GKX, GS2 and stella 1/3670 = 2.7248e-4.
            assert theirs["mass"] == pytest.approx(mine["mass"], rel=0.01)
    assert (len(species) == 2) == (case == "cyclone_ke")

    # k_y: GS2 and stella inputs hold sqrt(2) times the k_y of the record's third row (0.3); GX holds k_y itself.
    assert gs2_in["kt_grids_single_parameters"]["aky"] == pytest.approx(
        0.3 * SQRT2, abs=1e-9
    )
    assert st_in["kxky_grid_range"]["aky_min"] == pytest.approx(0.3 * SQRT2, abs=1e-9)
    assert st_in["kxky_grid_range"]["aky_max"] == st_in["kxky_grid_range"]["aky_min"]
    assert 1.0 / gx_in["Domain"]["y0"] == pytest.approx(
        0.3 if case == "cyclone_ad" else 0.1
    )

    # Adiabatic: one kinetic species plus a Boltzmann electron at T_i/T_e = 1 in GX; kinetic: two species.
    if case == "cyclone_ad":
        assert gx_in["Boltzmann"]["tau_fac"] == 1.0
        assert (
            data["physics"]["adiabatic_electrons"] and data["physics"]["tau_e"] == 1.0
        )
    else:
        assert not data["physics"]["adiabatic_electrons"]


def test_every_stored_frequency_is_in_the_ion_direction() -> None:
    """omega > 0 for k_y > 0 in GKX, GX, GS2 and stella (plan section 6.3), in every stored cyclone row."""

    for case in ("cyclone_ad", "cyclone_ke"):
        for code, rows in _record()["linear"][case]["codes"].items():
            assert all(w > 0 for w in rows["omega"]), (case, code)
            assert all(g > 0 for g in rows["gamma"]), (case, code)


# ---- pull-request tier: one point --------------------------------------------------------------------------


def test_the_pull_request_point_is_resolved_to_the_stated_tolerance() -> None:
    """k_y = 0.3, adiabatic, (Nl, Nm) = (12, 24), Nz = 96, Krylov, against GX 0.12546 at 3%.

    Measured resolution error of this point (float64, workstation, 2026-12-01): (12, 24) gives gamma = 0.125462,
    omega = 0.218300; (12, 48) gives 0.125466 and 0.218185, a difference of 0.003% in gamma and 0.05% in omega,
    far under the 2% above which the point would move to the slow tier. GX at its (12, 48) is 0.12546 and 0.21818.
    The tolerance is the plan's 3%; the measured distance to GX is 0.005% in gamma and 0.05% in omega. Agreement
    at equal (Nl, Nm) is not convergence: gamma(12, 48) -> (24, 48) moves by +0.29% and omega by -0.9%.
    """

    result = _solve(AD_DECK, 0.3, 12, 24)
    gx_gamma, gx_omega = _reference("cyclone_ad", "GX", 0.3)
    assert gx_gamma == 0.12546
    assert result.omega > 0.0
    print(
        f"GKX {result.gamma:.5f} | GX {gx_gamma:.5f} | {result.gamma / gx_gamma - 1.0:+.2%}"
    )
    assert result.gamma == pytest.approx(gx_gamma, rel=0.03)
    assert result.omega == pytest.approx(gx_omega, rel=0.03)


# ---- nightly: the scans, one k_y per test so that each point can be run, timed and fail alone ---------------

AD_KY = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
KE_KY = (0.2, 0.3, 0.4, 0.5, 0.6)
#: The kinetic-electron point costs 19.5 min per k_y on an RTX A4000 in float64 and more than 50 min on the
#: laptop CPU (it did not finish), against 1.5 to 5 min for an adiabatic point. Plan step 2.9: when the scan does
#: not fit the nightly budget it runs manually; set ``GKX_RUN_MANUAL=1``.
MANUAL = pytest.mark.skipif(
    os.environ.get("GKX_RUN_MANUAL") != "1",
    reason="manual: 20 to 50+ min per k_y; run with GKX_RUN_MANUAL=1",
)


LOW_KY_REASON = (
    "GKX (12, 48) is under-resolved in Nl at k_y = 0.1: gamma = 0.03066, 0.03288, 0.03224 at Nl = 12, 16, 24 "
    "(Nm = 48, Nz = 96). GS2 and stella, converged in their own resolution ladders, give 0.03233 and 0.03219: "
    "GKX is 5.2% and 4.8% below them at Nl = 12, and 0.3% below GS2 and 0.2% above stella at Nl = 24. GX at "
    "(12, 48) has the same truncation (0.03074)."
)


@pytest.mark.slow
@pytest.mark.parametrize("ky", AD_KY)
def test_the_adiabatic_scan_matches_gx_gs2_and_stella(
    ky: float, request: pytest.FixtureRequest
) -> None:
    """(12, 48), Nz = 96: GX 1% in gamma and omega, GS2 and stella 5% in gamma (omega is printed).

    At k_y = 0.1 the GS2 and stella comparison misses by 5.2% (GS2) and passes by 0.3% (stella) because of the
    truncation named in ``LOW_KY_REASON``; that comparison is a strict expected failure, and
    ``test_the_lowest_ky_converges_to_gs2_and_stella`` shows the agreement at (24, 48). GX is still asserted.
    """

    gkx = {ky: _solve(AD_DECK, ky, 12, 48)}
    assert gkx[ky].omega > 0.0
    gx = _compare("cyclone_ad", "GX", (ky,), gkx, 0.01, 0.01)
    assert not gx, "\n".join(gx)
    others = _compare("cyclone_ad", "GS2", (ky,), gkx, 0.05, None) + _compare(
        "cyclone_ad", "stella", (ky,), gkx, 0.05, None
    )
    if ky == 0.1:
        request.applymarker(pytest.mark.xfail(strict=True, reason=LOW_KY_REASON))
    assert not others, "\n".join(others)


@pytest.mark.slow
def test_the_lowest_ky_converges_to_gs2_and_stella() -> None:
    """k_y = 0.1 at (24, 48), Nz = 96: GS2 and stella 5% in gamma, as for the other k_y.

    Measured: gamma = 0.032240 against GS2 0.03233 (-0.28%) and stella 0.03219 (+0.16%). The change from
    Nl = 16 (0.03288) is 2%, so this is agreement, not a convergence proof.
    """

    gkx = {0.1: _solve(AD_DECK, 0.1, 24, 48)}
    failures = _compare("cyclone_ad", "GS2", (0.1,), gkx, 0.05, None) + _compare(
        "cyclone_ad", "stella", (0.1,), gkx, 0.05, None
    )
    assert not failures, "\n".join(failures)


@pytest.mark.slow
@MANUAL
@pytest.mark.parametrize("ky", KE_KY)
def test_the_kinetic_electron_scan_matches_gx_stella_and_gs2(ky: float) -> None:
    """(12, 48) per species, Nz = 96: GX 1%, stella 6% in gamma, GS2 5% in gamma only.

    GS2 omega is not asserted: GKX / GS2 - 1 is +1.5% to +16.2% (+7.5% at k_y = 0.3) with no known
    cause (plan step 2.20); the stored values are printed.

    Measured on an RTX A4000 in float64, 2026-12-01 (GKX / reference - 1): GX within 0.06% in gamma and 0.35% in
    omega at every k_y; stella +1.8% to +3.3% for k_y = 0.2 to 0.5; GS2 -1.3% to +4.8% in gamma. At k_y = 0.6
    GKX is 6.03% above stella, over the 6% of the plan by 0.03 points; no cause is identified, so the
    assertion is left as the plan states it and that point fails when run.
    """

    gkx = {ky: _solve(KE_DECK, ky, 12, 48)}
    assert gkx[ky].omega > 0.0
    failures = (
        _compare("cyclone_ke", "GX", (ky,), gkx, 0.01, 0.01)
        + _compare("cyclone_ke", "stella", (ky,), gkx, 0.06, None)
        + _compare("cyclone_ke", "GS2", (ky,), gkx, 0.05, None)
    )
    assert not failures, "\n".join(failures)
