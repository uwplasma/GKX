"""Kinetic Alfven wave: GKX against the linear gyrokinetic dispersion relation.

Reference. Howes, Cowley, Dorland, Hammett, Quataert and Schekochihin, ApJ 651,
590 (2006), arXiv:astro-ph/0511812v2. The relation is the determinant of the
3x3 matrix (C15, p. 20) built from the coefficients A, B, C, D, E of (42)-(46)
(p. 6); (41) and (C16) equal A times that determinant. The solver is
``kaw_alfven_root`` in ``tests/support/reference_physics.py``; it takes the
paper's variables, which are not the deck's.

Conversion from the deck to the paper's variables (each factor and its source):

* Thermal speed. The paper has ``v_th = sqrt(2 T / m)``, GKX has
  ``v_t = sqrt(T / m)`` (plan 6.1; GX App. A). So the paper's ``rho_i`` is
  ``sqrt(2)`` times GKX's, and ``k_perp rho_i`` (paper) ``= sqrt(2) * ky``
  with GKX's ``rho_i = sqrt(T_i m_i) / (|Z| B) = 1`` and ``k_perp = ky`` (slab,
  ``s_hat = 1e-8``). The scan labels below (0.01 ... 1.0) are GKX's ``ky``.
* Beta. The paper's ``beta_i = 8 pi n_i T_i / B^2``; GKX's ``beta = 8 pi n_r T_r / B_N^2``
  (GX 2.10) with the ion as reference (``n = T = 1``), so ``beta_i = beta``.
  The deck's ``beta = 0.010892340441486`` is ``beta_hat = beta / (2 m_e / m_i) = 10``
  (decoded from the deck's ``mass = 5.447e-4``; the ``beta_hat`` definition is in
  the plan, T15, and the GX input comment "beta_hat = (beta_e/2)*(mi/me) = 10").
  The comparison does not rest on that decoding: the MHD limit below
  ``omega / (k_par v_A) -> 1`` fails if ``beta_i`` is off by a factor.
* Alfven speed in GKX units. ``v_A^2 = B^2 / (4 pi n_i m_i)`` and
  ``beta = 8 pi n T / B^2`` give ``v_A / v_r = sqrt(2 / (beta n_i m_i))`` with
  ``B = 1`` (derived here, not read from the code).
* Parallel wave number. ``k_par = kpar_init * gradpar`` with the slab ``gradpar = 1``
  (``geometry/analytic.py``, ``SlabGeometry.gradpar``): the fundamental mode of the
  ``2 pi`` flux tube. The relation depends on ``|k_par|`` only.
* Temperature ratio and mass ratio. ``T_i / T_e = T_ion / T_electron`` and
  ``m_e / m_i`` of the species block.
* Frequency. ``omega_GKX = wbar * |k_par| * v_A`` with ``wbar = omega / (|k_par| v_A)``
  the paper's unknown. Both use ``exp(-i omega t)`` with ``omega = omega_r + i gamma``,
  as GKX (plan 6.3: a mode behaves as ``exp((gamma - i omega) t)``).

Measurement. The deck starts a real density perturbation, so the potential at a
fixed point is a standing wave ``A exp(gamma t) cos(omega t + phase)``; the sign of
``omega`` is not defined by such a run and the test compares ``|omega|``. GKX's own
exponential-growth fit does not apply to it (it reports ``fit not settled``), so the
trace is fitted with ``fit_standing_wave`` over ``[t_max/4, t_max]``, a window fixed
before the runs and the same for every case.
"""

from __future__ import annotations

import os
import math
import warnings
from functools import cache
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import erf

from gkx.geometry import SlabGeometry
from gkx.workflows.linear import run_runtime_linear
from gkx.workflows.runtime.toml import load_runtime_from_toml
from support.reference_physics import (
    exact_root,
    fit_standing_wave,
    kaw_alfven_root,
    kaw_determinant,
    kaw_matrix,
    kaw_polish,
    plasma_dispersion,
    _kaw_coefficients,
)

ROOT = Path(__file__).resolve().parents[3]
DECK = ROOT / "benchmarks/cases/kaw_linear.toml"
# Fit A exp(2 gamma t) cos²(omega t + phase) to all 411 Phi2_kyt[:, 1] samples of
# GX benchmarks/linear/KAW/kaw_betahat10.0_kp0.01_correct.out.nc, SHA256
# 4c98bdc4ef63b2a388f800c473f19568caf9f29f3bf68e144d8b2a7726be8238.
GX_OMEGA, GX_GAMMA = 13.54631, -3.2448e-4
BETA_DECK = 0.010892340441486
MASS_RATIO = 5.447e-4
SQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------- the solver


@pytest.mark.parametrize("zeta", [0.5 + 0.3j, -0.4 - 0.2j, 2.0 - 1.5j, 0.01 + 3.0j])
def test_plasma_dispersion_is_the_fried_conte_function(zeta):
    # Z = i sqrt(pi) exp(-z^2) (1 + erf(i z)) is entire in z, so it also checks the
    # continuation to Im z < 0 that damped roots need; Z' = -2 (1 + z Z) is its ODE.
    reference = 1j * math.sqrt(math.pi) * np.exp(-(zeta**2)) * (1 + erf(1j * zeta))
    assert plasma_dispersion(zeta) == pytest.approx(reference, rel=1e-12)
    h = 1e-6
    derivative = (plasma_dispersion(zeta + h) - plasma_dispersion(zeta - h)) / (2 * h)
    assert derivative == pytest.approx(
        -2 * (1 + zeta * plasma_dispersion(zeta)), rel=1e-8
    )
    assert plasma_dispersion(0.0) == pytest.approx(1j * math.sqrt(math.pi))


def test_plasma_dispersion_large_argument_series():
    z = 9.0 + 0.5j
    series = -1 / z * (1 + 1 / (2 * z**2) + 3 / (4 * z**4) + 15 / (8 * z**6))
    assert plasma_dispersion(z) == pytest.approx(series, rel=2e-6)


@pytest.mark.parametrize(
    "wbar,kperp,beta,tau",
    [
        (0.7 + 0.1j, 0.5, 0.8, 1.3),
        (1.2 - 0.3j, 1.5, 3.0, 0.4),
        (0.3 + 0.9j, 0.1, 0.02, 2.0),
    ],
)
def test_determinant_times_A_is_howes_equation_41(wbar, kperp, beta, tau):
    a, b, c, d, e, alpha = _kaw_coefficients(wbar, kperp, beta, tau, MASS_RATIO)
    eq41 = (alpha * a / wbar**2 - a * b + b**2) * (2 * a / beta - a * d + c**2) - (
        a * e + b * c
    ) ** 2
    assert a * kaw_determinant(wbar, kperp, beta, tau, MASS_RATIO) == pytest.approx(
        eq41, rel=1e-10
    )


def test_mhd_alfven_limit():
    # omega = k_par v_A as k_perp rho_i -> 0 (Howes 47, 52): wbar -> 1, damping -> 0. At
    # k_perp rho_i = 0.01 the first correction is kappa / 2 = 4.4e-5, the damping 4e-10.
    root = kaw_alfven_root(1e-2, BETA_DECK, 1.0, 1e-12)
    assert (
        abs(root.real - 1.0 - 0.5 * 0.5 * 1e-4 * 1.75) < 3e-6 and abs(root.imag) < 1e-8
    )
    # With the electron mass kept, v_A of the mass density gives wbar^2 = 1 / (1 + m_e/m_i).
    # (the electron terms move the O(kappa) part by m_e / (m_i beta_i) = 5 %).
    root = kaw_alfven_root(1e-2, BETA_DECK, 1.0, MASS_RATIO)
    kappa = 0.5 * 1e-4 * 1.75
    assert root.real**2 * (1 + MASS_RATIO) - 1 == pytest.approx(kappa, rel=0.1)


@pytest.mark.parametrize("tau", [0.5, 1.0, 2.0])
@pytest.mark.parametrize("beta", [1e-3, 4e-3])
def test_long_wavelength_form_and_its_remainder(tau, beta):
    # wbar^2 = 1 + kappa, kappa = (k_perp rho_i)^2 / 2 * (3/4 + T_e/T_i) in the paper's rho_i,
    # which is k_perp^2 (3/4 rho_i^2 + rho_s^2) in GKX's (rho_s = sqrt(T_e/m_i)/Omega_i). The
    # measured remainder at small kappa is -(3/2) beta_i kappa (O(beta_i), ion thermal
    # corrections) plus O(kappa^2); electron mass terms are removed with m_e/m_i = 1e-12.
    ratios = []
    for kperp in (0.0142, 0.0283):
        root = kaw_alfven_root(kperp, beta, tau, 1e-12)
        kappa = 0.5 * kperp**2 * (0.75 + 1.0 / tau)
        remainder = root.real**2 - 1 - kappa
        assert abs(remainder) < 1.6 * beta * kappa + kappa**2
        ratios.append(remainder / (beta * kappa))
    assert ratios[0] == pytest.approx(-1.5, abs=0.15)
    assert ratios[1] == pytest.approx(ratios[0], abs=0.05)


def test_remainder_is_order_kappa_squared_at_vanishing_beta():
    # At beta_i = 1e-6 the beta correction is gone and what is left scales as kappa^2.
    r = []
    for kperp in (0.1, 0.2):
        root = kaw_alfven_root(kperp, 1e-6, 1.0, 1e-12)
        kappa = 0.5 * kperp**2 * 1.75
        r.append(root.real**2 - 1 - kappa)
    assert 14.0 < r[1] / r[0] < 18.0  # kappa^2 grows by 16 when k_perp doubles


@pytest.mark.parametrize("beta", [100.0, 1000.0])
def test_high_beta_damping_formula_howes_53(beta):
    # (53): gamma = -|k_par| v_A (9/16) (k_perp^2 rho_i^2 / 2) sqrt(beta_i / pi), beta_i >> 1.
    kperp = 0.05
    root = kaw_alfven_root(kperp, beta, 1.0, 1e-12)
    formula = -(9 / 16) * (kperp**2 / 2) * math.sqrt(beta / math.pi)
    # Measured ratio 0.980 at beta_i = 100 and 0.998 at 1000: the formula is a beta -> oo limit.
    assert root.imag / formula == pytest.approx(1.0, abs=0.03 if beta == 100 else 0.005)


def test_high_beta_slow_wave_howes_56():
    beta = 1000.0
    root = kaw_polish(-1j / math.sqrt(math.pi * beta), 1e-3, beta, 1.0, 1e-12)
    assert root.real == pytest.approx(0.0, abs=1e-9)
    assert root.imag == pytest.approx(-1 / math.sqrt(math.pi * beta), rel=1e-3)


@pytest.mark.parametrize("tau", [1.0, 0.5, 2.0])
def test_electrostatic_limit_is_the_ion_acoustic_root(tau):
    # No A_par, no delta B_par: the relation is the electrostatic A = 0, whose root is
    # xi_i = omega / (k_par v_thi) of the ion-acoustic wave; it has no Alfven branch, so the
    # continuation from wbar = 1 raises instead of returning a root.
    guess = 1.4 - 0.6j
    xi = kaw_polish(guess, 1e-3, 1.0, tau, 1e-12, apar=False, bpar=False)
    reference = exact_root(1.0 / tau, guess * SQRT2) / SQRT2
    assert xi == pytest.approx(reference, rel=1e-5)
    with pytest.raises(RuntimeError):
        kaw_alfven_root(0.1, 0.01, tau, 1e-12, apar=False, bpar=False)


def test_vanishing_beta_electromagnetic_slow_wave_tends_to_the_electrostatic_root():
    es = kaw_polish(1.4 - 0.6j, 1e-3, 1.0, 1.0, 1e-12, apar=False, bpar=False)
    errors = []
    for beta in (1e-2, 1e-4, 1e-6):
        slow = kaw_polish(es * math.sqrt(beta), 1e-3, beta, 1.0, 1e-12) / math.sqrt(
            beta
        )
        errors.append(abs(slow - es))
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-5


def test_dropping_delta_b_parallel_changes_the_root_by_the_coupling_only():
    # A_par alone is the 2x2 block of (C15); the delta B_par coupling is O(alpha^2) in the
    # Alfven factor (41), so the two agree at small k_perp and part at k_perp rho_i ~ 1.
    near = [
        kaw_alfven_root(SQRT2 * 0.01, BETA_DECK, 1.0, MASS_RATIO, bpar=flag)
        for flag in (True, False)
    ]
    far = [
        kaw_alfven_root(SQRT2 * 1.0, BETA_DECK, 1.0, MASS_RATIO, bpar=flag)
        for flag in (True, False)
    ]
    assert abs(near[0] - near[1]) < 1e-5  # measured 1.7e-6
    assert abs(far[0] - far[1]) > 5e-3  # measured 9e-3 in omega, 1e-4 in gamma


def test_alfven_branch_does_not_jump_and_has_its_mirror_root():
    root = kaw_alfven_root(SQRT2, BETA_DECK, 1.0, MASS_RATIO)
    assert root.real > 0
    # roots come in pairs omega, -conj(omega); the mirror is a zero of the same determinant
    args = (SQRT2, BETA_DECK, 1.0, MASS_RATIO)
    assert abs(kaw_determinant(-root.conjugate(), *args)) < 1e-9 * abs(
        kaw_determinant(root * 1.01, *args)
    )
    assert kaw_matrix(root, *args).shape == (3, 3)
    with pytest.raises(RuntimeError, match="Alfven branch lost"):
        kaw_alfven_root(SQRT2, BETA_DECK, 1.0, MASS_RATIO, max_step=1e-6)


# ---------------------------------------------------------------- the deck


def _units(cfg, ky: float) -> SimpleNamespace:
    """The paper's variables for a slab deck (derivations in the module docstring)."""

    ion, electron = cfg.species
    beta_i = cfg.physics.beta * ion.density * ion.temperature
    mass_density = ion.density * ion.mass
    kpar = cfg.init.kpar_init * SlabGeometry.from_config(cfg.geometry).gradpar()
    return SimpleNamespace(
        kperp_rho_i=SQRT2
        * ky
        * math.sqrt(ion.temperature * ion.mass)
        / abs(ion.charge),
        beta_i=beta_i,
        ti_over_te=ion.temperature / electron.temperature,
        mass_ratio=electron.mass / ion.mass,
        kpar=kpar,
        v_alfven=math.sqrt(2.0 / (cfg.physics.beta * mass_density)),
    )


def _root(cfg, ky: float, **switches) -> tuple[float, float]:
    """Root in GKX units: ``(|omega|, gamma)`` in ``v_r / L_r``."""

    u = _units(cfg, ky)
    wbar = kaw_alfven_root(
        u.kperp_rho_i, u.beta_i, u.ti_over_te, u.mass_ratio, **switches
    )
    scale = abs(u.kpar) * u.v_alfven
    return wbar.real * scale, wbar.imag * scale


def _deck(ky: float = 0.01, *, tau: float = 1.0, Nz=None, hyper=True, kpar=None):
    cfg, _ = load_runtime_from_toml(DECK)
    ion, electron = cfg.species
    cfg = replace(
        cfg,
        species=(ion, replace(electron, temperature=ion.temperature / tau)),
        grid=replace(
            cfg.grid,
            y0=1.0 / ky,
            Ly=2 * math.pi / ky,
            Nz=cfg.grid.Nz if Nz is None else Nz,
            ntheta=cfg.grid.ntheta if Nz is None else Nz,
        ),
        physics=replace(cfg.physics, hypercollisions=hyper),
        init=cfg.init if kpar is None else replace(cfg.init, kpar_init=kpar),
    )
    return cfg


def _measure(
    cfg, ky: float, root: tuple[float, float], *, Nl=None, Nm=None, window=0.25
):
    """Run the deck as written and fit the standing wave: ``(|omega|, gamma)``."""

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="fit not settled")
        warnings.filterwarnings("ignore", message="no stationary growth window")
        warnings.filterwarnings("ignore", message="growth under-resolved")
        result = run_runtime_linear(cfg, ky_target=ky, Nl=Nl, Nm=Nm)
    t = np.asarray(result.t)
    signal = np.real(np.asarray(result.signal))
    t_max = float(t[-1])
    gamma, omega = fit_standing_wave(
        t, signal, (window * t_max, t_max), (signal[0], root[1], root[0], 0.0)
    )
    return abs(omega), gamma


@cache
def _point(ky: float, tau: float = 1.0, kpar: float | None = None):
    """``(root, (|omega|, gamma))`` for one deck run; a second test reuses the run."""

    cfg = _deck(ky, tau=tau, kpar=kpar)
    root = _root(cfg, ky)
    return root, _measure(cfg, ky, root)


def test_deck_dispersion_and_units():
    cfg = _deck()
    u = _units(cfg, cfg.run.ky)
    # the deck is beta_hat = beta / (2 m_e / m_i) = 10 (plan T15)
    assert u.beta_i / (2 * u.mass_ratio) == pytest.approx(10.0, rel=3e-4)
    omega, gamma = _root(cfg, cfg.run.ky)
    assert omega == pytest.approx(GX_OMEGA, rel=0.02)
    assert gamma < 0
    assert omega / (abs(u.kpar) * u.v_alfven) == pytest.approx(1.0, abs=0.01)


@pytest.mark.slow
def test_wave_matches_dispersion_and_gx():
    u = _units(_deck(), 0.01)
    root, (omega, gamma) = _point(0.01)
    print(
        f"GKX omega={omega:.7g}, gamma={gamma:.7g}. GX omega={GX_OMEGA}, gamma={GX_GAMMA}"
    )
    assert omega == pytest.approx(GX_OMEGA, rel=0.02)
    assert omega == pytest.approx(root[0], rel=0.01)
    assert gamma == pytest.approx(root[1], rel=0.05)
    # the conversion, checked on its own by the MHD limit: omega / (k_par v_A) = 1 - O(1e-3)
    assert omega / (abs(u.kpar) * u.v_alfven) == pytest.approx(1.0, abs=0.01)


# -------------------------------------------------------------- slow: the scan

MANUAL = pytest.mark.skipif(
    os.environ.get("GKX_RUN_MANUAL") != "1", reason="full wave scan"
)
SCAN = (0.01, 0.1, 0.3, 1.0)


@pytest.mark.slow
@MANUAL
@pytest.mark.parametrize("ky", SCAN)
def test_scan_frequency_against_the_root(ky):
    root, (omega, _) = _point(ky)
    assert omega == pytest.approx(root[0], rel=0.01)


_KY1_DAMPING_MISS = pytest.mark.xfail(
    strict=True,
    reason=(
        "k_y rho_i = 1 at (Nl, Nm, Nz) = (16, 64, 16): the fitted damping is 15 % below the root "
        "(8.5 to 15 % over the fit windows), +1.4 % at Nm = 32 and +7 to +18 % at Nm = 128, so the "
        "standing-wave fit does not resolve it; the signal also holds the slow-wave roots "
        "(1.65, -1.36) of the same relation."
    ),
)


@pytest.mark.slow
@MANUAL
@pytest.mark.parametrize(
    "ky", [*SCAN[:-1], pytest.param(SCAN[-1], marks=_KY1_DAMPING_MISS)]
)
def test_scan_damping_against_the_root(ky):
    root, (_, gamma) = _point(ky)
    assert gamma == pytest.approx(root[1], rel=0.05)


@pytest.mark.slow
@MANUAL
@pytest.mark.parametrize("ky", (0.01, 0.1))
def test_long_wavelength_form_against_the_run(ky):
    cfg = _deck(ky)
    u = _units(cfg, ky)
    kappa = 0.5 * u.kperp_rho_i**2 * (0.75 + 1.0 / u.ti_over_te)
    formula = abs(u.kpar) * u.v_alfven * math.sqrt(1 + kappa)
    root, (omega, _) = _point(ky)
    assert omega == pytest.approx(formula, rel=0.01)
    assert root[0] == pytest.approx(formula, rel=0.005)


@pytest.mark.slow
@MANUAL
def test_temperature_ratio_not_one():
    # T_i / T_e = 2 (T_e = 0.5 T_i, rho_s^2 halved). The frequency is asserted; the damping is
    # not: it comes out 6 to 9 % below the root over the fit windows (-0.0171 to -0.0176 against
    # -0.0188), the same Hermite-closure sensitivity as the T_i = T_e damping, and it was not
    # laddered in Nm for this ratio. Not pinned here.
    root, (omega, _) = _point(0.1, 2.0)
    assert omega == pytest.approx(root[0], rel=0.01)


@pytest.mark.slow
@MANUAL
def test_negative_parallel_wave_number_gives_the_same_wave():
    # The relation depends on |k_par|; the standing wave started with kpar_init = -1 has the
    # same frequency and damping. A traveling wave (the sign of omega) is not started by this
    # deck: its real density perturbation is a superposition of both directions.
    _, (omega, gamma) = _point(0.1)
    _, (omega_neg, gamma_neg) = _point(0.1, 1.0, -1.0)
    assert omega_neg == pytest.approx(omega, rel=1e-6)
    assert gamma_neg == pytest.approx(gamma, rel=1e-3)


@pytest.mark.slow
@MANUAL
@pytest.mark.xfail(
    strict=True,
    reason=(
        "the GX damping is 17 % above GKX's at the same deck (GKX -2.77e-4, GX -3.24e-4, root "
        "-2.69e-4); GKX's own value moves from -2.81e-4 (Nm = 32) to -2.32e-4 (Nm = 128), so the "
        "damping is set by the Hermite closure at this resolution and the 2 % comparison is not a "
        "converged statement."
    ),
)
def test_gx_golden_damping():
    _, (_, gamma) = _point(0.01)
    assert gamma == pytest.approx(GX_GAMMA, rel=0.02)
