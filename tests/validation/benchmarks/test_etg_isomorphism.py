r"""ETG-ITG isomorphism of the linear electrostatic equations.

Jenko, Dorland, Kotschenreuther, Rogers, Phys. Plasmas 7, 1904 (2000): the linear
electrostatic gyrokinetic equations for kinetic electrons with Boltzmann ions
(ETG) and for a kinetic ion with Boltzmann electrons (ITG) are the same equations
under a change of species names.  The test solves ``benchmarks/cases/etg_linear.toml``
and its ITG image and requires the eigenvalues to agree after the scaling below.

Mapping, derived from the normalized equations as the code assembles them.  A
species ``s`` has ``vth = sqrt(T/m)``, ``rho = sqrt(T m)/|Z|`` and ``tz = T/Z``
(``operators/linear/params.py``, ``build_linear_params``).  The terms of ``dG/dt`` are

* streaming and mirror: proportional to ``vth`` (``terms/linear_terms.py``,
  ``_streaming_ladder_rhs``; ``mirror_contribution``);
* the field drive of streaming: ``vth * Z/T * phi`` (``_streaming_field_drive``);
* curvature and grad-B drifts: ``i * tz * ky * (geometry)``
  (``curvature_gradb_contribution``);
* the diamagnetic drive: ``i * ky * (fprim + ...tprim) * J0 * phi`` with no charge
  or mass (``_diamagnetic_scalar_factors``, ``_laguerre_gradient_profile``);
* Larmor-radius terms: ``b = rho^2 k_perp^2`` (``cache_builder.py``,
  ``_build_laguerre_gyro_cache``);
* quasineutrality: ``(tau_e + n Z^2/T (1 - Gamma_0)) phi = n Z sum_l J_l G_l0``
  (``terms/fields.py``, ``_reduce_electrostatic_moments``), where ``tau_e`` is
  the Boltzmann coefficient ``n_b Z_b^2 T_r/T_b``, used for Boltzmann ions as
  for Boltzmann electrons (``workflows/runtime/startup.py``,
  ``build_runtime_linear_params``).

Take the ETG species ``(Z, m, T, n, tprim, fprim)`` and ``ky``, and the image
``(Z' = -Z, m' = 1, T' = T, n' = n, tprim' = tprim, fprim' = fprim)`` with the same
``tau_e``, at ``ky' = ky sqrt(m/m')``, with ``phi' = -phi`` and the same ``G``.

* ``Z' = -Z`` and ``phi' = -phi`` leave ``Z phi``, ``Z J G`` and the quasineutrality
  equation unchanged (``Z^2`` and ``tau_e`` do not see the sign).
* The drifts carry ``tz' ky' = (-T/Z) ky'`` and the diamagnetic drive carries
  ``ky' phi'``: both are unchanged if ``ky' -> -ky'``, i.e. if the image mode is the
  complex conjugate ``(-ky')`` of the stored ``ky' > 0`` mode.  Streaming and mirror
  contain no ``Z`` and no ``ky``.  The eigenvalue of the stored image mode is
  therefore the conjugate of the scaled ETG one: ``gamma`` equal, ``omega`` of
  opposite sign.
* Frequency scale ``s = lambda'/lambda``: streaming gives ``s = vth'/vth =
  sqrt(m/m')``.  The diamagnetic drive gives ``ky'/ky = s``, the drifts
  ``T' ky' = s T ky``, so ``T' = T``.  ``b' = b`` needs ``T' m' ky'^2 = T m ky^2``,
  i.e. ``s^2 = m/m'``, the same ``s``.  With ``m' = 1`` (the reference ion mass)
  ``s = sqrt(m_e/m_i)``.

Hence ``gamma_ETG = gamma_ITG sqrt(m_i/m_e)`` and ``omega_ETG = -omega_ITG
sqrt(m_i/m_e)``.  Deck keys that change in the image (``[[species]]`` is the
electron of the deck, ``[physics]`` the adiabatic flags):

=====================  ===============  ==================  ====================================
key                    ETG              ITG image           reason
=====================  ===============  ==================  ====================================
charge                 -1               +1                  ``Z' = -Z``
mass                   0.00027          1.0                 reference ion mass, ``s = sqrt(m/m')``
temperature            T                T                   ``T' = T`` (drift against streaming)
tprim, fprim           kept             kept                the drive carries no ``Z`` or ``m``
ky (``y0``)            15               ``15 sqrt(m)``      ``ky' = s ky``; ``y0' = y0/s``
adiabatic_ions         true             false               the adiabatic species swaps
adiabatic_electrons    false            true                the adiabatic species swaps
tau_e                  tau              tau (unchanged)     ``n_b Z_b^2 T_r/T_b``: ``T_b/T`` fixed
rates (``nu``,
damp_ends_rate, ...)   r                ``r s``             absolute rates scale like ``omega``
=====================  ===============  ==================  ====================================

The plan names the "temperature ratio inverted".  That is the swap of the labels
``T_e/T_i`` and ``T_i/T_e``: the ratio of the Boltzmann to the kinetic species'
temperature is the same number in both, and the code's ``tau_e`` (which is that
ratio inverted, measured from the kinetic species) is the same number too.

Conventions a wrong value reveals (the ``test_wrong_convention_breaks_the_image``
cases flip one at a time in the image and measure the mismatch):

* ``charge_sign`` (the ``Z`` of ``Z n J G`` and of the field drive): flipping it
  alone breaks quasineutrality's sign against the drifts;
* ``tz`` (the sign of the curvature and grad-B drift): flipping it alone reverses
  the drift against the drive, so the ``omega`` sign and ``gamma`` change;
* ``tau_e`` (the coefficient of the Boltzmann response): replacing it by ``1/tau_e``
  rescales ``phi``; it needs ``tau_e != 1`` to be visible, so those cases use 2.

The image uses the ordinary ``adiabatic_electrons`` of the code, which applies the
flux-surface average of ``phi`` at ``ky = 0, kx != 0`` (``terms/fields.py``,
``_zonal_adiabatic_correction``) and has no switch to drop it.  The average carries
``delta_{ky,0}``, so it does not enter at ``ky != 0``; ``ky = 0`` is excluded here,
because there the ETG mode (Boltzmann ions see the full ``phi``) and the ITG mode
(Boltzmann electrons subtract ``<phi>``) are different equations.

Resolution: both sides are the same matrix up to the scale ``s`` and a
conjugation, so the agreement holds at any resolution; the test runs ``(Nl, Nm) =
(4, 6)`` and ``Nz = 16`` and the Krylov route, which is certified to
``1e-6`` in the residual.  The deck's own resolution ``(24, 8, 96)`` was run once
and agrees to the same round-off (see the pull-request text).

Part (b) of plan step 2.11 (the comparison with a GX run, ``ky = 5`` to 30, at 2 %) is
not in this file.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import numpy as np
import pytest

import gkx.workflows.linear as linear_workflow
from gkx.runtime import run_runtime_linear
from gkx.workflows.runtime.toml import load_runtime_from_toml
from support.helpers import requires_paired_solvax
from support.paths import REPO_ROOT

pytestmark = requires_paired_solvax("adaptive_eigenpair")

_NEEDS_X64 = pytest.mark.skipif(
    not jax.config.jax_enable_x64,
    reason="float32: the certified eigensolve of the collisional ETG operator "
    "(nu = 0.3) returns a NaN residual and is rejected (nu = 0.03 is solved)",
)
DECK = REPO_ROOT / "benchmarks/cases/etg_linear.toml"
NL, NM, NZ = 4, 6, 16
# Same matrix up to scale and conjugation: round-off in float64.  In float32 the
# Krylov solve is certified to about 1e-4 (``certifiable_residual_tolerance``).
X64 = bool(jax.config.jax_enable_x64)
TOL = 1.0e-8 if X64 else 2.0e-3

_DECK_ETG, _ = load_runtime_from_toml(DECK)
_BASE = replace(
    _DECK_ETG, grid=replace(_DECK_ETG.grid, Nz=NZ, ntheta=NZ // 2, nperiod=1)
)


def _etg(*, mass=0.00027, tprim=2.49, fprim=0.8, temperature=1.0, tau_e=1.0, **species):
    """The shipped deck with the given species and Boltzmann-ion coefficient."""

    sp = replace(
        _BASE.species[0],
        mass=mass,
        tprim=tprim,
        fprim=fprim,
        temperature=temperature,
        **species,
    )
    return replace(_BASE, species=(sp,), physics=replace(_BASE.physics, tau_e=tau_e))


def _image(cfg):
    """ITG image of an ETG deck: ``Z -> -Z``, ``m -> 1``, ``y0 -> y0/s``, swapped Boltzmann species."""

    sp = cfg.species[0]
    s = float(np.sqrt(sp.mass))
    species = replace(sp, charge=-sp.charge, mass=1.0, nu=sp.nu * s)
    physics = replace(cfg.physics, adiabatic_electrons=True, adiabatic_ions=False)
    grid = replace(cfg.grid, y0=cfg.grid.y0 / s)
    time = replace(cfg.time, damp_ends_rate=_scaled(cfg.time.damp_ends_rate, s))
    return replace(cfg, species=(species,), physics=physics, grid=grid, time=time)


def _scaled(rate, s):
    return None if rate is None else rate * s


def _solve(cfg, ky, **kwargs):
    kwargs.setdefault("solver", "krylov")
    return run_runtime_linear(cfg, ky_target=ky, Nl=NL, Nm=NM, **kwargs)


def _mismatch(etg_cfg, ky, *, image_cfg=None, etg=None, **kwargs):
    """Relative ``(gamma, omega)`` mismatch of the ETG mode and its scaled image."""

    s = float(np.sqrt(etg_cfg.species[0].mass))
    etg = etg or _solve(etg_cfg, ky, **kwargs)
    itg = _solve(image_cfg or _image(etg_cfg), ky * s, **kwargs)
    assert itg.ky == pytest.approx(ky * s, rel=1e-12 if X64 else 1e-6)
    return abs(etg.gamma * s / itg.gamma - 1.0), abs(-etg.omega * s / itg.omega - 1.0)


def test_the_deck_under_test_is_the_shipped_etg_case() -> None:
    sp, phys = _DECK_ETG.species[0], _DECK_ETG.physics
    assert (sp.charge, sp.mass, sp.temperature) == (-1.0, 0.00027, 1.0)
    assert phys.adiabatic_ions and not phys.adiabatic_electrons and phys.tau_e == 1.0
    assert not phys.electromagnetic and _DECK_ETG.grid.Nx == 1


@pytest.mark.parametrize(
    "ky, extra",
    [
        pytest.param(15.0, {}, id="deck-ky15"),
        pytest.param(5.0, {}, id="ky5-low-end"),
        pytest.param(30.0, {}, id="ky30-high-end"),
        pytest.param(15.0, {"tprim": 4.0, "fprim": 1.5}, id="other-gradients"),
        pytest.param(15.0, {"mass": 1.0 / 1836.15}, id="mass-ratio-1836"),
        pytest.param(
            15.0,
            {"tau_e": 2.0, "temperature": 1.5, "tprim": 3.3, "fprim": -0.4},
            id="tau2-T1.5",
        ),
        pytest.param(15.0, {"nu": 0.3}, id="collisions-nu0.3", marks=_NEEDS_X64),
    ],
)
def test_etg_eigenvalue_equals_its_itg_image(ky, extra) -> None:
    dgamma, domega = _mismatch(_etg(**extra), ky)
    assert dgamma < TOL, dgamma
    assert domega < TOL, domega


def test_etg_eigenvalue_equals_its_itg_image_with_end_damping() -> None:
    """The end absorber, off in the deck, scales like omega (its rate is absolute)."""

    cfg = _etg()
    cfg = replace(
        cfg,
        collisions=replace(cfg.collisions, damp_ends_widthfrac=0.125),
        time=replace(cfg.time, damp_ends_rate=0.5),
    )
    dgamma, domega = _mismatch(cfg, 15.0)
    assert max(dgamma, domega) < TOL


def _flip_charge(params):
    return replace(params, charge_sign=-params.charge_sign)


def _flip_tz(params):
    return replace(params, tz=-params.tz)


def _invert_tau(params):
    return replace(params, tau_e=1.0 / params.tau_e)


@pytest.mark.parametrize(
    "flip, expected",
    [
        pytest.param(_flip_charge, 0.5, id="charge-sign"),
        pytest.param(_flip_tz, 0.5, id="tz-sign"),
        pytest.param(_invert_tau, 0.3, id="tau_e-inverted"),
    ],
)
def test_wrong_convention_breaks_the_image(monkeypatch, flip, expected) -> None:
    """One flipped convention in the image gives an O(1) mismatch (measured 0.95, 0.95, 0.65 in gamma)."""

    cfg = _etg(tau_e=2.0, tprim=3.3, fprim=0.4)
    etg = _solve(cfg, 15.0)
    build = linear_workflow.build_runtime_linear_params
    monkeypatch.setattr(
        linear_workflow,
        "build_runtime_linear_params",
        lambda *a, **k: flip(build(*a, **k)),
    )
    dgamma, _ = _mismatch(cfg, 15.0, etg=etg)
    assert dgamma > expected


@_NEEDS_X64
def test_unscaled_collision_rate_breaks_the_image() -> None:
    """``nu`` is an absolute rate: carrying it over unscaled is a 1.6 % error in gamma."""

    cfg = _etg(nu=0.3)
    image = _image(cfg)
    image = replace(image, species=(replace(image.species[0], nu=0.3),))
    dgamma, domega = _mismatch(cfg, 15.0, image_cfg=image)
    assert max(dgamma, domega) > 1.0e-2


def test_time_solver_gives_the_same_isomorphism() -> None:
    """The time-evolved modes agree to round-off in the same scaling, and with Krylov to 1 %."""

    cfg = _etg()
    dt, steps = 2.0e-4, 5000
    s = float(np.sqrt(cfg.species[0].mass))
    kwargs = dict(solver="time", method="rk4", steps=steps, sample_stride=20)
    etg = _solve(cfg, 15.0, dt=dt, **kwargs)
    itg = _solve(_image(cfg), 15.0 * s, dt=dt / s, **kwargs)
    assert etg.gamma * s == pytest.approx(itg.gamma, rel=1e-6)
    assert -etg.omega * s == pytest.approx(itg.omega, rel=1e-6)
    krylov = _solve(cfg, 15.0)
    assert etg.gamma == pytest.approx(krylov.gamma, rel=1e-2)
    assert etg.omega == pytest.approx(krylov.omega, rel=1e-2)
