"""Closed VMEX mirror field line: geometry coefficients and the drive-free spectrum.

``closed_mirror_line.json`` (8 KB) is ``vmex.mirror.gk_closed_fieldline_geometry``
on VMEX's seeded racetrack (straight legs 4 m, returns 2 m, elliptical section
0.4 m x 0.3 m, ``section_turns=0``, ``Psi' = 0.02``, 32 points,
``arc_oversample=8``); ``test_live_vmex_line_and_circular_section`` rebuilds it.
The seeded state is a geometry case, not a force-balanced equilibrium: on it
``|B|`` scales as the inverse section area seen by the line, so
``max|B| / min|B| = (a / b)^2`` for semi-axes ``a, b``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from gkx.geometry.flux_tube_contract import flux_tube_geometry_from_mapping
from gkx.objectives.core import (
    LinearTerms,
    _default_gradient_linear_params,
    solver_linear_operator_matrix_from_geometry,
)

FIXTURE = Path(__file__).parents[2] / "support" / "data" / "closed_mirror_line.json"
SEMI_MAJOR, SEMI_MINOR = 0.4, 0.3
NO_DISSIPATION = LinearTerms(
    collisions=0.0, hypercollisions=0.0, end_damping=0.0, apar=0.0, bpar=0.0
)


def _mapping(**overrides):
    data = json.loads(FIXTURE.read_text())
    data = {k: v if isinstance(v, float) else np.asarray(v) for k, v in data.items()}
    return {**data, **overrides}


def _max_growth(mapping, n_laguerre, n_hermite=4):
    geometry = flux_tube_geometry_from_mapping(mapping, source_model="fixture")
    params = replace(_default_gradient_linear_params(geometry), tprim=0.0, fprim=0.0)
    matrix = solver_linear_operator_matrix_from_geometry(
        geometry,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        params_linear=params,
        terms=NO_DISSIPATION,
    )
    return float(np.max(np.linalg.eigvals(np.asarray(matrix)).real))


def test_closed_mirror_line_coefficients_match_the_analytic_field() -> None:
    geometry = flux_tube_geometry_from_mapping(_mapping(), source_model="fixture")
    z = np.asarray(geometry.theta)
    bmag = np.asarray(geometry.bmag_profile)
    gradpar = float(geometry.gradpar())
    # One periodic circuit on [-pi, pi), equal arc, s_hat = 0.
    assert z.size == 32 and z[0] == pytest.approx(-np.pi)
    assert geometry.s_hat == 0.0
    # Mirror ratio of the seeded racetrack: (a / b)^2.
    assert bmag.max() / bmag.min() == pytest.approx(
        (SEMI_MAJOR / SEMI_MINOR) ** 2, rel=1e-3
    )
    # Mirror force coefficient bgrad = b.grad ln|B| = gradpar d ln|B| / dz,
    # against an independent periodic spectral derivative (the field has a sharp
    # leg-to-return transition, so 32 points resolve it to a few per cent).
    k = np.fft.fftfreq(z.size, d=1.0 / z.size)
    dlnb = np.fft.ifft(1j * k * np.fft.fft(np.log(bmag))).real
    bgrad = np.asarray(geometry.bgrad_profile)
    np.testing.assert_allclose(bgrad, gradpar * dlnb, atol=0.06 * np.abs(bgrad).max())
    # Field-line Jacobian 1 / (b.grad z |B|) and a positive perpendicular metric.
    np.testing.assert_allclose(
        np.asarray(geometry.jacobian_profile) * gradpar * bmag, 1.0, rtol=1e-6
    )
    det = (
        np.asarray(geometry.gds2_profile) * np.asarray(geometry.gds22_profile)
        - np.asarray(geometry.gds21_profile) ** 2
    )
    assert det.min() > 0.0


def test_drive_free_spectrum_is_neutral_in_the_uniform_field_limit() -> None:
    """Collisionless, gradient-free free energy is conserved (Mandell et al. 2018).

    With ``|B|`` flattened (mirror ratio 1) and the line's curvature and grad-B
    drifts kept, every eigenvalue lies on the imaginary axis; so it does at the
    full mirror ratio with one Laguerre moment.
    """

    data = _mapping()
    uniform = _mapping(
        bmag=np.full_like(data["bmag"], data["bmag"].mean()),
        bgrad=np.zeros_like(data["bgrad"]),
    )
    uniform.pop("jacobian")  # rebuilt from the flattened |B|
    with jax.enable_x64():
        assert abs(_max_growth(uniform, n_laguerre=2)) < 1e-10
        assert abs(_max_growth(data, n_laguerre=1)) < 1e-10


def test_live_vmex_line_and_circular_section() -> None:
    mirror = pytest.importorskip("vmex.mirror", reason="needs vmex, not in CI")
    import gkx.geometry

    def line(semi_minor):
        setup = mirror.build_stellarator_mirror_hybrid(
            mirror.MirrorResolution(ns=5, mpol=4, nxi=4),
            coefficient_count=16,
            straight_length=4.0,
            return_radius=2.0,
            semi_major=SEMI_MAJOR,
            semi_minor=semi_minor,
            section_turns=0,
            axial_flux_derivative=0.02,
            quadrature_order=3,
        )
        state = setup.discretization.evaluate_state(setup.initial_state)
        return gkx.geometry.from_vmex_mirror(
            state,
            setup.discretization,
            setup.axis,
            axial_flux_derivative=0.02,
            ntheta=32,
            arc_oversample=8,
        )

    fixture = flux_tube_geometry_from_mapping(_mapping(), source_model="fixture")
    with jax.enable_x64():
        live, circular = line(SEMI_MINOR), line(SEMI_MAJOR)
    for name in ("bmag_profile", "bgrad_profile", "gds2_profile", "cv_profile"):
        np.testing.assert_allclose(
            getattr(live, name), getattr(fixture, name), rtol=1e-8, atol=1e-12
        )
    # Mirror ratio 1: a circular section gives a uniform |B| and no mirror force.
    bmag = np.asarray(circular.bmag_profile)
    assert bmag.max() / bmag.min() == pytest.approx(1.0, abs=1e-3)
    assert np.abs(np.asarray(circular.bgrad_profile)).max() < 1e-3
