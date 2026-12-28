"""Physics gates: the shipped collision operators.

Everything here is a statement about the Hermite-Laguerre collision operators
themselves -- their exact invariants and published coefficients, their
reduction limits, the transport coefficient they must reproduce, and the cost
envelope of the finite-Larmor operator. Each block below keeps
the module docstring of the file it came from, because those docstrings record
the provenance of the reference values being asserted.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx.config import CycloneBaseCase, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.collision import bind_collision_operator
from gkx.operators.linear.collision_tables import (
    finite_wavelength_coulomb_matrices,
    finite_wavelength_test_kernel,
    linearized_landau_pair_matrices,
)
from gkx.operators.linear.collisions import solve_driven_collision_response
from support.helpers import by_precision
from support.reference_physics import (
    assemble_drift_kinetic_improved_sugama_matrix,
    assemble_drift_kinetic_sugama_matrix,
    load_collision_moment_matrix,
)
from gkx.operators.linear.params import LinearParams
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.time_runners import _resolve_config_collision_operator
from gkx.config import GeometryConfig
from gkx.core_grid import select_ky_grid
from gkx.operators.linear.params import LinearTerms, linear_params_for_geometry
from gkx.solvers.linear.integrators import integrate_linear_diagnostics
import math
import matplotlib.pyplot as plt
from PIL import Image
from gkx.artifacts.figure_style import save_figure
from gkx.geometry.flux_tube import sample_flux_tube_geometry
from gkx.objectives.core import (
    _default_gradient_linear_params,
    solver_objective_vector_from_geometry,
)
from gkx.operators.linear.streaming import abs_z_periodic
from gkx.terms.linear_terms import (
    hermite_closure_coefficient,
    linked_streaming_contribution,
)
from support.reference_physics import (
    _NU_SCAN,
    evolve,
    exact_root,
    fit_standing_wave,
    operator_matrix,
)
import json
from gkx.diagnostics.analysis import (
    BranchContinuationMetrics,
    LateTimeLinearMetrics,
    NonlinearHeatFluxConvergenceMetrics,
    NonlinearWindowMetrics,
    ObservedOrderMetrics,
)
from gkx.diagnostics.modes import EigenfunctionComparisonMetrics
import scripts.checks._gates.validation_gates as validation_gates
from scripts.checks._gates.validation_gates import (
    GateReport,
    ScalarGateResult,
    ZonalFlowResponseMetrics,
    branch_continuity_gate_report,
    eigenfunction_gate_report,
    evaluate_scalar_gate,
    gate_report,
    gate_report_to_dict,
    linear_metrics_gate_report,
    nonlinear_heat_flux_convergence_gate_report,
    nonlinear_window_gate_report,
    observed_order_gate_report,
    zonal_response_gate_report,
)
from scripts.checks._gates.zonal_validation import (
    zonal_flow_response_metrics,
)


sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts" / "artifacts"))

from support.reference_physics import (  # noqa: E402
    sw_gam_root,
    coulomb_drift_kinetic_moment_matrices,
    gyrokinetic_coulomb_pair_field_part_fourier,
    gyrokinetic_coulomb_field_part_projection,
    gyrokinetic_coulomb_test_part_quadrature,
)


MOMENT_COUNT = 8


def conservation_tolerance() -> float:
    """Return a tolerance matched to the ambient JAX precision.

    The matrices are assembled in the working precision, so the invariant
    production floor is set by cancellation there: ~1e-16 under x64 and ~1e-7
    under the default float32 policy.
    """

    return 1.0e-12 if jnp.zeros(1).dtype == jnp.float64 else 1.0e-5


def coefficient_tolerance() -> float:
    """Absolute tolerance for comparing against published closed forms."""

    return 1.0e-10 if jnp.zeros(1).dtype == jnp.float64 else 1.0e-5


def collisional_invariants() -> dict[str, np.ndarray]:
    """Return the density, parallel-momentum, and energy moment functionals."""

    basis = np.eye(MOMENT_COUNT)
    return {
        "density": basis[0],
        "parallel_momentum": basis[2],
        "energy": basis[1] + basis[4] / np.sqrt(2.0),
    }


def drift_kinetic_matrices() -> dict[str, np.ndarray]:
    """Return the single-species drift-kinetic matrix of each model."""

    density = jnp.asarray([1.0])
    mass = jnp.asarray([1.0])
    temperature = jnp.asarray([1.0])
    return {
        "sugama": np.asarray(
            assemble_drift_kinetic_sugama_matrix(density, mass, temperature)
        )[0, 0],
        "improved_sugama": np.asarray(
            assemble_drift_kinetic_improved_sugama_matrix(density, mass, temperature)
        )[0, 0],
        "coulomb": np.asarray(load_collision_moment_matrix("coulomb")),
    }


@pytest.mark.parametrize("model", ["sugama", "improved_sugama", "coulomb"])
def test_drift_kinetic_operators_conserve_all_invariants(model: str) -> None:
    """Density, parallel momentum, and energy are exact drift-kinetic invariants."""

    matrix = drift_kinetic_matrices()[model]
    for name, functional in collisional_invariants().items():
        production = np.abs(functional @ matrix).max()
        assert production < conservation_tolerance(), (
            f"{model} does not conserve {name}: {production:.3e}"
        )


@pytest.mark.parametrize("model", ["sugama", "improved_sugama", "coulomb"])
def test_drift_kinetic_operators_are_dissipative(model: str) -> None:
    """The H-theorem requires a negative-semidefinite symmetrized operator."""

    matrix = drift_kinetic_matrices()[model]
    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    assert float(eigenvalues.max()) < conservation_tolerance(), model
    # The operator must actually dissipate, not merely fail to grow.
    assert float(eigenvalues.min()) < -0.1, model


SQRT_2_OVER_PI = np.sqrt(2.0 / np.pi)


SQRT_1_OVER_PI = np.sqrt(1.0 / np.pi)


SQRT_1_OVER_3PI = np.sqrt(1.0 / (3.0 * np.pi))


MOMENT_INDEX = {(2, 0): 4, (0, 1): 1, (3, 0): 6, (1, 1): 3}


PUBLISHED_COEFFICIENTS = {
    # Equations (C9a)-(C9f): linearized Coulomb, like species.
    "coulomb": {
        ((2, 0), (2, 0)): -(16 / 15) * SQRT_2_OVER_PI,
        ((2, 0), (0, 1)): -(16 / 15) * SQRT_1_OVER_PI,
        ((0, 1), (0, 1)): -(8 / 15) * SQRT_2_OVER_PI,
        ((3, 0), (3, 0)): -(8 / 5) * SQRT_2_OVER_PI,
        ((3, 0), (1, 1)): -(8 / 5) * SQRT_1_OVER_3PI,
        ((1, 1), (1, 1)): -(28 / 15) * SQRT_2_OVER_PI,
    },
    # Equations (C6a)-(C6f): original Sugama, like species.
    "sugama": {
        ((2, 0), (2, 0)): -(64 / 45) * SQRT_2_OVER_PI,
        ((2, 0), (0, 1)): -(64 / 45) * SQRT_1_OVER_PI,
        ((0, 1), (0, 1)): -(32 / 45) * SQRT_2_OVER_PI,
        ((3, 0), (3, 0)): -(361 / 175) * SQRT_2_OVER_PI,
        ((3, 0), (1, 1)): -(208 / 175) * SQRT_1_OVER_3PI,
        ((1, 1), (1, 1)): -(1187 / 525) * SQRT_2_OVER_PI,
    },
}


@pytest.mark.parametrize("model", ["coulomb", "sugama"])
def test_matrices_match_published_closed_form_coefficients(model: str) -> None:
    """Assert the shipped tables against the published closed forms.

    This is the strongest available check on the generated coefficients: every
    retained entry has an exact analytic value in Frei, Ernst & Ricci (2022),
    Appendix C, so agreement is a statement about the numbers themselves rather
    than about an internal consistency relation.

    GKX stores the opposite Laguerre sign convention to the paper
    (``laguerre_convention: gkx_opposite_to_paper``), so a published entry maps
    onto the stored one through ``(-1)^(j + j')``. That flips exactly the
    couplings between different Laguerre parities and leaves same-parity
    entries alone, which is what makes this a convention check as well as a
    value check.
    """

    matrix = drift_kinetic_matrices()[model]
    for (left, right), published in PUBLISHED_COEFFICIENTS[model].items():
        convention = (-1.0) ** (left[1] + right[1])
        expected = convention * published
        for row, column in ((left, right), (right, left)):
            stored = float(matrix[MOMENT_INDEX[row], MOMENT_INDEX[column]])
            assert stored == pytest.approx(expected, abs=coefficient_tolerance()), (
                f"{model} C[{row},{column}]: stored {stored:+.10f}, "
                f"published {published:+.10f} in the paper convention"
            )


def test_sugama_and_coulomb_share_the_published_temperature_block_ratio() -> None:
    """The Sugama (2,0)/(0,1) block is exactly 4/3 of the Coulomb block.

    Frei, Ernst & Ricci (2022) note this relation, and it does not extend to
    the heat-flux block, so it separates the two models structurally rather
    than by an overall scale.
    """

    coulomb = drift_kinetic_matrices()["coulomb"]
    sugama = drift_kinetic_matrices()["sugama"]
    for pair in (((2, 0), (2, 0)), ((2, 0), (0, 1)), ((0, 1), (0, 1))):
        row, column = MOMENT_INDEX[pair[0]], MOMENT_INDEX[pair[1]]
        assert float(sugama[row, column]) == pytest.approx(
            (4.0 / 3.0) * float(coulomb[row, column]), rel=1.0e-5
        )

    # The heat-flux block deviates, so the models are not a rescaling.
    heat = (MOMENT_INDEX[(3, 0)], MOMENT_INDEX[(3, 0)])
    ratio = float(sugama[heat]) / float(coulomb[heat])
    assert ratio == pytest.approx(361.0 / 280.0, rel=1.0e-5)


@pytest.mark.parametrize("model", ["sugama", "improved_sugama", "coulomb"])
def test_drift_kinetic_operators_are_self_adjoint(model: str) -> None:
    """The linearized operator is self-adjoint in the Maxwellian-weighted basis.

    Onsager symmetry is an independent structural check: it constrains the
    off-diagonal moment couplings, which conservation and dissipativity alone
    do not. In the orthonormal Hermite-Laguerre basis it makes the drift-kinetic
    matrix exactly symmetric.
    """

    matrix = drift_kinetic_matrices()[model]
    asymmetry = np.abs(matrix - matrix.T).max() / np.abs(matrix).max()
    assert asymmetry < conservation_tolerance(), f"{model}: {asymmetry:.3e}"


FINITE_WAVELENGTH_POINTS = (0.5, 1.5, 4.0)  # B = k_perp v_th / Omega = sqrt(2 b)


@pytest.mark.parametrize("bessel_argument", FINITE_WAVELENGTH_POINTS)
def test_finite_wavelength_coulomb_matches_independent_quadratures(
    bessel_argument: float,
) -> None:
    """Every entry of C(b) at (Nl, Nm) = (2, 4) against two independent references.

    The test part is a brute-force 3D quadrature of the gyroaveraged weak form
    (converged to 2e-13 at B = 4); the field part is the spherical-harmonic
    projection of exp(-i q.x) psi_j on an (x, xi) grid with scipy Bessel
    functions, at degree 48 (converged to 4e-11 at B = 4).
    """

    b = bessel_argument**2 / 2
    test = gyrokinetic_coulomb_test_part_quadrature(2, 4, bessel_argument)
    field = gyrokinetic_coulomb_field_part_projection(2, 4, bessel_argument, 48)
    assert np.abs(test.imag).max() < 1.0e-14
    matrix = np.asarray(finite_wavelength_coulomb_matrices(jnp.asarray([b]), 2, 4))
    np.testing.assert_allclose(matrix[..., 0], test.real + field, rtol=0, atol=1.0e-9)


def test_finite_wavelength_coulomb_matches_independent_quadratures_at_3_6() -> None:
    """The construction holds at a second resolution, (Nl, Nm) = (3, 6)."""

    test = gyrokinetic_coulomb_test_part_quadrature(3, 6, 1.5)
    field = gyrokinetic_coulomb_field_part_projection(3, 6, 1.5, 32)
    matrix = np.asarray(finite_wavelength_coulomb_matrices(jnp.asarray([1.125]), 3, 6))
    np.testing.assert_allclose(matrix[..., 0], test.real + field, rtol=0, atol=1.0e-9)


def test_finite_wavelength_coulomb_test_part_is_exactly_linear_in_b() -> None:
    """The brute-force test part equals C_T(0) + b K at every b, not only to first order."""

    test_0, _ = linearized_landau_pair_matrices(2, 4)
    kernel = finite_wavelength_test_kernel(2, 4)
    for bessel_argument in (0.25, 1.0, 2.0, 4.0):
        brute = gyrokinetic_coulomb_test_part_quadrature(2, 4, bessel_argument).real
        exact = test_0 + bessel_argument**2 / 2 * kernel
        assert np.abs(brute - exact).max() < 1.0e-12 * max(1.0, np.abs(exact).max())


@pytest.mark.parametrize(("nl", "nm"), [(2, 4), (3, 6), (4, 3)])
def test_finite_wavelength_coulomb_is_symmetric_and_dissipative(
    nl: int, nm: int
) -> None:
    """C(b) is symmetric negative semidefinite at every b.

    Like-species linearized Landau is self-adjoint, and the reflection
    x1 -> -x1 makes each matrix element of exp(-i q.x) psi_j real, so the
    projected operator is symmetric in the plain inner product at every b.
    """

    b = jnp.asarray([0.0, 0.03, 0.5, 2.0, 8.0, 18.0])
    matrices = np.moveaxis(
        np.asarray(finite_wavelength_coulomb_matrices(b, nl, nm)), -1, 0
    )
    for value, matrix in zip(np.asarray(b), matrices):
        scale = np.abs(matrix).max()
        assert np.abs(matrix - matrix.T).max() < 1.0e-13 * scale, value
        assert np.linalg.eigvalsh(matrix).max() < 1.0e-13 * scale, value


def test_finite_wavelength_coulomb_reduces_to_landau_and_conserves_at_b0() -> None:
    """At b = 0 the operator is the drift-kinetic Landau matrix and conserves n, u, E."""

    for nl, nm in ((2, 4), (3, 6)):
        landau = sum(linearized_landau_pair_matrices(nl, nm))
        matrix = np.asarray(finite_wavelength_coulomb_matrices(jnp.zeros(1), nl, nm))
        np.testing.assert_allclose(matrix[..., 0], landau, rtol=0, atol=1.0e-13)
    matrix = np.asarray(finite_wavelength_coulomb_matrices(jnp.zeros(1), 2, 4))[..., 0]
    for name, functional in collisional_invariants().items():
        assert np.abs(functional @ matrix).max() < 1.0e-13, name


def test_finite_wavelength_coulomb_large_b_matches_an_independent_reference() -> None:
    """C(b) equals the Fourier-space field part plus the test part at B = 8 and 12.

    It stays symmetric negative definite there, and its slope is exact.
    """

    test, _ = linearized_landau_pair_matrices(2, 4)
    kernel = finite_wavelength_test_kernel(2, 4)
    b = jnp.asarray([32.0, 72.0])  # B = 8 and 12
    matrices = np.moveaxis(
        np.asarray(finite_wavelength_coulomb_matrices(b, 2, 4)), -1, 0
    )
    for bessel_argument, matrix in zip((8.0, 12.0), matrices):
        exact = (
            test
            + bessel_argument**2 / 2 * kernel
            + gyrokinetic_coulomb_pair_field_part_fourier(
                2, 4, bessel_argument, bessel_argument, 1.0, 1.0, 1.0
            )
        )
        np.testing.assert_allclose(matrix, exact, rtol=0, atol=1.0e-11)
        assert np.abs(matrix - matrix.T).max() < 1.0e-13 * np.abs(matrix).max()
        assert np.linalg.eigvalsh(matrix).max() < 0.0

    def total(value):
        return jnp.sum(
            finite_wavelength_coulomb_matrices(jnp.reshape(value, (1,)), 2, 4)
        )

    slope = float(jax.grad(total)(72.0))
    difference = float((total(72.0 + 1.0e-3) - total(72.0 - 1.0e-3)) / 2.0e-3)
    assert np.isfinite(slope) and slope == pytest.approx(difference, rel=1.0e-6)


def _flr_moment_vectors() -> dict[str, np.ndarray]:
    """Moment vectors at (Nl, Nm) = (2, 4), index p Nl + j, signed Laguerre.

    ``l2`` is x_par^2 - x^2/3 and ``heat`` is x_par (x^2 - 5/2).
    """

    e = np.eye(8)
    return {
        "density": e[0],
        "perpendicular_energy": e[1],  # x_perp^2 - 1
        "momentum": e[2],  # sqrt(2) x_par
        "energy": e[1] + e[4] / np.sqrt(2.0),  # x^2 - 3/2
        "l2": (np.sqrt(2.0) * e[4] - e[1]) / 3.0,
        "heat": np.sqrt(3.0) / 2.0 * e[6] + e[3] / np.sqrt(2.0),
    }


def _classical_transport_terms() -> tuple[np.ndarray, dict[str, float]]:
    """Drift-kinetic matrix and the closed-form O(b) and O(b^2) coefficients.

    Expanding exp(-i q.x) in C_ij(b) and using C0[1] = C0[v] = C0[v^2] = 0
    gives, to leading order in b, the density row -b (C0 x_perp^2/2), the
    density diagonal b^2 lam2/3, the parallel-momentum diagonal b lam2 and the
    energy diagonal 5 b Q/2, with lam2 and Q the Rayleigh quotients of C0 on
    l = 2 and on x_par (x^2 - 5/2): perpendicular viscosity, heat conduction,
    and no like-species particle flux at O(b).
    """

    c0 = sum(linearized_landau_pair_matrices(2, 4))
    v = _flr_moment_vectors()
    lam2 = v["l2"] @ c0 @ v["l2"] / (v["l2"] @ v["l2"])
    heat = v["heat"] @ c0 @ v["heat"] / (v["heat"] @ v["heat"])
    return c0, {"lam2": float(lam2), "Q": float(heat)}


def test_finite_wavelength_coulomb_derivative_in_b_is_exact_at_and_near_zero() -> None:
    """jax.grad and jax.jvp in b match finite differences and the closed-form slopes.

    At b = 0, dC/db has the density row -(C0 x_perp^2)/2, a zero density
    diagonal, the momentum diagonal lam2 and the energy diagonal 5 Q/2.
    """

    def matrix(b):
        return finite_wavelength_coulomb_matrices(jnp.reshape(b, (1,)), 2, 4)[..., 0]

    step = 1.0e-4
    for b0 in (0.0, 1.0e-8, 1.0e-3, 0.1):
        # Second-order one-sided difference: it needs no b < 0.
        difference = (
            -3 * np.asarray(matrix(b0))
            + 4 * np.asarray(matrix(b0 + step))
            - np.asarray(matrix(b0 + 2 * step))
        ) / (2 * step)
        tangent = np.asarray(jax.jvp(matrix, (b0,), (1.0,))[1])
        gradient = float(jax.grad(lambda b: jnp.sum(matrix(b)))(b0))
        assert np.abs(tangent - difference).max() < 1.0e-6, b0
        assert abs(gradient - difference.sum()) < 1.0e-6, b0
        if b0 == 0.0:
            slope = tangent
    c0, coefficient = _classical_transport_terms()
    v = _flr_moment_vectors()
    np.testing.assert_allclose(
        v["density"] @ slope, -0.5 * c0 @ v["perpendicular_energy"], atol=1.0e-12
    )
    assert abs(v["density"] @ slope @ v["density"]) < 1.0e-12
    assert v["momentum"] @ slope @ v["momentum"] == pytest.approx(
        coefficient["lam2"], rel=1.0e-10
    )
    assert v["energy"] @ slope @ v["energy"] == pytest.approx(
        2.5 * coefficient["Q"], rel=1.0e-10
    )


@pytest.mark.parametrize("b", [1.0e-3, 1.0e-2])
def test_finite_wavelength_coulomb_conservation_defect_is_classical_transport(
    b: float,
) -> None:
    """At finite b the invariants' moments are the classical FLR transport terms.

    Density, parallel momentum and energy are not conserved by C(b) alone: the
    defect is the gyrocentre transport of the closed forms in
    :func:`_classical_transport_terms`, which C(b) must match to O(b)
    relative (measured 0.1 b to 1.4 b; asserted below 3 b).
    """

    matrix = np.asarray(finite_wavelength_coulomb_matrices(jnp.asarray([b]), 2, 4))
    matrix = matrix[..., 0]
    c0, coefficient = _classical_transport_terms()
    v = _flr_moment_vectors()
    row = -0.5 * b * c0 @ v["perpendicular_energy"]
    assert np.abs(v["density"] @ matrix - row).max() < 3 * b * np.abs(row).max()
    pairs = {
        "density": b * b * coefficient["lam2"] / 3,
        "momentum": b * coefficient["lam2"],
        "energy": 2.5 * b * coefficient["Q"],
    }
    for name, expected in pairs.items():
        value = v[name] @ matrix @ v[name]
        assert value == pytest.approx(expected, rel=3 * b), name


def test_multispecies_finite_wavelength_coulomb_reduces_to_landau_and_conserves_at_b0() -> (
    None
):
    """At b = 0, multi-species FLR Coulomb equals DK Landau and conserves n, u_par, E."""

    from gkx.operators.linear.collision_tables import (
        finite_wavelength_coulomb_species_matrices,
        linearized_landau_species_matrices,
    )

    nl, nm = 2, 4
    n = nl * nm
    for masses, temps, charges, dens in (
        ([1.0 / 1836.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 1.0]),
        ([1.0 / 1836.0, 1.0], [2.0, 1.0], [-1.0, 1.0], [1.0, 1.0]),
        ([1.0 / 3672.0, 2.0, 4.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 2.0], [1.0, 0.6, 0.2]),
    ):
        masses_a = np.asarray(masses, dtype=float)
        temps_a = np.asarray(temps, dtype=float)
        charges_a = np.asarray(charges, dtype=float)
        dens_a = np.asarray(dens, dtype=float)
        ns = masses_a.size
        flr = np.asarray(
            finite_wavelength_coulomb_species_matrices(
                jnp.zeros((ns, 1)), nl, nm, masses_a, temps_a, charge=charges_a
            )
        )[..., 0]
        dk = linearized_landau_species_matrices(nl, nm, masses_a, temps_a)
        np.testing.assert_allclose(flr, dk, rtol=1e-12, atol=1e-12)

        # Pairwise physical frequency nu_ab = n_b Z_a^2 Z_b^2 / (sqrt(m_a) T_a^(3/2))
        nu_ab = (
            dens_a[None, :]
            * (charges_a[:, None] ** 2)
            * (charges_a[None, :] ** 2)
            / (np.sqrt(masses_a[:, None]) * temps_a[:, None] ** 1.5)
        )
        big = np.zeros((ns * n, ns * n))
        for a in range(ns):
            big[a * n : (a + 1) * n, a * n : (a + 1) * n] += sum(
                nu_ab[a, b] * flr[0, a, b] for b in range(ns)
            )
            for b in range(ns):
                big[a * n : (a + 1) * n, b * n : (b + 1) * n] += (
                    nu_ab[a, b] * flr[1, a, b]
                )

        # Conservation of per-species density, total parallel momentum, and total energy
        v = _flr_moment_vectors()
        scale = np.linalg.norm(big)
        for a in range(ns):
            w_dens = np.zeros(ns * n)
            w_dens[a * n : (a + 1) * n] = dens_a[a] * v["density"]
            assert np.linalg.norm(w_dens @ big) < 1e-12 * scale
        w_mom = np.concatenate(
            [
                dens_a[a] * np.sqrt(masses_a[a] * temps_a[a]) * v["momentum"]
                for a in range(ns)
            ]
        )
        w_en = np.concatenate([dens_a[a] * temps_a[a] * v["energy"] for a in range(ns)])
        assert np.linalg.norm(w_mom @ big) < 1e-12 * scale
        assert np.linalg.norm(w_en @ big) < 1e-12 * scale


def test_multispecies_finite_wavelength_coulomb_test_kernel_matches_quadrature() -> (
    None
):
    """Unlike-species test kernel K_ab matches an independent 2D spherical quadrature."""

    from scipy.special import erf, roots_legendre
    from gkx.operators.linear.collision_tables import (
        _composite_gauss,
        _hermite_values,
        _laguerre_values,
        _moment_sign,
        finite_wavelength_test_kernel,
    )

    nl, nm = 2, 4
    for mu, tau in ((2.0, 1.5), (1.0 / 1836.0, 1.0), (1836.0, 1.0)):
        s = float(np.sqrt(mu / tau))
        x, wx = _composite_gauss(22.0, 0.5, min(0.5, 0.5 * s))
        xi, wxi = roots_legendre(24)
        r, c = np.meshgrid(x, xi, indexing="ij")
        y = r / s
        g = np.where(
            y < 1e-4,
            (2.0 / np.sqrt(np.pi)) * y * (1.0 / 3.0 - y**2 / 5.0),
            (erf(y) - 2.0 * y * np.exp(-(y**2)) / np.sqrt(np.pi)) / (2.0 * y**2),
        )
        d_par = g / r
        d_perp = (erf(y) - g) / (2.0 * r)
        kern = d_perp * (1.0 + c**2) + d_par * (1.0 - c**2)
        h = _hermite_values(r * c, nm) * np.exp(-0.5 * (r * c) ** 2)
        lag = _laguerre_values(r**2 * (1.0 - c**2), nl, damped=True)
        basis = (h[:, None] * lag[None, :]).reshape(nl * nm, -1) * _moment_sign(nl, nm)[
            :, None
        ]
        wt = 2.0 * np.pi**-0.5 * (wx[:, None] * x[:, None] ** 2 * wxi[None, :] * kern)
        ref = -(basis * wt.ravel()) @ basis.T
        got = finite_wavelength_test_kernel(nl, nm, mu, tau)
        np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("kperp", [0.5, 1.5, 9.0])
def test_multispecies_finite_wavelength_coulomb_is_self_adjoint_and_dissipative(
    kperp: float,
) -> None:
    """At equal temperatures, multi-species FLR Coulomb is symmetric negative semidefinite, tungsten included."""

    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
        finite_wavelength_coulomb_species_matrices,
    )

    nl, nm = 2, 4
    n = nl * nm
    for masses, charges, dens in (
        ([1.0 / 1836.0, 1.0], [-1.0, 1.0], [1.0, 1.0]),
        ([1.0 / 3672.0, 2.0, 4.0], [-1.0, 1.0, 2.0], [1.0, 0.6, 0.2]),
        ([1.0 / 3672.0, 1.0, 92.0], [-1.0, 1.0, 40.0], [1.0, 0.6, 0.01]),
    ):
        masses_a = np.asarray(masses, dtype=float)
        temps_a = np.ones_like(masses_a)
        charges_a = np.asarray(charges, dtype=float)
        dens_a = np.asarray(dens, dtype=float)
        ns = masses_a.size
        b = (kperp**2) * (masses_a * temps_a / charges_a**2)[:, None]
        op = build_finite_wavelength_coulomb_operator(
            jnp.asarray(dens_a),
            jnp.asarray(masses_a),
            jnp.asarray(temps_a),
            nl,
            nm,
            charge=jnp.asarray(charges_a),
        )
        nu_ab = np.asarray(op.pair_frequency)
        mats = np.asarray(
            finite_wavelength_coulomb_species_matrices(
                jnp.asarray(b), nl, nm, masses_a, temps_a, charge=charges_a
            )
        )[..., 0]
        big = np.zeros((ns * n, ns * n))
        for a in range(ns):
            big[a * n : (a + 1) * n, a * n : (a + 1) * n] += sum(
                nu_ab[a, c] * mats[0, a, c] for c in range(ns)
            )
            for s_b in range(ns):
                big[a * n : (a + 1) * n, s_b * n : (s_b + 1) * n] += (
                    nu_ab[a, s_b] * mats[1, a, s_b]
                )
        weighted = np.repeat(dens_a * temps_a, n)[:, None] * big
        sym_err = np.linalg.norm(weighted - weighted.T) / np.linalg.norm(weighted)
        eigs = np.linalg.eigvalsh(0.5 * (weighted + weighted.T))
        assert sym_err < 1e-11
        assert float(eigs[-1]) <= 1e-12 * abs(float(eigs[0]))


def test_multispecies_finite_wavelength_coulomb_exb_friction_cancels_at_leading_order() -> (
    None
):
    """A pure E x B potential shift h_a = q_a / T_a has zero O(k_perp^2) friction across species."""

    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
        finite_wavelength_coulomb_species_matrices,
    )

    nl, nm = 2, 4
    n = nl * nm
    k_tiny = 1.0e-3
    for masses, temps, charges, dens in (
        ([1.0 / 1836.0, 1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, 1.0]),
        ([1.0 / 3672.0, 2.0, 4.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 2.0], [1.0, 0.6, 0.2]),
    ):
        masses_a = np.asarray(masses, dtype=float)
        temps_a = np.asarray(temps, dtype=float)
        charges_a = np.asarray(charges, dtype=float)
        dens_a = np.asarray(dens, dtype=float)
        ns = masses_a.size
        b = (k_tiny**2) * (masses_a * temps_a / charges_a**2)[:, None]
        op = build_finite_wavelength_coulomb_operator(
            jnp.asarray(dens_a),
            jnp.asarray(masses_a),
            jnp.asarray(temps_a),
            nl,
            nm,
            charge=jnp.asarray(charges_a),
        )
        nu_ab = np.asarray(op.pair_frequency)
        mats = np.asarray(
            finite_wavelength_coulomb_species_matrices(
                jnp.asarray(b), nl, nm, masses_a, temps_a, charge=charges_a
            )
        )[..., 0]
        mats0 = np.asarray(
            finite_wavelength_coulomb_species_matrices(
                jnp.zeros_like(jnp.asarray(b)),
                nl,
                nm,
                masses_a,
                temps_a,
                charge=charges_a,
            )
        )[..., 0]
        h_exb = np.zeros((ns, n))
        h_exb[:, 0] = charges_a / temps_a
        total_out = np.zeros((ns, n))
        flr_test_out = np.zeros((ns, n))
        for a in range(ns):
            for s_b in range(ns):
                total_out[a] += nu_ab[a, s_b] * (
                    mats[0, a, s_b] @ h_exb[a] + mats[1, a, s_b] @ h_exb[s_b]
                )
                flr_test_out[a] += nu_ab[a, s_b] * (
                    (mats[0, a, s_b] - mats0[0, a, s_b]) @ h_exb[a]
                )
        ratio = np.linalg.norm(total_out[:, 0]) / np.linalg.norm(flr_test_out[:, 0])
        assert ratio < 1.0e-5


def test_multispecies_finite_wavelength_coulomb_splitting_and_order() -> None:
    """Species splitting and species permutation are exact at finite b."""

    from types import SimpleNamespace
    from gkx.operators.collision import CollisionContext
    from gkx.operators.linear.collision_tables import collision_operator_from_config

    nl, nm = 2, 4
    rng = np.random.default_rng(7)
    h1 = jnp.asarray(
        rng.normal(size=(1, nl, nm, 1, 1, 3))
        + 1j * rng.normal(size=(1, nl, nm, 1, 1, 3))
    )
    b_val = jnp.asarray([[[[0.0, 0.4, 1.2]]]])
    op1 = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.asarray([1.0]),
        mass=jnp.asarray([1.0]),
        temperature=jnp.asarray([1.0]),
        charge=jnp.asarray([1.0]),
        nu=jnp.asarray([0.4]),
        nl=nl,
        nm=nm,
    )
    op2 = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.asarray([0.5, 0.5]),
        mass=jnp.asarray([1.0, 1.0]),
        temperature=jnp.asarray([1.0, 1.0]),
        charge=jnp.asarray([1.0, 1.0]),
        nu=jnp.asarray([0.2, 0.2]),
        nl=nl,
        nm=nm,
    )
    assert op1 is not None and op2 is not None
    out1 = np.asarray(
        op1.apply(CollisionContext(h1, h1, None, SimpleNamespace(b=b_val), None))
    )
    h2 = jnp.concatenate([h1, h1], axis=0)
    b2 = jnp.concatenate([b_val, b_val], axis=0)
    out2 = np.asarray(
        op2.apply(CollisionContext(h2, h2, None, SimpleNamespace(b=b2), None))
    )
    np.testing.assert_allclose(out2[0], out1[0], rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(out2[1], out1[0], rtol=1e-12, atol=1e-13)

    # Species-order invariance: swapping (e, i) -> (i, e) swaps output identically
    m_ei, t_ei, q_ei, n_ei, nu_ei = (
        jnp.asarray([1.0 / 1836.0, 1.0]),
        jnp.asarray([1.0, 1.2]),
        jnp.asarray([-1.0, 1.0]),
        jnp.asarray([1.0, 1.0]),
        jnp.asarray([0.3, 0.02]),
    )
    h_ei = jnp.asarray(
        rng.normal(size=(2, nl, nm, 1, 1, 2))
        + 1j * rng.normal(size=(2, nl, nm, 1, 1, 2))
    )
    rho2 = m_ei * t_ei / q_ei**2
    b_ei = rho2[:, None, None, None] * jnp.asarray([[[0.2, 1.0]]])
    op_ei = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=n_ei,
        mass=m_ei,
        temperature=t_ei,
        charge=q_ei,
        nu=nu_ei,
        nl=nl,
        nm=nm,
    )
    op_ie = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=n_ei[::-1],
        mass=m_ei[::-1],
        temperature=t_ei[::-1],
        charge=q_ei[::-1],
        nu=nu_ei[::-1],
        nl=nl,
        nm=nm,
    )
    assert op_ei is not None and op_ie is not None
    y_ei = np.asarray(
        op_ei.apply(CollisionContext(h_ei, h_ei, None, SimpleNamespace(b=b_ei), None))
    )
    y_ie = np.asarray(
        op_ie.apply(
            CollisionContext(
                h_ei[::-1], h_ei[::-1], None, SimpleNamespace(b=b_ei[::-1]), None
            )
        )
    )
    np.testing.assert_allclose(y_ie[::-1], y_ei, rtol=1e-12, atol=1e-13)


def test_multispecies_finite_wavelength_coulomb_unlike_diff_temp_matches_fourier() -> (
    None
):
    """Unlike-species C^F_ab and C^T_ab at T_a != T_b match independent Fourier and quadrature references."""

    from gkx.operators.linear.collision_tables import (
        finite_wavelength_coulomb_species_matrices,
        finite_wavelength_test_kernel,
    )

    nl, nm = 2, 3
    masses = np.array([2.0, 1.0])
    temps = np.array([0.5, 1.0])
    charges = np.array([-1.0, 1.0])
    rhos = np.sqrt(masses * temps) / np.abs(charges)
    kperp = 1.2
    b = 0.5 * (kperp * rhos) ** 2
    mats = np.asarray(
        finite_wavelength_coulomb_species_matrices(
            jnp.asarray(b[:, None]), nl, nm, masses, temps, charge=charges
        )
    )[..., 0]
    for a, s_b in ((0, 1), (1, 0)):
        mu = float(masses[a] / masses[s_b])
        tau = float(temps[a] / temps[s_b])
        sig = float(np.sign(charges[a] * charges[s_b]))
        ref_f = gyrokinetic_coulomb_pair_field_part_fourier(
            nl, nm, np.sqrt(2.0 * b[a]), np.sqrt(2.0 * b[s_b]), mu, tau, sig
        )
        np.testing.assert_allclose(mats[1, a, s_b], ref_f, rtol=1e-9, atol=1e-10)
        # Sensitivity to T_a / T_b in the test kernel (kills tau=1 mutation).
        k_diff = finite_wavelength_test_kernel(nl, nm, mu, tau)
        k_same = finite_wavelength_test_kernel(nl, nm, mu, 1.0)
        assert float(np.max(np.abs(k_diff - k_same))) > 0.05
        t_diff = (
            mats[0, a, s_b]
            - finite_wavelength_coulomb_species_matrices(
                jnp.zeros((2, 1)), nl, nm, masses, temps, charge=charges
            )[0, a, s_b, :, :, 0]
        ) / b[a]
        np.testing.assert_allclose(np.asarray(t_diff), k_diff, rtol=1e-12, atol=1e-12)


def _species_matrices(b, masses, temps, charges, nl=2, nm=4):
    from gkx.operators.linear.collision_tables import (
        finite_wavelength_coulomb_species_matrices,
    )

    return finite_wavelength_coulomb_species_matrices(
        jnp.asarray(b), nl, nm, masses, temps, charge=charges
    )


@pytest.mark.parametrize(
    ("heavy", "light", "b_light"),
    [
        ((92.0, 1.0, 40.0), (1.0, 1.0, 1.0), 60.0),  # W40+ on D, equal T
        ((92.0, 1.0, 40.0), (1.0, 2.0, 1.0), 20.0),
        ((1.0, 0.5, 1.0), (0.25, 1.0, -1.0), 2.0),  # opposite charges
    ],
)
def test_multispecies_finite_wavelength_coulomb_field_and_slope_match_fourier(
    heavy, light, b_light
) -> None:
    """Field entries and their k_perp^2 derivative at any b against the 1/k^4 reference.

    Species are ``(mass, temperature, charge)``. No other test compares unlike
    pairs with unequal Z/m above b = 32, where both blocks still matter.
    """

    masses, temps, charges = np.array([heavy, light]).T
    b1 = masses * temps / charges**2
    k2 = b_light / b1[1]

    def reference(value):
        bessel = np.sqrt(2.0 * b1 * value)
        return gyrokinetic_coulomb_pair_field_part_fourier(
            2,
            3,
            *bessel,
            masses[0] / masses[1],
            temps[0] / temps[1],
            np.sign(charges[0] * charges[1]),
        )

    def field(value):
        b = jnp.asarray(b1)[:, None] * value
        return _species_matrices(b, masses, temps, charges, 2, 3)[1, 0, 1, :, :, 0]

    np.testing.assert_allclose(field(k2), reference(k2), rtol=0, atol=1e-11)
    step = 1e-4 * k2
    slope = (reference(k2 + step) - reference(k2 - step)) / (2 * step)
    tangent = jax.jvp(field, (k2,), (1.0,))[1]
    scale = np.abs(slope).max()
    np.testing.assert_allclose(tangent, slope, rtol=0, atol=1e-6 * scale)
    gradient = jax.grad(lambda value: jnp.sum(field(value)))(k2)
    assert float(gradient) == pytest.approx(float(tangent.sum()), abs=1e-12 * scale)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ((1.0 / 3672.0, 0.5, -1.0), (1.0, 1.0, 1.0)),
        ((2.0, 1.0, 1.0), (3.0, 1.0, 1.0)),
        ((1.0, 2.0, 1.0), (92.0, 1.0, 40.0)),
    ],
)
def test_multispecies_finite_wavelength_coulomb_particle_flux_law(
    first, second
) -> None:
    """The O(b) density row for density perturbations is classical particle transport.

    ``dh_a/dt = -b_a nu_R [h_a - (Z_a T_b)/(Z_b T_a) h_b - m_a/(m_a + m_b)
    (1 - T_b/T_a)(h_a + h_b)]``: friction between the diamagnetic flows plus heat
    exchange acting on the FLR correction, with ``nu_R = 4/(3 sqrt(pi))
    (1 + v_b^2/v_a^2)^(-3/2) (1 + m_a/m_b)`` per unit pair frequency. The slope
    is ``jax.jvp`` at ``b = 0``.
    """

    masses, temps, charges = np.array([first, second]).T
    b1 = jnp.asarray(masses * temps / charges**2)
    _, slope = jax.jvp(
        lambda k2: _species_matrices(b1[:, None] * k2, masses, temps, charges),
        (0.0,),
        (1.0,),
    )
    for a, c in ((0, 1), (1, 0)):
        speed = temps[c] * masses[a] / (temps[a] * masses[c])  # (v_b / v_a)^2
        rate = 4 / (3 * np.sqrt(np.pi)) * (1 + masses[a] / masses[c])
        rate *= (1 + speed) ** -1.5
        heat = masses[a] / masses.sum() * (1 - temps[c] / temps[a])
        drive = charges[a] * temps[c] / (charges[c] * temps[a])
        got = np.asarray(slope[:, a, c, 0, 0, 0]) / float(b1[a])
        np.testing.assert_allclose(
            got, [-rate * (1 - heat), rate * (drive + heat)], atol=1e-10 * rate
        )


def test_finite_wavelength_coulomb_perpendicular_transport_coefficients() -> None:
    """Classical transport numbers of a Z = 1 plasma, m_e/m_i -> 0, as O(b) slopes.

    In units ``b/tau`` with ``1/tau = 4/(3 sqrt(pi))`` per unit pair frequency:
    ambipolar electron flux 2, thermal force 1/2 (Braginskii's 3/2 less the
    pressure part 1), electron heat 5/4 on ions and sqrt(2) on electrons, whose
    sum plus 3/2 + 1/2 is Braginskii's 4.66; the ion heat coefficient 2 is
    the same sqrt(2) in units of tau_i.
    """

    density, theta = (_flr_moment_vectors()[name] for name in ("density", "energy"))
    b1 = jnp.asarray([1.0e-6, 1.0])
    _, slope = jax.jvp(
        lambda k2: _species_matrices(b1[:, None] * k2, b1, [1.0, 1.0], [-1.0, 1.0]),
        (0.0,),
        (1.0,),
    )
    slope = np.asarray(slope[..., 0]) * 3 * np.sqrt(np.pi) / 4
    electron_ion, response = slope[0, 0, 1] / 1.0e-6, slope[1, 0, 1] / 1.0e-6
    electron_electron = (slope[0, 0, 0] + slope[1, 0, 0]) / 1.0e-6
    ion_ion = slope[0, 1, 1] + slope[1, 1, 1]
    ambipolar = density @ (electron_ion + response) @ density
    assert ambipolar == pytest.approx(-2.0, rel=1e-5)
    assert density @ electron_ion @ theta == pytest.approx(0.5, rel=1e-5)
    assert theta @ electron_ion @ theta == pytest.approx(-1.25, rel=1e-5)
    for like in (electron_electron, ion_ion):
        assert theta @ like @ theta == pytest.approx(-np.sqrt(2.0), rel=1e-10)


def _field_density_entry(b_a: float, mass_ratio: float) -> float:
    """Density entry of the field part for equal T and equal Z/m, to b = 1e9.

    Only ``g = v - v'`` enters it, so it is one integral over the angle between
    ``g`` and ``k_perp``. With ``xi`` its cosine and ``b = (b_a + b_b) / 2``, the
    variable is ``x = b (1 - xi)``. Nothing is shared with the operator.
    """

    from scipy.integrate import quad

    b = 0.5 * b_a * (1.0 + mass_ratio)

    def integrand(x: float) -> float:
        y = x * (2.0 - x / b)  # b (1 - xi^2)
        return y * (1.0 + 2.0 * (b - y)) * np.exp(-y) / b

    value, _ = quad(integrand, 0.0, min(b, 60.0), epsabs=1e-14, epsrel=1e-12)
    like = np.sqrt(2.0 / np.pi) * value
    return 2.0**1.5 * mass_ratio * (1.0 + mass_ratio) ** -1.5 * like


@pytest.mark.parametrize("he4", [1, 0], ids=["D-He4", "He4-D"])
def test_finite_wavelength_coulomb_density_entry_up_to_b_1e9(he4) -> None:
    """Equal Z/m has a layer in the last integral, of width 1/sqrt(b) in angle.

    A rule with fixed resolution loses the entry (0.798 for like species) there.
    """

    b_d = np.array([0.5, 30.0, 1.5e3, 1e4, 1e5, 1e6, 1e7, 1e8, 5e8])
    mass, charge = np.array([1.0, 2.0]), np.array([1.0, 2.0])
    b = b_d * (mass / charge**2)[:, None]
    field = jax.jit(lambda x: _species_matrices(x, mass, [1.0, 1.0], charge)[1])(b)
    for a, c in ((0, 0), (1 - he4, he4)):
        expected = [_field_density_entry(x, mass[a] / mass[c]) for x in b[a]]
        np.testing.assert_allclose(field[a, c, 0, 0], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize(("nl", "nm"), [(16, 31), (20, 8)])
def test_finite_wavelength_coulomb_field_part_is_converged_at_high_order(
    nl, nm, monkeypatch
) -> None:
    """Finite, and equal to a finer rule, where eps^(-2 Nl) overflows."""

    from gkx.operators.linear import collision_tables

    b = jnp.asarray([1.0, 1e9])
    default = collision_tables._pair_field_matrices(b, nl, nm)
    single = collision_tables._pair_field_matrices(b.astype(jnp.float32), nl, nm)
    collision_tables._pair_field_factors.cache_clear()
    monkeypatch.setattr(collision_tables, "_FIELD_NODES", 240)
    monkeypatch.setattr(collision_tables, "_FIELD_STEP", 0.08)
    try:
        finer = collision_tables._pair_field_matrices(b, nl, nm)
    finally:
        collision_tables._pair_field_factors.cache_clear()
    np.testing.assert_allclose(default, finer, rtol=0, atol=1e-12)
    np.testing.assert_allclose(single, finer, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    ("nl", "nm", "dtype", "points"),
    [
        (4, 8, jnp.float32, (0.0, 1.0, 1e3, 1e6, 1e9)),
        (4, 8, jnp.float64, (0.0, 1.0, 1e3, 1e6, 1e9)),
        (20, 8, jnp.float32, (1e3,)),
        (20, 8, jnp.float64, (1e9,)),
    ],
)
def test_finite_wavelength_coulomb_reverse_mode_matches_forward_mode(
    nl, nm, dtype, points
) -> None:
    """``grad`` of the summed and of a weighted field matrix equals ``jvp`` at any b.

    The density entry alone is finite even where the reverse pass overflows.
    """

    from gkx.operators.linear.collision_tables import _pair_field_matrices

    n = nl * nm
    random = np.random.default_rng(753).normal(size=(n, n))
    for weight in (np.ones((n, n)), random):

        def total(b, weight=jnp.asarray(weight, dtype)):
            return jnp.sum(weight * _pair_field_matrices(b, nl, nm))

        def forward(b, total=total):
            return jax.jvp(total, (b,), (jnp.ones_like(b),))[1]

        reverse = jax.grad(total)
        for value in points:
            b = jnp.asarray(value, dtype)
            for wrap in (jax.jit, lambda function: function):
                got, expected = wrap(reverse)(b), wrap(forward)(b)
                assert np.isfinite(got) and np.isfinite(expected)
                # derivatives fall as 1/b or faster; round-off is that of the sum
                error = abs(float(got) - float(expected)) * (1.0 + value)
                assert error < 100 * n * np.finfo(dtype).eps


def test_finite_wavelength_coulomb_checks_concrete_inputs() -> None:
    """Off-ray, negative and non-finite inputs raise; round-off in b is taken out."""

    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
    )

    one = [1.0, 1.0]
    for bad in ([1.0, 2.0], [1.0, 1.00009]):
        with pytest.raises(ValueError, match="gyroradii"):
            _species_matrices(bad, one, one, one)
    for bad in ([-1.0, -1.0], [np.nan, 1.0], [np.inf, np.inf]):
        with pytest.raises(ValueError, match="finite and non-negative"):
            _species_matrices(bad, one, one, one)
    for bad in (np.inf, np.nan, -1.0):
        with pytest.raises(ValueError, match="all finite"):
            _species_matrices(one, [1.0, bad], one, one)
        with pytest.raises(ValueError, match="mass must be positive"):
            build_finite_wavelength_coulomb_operator(one, [1.0, bad], one, 2, 3)
    with pytest.warns(UserWarning, match="tested up to") as caught:
        _species_matrices([1e10, 1e10], one, one, one)
    assert len(caught) == 1
    field = _species_matrices([1.0, 1.0 + 1e-15], one, one, one)[1]
    np.testing.assert_array_equal(field[0, 1], field[1, 0])


def test_deprecated_finite_wavelength_names_keep_working() -> None:
    from gkx.operators.linear.collision_tables import (
        FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT,
        finite_wavelength_coulomb_degree,
    )

    assert FINITE_WAVELENGTH_MAXIMUM_BESSEL_ARGUMENT == 8.0
    with pytest.warns(DeprecationWarning):
        assert finite_wavelength_coulomb_degree(2, 4, 4.0) == 45
    with pytest.warns(DeprecationWarning), pytest.raises(ValueError):
        finite_wavelength_coulomb_degree(2, 4, 8.5)
    b = jnp.asarray([1.0, 50.0])
    with pytest.warns(DeprecationWarning, match="no longer bounds"):
        old = finite_wavelength_coulomb_matrices(b, 2, 4, maximum_bessel_argument=1.0)
    np.testing.assert_array_equal(old, finite_wavelength_coulomb_matrices(b, 2, 4))


def test_multispecies_coulomb_finite_kperp_builds_under_jit() -> None:
    """The config path builds inside jax.jit."""

    # Config runner builds multispecies coulomb_finite_kperp inside jax.jit from
    # GKX's own build_linear_params (which returns concrete jax.Array fields).
    from gkx.config import TimeConfig
    from gkx.operators.linear.params import LinearParams, Species, build_linear_params
    from gkx.solvers.time_runners import _resolve_config_collision_operator

    params_2sp = build_linear_params(
        [
            Species(
                charge=1.0,
                mass=1.0,
                density=1.0,
                temperature=1.0,
                tprim=0.0,
                fprim=0.0,
                nu=0.05,
            ),
            Species(
                charge=-1.0,
                mass=1.0 / 1836.0,
                density=1.0,
                temperature=1.0,
                tprim=0.0,
                fprim=0.0,
                nu=0.05,
            ),
        ]
    )
    time_cfg = TimeConfig(collision_operator="coulomb_finite_kperp")
    G0_stub = jnp.zeros((2, 2, 4, 1, 1, 1), dtype=jnp.complex128)

    @jax.jit
    def resolve_and_freq(nu_scale):
        p = LinearParams(
            density=params_2sp.density,
            mass=params_2sp.mass,
            temp=params_2sp.temp,
            charge_sign=params_2sp.charge_sign,
            nu=params_2sp.nu * nu_scale,
        )
        op = _resolve_config_collision_operator(time_cfg, p, G0_stub)
        return op.pair_frequency

    pf = np.asarray(resolve_and_freq(jnp.asarray(2.0)))
    assert pf.shape == (2, 2) and np.all(np.isfinite(pf)) and pf[0, 1] > 0.0


def test_laguerre_transform_is_well_conditioned_at_high_resolution() -> None:
    """The velocity transform must stay accurate at the resolutions physics needs.

    Storing unweighted Laguerre polynomials makes ``to_grid`` reach 1e14 by
    nl = 16 and 1e19 by nl = 20, because the largest Gauss node grows like
    4*nj, and the separately applied exp(-x) weight then has to cancel a
    growing number of digits. Folding exp(-x/2) into the recurrence bounds the
    stored values by the Szego bound instead, so the round-trip identity stays
    near machine precision.

    Published convergence studies ask for up to J = 16 Laguerre moments, and
    the collisionless zonal-flow residual needs more, so this range has to hold
    with headroom rather than sit at the edge of a cliff.
    """

    from gkx.core_velocity import laguerre_transform

    for resolution in (8, 16, 20, 24, 32, 64, 96):
        to_grid, to_spectral, _ = laguerre_transform(resolution)
        to_grid = np.asarray(to_grid)
        identity = np.abs(to_grid @ np.asarray(to_spectral) - np.eye(resolution)).max()
        assert identity < 1.0e-8, f"nl={resolution} round-trip {identity:.3e}"
        # The Szego bound is what keeps the transform conditioned.
        assert np.abs(to_grid).max() <= 1.0 + 1.0e-9, (
            f"nl={resolution} stores unweighted polynomials again: "
            f"max|to_grid| = {np.abs(to_grid).max():.3e}"
        )


# ---- from test_spitzer_conductivity.py ----
# Physics gate: the Coulomb operator reproduces the Spitzer-Harm conductivity.
#
# The stationary Spitzer problem drives a uniform parallel electric field against
# electron collisions and asks for the resulting current. It is the cheapest
# end-to-end test of a collision operator that has a closed-form answer, and it
# exercises the unlike-species (electron-ion) coefficients that the like-species
# conservation gates cannot reach.
#
# Electrons collide with themselves and with a fixed Maxwellian ion background of
# charge ``Z``. Writing the steady moment balance as ``C N + s = 0``, with ``s``
# the linearized parallel-field drive that survives only in ``(p, j) = (1, 0)``,
# the parallel flow follows from ``u_e = N^{10} v_Te / sqrt(2)``.
#
# Quasineutrality ``n_i Z = n_e`` makes the electron-ion collision frequency scale
# as ``nu_ei ~ n_i Z^2 = n_e Z``, so the total operator is
# ``C_ee^T + C_ee^F + Z C_ei^T`` in units of ``nu_ee``.
#
# The absolute conductivity depends on the normalization convention, of which
# three incompatible ones appear in this literature, so this gate asserts the
# *ratio*
#
#     gamma_E(Z) = sigma(e-e and e-i) / sigma(e-i only)
#
# which is convention free. It is the classic Spitzer-Harm correction to the
# Lorentz-gas conductivity, tabulated in Spitzer & Harm, *Phys. Rev.* 89, 977
# (1953), and it must approach unity as ``Z -> infinity`` because the
# electron-ion term then dominates.


SPITZER_HARM_GAMMA_E = {1: 0.5816, 2: 0.6833, 4: 0.7849, 16: 0.9225}


HERMITE_ORDER = 7


LAGUERRE_ORDER = 2


DIGITS = 40


def collision_blocks(
    hermite: int = HERMITE_ORDER, laguerre: int = LAGUERRE_ORDER
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the electron self-collision and electron-ion test matrices."""

    self_test, self_field = (
        np.asarray(matrix, dtype=float)
        for matrix in coulomb_drift_kinetic_moment_matrices(
            hermite, laguerre, 1.0, 1.0, digits=DIGITS
        )[:2]
    )
    # A fixed Maxwellian ion background is the m_e/m_i -> 0 limit.
    ion_test = np.asarray(
        coulomb_drift_kinetic_moment_matrices(
            hermite, laguerre, 1.0e-12, 1.0, digits=DIGITS
        )[0],
        dtype=float,
    )
    return self_test, self_field, ion_test


def driven_parallel_flow(
    blocks: tuple[np.ndarray, np.ndarray, np.ndarray],
    laguerre: int,
    charge: float,
    *,
    include_self_collisions: bool,
) -> float:
    """Solve the stationary Spitzer problem and return the parallel flow."""

    self_test, self_field, ion_test = blocks
    matrix = charge * ion_test
    if include_self_collisions:
        matrix = matrix + self_test + self_field

    size = matrix.shape[0]
    momentum_index = 1 * (laguerre + 1)
    source = np.zeros(size)
    source[momentum_index] = np.sqrt(2.0)

    # Electron-ion collisions break parallel-momentum conservation, so density
    # is the only exact invariant of the total operator and the only mode that
    # has to be projected out.
    active = tuple(index for index in range(size) if index != 0)
    moments = np.asarray(
        solve_driven_collision_response(
            jnp.asarray(matrix), jnp.asarray(-source), active_modes=active
        )
    )
    return float(moments[momentum_index] / np.sqrt(2.0))


def spitzer_harm_ratio(
    blocks: tuple[np.ndarray, np.ndarray, np.ndarray], laguerre: int, charge: float
) -> float:
    """Return gamma_E = sigma / sigma_Lorentz at the given ion charge."""

    with_self = driven_parallel_flow(
        blocks, laguerre, charge, include_self_collisions=True
    )
    lorentz = driven_parallel_flow(
        blocks, laguerre, charge, include_self_collisions=False
    )
    return with_self / lorentz


@pytest.fixture(scope="module")
def blocks() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return collision_blocks()


def test_spitzer_harm_conductivity_ratio(blocks) -> None:
    """gamma_E(Z) must match the tabulated Spitzer-Harm values."""

    for charge, published in SPITZER_HARM_GAMMA_E.items():
        ratio = spitzer_harm_ratio(blocks, LAGUERRE_ORDER, float(charge))
        relative = abs(ratio - published) / published
        assert relative < 0.015, (
            f"Z={charge}: gamma_E = {ratio:.4f}, Spitzer-Harm {published:.4f}, "
            f"{relative * 100:.2f}% away"
        )


def test_spitzer_ratio_approaches_the_lorentz_limit(blocks) -> None:
    """As Z grows the electron-ion term dominates and gamma_E -> 1."""

    ratios = [
        spitzer_harm_ratio(blocks, LAGUERRE_ORDER, charge)
        for charge in (1.0, 2.0, 4.0, 16.0, 100.0, 1000.0)
    ]
    # Monotone approach from below: electron-electron collisions can only
    # reduce the current relative to the Lorentz gas.
    assert all(0.0 < ratio < 1.0 for ratio in ratios)
    assert all(np.diff(ratios) > 0.0)
    assert ratios[-1] > 0.99, f"gamma_E(Z=1000) = {ratios[-1]:.4f} should approach 1"


def test_spitzer_ratio_converges_with_moment_number() -> None:
    """The ratio must be converged in the Hermite-Laguerre truncation.

    A result that still moves with resolution would not be evidence about the
    operator, only about the truncation.
    """

    coarse = collision_blocks(5, 2)
    fine = collision_blocks(HERMITE_ORDER, LAGUERRE_ORDER)
    for charge in (1.0, 4.0):
        coarse_ratio = spitzer_harm_ratio(coarse, 2, charge)
        fine_ratio = spitzer_harm_ratio(fine, LAGUERRE_ORDER, charge)
        drift = abs(fine_ratio - coarse_ratio) / fine_ratio
        assert drift < 0.01, (
            f"Z={charge}: gamma_E moved {drift * 100:.2f}% between "
            f"(5,2) and ({HERMITE_ORDER},{LAGUERRE_ORDER})"
        )


# ---- from test_collision_operator_cost.py ----
# Performance guard: cost of the collision operators in the linear RHS.
#
# The finite-Larmor Coulomb operator is evaluated once per run at every grid
# point and the RHS applies one stored moment matrix per ``(ky, kx, z)``. That
# storage grows as ``n^2`` in the moment count while the state grows as ``n``
# (0.03 GB at 8 moments on a 32x64x32 grid, 8.6 GB at 128), which is what
# eventually bounds the reachable resolution; docs/operators.rst lists it.
#
# The bounds are ratios against the built-in diagonal operator rather than
# absolute byte counts, so they track the structural cost and tolerate compiler
# and library changes.


GRID = GridConfig(Nx=8, Ny=16, Nz=32, Lx=62.8, Ly=62.8)


def compiled_rhs_cost(collision_operator: str, nl: int, nm: int):
    """Return (flops, bytes, temp_bytes) for one compiled RHS at ``(Nl, Nm)``."""

    config = CycloneBaseCase(grid=GRID)
    grid = build_spectral_grid(config.grid)
    geometry = SAlphaGeometry.from_config(config.geometry)
    parameters = LinearParams(nu=0.05)
    state = jnp.zeros(
        (nl, nm, grid.ky.size, grid.kx.size, grid.z.size),
        dtype=jnp.complex128,
    )
    cache = build_linear_cache(grid, geometry, parameters, nl, nm)
    time_config = dataclasses.replace(
        config.time, collision_operator=collision_operator
    )
    operator = bind_collision_operator(
        _resolve_config_collision_operator(time_config, parameters, state), cache
    )

    def rhs(value):
        return linear_rhs_cached(
            value, cache, parameters, use_jit=False, collision_operator=operator
        )[0]

    compiled = jax.jit(rhs).lower(state).compile()
    analysis = compiled.cost_analysis()
    return (
        float(analysis["flops"]),
        float(analysis["bytes accessed"]),
        float(compiled.memory_analysis().temp_size_in_bytes),
    )


@pytest.mark.parametrize(
    ("nl", "nm", "temp_ratio_bound"),
    [(2, 4, 2.5), (3, 6, 2.5)],
)
def test_finite_larmor_overhead_stays_within_its_measured_envelope(
    nl: int, nm: int, temp_ratio_bound: float
) -> None:
    """The finite-Larmor operator's extra temporary storage must not blow up.

    Measured on this grid (jax 0.12, CPU): 1.0x the diagonal operator at
    (Nl, Nm) = (2, 4) and at (3, 6), since the matrices are evaluated before
    stepping. The bounds are set at two and a half times that, so a regression
    that re-evaluates the operator inside the RHS fails.
    """

    _, _, diagonal_temp = compiled_rhs_cost("lenard_bernstein", nl, nm)
    _, _, coulomb_temp = compiled_rhs_cost("coulomb_finite_kperp", nl, nm)

    assert diagonal_temp > 0.0
    ratio = coulomb_temp / diagonal_temp
    assert ratio < temp_ratio_bound, (
        f"({nl},{nm}): finite-Larmor temporaries are {ratio:.1f}x the "
        f"diagonal operator, above the {temp_ratio_bound}x envelope"
    )


def test_finite_larmor_cost_grows_no_faster_than_the_moment_count_squared() -> None:
    """Cost must track the n^2 matrix, not something steeper.

    Going from 8 to 18 moments raises n^2 by 5.06x. A growth rate materially
    above that would mean the implementation had acquired an extra factor, for
    instance evaluating the operator per Runge-Kutta stage.
    """

    _, _, small = compiled_rhs_cost("coulomb_finite_kperp", 2, 4)
    _, _, large = compiled_rhs_cost("coulomb_finite_kperp", 3, 6)
    moment_ratio = (18 / 8) ** 2
    growth = large / small
    assert growth < 1.5 * moment_ratio, (
        f"temporaries grew {growth:.2f}x for an n^2 ratio of {moment_ratio:.2f}x"
    )


def test_diagonal_operator_stays_cheap() -> None:
    """The built-in operator must not acquire per-point matrix storage.

    It is the fallback for every path that cannot carry a moment operator, so a
    regression here would be felt everywhere.
    """

    _, _, small = compiled_rhs_cost("lenard_bernstein", 2, 4)
    _, _, large = compiled_rhs_cost("lenard_bernstein", 3, 6)
    # Diagonal damping stores O(n) per point, so cost should track the state
    # size (2.25x from 8 to 18 moments), not n^2.
    assert large / small < 4.0, f"diagonal operator grew {large / small:.2f}x"


# ---- from test_end_damping_physics.py ----
# Physics gate: parallel-domain end damping on a linked flux tube.
#
# The end damping is a timestep-free rate (default: 30 thermal transits across
# the layer). The operator is stable at weak rates; the runaway once blamed on
# weak damping (uwplasma/GKX#192) is an over-CFL step (see _EXPECTED_GAMMA).
# References below are measured compatibility regressions, not independent


# One Cyclone-like linked flux tube at the tokamak parity decks' step size. The
# ky is the top of the s-alpha deck's scan, which is where the campaign traced
# the runaway to; nperiod=2 is what gives the tube the two damped end caps at
# all, and every failing case in the parity matrix has it.
_KY_TARGET = 0.55
_NL, _NM, _NZ = 8, 12, 96
_DT = 0.002
_STEPS = 20000
_SAMPLE_STRIDE = 50
_SEED_AMPLITUDE = 1.0e-6

#: Measured at the default end-damping rate (9.1 here); rate 3 gives -0.05585.
#: dt = 0.002 is inside this deck's CFL bound only at Nm <= 12 (0.0023; Nm 24:
#: 0.0014). Above the bound imex2 runs away at rates below ~40, which the old
#: damp_ends_amp/dt reading (rate 50) hid.
_EXPECTED_GAMMA = -0.0553


def _linked_salpha_flux_tube():
    """Return the single-ky linked s-alpha tube and its geometry."""

    grid_full = build_spectral_grid(
        GridConfig(
            Nx=1,
            Ny=16,
            Nz=_NZ,
            Lx=62.8,
            Ly=62.8,
            boundary="linked",
            y0=10.0,
            ntheta=32,
            nperiod=2,
        )
    )
    ky_index = int(np.argmin(np.abs(np.asarray(grid_full.ky) - _KY_TARGET)))
    grid = select_ky_grid(grid_full, ky_index)
    geom = SAlphaGeometry.from_config(GeometryConfig(s_hat=0.8))
    return grid, geom


def test_end_damping_bounds_the_domain_end_mode_at_a_deck_step_size() -> None:
    """Bound the field/end caps and recover the pinned late-time decay rate."""

    with jax.enable_x64():
        grid, geom = _linked_salpha_flux_tube()
        params = linear_params_for_geometry(
            geom,
            tprim=2.49,
            fprim=0.8,
            damp_ends_widthfrac=0.125,
            nu_hermite=1.0,
            nu_laguerre=2.0,
            hypercollisions_const=0.0,
            hypercollisions_kz=1.0,
        )
        cache = build_linear_cache(grid, geom, params, Nl=_NL, Nm=_NM)
        terms = LinearTerms(
            streaming=1.0,
            mirror=1.0,
            curvature=1.0,
            gradb=1.0,
            diamagnetic=1.0,
            collisions=0.0,
            hypercollisions=1.0,
            hyperdiffusion=0.0,
            end_damping=1.0,
            apar=0.0,
            bpar=0.0,
        )

        # Seed the middle of the tube only. The end caps are populated by
        # parallel streaming, so what the trace measures is whether the damping
        # removes that content faster than the boundary mode amplifies it.
        z = np.arange(_NZ)
        profile = np.exp(-0.5 * ((z - _NZ / 2.0) / (0.1 * _NZ)) ** 2)
        seed = np.zeros((_NL, _NM, 1, 1, _NZ), dtype=complex)
        seed[0, 0, 0, 0, :] = _SEED_AMPLITUDE * profile
        G0 = jnp.asarray(seed, dtype=jnp.complex128)

        _G, phi_t, _density = integrate_linear_diagnostics(
            G0,
            grid,
            geom,
            params,
            _DT,
            _STEPS,
            method="imex2",
            terms=terms,
            sample_stride=_SAMPLE_STRIDE,
            species_index=0,
            cache=cache,
        )

    phi = np.asarray(phi_t)[:, 0, 0, :]
    assert np.all(np.isfinite(phi)), "field history went non-finite"

    # Amplitude as a max over z rather than an L2 norm: under the rate reading
    # the field reaches ~1e163, where squaring it overflows float64 and the
    # runaway would be hidden behind an inf instead of measured.
    amplitude = np.max(np.abs(phi), axis=1)
    assert np.max(amplitude) < 1.0e-4, (
        f"peak |phi| {np.max(amplitude):.3e} ran away from the "
        f"{_SEED_AMPLITUDE:.0e} seed"
    )

    # The end caps must hold a negligible share of the mode. Under the rate
    # reading they hold order 10% of it, and then they are the mode.
    damp_profile = np.asarray(cache.damp_profile, dtype=float).reshape(-1)
    if damp_profile.size != _NZ:
        damp_profile = np.asarray(cache.linked_damp_profile, dtype=float).reshape(-1)
        damp_profile = damp_profile[:_NZ]
    end_caps = damp_profile > 0.5 * damp_profile.max()
    assert end_caps.any()
    end_share = float(np.max(np.abs(phi[-1, end_caps]))) / amplitude[-1]
    assert end_share < 1.0e-2, f"end caps hold {end_share:.3e} of the mode"

    times = _DT * _SAMPLE_STRIDE * np.arange(1, amplitude.size + 1)
    late = slice(int(0.6 * amplitude.size), None)
    gamma = float(np.polyfit(times[late], np.log(amplitude[late]), 1)[0])
    assert gamma == pytest.approx(_EXPECTED_GAMMA, abs=1.0e-2)


# ---- from test_hermite_hierarchy_physics.py ----
# Physics gates: the parallel-velocity (Hermite) hierarchy.
#
# One truncated hierarchy underlies every gate here: free streaming pushes free
# energy up in m, a hard truncation reflects it back as recurrence, and what
# the closure does with that pulse decides whether the code can report Landau
# damping, a recurrence time, or a stable design at all. The blocks below keep


def test_closure_coefficient_matches_the_analytic_form() -> None:
    """``R_{M+1}`` must follow the published expression and its limits."""

    for hermite_count in (3, 4, 6, 10, 18, 34, 64, 128):
        order = hermite_count - 1
        expected = (
            order
            / math.sqrt(2.0 * (order + 1.0))
            * math.gamma(order / 2.0)
            / math.gamma((order + 1.0) / 2.0)
        )
        assert hermite_closure_coefficient(hermite_count) == pytest.approx(
            expected, rel=1e-13
        )

        # Strictly dissipative, and approaching the asymptotic 1 - 1/(4M).
        assert 0.0 < expected < 1.0
        assert abs(expected - (1.0 - 1.0 / (4.0 * order))) < 0.05

    # math.gamma overflows from M = 344; the ratio r_M = Gamma(M/2)/Gamma((M+1)/2)
    # obeys r_M r_{M+1} = 2/M exactly, which carries it across that point without
    # Gamma functions.
    r = math.gamma(0.5) / math.gamma(1.0)
    for m in range(1, 4096):
        got = hermite_closure_coefficient(m + 1)
        assert got == pytest.approx(m / math.sqrt(2.0 * (m + 1.0)) * r, rel=1e-11)
        assert m < 2 or abs(got - (1 - 1 / (4 * m))) < 0.4 / m**2
        r = 2.0 / (m * r)

    # The M = 2 member is exactly the Hammett-Perkins three-pole coefficient,
    # which is an independent check on the whole family.
    assert (
        abs(hermite_closure_coefficient(3) - float(np.sqrt(8.0 / np.pi) / np.sqrt(3.0)))
        < 1.0e-14
    )


def _streaming(state, hermite_count, wavenumbers, closure):
    shape = (hermite_count, 1, 1, 1)
    return np.asarray(
        linked_streaming_contribution(
            state,
            phi=jnp.zeros((1, 1, wavenumbers.size), dtype=jnp.complex128),
            apar=None,
            bpar=None,
            Jl=jnp.zeros((1, 1, 1, 1, wavenumbers.size)),
            JlB=jnp.zeros((1, 1, 1, 1, wavenumbers.size)),
            tz=jnp.asarray([1.0]),
            vth=jnp.asarray([1.0]),
            sqrt_p=jnp.sqrt(jnp.arange(1, hermite_count + 1)).reshape(shape),
            sqrt_m=jnp.sqrt(jnp.arange(0, hermite_count)).reshape(shape),
            kpar_scale=jnp.asarray(1.0),
            weight=jnp.asarray(1.0),
            kz=wavenumbers,
            dz=jnp.asarray(1.0),
            hermite_closure=closure,
        )
    )


def test_closure_acts_only_on_the_last_moment_and_dissipates() -> None:
    """The closure must be a sink confined to ``m = M``.

    Confinement is what distinguishes it from hypercollisions, which act over a
    band of high ``m``: the residual and every resolved moment are untouched,
    so the closure cannot bias the physics it is meant to protect.
    """

    hermite_count, points = 8, 32
    wavenumbers = jnp.asarray(2.0 * np.pi * np.fft.fftfreq(points, d=1.0 / points))
    generator = np.random.default_rng(0)
    state = jnp.asarray(
        generator.normal(size=(1, 1, hermite_count, 1, 1, points))
        + 1j * generator.normal(size=(1, 1, hermite_count, 1, 1, points))
    )

    truncated = _streaming(state, hermite_count, wavenumbers, "truncation")
    absorbed = _streaming(state, hermite_count, wavenumbers, "reflectionless")
    difference = absorbed - truncated

    for moment in range(hermite_count - 1):
        assert np.abs(difference[0, 0, moment]).max() == 0.0, (
            f"closure perturbed moment m={moment}, which must stay untouched"
        )
    assert np.abs(difference[0, 0, -1]).max() > 0.0

    # The added term is exactly -R sqrt(M+1) v_th |k_par| G_M.
    coefficient = hermite_closure_coefficient(hermite_count)
    expected = (
        -coefficient
        * math.sqrt(hermite_count)
        * np.asarray(abs_z_periodic(state[:, :, hermite_count - 1], kz=wavenumbers))
    )
    # The matrices are assembled in the ambient precision, so the agreement
    # floor follows it: ~1e-13 under x64, ~1e-4 under the float32 policy.
    tolerance = 1.0e-10 if jnp.zeros(1).dtype == jnp.float64 else 1.0e-3
    scale = max(float(np.abs(expected[0, 0]).max()), 1.0)
    assert np.abs(difference[0, 0, -1] - expected[0, 0]).max() < tolerance * scale

    # Strictly dissipative: it can only remove free energy from the last moment.
    production = float(np.real(np.sum(np.conj(state[0, 0, -1]) * difference[0, 0, -1])))
    assert production < 0.0


def test_free_streaming_conserves_norm_so_g0_cannot_exceed_one() -> None:
    """``|g_0|`` can never exceed its initial value under free streaming.

    The streaming operator is anti-Hermitian, so ``||g||`` is conserved and
    ``|g_0| <= ||g||``. This gate exists because an earlier analysis of this
    very hierarchy reported truncation "reviving" ``|g_0|`` to 8-16x the initial
    amplitude, which this bound makes impossible. Any future measurement that
    reports amplification is measuring something else -- a ratio to a
    quiescent floor, or a different normalization -- and must say so.
    """

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from support.reference_physics import free_streaming_revival

    for hermite in (16, 64):
        _, amplitude = free_streaming_revival(hermite, "truncation")
        assert amplitude.max() <= 1.0 + 1.0e-9, (
            f"N_m={hermite}: |g_0| reached {amplitude.max():.4f} > 1, which "
            "violates norm conservation for an anti-Hermitian operator"
        )
        # And the reflection must be essentially complete, which is the actual
        # indictment of a hard truncation: it dissipates nothing.
        assert amplitude.max() > 0.99, (
            f"N_m={hermite}: truncation revival {amplitude.max():.4f} is lower "
            "than expected for a perfectly reflecting wall"
        )


def test_absorbing_closures_beat_truncation_on_both_metrics() -> None:
    """Both absorbing treatments must suppress revival AND keep the resolved window.

    Reporting revival alone would let a closure that flattens the entire
    hierarchy look perfect, so the resolved-window error against a converged
    reference is gated alongside it.
    """

    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from support.reference_physics import (
        measure_revival,
        resolved_window_error,
    )

    truncation_revival, _ = measure_revival(64, "truncation")
    for closure in ("hypercollisions", "reflectionless"):
        revival, _ = measure_revival(64, closure)
        error = resolved_window_error(64, closure)
        assert revival < 0.1 * truncation_revival, (
            f"{closure}: revival {revival:.4f} is not well below truncation's "
            f"{truncation_revival:.4f}"
        )
        assert error < 0.1, f"{closure}: resolved-window error {error:.3e} too large"


# ---- from test_landau_damping.py ----
# Physics gate: GKX must reproduce the exact kinetic Landau roots.
#
# The reference is the slab gyrokinetic ion-acoustic dispersion relation with
# adiabatic electrons at ``k_perp -> 0``,
#
#     1 + T_i/T_e + zeta Z(zeta) = 0,
#
# solved here from ``scipy.special.wofz`` rather than read from a table, so the
# gate cannot drift with a hard-coded constant.
#
# Three separate traps make a naive version of this test pass while measuring the
# wrong thing, and each is gated explicitly below:
#
# * a collisionless truncated Hermite system has a purely real spectrum, so it has
#   no asymptotic damping to measure at all;
# * the Landau root is not an eigenvalue of the collisional operator either -- it
#   is a pole of the continued response, reached by ``nu -> 0`` extrapolation;
# * a density perturbation with no initial flow is a standing wave, so its phase
#   does not advance and ``omega`` must come from an envelope-and-oscillation fit.


# ``test_landau_damping.py`` carried this as a module-level ``pytestmark``. It
# is applied per test here so that merging cannot extend the float64 skip to
# gates that never had it; the condition and reason are unchanged.
_LANDAU_NEEDS_FLOAT64 = pytest.mark.skipif(
    jnp.zeros(1).dtype != jnp.float64,
    reason="Landau roots need float64; CI runs JAX_ENABLE_X64",
)


@_LANDAU_NEEDS_FLOAT64
def test_landau_preview_uses_a_bounded_palette(tmp_path) -> None:
    fig, ax = plt.subplots()
    ax.plot(np.linspace(0.0, 1.0, 32), np.linspace(0.0, 1.0, 32) ** 2)
    output = tmp_path / "preview.png"

    save_figure(fig, output, palette_colors=256)

    with Image.open(output) as image:
        assert image.mode == "P"
        assert len(image.getcolors()) <= 256


@_LANDAU_NEEDS_FLOAT64
def test_collisionless_hermite_spectrum_is_purely_real() -> None:
    """Free streaming is anti-Hermitian, so a truncation cannot Landau damp.

    This is the gate that stops anyone from ever reading an asymptotic damping
    rate off a collisionless run: there is none, and whatever a fit returns is
    a transient. Getting a plausible number here would mean the streaming
    operator had acquired a spurious dissipative part.
    """

    spectrum = np.linalg.eigvals(operator_matrix(64, 0.0, 1.0))
    assert np.abs(spectrum.real).max() < 1.0e-11, (
        "collisionless Hermite spectrum is not real: "
        f"max |Re lambda| = {np.abs(spectrum.real).max():.3e}"
    )

    # With collisions it must acquire genuine damping, otherwise the gate above
    # would also pass for an operator that does nothing at all.
    collisional = np.linalg.eigvals(operator_matrix(64, 0.05, 1.0))
    assert collisional.real.min() < -1.0e-3


@pytest.mark.slow
@_LANDAU_NEEDS_FLOAT64
@pytest.mark.parametrize(
    ("te_over_ti", "guess", "gamma_tolerance", "omega_tolerance"),
    [
        (1.0, complex(1.4, -0.6), 1.0, 0.5),
        (10.0, complex(2.6, -0.04), 1.0, 0.5),
    ],
)
def test_landau_root_recovered_by_collisional_extrapolation(
    te_over_ti: float,
    guess: complex,
    gamma_tolerance: float,
    omega_tolerance: float,
) -> None:
    """``nu -> 0`` extrapolation must land on the exact root, in percent."""

    exact = exact_root(te_over_ti, guess)
    seed = (1.0, exact.imag, exact.real, 0.0)

    # A shortened scan: the gate needs the extrapolation to be well conditioned,
    # not the figure's resolution.
    nus = _NU_SCAN[::2]
    gammas, omegas = [], []
    for nu in nus:
        times, signal = evolve(
            hermite=64, nu=float(nu), te_over_ti=te_over_ti, t_max=12.0
        )
        gamma, omega = fit_standing_wave(times, signal, (2.0, 9.0), seed)
        gammas.append(gamma)
        omegas.append(omega)

    gamma_zero = float(np.polyfit(nus, gammas, 1)[1])
    omega_zero = float(np.polyfit(nus, omegas, 1)[1])

    gamma_error = 100.0 * abs(gamma_zero - exact.imag) / abs(exact.imag)
    omega_error = 100.0 * abs(omega_zero - exact.real) / abs(exact.real)

    assert gamma_error < gamma_tolerance, (
        f"T_e/T_i={te_over_ti}: gamma {gamma_zero:.6f} vs exact {exact.imag:.6f}"
        f" ({gamma_error:.3f}%)"
    )
    assert omega_error < omega_tolerance, (
        f"T_e/T_i={te_over_ti}: omega {omega_zero:.6f} vs exact {exact.real:.6f}"
        f" ({omega_error:.3f}%)"
    )


@_LANDAU_NEEDS_FLOAT64
def test_temperature_ratio_convention_is_pinned() -> None:
    """``T_e/T_i = 10`` must not be reachable by inverting the ratio.

    GKX's ``tau_e`` is ``T_i/T_e``, the reciprocal of the ratio this test is
    written in. ``T_e = T_i`` cannot tell the two apart, which is exactly how a
    reciprocal slip survives a test suite. Pinning the asymmetric case means a
    future refactor that flips the convention fails here rather than silently
    changing every adiabatic-electron result.
    """

    exact = exact_root(10.0, complex(2.6, -0.04))
    seed = (1.0, exact.imag, exact.real, 0.0)
    times, signal = evolve(hermite=64, nu=0.005, te_over_ti=10.0, t_max=12.0)
    _, omega = fit_standing_wave(times, signal, (2.0, 9.0), seed)

    # The inverted convention puts the frequency near the T_e/T_i = 0.1 branch,
    # which is nowhere near 3.73.
    assert abs(omega - exact.real) / exact.real < 0.02, (
        f"omega {omega:.4f} is not near the T_e/T_i=10 root {exact.real:.4f};"
        " tau_e convention may have been inverted"
    )


@_LANDAU_NEEDS_FLOAT64
def test_recurrence_time_follows_the_square_root_law() -> None:
    """The revival must appear at ``t_rec ~ 2 sqrt(N_m)``, not at ``~N_m``.

    This distinguishes a genuine Hermite recurrence from a generic instability:
    the scaling in ``N_m`` is the fingerprint, and it is what makes adding
    moments a weak remedy.
    """

    observed = []
    for hermite in (16, 64):
        times, signal = evolve(
            hermite=hermite, nu=0.0, te_over_ti=1.0, t_max=3.0 * np.sqrt(hermite)
        )
        envelope = np.abs(signal)
        predicted = 2.0 * np.sqrt(hermite)
        # Look for the revival in a window around the predicted time, compared
        # against the quiet stretch that precedes it.
        search = (times > 0.55 * predicted) & (times < 1.6 * predicted)
        quiet = (times > 0.3 * predicted) & (times <= 0.55 * predicted)
        assert envelope[search].max() > 3.0 * envelope[quiet].mean(), (
            f"N_m={hermite}: no revival found near t_rec={predicted:.1f}"
        )
        observed.append(times[search][np.argmax(envelope[search])] / predicted)

    # Both resolutions must locate the revival at the same multiple of
    # 2 sqrt(N_m); a linear-in-N_m law would make these differ by a factor 2.
    assert abs(observed[0] - observed[1]) < 0.35, (
        f"revival does not scale as sqrt(N_m): ratios {observed}"
    )


# ---- from test_objective_reports_stability.py ----
# Physics: can the linear objective report that a design is stable?
#
# An optimizer follows the objective, so an objective with a floor at zero is not
# merely imprecise -- it can never say "this design is quiet", and wherever the
# physical branch is weak it returns whatever marginal mode happens to sit highest.
#
# That is what the shipped defaults did. Every dissipation amplitude in
# ``_default_gradient_linear_params`` was zero, which leaves a truncated Hermite
# hierarchy with no velocity-space dissipation, so at zero drive the whole spectrum
# sits on the imaginary axis and ``argmax(Re lambda)`` is floored at zero or above.
# Measured on Cyclone at zero drive: ``+9.3e-05`` at ``N_m = 8``, ``+6.4e-14`` at
# 16, ``+1.0e-13`` at 32, at ``|omega|`` between 20 and 90.
#
# Zero drive is the sharpest available check because it needs no reference value.
# With ``tprim = fprim = 0`` there is no free energy in the system, so every mode
# must be damped, and any positive growth rate is numerical by construction.
#
# These would fail if the closure were removed from the defaults, and the
# convergence case would fail if it were replaced by hyperdiffusion, which in this
# path is exactly ``-D_hyper * I`` and so shifts every eigenvalue by a constant
# without restoring resolution.


HERMITE_LADDER = (8, 16, 32)


@pytest.fixture(scope="module")
def cyclone_geometry():
    analytic = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    theta = jnp.linspace(-jnp.pi, jnp.pi, 24, endpoint=False)
    return sample_flux_tube_geometry(analytic, theta)


def _growth(geometry, *, n_hermite: int, drive: float) -> tuple[float, float]:
    params = dataclasses.replace(
        _default_gradient_linear_params(geometry),
        tprim=2.49 * drive,
        fprim=0.8 * drive,
    )
    values = solver_objective_vector_from_geometry(
        geometry,
        selected_ky_index=1,
        n_laguerre=2,
        n_hermite=n_hermite,
        ny=12,
        ly=62.83,
        params_linear=params,
    )
    return float(values[0]), float(values[1])


@pytest.mark.parametrize("n_hermite", HERMITE_LADDER)
def test_zero_drive_is_damped_at_every_hermite_truncation(cyclone_geometry, n_hermite):
    """No free energy, so no growth -- at every truncation, coarse or fine."""

    growth, _ = _growth(cyclone_geometry, n_hermite=n_hermite, drive=0.0)

    assert growth < 0.0, (
        f"objective reports growth {growth:+.4e} at zero drive with "
        f"n_hermite={n_hermite}; with no gradient there is no free energy, so a "
        "non-negative value means the branch selector is returning an "
        "undamped numerical mode"
    )


def test_the_unstable_branch_converges_in_hermite(cyclone_geometry):
    """Refining velocity space must improve the answer, not replace it."""

    measured = [
        _growth(cyclone_geometry, n_hermite=n, drive=1.0) for n in HERMITE_LADDER
    ]
    growths = [item[0] for item in measured]
    frequencies = [item[1] for item in measured]

    assert all(value > 0.0 for value in growths), (
        f"Cyclone at nominal drive must be unstable, got {growths}"
    )
    # One branch, not three: the frequency identifies the mode, and a selector
    # that wandered between branches would move it far more than this.
    assert max(frequencies) - min(frequencies) < 0.05, (
        f"frequency moved across the Hermite ladder ({frequencies}), so the "
        "resolutions are not describing the same mode"
    )
    spread = (max(growths) - min(growths)) / max(growths)
    assert spread < 0.10, (
        f"growth rates {growths} span {spread:.1%} across n_hermite="
        f"{HERMITE_LADDER}; the truncation is not converged"
    )


# ---- from test_validation_gates.py ----
# Physics gates: the validation-gate machinery and the zonal-response metrics it gates.
#
# These are the measurement and pass/fail primitives that every tracked
# comparison runs through -- scalar and family gate reports with their inclusive
# thresholds and fail-closed guards, and the W7-X/Merlo zonal-response trace
# loaders, reference tables, and GAM residual/damping/frequency estimators whose


def test_validation_gate_facade_points_to_focused_modules() -> None:
    import gkx.diagnostics.analysis as metric_analysis
    import gkx.diagnostics.modes as mode_analysis
    import scripts.checks._gates.validation_gates as gates

    assert LateTimeLinearMetrics is metric_analysis.LateTimeLinearMetrics
    assert NonlinearWindowMetrics is metric_analysis.NonlinearWindowMetrics
    assert (
        EigenfunctionComparisonMetrics is mode_analysis.EigenfunctionComparisonMetrics
    )
    assert gates.evaluate_scalar_gate is evaluate_scalar_gate
    assert gates.gate_report_to_dict is gate_report_to_dict
    assert gates.observed_order_gate_report is observed_order_gate_report


def test_validation_gate_primitives_are_public_and_owned_by_diagnostics() -> None:
    metrics = zonal_flow_response_metrics(
        np.linspace(0.0, 2.0, 8), np.linspace(1.0, 0.6, 8)
    )
    assert isinstance(metrics, ZonalFlowResponseMetrics)
    assert validation_gates.observed_order_gate_report is observed_order_gate_report
    assert (
        validation_gates.branch_continuity_gate_report is branch_continuity_gate_report
    )
    assert (
        validation_gates.nonlinear_heat_flux_convergence_gate_report
        is nonlinear_heat_flux_convergence_gate_report
    )


def test_scalar_gate_and_json_report_are_strict_and_serializable() -> None:
    passed = evaluate_scalar_gate("gamma", 1.01, 1.0, atol=0.0, rtol=0.02)
    failed = evaluate_scalar_gate("omega", 0.7, 1.0, atol=0.0, rtol=0.02)
    near_zero = evaluate_scalar_gate(
        "zonal_residual", 1.0e-4, 0.0, atol=2.0e-4, rtol=0.0
    )
    report = gate_report("case", "reference", [passed, failed, near_zero])
    payload = gate_report_to_dict(report)

    assert isinstance(passed, ScalarGateResult)
    assert isinstance(report, GateReport)
    assert report.passed is False
    assert payload["gates"][0]["metric"] == "gamma"
    assert payload["gates"][1]["passed"] is False
    assert payload["gates"][2]["rel_error"] is None
    json.dumps(payload, allow_nan=False)

    with pytest.raises(ValueError):
        gate_report("empty", "reference", [])
    with pytest.raises(ValueError):
        evaluate_scalar_gate("bad", 1.0, 1.0, atol=-1.0, rtol=0.0)


def test_scalar_gate_thresholds_are_inclusive_and_nonfinite_values_fail() -> None:
    exact_combined = evaluate_scalar_gate(
        "combined_tol", 1.25, 1.0, atol=0.05, rtol=0.20
    )
    just_over = evaluate_scalar_gate("combined_tol", 1.2501, 1.0, atol=0.05, rtol=0.20)
    exact_zero_ref = evaluate_scalar_gate(
        "zero_ref", -2.0e-4, 0.0, atol=2.0e-4, rtol=0.0
    )
    just_over_zero_ref = evaluate_scalar_gate(
        "zero_ref", 2.01e-4, 0.0, atol=2.0e-4, rtol=0.0
    )

    assert exact_combined.passed is True
    assert just_over.passed is False
    assert exact_zero_ref.passed is True
    assert just_over_zero_ref.passed is False

    nonfinite_report = gate_report(
        "nonfinite",
        "synthetic",
        (
            evaluate_scalar_gate("nan_observed", np.nan, 1.0, atol=1.0, rtol=0.0),
            evaluate_scalar_gate("inf_observed", np.inf, 1.0, atol=1.0, rtol=0.0),
            evaluate_scalar_gate("inf_reference", 1.0, np.inf, atol=1.0, rtol=0.0),
        ),
    )
    payload = gate_report_to_dict(nonfinite_report)

    assert nonfinite_report.passed is False
    assert np.isinf(nonfinite_report.max_abs_error)
    assert all(gate.passed is False for gate in nonfinite_report.gates)
    assert payload["max_abs_error"] is None
    assert payload["gates"][0]["observed"] is None
    assert payload["gates"][1]["observed"] is None
    assert payload["gates"][2]["reference"] is None
    json.dumps(payload, allow_nan=False)


def test_family_gate_thresholds_are_inclusive_at_documented_bounds() -> None:
    eigen = eigenfunction_gate_report(
        EigenfunctionComparisonMetrics(overlap=0.95, relative_l2=0.25, phase_shift=0.0),
        case="mode",
        source="synthetic",
        min_overlap=0.95,
        max_relative_l2=0.25,
    )
    order = observed_order_gate_report(
        ObservedOrderMetrics(
            step_sizes=np.array([0.4, 0.2, 0.1]),
            errors=np.array([4.0e-3, 2.0e-3, 1.0e-3]),
            orders=np.array([1.5, 1.5]),
            asymptotic_order=2.0,
        ),
        case="order",
        source="synthetic",
        min_asymptotic_order=2.0,
        min_pairwise_order=1.5,
        max_final_error=1.0e-3,
    )
    branch = branch_continuity_gate_report(
        BranchContinuationMetrics(
            ky=np.array([0.1, 0.2, 0.3]),
            gamma=np.array([0.1, 0.15, 0.2]),
            omega=np.array([1.0, 1.1, 1.2]),
            rel_gamma_jumps=np.array([0.5, 0.25]),
            rel_omega_jumps=np.array([0.25, 0.1]),
            max_rel_gamma_jump=0.5,
            max_rel_omega_jump=0.25,
            min_successive_overlap=0.95,
        ),
        case="branch",
        source="synthetic",
        max_rel_gamma_jump=0.5,
        max_rel_omega_jump=0.25,
        min_successive_overlap=0.95,
    )

    assert eigen.passed is True
    assert order.passed is True
    assert branch.passed is True


def test_validation_gate_family_helpers_cover_physics_observables() -> None:
    linear = LateTimeLinearMetrics(
        gamma_fit=1.0,
        omega_fit=2.0,
        gamma_tail_mean=1.0,
        omega_tail_mean=2.0,
        gamma_tail_std=0.01,
        omega_tail_std=0.02,
        tmin=1.0,
        tmax=2.0,
        nsamples=10,
        signal_source="mode",
    )
    nonlinear = NonlinearWindowMetrics(
        tmin=1.0,
        tmax=2.0,
        nsamples=10,
        heat_flux_mean=1.0,
        heat_flux_std=0.1,
        heat_flux_rms=1.05,
        wphi_mean=2.0,
        wphi_std=0.2,
        wg_mean=3.0,
        wg_std=0.3,
        phi_mode_envelope_mean=4.0,
        phi_mode_envelope_std=0.4,
        phi_mode_envelope_max=4.5,
    )
    nonlinear_convergence = NonlinearHeatFluxConvergenceMetrics(
        tmin=10.0,
        tmax=20.0,
        nsamples=12,
        # Explicit: the convergence gate divides the standard error by the
        # INDEPENDENT sample count, and a metrics object built by hand defaults
        # it to zero so it cannot pass a statistical gate by omission.
        n_eff=12.0,
        tau_ac=0.0,
        heat_flux_mean=1.0,
        heat_flux_std=0.02,
        heat_flux_cv=0.02,
        heat_flux_rms=1.0002,
        terminal_tmin=15.0,
        terminal_tmax=20.0,
        terminal_nsamples=6,
        terminal_heat_flux_mean=1.01,
        mean_rel_delta=0.01,
        trend=0.02,
        abs_trend=0.02,
        start_fraction=0.5,
        terminal_fraction=0.5,
    )
    zonal = ZonalFlowResponseMetrics(
        initial_level=1.0,
        initial_policy="first_abs",
        residual_level=0.2,
        residual_std=0.01,
        response_rms=0.3,
        gam_frequency=2.0,
        gam_damping_rate=0.1,
        damping_method="branchwise_extrema",
        frequency_method="hilbert_phase",
        peak_count=4,
        peak_fit_count=4,
        tmin=0.0,
        tmax=10.0,
        fit_tmin=0.0,
        fit_tmax=5.0,
        peak_times=np.array([1.0, 2.0]),
        peak_envelope=np.array([0.5, 0.4]),
        max_peak_times=np.array([1.0]),
        max_peak_values=np.array([0.5]),
        min_peak_times=np.array([2.0]),
        min_peak_values=np.array([-0.4]),
    )

    assert (
        linear_metrics_gate_report(linear, linear, case="linear", source="self").passed
        is True
    )
    assert (
        nonlinear_window_gate_report(
            nonlinear, nonlinear, case="nonlinear", source="self"
        ).passed
        is True
    )
    assert (
        nonlinear_heat_flux_convergence_gate_report(
            nonlinear_convergence,
            case="nonlinear_convergence",
            source="self",
            max_mean_rel_delta=0.02,
            max_cv=0.03,
            max_abs_trend=0.03,
            min_samples=12,
        ).passed
        is True
    )
    assert (
        zonal_response_gate_report(
            zonal,
            zonal,
            case="zonal",
            source="self",
            residual_atol=0.0,
            frequency_atol=0.0,
            damping_atol=0.0,
        ).passed
        is True
    )
    assert (
        eigenfunction_gate_report(
            EigenfunctionComparisonMetrics(
                overlap=0.99, relative_l2=0.01, phase_shift=0.0
            ),
            case="mode",
            source="self",
        ).passed
        is True
    )


def test_order_and_branch_gates_preserve_open_lane_failures() -> None:
    observed = ObservedOrderMetrics(
        step_sizes=np.array([0.4, 0.2, 0.1]),
        errors=np.array([0.01, 0.02, 0.002]),
        orders=np.array([-1.0, 3.32192809]),
        asymptotic_order=3.32192809,
    )
    order_report = observed_order_gate_report(
        observed,
        case="nonmonotone",
        source="synthetic",
        min_asymptotic_order=1.0,
        min_pairwise_order=0.0,
    )
    assert order_report.passed is False
    assert order_report.gates[1].metric == "min_pairwise_order_deficit"

    branch = BranchContinuationMetrics(
        ky=np.array([0.1, 0.2]),
        gamma=np.array([0.1, 0.3]),
        omega=np.array([1.0, 1.1]),
        rel_gamma_jumps=np.array([0.666]),
        rel_omega_jumps=np.array([0.091]),
        max_rel_gamma_jump=0.666,
        max_rel_omega_jump=0.091,
        min_successive_overlap=None,
    )
    branch_report = branch_continuity_gate_report(
        branch,
        case="branch",
        source="synthetic",
        max_rel_gamma_jump=0.5,
        max_rel_omega_jump=0.5,
        min_successive_overlap=0.95,
    )
    assert branch_report.passed is False
    assert branch_report.gates[-1].metric == "successive_overlap_deficit"


def test_nonlinear_window_gate_optional_envelope_policy_is_explicit() -> None:
    reference = NonlinearWindowMetrics(
        tmin=1.0,
        tmax=2.0,
        nsamples=8,
        heat_flux_mean=1.0,
        heat_flux_std=0.1,
        heat_flux_rms=1.1,
        wphi_mean=2.0,
        wphi_std=0.2,
        wg_mean=3.0,
        wg_std=0.3,
        phi_mode_envelope_mean=1.0,
        phi_mode_envelope_std=0.1,
        phi_mode_envelope_max=1.2,
    )
    envelope_mismatch = NonlinearWindowMetrics(
        tmin=1.0,
        tmax=2.0,
        nsamples=8,
        heat_flux_mean=1.0,
        heat_flux_std=0.1,
        heat_flux_rms=1.1,
        wphi_mean=2.0,
        wphi_std=0.2,
        wg_mean=3.0,
        wg_std=0.3,
        phi_mode_envelope_mean=2.0,
        phi_mode_envelope_std=0.1,
        phi_mode_envelope_max=2.2,
    )
    unresolved_mode = NonlinearWindowMetrics(
        tmin=1.0,
        tmax=2.0,
        nsamples=8,
        heat_flux_mean=1.0,
        heat_flux_std=0.1,
        heat_flux_rms=1.1,
        wphi_mean=2.0,
        wphi_std=0.2,
        wg_mean=3.0,
        wg_std=0.3,
        phi_mode_envelope_mean=None,
        phi_mode_envelope_std=None,
        phi_mode_envelope_max=None,
    )

    envelope_report = nonlinear_window_gate_report(
        envelope_mismatch,
        reference,
        case="window",
        source="synthetic",
        rtol=0.1,
    )
    excluded_report = nonlinear_window_gate_report(
        envelope_mismatch,
        reference,
        case="window",
        source="synthetic",
        rtol=0.1,
        include_envelope=False,
    )
    unresolved_report = nonlinear_window_gate_report(
        unresolved_mode,
        reference,
        case="window",
        source="synthetic",
        rtol=0.1,
    )

    assert envelope_report.passed is False
    assert envelope_report.gates[-1].metric == "phi_mode_envelope_mean"
    assert excluded_report.passed is True
    assert [gate.metric for gate in excluded_report.gates] == [
        "heat_flux_mean",
        "heat_flux_rms",
        "wphi_mean",
        "wg_mean",
    ]
    assert unresolved_report.passed is True
    assert len(unresolved_report.gates) == 4


def test_validation_gate_threshold_guards_are_fail_closed() -> None:
    convergence = NonlinearHeatFluxConvergenceMetrics(
        tmin=10.0,
        tmax=20.0,
        nsamples=8,
        heat_flux_mean=1.0,
        heat_flux_std=0.1,
        heat_flux_cv=0.1,
        heat_flux_rms=1.01,
        terminal_tmin=15.0,
        terminal_tmax=20.0,
        terminal_nsamples=4,
        terminal_heat_flux_mean=1.02,
        mean_rel_delta=0.02,
        trend=0.03,
        abs_trend=0.03,
        start_fraction=0.5,
        terminal_fraction=0.5,
    )
    order = ObservedOrderMetrics(
        step_sizes=np.array([0.4, 0.2]),
        errors=np.array([0.02, 0.01]),
        orders=np.array([1.0]),
        asymptotic_order=1.0,
    )
    branch = BranchContinuationMetrics(
        ky=np.array([0.1, 0.2]),
        gamma=np.array([0.1, 0.2]),
        omega=np.array([1.0, 1.1]),
        rel_gamma_jumps=np.array([0.5]),
        rel_omega_jumps=np.array([0.1]),
        max_rel_gamma_jump=0.5,
        max_rel_omega_jump=0.1,
        min_successive_overlap=0.9,
    )

    with pytest.raises(ValueError, match="non-negative"):
        nonlinear_heat_flux_convergence_gate_report(
            convergence,
            case="heat",
            source="synthetic",
            max_cv=-0.1,
        )
    with pytest.raises(ValueError, match="min_samples"):
        nonlinear_heat_flux_convergence_gate_report(
            convergence,
            case="heat",
            source="synthetic",
            min_samples=0,
        )
    with pytest.raises(ValueError, match="min_overlap"):
        eigenfunction_gate_report(
            EigenfunctionComparisonMetrics(
                overlap=0.9,
                relative_l2=0.1,
                phase_shift=0.0,
            ),
            case="mode",
            source="synthetic",
            min_overlap=1.01,
        )
    with pytest.raises(ValueError, match="relative_l2"):
        eigenfunction_gate_report(
            EigenfunctionComparisonMetrics(
                overlap=0.9,
                relative_l2=0.1,
                phase_shift=0.0,
            ),
            case="mode",
            source="synthetic",
            max_relative_l2=-0.1,
        )
    with pytest.raises(ValueError, match="min_asymptotic_order"):
        observed_order_gate_report(
            order,
            case="order",
            source="synthetic",
            min_asymptotic_order=-1.0,
        )
    with pytest.raises(ValueError, match="min_pairwise_order"):
        observed_order_gate_report(
            order,
            case="order",
            source="synthetic",
            min_asymptotic_order=1.0,
            min_pairwise_order=-1.0,
        )
    with pytest.raises(ValueError, match="max_final_error"):
        observed_order_gate_report(
            order,
            case="order",
            source="synthetic",
            min_asymptotic_order=1.0,
            max_final_error=-1.0,
        )
    with pytest.raises(ValueError, match="maximum relative jumps"):
        branch_continuity_gate_report(
            branch,
            case="branch",
            source="synthetic",
            max_rel_gamma_jump=-0.1,
            max_rel_omega_jump=0.2,
        )
    with pytest.raises(ValueError, match="min_successive_overlap"):
        branch_continuity_gate_report(
            branch,
            case="branch",
            source="synthetic",
            max_rel_gamma_jump=1.0,
            max_rel_omega_jump=1.0,
            min_successive_overlap=-0.1,
        )


# ---- from test_zonal_validation.py ----


GAMMA_GATE_ATOL_R0_OVER_VI = 0.03


MERLO_R0 = 2.77778


def _merlo_like_gam_trace(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """A damped GAM on a residual, plus the ripple that broke the old estimator.

    The second term is a weakly damped, higher-frequency ripple -- what
    velocity-space recurrence actually adds to a collisionless Hermite trace. It
    puts shallow extra extrema inside the fit window, and a four-extrema
    log-linear fit resolves them at one output cadence and not at another. That
    is the mechanism that moved the shipped gamma_GAM by 52 percent when only
    the diagnostic sample spacing changed, at identical physics.
    """

    t = np.linspace(0.0, 60.0, n_samples)
    gam = 0.2 + np.exp(-0.066 * t) * np.cos(0.845 * t)
    ripple = 0.08 * np.exp(-0.02 * t) * np.cos(4.2 * t + 2.1)
    return t, gam + ripple


def _gamma_r0_over_vi(t: np.ndarray, y: np.ndarray, mode: str) -> float:
    metrics = zonal_flow_response_metrics(
        t,
        y,
        tail_fraction=0.3,
        initial_policy="first_abs",
        peak_fit_max_peaks=4,
        damping_fit_mode=mode,
        frequency_fit_mode="hilbert_phase",
        fit_window_tmax=30.0,
    )
    return -float(metrics.gam_damping_rate) * MERLO_R0


def test_period_rms_damping_is_independent_of_the_diagnostic_output_cadence() -> None:
    """The gated GAM damping must not move when only the output cadence changes.

    Output cadence carries no physics: the same trajectory written out twice as
    often has to give the same damping rate. The retired branchwise-extrema fit
    did not -- it moved by more than its own gate tolerance, so its PASS was a
    property of ``sample_stride`` rather than of the solver. This pins that the
    period-RMS envelope estimator is flat across a 4x cadence span while the
    extrema fit is not.
    """

    cadences = [(4801, "0.0125"), (2401, "0.025"), (1201, "0.05")]
    envelope = []
    extrema = []
    for n_samples, _label in cadences:
        t, y = _merlo_like_gam_trace(n_samples)
        envelope.append(_gamma_r0_over_vi(t, y, "period_rms_envelope"))
        extrema.append(_gamma_r0_over_vi(t, y, "branchwise_extrema"))

    envelope_spread = max(envelope) - min(envelope)
    extrema_spread = max(extrema) - min(extrema)

    assert envelope_spread < 0.1 * GAMMA_GATE_ATOL_R0_OVER_VI
    assert extrema_spread > GAMMA_GATE_ATOL_R0_OVER_VI
    assert all(np.isfinite(envelope))


def test_period_rms_damping_recovers_a_known_decay_rate() -> None:
    """The estimator has to be right, not only stable."""

    t = np.linspace(0.0, 60.0, 4801)
    for truth in (0.03, 0.06, 0.10):
        response = 0.2 + np.exp(-truth * t) * np.cos(0.8 * t)
        metrics = zonal_flow_response_metrics(
            t,
            response,
            initial_policy="first_abs",
            damping_fit_mode="period_rms_envelope",
            frequency_fit_mode="hilbert_phase",
            fit_window_tmax=30.0,
        )
        # A sliding one-period RMS reads a decaying sinusoid about 1-2 percent
        # low, because one window of a decaying signal is not one window of a
        # stationary one. That bias is deterministic and far inside the gate.
        assert metrics.gam_damping_rate == pytest.approx(truth, rel=0.03)
        assert metrics.damping_fit_tmax > metrics.damping_fit_tmin


def test_period_rms_damping_ignores_a_slowly_drifting_offset() -> None:
    """A drifting oscillation centre must not leak into the damping rate.

    The residual subtraction uses one number for the whole trace, so at early
    times the oscillation is not centred on it. Branch-wise extrema fits inherit
    that offset; a sliding one-period mean removes it wherever it sits.
    """

    t = np.linspace(0.0, 60.0, 4801)
    oscillation = np.exp(-0.06 * t) * np.cos(0.8 * t)
    flat = zonal_flow_response_metrics(
        t,
        0.2 + oscillation,
        initial_policy="first_abs",
        damping_fit_mode="period_rms_envelope",
        frequency_fit_mode="hilbert_phase",
        fit_window_tmax=30.0,
    )
    drifting = zonal_flow_response_metrics(
        t,
        0.2 + 0.08 * np.exp(-0.05 * t) + oscillation,
        initial_policy="first_abs",
        damping_fit_mode="period_rms_envelope",
        frequency_fit_mode="hilbert_phase",
        fit_window_tmax=30.0,
    )

    shift = abs(drifting.gam_damping_rate - flat.gam_damping_rate) * MERLO_R0
    assert shift < 0.1 * GAMMA_GATE_ATOL_R0_OVER_VI


# ---- the no-argument demo reports its own eigenvalue ----------------------
#
# The demo is the first thing most people run, so the number it prints is the
# first evidence anyone has about whether this code works. It is a coarse
# small configuration on purpose (Nl = 16, Nm = 48, Nz = 24), chosen to reproduce
# the GX Cyclone reference to 2%; the eigenvalue of the operator the demo builds
# is the number it must print.
# What is not fine is printing a growth rate that disagrees with it. At the
# original dt = 0.03 over 500 steps the demo printed 0.089982 against a
# certified 0.103263, 12.9 percent low, and said so in four warnings that a
# newcomer has no way to weigh.
#
# This gate runs the demo's own settings twice -- time integration, as the demo
# does, and the certified Krylov eigensolver -- and requires them to agree. It
# is the check that would have caught the drift, and it fails if anyone shortens
# the horizon or raises the step back over the CFL bound.


def _demo_case(tmp_path):
    """Write and load the demo's deck exactly as the demo itself does."""

    from gkx.cli import default_demo_toml_text

    deck = tmp_path / "demo.toml"
    deck.write_text(default_demo_toml_text(), encoding="utf-8")
    return deck


@pytest.mark.slow
@pytest.mark.parametrize("ky", [0.3, 0.4])
def test_the_demo_reports_the_eigenvalue_of_the_case_it_builds(tmp_path, ky) -> None:
    from gkx.cli import DEFAULT_DEMO_SETTINGS
    from gkx.runtime import (
        run_runtime_linear,
    )
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    settings = DEFAULT_DEMO_SETTINGS
    cfg, _data = load_runtime_from_toml(_demo_case(tmp_path))

    shared = dict(
        ky_target=ky,
        Nl=int(settings["Nl"]),
        Nm=int(settings["Nm"]),
    )
    integrated = run_runtime_linear(
        cfg,
        solver="time",
        method=str(settings["method"]),
        dt=float(settings["dt"]),
        steps=int(settings["steps"]),
        sample_stride=int(settings["sample_stride"]),
        **shared,
    )
    certified = run_runtime_linear(cfg, solver="krylov", **shared)

    assert certified.gamma > 0.0, "the demo case should be unstable"
    relative = abs(integrated.gamma - certified.gamma) / abs(certified.gamma)
    assert relative < 0.01, (
        f"the demo's time-integrated gamma {integrated.gamma:.6f} disagrees with "
        f"the certified eigenvalue {certified.gamma:.6f} of the same case by "
        f"{100 * relative:.1f}%. The demo is the first number anyone sees from "
        "this code; if its horizon is too short or its step is over the CFL "
        "bound, it prints a biased growth rate. Restore dt and steps rather "
        "than widening this tolerance."
    )
    reference = _cyclone_reference(ky)
    assert abs(integrated.gamma / reference[0] - 1.0) < 0.02
    assert abs(integrated.omega / reference[1] - 1.0) < 0.02


def _cyclone_reference(ky: float) -> tuple[float, float]:
    """GX (gamma, omega) of the Cyclone adiabatic-electron case at ``ky``."""

    from gkx.benchmarking_shared import load_cyclone_reference

    ref = load_cyclone_reference()
    index = int(abs(ref.ky - ky).argmin())
    return float(ref.gamma[index]), float(ref.omega[index])


# ---- linearized Landau operator at any resolution ----
# The default collision operator. Gates: exact invariants, H-theorem, agreement
# with the independently generated multiprecision tables of Frei et al., the
# Sugama test part, Spitzer-Harm, and differentiability in nu.

from gkx.operators.linear.collision_tables import (  # noqa: E402
    linearized_landau_blocks,
    linearized_landau_species_matrices,
)
from gkx.operators.linear.collisions import (  # noqa: E402
    apply_linearized_landau,
    apply_multispecies_collision_moment_matrix,
)
from scipy.integrate import quad  # noqa: E402
from scipy.special import erf  # noqa: E402
from support.reference_physics import (  # noqa: E402
    drift_kinetic_improved_sugama_pair_matrices,
    drift_kinetic_sugama_pair_matrices,
)


def _invariant_vectors(nl: int, nm: int) -> tuple[np.ndarray, ...]:
    """Density, parallel momentum and energy in the signed ``p*Nl+j`` basis."""

    density, momentum, energy = (np.zeros(nl * nm) for _ in range(3))
    density[0] = 1.0
    momentum[nl] = 1.0
    energy[2 * nl], energy[1] = 1.0 / np.sqrt(2.0), 1.0  # x_par^2 + x_perp^2
    return density, momentum, energy


BLOCK_MODELS = ("landau", "sugama", "improved_sugama")


@pytest.mark.parametrize("model", BLOCK_MODELS)
@pytest.mark.parametrize("layout", [(2, 4), (4, 8), (6, 12)])
def test_landau_conserves_and_obeys_the_h_theorem(layout, model) -> None:
    test, field = linearized_landau_pair_matrices(*layout, model=model)
    matrix = test + field
    scale = np.abs(matrix).max()
    for vector in _invariant_vectors(*layout):
        assert np.abs(vector @ matrix).max() < 1e-13 * scale
        assert np.abs(matrix @ vector).max() < 1e-13 * scale
    assert np.abs(matrix - matrix.T).max() < 1e-13 * scale
    eigenvalues = np.linalg.eigvalsh(matrix)
    assert eigenvalues.max() < 1e-13 * scale
    assert int(np.sum(eigenvalues > -1e-10 * scale)) == 3  # only the invariants


def test_landau_matches_the_multiprecision_coulomb_tables() -> None:
    """Same operator as Frei et al.'s tables, which use twice GKX's nu."""

    test, field = linearized_landau_pair_matrices(3, 6)
    sign = np.tile((-1.0) ** np.arange(3), 6)  # paper's unsigned Laguerre convention
    published = sum(
        np.asarray(m, dtype=float)
        for m in coulomb_drift_kinetic_moment_matrices(5, 2, 1.0, 1.0, digits=40)[:2]
    )
    assert np.abs(2.0 * (test + field) - np.outer(sign, sign) * published).max() < 1e-12
    eight = load_collision_moment_matrix("coulomb")
    small = 2.0 * sum(linearized_landau_pair_matrices(2, 4))
    kept = eight != 0.0  # the published six-moment truncation
    assert np.abs(small[kept] - eight[kept]).max() < 1e-12


@pytest.mark.parametrize("mass_ratio", [1.0, 5.446623093681917e-4, 1836.0])
def test_landau_test_part_equals_sugama_at_equal_temperature(mass_ratio) -> None:
    with jax.enable_x64(True):
        sugama = np.asarray(
            drift_kinetic_sugama_pair_matrices(
                jnp.asarray(mass_ratio, dtype=jnp.float64),
                jnp.asarray(1.0, dtype=jnp.float64),
            )[0]
        )
    landau = 2.0 * linearized_landau_pair_matrices(2, 4, mass_ratio, 1.0)[0]
    kept = sugama != 0.0
    assert np.abs(landau[kept] - sugama[kept]).max() < 1e-12 * np.abs(sugama).max()


MASS_TEMPERATURE_RATIOS = (
    (1.0, 1.0),
    (1.0, 3.0),
    (2.0, 0.5),
    (5.446623093681917e-4, 1.0),
    (5.446623093681917e-4, 3.0),
    (1836.0, 0.3),
)


@pytest.mark.parametrize("model", ["sugama", "improved_sugama"])
@pytest.mark.parametrize("mass_ratio, temperature_ratio", MASS_TEMPERATURE_RATIOS)
def test_sugama_models_reproduce_the_published_appendix_c_coefficients(
    model, mass_ratio, temperature_ratio
) -> None:
    """Frei, Ernst & Ricci (2022) Appendix C, test and field, at every mass and T ratio.

    The tables are the six-moment truncation (zero outside it); GKX's frequency
    is half of theirs.
    """

    published = (
        drift_kinetic_sugama_pair_matrices
        if model == "sugama"
        else drift_kinetic_improved_sugama_pair_matrices
    )
    with jax.enable_x64(True):
        expected = [
            np.asarray(m)
            for m in published(
                jnp.asarray(mass_ratio, dtype=jnp.float64),
                jnp.asarray(temperature_ratio, dtype=jnp.float64),
            )
        ]
    computed = linearized_landau_pair_matrices(
        2, 4, mass_ratio, temperature_ratio, model=model
    )
    for table, matrix in zip(expected, computed):
        kept = table != 0.0
        assert kept.sum() > 10
        assert (
            np.abs(2.0 * matrix[kept] - table[kept]).max() < 1e-11 * np.abs(table).max()
        )


def _species_operator(model, masses, temperatures, densities, layout=(4, 8)):
    """Dense multispecies operator with self-consistent rates (Z = 1) and weights."""

    masses, temperatures, densities = map(np.asarray, (masses, temperatures, densities))
    pairs = linearized_landau_species_matrices(*layout, masses, temperatures, model)
    rate = densities / (np.sqrt(masses) * temperatures**1.5)
    pair = rate[:, None] * densities[None, :] / densities[:, None]
    size, n = len(masses), layout[0] * layout[1]
    matrix = np.zeros((size * n, size * n))
    for a in range(size):
        for b in range(size):
            matrix[a * n : (a + 1) * n, b * n : (b + 1) * n] += (
                pair[a, b] * pairs[1][a, b]
            )
            matrix[a * n : (a + 1) * n, a * n : (a + 1) * n] += (
                pair[a, b] * pairs[0][a, b]
            )
    return matrix, np.repeat(densities * temperatures, n), n


SPECIES_SETS = (
    ([1.0, 5.446623093681917e-4], [1.0, 3.0], [1.0, 1.0]),
    ([1.0, 4.0], [1.0, 0.7], [1.0, 0.6]),
    ([1.0, 5.446623093681917e-4, 4.0], [1.0, 3.0, 0.7], [1.0, 1.0, 0.6]),
)


@pytest.mark.parametrize("model", BLOCK_MODELS)
@pytest.mark.parametrize("masses, temperatures, densities", SPECIES_SETS)
def test_multispecies_models_conserve_every_invariant(
    model, masses, temperatures, densities
) -> None:
    """Particles per species, and momentum and energy summed over species."""

    matrix, _, n = _species_operator(model, masses, temperatures, densities)
    scale = np.abs(matrix).max()
    for a in range(len(masses)):  # each species' density
        assert np.abs(matrix[a * n]).max() < 1e-12 * scale
    _, momentum, energy = _invariant_vectors(4, 8)
    for vector, weight in (
        (momentum, np.sqrt(2.0 * np.asarray(masses) * temperatures) * densities),
        (energy, np.asarray(temperatures) * densities),
    ):
        left = np.concatenate([w * vector for w in weight])
        assert np.abs(left @ matrix).max() < 1e-12 * scale


@pytest.mark.parametrize("masses, temperatures, densities", SPECIES_SETS)
def test_sugama_is_self_adjoint_and_dissipative_between_unlike_species(
    masses, temperatures, densities
) -> None:
    """Sugama et al. (2009): the H-theorem holds exactly for unequal m and T.

    With entropy weights n_a T_a the whole operator is symmetric, and its null
    space is one density per species plus momentum and energy.
    """

    matrix, weight, _ = _species_operator("sugama", masses, temperatures, densities)
    weighted = weight[:, None] * matrix
    scale = np.abs(weighted).max()
    assert np.abs(weighted - weighted.T).max() < 1e-12 * scale
    eigenvalues = np.linalg.eigvalsh(weighted)
    assert eigenvalues.max() < 1e-12 * scale
    assert int(np.sum(eigenvalues > -1e-9 * scale)) == len(masses) + 2


def test_improved_sugama_keeps_the_h_theorem_at_equal_temperature() -> None:
    masses, temperatures, densities = [1.0, 4.0, 0.25], [1.0] * 3, [1.0, 0.5, 0.8]
    matrix, weight, _ = _species_operator(
        "improved_sugama", masses, temperatures, densities
    )
    weighted = weight[:, None] * matrix
    scale = np.abs(weighted).max()
    assert np.abs(weighted - weighted.T).max() < 1e-12 * scale
    assert np.linalg.eigvalsh(weighted).max() < 1e-12 * scale


_FACTORIAL = np.array([math.factorial(i) for i in range(16)], dtype=float)


def _chandrasekhar(x: np.ndarray) -> np.ndarray:
    """``G(x) = [erf(x) - x erf'(x)] / (2 x^2)``; a series below 0.5 avoids cancellation."""

    x = np.maximum(np.asarray(x, dtype=float), 1e-30)
    k = np.arange(16)
    terms = (-1.0) ** k * x[..., None] ** (2 * k + 3) / (_FACTORIAL[k] * (2 * k + 3))
    series = 2.0 / np.sqrt(np.pi) * terms.sum(-1) / x**2
    direct = (erf(x) - 2.0 * x * np.exp(-(x**2)) / np.sqrt(np.pi)) / (2.0 * x**2)
    return np.where(x < 0.5, series, direct)


def _flow_rate_integrals(ratio: float, method: str) -> tuple[float, float, float]:
    """Maxwellian averages ``<nu_D x^2>``, ``<nu_par x^2>``, ``<nu_par x^4>`` at ``nu = 1``.

    ``x = v/v_ta``; the field species enters through ``y = ratio * x`` with
    ``ratio = v_ta/v_tb``; ``nu_D = [erf(y) - G(y)]/x^3``, ``nu_par = 2 G(y)/x^3``;
    the weight is ``(4/sqrt(pi)) x^2 e^{-x^2}``. ``method`` is ``"quad"`` (QUADPACK
    on the half line) or ``"panels"`` (48-point Gauss-Legendre on geometric panels).
    """

    def integrand(x, power, kind):
        y = ratio * x
        rate = erf(y) - _chandrasekhar(y) if kind == "D" else 2 * _chandrasekhar(y)
        return 4 / np.sqrt(np.pi) * x**2 * np.exp(-(x**2)) * x**power * rate / x**3

    cases = (("D", 2), ("par", 2), ("par", 4))
    if method == "quad":
        return tuple(
            quad(
                lambda x, k=kind, p=power: float(integrand(np.asarray(x), p, k)),
                0.0,
                np.inf,
                epsabs=1e-15,
                epsrel=1e-13,
                limit=400,
            )[0]
            for kind, power in cases
        )
    nodes, weights = np.polynomial.legendre.leggauss(48)
    edges = np.concatenate([[0.0], np.geomspace(1e-5, 12.0, 160)])
    lo, hi = edges[:-1, None], edges[1:, None]
    x = (hi - lo) / 2 * nodes + (hi + lo) / 2
    w = (hi - lo) / 2 * weights
    return tuple(float(np.sum(w * integrand(x, power, kind))) for kind, power in cases)


def _p1_test_rate(mass_ratio: float, temperature_ratio: float, method="quad") -> float:
    """Momentum-relaxation matrix element of the test part on the P1 vector, ``nu_ab = 1``.

    The Landau test operator is ``div_v [D . (grad f + (m_a/T_b) v f)]`` with
    ``D_par = nu_par v^2/2`` along ``v`` and ``D_perp = nu_D v^2/2`` across it
    (Helander & Sigmar, ch. 3). For ``f = F_a h`` and the P1 function ``h = x xi``
    (``xi`` the pitch cosine) the quadratic form over ``<h^2> = <x^2>/3`` is the
    pitch-angle part ``(2/3)<nu_D x^2>`` (``l(l+1)/2 = 1``), the energy-diffusion
    part ``(1/3)<nu_par x^2>`` (``(dh/dx)^2 = xi^2``) and the friction mismatch
    ``-(1 - T_a/T_b)(2/3)<nu_par x^4>``, which vanishes at equal temperatures.
    """

    ratio = math.sqrt(temperature_ratio / mass_ratio)
    pitch, energy, drift = _flow_rate_integrals(ratio, method)
    return -(2 / 3) * pitch - energy / 3 + (1 - temperature_ratio) * (2 / 3) * drift


def test_flow_rate_quadrature_converges_and_matches_the_closed_forms() -> None:
    """The reference integrals agree between two quadratures to 1e-12 and with closed forms.

    Like species: ``nu_D + nu_par/2 = nu erf(x)/x^3``, so the rate is
    ``(2/3)(4/sqrt(pi)) int x e^{-x^2} erf(x) dx = 2 sqrt(2) nu / (3 sqrt(pi))``.
    Lorentz limit (``v_tb -> 0``): ``4 nu/(3 sqrt(pi))``.
    """

    for mass_ratio, temperature_ratio in ((1.0, 1.0), (1836.0, 0.3), (2.0, 0.5)):
        first = _p1_test_rate(mass_ratio, temperature_ratio, "quad")
        second = _p1_test_rate(mass_ratio, temperature_ratio, "panels")
        assert first == pytest.approx(second, rel=1e-12)
    assert _p1_test_rate(1.0, 1.0) == pytest.approx(
        -2.0 * np.sqrt(2.0) / (3.0 * np.sqrt(np.pi)), rel=1e-12
    )
    assert _p1_test_rate(1e-9, 1.0) == pytest.approx(
        -4.0 / (3.0 * np.sqrt(np.pi)), rel=1e-7
    )


@pytest.mark.parametrize(
    "layout, model",
    [((1, 2), "landau")]  # the Sugama blocks need (Nm - 1) + 2 (Nl - 1) >= 2
    + [(layout, model) for layout in ((2, 4), (4, 8)) for model in BLOCK_MODELS],
)
def test_test_particle_flow_rate_is_the_deflection_plus_slowing_frequency(
    layout, model
) -> None:
    """The like-species test part damps the P1 flow at ``2 sqrt(2) nu / (3 sqrt(pi))``.

    With ``x = v/sqrt(2T/m)``, ``<g> = int g (4/sqrt(pi)) x^2 e^{-x^2} dx``, ``nu_D =
    nu [erf(x) - G(x)]/x^3`` and ``nu_par = 2 nu G(x)/x^3`` (``G`` Chandrasekhar's),
    the P1 vector ``h = x xi`` has ``<h^2> = <x^2>/3``, so the rate is the pitch-angle
    part ``(2/3)<nu_D x^2>`` plus the energy-diffusion part ``(1/3)<nu_par x^2>``,
    and the sum is ``(2/3)<nu erf(x)/x> = 2 sqrt(2) nu/(3 sqrt(pi)) = 0.5319 nu``.
    The plan's ``<nu_D x^2>`` is the first part alone, 0.4008 nu: the code's element
    is 1.3271 times it, which is not a convention constant; the second part closes
    it to 1e-15 and is the test operator's own energy scattering.

    ``nu`` is Xiao, Catto & Molvig (PoP 14, 032302 (2007), Eq. 23), ``4 pi n e^4 ln L
    / (m^{1/2} (2T)^{3/2})``. The test part is the first member of
    ``linearized_landau_pair_matrices``; the field part is the second, and
    ``test + field`` annihilates the flow. The element is exact from
    ``(N_l, N_m) = (1, 2)`` and is the same for all three block models.
    """

    nl, nm = layout
    test, field = linearized_landau_pair_matrices(nl, nm, model=model)
    flow = np.zeros(nl * nm)
    flow[nl] = 1.0  # (p, j) = (1, 0)
    assert flow @ test @ flow == pytest.approx(_p1_test_rate(1.0, 1.0), rel=1e-9)
    assert np.abs((test + field) @ flow).max() < 1e-13


@pytest.mark.parametrize("model", BLOCK_MODELS)
@pytest.mark.parametrize(
    "mass_ratio, temperature_ratio",
    [m for m in MASS_TEMPERATURE_RATIOS if m[0] > 1e-3],
)
def test_test_particle_flow_rate_of_unlike_pairs(
    model, mass_ratio, temperature_ratio
) -> None:
    """The same element for ``m_a/m_b`` and ``T_a/T_b`` away from one, ``nu_ab = 1``.

    The field species enters through ``y = x v_ta/v_tb`` in ``erf`` and ``G`` while
    the ``1/x^3`` stays that of species a (swapping them is a silent error); at
    unequal temperatures the friction-mismatch term of ``_p1_test_rate`` appears.
    """

    test = linearized_landau_pair_matrices(
        2, 4, mass_ratio, temperature_ratio, model=model
    )[0]
    flow = np.zeros(8)
    flow[2] = 1.0
    assert flow @ test @ flow == pytest.approx(
        _p1_test_rate(mass_ratio, temperature_ratio), rel=1e-9
    )


@pytest.mark.parametrize(
    "dtype, tolerance",
    [
        pytest.param(
            np.float64,
            1e-9,
            marks=pytest.mark.skipif(
                not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64"
            ),
        ),
        (np.float32, 1e-6),
    ],
)
def test_runtime_flow_rate_of_two_species_follows_each_species_nu(
    dtype, tolerance
) -> None:
    """Ions (m, T, n, Z) = (1, 1, 0.5, 2) and electrons (1/1836, 3, 1, -1) through the runtime.

    Each species' ``nu_a = 4 pi n_a Z_a^4 e^4 ln L/(m_a^{1/2}(2T_a)^{3/2})`` is set
    from the physical formula, and the rate of species a is ``sum_b nu_ab r(m_a/m_b,
    T_a/T_b)`` with ``nu_ab = 4 pi n_b Z_a^2 Z_b^2 e^4 ln L/(m_a^{1/2}(2T_a)^{3/2})``
    and ``r`` the quadrature element of the test part, whose field part is zeroed
    here. ``nu = 0`` gives exactly zero. Float32 is held at 1e-6 (measured 2.5e-8, CPU).
    """

    mass, temp = np.array([1.0, 1.0 / 1836.0]), np.array([1.0, 3.0])
    dens, charge = np.array([0.5, 1.0]), np.array([2.0, -1.0])
    unit = 4 * np.pi * 15.0 / (np.sqrt(mass) * (2 * temp) ** 1.5)  # 4 pi e^4 lnL/...
    pair = unit[:, None] * dens[None, :] * (charge[:, None] * charge[None, :]) ** 2
    nu = unit * dens * charge**4
    expected = np.array(
        [
            sum(
                pair[a, b] * _p1_test_rate(mass[a] / mass[b], temp[a] / temp[b])
                for b in range(2)
            )
            for a in range(2)
        ]
    )
    blocks = linearized_landau_blocks(1, 2, mass, temp)
    blocks = dataclasses.replace(
        blocks, block_field=tuple(np.zeros_like(a) for a in blocks.block_field)
    )
    blocks = jax.tree_util.tree_map(
        lambda a: a.astype(dtype) if np.issubdtype(a.dtype, np.floating) else a, blocks
    )
    state = np.zeros((2, 1, 2, 1, 1, 1), dtype=dtype)
    state[:, 0, 1] = 1.0  # P1 in both species

    def apply(frequency):
        return apply_linearized_landau(
            jnp.asarray(state),
            blocks,
            nu=jnp.asarray(frequency, dtype=dtype),
            density=jnp.asarray(dens, dtype=dtype),
            charge=jnp.asarray(charge, dtype=dtype),
        )

    assert np.asarray(apply(nu))[:, 0, 1, 0, 0, 0] == pytest.approx(
        expected, rel=tolerance
    )
    assert np.all(np.asarray(apply(np.zeros(2))) == 0.0)


def test_published_tables_carry_twice_the_flow_rate_of_gkx() -> None:
    """Frei, Ernst & Ricci (2022) App. C is written in a unit half of GKX's ``nu``.

    The published like-species P1 entry (C4) is ``-8 (sigma + 1)/(3 sqrt(pi))
    (tau/(sigma + tau))^{3/2}`` = ``-4 sqrt(2)/(3 sqrt(pi))`` at ``sigma = tau = 1``;
    the quadrature rate above is ``-2 sqrt(2)/(3 sqrt(pi))`` in GKX's ``nu`` (the
    Lorentz and unlike-pair entries show the same ratio). The tables' frequency
    unit is therefore ``nu_GKX/2 = 2 pi n e^4 ln L/(m^{1/2}(2T)^{3/2})``, that is
    ``C = pi/sqrt(2) = 2.2214`` in the warning of the operator page. The
    ``C = 2.3633`` quoted for Frei et al. differs from it by ``4 sqrt(2)/(3
    sqrt(pi)) = 1.0639``, a normalization (time unit) that this test does not fix.
    """

    for mass_ratio, temperature_ratio in ((1.0, 1.0), (2.0, 0.5), (1e-12, 1.0)):
        with jax.enable_x64(True):
            table = np.asarray(
                drift_kinetic_sugama_pair_matrices(
                    jnp.asarray(mass_ratio, dtype=jnp.float64),
                    jnp.asarray(temperature_ratio, dtype=jnp.float64),
                )[0]
            )
        analytic = _p1_test_rate(mass_ratio, temperature_ratio)
        assert table[2, 2] == pytest.approx(2.0 * analytic, rel=1e-9)


@pytest.mark.parametrize("model", BLOCK_MODELS)
def test_lorentz_electron_ion_momentum_relaxation_is_analytic(model) -> None:
    """Electrons on infinitely heavy ions lose momentum at 4 nu / (3 sqrt(pi)).

    This is Braginskii's 1/tau_e with the same ``nu``. With ``nu_D(x) = nu/x^3``
    in the Lorentz limit (``erf -> 1``, ``G -> 0``) the rate is
    ``(2/3) <nu_D x^2>`` over the Maxwellian, ``= (2/3)(4/sqrt(pi)) nu
    int_0^inf x e^{-x^2} dx = 4 nu / (3 sqrt(pi))``. For ``nu = 4 pi n e^4 ln L
    / (m^{1/2} (2T)^{3/2})`` this is ``4 sqrt(2 pi) n e^4 ln L / (3 m^{1/2}
    T^{3/2})``, which is Braginskii's ``1/tau_e`` for Z = 1 (Z enters as
    ``n Z`` through ``nu_ei = Z nu_ee``). The like-species counterpart, and the
    reason ``nu`` is Xiao, Catto & Molvig's, is
    ``test_test_particle_flow_rate_is_the_deflection_plus_slowing_frequency``.
    """

    test, _ = linearized_landau_pair_matrices(4, 8, 1.0e-12, 1.0, model=model)
    momentum = _invariant_vectors(4, 8)[1]
    assert momentum @ test @ momentum == pytest.approx(
        -4.0 / (3.0 * np.sqrt(np.pi)), rel=1e-9
    )


def test_spitzer_harm_conductivity_of_the_three_block_models() -> None:
    """gamma_E(Z) against Spitzer & Harm (1953): improved Sugama closes most of the gap.

    Recorded 2026-11-11: landau within 0.4%; sugama 3-12% low; improved sugama
    1.7-3.5% high (Sugama et al. 2019 report the same direction of improvement).
    """

    nl, hermite = 4, 12
    errors = {}
    for model in BLOCK_MODELS:
        self_test, self_field = linearized_landau_pair_matrices(
            nl, hermite, model=model
        )
        ion_test = linearized_landau_pair_matrices(
            nl, hermite, 1.0e-8, 1.0, model=model
        )[0]
        blocks = (self_test, self_field, ion_test)
        errors[model] = {
            charge: spitzer_harm_ratio(blocks, nl - 1, float(charge)) / published - 1.0
            for charge, published in SPITZER_HARM_GAMMA_E.items()
        }
    assert max(abs(e) for e in errors["landau"].values()) < 0.005
    assert (
        -0.125 < min(errors["sugama"].values())
        and max(errors["sugama"].values()) < -0.03
    )
    assert 0.0 < min(errors["improved_sugama"].values())
    assert max(errors["improved_sugama"].values()) < 0.04
    for charge in SPITZER_HARM_GAMMA_E:
        assert abs(errors["improved_sugama"][charge]) < abs(errors["sugama"][charge])


@pytest.mark.parametrize("model", ["sugama", "improved_sugama"])
def test_sugama_models_run_through_the_krylov_and_time_solvers(model) -> None:
    """The cached operator serves every solver path: both give the same growth rate."""

    import gkx

    case = gkx.load(
        Path(__file__).resolve().parents[3] / "examples/07_collisions/case.toml"
    )
    case = case.replace(
        species=tuple(dataclasses.replace(s, nu=0.2) for s in case.species),
        time=dataclasses.replace(case.time, collision_operator=model, t_max=60.0),
    )
    growth = {
        solver: gkx.solve(case, ky_target=0.3, Nl=4, Nm=8, solver=solver).gamma
        for solver in ("krylov", "time")
    }
    assert growth["krylov"] == pytest.approx(growth["time"], rel=0.03)


def test_electron_ion_exchange_conserves_momentum_and_energy() -> None:
    """Hot electrons on cold ions (T_e/T_i = 3): pairwise exchange is exact."""

    nl, nm = 4, 8
    species = ((1.0, 1.0), (5.446623093681917e-4, 3.0))  # (mass, temperature)
    pairs = {
        (a, b): linearized_landau_pair_matrices(
            nl, nm, species[a][0] / species[b][0], species[a][1] / species[b][1]
        )
        for a in range(2)
        for b in range(2)
    }
    frequency = [1.0 / (np.sqrt(m) * t**1.5) for m, t in species]
    _, momentum, energy = _invariant_vectors(nl, nm)
    weights = {
        "momentum": (momentum, [np.sqrt(2.0 * t * m) for m, t in species]),
        "energy": (energy, [t for _, t in species]),
    }
    for source in range(2):
        for vector, scale in weights.values():
            test = (
                scale[source]
                * frequency[source]
                * (vector @ pairs[source, 1 - source][0])
            )
            field = (
                scale[1 - source]
                * frequency[1 - source]
                * (vector @ pairs[1 - source, source][1])
            )
            assert np.abs(test + field).max() < 1e-10 * np.abs(test).max()


def test_landau_spitzer_harm_conductivity() -> None:
    """gamma_E(Z) of the new operator against Spitzer & Harm (1953)."""

    nl, hermite = 4, 12
    self_test, self_field = linearized_landau_pair_matrices(nl, hermite)
    ion_test = linearized_landau_pair_matrices(nl, hermite, 1.0e-8, 1.0)[0]
    blocks = (self_test, self_field, ion_test)
    for charge, published in SPITZER_HARM_GAMMA_E.items():
        ratio = spitzer_harm_ratio(blocks, nl - 1, float(charge))
        assert abs(ratio - published) / published < 0.005, (charge, ratio)


@pytest.mark.parametrize("points", [(2, 1, 3), (4, 5, 6)])
def test_landau_block_apply_equals_dense_and_is_differentiable_in_nu(points) -> None:
    """The runtime product equals the dense operator, e-i included.

    Six points are fewer than the 64 velocity slots, so the batched blocks
    apply; 120 points take the assembled dense matrix.
    """

    masses, temps = [1.0, 1.0 / 1836.0], [1.0, 3.0]
    blocks = linearized_landau_blocks(4, 8, masses, temps)
    dense = linearized_landau_species_matrices(4, 8, masses, temps)
    nu, charge = jnp.asarray([0.3, 1.7]), jnp.asarray([1.0, -1.0])
    pair = (np.asarray(nu)[:, None] * np.ones((2, 2)))[..., None, None]
    operator = (
        pair * dense[1]
        + np.eye(2)[:, :, None, None] * np.sum(pair * dense[0], axis=1)[:, None]
    )
    draws = np.random.default_rng(3).normal(size=(2, 2, 4, 8, *points))
    state = jnp.asarray(draws[0] + 1j * draws[1])
    applied = apply_linearized_landau(
        state, blocks, nu=nu, density=jnp.ones(2), charge=charge
    )
    expected = apply_multispecies_collision_moment_matrix(state, jnp.asarray(operator))
    # float32: the block and dense contractions sum in different orders.
    tol = by_precision(1e-12, 1e-5)
    assert np.abs(applied - expected).max() < tol * np.abs(expected).max()
    assert np.allclose(
        blocks.diagonal(nu=nu, density=jnp.ones(2), charge=charge),
        [np.diag(operator[s, s]) for s in range(2)],
    )

    def rate(scale):
        out = apply_linearized_landau(
            state, blocks, nu=scale * nu, density=jnp.ones(2), charge=charge
        )
        return jnp.real(jnp.vdot(state, out))

    gradient = jax.grad(rate)(jnp.asarray(0.5))
    assert np.isclose(float(gradient), float(rate(1.0)), rtol=by_precision(1e-10, 1e-5))
    assert float(gradient) < 0.0  # dissipative


def test_runtime_default_is_landau_and_coulomb_is_its_alias() -> None:
    """Regression: the shipped collisional Cyclone example on the runtime path."""

    import gkx

    case = gkx.load(
        Path(__file__).resolve().parents[3] / "examples/07_collisions/case.toml"
    )
    growth = {}
    for model in ("landau", "lenard_bernstein"):
        local = case.replace(
            time=dataclasses.replace(case.time, collision_operator=model, t_max=10.0)
        )
        growth[model] = float(
            gkx.solve(local, ky_target=0.3, Nl=2, Nm=4, solver="time").gamma
        )
    # Regression value (x64 CPU) on the deck's two-turn line; this t = 10 run at
    # (Nl, Nm) = (2, 4) is not settled. Dougherty damps ITG more at equal nu.
    assert np.isclose(growth["landau"], 0.1240523, rtol=1e-3)
    assert growth["lenard_bernstein"] < growth["landau"]


def test_sonine_radial_finite_at_high_order_and_large_argument():
    """The electron-ion Landau tables at (Nl, Nm) = (16, 128) reach u^2 ~ 1e7 at order 75."""
    from gkx.operators.linear.collision_tables import _sonine_radial

    with np.errstate(over="raise", invalid="raise"):
        value, deriv = _sonine_radial(np.array([300.0, 1.0]), 2, 75, 0.05)
    assert np.isfinite(value).all() and np.isfinite(deriv).all()
    assert np.abs(value[:, 0]).max() == 0.0


@pytest.mark.parametrize(
    ("nl", "nm", "entries"),
    [
        (
            8,
            16,
            {
                (11, 9, 9): 3.144144915016741788e-41,
                (13, 8, 8): 1.316262134256314674e-41,
                (14, 7, 7): 1.530355920759949254e-40,
            },
        ),
        (
            8,
            24,
            {
                (13, 12, 12): 1.329516931829725116e-45,
                (15, 11, 11): -3.777407173554284996e-48,
                (11, 13, 13): -1.543641861263849119e-45,
            },
        ),
    ],
)
def test_electron_ion_field_entries_match_high_precision(nl, nm, entries) -> None:
    """Entries (l, k, q) of the electron-ion Landau field part against 70-digit
    quadrature, for m_e/m_i = 1/1836 and equal temperatures, relative to the
    largest entry of their block."""

    from gkx.operators.linear.collision_tables import (
        _hermite_laguerre_to_legendre_sonine,
        linearized_landau_factors,
    )

    field = linearized_landau_factors(nl, nm, 1.0 / 1836.0, 1.0)[2]
    labels = np.asarray(_hermite_laguerre_to_legendre_sonine(nl, nm)[1])
    for (degree, k, q), exact in entries.items():
        index = np.flatnonzero(labels == degree)
        block = field[np.ix_(index, index)]
        assert abs(block[k, q] - exact) < 1e-11 * np.abs(block).max()


@pytest.mark.parametrize("s", [1.0 / 43.0, 1.0, 43.0])
@pytest.mark.parametrize("degree", [0, 1, 5, 20])
def test_multipole_integrals_match_adaptive_quadrature(degree, s) -> None:
    """The closed forms on both sides of the switch of the incomplete gamma function."""

    from scipy.integrate import quad

    from gkx.operators.linear.collision_tables import (
        _multipole_integrals,
        _sonine_radial,
    )

    turn = np.sqrt(degree + 1.5)
    u = np.array([0.3, 0.98 * turn, 1.02 * turn, turn + 1.5])
    closed = _multipole_integrals(s * u, degree, 5, s)
    for k in range(5):

        def integrand(v, x, inside, power):
            radial = _sonine_radial(np.array([v]), degree, 5, 1.0)[0][k, 0]
            ratio = (v / x) ** (degree + 1) if inside else (x / v) ** degree
            return (
                radial * np.exp(-0.5 * v * v) * np.pi**-1.5 * ratio * v ** (1 + power)
            )

        for part, (inside, power) in enumerate(
            ((True, 0), (True, 2), (False, 0), (False, 2))
        ):
            direct = np.array(
                [
                    quad(
                        integrand,
                        0.0 if inside else x,
                        x if inside else x + 12.0,
                        args=(x, inside, power),
                        epsabs=0.0,
                        epsrel=1e-11,
                        limit=200,
                    )[0]
                    for x in u
                ]
            ) * s ** (power - 1)
            np.testing.assert_allclose(
                closed[part][k], direct, rtol=0, atol=1e-10 * np.abs(direct).max()
            )


def test_multipole_integrals_keep_small_values_at_high_degree() -> None:
    """At l = 109 and x/s = 0.1 the incomplete gamma function itself underflows."""

    from gkx.operators.linear.collision_tables import _multipole_integrals, _sonine_norm

    below = _multipole_integrals(np.array([0.1]), 109, 1, 1.0)[0][0, 0]
    # Two terms of the series: gamma(b, z) = z^b e^-z / b (1 + z / (b + 1) + ...).
    z, b = 0.01, 110.5
    series = 0.1**111 * np.exp(-z) / b * (1.0 + z / (b + 1.0))
    expected = _sonine_norm(109, np.array([0]))[0] / (2.0 * np.pi**1.5) * series
    np.testing.assert_allclose(below, expected, rtol=1e-7)


def test_species_closure_replaces_that_species_kz_hypercollisions() -> None:
    """``closure = 1`` swaps one species' hypercollisions for the Kanekar sink.

    The closed species must feel only ``-R sqrt(M) v_th |k_par| G_M`` on the last
    moment, with its hypercollision band gone; the other species is untouched.
    """

    from gkx.config import RuntimeSpeciesConfig
    from gkx.operators.linear.params import Species, build_linear_params
    from gkx.terms.assembly import assemble_rhs_cached
    from gkx.terms.config import TermConfig
    from gkx.workflows.runtime.startup import _species_to_linear

    cfg = CycloneBaseCase()
    grid = build_spectral_grid(
        dataclasses.replace(
            cfg.grid, Nx=1, Ny=4, Nz=16, ntheta=None, nperiod=None, boundary="periodic"
        )
    )
    geom = SAlphaGeometry.from_config(cfg.geometry)
    hermite_count = 8
    common = dict(density=1.0, temperature=1.0, tprim=1.0, fprim=1.0)
    ions, electrons = (
        Species(charge=1.0, mass=1.0, **common),
        Species(charge=-1.0, mass=0.01, **common),
    )
    params = build_linear_params(
        [ions, electrons],
        kpar_scale=float(geom.gradpar()),
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
    )
    cache = build_linear_cache(grid, geom, params, 2, hermite_count)
    terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        end_damping=0.0,
    )
    generator = np.random.default_rng(1)
    shape = (2, 2, hermite_count, int(grid.ky.size), 1, 16)
    state = jnp.asarray(
        generator.normal(size=shape) + 1j * generator.normal(size=shape)
    )

    def rhs(closure):
        closed = dataclasses.replace(params, closure=jnp.asarray(closure))
        return np.asarray(assemble_rhs_cached(state, cache, closed, terms=terms)[0])

    band, closed = rhs([0.0, 0.0]), rhs([0.0, 1.0])
    assert np.abs(band[1]).max() > 0.0
    np.testing.assert_array_equal(closed[0], band[0])
    assert np.abs(closed[1, :, :-1]).max() == 0.0

    tail = jnp.asarray(np.asarray(state)[1, :, -1])
    sink = -(
        hermite_closure_coefficient(hermite_count)
        * np.sqrt(hermite_count)
        * float(params.vth[1])
        * float(params.kpar_scale)
        * np.asarray(abs_z_periodic(tail, kz=cache.kz))
    )
    rtol, atol = by_precision(1e-12, 1e-5), by_precision(1e-14, 1e-7)
    np.testing.assert_allclose(closed[1, :, -1], sink, rtol=rtol, atol=atol)

    rows = _species_to_linear(
        (RuntimeSpeciesConfig(), RuntimeSpeciesConfig(hermite_closure="reflectionless"))
    )
    assert [row.closure for row in rows] == [0.0, 1.0]

    from gkx.workflows.runtime.toml import _runtime_species_from_toml

    parsed = _runtime_species_from_toml([{"hermite_closure": "reflectionless"}])
    assert parsed is not None and parsed[0].hermite_closure == "reflectionless"
    with pytest.raises(ValueError, match="hermite_closure"):
        RuntimeSpeciesConfig(hermite_closure="reflectionles")


def test_lenard_bernstein_refuses_a_deck_that_drops_its_damping() -> None:
    """The collisional zonal deck zeroes ``nu_hermite``/``nu_laguerre`` because the
    block operators ignore them; the Lenard-Bernstein operator reads them, and
    without them its conservation terms alone have eigenvalues of about ``+nu``
    and ``+2 nu`` (a run grew 228-fold over 300 time units at ``nu = 0.02``)."""

    import gkx
    from gkx.runtime import build_runtime_geometry, build_runtime_linear_params

    case = gkx.load(
        Path(__file__).resolve().parents[3]
        / "benchmarks/cases/collisional_zonal_response.toml"
    )
    base = case.replace(
        species=tuple(dataclasses.replace(s, nu=0.02) for s in case.species),
        physics=dataclasses.replace(case.physics, collisions=True),
    )

    def build(case):
        return build_runtime_linear_params(
            case, Nm=4, geom=build_runtime_geometry(case)
        )

    for model in ("landau", "sugama", "improved_sugama"):
        build(
            base.replace(time=dataclasses.replace(base.time, collision_operator=model))
        )
    lb = base.replace(
        time=dataclasses.replace(base.time, collision_operator="lenard_bernstein")
    )
    with pytest.raises(ValueError, match="Lenard-Bernstein"):
        build(lb)
    build(
        lb.replace(
            collisions=dataclasses.replace(
                lb.collisions, nu_hermite=1.0, nu_laguerre=2.0
            )
        )
    )


def _zonal_trace(
    operator: str,
    nu: float,
    t_max: float,
    Nl: int = 6,
    Nm: int = 16,
    kx: float = 0.05,
):
    """``<phi>(t) / <phi>(0)`` of the Rosenbluth-Hinton deck (q = 1.4, eps = 0.1,
    k_x rho_i = ``kx``, adiabatic electrons) for one collision operator."""

    import gkx
    from gkx.diagnostics.modes import zonal_response
    from gkx.geometry import ensure_flux_tube_geometry_data
    from gkx.runtime import build_runtime_geometry

    case = gkx.load(
        Path(__file__).resolve().parents[3]
        / "benchmarks/cases/collisional_zonal_response.toml"
    )
    lb = operator == "lenard_bernstein"
    case = case.replace(
        species=tuple(dataclasses.replace(s, nu=nu) for s in case.species),
        physics=dataclasses.replace(case.physics, collisions=nu > 0),
        grid=dataclasses.replace(case.grid, Lx=2.0 * np.pi / kx),
        time=dataclasses.replace(
            case.time, collision_operator=operator, t_max=t_max, progress_bar=False
        ),
        collisions=dataclasses.replace(
            case.collisions,
            nu_hermite=1.0 if lb else 0.0,
            nu_laguerre=2.0 if lb else 0.0,
        ),
    )
    run = gkx.solve(
        case,
        ky_target=0.0,
        kx_target=kx,
        Nl=Nl,
        Nm=Nm,
        show_progress=False,
    )
    z = jnp.asarray(run.z)
    jacobian = np.asarray(
        ensure_flux_tube_geometry_data(build_runtime_geometry(case), z).jacobian(z)
    )
    t, response = zonal_response(run.t, run.field_history, run.selection, jacobian)
    return t, response.real


def _gam_period_and_mean(t, x, t0, t1):
    """GAM period from the rising zero crossings, and the mean of ``x`` over the
    whole number of periods in ``[t0, t1)`` (the residual, with the GAM averaged
    out)."""

    keep = t > 20.0
    tt, xx = t[keep], x[keep] - x[keep].mean()
    up = np.flatnonzero((xx[:-1] < 0) & (xx[1:] >= 0))
    crossing = tt[up] - xx[up] * (tt[up + 1] - tt[up]) / (xx[up + 1] - xx[up])
    period = float(np.mean(np.diff(crossing)))
    n = int((t1 - t0) // period)
    window = (t >= t0) & (t < t0 + n * period)
    return period, float(x[window].mean())


def test_collisionless_zonal_residual_and_gam_of_the_miller_deck() -> None:
    """Residual against Rosenbluth & Hinton (1998), ``1 / (1 + 1.6 q^2 / sqrt(eps))``
    = 0.0916 at ``q = 1.4``, ``eps = 0.1``, and the GAM frequency against the
    Sugama & Watanabe (2006) root.

    At ``(Nl, Nm) = (4, 8), (6, 16), (8, 24)`` the GAM-averaged residual is
    0.117, 0.100, 0.096, independent of ``k_x`` between 0.05 and 0.025 to 1%.
    The 12% is a smoke bound, not agreement with the formula: at
    ``k rho_p = 0.70`` the finite-``eps`` terms of Xiao & Catto 102311 lower
    the Rosenbluth-Hinton level by 9.9% (0.0825 at ``k rho_p = 0``) and the
    finite ``k rho_p`` term raises it by 6.5% (0.0879), so the
    Rosenbluth-Hinton value is within 4.2% of the full formula by
    cancellation; the converged comparison with 0.0838 at ``k_x = 0.025`` is a
    separate test. The GAM
    frequency is the root ``sw_gam_root(1.4, krai=0.05)`` in ``v_t/R0``
    divided by ``R0 / a = 2.77778`` (1.0218 ``v_t/a``), 3%: the GAM is
    undamped at this ``q`` and the root has no free parameter. At ``(6, 16)``
    GKX measures 1.012 (the previous assertion pinned GKX's own 1.007 with
    an absolute 0.03), 1.0% below the root, and a residual of 0.0986, 7.7%
    above Rosenbluth-Hinton and 12% above the 0.0879 of Xiao & Catto.
    """

    t, x = _zonal_trace("landau", 0.0, 150.0)
    period, residual = _gam_period_and_mean(t, x, 50.0, 150.0)
    omega_gam = sw_gam_root(1.4, krai=0.05)[0] / 2.77778
    assert 2.0 * np.pi / period == pytest.approx(omega_gam, rel=0.03)
    assert residual == pytest.approx(
        1.0 / (1.0 + 1.6 * 1.4**2 / np.sqrt(0.1)), rel=0.12
    )
    assert np.abs(x[t > 100.0]).max() > 0.3  # no GAM damping at q = 1.4


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.parametrize(
    "operator", ["landau", "sugama", "improved_sugama", "lenard_bernstein"]
)
def test_collisions_relax_the_zonal_flow_to_the_same_residual(operator) -> None:
    """At ``nu = 0.05`` every operator takes the 0.096 residual to 0.006 (a
    sixteenth) by ``t = 150``, and the level does not depend on the operator.

    The 0.0063 is a pin of GKX's own value at ``k_x rho_i = 0.05``, where
    ``k rho_p = k_x rho_i q / eps = 0.70``: it is 24% above the long-wavelength
    level of the next test because of the finite ``k rho_p``, not because of the
    operator or the geometry.

    Regression: residual 0.0063 from commit b5cc9d744 (pull request #465);
    no independent reference.
    """

    t, x = _zonal_trace(operator, 0.05, 200.0)
    _, residual = _gam_period_and_mean(t, x, 150.0, 200.0)
    assert residual == pytest.approx(0.0063, abs=0.0010)


@pytest.mark.slow
def test_collisional_zonal_level_matches_hinton_rosenbluth() -> None:
    """Hinton and Rosenbluth (1999) Eq. (30), Xiao, Catto and Molvig (2007)
    Eq. (94): the potential of a zonal perturbation relaxes to
    ``(eps/q)^2 / (1 + (eps/q)^2) = 0.00508`` (the Miller circle's exact
    ``<B_p^2/B^2>`` gives 0.00513, because ``B_p/B_t`` is constant on the surface).

    Both papers assume ``k rho_p << 1``, so the test runs at ``k_x rho_i = 0.01``
    (``k rho_p = 0.14``). The level measured at ``(8, 24)``, ``nu = 0.05`` over
    whole GAM periods of ``[150, 200]`` is 0.00682, 0.00551, 0.00506 at ``k_x =
    0.05, 0.025, 0.01``: the excess over 0.00508 is 34%, 8.5%, -0.4%, falling as
    ``(k rho_p)^2``. The 0.0063 pin at k_x rho_i = 0.05 is 24% high for the same reason.
    """

    t, x = _zonal_trace("landau", 0.05, 200.0, Nl=8, Nm=24, kx=0.01)
    _, level = _gam_period_and_mean(t, x, 150.0, 200.0)
    assert level == pytest.approx(0.00508, rel=0.05)


@pytest.mark.slow
@pytest.mark.regression
@pytest.mark.parametrize(
    ("operator", "gamma"),
    [
        ("landau", 0.2448),
        ("sugama", 0.2431),  # improved_sugama equals it to four digits
        ("lenard_bernstein", 0.2450),
    ],
)
def test_collisional_tem_growth_rate_by_operator(operator, gamma) -> None:
    """Kinetic-electron TEM (``benchmarks/cases/tem_collisional.toml``), ``k_y = 0.3``,
    ``nu_e = 0.05``, ``(Nl, Nm) = (4, 16)``: every operator lowers the collisionless
    0.2796 by 12% (13% for the Sugama models). Velocity space is far from converged
    (collisionless 0.293, 0.311, 0.326 at ``(6, 16)``, ``(8, 24)``, ``(12, 32)``),
    but the reduction is stable: 0.847 of it at ``(6, 16)``, 0.876 at ``(4, 16)``.

    The deck (``nperiod = 2``) is not converged in the parallel domain either: at
    ``(4, 16)`` the rates converge in ``nperiod`` to 0.2553 (landau), 0.2537
    (sugama) and 0.2543 (lenard_bernstein), each +-0.0005. The references are
    3.7-4.2% below these limits and are GKX's own values at the deck's resolution;
    the 1% tolerance is not a physical accuracy claim (see docs/validation.rst).
    """

    import gkx

    case = gkx.load(
        Path(__file__).resolve().parents[3] / "benchmarks/cases/tem_collisional.toml"
    )
    ion, electron = case.species
    nu = 0.05
    case = case.replace(
        species=(
            dataclasses.replace(ion, nu=nu * electron.mass**0.5),
            dataclasses.replace(electron, nu=nu),
        ),
        time=dataclasses.replace(case.time, collision_operator=operator),
    )
    run = gkx.solve(
        case, ky_target=0.3, Nl=4, Nm=16, solver="time", show_progress=False
    )
    assert run.gamma == pytest.approx(gamma, rel=0.01)
    assert run.omega < 0.0  # electron diamagnetic direction


def _gyroaveraged_dougherty_matrix(b: float, nl: int, nm: int) -> np.ndarray:
    """Dougherty operator on ``delta f = h exp(-i k.rho)``, gyroaveraged at fixed guiding centre.

    The diagonal is ``-(2 l + m + b)`` and the three restoring terms are the
    rank-one ones built from the particle-space flow and temperature of
    ``delta f``: ``v_par J0``, ``v_perp J1`` and ``(v^2 - 3/2) J0`` times the same
    moments of ``h``. Velocities are in ``sqrt(2T/m)``, so the Bessel argument is
    ``sqrt(2 b s)`` at ``s = v_perp^2``. Plain Laguerre basis (the runtime carries
    ``(-1)**l`` times these coefficients; spectra do not depend on it).
    """

    from scipy.special import eval_hermite, eval_laguerre, gammaln, j0, j1
    from scipy.special import roots_hermite, roots_laguerre

    t, wt = roots_hermite(120)
    s, ws = roots_laguerre(120)
    psi = np.array(
        [
            eval_hermite(m, t) / np.exp(0.5 * (m * np.log(2.0) + gammaln(m + 1)))
            for m in range(nm)
        ]
    )
    lag = np.array([eval_laguerre(k, s) for k in range(nl)])
    a = np.sqrt(2.0 * b * s)

    def coefficients(shape: np.ndarray) -> np.ndarray:
        return np.einsum(
            "mt,ls,ts,t,s->lm", psi, lag, shape, wt / np.sqrt(np.pi), ws
        ).ravel()

    v, sp = t[:, None], s[None, :]
    flow = coefficients(v * j0(a)[None, :] + 0.0 * sp)
    perp = coefficients(np.sqrt(s)[None, :] * j1(a)[None, :] + 0.0 * v)
    heat = coefficients((v**2 + sp - 1.5) * j0(a)[None, :])
    diagonal = np.array([2 * k + m + b for k in range(nl) for m in range(nm)])
    return -np.diag(diagonal) + 2 * (
        np.outer(flow, flow) + np.outer(perp, perp) + (2.0 / 3.0) * np.outer(heat, heat)
    )


@pytest.mark.parametrize("b", [0.0, 0.5, 2.0])
def test_lenard_bernstein_spectrum_is_the_gyroaveraged_dougherty_operator(b) -> None:
    """The built-in operator has the spectrum of the exact gyroaveraged Dougherty model.

    The reference is built from quadrature, independently of the Hermite-Laguerre
    transcription of Frei et al. (2021) that the runtime applies: the largest
    eight eigenvalues agree to 1e-8 (1e-4 in float32) at ``b = 0, 0.5, 2`` (``b = k_perp^2 rho^2``,
    ``rho = sqrt(T/m)/Omega``). This is what fixes the finite-``k_perp``
    restoring terms, including the perpendicular-flow one, against a second
    implementation of the same model."""

    from gkx.core_velocity import J_l_all
    from gkx.operators.linear.dissipation import collisions_contribution
    from gkx.operators.linear.moments import lenard_bernstein_eigenvalues

    nl = nm = 10
    jl = J_l_all(jnp.asarray(b), nl - 1).reshape(1, nl, 1, 1, 1)
    jlb = jl + jnp.concatenate([jnp.zeros_like(jl[:, :1]), jl[:, :-1]], axis=1)
    lam = lenard_bernstein_eigenvalues(nl, nm, 1.0, 2.0)
    runtime = np.zeros((nl * nm, nl * nm))
    for i in range(nl * nm):
        state = np.zeros((1, nl, nm, 1, 1, 1))
        state.flat[i] = 1.0
        runtime[:, i] = np.asarray(
            collisions_contribution(
                jnp.asarray(state),
                G=jnp.asarray(state),
                Jl=jl,
                JlB=jlb,
                b=jnp.full((1, 1, 1, 1), b),
                nu=jnp.ones(1),
                lb_lam=lam,
                weight=jnp.asarray(1.0),
            )
        ).ravel()
    top = lambda m: np.sort(np.linalg.eigvals(m).real)[::-1][:8]  # noqa: E731
    np.testing.assert_allclose(
        top(runtime),
        top(_gyroaveraged_dougherty_matrix(b, 2 * nl, nm)),
        atol=1.0e-8 if jnp.zeros(1).dtype == jnp.float64 else 1.0e-4,
    )


def test_cyclone_deck_nu_is_the_gx_vnewk_of_the_dougherty_operator() -> None:
    """The Cyclone nonlinear deck's ``nu`` enters as GX's ``vnewk``.

    GX's Dougherty term (``device_funcs.cu`` at revision 3865a537, Mandell et al.
    2018 Sec. 3.5) damps every moment not restored by the conservation terms
    (``m >= 3``) at ``-vnewk (b + 2l + m)`` with ``b = k_perp^2 rho_i^2``,
    ``k_perp^2 = k_y^2 gds2 / B^2`` at ``k_x = 0``, in units of ``v_ti/a`` with
    ``v_ti = sqrt(T/m)``. With every other term off, the runtime operator built
    from the shipped deck must give exactly that rate; the GX paper's
    ``nu_ii = 0.01`` is then the deck's ``nu = 0.01`` (docs/validation.rst
    checks the same number on the linear Cyclone growth rate against GX).
    """

    import gkx
    from gkx.geometry.core import apply_geometry_grid_defaults
    from gkx.workflows.runtime.startup import (
        build_runtime_geometry,
        build_runtime_linear_params,
    )

    cfg = gkx.load(
        Path(__file__).parents[3] / "benchmarks/cases/cyclone_nonlinear_miller.toml"
    )
    nu = cfg.species[0].nu
    assert nu == 0.01 and cfg.time.collision_operator == "lenard_bernstein"
    cfg = cfg.replace(grid=dataclasses.replace(cfg.grid, Nx=4, Ny=4, Nz=8, ntheta=8))
    geom = build_runtime_geometry(cfg)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    params = build_runtime_linear_params(cfg, Nm=6, geom=geom)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=6)
    only = LinearTerms(**{f.name: 0.0 for f in dataclasses.fields(LinearTerms)})
    only = dataclasses.replace(only, collisions=1.0)
    G = np.zeros((1, 2, 6, grid.ky.size, grid.kx.size, grid.z.size), np.complex128)
    G[0, 1, 4, 1, 0, :] = 1.0  # l = 1, m = 4, first ky > 0, kx = 0, every z
    dG, _ = linear_rhs_cached(jnp.asarray(G), cache, params, terms=only)
    b = grid.ky[1] ** 2 * geom.gds2_profile / geom.bmag_profile**2
    np.testing.assert_allclose(
        np.asarray(dG)[0, 1, 4, 1, 0, :].real,
        -nu * (np.asarray(b) + 2 * 1 + 4),
        rtol=1e-5,
    )


@pytest.mark.parametrize(
    ("nl", "nm", "masses", "temps", "charges", "dens"),
    [
        pytest.param(
            4,
            16,
            [1.0 / 3670.0, 1.0],
            [1.0, 1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            id="e-D_iso_4x16",
        ),
        pytest.param(
            4,
            8,
            [1.0 / 3670.0, 1.0],
            [2.0, 1.0],
            [-1.0, 1.0],
            [1.0, 1.0],
            id="e-D_tau2_4x8",
        ),
        pytest.param(
            4,
            8,
            [1.0 / 1836.0, 2.0, 4.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 2.0],
            [1.0, 0.6, 0.2],
            id="e-D-He_4x8",
        ),
    ],
)
def test_three_term_multispecies_coulomb_conservation_and_finite_b_moments(
    nl: int,
    nm: int,
    masses: list[float],
    temps: list[float],
    charges: list[float],
    dens: list[float],
) -> None:
    """Three-term field + test conserves n, u_par, E at b=0 and matches FLR transport at b>0."""

    from gkx.operators.linear.collision_tables import (
        _finite_wavelength_species_test_factors,
        apply_finite_wavelength_species_field_three_term,
        finite_wavelength_coulomb_species_matrices,
        finite_wavelength_coulomb_species_three_term_coefficients,
    )

    dtype = jnp.asarray(0.0).dtype
    tol = float(by_precision(1.0e-12, 1.0e-5))
    rng = np.random.default_rng(19)

    masses_a = np.asarray(masses, dtype=float)
    temps_a = np.asarray(temps, dtype=float)
    charges_a = np.asarray(charges, dtype=float)
    dens_a = np.asarray(dens, dtype=float)
    ns = masses_a.size
    n = nl * nm

    nu_ab = (
        dens_a[None, :]
        * (charges_a[:, None] ** 2)
        * (charges_a[None, :] ** 2)
        / (np.sqrt(masses_a[:, None]) * temps_a[:, None] ** 1.5)
    )
    freq = jnp.asarray(nu_ab, dtype=dtype)
    t0, k_mat = _finite_wavelength_species_test_factors(
        nl, nm, tuple(masses_a.tolist()), tuple(temps_a.tolist())
    )
    t0_j = jnp.asarray(t0, dtype=dtype)
    k_j = jnp.asarray(k_mat, dtype=dtype)

    # Hermite-major (p * nl + l) moment dual vectors: n=(0,0), u_par=(1,0), E=(0,1)+(2,0)/sqrt(2).
    v_dens = np.zeros(n)
    v_dens[0] = 1.0
    v_mom = np.zeros(n)
    v_mom[nl] = 1.0
    v_en = np.zeros(n)
    v_en[1] = 1.0
    v_en[2 * nl] = 1.0 / np.sqrt(2.0)

    # 1. Exact conservation at b = 0 using matrix-free three-term field + test.
    b_zero = jnp.zeros((ns, 3), dtype=dtype)
    state = jnp.asarray(rng.normal(size=(ns, n, 3)), dtype=dtype)
    coeffs0, scale0, offset0 = (
        finite_wavelength_coulomb_species_three_term_coefficients(
            b_zero, nl, nm, masses_a, temps_a, charge=charges_a
        )
    )
    test_out = jnp.einsum(
        "ab,abij,ajx->aix", freq, t0_j, state, precision=jax.lax.Precision.HIGHEST
    )
    field_out = apply_finite_wavelength_species_field_three_term(
        coeffs0, scale0, offset0, freq, state
    )
    total_out = np.asarray(test_out + field_out, dtype=np.float64)
    out_norm = float(np.linalg.norm(total_out))
    assert np.all(np.isfinite(total_out))
    for a in range(ns):
        dn = dens_a[a] * np.einsum("i,ix->x", v_dens, total_out[a])
        assert float(np.linalg.norm(dn)) < tol * out_norm, ("density", a)
    dp_tot = sum(
        dens_a[a]
        * np.sqrt(masses_a[a] * temps_a[a])
        * np.einsum("i,ix->x", v_mom, total_out[a])
        for a in range(ns)
    )
    de_tot = sum(
        dens_a[a] * temps_a[a] * np.einsum("i,ix->x", v_en, total_out[a])
        for a in range(ns)
    )
    mom_scale = max(float(np.max(dens_a * np.sqrt(masses_a * temps_a))), 1.0)
    en_scale = max(float(np.max(dens_a * temps_a)), 1.0)
    assert float(np.linalg.norm(dp_tot)) < tol * mom_scale * out_norm
    assert float(np.linalg.norm(de_tot)) < tol * en_scale * out_norm

    # 2. At finite b, physical FLR moment rates must match upstream dense reference.
    rho2 = (masses_a * temps_a / charges_a**2).astype(dtype)
    kperp2 = np.asarray([1.0e-3, 1.0e-2, 1.0], dtype=dtype) / float(rho2[-1])
    b_fin = jnp.asarray(rho2[:, None] * kperp2[None, :], dtype=dtype)
    coeffs_f, scale_f, offset_f = (
        finite_wavelength_coulomb_species_three_term_coefficients(
            b_fin, nl, nm, masses_a, temps_a, charge=charges_a
        )
    )
    dense_parts = finite_wavelength_coulomb_species_matrices(
        b_fin, nl, nm, masses_a, temps_a, charge=charges_a
    )
    test_f = jnp.einsum(
        "ab,abij,ajx->aix", freq, t0_j, state, precision=jax.lax.Precision.HIGHEST
    ) + b_fin[:, None, :] * jnp.einsum(
        "ab,abij,ajx->aix", freq, k_j, state, precision=jax.lax.Precision.HIGHEST
    )
    tt_fin = np.asarray(
        test_f
        + apply_finite_wavelength_species_field_three_term(
            coeffs_f, scale_f, offset_f, freq, state
        ),
        dtype=np.float64,
    )
    dense_fin = np.asarray(
        jnp.einsum(
            "ab,abijx,ajx->aix",
            freq,
            dense_parts[0],
            state,
            precision=jax.lax.Precision.HIGHEST,
        )
        + jnp.einsum(
            "ab,abijx,bjx->aix",
            freq,
            dense_parts[1],
            state,
            precision=jax.lax.Precision.HIGHEST,
        ),
        dtype=np.float64,
    )
    fin_norm = float(np.linalg.norm(dense_fin))
    for vec_name, vec in (
        ("density", v_dens),
        ("momentum", v_mom),
        ("energy", v_en),
    ):
        m_tt = np.einsum("i,aix->ax", vec, tt_fin)
        m_ref = np.einsum("i,aix->ax", vec, dense_fin)
        assert float(np.linalg.norm(m_tt - m_ref)) < tol * fin_norm, vec_name
