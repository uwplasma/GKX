"""Focused operator-kernel and reduced full-operator regression checks."""

from __future__ import annotations

import warnings
from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import jax.scipy.linalg
import numpy as np
import pytest
from scipy.special import eval_genlaguerre, eval_laguerre, j0, j1, jv
from scipy.special import roots_hermite, roots_laguerre
from numpy.polynomial.hermite_e import hermegauss

from gkx.config import GridConfig, RuntimeParallelConfig, TimeConfig
from pathlib import Path

from gkx.operators.linear.collision_tables import (
    _hermite_laguerre_to_legendre_sonine,
    landau_blocks_for,
    linearized_landau_factors,
    linearized_landau_pair_matrices,
)
from gkx.operators.linear.params import (
    collision_model_for,
    params_for_collision_operator,
)
from gkx.operators.collision import CollisionContext
from gkx.core_grid import build_spectral_grid
from gkx.core_velocity import (
    J_l_all,
    associated_bessel_laguerre_coefficients,
    bessel_laguerre_kernels,
    gamma0,
    laguerre_gyroaverage_neighbors,
    laguerre_scaled_functions,
    mu_grid_laguerre_modes,
    mu_grid_nodes,
)
from gkx.diagnostics.analysis import fit_growth_rate
from gkx.geometry import SAlphaGeometry, SlabGeometry, effective_boundary
from gkx.geometry.analytic import MirrorGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearParams, LinearTerms
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.linear.integrators import integrate_linear
from gkx.operators import hermite_streaming
from gkx.operators.linear import collisions
from gkx.operators.linear import (
    apply_collision_moment_matrix,
    apply_multispecies_collision_moment_matrix,
    EqualSpeciesFiniteWavelengthSugamaOperator,
    FiniteWavelengthCoulombOperator,
    TabulatedMultispeciesCollisionOperator,
    interpolate_collision_moment_matrix,
    interpolate_collision_diagonal_table,
    parallel_electric_field_source,
    solve_driven_collision_response,
)
from gkx.operators.linear.dissipation import (
    collision_quadratic_rate,
    collisions_contribution,
    multispecies_collision_invariant_rates,
)
from gkx.terms.assembly import assemble_rhs_cached
from gkx.operators.linear.open_boundary import (
    floating_lambda,
    hermite_characteristics,
    open_stream,
    sheath_drop,
    sheath_nodes,
    wall_fluxes,
)
from gkx.workflows.runtime.startup import end_damping_status
from gkx.terms.config import FieldState, TermConfig
from support.helpers import by_precision
from support.reference_physics import (
    DriftKineticMomentCollisionOperator,
    assemble_drift_kinetic_improved_sugama_matrix,
    assemble_drift_kinetic_sugama_matrix,
    drift_kinetic_improved_sugama_pair_matrices,
    drift_kinetic_sugama_pair_matrices,
    drift_kinetic_sugama_six_moment_contribution,
    load_collision_moment_matrix,
)
from gkx.runtime import (
    run_runtime_scan,
)
from gkx.workflows.runtime.toml import load_runtime_from_toml
from gkx.config import (
    RuntimeCollisionConfig,
    RuntimeConfig,
    RuntimePhysicsConfig,
    RuntimeTermsConfig,
)
from gkx.operators.linear.dissipation import hypercollisions_contribution
import gkx.operators as operators
import gkx.operators.linear as linear_operators
import gkx.operators.nonlinear as nonlinear_operators
import gkx.operators.nonlinear.diagnostic_state as operator_diagnostics
import gkx.operators.nonlinear.rhs as operator_rhs
from gkx.terms.assembly import linear_rhs_jit_for_terms


def test_streaming_zero_kpar() -> None:
    """Hermite streaming should vanish at k_parallel = 0."""
    state = jnp.ones((2, 4))

    derivative = hermite_streaming(state, kpar=0.0, vth=1.0)

    assert jnp.allclose(derivative, 0.0)


def test_streaming_energy_conservation() -> None:
    """Hermite streaming is skew-adjoint for constant k_parallel."""
    state = jnp.sin(jnp.arange(12, dtype=jnp.float32)).reshape(3, 4)

    derivative = hermite_streaming(state, kpar=0.7, vth=1.2)
    energy_rate = jnp.real(jnp.sum(jnp.conj(state) * derivative))

    assert jnp.isclose(energy_rate, 0.0, atol=1e-6)


def test_streaming_known_case() -> None:
    """Simple Hermite ladder behavior should match a hand calculation."""
    state = jnp.array([[1.0, 2.0, 0.0]])

    derivative = hermite_streaming(state, kpar=1.0, vth=1.0)

    assert jnp.isclose(derivative[0, 0], -1j * 2.0)
    assert jnp.isclose(derivative[0, 1], -1j * 1.0)
    assert jnp.isclose(derivative[0, 2], -1j * (jnp.sqrt(2.0) * 2.0))


def test_streaming_invalid_shape() -> None:
    """Hermite axis length must be positive."""
    with pytest.raises(ValueError):
        hermite_streaming(jnp.zeros((2, 0)), kpar=1.0, vth=1.0)


def test_parallel_electric_field_source_matches_moment_equation() -> None:
    """Frei et al. (2022), Eq. (81), drives only N10 at linear order."""
    field = jnp.asarray(1.0e-3)

    source = parallel_electric_field_source(4, 2, field)

    expected = jnp.zeros(15).at[3].set(-jnp.sqrt(2.0) * field)
    np.testing.assert_allclose(source, expected, rtol=0.0, atol=0.0)
    with pytest.raises(ValueError, match="hermite"):
        parallel_electric_field_source(0, 1, field)
    with pytest.raises(ValueError, match="laguerre"):
        parallel_electric_field_source(1, -1, field)
    with pytest.raises(ValueError, match="scalar"):
        parallel_electric_field_source(1, 0, jnp.ones(2))


def test_driven_collision_response_matches_saturation_and_derivative() -> None:
    """A dissipative moment ladder must reach its exact forced steady state."""
    damping = jnp.asarray([0.0, 2.0, 3.0, 5.0])
    collision = -jnp.diag(damping)
    active = (1, 2, 3)

    def current(field: jnp.ndarray) -> jnp.ndarray:
        source = parallel_electric_field_source(3, 0, field)
        return solve_driven_collision_response(collision, source, active_modes=active)[
            1
        ]

    field = jnp.asarray(1.0e-3)
    response = jax.jit(
        lambda value: solve_driven_collision_response(
            collision,
            parallel_electric_field_source(3, 0, value),
            active_modes=active,
        )
    )(field)
    expected_current = -jnp.sqrt(2.0) * field / damping[1]
    np.testing.assert_allclose(response[1], expected_current, rtol=2.0e-6)
    np.testing.assert_allclose(np.asarray(response)[[0, 2, 3]], 0.0, atol=0.0)

    reduced = np.asarray(collision)[np.ix_(active, active)]
    steady = np.asarray(response)[list(active)]
    transient = steady + jax.scipy.linalg.expm(jnp.asarray(reduced) * 20.0) @ (
        -jnp.asarray(steady)
    )
    np.testing.assert_allclose(transient, steady, rtol=1.0e-6, atol=1.0e-12)

    tangent = jax.grad(current)(field)
    step = 1.0e-5
    finite_difference = (current(field + step) - current(field - step)) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=2.0e-4)


def test_driven_collision_response_rejects_invalid_subspaces() -> None:
    matrix = jnp.eye(3)
    source = jnp.ones(3)
    with pytest.raises(ValueError, match="square"):
        solve_driven_collision_response(jnp.ones((2, 3)), source, active_modes=(1,))
    with pytest.raises(ValueError, match="dimension"):
        solve_driven_collision_response(matrix, jnp.ones(2), active_modes=(1,))
    with pytest.raises(ValueError, match="at least one"):
        solve_driven_collision_response(matrix, source, active_modes=())
    with pytest.raises(ValueError, match="unique"):
        solve_driven_collision_response(matrix, source, active_modes=(1, 1))
    with pytest.raises(ValueError, match="out-of-range"):
        solve_driven_collision_response(matrix, source, active_modes=(3,))


def test_reduced_sugama_current_recovers_high_charge_limit() -> None:
    """The Appendix-C current ordering must approach the common Lorentz limit."""
    source = parallel_electric_field_source(3, 1, jnp.asarray(1.0e-3))
    active_flow_modes = (2, 3, 6)

    def current(
        pair_model,
        ion_charge: float,
    ) -> float:
        electron_test, electron_field = pair_model(1.0, 1.0)
        electron_ion_test, _ = pair_model(1.0 / 1836.0, 1.0)
        collision = electron_test + electron_field + ion_charge * electron_ion_test
        response = solve_driven_collision_response(
            collision,
            source,
            active_modes=active_flow_modes,
        )
        return float(jnp.abs(response[2] / jnp.sqrt(2.0)))

    original_low_charge = current(drift_kinetic_sugama_pair_matrices, 1.0)
    improved_low_charge = current(drift_kinetic_improved_sugama_pair_matrices, 1.0)
    original_high_charge = current(drift_kinetic_sugama_pair_matrices, 100.0)
    improved_high_charge = current(drift_kinetic_improved_sugama_pair_matrices, 100.0)

    assert improved_low_charge / original_low_charge > 1.10
    assert abs(improved_high_charge / original_high_charge - 1.0) < 0.01


def test_linear_operator_package_reexports_streaming_kernel() -> None:
    from gkx.operators.linear import hermite_streaming as package_streaming
    from gkx.operators.linear.moments import hermite_streaming as streaming_impl

    assert hermite_streaming is package_streaming
    assert package_streaming is streaming_impl


def test_bessel_laguerre_kernels_match_independent_velocity_projection() -> None:
    """Eq. (2.13) must recover the weighted J0 Laguerre coefficients."""
    nodes, weights = np.polynomial.laguerre.laggauss(96)
    b_values = np.asarray([0.0, 0.5, 1.0, 2.0])
    kernels = np.asarray(bessel_laguerre_kernels(jnp.asarray(b_values), 5))

    projected = np.stack(
        [
            [
                np.sum(weights * j0(b * np.sqrt(nodes)) * eval_laguerre(n, nodes))
                for b in b_values
            ]
            for n in range(6)
        ]
    )
    np.testing.assert_allclose(kernels, projected, rtol=2.0e-5, atol=2.0e-7)


def test_bessel_laguerre_kernel_convergence_and_derivative() -> None:
    """The published finite-b truncation behavior and JAX tangent must hold."""
    b = jnp.asarray(1.0)
    kernels = bessel_laguerre_kernels(b, 16)

    # At b=1, the paper reports that retaining N=3 gives sub-0.1% FLR error.
    assert float(1.0 - jnp.sum(kernels[:4])) < 1.0e-3
    np.testing.assert_allclose(np.asarray(jnp.sum(kernels)), 1.0, atol=1.0e-7)
    np.testing.assert_allclose(
        np.asarray(kernels[1:] / kernels[:-1]),
        0.25 / np.arange(1, 17),
        rtol=2.0e-6,
    )

    tangent = jax.jvp(
        lambda value: bessel_laguerre_kernels(value, 5),
        (b,),
        (jnp.asarray(0.3),),
    )[1]
    step = jnp.asarray(1.0e-3)
    finite_difference = (
        bessel_laguerre_kernels(b + 0.3 * step, 5)
        - bessel_laguerre_kernels(b - 0.3 * step, 5)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        np.asarray(tangent), np.asarray(finite_difference), rtol=2.0e-4, atol=2.0e-5
    )

    compiled = jax.jit(lambda value: bessel_laguerre_kernels(value, 3))
    zero_limit = np.asarray(compiled(jnp.asarray(0.0)))
    np.testing.assert_array_equal(zero_limit, np.asarray([1.0, 0.0, 0.0, 0.0]))

    with pytest.raises(ValueError, match="n_max"):
        bessel_laguerre_kernels(b, -1)


@pytest.mark.parametrize("bessel_order", [0, 1, 2])
def test_associated_bessel_laguerre_expansion_recovers_bessel_function(
    bessel_order: int,
) -> None:
    """Frei et al. Eq. (2.12) must reconstruct J_m over velocity space."""
    b_values = np.asarray([0.0, 0.5, 1.0, 2.0])
    x = np.linspace(0.0, 8.0, 41)
    coefficients = np.asarray(
        jax.jit(
            lambda value: associated_bessel_laguerre_coefficients(
                value, bessel_order, 24
            )
        )(jnp.asarray(b_values))
    )
    polynomials = np.stack([eval_genlaguerre(n, bessel_order, x) for n in range(25)])
    reconstructed = x[None, :] ** (0.5 * bessel_order) * np.einsum(
        "nb,nx->bx", coefficients, polynomials
    )
    expected = jv(bessel_order, b_values[:, None] * np.sqrt(x[None, :]))
    np.testing.assert_allclose(reconstructed, expected, rtol=3.0e-5, atol=3.0e-6)

    if bessel_order == 0:
        np.testing.assert_allclose(
            coefficients,
            np.asarray(bessel_laguerre_kernels(jnp.asarray(b_values), 24)),
            rtol=2.0e-6,
            atol=2.0e-7,
        )


def test_associated_bessel_laguerre_coefficients_validate_orders() -> None:
    with pytest.raises(ValueError, match="bessel_order"):
        associated_bessel_laguerre_coefficients(jnp.asarray(1.0), -1, 2)
    with pytest.raises(ValueError, match="n_max"):
        associated_bessel_laguerre_coefficients(jnp.asarray(1.0), 0, -1)


@pytest.mark.parametrize(
    ("model", "direct"),
    [
        ("sugama", drift_kinetic_sugama_six_moment_contribution),
    ],
)
def test_generated_collision_matrix_matches_direct_published_equations(
    model, direct
) -> None:
    state = (
        jnp.arange(2 * 2 * 4 * 2, dtype=jnp.float32).reshape(2, 2, 4, 1, 1, 2) + 0.17j
    ).astype(jnp.complex64)
    frequency = jnp.asarray([0.2, 0.35], dtype=jnp.float32)
    table_result = apply_collision_moment_matrix(
        state,
        load_collision_moment_matrix(model),
        nu=frequency,
        weight=jnp.asarray(0.7),
    )
    direct_result = direct(state, nu=frequency, weight=jnp.asarray(0.7))
    np.testing.assert_allclose(
        np.asarray(table_result), np.asarray(direct_result), rtol=2.0e-6, atol=2.0e-6
    )


def test_collision_matrix_application_is_differentiable_and_fail_closed() -> None:
    state = (
        jnp.arange(8, dtype=jnp.float32).reshape(2, 4, 1, 1, 1).astype(jnp.complex64)
    )
    matrix = jnp.asarray(load_collision_moment_matrix("coulomb"))
    frequency = jnp.asarray([0.3], dtype=jnp.float32)
    tangent = jax.jvp(
        lambda scale, nu: apply_collision_moment_matrix(scale * state, matrix, nu=nu),
        (jnp.asarray(1.0), frequency),
        (jnp.asarray(0.4), jnp.asarray([0.2], dtype=frequency.dtype)),
    )[1]
    step = jnp.asarray(1.0e-3)
    plus = apply_collision_moment_matrix(
        (1.0 + 0.4 * step) * state, matrix, nu=frequency + 0.2 * step
    )
    minus = apply_collision_moment_matrix(
        (1.0 - 0.4 * step) * state, matrix, nu=frequency - 0.2 * step
    )
    np.testing.assert_allclose(
        np.asarray(tangent),
        np.asarray((plus - minus) / (2.0 * step)),
        rtol=3.0e-4,
        atol=3.0e-4,
    )

    with pytest.raises(ValueError, match="collision model must be one of"):
        load_collision_moment_matrix("unknown")
    with pytest.raises(ValueError, match="collision matrix must have shape"):
        apply_collision_moment_matrix(state, jnp.eye(7), nu=frequency)
    with pytest.raises(ValueError, match="nu must have length 2"):
        apply_collision_moment_matrix(
            jnp.broadcast_to(state, (2,) + state.shape), matrix, nu=jnp.ones(3)
        )


def test_collision_kperp_interpolation_matches_nodes_and_direct_operator() -> None:
    grid = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
    base = jnp.asarray(load_collision_moment_matrix("coulomb"), dtype=jnp.float32)
    table = jnp.stack([(1.0 + 0.5 * value) * base for value in grid])
    kperp = jnp.asarray([[[-0.3, 0.5]], [[1.0, 2.7]]], dtype=jnp.float32)
    interpolated = jax.jit(
        lambda target: interpolate_collision_moment_matrix(grid, table, target)
    )(kperp)
    expected = base[:, :, None, None, None] * (
        1.0 + 0.5 * jnp.clip(kperp, grid[0], grid[-1])
    )
    np.testing.assert_allclose(interpolated, expected, rtol=2.0e-6, atol=2.0e-6)

    state = (
        jnp.arange(2 * 4 * 4, dtype=jnp.float32).reshape(2, 4, 2, 1, 2) + 0.13j
    ).astype(jnp.complex64)
    result = apply_collision_moment_matrix(state, interpolated, nu=jnp.asarray(0.3))
    direct = apply_collision_moment_matrix(state, base, nu=jnp.asarray(0.3)) * (
        1.0 + 0.5 * jnp.clip(kperp, grid[0], grid[-1])
    )
    np.testing.assert_allclose(result, direct, rtol=3.0e-6, atol=3.0e-6)


def test_collision_matrix_kperp_interpolation_species_jvp_and_validation() -> None:
    grid = jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32)
    base = jnp.asarray(load_collision_moment_matrix("sugama"), dtype=jnp.float32)
    shared_table = jnp.stack([(1.0 + value) * base for value in grid])
    species_table = jnp.stack([shared_table, 2.0 * shared_table])
    target = jnp.asarray([[[[0.25]]], [[[1.25]]]], dtype=jnp.float32)
    result = interpolate_collision_moment_matrix(grid, species_table, target)
    np.testing.assert_allclose(result[0], 1.25 * base[:, :, None, None, None])
    np.testing.assert_allclose(result[1], 4.5 * base[:, :, None, None, None])
    state = (
        jnp.arange(2 * 2 * 4, dtype=jnp.float32).reshape(2, 2, 4, 1, 1, 1) + 0.2j
    ).astype(jnp.complex64)
    frequency = jnp.asarray([0.2, 0.3], dtype=jnp.float32)
    applied = jax.jit(apply_collision_moment_matrix)(state, result, nu=frequency)
    direct = drift_kinetic_sugama_six_moment_contribution(state, nu=frequency)
    expected = direct * jnp.asarray([1.25, 4.5])[:, None, None, None, None, None]
    np.testing.assert_allclose(applied, expected, rtol=3.0e-6, atol=3.0e-6)

    scalar = jnp.asarray(0.6, dtype=jnp.float32)
    tangent = jax.jvp(
        lambda value: interpolate_collision_moment_matrix(grid, shared_table, value),
        (scalar,),
        (jnp.asarray(0.4, dtype=jnp.float32),),
    )[1]
    step = jnp.asarray(1.0e-3, dtype=jnp.float32)
    finite_difference = (
        interpolate_collision_moment_matrix(grid, shared_table, scalar + 0.4 * step)
        - interpolate_collision_moment_matrix(grid, shared_table, scalar - 0.4 * step)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=4.0e-4, atol=4.0e-4)
    scalar_species = interpolate_collision_moment_matrix(grid, species_table, scalar)
    np.testing.assert_allclose(scalar_species[0], 1.6 * base)
    np.testing.assert_allclose(scalar_species[1], 3.2 * base)

    with pytest.raises(ValueError, match="at least two points"):
        interpolate_collision_moment_matrix(
            jnp.asarray([0.0]), shared_table[:1], scalar
        )
    with pytest.raises(ValueError, match="strictly increasing"):
        interpolate_collision_moment_matrix(
            jnp.asarray([0.0, 2.0, 1.0]), shared_table, scalar
        )
    with pytest.raises(ValueError, match="must have shape"):
        interpolate_collision_moment_matrix(grid, jnp.ones((3, 3)), scalar)
    with pytest.raises(ValueError, match="axis must match"):
        interpolate_collision_moment_matrix(grid, shared_table[:2], scalar)
    with pytest.raises(ValueError, match="must be square"):
        interpolate_collision_moment_matrix(grid, jnp.ones((3, 8, 7)), scalar)
    with pytest.raises(ValueError, match="species-leading"):
        interpolate_collision_moment_matrix(grid, species_table, jnp.ones((3, 1)))


def test_multispecies_collision_pair_table_interpolates_and_applies_in_jax() -> None:
    """Ordered-pair finite-b tables retain pair identity and the b=0 invariants."""

    density = jnp.asarray([1.3, 0.7], dtype=jnp.float32)
    mass = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
    temperature = jnp.asarray([1.2, 0.8], dtype=jnp.float32)
    matrix_zero = assemble_drift_kinetic_improved_sugama_matrix(
        density, mass, temperature
    )
    grid = jnp.asarray([0.0, 0.5, 1.0], dtype=jnp.float32)
    pair_slopes = jnp.asarray([[0.2, -0.1], [0.35, 0.15]], dtype=jnp.float32)
    table = jnp.stack(
        [matrix_zero * (1.0 + value * pair_slopes[..., None, None]) for value in grid],
        axis=2,
    )
    target = jnp.asarray([[[[0.0, 0.25]]], [[[0.75, 1.0]]]], dtype=jnp.float32)
    interpolated = jax.jit(
        lambda value: interpolate_collision_moment_matrix(grid, table, value)
    )(target)
    factors = 1.0 + pair_slopes[..., None, None, None] * target[:, None, ...]
    expected = matrix_zero[..., None, None, None] * factors[:, :, None, None, ...]
    np.testing.assert_allclose(interpolated, expected, rtol=2.0e-6, atol=2.0e-6)

    state = (
        1.0e-2
        * (
            jnp.arange(2 * 2 * 4 * 2, dtype=jnp.float32).reshape(2, 2, 4, 1, 1, 2)
            + 0.13j
        )
    ).astype(jnp.complex64)
    applied = jax.jit(apply_multispecies_collision_moment_matrix)(state, interpolated)
    for spatial_index in range(2):
        direct = apply_multispecies_collision_moment_matrix(
            state[..., spatial_index : spatial_index + 1],
            expected[..., spatial_index : spatial_index + 1],
        )
        np.testing.assert_allclose(
            applied[..., spatial_index : spatial_index + 1],
            direct,
            rtol=2.0e-6,
            atol=2.0e-6,
        )

    zero_matrix = interpolate_collision_moment_matrix(
        grid, table, jnp.asarray(0.0, dtype=jnp.float32)
    )
    zero_contribution = apply_multispecies_collision_moment_matrix(state, zero_matrix)
    zero_rates = multispecies_collision_invariant_rates(
        zero_contribution,
        density=density,
        mass=mass,
        temperature=temperature,
    )
    np.testing.assert_allclose(zero_rates.particle_density, 0.0, atol=2.0e-6)
    np.testing.assert_allclose(zero_rates.total_parallel_momentum, 0.0, atol=4.0e-6)
    np.testing.assert_allclose(zero_rates.total_thermal_energy, 0.0, atol=1.0e-5)

    direction = jnp.asarray([[[[0.0, 0.2]]], [[[-0.1, 0.0]]]], dtype=jnp.float32)
    tangent = jax.jvp(
        lambda value: interpolate_collision_moment_matrix(grid, table, value),
        (target,),
        (direction,),
    )[1]
    step = jnp.asarray(1.0e-3, dtype=jnp.float32)
    finite_difference = (
        interpolate_collision_moment_matrix(grid, table, target + step * direction)
        - interpolate_collision_moment_matrix(grid, table, target - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=6.0e-4, atol=6.0e-4)

    with pytest.raises(ValueError, match="equal target/source axes"):
        interpolate_collision_moment_matrix(grid, table[:, :1], jnp.asarray(0.4))
    with pytest.raises(ValueError, match="target-species-leading"):
        interpolate_collision_moment_matrix(grid, table, jnp.ones((3, 1)))


def _coulomb_cache(nl: int = 2, nm: int = 4):
    params = LinearParams(nu=0.05)
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=4, Nz=8, Lx=6.0, Ly=6.0))
    geometry = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    return params, build_linear_cache(grid, geometry, params, Nl=nl, Nm=nm)


def test_finite_wavelength_coulomb_operator_acts_on_h_through_linear_rhs() -> None:
    """The RHS adds weight * nu * C(b) H, with B = sqrt(2 cache.b) at every point."""

    from gkx.operators.linear.collision_tables import (
        collision_operator_from_config,
        finite_wavelength_coulomb_matrices,
    )
    from gkx.operators.linear.moments import build_H

    with jax.enable_x64(True):
        params, cache = _coulomb_cache()
        shape = (2, 4) + tuple(np.asarray(cache.b).shape[1:])
        state = jnp.asarray(
            np.random.default_rng(3).standard_normal(shape)
            + 1j * np.random.default_rng(4).standard_normal(shape)
        )
        one = jnp.ones(1)
        operator = collision_operator_from_config(
            "coulomb_finite_kperp", density=one, mass=one, temperature=one, nu=0.3
        )
        terms = LinearTerms(
            streaming=0.0,
            mirror=0.0,
            curvature=0.0,
            gradb=0.0,
            diamagnetic=0.0,
            collisions=0.4,
            hypercollisions=0.0,
            hyperdiffusion=0.0,
            end_damping=0.0,
            apar=0.0,
            bpar=0.0,
        )
        rhs, phi = linear_rhs_cached(
            state,
            cache,
            params,
            terms=terms,
            collision_operator=operator,
            use_jit=False,
        )
        fields = FieldState(phi=phi, apar=None, bpar=None)
        hamiltonian = build_H(state, cache.Jl, phi, jnp.asarray(params.tz))
        matrices = finite_wavelength_coulomb_matrices(jnp.asarray(cache.b)[0], 2, 4)
        expected = apply_multispecies_collision_moment_matrix(
            hamiltonian, (0.4 * 0.3 * matrices)[None, None]
        )
        np.testing.assert_allclose(rhs, expected, rtol=1e-11, atol=1e-11)
        bound = operator.bind(cache)
        assert bound.bind(cache) is bound
        context = CollisionContext(state, hamiltonian, fields, cache, params)
        np.testing.assert_allclose(
            bound.apply(context), operator.apply(context), rtol=1e-12, atol=1e-12
        )
        leaves, tree = jax.tree_util.tree_flatten(bound)
        assert jax.tree_util.tree_unflatten(tree, leaves).nl == 2
        jitted = jax.jit(lambda op, ctx: op.apply(ctx))(bound, context)
        np.testing.assert_allclose(jitted, bound.apply(context), rtol=1e-12, atol=1e-15)


def test_finite_wavelength_coulomb_differs_from_landau_only_by_its_b_dependence() -> (
    None
):
    """Same collisionality axis as ``landau``: the RHS difference is nu (C(b) - C(0)) H."""

    from gkx.operators.linear.collision_tables import (
        collision_operator_from_config,
        finite_wavelength_coulomb_matrices,
    )
    from gkx.operators.linear.moments import build_H

    with jax.enable_x64(True):
        params, cache = _coulomb_cache()
        shape = (2, 4) + tuple(np.asarray(cache.b).shape[1:])
        state = jnp.asarray(np.random.default_rng(5).standard_normal(shape) + 0.5j)
        one = jnp.ones(1)
        operator = collision_operator_from_config(
            "coulomb_finite_kperp", density=one, mass=one, temperature=one, nu=params.nu
        )
        terms = LinearTerms(
            streaming=0.0,
            mirror=0.0,
            curvature=0.0,
            gradb=0.0,
            diamagnetic=0.0,
            collisions=1.0,
            hypercollisions=0.0,
            hyperdiffusion=0.0,
            end_damping=0.0,
            apar=0.0,
            bpar=0.0,
        )
        landau, phi = linear_rhs_cached(
            state, cache, params, terms=terms, use_jit=False
        )
        coulomb, _ = linear_rhs_cached(
            state,
            cache,
            params,
            terms=terms,
            collision_operator=operator,
            use_jit=False,
        )
        b = jnp.asarray(cache.b)[0]
        change = finite_wavelength_coulomb_matrices(b, 2, 4) - (
            finite_wavelength_coulomb_matrices(jnp.zeros_like(b), 2, 4)
        )
        hamiltonian = build_H(state, cache.Jl, phi, jnp.asarray(params.tz))
        expected = apply_multispecies_collision_moment_matrix(
            hamiltonian, (float(params.nu) * change)[None, None]
        )
        np.testing.assert_allclose(coulomb - landau, expected, rtol=1e-10, atol=1e-12)


def test_finite_wavelength_coulomb_operator_validates_inputs() -> None:
    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
        collision_operator_from_config,
    )

    one = jnp.ones(1)
    operator = build_finite_wavelength_coulomb_operator(one, one, one)
    assert isinstance(operator, FiniteWavelengthCoulombOperator)
    assert (operator.nl, operator.nm) == (2, 4)
    assert float(np.asarray(operator.pair_frequency)[0, 0]) == pytest.approx(1.0)
    scaled = build_finite_wavelength_coulomb_operator(
        jnp.asarray([0.5]),
        jnp.asarray([4.0]),
        jnp.asarray([2.0]),
        3,
        6,
        charge=jnp.asarray([2.0]),
    )
    assert (scaled.nl, scaled.nm) == (3, 6)
    assert float(np.asarray(scaled.pair_frequency)[0, 0]) == pytest.approx(
        0.5 * 2.0**4 / (2.0 * 2.0**1.5)
    )
    configured = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.asarray([0.5]),
        mass=jnp.asarray([4.0]),
        temperature=jnp.asarray([2.0]),
        nu=jnp.asarray([0.1]),
        nl=4,
        nm=3,
    )
    assert (configured.nl, configured.nm) == (4, 3)
    np.testing.assert_allclose(np.asarray(configured.pair_frequency), [[0.1]])
    two = build_finite_wavelength_coulomb_operator(
        jnp.asarray([1.0, 0.5]),
        jnp.asarray([1.0 / 1836.0, 1.0]),
        jnp.asarray([1.0, 2.0]),
        2,
        4,
        charge=jnp.asarray([-1.0, 2.0]),
    )
    assert two.pair_frequency.shape == (2, 2)
    assert two.charge == (-1.0, 2.0)
    assert float(np.asarray(two.pair_frequency)[0, 1]) == pytest.approx(
        0.5 * 1.0**2 * 2.0**2 / np.sqrt(1.0 / 1836.0)
    )
    cfg_two = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.asarray([1.0, 0.5]),
        mass=jnp.asarray([1.0 / 1836.0, 1.0]),
        temperature=jnp.asarray([1.0, 2.0]),
        charge=jnp.asarray([-1.0, 2.0]),
        nu=jnp.asarray([0.2, 0.05]),
    )
    assert cfg_two is not None and cfg_two.pair_frequency.shape == (2, 2)
    np.testing.assert_allclose(
        np.asarray(cfg_two.pair_frequency),
        [[0.2, 0.2 * (0.5 * 4.0) / 1.0], [0.05 * 1.0 / (0.5 * 4.0), 0.05]],
    )
    assert _configure("landau") is None
    with pytest.raises(ValueError, match="density must be positive"):
        build_finite_wavelength_coulomb_operator(-one, one, one)
    for charge, message in (([1, 2], "equal length"), ([0], "nonzero")):
        with pytest.raises(ValueError, match=message):
            build_finite_wavelength_coulomb_operator(
                one, one, one, charge=jnp.asarray(charge)
            )
    with pytest.raises(ValueError, match="length-1 vector"):
        collision_operator_from_config(
            "coulomb_finite_kperp",
            density=one,
            mass=one,
            temperature=one,
            nu=jnp.ones(2),
        )
    params, cache = _coulomb_cache(3, 3)
    state = jnp.zeros((3, 3) + tuple(np.asarray(cache.b).shape[1:]), jnp.complex64)
    context = CollisionContext(state, state, None, cache, params)
    with pytest.raises(ValueError, match="built for"):
        operator.apply(context)
    with pytest.raises(ValueError, match="built for 1 species"):
        operator.apply(context._replace(hamiltonian=jnp.stack([state, state])))
    with pytest.raises(ValueError, match="built for 2 species"):
        two.apply(context)


def _refusal_context(species: int, b_axes: int) -> CollisionContext:
    state = jnp.zeros((species, 2, 4, 1, 1, 1), jnp.complex128)
    cache = SimpleNamespace(b=jnp.ones((b_axes, 1, 1, 1)))
    return CollisionContext(state, state, None, cache, None)


def _build_coulomb(
    density=(1.0, 1.0), mass=(1.0, 1.0), temp=(1.0, 1.0), layout=(2, 4), charge=None
):
    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
    )

    return build_finite_wavelength_coulomb_operator(
        jnp.asarray(density), mass, temp, *layout, charge=charge
    )


def _apply_sugama(species=1, b_axes=1, frequency=(1, 1)):
    table = jnp.zeros((2, 8, 8))
    return EqualSpeciesFiniteWavelengthSugamaOperator(
        jnp.asarray([0.0, 2.0]), jnp.ones(frequency), table, table
    ).apply(_refusal_context(species, b_axes))


def _apply_coulomb_with_three_frequencies():
    operator = replace(_build_coulomb(), pair_frequency=jnp.ones((3, 3)))
    return operator.apply(_refusal_context(2, 2))


def _configure(name):
    from gkx.operators.linear.collision_tables import collision_operator_from_config

    one = jnp.ones(1)
    return collision_operator_from_config(name, density=one, mass=one, temperature=one)


def _species_matrices_at(b):
    from gkx.operators.linear.collision_tables import (
        finite_wavelength_coulomb_species_matrices,
    )

    one = np.ones(2)
    return finite_wavelength_coulomb_species_matrices(b, 2, 4, one, one)


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: _apply_sugama(species=2), "tables require one species"),
        (lambda: _apply_sugama(b_axes=2), "must have one species axis"),
        (lambda: _apply_sugama(frequency=(2, 2)), r"must have shape \(1, 1\)"),
        (_apply_coulomb_with_three_frequencies, r"must have shape \(2, 2\)"),
        (lambda: _species_matrices_at(jnp.ones(3)), "b must have leading axis 2"),
        (lambda: _build_coulomb(layout=(0, 4)), "Nl, and Nm must be positive"),
        (
            lambda: jax.jit(lambda m: _build_coulomb(mass=m).pair_frequency)(
                jnp.ones(2)
            ),
            "requires concrete mass, temperature, and charge",
        ),
        (
            lambda: _build_coulomb(mass=(1.0, 1.0, 1.0)),
            "density, mass, temperature, and charge must have equal length",
        ),
        (
            lambda: _build_coulomb((1.0,), (1.0, 1.0), (1.0,)),
            "density, mass, and temperature must have equal length",
        ),
        (lambda: _build_coulomb(temp=(1.0, 0.0)), "temperature must be positive"),
        (lambda: _build_coulomb(charge=(1.0, 0.0)), "charge must be nonzero"),
        (lambda: _build_coulomb(density=(1.0, 0.0)), "density must be positive"),
        (lambda: _configure("unknown"), "collision_operator must be one of"),
    ],
)
def test_finite_wavelength_collisions_refuse_bad_input(call, message) -> None:
    with pytest.raises(ValueError, match=message):
        call()


def test_multispecies_finite_wavelength_coulomb_rhs_and_bind_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-species coulomb_finite_kperp matches landau at b=0, adds FLR at finite b, and binds once."""

    import dataclasses

    from gkx.operators.linear import collision_tables
    from gkx.operators.linear.collision_tables import (
        build_finite_wavelength_coulomb_operator,
        collision_operator_from_config,
        finite_wavelength_coulomb_species_matrices,
    )
    from gkx.solvers.time_runners import integrate_linear_from_config

    nl, nm = 2, 4
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    grid_b0 = build_spectral_grid(GridConfig(Nx=1, Ny=1, Nz=6, Lx=6.0, Ly=6.0))
    grid_fb = build_spectral_grid(GridConfig(Nx=2, Ny=4, Nz=6, Lx=6.0, Ly=6.0))
    mass = jnp.asarray([1.0 / 1836.0, 1.0])
    temp = jnp.asarray([1.0, 1.0])
    density = jnp.asarray([1.0, 1.0])
    charge = jnp.asarray([-1.0, 1.0])
    rho = jnp.sqrt(mass * temp) / jnp.abs(charge)
    nu = jnp.asarray([0.04, 0.01])
    params_landau = LinearParams(
        mass=mass,
        temp=temp,
        density=density,
        charge_sign=charge,
        rho=rho,
        vth=jnp.sqrt(2.0 * temp / mass),
        nu=nu,
        fprim=jnp.asarray([0.5, 0.5]),
        tprim=jnp.asarray([1.0, 1.0]),
        collision_model="landau",
    )
    cache_b0 = build_linear_cache(grid_b0, geom, params_landau, Nl=nl, Nm=nm)
    cache_fb = build_linear_cache(grid_fb, geom, params_landau, Nl=nl, Nm=nm)
    rng = np.random.default_rng(11)
    g_b0 = jnp.asarray(
        rng.normal(size=(2, nl, nm, grid_b0.ky.size, grid_b0.kx.size, 6))
        + 1j * rng.normal(size=(2, nl, nm, grid_b0.ky.size, grid_b0.kx.size, 6)),
        dtype=jnp.complex128,
    )
    g_fb = jnp.asarray(
        rng.normal(size=(2, nl, nm, grid_fb.ky.size, grid_fb.kx.size, 6))
        + 1j * rng.normal(size=(2, nl, nm, grid_fb.ky.size, grid_fb.kx.size, 6)),
        dtype=jnp.complex128,
    )

    op = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=density,
        mass=mass,
        temperature=temp,
        charge=charge,
        nu=nu,
        nl=nl,
        nm=nm,
    )
    assert op is not None
    # At b = 0, coulomb_finite_kperp matches drift-kinetic landau to round-off.
    rhs_landau_0, _ = linear_rhs_cached(g_b0, cache_b0, params_landau, use_jit=False)
    rhs_flr_0, _ = linear_rhs_cached(
        g_b0,
        cache_b0,
        dataclasses.replace(params_landau, collision_model="dougherty"),
        collision_operator=op.bind(cache_b0),
        use_jit=False,
    )
    np.testing.assert_allclose(
        np.asarray(rhs_flr_0), np.asarray(rhs_landau_0), rtol=1e-11, atol=1e-12
    )

    # At finite b, the difference from landau is finite and nonzero, and bind runs once per integration.
    rhs_landau_fb, _ = linear_rhs_cached(g_fb, cache_fb, params_landau, use_jit=False)
    rhs_flr_fb, _ = linear_rhs_cached(
        g_fb,
        cache_fb,
        dataclasses.replace(params_landau, collision_model="dougherty"),
        collision_operator=op.bind(cache_fb),
        use_jit=False,
    )
    assert float(jnp.linalg.norm(rhs_flr_fb - rhs_landau_fb)) > 1e-4

    # Field-only storage: (ns, ns, n, n, *spatial), half the size of (2, ns, ns, n, n, *spatial).
    bound_fb = op.bind(cache_fb)
    assert bound_fb.matrices is not None
    assert bound_fb.matrices.shape == (
        2,
        2,
        nl * nm,
        nl * nm,
        grid_fb.ky.size,
        grid_fb.kx.size,
        6,
    )

    # Exact parity with explicit apply_multispecies_collision_moment_matrix on complex H.
    full_mats = finite_wavelength_coulomb_species_matrices(
        cache_fb.b, nl, nm, mass, temp, charge=charge
    )
    freq = op.pair_frequency.reshape((2, 2, 1, 1, 1, 1, 1))
    eye = jnp.eye(2, dtype=freq.dtype).reshape((2, 2, 1, 1, 1, 1, 1))
    explicit = apply_multispecies_collision_moment_matrix(
        g_fb,
        eye * jnp.sum(freq * full_mats[0], axis=1, keepdims=True) + freq * full_mats[1],
    )
    np.testing.assert_allclose(
        np.asarray(bound_fb.apply(CollisionContext(g_fb, g_fb, None, cache_fb, None))),
        np.asarray(explicit),
        rtol=1e-13,
        atol=1e-13,
    )

    calls = 0
    real_eval = collision_tables._finite_wavelength_species_field_matrices

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_eval(*args, **kwargs)

    monkeypatch.setattr(
        collision_tables, "_finite_wavelength_species_field_matrices", counted
    )
    tcfg = TimeConfig(
        t_max=0.02, dt=0.01, method="rk2", collision_operator="coulomb_finite_kperp"
    )
    out = integrate_linear_from_config(g_fb, grid_fb, geom, params_landau, tcfg)
    assert calls == 1
    assert bool(jnp.all(jnp.isfinite(out[0])))

    # Concrete NumPy mass/temperature/charge build inside jax.jit with traced density + grad.
    mass_np = np.array([1.0 / 1836.0, 1.0])
    temp_np = np.array([1.2, 0.8])
    charge_np = np.array([-1.0, 1.0])

    @jax.jit
    def jit_apply(dens_arg):
        op_jit = build_finite_wavelength_coulomb_operator(
            dens_arg, mass_np, temp_np, nl, nm, charge=charge_np
        )
        y = op_jit.bind(cache_b0).apply(
            CollisionContext(g_b0, g_b0, None, cache_b0, None)
        )
        return jnp.sum(jnp.abs(y) ** 2)

    val, grad_d = jax.value_and_grad(jit_apply)(jnp.asarray([1.0, 1.0]))
    assert np.isfinite(float(val)) and np.all(np.isfinite(np.asarray(grad_d)))
    eps = 1e-6
    fd0 = (
        float(jit_apply(jnp.asarray([1.0 + eps, 1.0])))
        - float(jit_apply(jnp.asarray([1.0 - eps, 1.0])))
    ) / (2.0 * eps)
    np.testing.assert_allclose(float(grad_d[0]), fd0, rtol=1e-5, atol=1e-7)


@pytest.fixture
def share_always(monkeypatch):
    """Share the masked points' matrix on grids of any size."""

    monkeypatch.setattr(collisions, "_SHARE_MASKED_ABOVE_BYTES", 0)


def _species_coulomb(species: int, dtype=jnp.float64, **grid_options):
    """``(operator, cache, rho^2)`` of electrons and deuterium, or of one species."""

    from gkx.operators.linear.collision_tables import collision_operator_from_config

    mass, charge = np.array([1 / 3670.0, 1.0]), np.array([-1.0, 1.0])
    mass, charge = mass[-species:], charge[-species:]
    ones = np.ones(species)
    params = LinearParams(
        mass=jnp.asarray(mass),
        temp=jnp.asarray(ones),
        density=jnp.asarray(ones),
        charge_sign=jnp.asarray(charge),
        rho=jnp.asarray(np.sqrt(mass)),
        vth=jnp.asarray(np.sqrt(2.0 / mass)),
        nu=jnp.asarray(0.1 * ones),
        fprim=jnp.asarray(ones),
        tprim=jnp.asarray(ones),
    )
    options = dict(Nx=8, Ny=8, Nz=4, Lx=6.0, Ly=6.0) | grid_options
    cache = build_linear_cache(
        build_spectral_grid(GridConfig(**options)),
        SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18),
        params,
        Nl=2,
        Nm=4,
    )
    if dtype == jnp.float32:
        b = np.asarray(cache.b[-1:], np.float32) * mass.astype(np.float32).reshape(
            -1, 1, 1, 1
        )
        cache = replace(cache, b=jnp.asarray(b))
    operator = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.asarray(ones, dtype),
        mass=mass.astype(dtype),
        temperature=ones.astype(dtype),
        charge=charge.astype(dtype),
        nu=jnp.asarray(0.1 * ones, dtype),
    )
    return operator, cache, jnp.asarray(mass).reshape(-1, 1, 1, 1)


def _act(operator, cache, state):
    return operator.apply(CollisionContext(state, state, None, cache, None))


@pytest.mark.parametrize("species", [1, 2])
@pytest.mark.parametrize("dtype,rtol", [(jnp.float64, 1e-14), (jnp.float32, 1e-6)])
def test_masked_points_share_one_coulomb_matrix(
    species, dtype, rtol, share_always
) -> None:
    """Storage falls to the kept points plus one; the action and its adjoint do not change."""

    operator, cache, _ = _species_coulomb(species, dtype)
    bound = operator.bind(cache)
    mask = np.asarray(cache.dealias_mask)
    kept, points = 4 * int(mask.sum()), 4 * mask.size
    assert mask[0, 0] and not np.any(np.asarray(cache.b)[:, 0, 0])  # keeps its own
    assert bound.matrices.shape == (species, species, 8, 8, kept + 1)
    assert kept + 1 < points / 2
    dense = replace(operator, matrices=operator._evaluate(operator._checked(cache)))

    rng = np.random.default_rng(3)
    shape = (species, 2, 4) + cache.b.shape[1:]
    # Power at the masked points too: they keep the b = 0 operator.
    state, probe = (
        jnp.asarray(
            rng.normal(size=shape) + 1j * rng.normal(size=shape),
            jnp.result_type(dtype, jnp.complex64),
        )
        for _ in range(2)
    )
    got, expected = _act(bound, cache, state), _act(dense, cache, state)
    assert got.dtype == expected.dtype
    atol = rtol * float(jnp.max(jnp.abs(expected)))
    np.testing.assert_allclose(got, expected, rtol=0, atol=atol)
    np.testing.assert_allclose(
        jax.jit(_act)(bound, cache, state), expected, rtol=0, atol=atol
    )
    if dtype == jnp.float32:
        return
    pair = jnp.stack([state, probe])
    np.testing.assert_allclose(
        jax.vmap(lambda g: _act(bound, cache, g))(pair)[1],
        _act(dense, cache, probe),
        rtol=0,
        atol=atol,
    )

    def work(g, op):
        return jnp.sum(jnp.real(jnp.conj(probe) * _act(op, cache, g)) ** 2)

    # With respect to the state and, through the bound operator, the frequencies.
    for argnum in (0, 1):
        gradients = [jax.grad(work, argnum)(state, op) for op in (bound, dense)]
        if argnum:
            gradients = [op.pair_frequency for op in gradients]
        np.testing.assert_allclose(
            *gradients, rtol=0, atol=1e-12 * float(jnp.max(jnp.abs(gradients[1])))
        )
    ones = jax.grad(lambda op: jnp.sum(op.matrices))(bound).matrices
    np.testing.assert_array_equal(ones, jnp.ones_like(bound.matrices))


def test_shared_coulomb_storage_on_a_64x64x32_grid(monkeypatch) -> None:
    """The 2/3 mask keeps 22 x 43 of 33 x 64 modes: 30,273 of 67,584 matrices."""

    operator, cache, _ = _species_coulomb(1, Nx=64, Ny=64, Nz=32)
    grid = cache.b.shape[1:]
    assert grid == (33, 64, 32)
    size = 8 * 8 * 67584 * 8  # bytes of one float64 matrix per point: far below 1 GiB
    for limit, points in ((None, grid), (size, grid), (size - 1, (30273,))):
        if limit is not None:
            monkeypatch.setattr(collisions, "_SHARE_MASKED_ABOVE_BYTES", limit)
        shape = jax.eval_shape(lambda: operator.bind(cache)).matrices.shape
        assert shape == (1, 1, 8, 8, *points)


def test_bound_coulomb_matrices_are_shared_only_when_b_is_known_to_vanish(
    share_always,
) -> None:
    """A single ky, a cache with b at masked points and a traced b keep one matrix per point."""

    operator, cache, rho2 = _species_coulomb(2)
    mask = np.asarray(cache.dealias_mask)[..., None]
    grid = cache.b.shape[1:]
    single, one_ky, _ = _species_coulomb(2, Ny=1)
    other = replace(cache, b=cache.b + 0.1 * rho2)
    for op, item in ((single, one_ky), (operator, other)):
        bound = op.bind(item)
        assert bound.shared_mask is None
        assert bound.matrices.shape[4:] == item.b.shape[1:]
    # A single ky is never dealiased, whatever mask and b a custom cache carries.
    custom = replace(
        one_ky,
        b=jnp.zeros_like(one_ky.b),
        dealias_mask=jnp.arange(one_ky.b.shape[2])[None] < 2,
    )
    assert single.bind(custom).shared_mask is None

    # Another grid with as many points is refused, as the dense broadcast refuses it.
    bound, (ky, kx, nz) = operator.bind(cache), grid
    turned = replace(cache, b=cache.b.reshape(2, ky, 2 * kx, nz // 2))
    wrong, right = (jnp.ones((2, 2, 4) + g) for g in (turned.b.shape[1:], grid))
    for act in (_act, jax.jit(_act)):
        for item, state in ((turned, wrong), (cache, wrong), (turned, right)):
            with pytest.raises(ValueError, match="bound to a cache of grid"):
                act(bound, item, state)

    # A direction that differs between points of equal b and is nonzero where b = 0.
    b = np.asarray(cache.b[-1])
    direction = np.random.default_rng(5).uniform(0.1, 1.0, size=grid) * mask
    values, counts = np.unique(b[np.broadcast_to(mask, grid)], return_counts=True)
    repeated = np.argwhere((b == values[(values > 0) & (counts > 1)][0]) & mask)
    first, second = (direction[tuple(point)] for point in repeated[:2])
    assert first != second and b[0, 0, 0] == 0 and direction[0, 0, 0] > 0
    state = jnp.asarray(np.random.default_rng(7).normal(size=(2, 2, 4) + grid))

    def work(t):
        moved = replace(cache, b=cache.b + t * rho2 * direction)
        bound = operator.bind(moved)
        assert (bound.shared_mask is None) == isinstance(t, jax.core.Tracer)
        return jnp.sum(_act(bound, moved, state) ** 2)

    def dense_work(t):
        moved = replace(cache, b=cache.b + t * rho2 * direction)
        matrices = operator._evaluate(operator._checked(moved))
        return jnp.sum(_act(replace(operator, matrices=matrices), moved, state) ** 2)

    np.testing.assert_allclose(
        jax.grad(work)(0.0), jax.grad(dense_work)(0.0), rtol=1e-12
    )
    h = 1e-4  # one-sided, second order: b may not become negative
    difference = (-3 * work(0.0) + 4 * work(h) - work(2 * h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(work)(0.0), difference, rtol=1e-5)


def test_equal_species_finite_wavelength_sugama_uses_hamiltonian_and_jvp() -> None:
    """The finite-b Sugama table acts on H and retains differentiable interpolation."""

    grid = jnp.asarray([0.0, 1.0], dtype=jnp.float32)
    test = jnp.asarray([[[-1.0]], [[-2.0]]], dtype=jnp.float32)
    field = jnp.asarray([[[0.25]], [[0.5]]], dtype=jnp.float32)
    operator = EqualSpeciesFiniteWavelengthSugamaOperator(
        grid,
        jnp.asarray([[0.4]], dtype=jnp.float32),
        test,
        field,
    )
    distribution = jnp.ones((1, 1, 1, 1, 2), dtype=jnp.complex64)
    hamiltonian = 3.0 * distribution

    def evaluate(bessel_argument: jnp.ndarray) -> jnp.ndarray:
        context = CollisionContext(
            distribution=distribution,
            hamiltonian=hamiltonian,
            fields=FieldState(phi=jnp.zeros((1, 1, 2)), apar=None, bpar=None),
            cache=SimpleNamespace(b=0.5 * bessel_argument[None, None, None, :] ** 2),
            parameters=SimpleNamespace(),
        )
        return operator.apply(context)

    argument = jnp.asarray([0.25, 0.75], dtype=jnp.float32)
    expected = 0.4 * (-0.75 - 0.75 * argument) * hamiltonian
    np.testing.assert_allclose(jax.jit(evaluate)(argument), expected, rtol=2.0e-6)
    direction = jnp.asarray([0.1, -0.2], dtype=jnp.float32)
    tangent = jax.jvp(evaluate, (argument,), (direction,))[1]
    step = jnp.asarray(1.0e-3, dtype=jnp.float32)
    finite_difference = (
        evaluate(argument + step * direction) - evaluate(argument - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(
        tangent,
        finite_difference,
        rtol=8.0e-4,
        atol=8.0e-4,
    )
    assert len(jax.tree_util.tree_leaves(operator)) == 4


def test_drift_kinetic_and_tabulated_operators_use_declared_state_conventions() -> None:
    """Drift-kinetic matrices act on G while finite-b tables act on H."""

    density = jnp.asarray([1.3, 0.7], dtype=jnp.float32)
    mass = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
    temperature = jnp.asarray([1.2, 0.8], dtype=jnp.float32)
    params = LinearParams(
        charge_sign=jnp.asarray([1.0, -1.0]),
        density=density,
        mass=mass,
        temp=temperature,
        vth=jnp.ones(2),
        rho=jnp.asarray([1.0, 0.5]),
        tz=jnp.asarray([1.0, -1.0]),
    )
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    geometry = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    cache = build_linear_cache(grid, geometry, params, Nl=2, Nm=4)
    state = (
        1.0e-3
        * jnp.arange(2 * 2 * 4 * 2 * 2 * 4, dtype=jnp.float32).reshape(2, 2, 4, 2, 2, 4)
    ).astype(jnp.complex64)
    matrix = assemble_drift_kinetic_improved_sugama_matrix(density, mass, temperature)
    table = jnp.stack([matrix, matrix], axis=2)
    tabulated = TabulatedMultispeciesCollisionOperator(
        jnp.asarray([0.0, 2.0], dtype=jnp.float32), table
    )
    drift_kinetic = DriftKineticMomentCollisionOperator(matrix)
    terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.7,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    tabulated_rhs = jax.jit(
        lambda value, operator: linear_rhs_cached(
            value,
            cache,
            params,
            terms=terms,
            collision_operator=operator,
        )[0]
    )(state, tabulated)
    assert np.all(np.isfinite(tabulated_rhs))
    drift_kinetic_rhs, _ = linear_rhs_cached(
        state,
        cache,
        params,
        terms=terms,
        collision_operator=drift_kinetic,
    )
    expected = 0.7 * apply_multispecies_collision_moment_matrix(state, matrix)
    np.testing.assert_allclose(drift_kinetic_rhs, expected, rtol=3.0e-6, atol=3.0e-6)
    context = CollisionContext(
        state,
        state.at[:, 0, 3].add(0.5),
        None,
        cache,
        params,
    )
    np.testing.assert_allclose(
        drift_kinetic.apply(context),
        apply_multispecies_collision_moment_matrix(state, matrix),
        rtol=3.0e-6,
        atol=3.0e-6,
    )
    assert not np.allclose(tabulated.apply(context), drift_kinetic.apply(context))
    assert len(jax.tree_util.tree_leaves(tabulated)) == 2

    bad_operator = TabulatedMultispeciesCollisionOperator(
        jnp.asarray([0.0, 1.0]), jnp.zeros((2, 2, 8, 8))
    )
    with pytest.raises(ValueError, match="target, source, kperp"):
        linear_rhs_cached(
            state,
            cache,
            params,
            terms=terms,
            collision_operator=bad_operator,
        )


def test_collision_table_converges_for_physical_finite_larmor_operator() -> None:
    """Held-out Mandell finite-b matrices converge at interpolation design order."""

    nl, nm = 2, 3
    mode_count = nl * nm
    eigenvalues = jnp.asarray(
        [[2 * ell + hermite for hermite in range(nm)] for ell in range(nl)],
        dtype=jnp.float32,
    )

    def collision_matrix(kperp: float) -> jnp.ndarray:
        b = jnp.asarray([[[[kperp**2]]]], dtype=jnp.float32)
        gyroaverage = jnp.moveaxis(J_l_all(b, nl - 1), 0, 1)
        lower = jnp.pad(gyroaverage[:, :-1], ((0, 0), (1, 0), (0, 0), (0, 0), (0, 0)))
        columns = []
        for column in range(mode_count):
            ell, hermite = column % nl, column // nl
            basis = jnp.zeros((1, nl, nm, 1, 1, 1), dtype=jnp.complex64)
            basis = basis.at[0, ell, hermite, 0, 0, 0].set(1.0)
            contribution = collisions_contribution(
                basis,
                G=basis,
                Jl=gyroaverage,
                JlB=gyroaverage + lower,
                b=b,
                nu=jnp.asarray([1.0]),
                lb_lam=eigenvalues,
                weight=jnp.asarray(1.0),
            )
            packed = jnp.swapaxes(contribution, 1, 2).reshape(1, mode_count)
            columns.append(packed[0])
        return jnp.stack(columns, axis=1).real

    targets = (0.17, 0.43, 0.79, 1.11)
    state = (
        jnp.arange(mode_count * 4, dtype=jnp.float32).reshape(nl, nm, 2, 1, 2) + 0.2j
    ).astype(jnp.complex64)
    spacings = np.asarray([0.4, 0.2, 0.1])
    errors = []
    for spacing in spacings:
        grid = jnp.arange(0.0, 1.6 + spacing / 2.0, spacing, dtype=jnp.float32)
        table = jnp.stack([collision_matrix(float(value)) for value in grid])
        interpolated = []
        direct = []
        for target in targets:
            matrix = interpolate_collision_moment_matrix(
                grid, table, jnp.asarray(target)
            )
            interpolated.append(
                apply_collision_moment_matrix(state, matrix, nu=jnp.asarray(1.0))
            )
            direct.append(
                apply_collision_moment_matrix(
                    state, collision_matrix(target), nu=jnp.asarray(1.0)
                )
            )
        interpolated_stack = jnp.stack(interpolated)
        direct_stack = jnp.stack(direct)
        errors.append(
            float(
                jnp.linalg.norm(interpolated_stack - direct_stack)
                / jnp.linalg.norm(direct_stack)
            )
        )

    observed_order = float(np.polyfit(np.log(spacings), np.log(errors), 1)[0])
    assert all(fine < coarse for coarse, fine in zip(errors, errors[1:]))
    assert errors[-1] < 1.0e-3
    assert 1.8 <= observed_order <= 2.3


def test_sugama_pair_matrices_recover_published_like_species_operator() -> None:
    test_matrix, field_matrix = drift_kinetic_sugama_pair_matrices(
        jnp.asarray(1.0), jnp.asarray(1.0)
    )
    np.testing.assert_allclose(
        np.asarray(test_matrix + field_matrix),
        load_collision_moment_matrix("sugama"),
        rtol=3.0e-6,
        atol=3.0e-6,
    )

    unequal_test, unequal_field = drift_kinetic_sugama_pair_matrices(
        jnp.asarray(4.0), jnp.asarray(2.0)
    )
    np.testing.assert_allclose(
        np.asarray([unequal_test[2, 6], unequal_test[4, 1]]),
        np.asarray([0.2746838629245758, -0.2001875340938568]),
        rtol=2.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray([unequal_field[2, 6], unequal_field[3, 2]]),
        np.asarray([-1.0987355709075928, -0.3171776235103607]),
        rtol=2.0e-6,
    )


def test_improved_sugama_pair_matches_published_equal_and_unequal_coefficients() -> (
    None
):
    test_matrix, field_matrix = drift_kinetic_improved_sugama_pair_matrices(
        jnp.asarray(1.0), jnp.asarray(1.0)
    )
    np.testing.assert_allclose(
        np.asarray(test_matrix + field_matrix),
        load_collision_moment_matrix("improved_sugama"),
        rtol=3.0e-6,
        atol=3.0e-6,
    )

    unequal_test, unequal_field = drift_kinetic_improved_sugama_pair_matrices(
        jnp.asarray(4.0), jnp.asarray(2.0)
    )
    np.testing.assert_allclose(
        np.asarray([unequal_test[2, 6], unequal_test[6, 2], unequal_test[3, 2]]),
        np.asarray([0.3546153605, -0.7801537514, -0.6369928122]),
        rtol=3.0e-6,
    )
    np.testing.assert_allclose(
        np.asarray([unequal_field[2, 6], unequal_field[6, 2], unequal_field[3, 6]]),
        np.asarray([-1.0030037165, -0.9027034044, 0.7622828484]),
        rtol=3.0e-6,
    )

    heat_modes = np.asarray([6, 3])
    original = load_collision_moment_matrix("sugama")
    improved = load_collision_moment_matrix("improved_sugama")
    coulomb = load_collision_moment_matrix("coulomb")
    original_error = np.linalg.norm(
        (original - coulomb)[np.ix_(heat_modes, heat_modes)]
    )
    improved_error = np.linalg.norm(
        (improved - coulomb)[np.ix_(heat_modes, heat_modes)]
    )
    assert improved_error / original_error < 0.41


def test_drift_kinetic_collision_operators_obey_h_theorem_and_conserve_density() -> (
    None
):
    # Physics-limit benchmark for the promoted single-species drift-kinetic
    # collision operators (Coulomb, Sugama, improved Sugama) in the
    # Hermite-Laguerre moment basis. Each operator C acts as dG/dt = C @ G on
    # the eight lowest moments, and must satisfy the collision-operator
    # invariants regardless of the closure it approximates:
    #
    #   (i)  H-theorem / entropy production: the symmetrized moment matrix is
    #        negative semi-definite, so the quadratic free-energy rate
    #        <G, C G> <= 0 for every perturbation (collisions dissipate, never
    #        amplify, free energy).
    #   (ii) Density is an exact collisional invariant: the density moment is
    #        neither produced (row 0 = 0) nor acted upon (column 0 = 0), i.e.
    #        a Maxwellian density perturbation sits in the operator's null
    #        space.
    #   (iii) The non-conserved moments are genuinely damped (a strictly
    #        negative part of the spectrum), so the operator is not trivially
    #        zero.
    for name in ("coulomb", "sugama", "improved_sugama"):
        matrix = np.asarray(load_collision_moment_matrix(name), dtype=float)
        assert matrix.shape == (8, 8), name
        symmetric = 0.5 * (matrix + matrix.T)
        eigenvalues = np.linalg.eigvalsh(symmetric)
        # (i) H-theorem: no growing free-energy direction.
        assert float(eigenvalues.max()) < 1.0e-10, name
        # (iii) real dissipation of the damped moments.
        assert float(eigenvalues.min()) < -0.1, name
        # (ii) density (moment 0) is an exact two-sided collisional invariant.
        np.testing.assert_allclose(matrix[0, :], 0.0, atol=1.0e-12)
        np.testing.assert_allclose(matrix[:, 0], 0.0, atol=1.0e-12)


def test_improved_sugama_multispecies_matrix_conserves_and_differentiates() -> None:
    # Run the differentiability check in the ambient precision.  The central
    # finite difference below is a float-precision-limited reference: with
    # float32 inputs, catastrophic cancellation in ``f(t+h) - f(t-h)`` floors
    # its accuracy near a few 1e-3 regardless of ``h``, which cannot certify
    # the (exact) JVP once x64 makes the AD tangent itself exact.  Under x64 we
    # therefore promote the inputs to float64 and shrink the step so the FD
    # reference is genuinely accurate; under float32 we keep the historical
    # step/tolerance that already balanced truncation against rounding noise.
    x64_enabled = bool(jax.config.jax_enable_x64)
    real_dtype = jnp.float64 if x64_enabled else jnp.float32
    complex_dtype = jnp.complex128 if x64_enabled else jnp.complex64
    density = jnp.asarray([1.3, 0.7], dtype=real_dtype)
    mass = jnp.asarray([2.0, 1.0], dtype=real_dtype)
    temperature = jnp.asarray([1.2, 0.8], dtype=real_dtype)
    matrix = jax.jit(assemble_drift_kinetic_improved_sugama_matrix)(
        density, mass, temperature
    )
    state = (jnp.arange(16, dtype=real_dtype).reshape(2, 2, 4, 1, 1, 1) + 0.13j).astype(
        complex_dtype
    )
    contribution = apply_multispecies_collision_moment_matrix(state, matrix)
    rates = multispecies_collision_invariant_rates(
        contribution, density=density, mass=mass, temperature=temperature
    )
    atol = by_precision(2.0e-6, 1.0e-5)  # float32 on an A100: 2.7e-6
    np.testing.assert_allclose(rates.particle_density, 0.0, atol=atol)
    np.testing.assert_allclose(rates.total_parallel_momentum, 0.0, atol=atol)
    np.testing.assert_allclose(rates.total_thermal_energy, 0.0, atol=8.0e-6)
    assert (
        float(
            collision_quadratic_rate(
                state,
                contribution,
                weights=(density * temperature)[:, None, None, None, None, None],
            )
        )
        < 0.0
    )

    direction = jnp.asarray([0.15, -0.08], dtype=real_dtype)

    def response(values):
        operator = assemble_drift_kinetic_improved_sugama_matrix(density, mass, values)
        return apply_multispecies_collision_moment_matrix(state, operator)

    tangent = jax.jvp(response, (temperature,), (direction,))[1]
    # x64 (the authoritative CI precision) certifies the JVP tightly; the
    # float32 local path is FD-rounding limited to a ~3e-3 plateau here, so its
    # tolerance reflects that floor rather than sitting on the failure edge.
    fd_step = 2.0e-5 if x64_enabled else 1.0e-3
    fd_rtol = 5.0e-4 if x64_enabled else 5.0e-3
    fd_atol = 5.0e-6 if x64_enabled else 5.0e-3
    step = jnp.asarray(fd_step, dtype=real_dtype)
    finite_difference = (
        response(temperature + step * direction)
        - response(temperature - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=fd_rtol, atol=fd_atol)

    equal_temperature = jnp.ones_like(temperature)
    equal_matrix = assemble_drift_kinetic_improved_sugama_matrix(
        density, mass, equal_temperature
    )
    generator = jnp.transpose(equal_matrix, (0, 2, 1, 3)).reshape(16, 16)
    free_energy_weight = jnp.repeat(density * equal_temperature, 8)
    weighted = free_energy_weight[:, None] * generator
    symmetric = 0.5 * (weighted + weighted.T)
    assert float(jnp.max(jnp.linalg.eigvalsh(symmetric))) < 2.0e-6


def test_multispecies_sugama_pair_operator_conserves_and_differentiates() -> None:
    density = jnp.asarray([1.3, 0.7], dtype=jnp.float32)
    mass = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
    temperature = jnp.asarray([1.2, 0.8], dtype=jnp.float32)
    pair_matrix = jax.jit(assemble_drift_kinetic_sugama_matrix)(
        density, mass, temperature
    )

    state = (
        jnp.arange(2 * 2 * 4, dtype=jnp.float32).reshape(2, 2, 4, 1, 1, 1) + 0.13j
    ).astype(jnp.complex64)
    contribution = jax.jit(apply_multispecies_collision_moment_matrix)(
        state, pair_matrix
    )
    rates = multispecies_collision_invariant_rates(
        contribution, density=density, mass=mass, temperature=temperature
    )
    np.testing.assert_allclose(rates.particle_density, 0.0, atol=2.0e-6)
    np.testing.assert_allclose(rates.total_parallel_momentum, 0.0, atol=3.0e-6)
    # Energy conservation is exact mathematics, and the operator satisfies it:
    # assembling and applying this same matrix in float64 leaves a residual of
    # 3.6e-15. What survives in float32 is the cancellation floor of the invariant
    # sum, which is a property of the arithmetic and not of the physics. The energy
    # rate sums n_s T_s <thermal energy> over species and moments with terms of
    # total magnitude 119.5, so that floor is
    #     sum|terms| * eps_float32 = 119.5 * 1.19e-7 = 1.4e-5,
    # doubled here because each term is itself an eight-term matvec that carries its
    # own accumulation. The previous 7.0e-6 sat *below* the floor and passed only
    # because the CPU reduction order happened to cancel favourably; the identical
    # operator lands at 7.6e-6 on an RTX A4000.
    np.testing.assert_allclose(rates.total_thermal_energy, 0.0, atol=3.0e-5)
    free_energy_rate = collision_quadratic_rate(
        state,
        contribution,
        weights=(density * temperature)[:, None, None, None, None, None],
    )
    assert float(free_energy_rate) < 0.0

    ratios = jnp.asarray([4.0, 2.0], dtype=jnp.float32)
    direction = jnp.asarray([0.3, -0.2], dtype=jnp.float32)

    def pair_function(values):
        return jnp.stack(drift_kinetic_sugama_pair_matrices(values[0], values[1]))

    tangent = jax.jvp(pair_function, (ratios,), (direction,))[1]
    step = jnp.asarray(1.0e-3, dtype=jnp.float32)
    finite_difference = (
        pair_function(ratios + step * direction)
        - pair_function(ratios - step * direction)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=8.0e-4, atol=8.0e-4)

    with pytest.raises(ValueError, match="must be scalars"):
        drift_kinetic_sugama_pair_matrices(jnp.ones(2), jnp.asarray(1.0))
    with pytest.raises(ValueError, match="mass_ratio must be positive"):
        drift_kinetic_sugama_pair_matrices(jnp.asarray(0.0), jnp.asarray(1.0))
    with pytest.raises(ValueError, match="target/source species"):
        apply_multispecies_collision_moment_matrix(state, jnp.zeros((2, 8, 8)))


def test_multispecies_sugama_pair_relaxation_preserves_invariants() -> None:
    density = jnp.asarray([1.3, 0.7], dtype=jnp.float32)
    mass = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
    temperature = jnp.asarray([1.2, 0.8], dtype=jnp.float32)
    matrix = assemble_drift_kinetic_sugama_matrix(density, mass, temperature)
    generator = jnp.transpose(matrix, (0, 2, 1, 3)).reshape(16, 16)
    initial_modes = jnp.asarray(
        [
            [0.0, 0.3, -0.2, 0.15, 0.4, -0.1, 0.2, -0.3],
            [0.0, -0.4, 0.1, -0.2, -0.3, 0.2, -0.1, 0.25],
        ],
        dtype=jnp.float32,
    )

    times = jnp.linspace(0.0, 30.0, 31)
    trajectory_modes = jax.vmap(
        lambda time: jax.scipy.linalg.expm(time * generator) @ initial_modes.reshape(-1)
    )(times).reshape(-1, 2, 8)
    trajectory = jnp.transpose(
        trajectory_modes.reshape(-1, 2, 4, 2, 1, 1, 1), (0, 1, 3, 2, 4, 5, 6)
    )

    invariants = jax.vmap(
        lambda state: multispecies_collision_invariant_rates(
            state, density=density, mass=mass, temperature=temperature
        )
    )(trajectory)
    assert (
        float(
            jnp.max(
                jnp.abs(invariants.particle_density - invariants.particle_density[0])
            )
        )
        < 1.0e-6
    )
    assert (
        float(
            jnp.max(
                jnp.abs(
                    invariants.total_parallel_momentum
                    - invariants.total_parallel_momentum[0]
                )
            )
        )
        < 5.0e-6
    )
    assert (
        float(
            jnp.max(
                jnp.abs(
                    invariants.total_thermal_energy - invariants.total_thermal_energy[0]
                )
            )
        )
        < 8.0e-6
    )

    collision_rhs = jax.vmap(
        lambda state: apply_multispecies_collision_moment_matrix(state, matrix)
    )(trajectory)
    residual_norm = jnp.linalg.norm(collision_rhs.reshape(times.size, -1), axis=1)
    # Monotone decay is required until the float32 matrix-exponential floor.
    assert bool(jnp.all(jnp.diff(residual_norm[:11]) < 0.0))
    assert float(residual_norm[-1] / residual_norm[0]) < 1.0e-5

    with pytest.raises(ValueError, match="equal length"):
        assemble_drift_kinetic_sugama_matrix(jnp.ones(2), jnp.ones(3), jnp.ones(2))
    with pytest.raises(ValueError, match="temperature must"):
        assemble_drift_kinetic_sugama_matrix(jnp.ones(2), jnp.ones(2), jnp.ones(3))
    with pytest.raises(ValueError, match="density must be positive"):
        assemble_drift_kinetic_sugama_matrix(
            jnp.asarray([1.0, 0.0]), jnp.ones(2), jnp.ones(2)
        )


def test_multispecies_sugama_operator_runs_through_linear_rhs() -> None:
    density = jnp.asarray([1.3, 0.7], dtype=jnp.float32)
    mass = jnp.asarray([2.0, 1.0], dtype=jnp.float32)
    temperature = jnp.asarray([1.2, 0.8], dtype=jnp.float32)
    params = LinearParams(
        charge_sign=jnp.asarray([1.0, -1.0]),
        density=density,
        mass=mass,
        temp=temperature,
        vth=jnp.ones(2),
        rho=jnp.asarray([1.0, 0.5]),
        tz=jnp.asarray([1.0, -1.0]),
    )
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    geometry = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    state = (
        1.0e-3
        * jnp.arange(2 * 2 * 4 * 2 * 2 * 4, dtype=jnp.float32).reshape(2, 2, 4, 2, 2, 4)
    ).astype(jnp.complex64)
    cache = build_linear_cache(grid, geometry, params, Nl=2, Nm=4)
    operator = DriftKineticMomentCollisionOperator.from_species(
        density, mass, temperature
    )
    terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=1.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    contribution, _ = linear_rhs_cached(
        state,
        cache,
        params,
        terms=terms,
        collision_operator=operator,
    )
    rates = multispecies_collision_invariant_rates(
        contribution, density=density, mass=mass, temperature=temperature
    )
    assert float(jnp.linalg.norm(contribution)) > 1.0
    np.testing.assert_allclose(rates.particle_density, 0.0, atol=2.0e-6)
    np.testing.assert_allclose(rates.total_parallel_momentum, 0.0, atol=4.0e-6)
    np.testing.assert_allclose(rates.total_thermal_energy, 0.0, atol=1.0e-5)


def test_drift_kinetic_collision_model_is_blocked_for_short_wave_itg() -> None:
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=8, Nz=16, Lx=10.0, Ly=20.0))
    geometry = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams(fprim=2.2, tprim=6.9, damp_ends_rate=0.0)
    random = np.random.default_rng(7)
    # Draw the noise on the two-sided axis and keep the rows this grid stores.
    # The fits below read ky rows 2 and 3 over a window in which the growth
    # rate still depends on where the mode started, so the seed has to land on
    # the same rows whichever layout the grid uses.
    shape = (2, 4, int(grid.ny_full), 2, 16)
    state = jnp.asarray(
        1.0e-5 * (random.standard_normal(shape) + 1j * random.standard_normal(shape)),
        dtype=jnp.complex64,
    )[..., : int(grid.ky.size), :, :]
    operator = DriftKineticMomentCollisionOperator.from_improved_species(
        jnp.ones(1), jnp.ones(1), jnp.ones(1)
    )
    term_values = dict(
        streaming=1.0,
        mirror=1.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    growth = {}
    for collision_frequency in (0.0, 3.0):
        _, phi = integrate_linear(
            state,
            grid,
            geometry,
            params,
            dt=0.01,
            steps=1000,
            method="rk4",
            terms=LinearTerms(
                collisions=collision_frequency,
                **term_values,
            ),
            sample_stride=10,
            collision_operator=None if collision_frequency == 0.0 else operator,
        )
        times = 0.1 * (np.arange(phi.shape[0]) + 1.0)
        growth[collision_frequency] = {
            index: fit_growth_rate(
                times, np.asarray(phi[:, index, 0, 8]), tmin=5.0, tmax=10.0
            )[0]
            for index in (2, 3)
        }

    assert growth[3.0][2] < growth[0.0][2] - 0.3
    assert growth[3.0][3] > growth[0.0][3] + 0.5


def test_gamma0_basic_properties() -> None:
    """Gamma0 should be 1 at b=0 and decrease with b."""
    b = jnp.array([0.0, 1.0, 4.0])

    values = gamma0(b)

    assert jnp.isclose(values[0], 1.0)
    assert values[1] < values[0]
    assert values[2] < values[1]


def test_gamma0_small_b_series() -> None:
    """Small-b series should be accurate to O(b^2)."""
    b = jnp.array(1.0e-3)

    value = gamma0(b)
    approx = 1.0 - b + 0.75 * b * b

    assert jnp.isclose(value, approx, rtol=1e-6, atol=1e-12)


def test_jl_shape_and_j0() -> None:
    """J_l should return the correct array shape and J0 factor."""
    b = jnp.array([0.0, 0.5])

    values = J_l_all(b, l_max=3)

    assert values.shape == (4, 2)
    assert jnp.allclose(values[0], jnp.exp(-0.5 * b))


def test_jl_zero_b_is_one() -> None:
    """At b=0 only the l=0 coefficient is nonzero."""
    b = jnp.array(0.0)

    values = J_l_all(b, l_max=4)

    assert jnp.isclose(values[0], 1.0)
    assert jnp.allclose(values[1:], 0.0)


def test_jl_large_b_decay() -> None:
    """Large b should suppress J0 through the exponential factor."""
    j0 = J_l_all(jnp.array(10.0), l_max=0)[0]

    assert j0 < 1.0e-2


def test_jl_large_b_stays_finite() -> None:
    """Large-b ETG coefficients should underflow cleanly."""
    b = jnp.array([100.0, 500.0, 2000.0], dtype=jnp.float32)

    values = J_l_all(b, l_max=23)

    assert jnp.all(jnp.isfinite(values))


def test_jl_first_order_coeff() -> None:
    """J1 should match the analytic (-b/2) * exp(-b/2) coefficient."""
    b = jnp.array(0.6)

    values = J_l_all(b, l_max=1)
    expected = -0.5 * b * jnp.exp(-0.5 * b)

    assert jnp.isclose(values[1], expected)


def test_laguerre_gyroaverage_neighbors_keep_known_upper_coefficient() -> None:
    """Moment truncation must not zero the analytic gyroaverage coefficient."""

    b = jnp.asarray([0.6, 1.2])
    coefficients = J_l_all(b, l_max=3)
    lower, upper = laguerre_gyroaverage_neighbors(coefficients, b, axis=0)
    reference = J_l_all(b, l_max=4)

    np.testing.assert_allclose(lower[1:], reference[:3], rtol=1.0e-6)
    np.testing.assert_allclose(upper, reference[1:], rtol=1.0e-6)
    np.testing.assert_allclose(lower[0], 0.0, atol=0.0)


def test_jl_invalid_lmax() -> None:
    """Negative l_max should raise a ValueError."""
    with pytest.raises(ValueError):
        J_l_all(jnp.array(0.0), l_max=-1)


def test_hyperdiffusion_damps_high_k() -> None:
    """k_perp hyperdiffusion should damp high-k modes more strongly."""
    grid_cfg = GridConfig(Nx=6, Ny=6, Nz=4, Lx=6.0, Ly=6.0)
    grid = build_spectral_grid(grid_cfg)
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778, B0=1.0)
    params = LinearParams(D_hyper=0.5, p_hyper_kperp=2.0)
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=1)
    state = jnp.ones(
        (1, 1, grid.ky.size, grid.kx.size, grid.z.size),
        dtype=jnp.complex64,
    )
    terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        hypercollisions=0.0,
        hyperdiffusion=1.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
        nonlinear=0.0,
    )

    derivative, _ = assemble_rhs_cached(state, cache, params, terms=terms)
    derivative = derivative[0, 0]
    kperp2 = (
        jnp.asarray(grid.ky)[:, None] ** 2 + jnp.asarray(grid.kx)[None, :] ** 2
    ).astype(float)
    mask = np.asarray(grid.dealias_mask, dtype=bool)
    kperp2_np = np.asarray(kperp2).copy()
    kperp2_np[~mask] = np.nan
    low_idx = np.unravel_index(np.nanargmin(kperp2_np), kperp2_np.shape)
    high_idx = np.unravel_index(np.nanargmax(kperp2_np), kperp2_np.shape)

    low = jnp.abs(derivative[low_idx[0], low_idx[1], 0])
    high = jnp.abs(derivative[high_idx[0], high_idx[1], 0])

    assert high > low


def test_full_operator_scan_relaxed() -> None:
    """Full operator should produce finite scans on a field-aligned grid."""
    grid = GridConfig(
        Nx=1,
        Ny=24,
        Nz=96,
        Lx=62.8,
        Ly=62.8,
        y0=20.0,
        ntheta=32,
        nperiod=2,
    )
    base_cfg, _ = load_runtime_from_toml("examples/01_linear_tokamak/case_full.toml")
    cfg = replace(base_cfg, grid=grid)
    ky_values = np.array([0.2, 0.3, 0.4])

    scan = run_runtime_scan(
        cfg,
        ky_values,
        Nl=4,
        Nm=8,
        steps=200,
        dt=0.002,
        method="imex2",
        solver="time",
        batch_ky=True,
        sample_stride=2,
        auto_window=False,
        tmin=0.1,
        tmax=0.4,
        min_points=10,
        require_positive=False,
    )

    for gamma, omega in zip(scan.gamma, scan.omega, strict=True):
        assert np.isfinite(gamma)
        assert np.isfinite(omega)
        assert abs(gamma) < 50.0
        assert abs(omega) < 100.0


# ---- from test_laguerre_sink_contract.py ----
# Contract: a declared velocity-space regularization must act, or be refused.
#
# ``nu_hyper_l`` and ``nu_hyper_lm`` reach the distribution only through the
# constant-coefficient hypercollision branch -- ``_hypercollision_kz_source``
# carries no Laguerre index at all.  With the shipped runtime defaults
# (``hypercollisions_const = 0``, ``hypercollisions_kz = 1``) a deck that declared


NL = 6
NM = 8
SHAPE = (1, NL, NM, 2, 3, 4)
P_HYPER_L = 6.0
P_HYPER_M = 4.0


def _state() -> jnp.ndarray:
    rng = np.random.default_rng(20260920)
    return jnp.asarray(rng.normal(size=SHAPE) + 1j * rng.normal(size=SHAPE))


def _ell() -> np.ndarray:
    return np.arange(NL, dtype=float).reshape(NL, 1, 1, 1, 1)


def _m() -> np.ndarray:
    return np.arange(NM, dtype=float).reshape(1, NM, 1, 1, 1)


def _common() -> dict:
    ell, m = _ell(), _m()
    return {
        "vth": jnp.asarray([1.0]),
        "nu_hyper": jnp.asarray(0.0),
        "nu_hyper_lm": jnp.asarray(0.0),
        "hyper_ratio": jnp.zeros((NL, NM, 1, 1, 1)),
        "ratio_l": jnp.asarray((ell / NL) ** P_HYPER_L),
        "ratio_m": jnp.asarray((m / NM) ** P_HYPER_M),
        "ratio_lm": jnp.asarray(((2 * ell + m) / (2 * NL + NM)) ** 6.0),
        "mask_const": jnp.asarray((ell + m) > 0),
        "mask_kz": jnp.asarray(m > 2),
        "m_pow": jnp.asarray((m / max(NM - 1, 1)) ** P_HYPER_M),
        "m_norm_kz_factor": jnp.asarray(1.0),
        "kz": jnp.asarray(np.fft.fftfreq(SHAPE[-1]) * 2.0 * np.pi),
        "kpar_scale": jnp.asarray(1.0),
        "weight": jnp.asarray(1.0),
    }


def _contribution(**overrides) -> jnp.ndarray:
    kwargs = dict(_common())
    kwargs.update(overrides)
    return hypercollisions_contribution(_state(), **kwargs)


def test_kz_branch_carries_no_laguerre_index() -> None:
    """The shipped default branch ignores ``nu_hyper_l`` entirely."""

    kz_only = {
        "nu_hyper_m": jnp.asarray(1.0),
        "hypercollisions_const": jnp.asarray(0.0),
        "hypercollisions_kz": jnp.asarray(1.0),
    }
    without = _contribution(nu_hyper_l=jnp.asarray(0.0), **kz_only)
    with_sink = _contribution(nu_hyper_l=jnp.asarray(0.5), **kz_only)
    assert jnp.array_equal(without, with_sink)


def test_declared_laguerre_sink_without_its_branch_is_refused() -> None:
    """A deck may not declare a sink the selected branch cannot apply."""

    for channel in ("nu_hyper_l", "nu_hyper_lm"):
        with pytest.raises(ValueError, match="silently inert"):
            RuntimeCollisionConfig(**{channel: 0.1})


def test_declared_laguerre_sink_with_its_branch_is_accepted() -> None:
    cfg = RuntimeCollisionConfig(
        nu_hyper_l=0.1,
        hypercollisions_const=1.0,
        hypercollisions_kz=1.0,
        nu_hyper_m_const=0.0,
    )
    assert cfg.nu_hyper_l == 0.1
    assert cfg.nu_hyper_m_const == 0.0
    # The shipped default stays a legal, sink-free configuration.
    assert RuntimeCollisionConfig().nu_hyper_l == 0.0


@pytest.mark.parametrize(
    "disabled_section",
    [
        {"physics": RuntimePhysicsConfig(hypercollisions=False)},
        {"terms": RuntimeTermsConfig(hypercollisions=0.0)},
    ],
)
def test_declared_laguerre_sink_disabled_above_its_branch_is_refused(
    disabled_section: dict,
) -> None:
    """Cross-section validation refuses either higher-level off switch."""

    cfg = RuntimeConfig(
        collisions=RuntimeCollisionConfig(
            nu_hyper_l=0.1,
            hypercollisions_const=1.0,
            nu_hyper_m_const=0.0,
        ),
        **disabled_section,
    )
    with pytest.raises(ValueError, match="declared Laguerre hypercollision sink"):
        cfg.validate()


def test_const_branch_hermite_rate_defaults_to_the_shared_one() -> None:
    params = LinearParams()
    assert params.nu_hyper_m_const is None
    assert params.const_branch_nu_hyper_m() == params.nu_hyper_m
    assert replace(params, nu_hyper_m_const=0.0).const_branch_nu_hyper_m() == 0.0


def test_pure_laguerre_sink_is_exactly_the_declared_rate() -> None:
    """With the const-branch Hermite rate zeroed the sink is ``-Nl nu_l r_l G``."""

    sink = _contribution(
        nu_hyper_l=jnp.asarray(0.1),
        nu_hyper_m=jnp.asarray(1.0),
        nu_hyper_m_const=jnp.asarray(0.0),
        hypercollisions_const=jnp.asarray(1.0),
        hypercollisions_kz=jnp.asarray(0.0),
    )
    common = _common()
    expected = (
        -(NL * 0.1 * common["ratio_l"])
        * jnp.where(common["mask_const"], 1.0, 0.0)
        * _state()
    )
    assert jnp.allclose(sink, expected, atol=0.0, rtol=0.0)


def test_omitting_the_const_hermite_rate_reproduces_the_shared_coefficient() -> None:
    """Back-compatibility: ``None`` keeps ``nu_hyper_m`` driving both branches."""

    shared = _contribution(
        nu_hyper_l=jnp.asarray(0.1),
        nu_hyper_m=jnp.asarray(1.0),
        hypercollisions_const=jnp.asarray(1.0),
        hypercollisions_kz=jnp.asarray(1.0),
    )
    explicit = _contribution(
        nu_hyper_l=jnp.asarray(0.1),
        nu_hyper_m=jnp.asarray(1.0),
        nu_hyper_m_const=jnp.asarray(1.0),
        hypercollisions_const=jnp.asarray(1.0),
        hypercollisions_kz=jnp.asarray(1.0),
    )
    assert jnp.allclose(shared, explicit, atol=0.0, rtol=0.0)


def test_sink_damps_the_laguerre_cutoff_hardest() -> None:
    """``r_l = (l/Nl)^p`` makes the rate monotone in ``l`` and zero at ``l=0``."""

    sink = np.asarray(
        _contribution(
            nu_hyper_l=jnp.asarray(0.5),
            nu_hyper_m=jnp.asarray(1.0),
            nu_hyper_m_const=jnp.asarray(0.0),
            hypercollisions_const=jnp.asarray(1.0),
            hypercollisions_kz=jnp.asarray(0.0),
        )
    )
    state = np.asarray(_state())
    rate = np.abs(sink / state).reshape(NL, -1).max(axis=1)
    assert rate[0] == 0.0
    assert np.all(np.diff(rate) > 0.0)
    assert rate[-1] == pytest.approx(NL * 0.5 * ((NL - 1) / NL) ** P_HYPER_L)


def test_linear_params_roundtrips_the_new_rate_through_the_pytree() -> None:
    import jax

    params = replace(LinearParams(), nu_hyper_m_const=0.0)
    leaves, treedef = jax.tree_util.tree_flatten(params)
    assert jax.tree_util.tree_unflatten(treedef, leaves) == params


# ---- from test_linear_collisions_coverage.py ----
# Validation-branch and pytree coverage for linear collision kernels.
#
# These tests exercise the provenance checks, operator-variant guards, and
# edge-case validation in :mod:`gkx.operators.linear.collisions` that the
# main kernel regression suite does not reach. Every check pins the exact
# contract (checksum/shape provenance, moment-axis shapes, species axes, grid


def test_sugama_pair_matrices_reject_nonpositive_temperature_ratio() -> None:
    """A positive mass ratio still requires a positive temperature ratio."""

    # A valid pair returns finite, correctly shaped (8, 8) test/field blocks.
    test_matrix, field_matrix = drift_kinetic_sugama_pair_matrices(
        jnp.asarray(1.0), jnp.asarray(1.0)
    )
    assert test_matrix.shape == (8, 8)
    assert field_matrix.shape == (8, 8)
    assert bool(jnp.all(jnp.isfinite(test_matrix)))

    with pytest.raises(ValueError, match="temperature_ratio must be positive"):
        drift_kinetic_sugama_pair_matrices(jnp.asarray(1.0), jnp.asarray(0.0))
    with pytest.raises(ValueError, match="temperature_ratio must be positive"):
        drift_kinetic_sugama_pair_matrices(jnp.asarray(2.0), jnp.asarray(-0.5))


def test_interpolate_collision_diagonal_table_validates_grid_and_table() -> None:
    """The diagonal interpolator guards grid rank, table rank, and monotonicity."""

    target = jnp.asarray(0.5)
    with pytest.raises(ValueError, match="at least two points"):
        interpolate_collision_diagonal_table(
            jnp.asarray([0.0]), jnp.ones((1, 3)), target
        )
    with pytest.raises(ValueError, match="one vector or two matrix axes"):
        interpolate_collision_diagonal_table(
            jnp.asarray([0.0, 1.0]), jnp.ones(4), target
        )
    with pytest.raises(ValueError, match="axis must match the grid"):
        interpolate_collision_diagonal_table(
            jnp.asarray([0.0, 1.0]), jnp.ones((3, 4)), target
        )
    with pytest.raises(ValueError, match="matrices must be square"):
        interpolate_collision_diagonal_table(
            jnp.asarray([0.0, 1.0]), jnp.ones((2, 3, 4)), target
        )
    with pytest.raises(ValueError, match="finite and strictly increasing"):
        interpolate_collision_diagonal_table(
            jnp.asarray([1.0, 0.0]), jnp.ones((2, 3)), target
        )


def test_dense_collision_apply_requires_five_or_six_dimensions() -> None:
    """Both dense apply kernels reject states outside the (5, 6)-rank contract."""

    rank_four_state = jnp.ones((2, 4, 1, 1))
    with pytest.raises(ValueError, match="five or six dimensions"):
        apply_collision_moment_matrix(rank_four_state, jnp.eye(4), nu=jnp.asarray(1.0))
    with pytest.raises(ValueError, match="five or six dimensions"):
        apply_multispecies_collision_moment_matrix(
            rank_four_state, jnp.zeros((2, 2, 4, 4))
        )


# ---- from test_nonlinear_operator_packages.py ----


def test_operator_package_preserves_public_linear_export_identity() -> None:
    assert operators.hermite_streaming is linear_operators.hermite_streaming


def test_nonlinear_operator_package_reexports_rhs_implementation() -> None:
    assert nonlinear_operators.RhsCallable is operator_rhs.RhsCallable
    assert (
        nonlinear_operators.linear_rhs_jit_for_terms_impl
        is operator_rhs.linear_rhs_jit_for_terms_impl
        is linear_rhs_jit_for_terms
    )
    assert (
        nonlinear_operators.nonlinear_rhs_cached_impl
        is operator_rhs.nonlinear_rhs_cached_impl
    )
    assert (
        nonlinear_operators.nonlinear_em_term_cached_impl
        is operator_rhs.nonlinear_em_term_cached_impl
    )


def test_nonlinear_operator_package_reexports_diagnostic_implementation() -> None:
    assert nonlinear_operators.NonlinearDiagnosticKernels is (
        operator_diagnostics.NonlinearDiagnosticKernels
    )
    assert (
        nonlinear_operators.compute_nonlinear_diagnostic_tuple
        is operator_diagnostics.compute_nonlinear_diagnostic_tuple
    )
    assert (
        nonlinear_operators.make_nonlinear_diagnostic_tuple_fn
        is operator_diagnostics.make_nonlinear_diagnostic_tuple_fn
    )


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
@pytest.mark.parametrize("nl", [1, 2, 4])
@pytest.mark.parametrize("b", [0.0, 0.27053411424286467, 1.2, 14.856649669530817])
@pytest.mark.parametrize("channel", [0, 1, 2])  # ES, Apar, Bpar
def test_energy_flux_matches_velocity_integral(dtype, nl, b, channel):
    """#325/#326: raw energy flux equals an independent velocity quadrature.

    Mandell et al., JPP 84 (2018) 905840108, App. H. The Bpar drift kernel is
    ``x 2J1(A)/A`` with ``A=sqrt(2 b x)``; ES/Apar use ``J0(A)``.
    """
    from gkx.operators.moments import _heat_flux_channel_contrib_species

    s, ws = roots_hermite(32)
    x, wx = roots_laguerre(96)
    ws /= np.sqrt(np.pi)
    arg = np.sqrt(2 * b * x)
    kernel = j0(arg) if channel < 2 else (x if b == 0 else x * 2 * j1(arg) / arg)
    lag = (-1) ** (nl - 1) * eval_laguerre(nl - 1, x)
    h2 = (4 * s**2 - 2) / np.sqrt(8)
    h3 = (8 * s**3 - 12 * s) / np.sqrt(48)
    if channel == 1:  # v_par weighted Apar flux of m=1/m=3 moments
        dist = (
            np.sqrt(2)
            * s[:, None]
            * (np.sqrt(2) * s[:, None] * lag + 0.3 * h3[:, None])
        )
    else:
        dist = lag[None, :] + 0.3 * h2[:, None]
    expected = 0.6 * float(ws @ (dist * (s[:, None] ** 2 + x) * kernel) @ wx)
    expected *= -1 if channel == 1 else 1
    with jax.enable_x64(dtype == jnp.float64):
        cdtype = jnp.complex64 if dtype == jnp.float32 else jnp.complex128
        b_arr = jnp.full((1, 1, 1, 1), b, dtype=dtype)
        jl = jnp.moveaxis(J_l_all(b_arr, nl - 1), 0, 1)
        lower = jnp.concatenate([jnp.zeros_like(jl[:, :1]), jl[:, :-1]], axis=1)
        cache = SimpleNamespace(Jl=jl, JlB=jl + lower, b=b_arr)
        ones = jnp.ones(1, dtype=dtype)
        grid = SimpleNamespace(ky=0.3 * ones, kx=0 * ones, z=0 * ones)
        params = SimpleNamespace(density=ones, temp=ones, vth=ones, tz=ones)
        p0, p2 = (1, 3) if channel == 1 else (0, 2)
        G = jnp.zeros((1, nl, 4, 1, 1, 1), cdtype).at[:, nl - 1, p0].set(1j)
        G = G.at[:, 0, p2].add(0.3j)
        fields = [jnp.zeros((1, 1, 1), cdtype)] * 3
        fields[channel] = jnp.ones((1, 1, 1), cdtype)
        flux = _heat_flux_channel_contrib_species(
            G, *fields, cache, grid, params, ones, use_dealias=False, flux_scale=1.0
        )[channel].sum()
    tol = 3e-6 if dtype == jnp.float32 else 2e-13
    np.testing.assert_allclose(np.asarray(flux), expected, atol=tol, rtol=tol)


@pytest.mark.parametrize("ny, rows, nz", [(8, 8, 6), (8, 5, 6), (7, 4, 4), (6, 4, 5)])
def test_nyquist_derivative_touches_only_the_self_conjugate_rows(ny, rows, nz):
    """The two-row fix equals the whole-array formula it replaced."""

    from gkx.operators.linear.streaming import _real_fft_nyquist_derivative

    rng = np.random.default_rng(1)
    shape = (2, 3, rows, 5, nz)
    out = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    row = jnp.arange(rows)
    self_row = (row == 0) | ((ny % 2 == 0) & (row == ny // 2))
    alt = jnp.asarray((-1.0) ** np.arange(nz))
    comp = jnp.mean(out * alt, axis=-1, keepdims=True) * alt
    expected = out - self_row.reshape(1, 1, -1, 1, 1) * comp if nz % 2 == 0 else out
    got = _real_fft_nyquist_derivative(out, ny)
    np.testing.assert_array_equal(got, expected)


# --- nodal magnetic-moment grid (LinearParams.mu_vperp_max) against the Laguerre path ---
_MU_NEEDS_X64 = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=true"
)

_MU_NZ = 16


def _mu_setup(epsilon: float, rho: float, nmu: int, nm: int, vperp_max: float | None):
    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=4, Nz=_MU_NZ, Lx=62.8, Ly=62.8, boundary="periodic")
    )
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=epsilon, R0=2.77778)
    params = LinearParams(
        rho=rho,
        kpar_scale=float(geom.gradpar()),
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
        p_hyper_m=6.0,
        mu_vperp_max=vperp_max,
    )
    return build_linear_cache(grid, geom, params, nmu, nm), params


def _mu_random_state(nmu: int, nm: int) -> jnp.ndarray:
    rng = np.random.default_rng(0)
    shape = (nmu, nm, 3, 1, _MU_NZ)
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


@_MU_NEEDS_X64
def test_mu_grid_rule_is_exact_for_polynomials_and_laguerre_modes_are_orthonormal():
    """Degree ``2 n - 1`` exactness against ``e^{-x}`` and orthonormal Laguerre mode seeds."""

    from scipy.special import gamma, gammainc

    n = 6
    for vperp_max, cutoff in ((4.0, 8.0), (np.inf, np.inf)):
        x, scaled = mu_grid_nodes(n, vperp_max)
        weights = scaled * np.exp(-x)
        for k in range(2 * n):
            exact = gamma(k + 1.0) * (
                gammainc(k + 1.0, cutoff) if np.isfinite(cutoff) else 1.0
            )
            assert np.isclose((weights * x**k).sum(), exact, rtol=1e-11)
        # sum_j mode_l mode_l' = delta_ll' at B = B0; Laguerre polynomials are only
        # orthogonal on [0, 8] up to the cutoff tail, so the truncated rule is checked for l <= 1
        modes = mu_grid_laguerre_modes(x, scaled, np.ones(1), 4)[:, :, 0]
        count = 4 if np.isinf(vperp_max) else 2
        gram = modes[:count] @ modes[:count].T
        assert np.abs(gram - np.eye(count)).max() < (1e-11 if count == 4 else 0.03)


@_MU_NEEDS_X64
def test_gauss_laguerre_nodes_reduce_to_the_laguerre_operator_at_zero_kperp():
    """Without ``B`` variation and gyroaveraging the two representations are one.

    At ``epsilon = 0`` and ``k_perp rho -> 0`` the Gauss-Laguerre node amplitudes
    are an orthogonal image of the Laguerre moments, ``O[j, l] = sqrt(w_j) (-1)^l
    L_l(x_j)``, so the whole right-hand side (streaming, drifts, drives, field
    solve, hypercollisions) must agree to round-off.
    """

    nmu, nm = 6, 6
    lag_cache, lag_params = _mu_setup(0.0, 1e-6, nmu, nm, None)
    mu_cache, mu_params = _mu_setup(0.0, 1e-6, nmu, nm, np.inf)
    x, scaled = mu_grid_nodes(nmu, np.inf)
    laguerre = laguerre_scaled_functions(x, nmu)[:nmu] * np.exp(x / 2)[None]
    orth = np.sqrt(scaled * np.exp(-x))[:, None] * (
        (-1.0) ** np.arange(nmu)[None] * laguerre.T
    )
    g_lag = _mu_random_state(nmu, nm)
    g_mu = jnp.einsum("jl,l...->j...", jnp.asarray(orth), g_lag)
    d_lag, phi_lag = linear_rhs_cached(g_lag, lag_cache, lag_params)
    d_mu, phi_mu = linear_rhs_cached(g_mu, mu_cache, mu_params)
    back = jnp.einsum("jl,j...->l...", jnp.asarray(orth), d_mu)
    assert jnp.linalg.norm(back - d_lag) < 1e-10 * jnp.linalg.norm(d_lag)
    assert jnp.linalg.norm(phi_mu - phi_lag) < 1e-10 * jnp.linalg.norm(phi_lag)


@_MU_NEEDS_X64
def test_weak_mirror_conserves_density_per_node():
    """Streaming plus mirror conserve ``int dz S_j G_{j,0}`` and the energy at every node.

    ``S_j = exp(-mu_j B / 2)`` is the half Maxwellian and the stored amplitude is
    scaled by ``a_j = sqrt(B w_j e^{mu_j})``; the field coupling is switched off
    (``tz = 0``) so that only the kinetic operator remains.
    """

    nmu, nm, vperp_max = 5, 6, 4.0
    cache, params = _mu_setup(0.3, 0.5, nmu, nm, vperp_max)
    params = replace(params, tz=0.0)
    terms = LinearTerms(
        mirror=1.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
    )
    nodes, scaled = mu_grid_nodes(nmu, vperp_max)
    bmag = np.asarray(cache.bmag)
    energy = nodes[:, None] * bmag[None]
    amplitude = np.sqrt(bmag[None] * scaled[:, None])
    s_over_a = np.exp(-0.5 * energy) / amplitude  # S_j / a_j, shape (nmu, Nz)
    z = np.linspace(-np.pi, np.pi, _MU_NZ, endpoint=False)
    smooth = (
        np.exp(1j * z)[None, None, None, None]
        * np.arange(1, nm + 1)[None, :, None, None, None]
    )
    physical = jnp.asarray(np.broadcast_to(smooth, (nmu, nm, 3, 1, _MU_NZ)))
    state = physical * jnp.asarray(amplitude)[:, None, None, None, :]
    rate, _ = linear_rhs_cached(state, cache, params, terms=terms)
    density_rate = np.sum(np.asarray(rate[:, 0]) * s_over_a[:, None, None], axis=-1)
    scale = np.sum(np.abs(np.asarray(rate[:, 0])) * s_over_a[:, None, None], axis=-1)
    assert np.max(np.abs(density_rate)) < 1e-9 * np.max(scale)
    # energy v^2/2 + mu B is conserved at fixed mu: int dz S_j [(1/2 + x_j) G_0 + G_2 / sqrt 2]
    weight = s_over_a[:, None, None]
    parts = (0.5 + energy)[:, None, None] * np.asarray(rate[:, 0]) + np.asarray(
        rate[:, 2]
    ) / np.sqrt(2.0)
    assert np.max(np.abs(np.sum(parts * weight, axis=-1))) < 1e-9 * np.max(
        np.sum(np.abs(parts) * weight, axis=-1)
    )


@_MU_NEEDS_X64
def test_ion_acoustic_landau_damping_on_the_mu_grid():
    """The k_perp -> 0 slab root ``1 + T_i/T_e + zeta Z(zeta) = 0`` is recovered.

    The perpendicular grid cannot change a parallel Landau root, so three nodes
    must reproduce the damping rate and frequency of the dispersion relation
    (within the Hermite truncation error of 64 moments).
    """

    from support.reference_physics import exact_root, fit_standing_wave

    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=2, Nz=32, Lx=1.0e4, Ly=1.0e4, boundary="periodic")
    )
    geom = SAlphaGeometry(q=1.0, s_hat=0.0, epsilon=0.0, R0=1.0)
    nmu, nm = 3, 64
    params = LinearParams(
        kpar_scale=1.0,
        rho=1e-3,
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
        p_hyper_m=6.0,
        mu_vperp_max=4.0,
    )
    terms = LinearTerms(
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        end_damping=0.0,
    )
    cache = build_linear_cache(grid, geom, params, nmu, nm)
    rhs = jax.jit(
        lambda s: linear_rhs_cached(s, cache, params, terms=terms, use_jit=False)[0]
    )
    nodes, scaled = mu_grid_nodes(nmu, 4.0)
    sqrt_w = np.sqrt(
        scaled * np.exp(-nodes)
    )  # density weights of the scaled amplitudes
    z = np.asarray(grid.z)
    state = (
        jnp.zeros((1, nmu, nm, grid.ky.size, 1, z.size), dtype=jnp.complex128)
        .at[0, :, 0, 1, 0, :]
        .set(jnp.asarray(sqrt_w[:, None] * np.exp(1j * z)[None]))
    )
    dt, steps = 0.01, 900
    signal = np.empty(steps + 1)
    for i in range(steps + 1):
        density = np.asarray(state)[0, :, 0, 1, 0, :] * sqrt_w[:, None]
        signal[i] = np.real(np.sum(density * np.exp(-1j * z)[None]) / z.size)
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(state + dt * k3))
    root = exact_root(1.0, complex(1.4, -0.6))
    gamma, omega = fit_standing_wave(
        np.arange(steps + 1) * dt, signal, (2.0, 9.0), (1.0, root.imag, root.real, 0.0)
    )
    assert abs(gamma - root.imag) < 0.01 * abs(root.imag)
    assert abs(omega - root.real) < 0.01 * root.real


@_MU_NEEDS_X64
def test_mu_grid_refuses_the_dissipation_it_does_not_implement():
    grid = build_spectral_grid(GridConfig(Nx=1, Ny=2, Nz=8, boundary="periodic"))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    for field, value in (
        ("nu", 0.01),
        ("nu_hyper_l", 1.0),
        ("hypercollisions_const", 1.0),
    ):
        kwargs = {"hypercollisions_const": 0.0, "mu_vperp_max": 4.0, field: value}
        with pytest.raises(NotImplementedError, match="nodal mu grid"):
            build_linear_cache(grid, geom, LinearParams(**kwargs), 4, 4)


@pytest.mark.slow
@_MU_NEEDS_X64
def test_mu_grid_growth_rate_matches_converged_laguerre_on_cyclone():
    """Cyclone ITG, ky = 0.3: eight nodes land on the Laguerre ``Nl = 16`` rate.

    The shipped tutorial deck on one period at ``Nz = 32, Nm = 8`` (both discretizations see the same line; a coarse ``Nz`` moves the two
    discretizations of the mirror term apart by several percent, so it is not used).
    """

    import gkx
    from pathlib import Path

    deck = Path(__file__).parents[3] / "examples/01_linear_tokamak/case.toml"
    case = gkx.load(deck)
    case = replace(case, grid=replace(case.grid, Nz=32, ntheta=32, nperiod=1))
    nodal = replace(case, run=replace(case.run, mu_vperp_max=4.0))
    laguerre = gkx.solve(case, ky_target=0.3, Nl=16, Nm=8, solver="krylov")
    mu = gkx.solve(nodal, ky_target=0.3, Nl=8, Nm=8, solver="krylov")
    assert abs(mu.gamma - laguerre.gamma) < 0.03 * laguerre.gamma
    assert abs(mu.omega - laguerre.omega) < 0.03 * laguerre.omega


@_MU_NEEDS_X64
@pytest.mark.parametrize("vperp_max", [None, 4.0])
@pytest.mark.parametrize("mode", ["es", "apar", "bpar"])
def test_collisionless_free_energy_is_conserved_without_drive(mode, vperp_max):
    """``W = <G,G>/2 + int (q |phi|^2 - kappa |A|^2) / 2B`` is exactly conserved.

    With ``B_par`` the field energy is ``q |phi|^2 + 2 q_b Re(phi* b) - kappa_B |b|^2``,
    ``q_b = -Gamma_01`` and ``kappa_B = B^2 / beta' + Gamma_11``: the coupled solve is the
    symmetric system ``q phi + q_b b = n``, ``q_b phi - kappa_B b = P``.

    Collisionless, undriven, truncation closure, ``eps = 0.18``. ``<.,.>`` is the
    ``dz / B`` inner product on the stored state; the form is evaluated on band-limited
    ``z`` modes, where the spectral derivative obeys the product rule against ``1/B``.
    ``kappa = (k_perp^2 B^2 / beta + c_g Gamma_0) / s`` is the Ampere response.
    """

    from gkx.terms.fields import _solve_fields_impl

    nl, nm, nz, kmax, beta = 4, 4, 32, 3, 0.02
    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=8, Nz=nz, Lx=62.8, Ly=20.9, boundary="periodic")
    )
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    em = mode == "apar"
    bp = mode == "bpar"
    # ``collision_operator = "none"`` with nu > 0 and the collision term on:
    # it zeroes the rates, so the run is collisionless.
    params = params_for_collision_operator(
        LinearParams(
            rho=1.0,
            kpar_scale=float(geom.gradpar()),
            nu=0.3,
            hypercollisions_const=0.0,
            hypercollisions_kz=0.0,
            damp_ends_rate=0.0,
            beta=beta if (em or bp) else 0.0,
            fapar=1.0 if em else 0.0,
            mu_vperp_max=vperp_max,
        ),
        "none",
    )
    terms = LinearTerms(
        diamagnetic=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=1.0 if em else 0.0,
        bpar=1.0 if bp else 0.0,
    )
    cache = build_linear_cache(grid, geom, params, nl, nm)
    ny, iy, n = cache.ky.shape[0], 1, nl * nm * nz

    def embed(v):
        state = jnp.zeros((1, nl, nm, ny, 1, nz), dtype=jnp.complex128)
        return state.at[0, :, :, iy, 0, :].set(v.reshape(nl, nm, nz))

    def fields(v):
        return _solve_fields_impl(
            embed(v),
            cache,
            params,
            charge=jnp.ones(1),
            density=jnp.ones(1),
            temp=jnp.ones(1),
            mass=jnp.ones(1),
            tz=jnp.ones(1),
            vth=jnp.ones(1),
            fapar=jnp.asarray(1.0 if em else 0.0),
            w_bpar=jnp.asarray(1.0 if bp else 0.0),
        )

    def jac(f):
        return np.asarray(jax.jacrev(f, holomorphic=True)(jnp.zeros(n, jnp.complex128)))

    rhs = lambda v: linear_rhs_cached(  # noqa: E731
        embed(v), cache, params, terms=terms, use_custom_vjp=False
    )[0][0, :, :, iy, 0, :].reshape(-1)
    a_mat = jac(rhs)
    inv_b = 1.0 / np.asarray(cache.bmag)
    gamma0 = np.asarray(jnp.sum(cache.Jl**2, axis=1))[0, iy, 0, :]

    def energy_rate(psi, weight):
        form = psi.conj().T @ np.diag(weight) @ psi
        return form @ a_mat + a_mat.conj().T @ form

    rate = np.diag(np.tile(inv_b, nl * nm)) @ a_mat
    rate = (
        rate
        + rate.conj().T
        + energy_rate(jac(lambda v: fields(v).phi[iy, 0, :]), (2.0 - gamma0) * inv_b)
    )
    if em:
        kappa = np.asarray(cache.kperp2)[iy, 0, :] * np.asarray(cache.bmag) ** 2
        kappa = (
            kappa / (beta * params.apar_beta_scale)
            + (params.ampere_g0_scale / params.apar_beta_scale) * gamma0
        )
        rate = rate - energy_rate(
            jac(lambda v: fields(v).apar[iy, 0, :]), kappa * inv_b
        )
    if bp:
        bpar_beta = params.bpar_beta_scale * beta
        jb = jnp.asarray(cache.JlB)
        g01 = np.asarray(jnp.sum(cache.Jl * jb, axis=1))[0, iy, 0, :]
        g11 = np.asarray(jnp.sum(jb * jb, axis=1))[0, iy, 0, :]
        psi_phi = jac(lambda v: fields(v).phi[iy, 0, :])
        psi_b = jac(lambda v: fields(v).bpar[iy, 0, :])
        cross = psi_phi.conj().T @ np.diag(-g01 * inv_b) @ psi_b
        cross = cross + cross.conj().T
        rate = rate + cross @ a_mat + a_mat.conj().T @ cross
        kappa_b = np.asarray(cache.bmag) ** 2 / bpar_beta + g11
        rate = rate - energy_rate(psi_b, kappa_b * inv_b)
    modes = np.abs(np.fft.fftfreq(nz, 1.0 / nz)) <= kmax
    low = np.conj(np.fft.fft(np.eye(nz), axis=0).T)[:, modes] / np.sqrt(nz)
    basis = np.kron(np.eye(nl * nm), low)
    scale = np.linalg.norm(
        basis.conj().T @ np.diag(np.tile(inv_b, nl * nm)) @ a_mat @ basis
    )
    residual = basis.conj().T @ (0.5 * (rate + rate.conj().T)) @ basis
    assert np.linalg.norm(residual) < 1e-9 * scale


@_MU_NEEDS_X64
def test_zonal_flow_residual_on_the_mu_grid_matches_laguerre():
    """Rosenbluth-Hinton residual (ky = 0, k_x rho = 0.05, adiabatic electrons, eps = 0.18).

    Late-time ``phi / phi(0)`` of a density seed after the GAM, 8 nodes against
    Laguerre ``Nl = 8``; the small-eps formula ``1 / (1 + 1.6 q^2 / sqrt(eps))`` is 0.119.
    """

    nz, nm, dt, t_max = 32, 16, 0.02, 60.0
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=2, Nz=nz, Lx=2 * np.pi / 0.05, Ly=62.8, boundary="periodic")
    )
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    terms = LinearTerms(end_damping=0.0, collisions=0.0)

    def residual(vperp_max):
        params = LinearParams(
            kpar_scale=float(geom.gradpar()),
            tprim=0.0,
            fprim=0.0,
            hypercollisions_const=0.0,
            hypercollisions_kz=1.0,
            p_hyper_m=8.0,
            damp_ends_rate=0.0,
            mu_vperp_max=vperp_max,
        )
        cache = build_linear_cache(grid, geom, params, 8, nm)
        iy = int(np.argmin(np.abs(np.asarray(cache.ky))))
        seed = np.ones(nz)
        if vperp_max is not None:
            nodes = mu_grid_nodes(8, vperp_max)
            seed = mu_grid_laguerre_modes(*nodes, np.asarray(cache.bmag), 1)[0]
        state = np.zeros((1, 8, nm, cache.ky.shape[0], cache.kx.shape[0], nz), complex)
        if vperp_max is None:
            state[0, 0, 0, iy, 1, :] = 1e-3
        else:
            state[0, :, 0, iy, 1, :] = 1e-3 * seed
        rhs = lambda s: linear_rhs_cached(  # noqa: E731
            s, cache, params, terms=terms, use_custom_vjp=False
        )

        @jax.jit
        def step(s):
            k1 = rhs(s)[0]
            k2 = rhs(s + 0.5 * dt * k1)[0]
            k3 = rhs(s + 0.5 * dt * k2)[0]
            return s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + rhs(s + dt * k3)[0])

        phi_of = jax.jit(lambda s: rhs(s)[1][iy, 1, :].mean())
        state, phis = jnp.asarray(state), []
        for i in range(int(t_max / dt) + 1):
            if i % 10 == 0:
                phis.append(float(jnp.real(phi_of(state))))
            state = step(state)
        late = np.arange(len(phis)) * dt * 10 > 0.7 * t_max
        return np.mean(np.asarray(phis)[late]) / phis[0]

    laguerre, nodal = residual(None), residual(4.0)
    assert 0.05 < laguerre < 0.2
    assert abs(nodal - laguerre) < 0.03 * laguerre


@_MU_NEEDS_X64
@pytest.mark.parametrize("vperp_max", [np.inf, 4.0])
def test_nodal_dougherty_conserves_and_dissipates(vperp_max):
    """Weak-form Lenard-Bernstein on the nodes (``eps = 0.18``, ``k_perp -> 0``).

    Density (``sum_j J_j H_j0``), parallel momentum and thermal energy
    (``sqrt2 sum J H_2 + 2 sum (x - 1) J H_0``) are conserved to the quadrature error:
    round-off for Gauss-Laguerre nodes at ``B = B0``, 1e-4 of the largest rate for
    them at ``eps = 0.18`` and 5e-2 with the cutoff, whose ``l = 1`` rate is 2.03.
    At ``eps = 0`` the Gauss-Laguerre operator is the Laguerre Dougherty operator under
    the orthogonal map, and ``Re <H, C H> < 0``.
    """

    nmu, nm, nz = 6, 6, 8
    terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
    )

    def operator(epsilon, mu):
        grid = build_spectral_grid(
            GridConfig(Nx=1, Ny=4, Nz=nz, Lx=62.8, Ly=62.8, boundary="periodic")
        )
        geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=epsilon, R0=2.77778)
        params = LinearParams(
            rho=1e-6,
            nu=0.1,
            collision_model="dougherty",
            hypercollisions_const=0.0,
            hypercollisions_kz=0.0,
            mu_vperp_max=mu,
        )
        cache = build_linear_cache(grid, geom, params, nmu, nm)
        return cache, lambda g: linear_rhs_cached(g, cache, params, terms=terms)[0]

    cache, rhs = operator(0.18, vperp_max)
    rng = np.random.default_rng(3)
    shape = (nmu, nm, 3, 1, nz)
    state = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    rate = np.asarray(rhs(state))[:, :, 1, 0, :]
    jl = np.asarray(cache.Jl)[0, :, 1, 0, :]
    x = np.asarray(cache.laguerre_roots)[:, None] * np.asarray(cache.bmag)[None]
    energy = np.sqrt(2.0) * (jl * rate[:, 2]).sum(0) + 2.0 * (
        (x - 1.0) * jl * rate[:, 0]
    ).sum(0)
    scale = np.abs(rate).max()
    tolerance = 5e-2 if np.isfinite(vperp_max) else 1e-4
    for invariant in ((jl * rate[:, 0]).sum(0), (jl * rate[:, 1]).sum(0), energy):
        assert np.abs(invariant).max() < tolerance * scale
    if np.isfinite(vperp_max):
        return
    rate_all = np.asarray(rhs(state))
    assert np.real(np.vdot(np.asarray(state), rate_all)) < 0.0

    # eps = 0: the Laguerre Dougherty operator under the orthogonal map
    lag_cache, lag_rhs = operator(0.0, None)
    mu_cache, mu_rhs = operator(0.0, np.inf)
    nodes, scaled = mu_grid_nodes(nmu, np.inf)
    laguerre = laguerre_scaled_functions(nodes, nmu)[:nmu] * np.exp(nodes / 2)[None]
    orth = np.sqrt(scaled * np.exp(-nodes))[:, None] * (
        (-1.0) ** np.arange(nmu)[None] * laguerre.T
    )
    g_lag = state
    g_mu = jnp.einsum("jl,l...->j...", jnp.asarray(orth), g_lag)
    back = jnp.einsum("jl,j...->l...", jnp.asarray(orth), mu_rhs(g_mu))
    assert jnp.linalg.norm(back - lag_rhs(g_lag)) < 1e-10 * jnp.linalg.norm(back)


@_MU_NEEDS_X64
def test_mu_grid_collisional_growth_rate_matches_laguerre():
    """Cyclone ky 0.3 with Dougherty collisions (``nu = 0.2``): 8 nodes against ``Nl = 16``."""

    import gkx
    from pathlib import Path

    deck = Path(__file__).parents[3] / "examples/01_linear_tokamak/case.toml"
    case = gkx.load(deck)
    case = replace(
        case,
        grid=replace(case.grid, Nz=32, ntheta=32, nperiod=1),
        species=tuple(replace(sp, nu=0.2) for sp in case.species),
        physics=replace(case.physics, collisions=True),
        terms=replace(case.terms, collisions=1.0),
        time=replace(case.time, collision_operator="lenard_bernstein"),
    )
    nodal = replace(case, run=replace(case.run, mu_vperp_max=4.0))
    laguerre = gkx.solve(case, ky_target=0.3, Nl=16, Nm=8, solver="krylov")
    mu = gkx.solve(nodal, ky_target=0.3, Nl=8, Nm=8, solver="krylov")
    assert 0.03 < laguerre.gamma < 0.1
    assert abs(mu.gamma - laguerre.gamma) < 0.03 * laguerre.gamma


def test_mu_grid_heat_flux_bpar_bracket_low_nm_collisions_and_lawson() -> None:
    """Nodal mu_grid matches Laguerre heat flux, B_par bracket, Nm<=2 collisions, and Lawson."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 mu_grid physics regression gate")

    from gkx.core_velocity import mu_grid_laguerre_modes, mu_grid_nodes
    from gkx.operators.linear.dissipation import collisions_contribution
    from gkx.operators.moments import (
        _heat_flux_channel_contrib_species,
        fieldline_quadrature_weights,
    )
    from gkx.operators.nonlinear.rhs import _bracket
    from gkx.parallel.integrators import _prepare_species_hermite_rhs
    from gkx.solvers.nonlinear.lawson import build_drift_factor
    from gkx.terms.linear_terms import drift_contributions, mu_energy
    from gkx.terms.nonlinear import nonlinear_em_contribution

    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=12.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.3)
    p_lag = LinearParams(
        nu=0.2, beta=0.05, collision_model="dougherty", hypercollisions_const=0.0
    )
    p_mu = replace(p_lag, mu_vperp_max=float("inf"))
    nl, nm = 12, 4
    c_lag = build_linear_cache(grid, geom, p_lag, Nl=nl, Nm=nm)
    c_mu = build_linear_cache(grid, geom, p_mu, Nl=nl, Nm=nm)

    nodes, weights = mu_grid_nodes(nl, float("inf"))
    modes = jnp.asarray(
        mu_grid_laguerre_modes(nodes, weights, np.asarray(c_mu.bmag), nl),
        dtype=jnp.float64,
    )
    rng = np.random.default_rng(7)
    shape = (1, nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    g_lag = jnp.zeros(shape, dtype=jnp.complex128)
    low = rng.normal(size=(1, 2, nm, *shape[3:])) + 1j * rng.normal(
        size=(1, 2, nm, *shape[3:])
    )
    g_lag = g_lag.at[:, :2].set(low)
    g_mu = jnp.einsum("slmyxz,ljz->sjmyxz", g_lag, modes)

    _, flux_fac = fieldline_quadrature_weights(geom, grid)
    fshape = (grid.ky.size, grid.kx.size, grid.z.size)
    phi = jnp.asarray(rng.normal(size=fshape) + 1j * rng.normal(size=fshape))
    apar = jnp.asarray(rng.normal(size=fshape) + 1j * rng.normal(size=fshape))
    bpar = jnp.asarray(rng.normal(size=fshape) + 1j * rng.normal(size=fshape))

    # 1. Heat flux across ES, A_par, and B_par channels.
    q_lag = _heat_flux_channel_contrib_species(
        g_lag,
        phi,
        apar,
        bpar,
        c_lag,
        grid,
        p_lag,
        flux_fac,
        use_dealias=True,
        flux_scale=1.0,
    )
    q_mu = _heat_flux_channel_contrib_species(
        g_mu,
        phi,
        apar,
        bpar,
        c_mu,
        grid,
        p_mu,
        flux_fac,
        use_dealias=True,
        flux_scale=1.0,
    )
    for chan_lag, chan_mu in zip(q_lag, q_mu):
        a, b = float(jnp.sum(chan_lag)), float(jnp.sum(chan_mu))
        assert abs(a - b) / max(abs(a), 1.0e-30) < 1.0e-6

    # 2. Nonlinear B_par bracket includes B(z) in precomputed and on-the-fly paths.
    br_lag = _bracket(
        nonlinear_em_contribution,
        g_lag,
        c_lag,
        p_lag,
        phi=jnp.zeros_like(phi),
        apar=None,
        bpar=bpar,
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=1.0,
    )
    br_mu = _bracket(
        nonlinear_em_contribution,
        g_mu,
        c_mu,
        p_mu,
        phi=jnp.zeros_like(phi),
        apar=None,
        bpar=bpar,
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=1.0,
    )
    br_mu_otf = _bracket(
        nonlinear_em_contribution,
        g_mu,
        replace(c_mu, laguerre_j1_over_alpha=None),
        p_mu,
        phi=jnp.zeros_like(phi),
        apar=None,
        bpar=bpar,
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=1.0,
    )
    br_lag_as_mu = jnp.einsum("slmyxz,ljz->sjmyxz", br_lag, modes)
    assert (
        float(jnp.linalg.norm(br_mu - br_lag_as_mu) / jnp.linalg.norm(br_lag_as_mu))
        < 1.0e-5
    )
    np.testing.assert_allclose(
        np.asarray(br_mu), np.asarray(br_mu_otf), rtol=1.0e-13, atol=1.0e-14
    )

    # 2b. Single-device sharded species x Hermite RHS matches _bracket for mu_grid B_par.
    sharded_bpar_terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=1.0,
        nonlinear=1.0,
    )
    sharded_rhs, _ = _prepare_species_hermite_rhs(
        g_mu,
        c_mu,
        p_mu,
        terms=sharded_bpar_terms,
        plan=None,
        devices=[jax.devices()[0]],
    )
    dg_sharded, sharded_fields = sharded_rhs(g_mu)
    assert sharded_fields.bpar is not None
    assert float(jnp.linalg.norm(sharded_fields.bpar)) > 0.0
    br_sharded_ref = _bracket(
        nonlinear_em_contribution,
        g_mu,
        c_mu,
        p_mu,
        phi=sharded_fields.phi,
        apar=None,
        bpar=sharded_fields.bpar,
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=1.0,
    )
    np.testing.assert_allclose(
        np.asarray(dg_sharded), np.asarray(br_sharded_ref), rtol=1.0e-13, atol=1.0e-14
    )

    # 3. Nodal Dougherty collisions at Nm = 1 and Nm = 2 do not leak and match Laguerre at Nm = 2.
    for low_nm in (1, 2):
        c_low = build_linear_cache(grid, geom, p_mu, Nl=4, Nm=low_nm)
        h_low = jnp.zeros((1, 4, low_nm, *fshape), dtype=jnp.complex128)
        if low_nm == 2:
            h_low = h_low.at[0, :, 1, 1, 0, :].set(1.0)
        else:
            h_low = h_low.at[0, :, 0, 1, 0, :].set(1.0)
        coll = collisions_contribution(
            h_low,
            G=h_low,
            Jl=c_low.Jl,
            JlB=c_low.JlB,
            b=c_low.b,
            nu=jnp.asarray([0.2]),
            collision_lam=c_low.collision_lam,
            lb_lam=c_low.lb_lam,
            weight=jnp.asarray(1.0),
            mu_grid=(c_low.mu_lb, mu_energy(c_low, 4)),
        )
        assert bool(jnp.all(jnp.isfinite(coll)))
        if low_nm == 2:
            assert float(jnp.max(jnp.abs(coll[0, :, 0]))) == 0.0
    c_lag_nm2 = build_linear_cache(grid, geom, p_lag, Nl=nl, Nm=2)
    c_mu_nm2 = build_linear_cache(grid, geom, p_mu, Nl=nl, Nm=2)
    g_lag_nm2 = g_lag[:, :, :2]
    g_mu_nm2 = g_mu[:, :, :2]
    coll_lag_nm2 = collisions_contribution(
        g_lag_nm2,
        G=g_lag_nm2,
        Jl=c_lag_nm2.Jl,
        JlB=c_lag_nm2.JlB,
        b=c_lag_nm2.b,
        nu=jnp.asarray([0.2]),
        collision_lam=c_lag_nm2.collision_lam,
        lb_lam=c_lag_nm2.lb_lam,
        weight=jnp.asarray(1.0),
    )
    coll_mu_nm2 = collisions_contribution(
        g_mu_nm2,
        G=g_mu_nm2,
        Jl=c_mu_nm2.Jl,
        JlB=c_mu_nm2.JlB,
        b=c_mu_nm2.b,
        nu=jnp.asarray([0.2]),
        collision_lam=c_mu_nm2.collision_lam,
        lb_lam=c_mu_nm2.lb_lam,
        weight=jnp.asarray(1.0),
        mu_grid=(c_mu_nm2.mu_lb, mu_energy(c_mu_nm2, 4)),
    )
    coll_lag_nm2_as_mu = jnp.einsum("slmyxz,ljz->sjmyxz", coll_lag_nm2, modes)
    assert (
        float(
            jnp.linalg.norm(coll_mu_nm2 - coll_lag_nm2_as_mu)
            / jnp.linalg.norm(coll_lag_nm2_as_mu)
        )
        < 5.0e-3
    )

    # 4. Lawson drift factor diagonalizes nodal mu_grid with vb = I and mu_j B(z).
    drift_terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=0.0,
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
        nonlinear=0.0,
    )
    df = build_drift_factor(c_mu, p_mu, drift_terms, 1, jnp.float64)
    assert float(jnp.max(jnp.abs(df.vb - jnp.eye(nl)))) == 0.0
    _, curv, gradb = drift_contributions(
        g_mu,
        c_mu,
        vth=jnp.asarray([1.0]),
        tz=jnp.asarray([1.0]),
        omega_d_scale=jnp.asarray(1.0),
        weights=(jnp.asarray(0.0), jnp.asarray(1.0), jnp.asarray(1.0)),
        imag=jnp.asarray(1j),
    )
    ld_exact = curv + gradb
    ld_lawson = df.inverse(-1j * (df.wc + df.wb) * df.forward(g_mu))
    assert (
        float(jnp.linalg.norm(ld_lawson - ld_exact) / jnp.linalg.norm(ld_exact))
        < 1.0e-14
    )


# ---- edge cases of the Landau/Sugama block operators ----

SUGAMA_MODELS = ("sugama", "improved_sugama")
COLLISION_CASE = (
    Path(__file__).resolve().parents[3] / "examples/07_collisions/case.toml"
)


def _collision_invariants(nl: int, nm: int) -> tuple[np.ndarray, ...]:
    density, momentum, energy = (np.zeros(nl * nm) for _ in range(3))
    density[0] = 1.0
    momentum[nl] = 1.0
    energy[2 * nl], energy[1] = 1.0 / np.sqrt(2.0), 1.0
    return density, momentum, energy


@pytest.mark.parametrize("model", SUGAMA_MODELS)
@pytest.mark.parametrize("layout", [(1, 1), (1, 2)])
def test_sugama_needs_enough_moments(layout, model) -> None:
    """(Nm - 1) + 2 (Nl - 1) >= 2 is required; smaller layouts are refused."""

    with pytest.raises(ValueError, match=">= 2"):
        linearized_landau_factors(*layout, model=model)


@pytest.mark.parametrize("model", SUGAMA_MODELS)
def test_lowest_order_layout_conserves(model) -> None:
    test, field = linearized_landau_pair_matrices(2, 3, model=model)
    matrix = test + field
    scale = np.abs(matrix).max()
    for vector in _collision_invariants(2, 3):
        assert np.abs(matrix @ vector).max() < 1e-12 * scale
        assert np.abs(vector @ matrix).max() < 1e-12 * scale


@pytest.mark.parametrize("model", SUGAMA_MODELS)
def test_float32_blocks_are_finite_and_conserve(model) -> None:
    params = LinearParams(nu=0.1, collision_model=model)
    blocks = landau_blocks_for(params, 4, 8, jnp.float32)
    assert blocks is not None
    leaves = jax.tree_util.tree_leaves(blocks)
    assert all(np.all(np.isfinite(np.asarray(a))) for a in leaves)
    assert all(
        a.dtype == jnp.float32 for a in leaves if np.issubdtype(a.dtype, np.floating)
    )
    test, field = linearized_landau_pair_matrices(4, 8, model=model)
    matrix = (test + field).astype(np.float32)
    scale = np.abs(matrix).max()
    for vector in _collision_invariants(4, 8):
        assert np.abs(matrix @ vector.astype(np.float32)).max() < 1e-5 * scale


@pytest.mark.parametrize("model", SUGAMA_MODELS)
def test_zero_nu_builds_no_blocks(model) -> None:
    assert (
        landau_blocks_for(
            LinearParams(nu=0.0, collision_model=model), 4, 8, jnp.float32
        )
        is None
    )


@pytest.mark.parametrize("model", SUGAMA_MODELS)
def test_zero_nu_runs_through_the_runtime(model) -> None:
    import gkx

    case = gkx.load(COLLISION_CASE)
    case = case.replace(
        species=tuple(replace(s, nu=0.0) for s in case.species),
        time=replace(case.time, collision_operator=model),
    )
    result = gkx.solve(case, ky_target=0.3, Nl=4, Nm=8, solver="krylov")
    assert np.isfinite(result.gamma)


@pytest.mark.parametrize("model", SUGAMA_MODELS)
def test_single_species_solve(model) -> None:
    import gkx

    case = gkx.load(COLLISION_CASE)
    assert len(case.species) == 1
    case = case.replace(
        species=tuple(replace(s, nu=0.2) for s in case.species),
        time=replace(case.time, collision_operator=model),
    )
    result = gkx.solve(case, ky_target=0.3, Nl=4, Nm=8, solver="krylov")
    assert np.isfinite(result.gamma)


def test_hermite_laguerre_table_is_read_only() -> None:
    transform, labels = _hermite_laguerre_to_legendre_sonine(2, 3)
    assert isinstance(labels, tuple)
    assert not transform.flags.writeable


def test_operator_names_select_models_exactly() -> None:
    base = LinearParams(nu=0.1)
    assert params_for_collision_operator(base, "sugama").collision_model == "sugama"
    assert (
        params_for_collision_operator(base, " Improved_Sugama ").collision_model
        == "improved_sugama"
    )
    for name in ("landau", "lenard_bernstein", None):
        assert params_for_collision_operator(base, name) is base
    off = params_for_collision_operator(replace(base, _nu_ei=(0.0, 0.2)), " None ")
    assert float(off.nu) == 0.0 and off._nu_ei is None
    with pytest.raises(ValueError, match="collision_operator must be one of"):
        collision_model_for("coulomb")


def _lenard_bernstein_state(ns=2, nl=3, nm=4):
    """Six-axis Hermite-Laguerre state (species, l, m, ky, kx, z) and its l+2m table."""

    rng = np.random.default_rng(3)
    shape = (ns, nl, nm, 1, 1, 2)
    state = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    lam = jnp.arange(nl)[:, None] + 2.0 * jnp.arange(nm)[None, :]
    return state, lam


def test_collision_frequency_broadcasts_and_refuses_a_wrong_species_count():
    from gkx.operators.linear import dissipation as dis

    out = dis._species_collision_frequency(jnp.asarray(0.3), ns=3, dtype=jnp.float64)
    np.testing.assert_allclose(out, [0.3, 0.3, 0.3])
    with pytest.raises(ValueError, match="length 3"):
        dis._species_collision_frequency(jnp.ones(2), ns=3, dtype=jnp.float64)


@pytest.mark.parametrize("squeeze", [False, True])
def test_laguerre_collision_base_follows_the_table_rank_and_the_state_rank(squeeze):
    from gkx.operators.linear import dissipation as dis

    state, lam = _lenard_bernstein_state()
    nu = jnp.asarray([0.1, 0.2])
    kwargs = dict(nu=nu, b=None, dtype=jnp.float64)
    # (l, m) table on a species-resolved state: nu_s * lam per species.
    base = dis._laguerre_collision_base(state, lb_lam=lam, **kwargs)
    np.testing.assert_allclose(base[1, 2, 3], 0.2 * lam[2, 3])
    # The same table on a species-less state uses the first (only) frequency.
    one = dis._laguerre_collision_base(state[0], lb_lam=lam, **{**kwargs, "nu": nu[:1]})
    np.testing.assert_allclose(one[2, 3], 0.1 * lam[2, 3])
    # A per-species table takes its species count from the table itself.
    table6 = jnp.broadcast_to(lam[None, :, :, None, None, None], state.shape)
    full = dis._laguerre_collision_base(
        state[0] if squeeze else state, lb_lam=table6, **kwargs
    )
    assert full.shape == (state.shape[1:] if squeeze else state.shape)
    # Anything else falls back to scalar * table.
    flat = dis._laguerre_collision_base(
        state, lb_lam=jnp.ones(3), nu=jnp.asarray(2.0), b=None, dtype=jnp.float64
    )
    np.testing.assert_allclose(flat, 2.0)


def test_collision_base_prefers_a_dense_table_and_is_silent_without_frequency():
    from gkx.operators.linear import dissipation as dis

    state, lam = _lenard_bernstein_state()
    dense = jnp.full(state.shape, 0.7)
    base = dis._collision_base_operator(
        state,
        nu=jnp.ones(2),
        collision_lam=dense,
        lb_lam=lam,
        b=None,
        dtype=jnp.float64,
    )
    np.testing.assert_allclose(base, 0.7)
    empty = jnp.zeros((0,))
    kw = dict(collision_lam=empty, b=None, dtype=jnp.float64)
    assert (
        dis._collision_base_operator(state, nu=jnp.zeros(2), lb_lam=lam, **kw) is None
    )
    zeros = dis._collision_base_operator(state, nu=jnp.ones(2), lb_lam=None, **kw)
    assert zeros.shape == state.shape and not zeros.any()


def test_collisions_contribution_refuses_electron_ion_without_the_dougherty_pieces():
    from gkx.operators.linear import dissipation as dis

    state, lam = _lenard_bernstein_state()
    kwargs = dict(nu=jnp.ones(2), lb_lam=lam, weight=jnp.ones(()), nu_ei=jnp.ones(2))
    with pytest.raises(NotImplementedError, match="Dougherty"):
        dis.collisions_contribution(state, **kwargs)  # no G, Jl, JlB, b
    plain = dis.collisions_contribution(
        state, nu=jnp.ones(2), lb_lam=lam, weight=jnp.ones(())
    )
    np.testing.assert_allclose(
        plain,
        -state
        * (
            jnp.ones(2)[:, None, None, None, None, None]
            * lam[None, :, :, None, None, None]
        ),
    )
    zero = dis.collisions_contribution(state, nu=jnp.ones(2), lb_lam=lam, weight=0.0)
    assert not zero.any()
    custom = SimpleNamespace(_nu_ei=jnp.ones(2))
    with pytest.raises(NotImplementedError, match="electron_ion"):
        dis.custom_collision_contribution(
            state, None, None, custom, SimpleNamespace(collisions=1.0), object()
        )


def test_collision_diagnostics_check_their_shapes():
    from gkx.operators.linear import dissipation as dis

    state, _ = _lenard_bernstein_state()
    with pytest.raises(ValueError, match="same shape"):
        dis.collision_quadratic_rate(state, state[:1])
    with pytest.raises(ValueError, match="five or six"):
        dis.collision_invariant_rates(state[0, 0])
    with pytest.raises(ValueError, match="Nl >= 2"):
        dis.collision_invariant_rates(state[:, :1])
    weighted = dis.collision_quadratic_rate(
        state, -state, weights=jnp.full(state.shape, 2.0)
    )
    np.testing.assert_allclose(weighted, -2.0 * float(jnp.sum(jnp.abs(state) ** 2)))


def test_hyperdiffusion_refuses_a_misshapen_kx_and_normalises_by_the_full_ky_axis():
    from gkx.operators.linear import dissipation as dis

    G = jnp.ones((1, 2, 4, 3, 1), dtype=jnp.complex128)
    ky = jnp.asarray([0.0, 0.5, 1.0, 1.5])
    kx = jnp.asarray([0.0, 1.0, 2.0])
    mask = jnp.ones((4, 3), dtype=bool)
    args = dict(
        dealias_mask=mask,
        D_hyper=jnp.asarray(0.1),
        p_hyper_kperp=jnp.asarray(2.0),
        weight=jnp.ones(()),
    )
    with pytest.raises(ValueError, match="kx must have shape"):
        dis.hyperdiffusion_contribution(G, kx=jnp.ones((2, 2)), ky=ky, **args)
    full = dis.hyperdiffusion_contribution(G, kx=kx, ky=ky, **args)
    # The cutoff row is (ny_full - 1)//3 of the two-sided axis. A half spectrum that
    # omitted ny_full would take a nearer cutoff and inflate the coefficient.
    half = dis.hyperdiffusion_contribution(G, kx=kx, ky=ky, ny_full=7, **args)
    assert float(jnp.abs(full).max()) > float(jnp.abs(half).max())
    cut = dis.hyperdiffusion_contribution(
        G, kx=kx, ky=ky, ky_cut=jnp.asarray(2.0), **args
    )
    assert cut.shape == G.shape and bool(jnp.all(jnp.real(cut) <= 0.0))
    per_row = dis.hyperdiffusion_contribution(
        G, kx=jnp.broadcast_to(kx, (4, 3)), ky=ky, **args
    )
    np.testing.assert_allclose(per_row, full)


# ---- Open field-line ends (grid.boundary = "open") ----
# Open field-line ends (``grid.boundary = "open"``): exact outflow checks.
#
# Units: the code advances ``dG/dt = -k_par v_th A dH/dz`` with the probabilists'
# Hermite ladder ``A``, so a discrete velocity ``x`` (a standard normal variable)
# moves at ``c x`` with ``c = k_par v_th``; here ``c = 1``. The ``Nz`` points are
# cell centres between walls half a cell outside them: ``L = Nz dz``.

STREAMING_ONLY = LinearTerms(
    streaming=1.0,
    mirror=0.0,
    curvature=0.0,
    gradb=0.0,
    diamagnetic=0.0,
    collisions=0.0,
    hypercollisions=0.0,
    hyperdiffusion=0.0,
    end_damping=0.0,
    apar=0.0,
    bpar=0.0,
)


def _params(tau_e: float = 1.0, **kw) -> LinearParams:
    one = lambda v: jnp.asarray([v])  # noqa: E731
    base = dict(charge_sign=one(1.0), density=one(1.0), mass=one(1.0), temp=one(1.0))
    base.update(vth=one(1.0), rho=one(1.0), tz=one(1.0), fprim=one(0.0), tprim=one(0.0))
    return LinearParams(**base, tau_e=tau_e, kpar_scale=1.0, nu_hyper_m=0.0, **kw)


def _run(cache, params, G0, T, Nm, record, terms=STREAMING_ONLY, cfl=0.5):
    """RK4 at ``cfl`` times the upwind limit of the fastest species; ``record(G, phi)``."""

    dz, vth = float(cache.dz), float(np.max(np.asarray(params.vth)))
    steps = int(np.ceil(T / (cfl * dz / (vth * hermegauss(Nm)[0].max()))))
    dt = T / steps

    def rhs(G):
        return linear_rhs_cached(G, cache, params, terms=terms, use_jit=False)

    @jax.jit
    def scan(G):
        def step(G, _):
            k1 = rhs(G)[0]
            k2 = rhs(G + 0.5 * dt * k1)[0]
            k3 = rhs(G + 0.5 * dt * k2)[0]
            G = G + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + rhs(G + dt * k3)[0])
            return G, record(G, rhs(G)[1])

        return jax.lax.scan(step, G0, None, length=steps)

    G, trace = scan(G0)
    return np.asarray(G), jax.tree_util.tree_map(np.asarray, trace), dt


def test_open_refuses_what_needs_a_periodic_or_linked_z() -> None:
    import dataclasses

    import gkx
    from gkx.config import open_line_errors
    from gkx.workflows.runtime.startup import build_runtime_linear_params

    with pytest.raises(ValueError, match="unknown"):
        GridConfig(boundary="sheath")
    assert GridConfig(boundary=" Open ").boundary == "open"
    assert effective_boundary("open", s_hat=0.0) == "open"
    assert effective_boundary("linked", s_hat=0.0) == "periodic"
    with pytest.raises(ValueError, match="zero magnetic shear"):
        effective_boundary("open", s_hat=0.8)
    grid = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, boundary="open"))
    for change, match in (
        (dict(hypercollisions_kz=1.0, nu_hyper_m=1.0), "hypercollisions_kz"),
        (dict(closure=jnp.asarray([1.0])), "closure"),
    ):
        bad = replace(_params(), **change)
        with pytest.raises(NotImplementedError, match=match):
            build_linear_cache(grid, SlabGeometry(), bad, Nl=1, Nm=4)
    with pytest.raises(NotImplementedError, match="shear"):
        build_linear_cache(grid, SlabGeometry(s_hat=0.5), _params(), Nl=1, Nm=4)
    cache = build_linear_cache(grid, SlabGeometry(), _params(), Nl=1, Nm=4)
    assert cache.open_ends and not np.any(np.asarray(cache.damp_profile))
    G0 = jnp.zeros((1, 1, 4, grid.ky.size, 1, 8), jnp.complex128)
    for kwargs in (
        dict(method="implicit"),
        dict(parallel=RuntimeParallelConfig(strategy="shard_map")),
    ):
        with pytest.raises(NotImplementedError, match="boundary = 'open'"):
            integrate_linear(
                G0, grid, SlabGeometry(), _params(), 0.1, 2, cache=cache, **kwargs
            )
    with pytest.raises(ValueError, match="electrostatic, explicit and serial"):
        RuntimeConfig(
            grid=GridConfig(boundary="open"), time=TimeConfig(method="imex")
        ).validate()
    # Every route refuses what an open line cannot run, gkx.solve included (it does
    # not call validate); a Boltzmann species carries no sheath current, so nonlinear
    # open runs need every species kinetic, while linear work on such a deck runs.
    examples = Path(__file__).resolve().parents[3] / "examples/18_open_mirror"
    deck = gkx.load(examples / "absorbing.toml")
    nonlinear = replace(deck.physics, linear=False, nonlinear=True)
    for change, match in (
        (dict(time=replace(deck.time, method="imex")), "explicit and serial"),
        (dict(physics=replace(deck.physics, electromagnetic=True)), "electrostatic"),
        (dict(parallel=RuntimeParallelConfig(strategy="shard_map")), "serial"),
        (dict(physics=nonlinear), "Boltzmann species"),
        (dict(physics=replace(nonlinear, adiabatic_ions=True)), "Boltzmann species"),
    ):
        case = dataclasses.replace(deck, **change)  # .replace() would validate
        for refuse in (case.validate, lambda: gkx.solve(case, show_progress=False)):
            with pytest.raises(ValueError, match=match):
                refuse()
    case = dataclasses.replace(deck, physics=nonlinear)
    assert build_runtime_linear_params(case).sheath_lambda is None  # linear work runs
    kinetic = gkx.load(examples / "sheath.toml")
    assert not open_line_errors(
        dataclasses.replace(
            kinetic, physics=replace(kinetic.physics, linear=False, nonlinear=True)
        ),
        nonlinear=True,
    )
    with pytest.raises(NotImplementedError, match="unsharded in Hermite"):
        open_stream(G0, cache, None, None, None, window=object())
    assert (
        end_damping_status(_params(), grid, "open")
        == "end damping: off (open boundary)"
    )


def test_collisionless_electrons_at_a_sheath_warn() -> None:
    """The cutoff falls between velocity nodes: warned, linear and nonlinear alike,
    unless the electrons collide, the walls absorb or only ``k_perp = 0`` is kept."""

    import gkx
    from gkx.workflows.runtime.startup import build_runtime_linear_params

    def warned(case, **kw):
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            build_runtime_linear_params(case, **kw)
        return any("sheath cutoff" in str(w.message) for w in seen)

    root = Path(__file__).resolve().parents[3]
    deck = gkx.load(root / "examples/17_open_field_line/sheath.toml")
    ion, electron = deck.species
    free = replace(deck, species=(ion, replace(electron, nu=0.0)))
    hit = replace(deck, species=(ion, replace(electron, nu=3.0)))
    turbulent = gkx.load(root / "benchmarks/cases/open_mirror_nonlinear.toml")
    assert warned(free) and warned(turbulent, nonlinear=True)
    assert warned(replace(hit, physics=replace(hit.physics, collisions=False)))
    assert not warned(hit)
    assert not warned(replace(free, grid=replace(free.grid, open_wall="absorbing")))
    assert not warned(gkx.load(root / "examples/18_open_mirror/sheath.toml"))


def _ions_and_electrons(sheath=True, mass_ratio=100.0, tau=0.1, **kw) -> LinearParams:
    """Ions (reference) and kinetic electrons, ``T_e = T_i / tau``, ``m_e = m_i / mass_ratio``."""

    te, me = 1.0 / tau, 1.0 / mass_ratio
    pair = lambda i, e: jnp.asarray([i, e])  # noqa: E731
    lam = floating_lambda(mass_ratio, tau) if sheath else None
    base = dict(charge_sign=pair(1.0, -1.0), density=pair(1.0, 1.0), temp=pair(1.0, te))
    base.update(mass=pair(1.0, me), vth=pair(1.0, np.sqrt(te / me)), tz=pair(1.0, -te))
    base.update(
        rho=pair(1.0, np.sqrt(te * me)), fprim=pair(0.0, 0.0), tprim=pair(0.0, 0.0)
    )
    base.update(kw)
    return LinearParams(
        **base, tau_e=0.0, kpar_scale=1.0, nu_hyper_m=0.0, sheath_lambda=lam
    )


def test_floating_sheath_drop_and_its_partial_node() -> None:
    r"""``Lambda = ln[m_i / (2 pi m_e (1 + T_i/T_e))] / 2`` (Shi thesis E.21-22;
    GBS, Giacomin et al. 2022, eqs. 61-62): 2.84 for hydrogen, 3.19 for
    deuterium. The nodes absorb exactly the continuous flux
    ``e^{-Lambda} / sqrt(2 pi)`` of an outgoing Maxwellian, one node is
    partial, and the cutoff source carries exact density and flux.
    """

    assert abs(floating_lambda(1836.15) - 2.8388) < 1e-4
    assert abs(floating_lambda(2 * 1836.15) - 3.1853) < 1e-4
    assert abs(floating_lambda(1836.15, 1.0) - 2.4923) < 1e-4
    lam = floating_lambda(1836.15)
    flux, xc = np.exp(-lam) / np.sqrt(2.0 * np.pi), np.sqrt(2.0 * lam)
    for nm in (8, 16, 64, 256):
        x, V = hermite_characteristics(nm)
        theta, source = sheath_nodes(nm, lam)
        out = x > 0.0
        assert np.allclose(theta, theta[::-1]) and np.all((theta >= 0) & (theta <= 1))
        assert np.sum((0.0 < theta) & (theta < 1.0)) <= 2  # one partial pair
        assert abs(np.sum((x * V[0] ** 2 * (1.0 - theta))[out]) / flux - 1.0) < 1e-12
        assert abs(np.sum((source * V[0])[out]) * xc / flux - 1.0) < 1e-12
        assert abs(np.sum((x * source * V[0])[out]) / flux - 1.0) < 1e-12


def test_kinetic_sheath_current_is_the_cut_maxwellian_current() -> None:
    r"""Electron flux to a wall from an outgoing perturbed Maxwellian
    ``g = F_0 [dn + (x^2 - 1) dT / 2]`` with sheath potential ``e dphi / T_e``:

    .. math:: \delta\Gamma_e = \Gamma_0 [dn + (\Lambda + 1/2) dT - e\delta\phi/T_e],
              \quad \Gamma_0 = n v_{te} e^{-\Lambda} / \sqrt{2\pi}

    (Shi, PhD thesis, arXiv:1708.07283, eq. E.23). With the Bohm ion flux
    ``Gamma_0`` this is the sheath conductance ``dj = e n c_s e dphi / T_e``
    plus the ``dn`` and ``-(Lambda + 1/2) dT`` terms of eq. E.26; the fluid
    form ``j = e n c_s [1 - exp(Lambda - e phi / T_e)]`` with ``c_s`` following
    ``T_e`` has ``-Lambda dT`` instead. The ``dn`` and ``dphi`` responses are
    exact; the ``dT`` one is a Gauss-Hermite rule of a cut distribution,
    5.4e-2, 3.0e-2, 6.8e-3, 6.3e-4 off at ``Nm = 8, 16, 64, 256``.
    """

    lam = floating_lambda(1836.15)
    flux = np.exp(-lam) / np.sqrt(2.0 * np.pi)
    electrons = SimpleNamespace(charge=jnp.asarray([-1.0]))
    cache = SimpleNamespace(sheath_lambda=lam)
    errors = []
    for nm in (8, 16, 64, 256):
        response = []
        for dn, dT, ephi in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
            G = np.zeros((1, 2, nm, 1, 1, 4))
            G[0, 0, 0], G[0, 0, 2] = dn, dT / np.sqrt(2.0)
            H = G.copy()
            H[0, 0, 0] -= ephi  # chi = Z J phi / T = -e phi / T_e
            out = wall_fluxes(jnp.asarray(H), jnp.asarray(G), cache, electrons)
            response.append(np.asarray(out["particle"])[:, 0, 0, 0] / flux)
        (n, t, p) = response
        assert np.allclose(n, 1.0, atol=1e-12) and np.allclose(p, -1.0, atol=1e-12)
        errors.append(abs(t[0] / (lam + 0.5) - 1.0))
    assert np.allclose(errors, [5.4e-2, 3.0e-2, 6.8e-3, 6.3e-4], rtol=0.05), errors


def test_sheath_reflects_slow_electrons_and_absorbs_fast_ones() -> None:
    """``Lambda = 2``, ``phi = 0`` (``k_perp = 0``): a pulse on the nodes below
    the cutoff ``x_c = 2`` comes back with its particle number and parallel
    energy (to 1e-4 at ``Nz = 64``, 1e-5 at 128), one above it leaves as from an
    absorbing wall. ``sum |G|^2`` never grows; the upwind stencil takes 3% of it
    in the two reflections (0.5% at ``Nz = 128``).
    """

    Nz, Nm = 64, 16
    grid = build_spectral_grid(GridConfig(Nx=1, Ny=1, Nz=Nz, boundary="open"))
    params = replace(
        _params(),
        charge_sign=jnp.asarray([-1.0]),
        tz=jnp.asarray([-1.0]),
        sheath_lambda=2.0,
    )
    cache = build_linear_cache(grid, SlabGeometry(), params, Nl=1, Nm=Nm)
    x, V = hermite_characteristics(Nm)
    z = np.asarray(grid.z)
    for slow in (True, False):
        nodes = np.where((np.abs(x) < 1.6) if slow else (np.abs(x) > 2.4), V[0], 0.0)
        profile = (V @ nodes)[:, None] * np.exp(-0.5 * (z / 0.4) ** 2)
        G0 = jnp.asarray(profile[None, None, :, None, None].astype(complex))

        def record(G, phi):
            return (
                G[0, 0, 0, 0, 0].sum(),
                G[0, 0, 2, 0, 0].sum(),
                jnp.sum(jnp.abs(G) ** 2),
            )

        _, (N, E, F), _ = _run(cache, params, G0, 4.0 * np.pi, Nm, record)
        number, energy = N[-1].real / N[0].real, E[-1].real / E[0].real
        assert np.diff(F).max() <= 1e-14 * F[0]
        if slow:
            assert abs(number - 1.0) < 2e-4 and abs(energy - 1.0) < 2e-4, (
                number,
                energy,
            )
            assert 0.96 < F[-1] / F[0] < 0.975
        else:
            assert abs(number) < 1e-6 and F[-1] < 1e-10 * F[0]


def _flute_growth(wall, kys, drift=0.0, fprim=0.0, tprim_e=0.0, span=1, nu_e=0.0):
    """Growth rate of a ``k_par = 0`` start on a line of length ``2 pi span``.

    ``T_i/T_e = 0.1`` (``rho_s = c_s / v_ti = sqrt 10``), ``k_y rho_s = kys``,
    curvature and grad-B drifts ``drift * k_y`` constant along the line,
    ``m_i/m_e = 100`` (1836 with ``span > 1``), electron Dougherty collisions
    ``nu_e``. ``wall``: ``"sheath"``, ``"absorbing"`` or ``"periodic"``.
    """

    Nm, T = 16, 12.0
    params = _ions_and_electrons(
        wall == "sheath",
        mass_ratio=100.0 if span == 1 else 1836.0,
        fprim=jnp.asarray([fprim, fprim]),
        tprim=jnp.asarray([0.0, tprim_e]),
        nu=jnp.asarray([0.0, nu_e]),
        collision_model="dougherty",
    )
    boundary = "periodic" if wall == "periodic" else "open"
    ky = kys / np.sqrt(10.0)
    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=4, Nz=8, Lx=2 * np.pi, Ly=2 * np.pi / ky,
                   boundary=boundary, z_min=-span * np.pi, z_max=span * np.pi)
    )  # fmt: skip
    cache = build_linear_cache(grid, SlabGeometry(), params, Nl=2, Nm=Nm)
    drifts = drift * jnp.asarray(cache.ky)[:, None, None] * jnp.ones_like(cache.cv_d)
    cache = replace(cache, cv_d=drifts, gb_d=drifts, omega_d=2.0 * drifts)
    G0 = np.zeros((2, 2, Nm, grid.ky.size, 1, 8), complex)
    G0[0, 0, 0, 1, 0] = 1e-3
    record = lambda G, phi: jnp.mean(jnp.abs(phi[1, 0]))  # noqa: E731
    _, amplitude, dt = _run(cache, params, jnp.asarray(G0), T, Nm, record, None, 0.2)
    i, j = int(0.6 * amplitude.size), amplitude.size - 1
    return float(np.log(amplitude[j] / amplitude[i]) / ((j - i) * dt))


def test_sheath_interchange_matches_the_fluid_sheath_relation() -> None:
    r"""Flute interchange (``drift = 0.05``, ``a/L_n = 1``) against Shi thesis
    eq. E.39, ``gamma^2 k^2 rho_s^2 + gamma omega_t - gamma_I^2 k^2 rho_s^2 = 0``,
    ``omega_t = 2 c_s' / L``, ``gamma_I`` the periodic rate, where E.39 holds:
    Maxwellian electrons at the sheath (eq. E.19), ions too slow to carry current
    (above eq. E.32). ``L = 10 pi``, ``m_i/m_e = 1836``, ``nu_e = 100``: E.39
    gives 0.606, 0.250 at ``k_y rho_s = 0.5, 0.25``, the run 0.553, 0.253
    (``Nm = 8, 32``: 0.564, 0.545 and 0.281, 0.237; ``Nz = 16``: 0.564, 0.267).
    Collisionless electrons on a ``2 pi`` line (``m_i/m_e = 100``) grow 1.2-2x
    faster: their cut distribution is not the Maxwellian of eq. E.23.
    """

    flute = dict(drift=0.05, fprim=1.0, span=5, nu_e=100.0)
    for k, rate in ((0.5, 0.553), (0.25, 0.2533)):
        sheath = _flute_growth("sheath", k, **flute)
        gamma_i = _flute_growth("periodic", k, **flute)
        omega_t = 2.0 * np.sqrt(1.1 * 10.0) / (10.0 * np.pi)
        fluid = (np.sqrt(omega_t**2 + 4.0 * k**4 * gamma_i**2) - omega_t) / (2 * k * k)
        assert abs(sheath / fluid - 1.0) < 0.1 and abs(sheath / rate - 1.0) < 0.01


def test_conducting_wall_mode_needs_the_sheath() -> None:
    """Conducting-wall mode (Berk, Ryutov & Tsidulko, Phys. Fluids B 3, 1346
    (1991)): ``a/L_{Te} = 10``, no curvature, no density gradient. Marginal at
    ``k_par = 0``, damped between absorbing walls, unstable only with the
    sheath, whose current follows ``dT_e`` (eq. E.23). With electron collisions
    ``nu_e = 3`` it grows at 2.98 here (``Nm = 16``), 6% above ``Nm = 64``.
    Without collisions the rate did not converge over ``Nm = 16`` to 96 (0.57
    to 1.67): 1.58 only pins this grid.
    """

    assert abs(_flute_growth("periodic", 0.5, tprim_e=10.0)) < 1e-6
    assert 1.5 < _flute_growth("sheath", 0.5, tprim_e=10.0) < 1.65
    assert _flute_growth("absorbing", 0.5, tprim_e=10.0) < 0.0
    assert 2.9 < _flute_growth("sheath", 0.5, tprim_e=10.0, nu_e=3.0) < 3.05
    assert _flute_growth("absorbing", 0.5, tprim_e=10.0, nu_e=3.0) < 0.0


def test_absorbing_walls_damp_every_k_perp() -> None:
    """Rightmost eigenvalue of the linear operator of the conducting-wall case
    without collisions between absorbing walls: -0.141 to -0.140 at ``k_y rho_s = 0.5`` to 0.02,
    the same without the gradient (the outflow of the slowest ion node, ``~1/L``).
    Incoming ``h = 0`` adds only an outgoing ``|h|^2`` flux to ``dW/dt``;
    incoming ``g = 0`` grows here, faster as ``k`` falls (9.4 at 0.16).
    """

    Nz, Nm, Nl = 8, 16, 2
    rates = []
    for kys, tprim_e in ((0.5, 10.0), (0.02, 10.0), (0.02, 0.0)):
        params = _ions_and_electrons(False, tprim=jnp.asarray([0.0, tprim_e]))
        ky = kys / np.sqrt(10.0)
        grid = build_spectral_grid(
            GridConfig(Nx=1, Ny=4, Nz=Nz, Ly=2 * np.pi / ky, boundary="open")
        )
        cache = build_linear_cache(grid, SlabGeometry(), params, Nl=Nl, Nm=Nm)

        def column(v):
            G = jnp.zeros((2, Nl, Nm, grid.ky.size, 1, Nz), complex)
            G = G.at[:, :, :, 1, 0].set(v.reshape(2, Nl, Nm, Nz))
            dG = linear_rhs_cached(G, cache, params, use_jit=False)[0]
            return dG[:, :, :, 1, 0].reshape(-1)

        M = jax.jit(jax.vmap(column))(jnp.eye(2 * Nl * Nm * Nz, dtype=complex))
        rates.append(np.linalg.eigvals(np.asarray(M)).real.max())
    assert np.allclose(rates, [-0.1414, -0.1403, -0.1403], atol=2e-4), rates


def test_sheath_refusals_floating_drop_and_absorbing_wall_fluxes() -> None:
    with pytest.raises(ValueError, match="open_wall"):
        GridConfig(open_wall="logical")
    periodic = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8))
    open_line = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, boundary="open"))
    with pytest.raises(NotImplementedError, match="a sheath needs"):
        build_linear_cache(periodic, SlabGeometry(), _ions_and_electrons(), Nl=1, Nm=4)
    ions = replace(_params(), sheath_lambda=2.0)
    with pytest.raises(NotImplementedError, match="kinetic electrons"):
        build_linear_cache(open_line, SlabGeometry(), ions, Nl=1, Nm=4)
    species = [
        SimpleNamespace(charge=1.0, mass=2.0, temperature=1.0),
        SimpleNamespace(charge=-1.0, mass=2.0 / 3671.0, temperature=2.0),
    ]
    sheath = GridConfig(boundary="open", open_wall="sheath")
    assert sheath_drop(sheath, species) == floating_lambda(3671.0, 0.5)
    assert sheath_drop(GridConfig(boundary="open"), species) is None
    assert sheath_drop(replace(sheath, sheath_lambda=3.0), species[:1]) == 3.0
    with pytest.raises(ValueError, match="kinetic ions and electrons"):
        sheath_drop(sheath, species[:1])
    # absorbing wall, uniform Maxwellian: the outgoing Gauss-Hermite half-sums
    nm = 12
    x, V = hermite_characteristics(nm)
    G = np.zeros((1, 1, nm, 1, 1, 5))
    G[0, 0, 0] = 1.0
    out = wall_fluxes(jnp.asarray(G), jnp.asarray(G), SimpleNamespace(), None)
    half = x > 0.0
    rtol = by_precision(1e-12, 1e-6)  # float32 half-sum, full-precision contraction
    assert np.allclose(out["particle"], np.sum((x * V[0] ** 2)[half]), rtol=rtol)
    assert np.allclose(out["energy"], np.sum((x * V[0] ** 2 * (x * x / 2 + 1))[half]))
    assert np.allclose(out["free_energy"], np.sum((x * V[0] ** 2)[half]) / 2.0)


def test_open_mirror_keeps_trapped_ions_and_sheath_reflected_electrons() -> None:
    r"""An open paraxial mirror, ``R = 4``, walls at ``z = +-1.25 pi`` beyond the
    throats, a pulse ``exp(-z^2 / 2 (0.25)^2)`` at the midplane, ``k_perp = 0``.

    Orbits (``mu`` conserved, ``v_par^2 = v^2 - v_perp0^2 B / B0``) keep the
    trapped ions, ``v_par^2 < v_perp^2 (R/b - 1)``: 0.8606 of this launch
    (``sqrt(1 - 1/R) = 0.866`` for a point launch); the passing ones leave, so
    ``N/N0`` = 0.8661 at ``t = 10`` and 0.8606 at 20. At ``(Nl, Nm) = (4, 32)``
    the run keeps 0.875 and 0.857, then loses about 0.2% per unit time (0.83 at
    40): the truncated Hermite-Laguerre basis traps only approximately
    (0.795 at ``t = 20`` with ``Nm = 16``; 0.836 with ``Nm = 64``). Electrons
    (``m_i/m_e = 100``, ``T_e = T_i``) at ``t = 1`` (ten electron times) keep the
    same 0.875 between absorbing walls; the sheath (``Lambda = 1.037``) also
    keeps those it reflects, ``v_par,wall^2 + ... < 2 Lambda``: 0.962 from the
    orbits, 0.948 in the run (0.955 at ``Nm = 64``). Away from the walls the
    sheath leaves the RHS untouched at variable ``|B|``.
    """

    geom = MirrorGeometry(mirror_ratio=4.0, z0=1.0, rhoc=0.2)
    grid = build_spectral_grid(
        GridConfig(
            Nx=1, Ny=1, Nz=48, boundary="open", z_min=-1.25 * np.pi, z_max=1.25 * np.pi
        )
    )
    z = np.asarray(grid.z)
    kept = {}
    for name, params, T in (
        ("ions", _params(), 20.0),
        ("sheath", _ions_and_electrons(tau=1.0), 1.0),
        ("absorbing", _ions_and_electrons(False, tau=1.0), 1.0),
    ):
        ns = np.asarray(params.vth).size
        cache = build_linear_cache(grid, geom, params, Nl=4, Nm=32)
        J = jnp.asarray(np.asarray(cache.jacobian).reshape(-1) * np.ones(z.size))
        G0 = np.zeros((ns, 4, 32, 1, 1, z.size), complex)
        G0[:, 0, 0, 0, 0] = np.exp(-0.5 * (z / 0.25) ** 2)
        record = lambda G, phi: jnp.sum(G[:, 0, 0, 0, 0].real * J, axis=-1)  # noqa: E731
        _, N, dt = _run(cache, params, jnp.asarray(G0), T, 32, record, None)
        kept[name] = N / np.sum(G0[:, 0, 0, 0, 0].real * np.asarray(J), axis=-1)
        if name == "ions":
            at = lambda t: kept[name][int(round(t / dt)) - 1, 0]  # noqa: E731
            assert abs(at(10.0) - 0.8661) < 0.012 and abs(at(20.0) - 0.8606) < 0.006
        if name == "sheath":
            rng = np.random.default_rng(5)
            G = jnp.asarray(rng.normal(size=G0.shape) + 1j * rng.normal(size=G0.shape))
            absorbing = replace(cache, sheath_lambda=None)
            rhs = [
                linear_rhs_cached(G, c, params, use_jit=False)[0]
                for c in (cache, absorbing)
            ]
            assert np.array_equal(
                np.asarray(rhs[0])[..., 3:-3], np.asarray(rhs[1])[..., 3:-3]
            )
    assert (
        0.94 < kept["sheath"][-1, 1] < 0.962
        and abs(kept["absorbing"][-1, 1] - 0.875) < 0.01
    )
    assert abs(kept["sheath"][-1, 0] - 1.0) < 1e-3  # the ions barely move by t = 1


def test_cfl_bound_covers_the_wall_discharge_of_kinetic_electrons() -> None:
    """An open wall discharges its last cell at ``~ v_te / (dz k_perp^2 rho_s^2)``:
    the bound holds the Arnoldi radius by < 1.3x; at ``k_y rho_s = 0.5`` it is
    ``v_te (1.5 / dz) / (k_perp rho_i)``, the streaming bound with its guard."""

    from gkx.operators.nonlinear.policies import measured_streaming_frequency
    from gkx.solvers.time_explicit import _linear_frequency_bound

    for sheath, kys in ((True, 0.05), (False, 0.05), (True, 0.5)):
        params = _ions_and_electrons(sheath, mass_ratio=400.0, tau=0.1)
        Ly = 2 * np.pi * np.sqrt(10) / kys
        grid = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, Ly=Ly, boundary="open"))
        bound = float(_linear_frequency_bound(grid, SlabGeometry(), params, 2, 8)[2])
        cache = build_linear_cache(grid, SlabGeometry(), params, Nl=2, Nm=8)
        radius = measured_streaming_frequency(params, cache, nl=2, nm=8)
        assert radius < bound < 1.3 * radius or kys == 0.5, (radius, bound)
    assert np.isclose(bound, np.sqrt(4000.0) * 1.5 / (np.pi / 4) * np.sqrt(10) / 0.5)


@pytest.mark.parametrize("nz", [16, 64])
def test_streaming_and_mirror_preserve_maxwellian_on_mismatched_endpoints(
    nz: int,
) -> None:
    """A shared discrete derivative cancels mirror and streaming at constant density."""
    from gkx.geometry import FluxTubeGeometryData

    with jax.enable_x64():
        grid = build_spectral_grid(GridConfig(Nx=1, Ny=2, Nz=nz, boundary="periodic"))
        theta = np.asarray(grid.z, dtype=np.float64)
        bmag = 1.0 + 0.1 * np.cos(theta) + 0.1 * np.sin(0.65 * theta)
        bgrad_exact = (-0.1 * np.sin(theta) + 0.065 * np.cos(0.65 * theta)) / bmag
        ones = jnp.ones(nz, dtype=jnp.float64)
        zeros = jnp.zeros(nz, dtype=jnp.float64)
        geom = FluxTubeGeometryData(
            theta=jnp.asarray(theta),
            gradpar_value=1.0,
            bmag_profile=jnp.asarray(bmag),
            bgrad_profile=jnp.asarray(bgrad_exact),
            gds2_profile=ones,
            gds21_profile=zeros,
            gds22_profile=ones,
            cv_profile=zeros,
            gb_profile=zeros,
            cv0_profile=zeros,
            gb0_profile=zeros,
            jacobian_profile=ones,
            grho_profile=ones,
            q=1.4,
            s_hat=0.0,
            epsilon=0.1,
            R0=2.0,
            source_model="stellarator-test",
        )
        params = LinearParams(kpar_scale=1.0, tz=0.0)
        cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)
        state = jnp.zeros((1, 2, 2, 1, nz), dtype=jnp.complex128).at[0, 0, 0, 0].set(1)
        terms = replace(STREAMING_ONLY, mirror=1.0)
        rate, _ = linear_rhs_cached(state, cache, params, terms=terms, use_jit=False)
        np.testing.assert_allclose(rate, 0, atol=1e-13)


def test_wall_fluxes_perpendicular_energy_uses_alternating_laguerre_sign() -> None:
    """In GKX alternating Laguerre basis x = Ltilde_0 + Ltilde_1, so g1 enters with +g1."""

    with jax.enable_x64():
        grid = build_spectral_grid(
            GridConfig(Nx=1, Ny=2, Nz=8, boundary="open", ky_layout="half")
        )
        geom = SlabGeometry()
        cache = build_linear_cache(
            grid,
            geom,
            LinearParams(hypercollisions_kz=0.0, nu_hyper_m=0.0, kpar_scale=1.0),
            Nl=2,
            Nm=4,
        )
        G_tperp = (
            jnp.zeros((1, 2, 4, grid.ky.size, 1, 8), dtype=jnp.complex128)
            .at[0, 1, 1, 0, 0, :]
            .set(1.0)
        )
        wf = wall_fluxes(
            G_tperp,
            G_tperp,
            cache,
            SimpleNamespace(charge=jnp.asarray([1.0])),
            kpar=1.0,
        )
        np.testing.assert_allclose(
            np.asarray(wf["particle"][:, 0, 0, 0]).real, [0.0, 0.0], atol=1.0e-14
        )
        np.testing.assert_allclose(
            np.asarray(wf["energy"][:, 0, 0, 0]).real, [0.5, -0.5], atol=1.0e-14
        )


def test_open_line_uses_geometry_mirror_derivative() -> None:
    from gkx.geometry import MirrorGeometry

    with jax.enable_x64():
        grid_open = build_spectral_grid(
            GridConfig(
                Nx=1,
                Ny=2,
                Nz=32,
                boundary="open",
                z_min=-1.25 * np.pi,
                z_max=1.25 * np.pi,
            )
        )
        mirror = MirrorGeometry(mirror_ratio=4.0, z0=2.0)
        cache_open = build_linear_cache(
            grid_open,
            mirror,
            LinearParams(hypercollisions_kz=0.0, nu_hyper_m=0.0, kpar_scale=1.0),
            Nl=1,
            Nm=4,
        )
        np.testing.assert_allclose(
            np.asarray(cache_open.bgrad),
            np.asarray(mirror.bgrad(grid_open.z)),
            atol=1.0e-13,
        )


@pytest.mark.parametrize(
    ("mu", "tau", "bessel_ratio"),
    [
        pytest.param(3670.0, 1.0, -np.sqrt(1.0 / 3670.0), id="D-e"),
        pytest.param(1.0 / 3670.0, 1.0, -np.sqrt(3670.0), id="e-D"),
        pytest.param(1836.0, 1.0, -np.sqrt(1.0 / 1836.0), id="H-e"),
        pytest.param(1.0 / 1836.0, 1.0, -np.sqrt(1836.0), id="e-H"),
        pytest.param(3670.0, 0.2, -np.sqrt(5.0 / 3670.0), id="D-e_tau0.2"),
        pytest.param(1836.0 * 184.0, 1.0, -np.sqrt(1.0 / (1836.0 * 184.0)), id="W-e"),
        pytest.param(1.0 / (1836.0 * 184.0), 1.0, -np.sqrt(1836.0 * 184.0), id="e-W"),
        pytest.param(1.0, 1.0, 1.0, id="like"),
    ],
)
def test_three_term_field_identity_matches_dense_and_peak_scales_at_nm32(
    mu: float, tau: float, bessel_ratio: float
) -> None:
    """Three-term anti-diagonal identity matches dense and stays finite in float32 at Nm=32."""

    from gkx.operators.linear.collision_tables import (
        _pair_field_matrices,
        _pair_field_three_term_factors,
        apply_finite_wavelength_field_three_term,
        finite_wavelength_coulomb_pair_three_term_coefficients,
        reconstruct_finite_wavelength_field_matrix,
    )

    dtype = jnp.asarray(0.0).dtype
    tol = by_precision(1.0e-13, 5.0e-6)
    nl, nm = 4, 32
    b_vals = jnp.asarray([0.0, 1.0e-3, 0.5, 5.0, 50.0], dtype=dtype)
    rng = np.random.default_rng(7)
    real_state = jnp.asarray(rng.normal(size=(nl * nm, b_vals.size)), dtype=dtype)
    complex_state = jnp.asarray(
        rng.normal(size=(nl * nm, b_vals.size))
        + 1j * rng.normal(size=(nl * nm, b_vals.size)),
        dtype=jnp.result_type(dtype, jnp.complex64),
    )

    _, weights_f64, _, scale_f64, _ = _pair_field_three_term_factors(
        nl, nm, mu, tau, bessel_ratio
    )
    assert float(np.max(np.abs(scale_f64))) <= 1.0 + 1.0e-15
    assert np.all(np.isfinite(weights_f64.astype(np.float32)))
    assert float(np.max(np.abs(weights_f64))) < 1.0e3

    coeffs, scale, offset = finite_wavelength_coulomb_pair_three_term_coefficients(
        b_vals, nl, nm, mu, tau, bessel_ratio
    )
    assert coeffs.shape == (nm, 3, nl, nl, b_vals.size)
    assert coeffs.dtype == dtype
    assert bool(jnp.all(jnp.isfinite(coeffs)))

    ref = _pair_field_matrices(b_vals, nl, nm, mu, tau, bessel_ratio)
    rec = reconstruct_finite_wavelength_field_matrix(coeffs, scale, offset)
    assert bool(jnp.all(jnp.isfinite(rec)))
    ref_scale = float(jnp.max(jnp.abs(ref)))
    np.testing.assert_allclose(
        np.asarray(rec), np.asarray(ref), rtol=0.0, atol=tol * ref_scale
    )

    for state in (real_state, complex_state):
        got = apply_finite_wavelength_field_three_term(coeffs, scale, offset, state)
        got_jit = jax.jit(apply_finite_wavelength_field_three_term)(
            coeffs, scale, offset, state
        )
        expected = jnp.einsum(
            "ijx,jx->ix", ref, state, precision=jax.lax.Precision.HIGHEST
        )
        out_scale = float(jnp.max(jnp.abs(expected)))
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(expected), rtol=0.0, atol=tol * out_scale
        )
        np.testing.assert_allclose(
            np.asarray(got_jit),
            np.asarray(expected),
            rtol=0.0,
            atol=tol * out_scale,
        )


def test_three_term_field_autodiff_preserves_equal_b_distinct_tangents() -> None:
    """Equal nonzero b values with opposite tangents keep independent JVP and VJP derivatives."""

    from gkx.operators.linear.collision_tables import (
        _pair_field_matrices,
        apply_finite_wavelength_field_three_term,
        apply_finite_wavelength_species_field_three_term,
        finite_wavelength_coulomb_pair_three_term_coefficients,
        finite_wavelength_coulomb_species_matrices,
        finite_wavelength_coulomb_species_three_term_coefficients,
        reconstruct_finite_wavelength_field_matrix,
    )

    dtype = jnp.asarray(0.0).dtype
    ad_tol = by_precision(1.0e-12, 2.0e-5)
    fd_tol = by_precision(1.0e-6, 2.0e-3)
    nl, nm = 3, 6
    b_base = jnp.asarray([0.7, 0.7, 2.3], dtype=dtype) / 3670.0
    tangent = jnp.asarray([1.0, -1.0, 0.25], dtype=dtype)
    out_weights = jnp.asarray([1.3, -2.7, 0.5], dtype=dtype)
    rng = np.random.default_rng(11)
    state = jnp.asarray(rng.normal(size=(nl * nm, 3)), dtype=dtype)
    probe = jnp.asarray(rng.normal(size=(nl * nm, 3)), dtype=dtype)

    mu, tau, ratio = 1.0 / 3670.0, 1.0, -float(np.sqrt(3670.0))

    def dense_apply(b_vec: jnp.ndarray) -> jnp.ndarray:
        mat = _pair_field_matrices(b_vec, nl, nm, mu, tau, ratio)
        return jnp.einsum("ijx,jx->ix", mat, state, precision=jax.lax.Precision.HIGHEST)

    def three_term_apply(b_vec: jnp.ndarray) -> jnp.ndarray:
        coeffs, scale, offset = finite_wavelength_coulomb_pair_three_term_coefficients(
            b_vec, nl, nm, mu, tau, ratio
        )
        return apply_finite_wavelength_field_three_term(coeffs, scale, offset, state)

    def three_term_dense(b_vec: jnp.ndarray) -> jnp.ndarray:
        coeffs, scale, offset = finite_wavelength_coulomb_pair_three_term_coefficients(
            b_vec, nl, nm, mu, tau, ratio
        )
        return reconstruct_finite_wavelength_field_matrix(coeffs, scale, offset)

    primal_ref, jvp_ref = jax.jvp(dense_apply, (b_base,), (tangent,))
    primal_got, jvp_got = jax.jvp(three_term_apply, (b_base,), (tangent,))
    assert float(jnp.max(jnp.abs(primal_ref[:, :2]))) > 1.0e-8
    assert float(jnp.max(jnp.abs(jvp_ref[:, :2]))) > 1.0e-8
    np.testing.assert_allclose(
        np.asarray(primal_got),
        np.asarray(primal_ref),
        rtol=0.0,
        atol=ad_tol * float(jnp.max(jnp.abs(primal_ref))),
    )
    np.testing.assert_allclose(
        np.asarray(jvp_got),
        np.asarray(jvp_ref),
        rtol=0.0,
        atol=ad_tol * float(jnp.max(jnp.abs(jvp_ref))),
    )
    # Equal b points with identical state and opposite tangents must give opposite JVP.
    same_state = jnp.broadcast_to(state[:, :1], (nl * nm, 3))
    same_probe = jnp.broadcast_to(probe[:, :1], (nl * nm, 3))

    def three_term_same_apply(b_vec: jnp.ndarray) -> jnp.ndarray:
        coeffs, scale, offset = finite_wavelength_coulomb_pair_three_term_coefficients(
            b_vec, nl, nm, mu, tau, ratio
        )
        return apply_finite_wavelength_field_three_term(
            coeffs, scale, offset, same_state
        )

    _, jvp_same = jax.jvp(three_term_same_apply, (b_base,), (tangent,))
    assert float(jnp.max(jnp.abs(jvp_same[:, :2]))) > 1.0e-8
    np.testing.assert_allclose(
        np.asarray(jvp_same[:, 0]),
        -np.asarray(jvp_same[:, 1]),
        rtol=0.0,
        atol=ad_tol * float(jnp.max(jnp.abs(jvp_same))),
    )
    _, jvp_mat = jax.jvp(three_term_dense, (b_base,), (tangent,))
    assert float(jnp.max(jnp.abs(jvp_mat[..., :2]))) > 1.0e-8
    np.testing.assert_allclose(
        np.asarray(jvp_mat[..., 0]),
        -np.asarray(jvp_mat[..., 1]),
        rtol=0.0,
        atol=ad_tol * float(jnp.max(jnp.abs(jvp_mat))),
    )

    def loss_ref(b_vec: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(out_weights[None, :] * probe * dense_apply(b_vec))

    def loss_got(b_vec: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(out_weights[None, :] * probe * three_term_apply(b_vec))

    grad_ref = jax.grad(loss_ref)(b_base)
    grad_got = jax.grad(loss_got)(b_base)
    assert float(jnp.min(jnp.abs(grad_ref[:2]))) > 1.0e-8
    np.testing.assert_allclose(
        np.asarray(grad_got),
        np.asarray(grad_ref),
        rtol=0.0,
        atol=ad_tol * float(jnp.max(jnp.abs(grad_ref))),
    )
    # Uniform state/probe at equal b: VJP must split cleanly by out_weights, not merge.

    def split_loss(b_vec: jnp.ndarray) -> jnp.ndarray:
        applied = three_term_same_apply(b_vec)
        return jnp.sum(out_weights[None, :] * same_probe * applied)

    split_grad = np.asarray(jax.grad(split_loss)(b_base))
    assert float(np.min(np.abs(split_grad[:2]))) > 1.0e-8
    np.testing.assert_allclose(
        split_grad[0] / float(out_weights[0]),
        split_grad[1] / float(out_weights[1]),
        rtol=ad_tol,
        atol=ad_tol * float(np.max(np.abs(split_grad))),
    )

    # Central finite difference check on species three-term apply.
    masses = np.asarray([1.0 / 3670.0, 1.0])
    temps = np.asarray([1.0, 1.0])
    charges = np.asarray([-1.0, 1.0])
    rho2 = jnp.asarray(masses * temps / charges**2, dtype=dtype)[:, None]
    freq = jnp.asarray([[1.0, 0.5], [0.2, 0.8]], dtype=dtype)
    sp_state = jnp.asarray(rng.normal(size=(2, nl * nm, 3)), dtype=dtype)
    sp_probe = jnp.asarray(rng.normal(size=(2, nl * nm, 3)), dtype=dtype)

    def sp_loss_tt(kperp2: jnp.ndarray) -> jnp.ndarray:
        b_sp = rho2 * kperp2[None, :]
        c, s, o = finite_wavelength_coulomb_species_three_term_coefficients(
            b_sp, nl, nm, masses, temps, charge=charges
        )
        out = apply_finite_wavelength_species_field_three_term(c, s, o, freq, sp_state)
        return jnp.sum(out_weights[None, None, :] * sp_probe * out)

    def sp_loss_dense(kperp2: jnp.ndarray) -> jnp.ndarray:
        b_sp = rho2 * kperp2[None, :]
        field = finite_wavelength_coulomb_species_matrices(
            b_sp, nl, nm, masses, temps, charge=charges
        )[1]
        out = jnp.einsum(
            "ab,abijx,bjx->aix",
            freq,
            field,
            sp_state,
            precision=jax.lax.Precision.HIGHEST,
        )
        return jnp.sum(out_weights[None, None, :] * sp_probe * out)

    k2 = jnp.asarray([0.7, 0.7, 2.3], dtype=dtype)
    g_tt = np.asarray(jax.grad(sp_loss_tt)(k2))
    g_dense = np.asarray(jax.grad(sp_loss_dense)(k2))
    np.testing.assert_allclose(
        g_tt, g_dense, rtol=0.0, atol=ad_tol * float(np.max(np.abs(g_dense)))
    )
    step = float(by_precision(1.0e-5, 5.0e-3))
    fd = np.empty(3)
    for idx in range(3):
        delta = jnp.zeros(3, dtype=dtype).at[idx].set(step)
        fd[idx] = float(sp_loss_tt(k2 + delta) - sp_loss_tt(k2 - delta)) / (2.0 * step)
    np.testing.assert_allclose(
        g_tt, fd, rtol=fd_tol, atol=fd_tol * float(np.max(np.abs(fd)))
    )


@pytest.mark.parametrize(
    ("nl", "nm", "b_values"),
    [
        pytest.param(1, 1, 0.5, id="scalar_1x1"),
        pytest.param(1, 5, [[0.0, 1.0e4], [1.0, 1.0e9]], id="2d_1x5"),
        pytest.param(3, 1, [0.0, 2.5], id="1d_3x1"),
        pytest.param(2, 5, [0.0, 1.0e-3, 1.0e4, 1.0e9], id="1d_2x5"),
    ],
)
def test_three_term_field_edge_shapes_match_dense(
    nl: int, nm: int, b_values: object
) -> None:
    """Edge resolutions, scalar/2D b, and large b up to 1e9 match dense."""

    from gkx.operators.linear.collision_tables import (
        _pair_field_matrices,
        apply_finite_wavelength_field_three_term,
        finite_wavelength_coulomb_pair_three_term_coefficients,
        reconstruct_finite_wavelength_field_matrix,
    )

    dtype = jnp.asarray(0.0).dtype
    tol = by_precision(1.0e-13, 5.0e-6)
    rng = np.random.default_rng(29)
    b_arr = jnp.asarray(b_values, dtype=dtype)
    mu, tau, ratio = 1.0 / 3670.0, 1.5, -float(np.sqrt(3670.0 / 1.5))

    coeffs, scale, offset = finite_wavelength_coulomb_pair_three_term_coefficients(
        b_arr, nl, nm, mu, tau, ratio
    )
    ref = _pair_field_matrices(b_arr, nl, nm, mu, tau, ratio)
    rec = reconstruct_finite_wavelength_field_matrix(coeffs, scale, offset)
    assert rec.shape == ref.shape
    ref_scale = max(float(jnp.max(jnp.abs(ref))), 1.0e-30)
    np.testing.assert_allclose(
        np.asarray(rec), np.asarray(ref), rtol=0.0, atol=tol * ref_scale
    )
    st = jnp.asarray(rng.normal(size=(nl * nm,) + b_arr.shape), dtype=dtype)
    got = apply_finite_wavelength_field_three_term(coeffs, scale, offset, st)
    exp = jnp.einsum("ij...,j...->i...", ref, st, precision=jax.lax.Precision.HIGHEST)
    exp_scale = max(float(jnp.max(jnp.abs(exp))), 1.0e-30)
    np.testing.assert_allclose(
        np.asarray(got), np.asarray(exp), rtol=0.0, atol=tol * exp_scale
    )


def test_three_term_field_large_b_mixed_precision_and_validation() -> None:
    """Like-species b=1e9, mixed-precision scan promotion, and input validation."""

    from gkx.operators.linear.collision_tables import (
        _pair_field_matrices,
        apply_finite_wavelength_field_three_term,
        apply_finite_wavelength_species_field_three_term,
        finite_wavelength_coulomb_pair_three_term_coefficients,
        reconstruct_finite_wavelength_field_matrix,
    )

    dtype = jnp.asarray(0.0).dtype
    tol = by_precision(1.0e-13, 5.0e-6)
    rng = np.random.default_rng(29)

    # Non-vanishing large-b check (like species at b = 1e9).
    b_huge = jnp.asarray([1.0e9], dtype=dtype)
    c_like, s_like, o_like = finite_wavelength_coulomb_pair_three_term_coefficients(
        b_huge, 2, 5, 1.0, 1.0, 1.0
    )
    ref_like = _pair_field_matrices(b_huge, 2, 5, 1.0, 1.0, 1.0)
    like_scale = float(jnp.max(jnp.abs(ref_like)))
    assert like_scale > 1.0e-3
    rec_like = reconstruct_finite_wavelength_field_matrix(c_like, s_like, o_like)
    np.testing.assert_allclose(
        np.asarray(rec_like), np.asarray(ref_like), rtol=0.0, atol=tol * like_scale
    )

    # Mixed-precision scan carry promotion: float64 factors with complex64 state.
    if dtype == jnp.float64:
        st_c64 = jnp.asarray(
            rng.normal(size=(10, 1)) + 1j * rng.normal(size=(10, 1)),
            dtype=jnp.complex64,
        )
        got_mix = apply_finite_wavelength_field_three_term(
            c_like, s_like, o_like, st_c64
        )
        ref_mix = apply_finite_wavelength_field_three_term(
            c_like, s_like, o_like, st_c64.astype(jnp.complex128)
        )
        assert got_mix.dtype == jnp.complex128
        np.testing.assert_allclose(
            np.asarray(got_mix),
            np.asarray(ref_mix),
            rtol=0.0,
            atol=1.0e-13 * float(jnp.max(jnp.abs(ref_mix))),
        )
        sp_c = c_like[None, None]
        sp_s = s_like[None, None]
        sp_o = o_like[None, None]
        sp_f = jnp.ones((1, 1), dtype=jnp.float64)
        got_sp = apply_finite_wavelength_species_field_three_term(
            sp_c, sp_s, sp_o, sp_f, st_c64[None]
        )
        ref_sp = apply_finite_wavelength_species_field_three_term(
            sp_c, sp_s, sp_o, sp_f, st_c64[None].astype(jnp.complex128)
        )
        assert got_sp.dtype == jnp.complex128
        np.testing.assert_allclose(
            np.asarray(got_sp),
            np.asarray(ref_sp),
            rtol=0.0,
            atol=1.0e-13 * float(jnp.max(jnp.abs(ref_sp))),
        )

    with pytest.raises(ValueError, match="positive"):
        finite_wavelength_coulomb_pair_three_term_coefficients(jnp.zeros(1), 0, 4)
    with pytest.raises(ValueError, match="mass_ratio"):
        finite_wavelength_coulomb_pair_three_term_coefficients(
            jnp.zeros(1), 2, 4, mass_ratio=-1.0
        )
    with pytest.raises(ValueError, match="state must have shape"):
        c, s, o = finite_wavelength_coulomb_pair_three_term_coefficients(
            jnp.zeros(2), 2, 4
        )
        apply_finite_wavelength_field_three_term(c, s, o, jnp.zeros((8, 3)))
    with pytest.raises(ValueError, match="pair_frequency"):
        apply_finite_wavelength_species_field_three_term(
            jnp.zeros((2, 2, 4, 3, 2, 2, 3)),
            jnp.zeros((2, 2, 4, 4)),
            jnp.zeros((2, 2, 4, 4)),
            jnp.zeros((1, 1)),
            jnp.zeros((2, 8, 3)),
        )
