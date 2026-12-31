"""Core nonlinear solver, RHS, and diagnostic-state tests."""

from __future__ import annotations

from dataclasses import replace
from gkx.config import CycloneBaseCase, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.operators.fluxes import heat_flux_total
from gkx.operators.moments import fieldline_quadrature_weights
from gkx.geometry import SAlphaGeometry, ensure_flux_tube_geometry_data
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.linked import (
    linked_cover_mask_from_cache,
    mask_supplied_state,
)
from gkx.operators.linear.params import LinearParams
from gkx.operators.nonlinear.diagnostic_state import (
    NonlinearDiagnosticKernels,
    compute_nonlinear_diagnostic_tuple,
    make_nonlinear_diagnostic_tuple_fn,
)
from gkx.operators.nonlinear.collisions import collision_rate_bound
from gkx.operators.nonlinear.policies import build_nonlinear_imex_operator
from gkx.operators.nonlinear.projection import _make_compressed_real_fft_projector
from gkx.operators.nonlinear.rhs import (
    nonlinear_rhs_cached_impl,
)
from gkx.solvers.nonlinear.diagnostics import (
    integrate_nonlinear_explicit_diagnostics,
    integrate_nonlinear_explicit_diagnostics_state,
    prepare_nonlinear_explicit_diagnostics,
)
from gkx.solvers.nonlinear.diagnostics import (
    ADJOINT_MEMORY_BUDGET_BYTES,
    integrate_nonlinear,
    integrate_nonlinear_cached,
    integrate_nonlinear_imex_cached,
    nonlinear_rhs_cached,
)
from gkx.solvers.nonlinear.transport_window import nonlinear_heat_flux_window
from gkx.solvers.time_explicit import _linear_frequency_bound
from solvax import KrylovSolution
from gkx.terms.config import FieldState
from gkx.terms.config import TermConfig
from types import SimpleNamespace
import warnings
import jax
import jax.numpy as jnp
import numpy as np
import pytest

requires_jax_07 = pytest.mark.skipif(
    jax.__version_info__ < (0, 7),
    reason=(
        "jax 0.6 does not prune the unused diagnostics from the scan adjoint, "
        "whose NaN derivatives then reach the state gradient"
    ),
)


def test_integrate_nonlinear_checkpoint_runs():
    """Checkpointed nonlinear integration should run on a tiny grid."""
    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=1.0)
    _, fields_t = integrate_nonlinear(
        G,
        grid,
        geom,
        params,
        dt=0.1,
        steps=2,
        method="rk4",
        terms=terms,
        checkpoint=True,
    )
    assert fields_t.phi.shape[0] == 2


def test_explicit_nonlinear_integrator_applies_custom_collision_each_step():
    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G0 = jnp.ones((1, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64)

    class DragCollision:
        def apply(self, context):
            return -3.0 * context.distribution

    terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.25,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        nonlinear=0.0,
        apar=0.0,
        bpar=0.0,
    )
    G_final = integrate_nonlinear(
        G0,
        grid,
        geom,
        params,
        dt=0.1,
        steps=2,
        method="rk2",
        terms=terms,
        compressed_real_fft=False,
        return_fields=False,
        collision_operator=DragCollision(),
    )
    np.testing.assert_allclose(
        np.asarray(G_final), (1 - 0.075 + 0.075**2 / 2) ** 2, atol=1.0e-6
    )


@pytest.mark.parametrize("checkpoint", [False, True])
def test_nonlinear_imex_state_gradient_matches_finite_difference(
    checkpoint: bool,
) -> None:
    """Implicit GMRES VJPs should differentiate the solved system, not iterations."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    direction = jnp.ones(
        (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64
    ) * jnp.asarray(1.0e-7, dtype=jnp.complex64)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
    terms = TermConfig(nonlinear=0.0)
    operator = build_nonlinear_imex_operator(
        direction,
        cache,
        params,
        dt=0.05,
        terms=terms,
        implicit_preconditioner="damping",
    )

    def final_energy(scale: jnp.ndarray) -> jnp.ndarray:
        final_state, _fields = integrate_nonlinear_imex_cached(
            scale * direction,
            cache,
            params,
            dt=0.05,
            steps=2,
            terms=terms,
            implicit_operator=operator,
            implicit_maxiter=20,
            checkpoint=checkpoint,
        )
        return jnp.real(jnp.vdot(final_state, final_state))

    value, gradient = jax.value_and_grad(final_energy)(jnp.asarray(1.0))
    step = jnp.asarray(1.0e-2)
    centered_fd = (final_energy(1.0 + step) - final_energy(1.0 - step)) / (2 * step)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=5.0e-2, atol=1.0e-16
    )


@pytest.mark.parametrize(
    ("name", "used"),
    [(None, "diag"), ("auto", "diag"), (" Auto ", "diag"), ("pas", "pas")],
)
def test_nonlinear_imex_unset_and_auto_preconditioner_are_diagonal(name, used) -> None:
    """Nonlinear IMEX keeps the diagonal for unset and ``auto`` in any case and
    padding, as the linear resolver reads it (the Hermite line measured slower
    there); a named preconditioner passes through."""

    seen = []

    def build(*args):
        seen.append(args[-1])
        return jnp.zeros(1), (1,), 1, 0.1, None, None, False

    build_nonlinear_imex_operator(
        None,
        None,
        None,
        0.1,
        implicit_preconditioner=name,
        build_implicit_operator_fn=build,
    )
    assert seen == [used]


@pytest.mark.parametrize("preconditioner", ["damping", "hermite-line"])
def test_nonlinear_imex_parameter_gradient_rebuilds_operator(preconditioner) -> None:
    """Implicit VJPs should include parameter dependence of the matrix operator,
    whichever preconditioner (the factored Hermite line included) the solve uses."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    base_params = LinearParams()
    initial_state = jnp.ones(
        (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64
    ) * jnp.asarray(1.0e-7, dtype=jnp.complex64)
    terms = TermConfig(nonlinear=0.0)

    def final_energy(rlt: jnp.ndarray) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
        operator = build_nonlinear_imex_operator(
            initial_state,
            cache,
            params,
            dt=0.05,
            terms=terms,
            implicit_preconditioner=preconditioner,
        )
        final_state, _fields = integrate_nonlinear_imex_cached(
            initial_state,
            cache,
            params,
            dt=0.05,
            steps=2,
            terms=terms,
            implicit_operator=operator,
            implicit_maxiter=20,
        )
        return jnp.real(jnp.vdot(final_state, final_state))

    value, gradient = jax.value_and_grad(final_energy)(jnp.asarray(6.9))
    step = jnp.asarray(0.05)
    centered_fd = (final_energy(6.9 + step) - final_energy(6.9 - step)) / (2 * step)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=2.0e-2, atol=1.0e-16
    )


def test_nonlinear_imex_heat_flux_gradient_matches_finite_difference() -> None:
    """Implicit VJPs should differentiate a physical endpoint heat flux."""

    # The integration runs with ``compressed_real_fft=False``, and the
    # full-complex bracket is defined on the two-sided ky axis only.
    grid_cfg = GridConfig(Nx=2, Ny=4, Nz=4, Lx=6.0, Ly=6.0, ky_layout="full")
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    base_params = LinearParams()
    initial_state = jnp.zeros(
        (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64
    )
    profile = 1.0e-3 * (1.0 + 0.2 * jnp.cos(grid.z))
    initial_state = initial_state.at[0, 0, 1, 0, :].set(
        profile * (1.0 + 0.35j * jnp.sin(grid.z))
    )
    initial_state = initial_state.at[1, 0, 1, 0, :].set(profile * (0.2 + 0.4j))
    terms = TermConfig(nonlinear=1.0)
    _volume_factor, flux_factor = fieldline_quadrature_weights(geom, grid)

    def endpoint_heat_flux(rlt: jnp.ndarray, tolerance: float) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
        operator = build_nonlinear_imex_operator(
            initial_state,
            cache,
            params,
            dt=0.02,
            terms=terms,
            implicit_preconditioner="damping",
        )
        final_state, fields = integrate_nonlinear_imex_cached(
            initial_state,
            cache,
            params,
            dt=0.02,
            steps=3,
            terms=terms,
            implicit_operator=operator,
            implicit_preconditioner="damping",
            implicit_tol=tolerance,
            implicit_maxiter=30,
            compressed_real_fft=False,
        )
        return heat_flux_total(
            final_state,
            fields.phi[-1],
            fields.apar[-1],
            fields.bpar[-1],
            cache,
            grid,
            params,
            flux_factor,
        )

    rlt = jnp.asarray(6.9)
    value, gradient = jax.value_and_grad(endpoint_heat_flux, argnums=0)(rlt, 1.0e-6)
    step = jnp.asarray(0.05)
    centered_fd = (
        endpoint_heat_flux(rlt + step, 1.0e-6) - endpoint_heat_flux(rlt - step, 1.0e-6)
    ) / (2 * step)
    tight_gradient = jax.grad(endpoint_heat_flux, argnums=0)(rlt, 1.0e-7)

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(value) != 0.0
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=2.0e-2, atol=1.0e-13
    )
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(tight_gradient), rtol=2.0e-3, atol=1.0e-13
    )


def test_integrate_nonlinear_explicit_diagnostics_shapes():
    """Nonlinear diagnostics should return time-series arrays."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=0.0)
    t, diag = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.1,
        steps=3,
        method="sspx3",
        terms=terms,
    )
    assert t.shape[0] == 3
    assert diag.energy_t.shape[0] == 3
    assert diag.heat_flux_species_t is not None
    assert diag.particle_flux_species_t is not None
    assert np.asarray(diag.heat_flux_species_t).shape == (3, 1)
    assert np.asarray(diag.particle_flux_species_t).shape == (3, 1)
    assert np.isfinite(np.asarray(diag.dt_mean))
    assert np.isfinite(np.asarray(diag.dt_t)).all()


def test_adaptive_chunk_compile_cache_matches_fresh_compile_bitwise():
    """Chunked adaptive runs reuse one graph; the horizon is an operand.

    A shorter chunk runs the longer cached scan with its last steps skipped.
    """

    cfg = CycloneBaseCase(grid=GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    state = jnp.full((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), 1.0e-3 + 0j)
    kwargs = dict(
        dt=0.1,
        steps=3,
        method="rk3",
        fixed_dt=False,
        dt_max=0.1,
        terms=TermConfig(nonlinear=0.0),
        resolved_diagnostics=False,
    )
    cache: dict = {}
    for horizon, steps in ((None, 3), (0.25, 3), (0.15, 3), (0.25, 2)):
        kwargs["steps"] = steps
        fresh = integrate_nonlinear_explicit_diagnostics_state(
            state, grid, geom, LinearParams(), time_horizon=horizon, **kwargs
        )
        cached = integrate_nonlinear_explicit_diagnostics_state(
            state,
            grid,
            geom,
            LinearParams(),
            time_horizon=horizon,
            compile_cache=cache,
            **kwargs,
        )
        t_a, diag_a, g_a, f_a = fresh
        t_b, diag_b, g_b, f_b = cached
        pairs = [(t_a, t_b), (g_a, g_b), (f_a.phi, f_b.phi)]
        pairs += [
            (getattr(diag_a, k), getattr(diag_b, k))
            for k in ("t", "dt_t", "Wg_t", "heat_flux_t")
        ]
        for a, b in pairs:
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # One entry without a horizon, one shared by both horizons and lengths.
    assert len(cache) == 2


def test_nonlinear_diagnostics_honors_time_horizon():
    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    state = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))

    t, diag, _state, _fields = integrate_nonlinear_explicit_diagnostics_state(
        state,
        grid,
        geom,
        LinearParams(),
        dt=0.1,
        steps=4,
        method="rk2",
        terms=TermConfig(nonlinear=0.0),
        time_horizon=0.25,
        resolved_diagnostics=False,
    )

    # The step that crosses the horizon is taken whole (as in GX), so a restart
    # from this state continues the run without a shortened step; then it stops.
    np.testing.assert_allclose(np.asarray(t), [0.1, 0.2, 0.3, 0.3])
    np.testing.assert_allclose(np.asarray(diag.dt_t), [0.1, 0.1, 0.1, 0.0])


def test_prepared_nonlinear_diagnostics_preserves_adaptive_default_path():
    """Default adaptive runs keep static CFL setup outside traced overrides."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    state = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    prepared = prepare_nonlinear_explicit_diagnostics(
        state,
        grid,
        geom,
        params,
        dt=0.01,
        steps=2,
        method="rk2",
        terms=TermConfig(nonlinear=0.0),
        fixed_dt=False,
        resolved_diagnostics=False,
    )

    final_state, diagnostics, _dt, _fields = prepared.run()
    assert bool(jnp.all(jnp.isfinite(final_state)))
    assert bool(jnp.all(jnp.isfinite(diagnostics.dt_t)))
    with pytest.raises(ValueError, match="require fixed_dt=True"):
        prepared.run_arrays(cache=prepared.cache, params=params)


def test_prepared_nonlinear_arrays_support_reverse_mode_state_gradients():
    """The raw prepared scan should remain differentiable through time stepping."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    direction = jnp.ones((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz)) * 1.0e-7
    prepared = prepare_nonlinear_explicit_diagnostics(
        direction,
        grid,
        geom,
        params,
        dt=0.02,
        steps=2,
        method="rk2",
        terms=TermConfig(nonlinear=0.0),
        resolved_diagnostics=False,
    )

    def final_energy(scale: jnp.ndarray) -> jnp.ndarray:
        final_state, _diagnostics, _fields = prepared.run_arrays(scale * direction)
        return jnp.real(jnp.vdot(final_state, final_state))

    value, gradient = jax.value_and_grad(final_energy)(jnp.asarray(1.0))
    eps = jnp.asarray(1.0e-2)
    centered_fd = (final_energy(1.0 + eps) - final_energy(1.0 - eps)) / (2.0 * eps)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(value) > 0.0
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=2.0e-2, atol=1.0e-16
    )


def test_prepared_nonlinear_arrays_accept_matched_dynamic_cache_and_params():
    """A prepared scan should differentiate through a rebuilt parameter cache."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    base_params = LinearParams()
    state = jnp.ones((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz)) * 1.0e-7
    prepared = prepare_nonlinear_explicit_diagnostics(
        state,
        grid,
        geom,
        base_params,
        dt=0.01,
        steps=2,
        method="rk2",
        terms=TermConfig(nonlinear=0.0),
        resolved_diagnostics=False,
    )

    def final_energy(rlt: jnp.ndarray) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
        final_state, _diagnostics, _fields = prepared.run_arrays(
            cache=cache, params=params
        )
        return jnp.real(jnp.vdot(final_state, final_state))

    value, gradient = jax.value_and_grad(final_energy)(jnp.asarray(6.9))
    step = jnp.asarray(1.0e-2)
    centered_fd = (final_energy(6.9 + step) - final_energy(6.9 - step)) / (2 * step)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=5.0e-2, atol=1.0e-16
    )
    with pytest.raises(ValueError, match="supplied together"):
        prepared.run_arrays(params=base_params)


def test_block_checkpointed_nonlinear_heat_flux_gradient_matches_finite_difference():
    """The bounded-memory adjoint must differentiate the physical heat flux."""

    # The window is integrated with ``compressed_real_fft=False``, and that
    # bracket refuses a grid that stores only the ky >= 0 half.
    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0, ky_layout="full")
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    base_params = LinearParams()
    state = jnp.zeros(
        (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64
    )
    profile = 1.0e-4 * (1.0 + 0.2 * jnp.cos(grid.z))
    state = state.at[0, 0, 1, 0, :].set(profile + 0.3j * profile * jnp.sin(grid.z))
    state = state.at[0, 1, 1, 0, :].set(0.25j * profile)
    state = state.at[0, 0, 1, 1, :].set((0.2 - 0.1j) * profile)
    terms = TermConfig(nonlinear=1.0)

    def mean_heat_flux(rlt: jnp.ndarray, checkpoint: bool = True) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        return nonlinear_heat_flux_window(
            state,
            grid,
            geom,
            params,
            dt=0.01,
            steps=11,
            method="rk2",
            tail_steps=7,
            terms=terms,
            checkpoint=checkpoint,
            compressed_real_fft=False,
        )

    point = jnp.asarray(6.9)
    value, gradient = jax.value_and_grad(mean_heat_flux)(point)
    plain = jax.value_and_grad(lambda value: mean_heat_flux(value, False))(point)
    step = jnp.asarray(1.0e-2)
    centered_fd = (mean_heat_flux(point + step) - mean_heat_flux(point - step)) / (
        2 * step
    )

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray((value, gradient)), np.asarray(plain), rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=5.0e-2, atol=1.0e-16
    )


@pytest.mark.slow
@pytest.mark.parametrize("ky_layout", ["full", "half"])
def test_block_only_adjoint_schedule_keeps_the_window_gradient(ky_layout: str):
    """Dropping the inner remat changes cost, not the value or either gradient.

    The block-only schedule (default budget) is compared with the nested one
    (budget ``None``) for the value, ``d/d tprim`` and a geometry direction (the
    drift profiles), and both derivatives are checked against centered finite
    differences, on both ``ky`` layouts with the compressed real-FFT bracket
    and rk3, and vmapped over two tubes. The budget fallback is pinned in
    ``tests/unit/solvers/test_time_integrators.py``.
    """

    from gkx.core_ky_layout import FULL, HALF, to_half

    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(
        cfg.grid, ky_layout=FULL if ky_layout == "full" else HALF
    )
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    x64 = bool(jax.config.jax_enable_x64)
    state = jnp.zeros(
        (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz),
        dtype=jnp.complex128 if x64 else jnp.complex64,
    )
    profile = 1.0e-4 * (1.0 + 0.2 * jnp.cos(grid.z))
    state = state.at[0, 0, 1, 0, :].set(profile + 0.3j * profile * jnp.sin(grid.z))
    state = state.at[0, 1, 1, 0, :].set(0.25j * profile)
    state = state.at[0, 0, 1, 1, :].set((0.2 - 0.1j) * profile)
    if ky_layout == "half":
        state = to_half(state, ny_full=cfg.grid.Ny)
    terms = TermConfig(nonlinear=1.0)

    def window(rlt, drift_scale, budget):
        scaled = replace(
            geom,
            gb_profile=geom.gb_profile * drift_scale,
            cv_profile=geom.cv_profile * drift_scale,
        )
        return nonlinear_heat_flux_window(
            state,
            grid,
            scaled,
            replace(LinearParams(), tprim=rlt),
            dt=0.01,
            steps=11,
            method="rk3",
            tail_steps=7,
            terms=terms,
            adjoint_memory_budget_bytes=budget,
        )

    point = (jnp.asarray(6.9), jnp.asarray(1.0))

    def value_and_both(budget):
        value, grads = jax.value_and_grad(
            lambda rlt, scale: window(rlt, scale, budget), argnums=(0, 1)
        )(*point)
        return np.asarray([value, *grads])

    block = value_and_both(ADJOINT_MEMORY_BUDGET_BYTES)
    nested = value_and_both(None)
    assert np.all(np.isfinite(block)) and np.all(block[1:] != 0.0)
    np.testing.assert_allclose(block, nested, rtol=1.0e-12 if x64 else 1.0e-6)

    h = 1.0e-2
    fd_tprim = (
        window(point[0] + h, point[1], None) - window(point[0] - h, point[1], None)
    ) / (2 * h)
    fd_geom = (
        window(point[0], point[1] + h, None) - window(point[0], point[1] - h, None)
    ) / (2 * h)
    np.testing.assert_allclose(block[1], float(fd_tprim), rtol=5.0e-2)
    np.testing.assert_allclose(block[2], float(fd_geom), rtol=5.0e-2)

    # Multi-tube objectives (plan F.5 step 2) are a vmap over tube geometry.
    tubes = jax.vmap(
        jax.value_and_grad(
            lambda rlt, scale: window(rlt, scale, ADJOINT_MEMORY_BUDGET_BYTES), (0, 1)
        ),
        in_axes=(None, 0),
    )(point[0], jnp.asarray([1.0, 1.02]))
    np.testing.assert_allclose(
        [tubes[0][0], tubes[1][0][0], tubes[1][1][0]], block, rtol=1.0e-5
    )


@requires_jax_07
@pytest.mark.parametrize("checkpoint", [False, True])
def test_prepared_nonlinear_arrays_differentiate_dynamic_geometry(
    checkpoint: bool,
) -> None:
    """Curvature-profile derivatives should cross the prepared scan boundary."""

    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    analytic_geometry = SAlphaGeometry.from_config(cfg.geometry)
    geometry = ensure_flux_tube_geometry_data(analytic_geometry, grid.z)
    params = LinearParams()
    state = jnp.zeros(
        (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64
    )
    profile = 1.0e-4 * (1.0 + 0.2 * jnp.cos(grid.z))
    state = state.at[0, 0, 1, 0, :].set(profile + 0.3j * profile * jnp.sin(grid.z))
    state = state.at[0, 1, 1, 0, :].set(0.25j * profile)
    prepared = prepare_nonlinear_explicit_diagnostics(
        state,
        grid,
        geometry,
        params,
        dt=0.02,
        steps=3,
        method="rk2",
        checkpoint=checkpoint,
        terms=TermConfig(nonlinear=0.0),
        resolved_diagnostics=False,
    )

    def final_mode_projection(curvature_scale: jnp.ndarray) -> jnp.ndarray:
        dynamic_geometry = replace(
            geometry,
            cv_profile=curvature_scale * geometry.cv_profile,
            gb_profile=curvature_scale * geometry.gb_profile,
            cv0_profile=curvature_scale * geometry.cv0_profile,
            gb0_profile=curvature_scale * geometry.gb0_profile,
        )
        cache = build_linear_cache(grid, dynamic_geometry, params, Nl=2, Nm=2)
        final_state, _diagnostics, _fields = prepared.run_arrays(
            geometry=dynamic_geometry,
            cache=cache,
            params=params,
        )
        return jnp.real(final_state[0, 0, 1, 0, 1]) + 0.37 * jnp.imag(
            final_state[0, 0, 1, 0, 2]
        )

    value, gradient = jax.value_and_grad(final_mode_projection)(jnp.asarray(1.0))
    step = jnp.asarray(1.0e-2)
    centered_fd = (
        final_mode_projection(1.0 + step) - final_mode_projection(1.0 - step)
    ) / (2 * step)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=5.0e-2, atol=1.0e-16
    )
    with pytest.raises(ValueError, match="dynamic geometry requires"):
        prepared.run_arrays(geometry=geometry)


def test_integrate_nonlinear_imex_diagnostics_shapes():
    """IMEX nonlinear diagnostics should return time-series arrays."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=0.0)
    t, diag = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.05,
        steps=2,
        method="imex",
        terms=terms,
    )
    assert t.shape[0] == 2
    assert diag.energy_t.shape[0] == 2
    assert diag.heat_flux_species_t is not None
    assert diag.particle_flux_species_t is not None
    assert np.asarray(diag.heat_flux_species_t).shape == (2, 1)
    assert np.asarray(diag.particle_flux_species_t).shape == (2, 1)


def test_integrate_nonlinear_collision_split_sts():
    """Collision split with STS scheme should run and remain finite."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=0.0, collisions=1.0)
    _t, diag = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.05,
        steps=1,
        method="rk2",
        terms=terms,
        collision_split=True,
        collision_scheme="sts",
    )
    assert np.isfinite(np.asarray(diag.Wg_t)).all()


def test_nonlinear_split_applies_conserving_collisions_once_per_step():
    """The split applies the whole collision operator, corrections included, once."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(nu=0.2)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=2)
    G = jnp.asarray(
        np.linspace(
            1.0, 1.0 + 2 * 2 * 2 * 2 * 4 - 1, 2 * 2 * 2 * 2 * 4, dtype=np.float32
        ).reshape(2, 2, 2, 2, 4),
        dtype=jnp.complex64,
    )
    terms = TermConfig(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=1.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        nonlinear=0.0,
        apar=0.0,
        bpar=0.0,
    )

    _t, _diag, G_final, _fields = integrate_nonlinear_explicit_diagnostics_state(
        G,
        grid,
        geom,
        params,
        dt=0.05,
        steps=1,
        method="rk3",
        cache=cache,
        terms=terms,
        collision_split=True,
    )

    expected = G + 0.05 * nonlinear_rhs_cached(G, cache, params, terms)[0]
    np.testing.assert_allclose(
        np.asarray(G_final), np.asarray(expected), rtol=1.0e-5, atol=1.0e-5
    )


def _collision_only_setup(nu: float):
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(nu=nu)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=4)
    G = jnp.ones((2, 4, 2, 2, 4), dtype=jnp.complex64)
    off = dict.fromkeys(TermConfig.__dataclass_fields__, 0.0)
    terms = TermConfig(**{**off, "collisions": 1.0})
    return grid, geom, params, cache, G, terms


def test_collision_rate_bound_finds_the_largest_eigenvalue():
    """Power iteration on a diagonal operator with spectrum -1..-5 (plus nothing)."""

    diag = -jnp.arange(1.0, 6.0)
    like = jnp.ones((5,), dtype=jnp.complex64)
    rate = collision_rate_bound(lambda v: diag * v, like)
    assert 5.0 <= rate <= 1.3 * 5.0
    assert collision_rate_bound(lambda v: 0.0 * v, like) == 0.0


@pytest.mark.parametrize("split", [False, True])
def test_adaptive_step_stays_inside_the_collision_limit(split):
    """Strong collisions cap the step at 1 / rate, in the stages or split."""

    grid, geom, params, cache, G, terms = _collision_only_setup(nu=40.0)
    t, _diag, G_final, _ = integrate_nonlinear_explicit_diagnostics_state(
        G, grid, geom, params, dt=0.1, steps=4, method="rk4", cache=cache,
        terms=terms, fixed_dt=False, collision_split=split,
    )  # fmt: skip
    rate = collision_rate_bound(
        lambda v: nonlinear_rhs_cached(v, cache, params, terms)[0], G
    )
    dts = np.diff(np.concatenate([[0.0], np.asarray(t)]))
    assert rate * 0.1 > 1.0  # the unguarded step would be outside the cap
    assert np.all(dts <= 1.0 / rate * (1 + 1e-5))
    assert np.isfinite(np.asarray(G_final)).all()
    assert np.linalg.norm(G_final) < np.linalg.norm(G)


def test_rk4_pi_without_dt_max_still_obeys_the_collision_limit():
    """An unset dt_max does not lift the collision bound of the step."""

    grid, geom, params, cache, G, terms = _collision_only_setup(nu=40.0)
    t, _diag, G_final, _ = integrate_nonlinear_explicit_diagnostics_state(
        G, grid, geom, params, dt=0.1, steps=4, method="rk4-pi", cache=cache,
        terms=terms, fixed_dt=False,
    )  # fmt: skip
    rate = collision_rate_bound(
        lambda v: nonlinear_rhs_cached(v, cache, params, terms)[0], G
    )
    dts = np.diff(np.concatenate([[0.0], np.asarray(t)]))
    assert np.all(dts <= 1.0 / rate * (1 + 1e-5))
    assert np.isfinite(np.asarray(G_final)).all()


def test_collision_split_fixed_step_over_the_euler_limit_is_refused():
    """The stages carry collisions at any fixed step; the opt-in split refuses."""

    grid, geom, params, cache, G, terms = _collision_only_setup(nu=40.0)
    kw = dict(dt=0.1, steps=1, method="rk4", cache=cache, terms=terms, fixed_dt=True)
    _t, _d, G_stage, _ = integrate_nonlinear_explicit_diagnostics_state(
        G, grid, geom, params, **kw
    )
    assert np.isfinite(np.asarray(G_stage)).all()
    with pytest.raises(ValueError, match="forward Euler"):
        integrate_nonlinear_explicit_diagnostics_state(
            G, grid, geom, params, collision_split=True, **kw
        )


def test_collision_split_without_collisions_is_unchanged():
    """nu = 0 leaves the state unchanged, split or not."""

    grid, geom, params, cache, G, terms = _collision_only_setup(nu=0.0)
    _t, _d, G_out, _ = integrate_nonlinear_explicit_diagnostics_state(
        G, grid, geom, params, dt=0.1, steps=2, method="rk4", cache=cache,
        terms=terms, fixed_dt=True, collision_split=True,
    )  # fmt: skip
    np.testing.assert_allclose(np.asarray(G_out), np.asarray(G))


def _collision_case(model: str, *, nu=0.2, nl=2, nm=4, n=2, nz=4, **terms):
    """A small cache, a random state and a collision-only ``TermConfig``."""

    grid = build_spectral_grid(GridConfig(Nx=n, Ny=n, Nz=nz, Lx=6.0, Ly=6.0))
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(nu=nu, collision_model=model)
    cache = build_linear_cache(grid, geom, params, Nl=nl, Nm=nm)
    rng = np.random.default_rng(3)
    shape = (nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    G = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    off = dict.fromkeys(TermConfig.__dataclass_fields__, 0.0)
    return params, cache, G, TermConfig(**{**off, "collisions": 1.0, **terms})


@pytest.mark.parametrize("model", ["dougherty", "landau"])
@pytest.mark.parametrize("fields", [{}, {"apar": 1.0, "bpar": 1.0}])
def test_collision_only_rhs_equals_the_full_assembly_with_other_terms_off(
    model, fields
):
    """The once-per-step collision update is the collision term of the full RHS."""

    from gkx.terms.assembly import assemble_rhs_cached

    params, cache, G, terms = _collision_case(model, **fields)
    expected = nonlinear_rhs_cached(G, cache, params, terms)[0]
    got = assemble_rhs_cached(G, cache, params, terms=terms, collisions_only=True)[0]
    assert got.shape == G.shape and got.dtype == G.dtype
    scale = float(jnp.abs(expected).max())
    assert scale > 0.0
    tol = 1e-12 if G.dtype == jnp.complex128 else 1e-5
    assert float(jnp.abs(got - expected).max()) <= tol * scale


def test_collision_only_rhs_conserves_density_momentum_and_energy():
    """At ky = kx = 0 with no field response the update has no density, momentum or energy rate."""

    from gkx.operators.linear.dissipation import collision_invariant_rates
    from gkx.terms.assembly import assemble_rhs_cached

    params, cache, G, terms = _collision_case("dougherty", nl=3, nm=5)
    G = G.at[:, 0].set(0.0)  # no density moment: phi = 0 and H = G
    dC = assemble_rhs_cached(G, cache, params, terms=terms, collisions_only=True)[0]
    zonal = dC[:, :, :1, :1, :]
    assert float(jnp.abs(zonal).max()) > 0.0
    for rate in collision_invariant_rates(zonal):
        assert float(jnp.abs(rate).max()) <= 1e-6 * float(jnp.abs(zonal).max())


def test_explicit_collision_split_matches_full_rhs_and_preserves_zonal_moments():
    from gkx.operators.linear.dissipation import collision_invariant_rates
    from gkx.solvers.nonlinear.diagnostics import _explicit_collision_split_fn

    # Keep ky index 1 inside the dealiased band for the external potential.
    params, cache, template, terms = _collision_case("dougherty", n=4)
    G = jnp.zeros_like(template)
    for ell, m, value in (
        (0, 0, 0.3),
        (0, 1, -0.2),
        (0, 2, 0.4),
        (1, 0, -0.1),
        (0, 3, 0.5),
    ):
        G = G.at[ell, m, :2, 0, :].set(value)
    external_phi = jnp.zeros_like(G[0, 0]).at[1, 0, :].set(0.2)
    rhs, _ = nonlinear_rhs_cached(G, cache, params, terms, external_phi=external_phi)
    unforced_rhs, _ = nonlinear_rhs_cached(G, cache, params, terms)
    assert float(jnp.max(jnp.abs(rhs - unforced_rhs))) > 1e-5
    apply_split = _explicit_collision_split_fn(terms, cache, params, external_phi)

    np.testing.assert_array_equal(apply_split(G, None, 0.0, "implicit"), G)
    dt = 0.05
    full_step = apply_split(G, None, dt, "implicit")
    half_step = apply_split(G, None, dt / 2, "implicit")
    atol = 1e-12 if G.dtype == jnp.complex128 else 2e-7
    np.testing.assert_allclose(full_step, G + dt * rhs, rtol=0, atol=atol)
    np.testing.assert_allclose(half_step, G + (dt / 2) * rhs, rtol=0, atol=atol)
    increment = full_step - G
    np.testing.assert_allclose(increment, 2 * (half_step - G), rtol=0, atol=3 * atol)

    zonal_increment = increment[:, :, :1, :1, :]
    assert float(jnp.max(jnp.abs(zonal_increment[0, 3]))) > 1e-4
    assert np.all(np.abs(full_step[0, 3, 0, 0]) < np.abs(G[0, 3, 0, 0]))
    for moment in collision_invariant_rates(zonal_increment):
        np.testing.assert_allclose(moment, 0, rtol=0, atol=4 * atol)


def test_collision_update_does_not_evaluate_the_other_terms():
    """Its compiled memory traffic is a fraction of one RHS, not as much as one RHS.

    The step terms are traced switches inside the compiled RHS, so setting them to
    zero does not drop them. Evaluating the collision term through the full RHS
    moves 1.16 times the bytes of one full RHS on this grid (float64); the
    collision-only update moves about 0.1 times.
    """

    from gkx.solvers.nonlinear.diagnostics import _explicit_collision_split_fn

    params, cache, G, terms = _collision_case("dougherty", nl=4, nm=8, n=8, nz=8)
    full = TermConfig(collisions=0.0, hyperdiffusion=1.0, nonlinear=0.0)
    update = _explicit_collision_split_fn(terms, cache, params, None)

    def traffic(fn):
        cost = jax.jit(fn).lower(G).compile().cost_analysis()
        cost = cost[0] if isinstance(cost, list) else cost
        return cost.get("bytes accessed", 0.0)

    rhs_bytes = traffic(lambda g: nonlinear_rhs_cached(g, cache, params, full)[0])
    if rhs_bytes == 0.0:
        pytest.skip("this backend reports no cost analysis")
    assert traffic(lambda g: update(g, None, 0.01, "implicit")) <= 0.3 * rhs_bytes


@pytest.mark.parametrize(
    "method,order,options",
    [
        ("rk3", 3, {}),
        ("sspx3", 3, {}),
        ("rk4", 4, {}),
        ("rk4", 1, {"collision_split": True}),
    ],
)
def test_lenard_bernstein_hermite_decay_keeps_the_stepper_order(method, order, options):
    """A pure Hermite moment decays at the Lenard-Bernstein rate nu (m + 2 l + b).

    Its moments m <= 2 and l <= 1 vanish, so the conserving corrections are zero
    and ``g(t) = g(0) exp(-nu (m + 2 l + b) t)`` exactly. In the stages each
    stepper keeps its order; the opt-in split applies forward Euler once a step.
    """

    nu, m, T = 0.5, 3, 1.0
    grid = build_spectral_grid(GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0))
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(nu=nu, collision_model="dougherty")
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=4)
    G = jnp.zeros((2, 4, 2, 2, 4), dtype=jnp.complex128).at[0, m].set(1.0 + 0.5j)
    off = dict.fromkeys(TermConfig.__dataclass_fields__, 0.0)
    terms = TermConfig(**{**off, "collisions": 1.0})
    exact = np.asarray(G) * np.exp(-nu * (m + np.asarray(cache.b)[0]) * T)
    errs = [
        np.linalg.norm(
            np.asarray(
                integrate_nonlinear_explicit_diagnostics_state(
                    G, grid, geom, params, dt=T / n, steps=n, method=method,
                    cache=cache, terms=terms, **options,
                )[2]
            )
            - exact
        )
        for n in (8, 16)
    ]  # fmt: skip
    assert abs(np.log2(errs[0] / errs[1]) - order) < 0.2


def test_nonlinear_adaptive_default_dt_max_matches_requested_dt():
    """Adaptive nonlinear runtime diagnostics should clamp dt to dt when dt_max is unset."""

    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=0.0)
    _t, diag = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.05,
        steps=3,
        method="rk3",
        terms=terms,
        fixed_dt=False,
        dt_max=None,
        cfl=10.0,
    )
    dt_t = np.asarray(diag.dt_t, dtype=float)
    assert dt_t.size > 0
    assert np.nanmax(dt_t) <= 0.05 + 1.0e-6
    from gkx.operators.nonlinear.policies import _build_time_step_limits

    kw = dict(dt=0.05, steps=3, fixed_dt=False, dt_min=1e-7, dt_max=None, cfl=1.0)
    kw |= dict(cfl_fac=None, real_dtype=jnp.float32, moments=4)
    limits = _build_time_step_limits(
        method="rk4-pi", resolve_cfl_fac_fn=lambda *_: 1.0, **kw
    )
    assert float(limits.dt_max) == np.inf  # bounded by 2x CFL and its error estimate


def test_nonlinear_adaptive_dt_includes_linear_frequency_cap():
    """Adaptive nonlinear dt should honor the linear CFL estimate even with zero nonlinear drive."""

    grid_cfg = GridConfig(Nx=8, Ny=8, Nz=16, Lx=20.0, Ly=20.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    geom_eff = ensure_flux_tube_geometry_data(geom, grid.z)
    params = LinearParams(tprim=3.0, fprim=1.0)
    G = jnp.zeros((2, 4, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz))
    terms = TermConfig(nonlinear=0.0)

    cfl = 0.5
    cfl_fac = 1.73
    dt0 = 0.1
    cache = build_linear_cache(grid, geom_eff, params, Nl=2, Nm=4)
    linear_omega = _linear_frequency_bound(
        grid,
        geom_eff,
        params,
        nl=int(cache.l.shape[0]),
        nm=int(cache.m.shape[1]),
        include_diamagnetic_drive=False,
    )
    expected_dt = cfl_fac * cfl / float(np.sum(linear_omega))

    _t, diag = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=dt0,
        steps=2,
        method="rk3",
        terms=terms,
        fixed_dt=False,
        dt_max=dt0,
        cfl=cfl,
        cfl_fac=cfl_fac,
    )

    dt_t = np.asarray(diag.dt_t, dtype=float)
    assert dt_t.size > 0
    assert dt_t[0] == pytest.approx(expected_dt, rel=1.0e-5, abs=1.0e-8)
    assert dt_t[0] < dt0


@pytest.mark.parametrize("method", ["rk3", "imex"])
def test_nonlinear_gamma_omega_use_previous_step_not_previous_diagnostic(method: str):
    """Nonlinear gamma/omega should be invariant to diagnostics_stride.

    The invariance is exact in exact arithmetic and holds to 1.7e-15 in
    float64. In float32 it is roundoff-limited, because gamma and omega are
    per-step log-amplitude and phase ratios: a relative perturbation ``e`` of
    the two amplitudes moves gamma by about ``2 e / dt``, so relative to
    ``gamma`` itself by ``2 e / (dt |gamma|)``. Here ``dt = 0.02`` and
    ``|gamma| ~ 0.099``, which turns a few float32 eps into a few 1e-4. The
    first sample is the one that moves, because it is formed from the
    pre-scan diagnostic, which the two strides compile into differently fused
    graphs. This is the same amplification Q14 recorded for the window
    gradients, and it was already true of ``gkx.prepare`` before queue row Q18
    put both nonlinear routes on one graph.
    """

    eps32 = float(np.finfo(np.float32).eps)
    if bool(jax.config.read("jax_enable_x64")):
        ratio_rtol = 1.0e-12
    else:
        ratio_rtol = 4.0 * 2.0 * eps32 / (0.02 * 0.099)

    grid_cfg = GridConfig(Nx=2, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()

    shape = (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    G = jnp.asarray(base + 1.0j * (base + 1.0), dtype=jnp.complex64)
    terms = TermConfig(nonlinear=0.0)

    t_dense, diag_dense = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.02,
        steps=4,
        method=method,
        terms=terms,
        sample_stride=1,
        diagnostics_stride=1,
    )
    t_sparse, diag_sparse = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        dt=0.02,
        steps=4,
        method=method,
        terms=terms,
        sample_stride=1,
        diagnostics_stride=2,
    )

    t_dense_arr = np.asarray(t_dense)
    t_sparse_arr = np.asarray(t_sparse)
    gamma_dense = np.asarray(diag_dense.gamma_t)
    omega_dense = np.asarray(diag_dense.omega_t)
    gamma_sparse = np.asarray(diag_sparse.gamma_t)
    omega_sparse = np.asarray(diag_sparse.omega_t)

    # Stride 2 over 4 steps retains steps 0 and 2 plus the off-stride final
    # step 3, which must carry the diagnostics of the final state.
    sample_indices = [0, 2, 3]
    np.testing.assert_allclose(t_sparse_arr, t_dense_arr[sample_indices])
    np.testing.assert_allclose(
        gamma_sparse,
        gamma_dense[sample_indices],
        rtol=ratio_rtol,
        atol=1.0e-8,
    )
    np.testing.assert_allclose(
        omega_sparse,
        omega_dense[sample_indices],
        rtol=ratio_rtol,
        atol=1.0e-8,
    )


@pytest.mark.parametrize("method", ["rk3", "imex"])
@pytest.mark.parametrize(
    ("sample_stride", "diagnostics_stride"), [(1, 3), (3, 1), (3, 2)]
)
def test_nonlinear_off_stride_final_sample_is_the_final_state(
    method: str, sample_stride: int, diagnostics_stride: int
):
    """Every retained row, including the forced final one, is the state at its time.

    Eight steps at retained stride 3 keep steps 0, 3 and 6 plus the off-stride
    final step 7. That row used to reuse the scan carry from step 6, so the
    last two rows had different times but bit-identical diagnostics. With
    ``sample_stride=3, diagnostics_stride=2`` the row at step 3 also used to
    carry step 2's diagnostics.
    """

    grid_cfg = GridConfig(Nx=2, Ny=4, Nz=4, Lx=6.0, Ly=6.0, ky_layout="full")
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()

    shape = (2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    # The precision in force: a complex64 state under x64 met the float64 bound
    # on CPU only because both runs fused alike; on an A100 they part at 1e-7.
    G = jnp.asarray(base + 1.0j * (base + 1.0), dtype=jnp.result_type(complex))
    options = {"dt": 0.02, "steps": 8, "method": method, "terms": TermConfig()}

    _t_dense, diag_dense = integrate_nonlinear_explicit_diagnostics(
        G, grid, geom, params, sample_stride=1, diagnostics_stride=1, **options
    )
    t_sparse, diag_sparse = integrate_nonlinear_explicit_diagnostics(
        G,
        grid,
        geom,
        params,
        sample_stride=sample_stride,
        diagnostics_stride=diagnostics_stride,
        **options,
    )

    sample_indices = [0, 3, 6, 7]
    np.testing.assert_allclose(
        np.asarray(t_sparse), np.asarray(diag_dense.t)[sample_indices]
    )
    rtol = 1.0e-10 if bool(jax.config.read("jax_enable_x64")) else 1.0e-3
    for name in ("gamma_t", "omega_t", "Wg_t", "Wphi_t", "heat_flux_t"):
        sparse = np.asarray(getattr(diag_sparse, name))
        dense = np.asarray(getattr(diag_dense, name))
        assert not np.array_equal(sparse[-1], sparse[-2]), name
        np.testing.assert_allclose(
            sparse, dense[sample_indices], rtol=rtol, atol=1.0e-12, err_msg=name
        )


def test_nonlinear_imex_diagnostics_match_operator_dtype_under_x64():
    """IMEX runtime diagnostics should keep the scan state dtype aligned with the implicit operator."""

    grid_cfg = GridConfig(Nx=2, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)

    old_x64 = bool(jax.config.jax_enable_x64)
    jax.config.update("jax_enable_x64", True)
    try:
        grid = build_spectral_grid(cfg.grid)
        geom = SAlphaGeometry.from_config(cfg.geometry)
        params = LinearParams()
        shape = (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz)
        base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        G = jnp.asarray(base + 1.0j * (base + 1.0), dtype=jnp.complex64)

        _t, diag = integrate_nonlinear_explicit_diagnostics(
            G,
            grid,
            geom,
            params,
            dt=0.02,
            steps=2,
            method="imex",
            terms=TermConfig(nonlinear=0.0),
            sample_stride=1,
            diagnostics_stride=1,
        )
    finally:
        jax.config.update("jax_enable_x64", old_x64)

    assert np.isfinite(np.asarray(diag.gamma_t)).all()
    assert np.isfinite(np.asarray(diag.omega_t)).all()


@pytest.mark.parametrize("method", ["rk3", "sspx3"])
def test_nonlinear_state_diagnostics_can_freeze_one_mode(method: str):
    """Fixed-mode projection should preserve a selected Fourier mode exactly."""

    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()

    shape = (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz)
    base = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    G = jnp.asarray(base + 1.0j * (base + 1.0), dtype=jnp.complex64)

    _t, _diag, G_final, _fields = integrate_nonlinear_explicit_diagnostics_state(
        G,
        grid,
        geom,
        params,
        dt=0.02,
        steps=3,
        method=method,
        terms=TermConfig(nonlinear=1.0, collisions=0.0, hypercollisions=0.0),
        fixed_mode_ky_index=1,
        fixed_mode_kx_index=0,
    )

    assert np.allclose(np.asarray(G_final)[..., 1, 0, :], np.asarray(G)[..., 1, 0, :])


def test_linked_boundary_heat_flux_window_gradient_matches_finite_difference() -> None:
    """A twist-shift nonlinear window differentiates through its own cache.

    The window is the shape a turbulent design objective has -- several
    integration chunks, the heat flux read at each chunk end, averaged. Under
    ``boundary="linked"`` the cache is rebuilt inside the trace on every call,
    which used to fail closed. Dissipation is on because the toy grid blows up
    without it, not because the boundary needs it.
    """

    # The window runs with ``compressed_real_fft=False``, and the full-complex
    # bracket only accepts a two-sided ky axis, so the deck declares one.
    grid_cfg = GridConfig(
        Nx=8, Ny=8, Nz=8, Lx=6.0, Ly=6.0, boundary="linked", ky_layout="full"
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    base_params = LinearParams(nu=0.05, nu_hyper=0.5)
    terms = TermConfig(nonlinear=1.0)
    _volume_factor, flux_factor = fieldline_quadrature_weights(geom, grid)
    Nl, Nm = 2, 2
    dt, chunk, chunks = 0.02, 8, 2

    shape = (Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    initial_state = 1.0e-3 * (
        jax.random.normal(jax.random.PRNGKey(0), shape)
        + 1.0j * jax.random.normal(jax.random.PRNGKey(1), shape)
    )

    def window_heat_flux(rlt: jnp.ndarray) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        cache = build_linear_cache(grid, geom, params, Nl, Nm)
        state = initial_state
        total = jnp.zeros((), dtype=jnp.result_type(float))
        for _ in range(chunks):
            state, fields = integrate_nonlinear_cached(
                state,
                cache,
                params,
                dt,
                chunk,
                terms=terms,
                compressed_real_fft=False,
            )
            total = total + heat_flux_total(
                state,
                fields.phi[-1],
                fields.apar[-1],
                fields.bpar[-1],
                cache,
                grid,
                params,
                flux_factor,
            )
        return total / float(chunks)

    rlt = jnp.asarray(6.9)
    forward = jax.jit(window_heat_flux)
    value = forward(rlt)
    gradient = jax.jit(jax.grad(window_heat_flux))(rlt)
    step = jnp.asarray(0.05)
    centered_fd = (forward(rlt + step) - forward(rlt - step)) / (2.0 * step)

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=2.0e-2, atol=1.0e-10
    )


@pytest.mark.parametrize("boundary", ["periodic", "linked"])
def test_compressed_real_fft_heat_flux_window_gradient_matches_finite_difference(
    boundary: str,
) -> None:
    """Execute f32 CPU AD in isolation; never skip an untested future backend."""
    if bool(jax.config.read("jax_enable_x64")) or jax.default_backend() != "cpu":
        _compressed_real_fft_gradient_check(boundary)
        return

    import os
    import subprocess
    import sys

    # Rank-7 f32 multiply/reduce can SIGSEGV in XLA:CPU YNN (#196).
    # Run the actual application check, not a smaller proxy for its fusions.
    code = (
        "import runpy,sys\n"
        "if sys.platform != 'win32':\n"
        " import resource; resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
        "runpy.run_path(sys.argv[1])['_compressed_real_fft_gradient_check'](sys.argv[2])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code, __file__, boundary],
        env=dict(
            os.environ,
            JAX_ENABLE_X64="false",
            GKX_X64="0",
            # the file imports tests/support when run as a script
            PYTHONPATH=os.pathsep.join(
                [
                    str(Path(__file__).resolve().parents[2]),
                    os.environ.get("PYTHONPATH", ""),
                ]
            ),
        ),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("code", [-11, -9, 1])
def test_compressed_gradient_isolation_does_not_hide_unconfirmed_failures(
    monkeypatch, code
):
    import subprocess

    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(
            returncode=code, stdout="", stderr="sentinel failure"
        ),
    )
    with jax.enable_x64(False), pytest.raises(AssertionError, match="sentinel failure"):
        test_compressed_real_fft_heat_flux_window_gradient_matches_finite_difference(
            "periodic"
        )


def _compressed_real_fft_gradient_check(boundary: str) -> None:
    """Check real-FFT projector tracing and nonlinear AD against physical-flux FD."""

    grid_cfg = GridConfig(Nx=8, Ny=8, Nz=8, Lx=6.0, Ly=6.0, boundary=boundary)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    base_params = LinearParams(nu=0.05, nu_hyper=0.5)
    terms = TermConfig(nonlinear=1.0)
    _volume_factor, flux_factor = fieldline_quadrature_weights(geom, grid)
    Nl, Nm = 2, 2
    dt, chunk, chunks = 0.02, 8, 2

    # The compressed path is only worth differentiating where it does something:
    # this grid's projector really does rebuild the negative-ky half.
    projector = _make_compressed_real_fft_projector(
        ny_full=int(grid.ky.size), nx=int(grid.kx.size)
    )
    probe_shape = (1, 1, grid.ky.size, grid.kx.size, 1)
    probe = (1.0 + 1.0j) * jnp.arange(
        int(np.prod(probe_shape)), dtype=jnp.complex64
    ).reshape(probe_shape)
    assert not np.allclose(np.asarray(projector(probe)), np.asarray(probe))

    shape = (Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    initial_state = 1.0e-3 * (
        jax.random.normal(jax.random.PRNGKey(0), shape)
        + 1.0j * jax.random.normal(jax.random.PRNGKey(1), shape)
    )

    def window_heat_flux(rlt: jnp.ndarray) -> jnp.ndarray:
        params = replace(base_params, tprim=rlt)
        cache = build_linear_cache(grid, geom, params, Nl, Nm)
        state = initial_state
        total = jnp.zeros((), dtype=jnp.result_type(float))
        for _ in range(chunks):
            state, fields = integrate_nonlinear_cached(
                state,
                cache,
                params,
                dt,
                chunk,
                terms=terms,
                compressed_real_fft=True,
            )
            total = total + heat_flux_total(
                state,
                fields.phi[-1],
                fields.apar[-1],
                fields.bpar[-1],
                cache,
                grid,
                params,
                flux_factor,
            )
        return total / float(chunks)

    rlt = jnp.asarray(6.9)
    forward = jax.jit(window_heat_flux)
    value = forward(rlt)
    gradient = jax.jit(jax.grad(window_heat_flux))(rlt)
    step = jnp.asarray(0.05)
    centered_fd = (forward(rlt + step) - forward(rlt - step)) / (2.0 * step)

    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered_fd), rtol=2.0e-2, atol=1.0e-10
    )


def test_adaptive_time_step_run_compiles_and_matches_the_eager_trajectory() -> None:
    """``fixed_dt = false`` is what the Cyclone inputs run, and it now jits.

    The CFL bound that sets ``dt_max`` lifted the parallel extent out of
    ``grid.z`` with ``jnp`` arithmetic before reading it back on the host.
    Inside a trace that stages out, so the adaptive route refused under ``jit``
    with a bare conversion error -- for a grid, a geometry and a parameter set
    that were all concrete host data, and for a number (how many 2*pi periods
    the tube spans) that has no derivative in the first place.
    """

    from gkx.solvers.nonlinear.transport_window import (
        integrate_nonlinear_sheared_transport,
    )

    # ``integrate_nonlinear_sheared_transport`` evaluates its bracket with full
    # complex transforms, which need the two-sided ky axis. The subject here is
    # the adaptive step under jit, so the layout is pinned rather than varied.
    grid_cfg = GridConfig(Nx=8, Ny=8, Nz=8, Lx=6.0, Ly=6.0, ky_layout="full")
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    params = LinearParams(nu=0.05, nu_hyper=0.5)
    terms = TermConfig(nonlinear=1.0)
    Nl, Nm = 2, 2
    shape = (Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    state = 1.0e-3 * (
        jax.random.normal(jax.random.PRNGKey(0), shape)
        + 1.0j * jax.random.normal(jax.random.PRNGKey(1), shape)
    )

    def run(initial):
        trace = integrate_nonlinear_sheared_transport(
            initial,
            grid,
            geom,
            params,
            0.02,
            3,
            shear_rate=0.0,
            terms=terms,
            fixed_dt=False,
        )
        return jnp.sum(jnp.abs(trace.final_state) ** 2)

    eager = run(state)
    compiled = jax.jit(run)(state)
    assert bool(jnp.isfinite(eager)) and float(eager) > 0.0
    # The adaptive step is chosen from the same host bound either way. The
    # final float32 reduction may reassociate under JIT, so require one relative
    # rounding unit rather than an unattainable float64-scale tolerance.
    tolerance = max(1.0e-12, float(np.finfo(np.asarray(eager).dtype).eps))
    np.testing.assert_allclose(np.asarray(compiled), np.asarray(eager), rtol=tolerance)


# ---- from test_nonlinear_rhs.py ----


def _minimal_cache() -> SimpleNamespace:
    return SimpleNamespace(
        Jl=jnp.ones((1, 1, 1, 1, 1), dtype=jnp.float32),
        JlB=jnp.ones((1, 1, 1, 1, 1), dtype=jnp.float32),
        sqrt_m=jnp.ones((1, 1, 1, 1, 1, 1), dtype=jnp.float32),
        sqrt_m_p1=jnp.ones((1, 1, 1, 1, 1, 1), dtype=jnp.float32),
        kx_grid=jnp.zeros((1, 1), dtype=jnp.float32),
        ky_grid=jnp.zeros((1, 1), dtype=jnp.float32),
        dealias_mask=jnp.ones((1, 1), dtype=bool),
        kxfac=1.0,
        laguerre_to_grid=None,
        laguerre_to_spectral=None,
        laguerre_roots=None,
        laguerre_j0=None,
        laguerre_j1_over_alpha=None,
        b=None,
    )


def test_nonlinear_rhs_cached_impl_skips_bracket_when_disabled() -> None:
    G = jnp.ones((1, 1, 1, 1, 1, 2), dtype=jnp.complex64)
    fields = FieldState(phi=jnp.zeros((1, 1, 2), dtype=jnp.complex64))
    calls = {"linear": 0, "nonlinear": 0}

    def linear_rhs(G_in, *_args, **_kwargs):
        calls["linear"] += 1
        return 2.0 * G_in, fields

    def nonlinear_contribution(*_args, **_kwargs):
        calls["nonlinear"] += 1
        raise AssertionError("nonlinear contribution should not run")

    rhs, rhs_fields = nonlinear_rhs_cached_impl(
        G,
        _minimal_cache(),
        SimpleNamespace(tz=jnp.asarray([1.0]), vth=jnp.asarray([1.0])),
        TermConfig(nonlinear=0.0, apar=0.0, bpar=0.0),
        electrostatic_rhs_fn=linear_rhs,
        full_rhs_fn=lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError()),
        nonlinear_contribution_fn=nonlinear_contribution,
    )

    assert calls == {"linear": 1, "nonlinear": 0}
    np.testing.assert_allclose(np.asarray(rhs), 2.0)
    assert rhs_fields is fields


def test_nonlinear_rhs_cached_impl_rejects_invalid_collision_shape() -> None:
    G = jnp.ones((1, 1, 1, 1, 1, 2), dtype=jnp.complex64)
    fields = FieldState(phi=jnp.zeros((1, 1, 2), dtype=jnp.complex64))

    class InvalidCollision:
        def apply(self, context):
            return context.distribution[..., 0]

    with pytest.raises(ValueError, match="same state shape"):
        nonlinear_rhs_cached_impl(
            G,
            _minimal_cache(),
            SimpleNamespace(tz=jnp.asarray([1.0]), vth=jnp.asarray([1.0])),
            TermConfig(collisions=1.0, nonlinear=0.0),
            collision_operator=InvalidCollision(),
            electrostatic_rhs_fn=lambda state, *_args, **_kwargs: (
                jnp.zeros_like(state),
                fields,
            ),
            full_rhs_fn=lambda state, *_args, **_kwargs: (
                jnp.zeros_like(state),
                fields,
            ),
        )


# ---- from test_nonlinear_diagnostic_state.py ----


def _array(value: float) -> jnp.ndarray:
    return jnp.asarray([value], dtype=jnp.float32)


def _unused(*_args, **_kwargs):
    raise AssertionError("kernel should not be used in this branch")


def _growth(*_args, **_kwargs):
    return (
        jnp.asarray([[2.0]], dtype=jnp.float32),
        jnp.asarray([[-3.0]], dtype=jnp.float32),
    )


def _minimal_inputs():
    phi = jnp.ones((1, 1, 1), dtype=jnp.complex64)
    return {
        "G_state": jnp.ones((1, 1, 1, 1, 1, 1), dtype=jnp.complex64),
        "fields_state": FieldState(phi=phi),
        "G_prev_step": jnp.zeros((1, 1, 1, 1, 1, 1), dtype=jnp.complex64),
        "fields_prev_step": FieldState(phi=phi),
        "dt_step": jnp.asarray(0.1, dtype=jnp.float32),
        "grid": SimpleNamespace(),
        "cache": SimpleNamespace(),
        "params": SimpleNamespace(),
        "vol_fac": jnp.ones((1,), dtype=jnp.float32),
        "flux_fac": jnp.asarray(1.0, dtype=jnp.float32),
        "mask": jnp.asarray([[True]]),
        "z_idx": 0,
        "use_dealias": False,
        "real_dtype": jnp.float32,
        "omega_ky_index": None,
        "omega_kx_index": None,
        "flux_scale": 1.0,
        "wphi_scale": 1.0,
    }


def test_make_nonlinear_diagnostic_tuple_fn_preserves_scalar_contract() -> None:
    kernels = NonlinearDiagnosticKernels(
        instantaneous_growth_rate_step=_growth,
        phi2_resolved=_unused,
        zonal_phi_mode_kxt=_unused,
        zonal_phi_line_kxt=_unused,
        distribution_free_energy=lambda *_args, **_kwargs: _array(10),
        distribution_free_energy_resolved=_unused,
        electrostatic_field_energy=lambda *_args, **_kwargs: _array(20),
        electrostatic_field_energy_resolved=_unused,
        magnetic_vector_potential_energy=lambda *_args, **_kwargs: _array(30),
        magnetic_vector_potential_energy_resolved=_unused,
        heat_flux_species=lambda *_args, **_kwargs: jnp.asarray([4.0, 5.0]),
        heat_flux_channel_resolved_species=_unused,
        particle_flux_species=lambda *_args, **_kwargs: jnp.asarray([6.0]),
        particle_flux_channel_resolved_species=_unused,
        turbulent_heating_species=lambda *_args, **_kwargs: jnp.asarray([7.0]),
        turbulent_heating_resolved_species=_unused,
    )
    inputs = _minimal_inputs()
    compute_diag = make_nonlinear_diagnostic_tuple_fn(
        grid=inputs["grid"],
        cache=inputs["cache"],
        params=inputs["params"],
        vol_fac=inputs["vol_fac"],
        flux_fac=inputs["flux_fac"],
        mask=inputs["mask"],
        z_idx=inputs["z_idx"],
        use_dealias=inputs["use_dealias"],
        real_dtype=inputs["real_dtype"],
        omega_ky_index=inputs["omega_ky_index"],
        omega_kx_index=inputs["omega_kx_index"],
        flux_scale=inputs["flux_scale"],
        wphi_scale=inputs["wphi_scale"],
        resolved_diagnostics=False,
        kernels=kernels,
    )

    out = compute_diag(
        inputs["G_state"],
        inputs["fields_state"],
        inputs["G_prev_step"],
        inputs["fields_prev_step"],
        inputs["dt_step"],
    )

    assert len(out) == 14 and out[-1] == ()  # no budget
    np.testing.assert_allclose(np.asarray(out[0]), 2.0)
    np.testing.assert_allclose(np.asarray(out[5]), 9.0)
    assert out[-2] == ()


def test_compute_nonlinear_diagnostic_tuple_resolved_packs_marker_order() -> None:
    calls = {"heat": 0, "particle": 0}

    def _resolved_tuple(start: int, count: int):
        return tuple(_array(start + idx) for idx in range(count))

    def _channel_tuple(name: str, start: int):
        calls[name] += 1
        return (
            _resolved_tuple(start, 5),
            _resolved_tuple(start + 5, 5),
            _resolved_tuple(start + 10, 5),
        )

    kernels = NonlinearDiagnosticKernels(
        instantaneous_growth_rate_step=_growth,
        phi2_resolved=lambda *_args, **_kwargs: _resolved_tuple(100, 8),
        zonal_phi_mode_kxt=lambda *_args, **_kwargs: _array(108),
        zonal_phi_line_kxt=lambda *_args, **_kwargs: _array(109),
        distribution_free_energy=lambda *_args, **_kwargs: _unused(),
        distribution_free_energy_resolved=lambda *_args, **_kwargs: _resolved_tuple(
            110, 6
        ),
        electrostatic_field_energy=lambda *_args, **_kwargs: _unused(),
        electrostatic_field_energy_resolved=lambda *_args, **_kwargs: _resolved_tuple(
            116, 5
        ),
        magnetic_vector_potential_energy=lambda *_args, **_kwargs: _unused(),
        magnetic_vector_potential_energy_resolved=lambda *_args, **_kwargs: (
            _resolved_tuple(121, 5)
        ),
        heat_flux_species=lambda *_args, **_kwargs: _unused(),
        heat_flux_channel_resolved_species=lambda *_args, **_kwargs: _channel_tuple(
            "heat", 131
        ),
        particle_flux_species=lambda *_args, **_kwargs: _unused(),
        particle_flux_channel_resolved_species=lambda *_args, **_kwargs: _channel_tuple(
            "particle", 151
        ),
        turbulent_heating_species=lambda *_args, **_kwargs: _unused(),
        turbulent_heating_resolved_species=lambda *_args, **_kwargs: _resolved_tuple(
            166, 5
        ),
    )

    out = compute_nonlinear_diagnostic_tuple(
        **_minimal_inputs(),
        resolved_diagnostics=True,
        kernels=kernels,
    )

    resolved = out[-2]
    assert len(resolved) == 58
    assert calls == {"heat": 1, "particle": 1}
    np.testing.assert_allclose(np.asarray(out[2]), [110.0])
    np.testing.assert_allclose(np.asarray(out[5]), [408.0])
    np.testing.assert_allclose(np.asarray(resolved[0]), [101.0])
    np.testing.assert_allclose(np.asarray(resolved[7]), [108.0])
    np.testing.assert_allclose(np.asarray(resolved[26]), [132.0])
    np.testing.assert_allclose(np.asarray(resolved[-1]), [170.0])


def _route_output_leaves(obj, path="", out=None):
    """Flatten a route result into ``(name, array)`` pairs, dataclasses included.

    ``SimulationDiagnostics`` is a plain dataclass, not a PyTree, so
    ``tree_flatten`` would hand back one opaque leaf and hide every diagnostic
    the comparison is about.
    """

    import dataclasses

    if out is None:
        out = []
    if isinstance(obj, (jax.Array, np.ndarray, np.number, int, float, complex, bool)):
        array = np.asarray(obj)
        if array.dtype.kind in "fciub":
            out.append((path, array))
        return out
    if obj is None or isinstance(obj, str):
        return out
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for field in dataclasses.fields(obj):
            _route_output_leaves(getattr(obj, field.name), f"{path}.{field.name}", out)
        return out
    if isinstance(obj, dict):
        for key in sorted(obj):
            _route_output_leaves(obj[key], f"{path}[{key}]", out)
        return out
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            _route_output_leaves(value, f"{path}[{index}]", out)
        return out
    return out


def _bitwise_equal(left: np.ndarray, right: np.ndarray) -> bool:
    if left.shape != right.shape or left.dtype != right.dtype:
        return False
    return bool(
        np.array_equal(
            np.ascontiguousarray(left).view(np.uint8).ravel(),
            np.ascontiguousarray(right).view(np.uint8).ravel(),
        )
    )


def _prepared_and_runtime_nonlinear_route_outputs(*, method: str, fixed_dt: bool):
    """Run the same nonlinear diagnostics case through both shipped routes."""

    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    key = jax.random.PRNGKey(20260918)
    state = 1.0e-3 * jax.random.normal(
        key, (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz)
    )
    options = dict(
        dt=0.01,
        steps=3,
        method=method,
        terms=TermConfig(nonlinear=1.0),
        fixed_dt=fixed_dt,
        resolved_diagnostics=True,
    )
    prepared = prepare_nonlinear_explicit_diagnostics(
        state, grid, geom, params, **options
    )
    reference = prepared.run()
    runtime = integrate_nonlinear_explicit_diagnostics_state(
        state, grid, geom, params, **options
    )
    return reference, runtime


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "x64"])
@pytest.mark.parametrize("method", ["rk3", "rk4"])
@pytest.mark.parametrize("fixed_dt", [True, False], ids=["fixed_dt", "adaptive_dt"])
def test_prepared_and_runtime_nonlinear_routes_are_bitwise_identical(
    x64: bool, method: str, fixed_dt: bool
) -> None:
    """``gkx.prepare`` and the runtime entry point are one reference route.

    Queue row Q18 (plan §5.3). Both compile the same jitted diagnostics graph,
    so every output array must match bit for bit, not to a tolerance. Running
    the runtime entry point outside jit -- what it did before the contract --
    fails this in both precisions: the state moved by up to 2.1e-7 relative in
    float32 and two near-cancelling turbulent-heating diagnostics by O(1).
    """

    with jax.enable_x64(x64):
        reference, runtime = _prepared_and_runtime_nonlinear_route_outputs(
            method=method, fixed_dt=fixed_dt
        )

    left = dict(_route_output_leaves(reference))
    right = dict(_route_output_leaves(runtime))
    assert set(left) == set(right)
    assert len(left) > 40

    differing = sorted(
        name for name in left if not _bitwise_equal(left[name], right[name])
    )
    assert differing == [], differing


@pytest.mark.parametrize("x64", [False, True], ids=["float32", "x64"])
def test_nonlinear_route_reference_holds_for_value_and_gradient(x64: bool) -> None:
    """The reference-route contract covers the reverse-mode pass as well.

    The scale is taken in the real dtype of the state on purpose. A wider scale
    promotes ``G0``, and the two entry points then run at different precisions:
    the prepared object casts to the dtype it was prepared with, the function
    entry point adopts the dtype it is handed.
    """

    with jax.enable_x64(x64):
        grid_cfg = GridConfig(Nx=4, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
        cfg = CycloneBaseCase(grid=grid_cfg)
        grid = build_spectral_grid(cfg.grid)
        geom = SAlphaGeometry.from_config(cfg.geometry)
        params = LinearParams()
        direction = 1.0e-3 * jax.random.normal(
            jax.random.PRNGKey(6), (2, 2, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz)
        )
        options = dict(
            dt=0.01,
            steps=3,
            method="rk3",
            terms=TermConfig(nonlinear=1.0),
            fixed_dt=True,
            resolved_diagnostics=False,
        )
        prepared = prepare_nonlinear_explicit_diagnostics(
            direction, grid, geom, params, **options
        )
        real_dtype = jnp.zeros((), dtype=direction.dtype).real.dtype

        def prepared_energy(scale: jnp.ndarray) -> jnp.ndarray:
            final_state, _diagnostics, _fields = prepared.run_arrays(scale * direction)
            return jnp.real(jnp.vdot(final_state, final_state))

        def runtime_energy(scale: jnp.ndarray) -> jnp.ndarray:
            _t, _diag, final_state, _fields = (
                integrate_nonlinear_explicit_diagnostics_state(
                    scale * direction, grid, geom, params, **options
                )
            )
            return jnp.real(jnp.vdot(final_state, final_state))

        one = jnp.asarray(1.0, dtype=real_dtype)
        prepared_value, prepared_grad = jax.value_and_grad(prepared_energy)(one)
        runtime_value, runtime_grad = jax.value_and_grad(runtime_energy)(one)

    assert float(prepared_grad) != 0.0
    assert _bitwise_equal(np.asarray(prepared_value), np.asarray(runtime_value))
    assert _bitwise_equal(np.asarray(prepared_grad), np.asarray(runtime_grad))


# ---- supplied states below the runtime (queue row Q23) --------------------
#
# #247 zeroes the off-chain rows of a user ``initial_state`` and of a restart
# file at runtime intake. The entry points underneath took whatever state they
# were handed, and on a linked deck that is not harmless: the ExB bracket takes
# the *whole* state to real space and dealiases only its output, so off-chain
# content aliases back onto the chain rows. Measured on this deck at saturated
# amplitude, one right-hand side's chain rows move 2.37e-02 relative.
#
# The contract these pin is: project, do not reject. A rejection would have to
# read the state's values, and these are differentiable entry points whose
# state is a tracer under ``jit`` and ``grad``; the projection is a mask fixed
# by the deck's topology and survives both.


def _linked_nonlinear_deck(boundary: str = "linked"):
    """A small nonlinear deck whose linked chains leave kx rows uncovered."""

    grid_cfg = GridConfig(
        Nx=8,
        Ny=8,
        Nz=8,
        Lx=6.28,
        Ly=6.28,
        boundary=boundary,
        jtwist=1 if boundary == "linked" else None,
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=3)
    return grid, geom, params, cache


def _supplied_and_on_cover(grid, cache, *, seed: int = 2301):
    """A saturated-amplitude broadband state and its projection onto the cover."""

    cover = linked_cover_mask_from_cache(cache)
    shape = (1, 2, 3, int(grid.ky.size), int(grid.kx.size), int(grid.z.size))
    rng = np.random.default_rng(seed)
    supplied = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(
        np.complex64
    )
    supplied = (supplied / np.max(np.abs(supplied))).astype(np.complex64)
    if cover is None:
        return supplied, supplied, None, np.zeros(shape, dtype=bool)
    cover_np = np.asarray(cover)
    off = np.broadcast_to(~cover_np[:, :, None], shape)
    on_cover = np.where(off, 0.0, supplied).astype(np.complex64)
    return supplied, on_cover, cover_np, off


_Q23_OPTIONS = dict(
    dt=1.0e-3,
    steps=3,
    method="rk3",
    terms=TermConfig(nonlinear=1.0),
    fixed_dt=True,
    resolved_diagnostics=False,
)


def test_prepare_projects_the_state_it_was_given_onto_the_linked_cover() -> None:
    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache)
    assert np.max(np.abs(supplied[off])) > 0.0

    prepared = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(supplied), grid, geom, params, **_Q23_OPTIONS
    )
    from_on_cover = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(on_cover), grid, geom, params, **_Q23_OPTIONS
    )

    assert prepared.cover_mask is not None
    held = np.asarray(prepared.initial_state)
    assert np.max(np.abs(held[off])) == 0.0
    # The state the object holds is the one it would have held had the caller
    # projected first -- bitwise, not to a tolerance.
    np.testing.assert_array_equal(held, np.asarray(from_on_cover.initial_state))


def test_prepared_run_with_a_supplied_state_matches_the_projected_state() -> None:
    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache)
    prepared = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(on_cover), grid, geom, params, **_Q23_OPTIONS
    )

    from_supplied, _diag_s, _fields_s = prepared.run_arrays(jnp.asarray(supplied))
    from_on_cover, _diag_c, _fields_c = prepared.run_arrays(jnp.asarray(on_cover))

    assert np.max(np.abs(np.asarray(from_supplied)[off])) == 0.0
    np.testing.assert_array_equal(np.asarray(from_supplied), np.asarray(from_on_cover))


def test_the_function_entry_point_takes_the_same_view_as_the_prepared_object() -> None:
    """Q18 made these one graph; the supplied-state contract must not split them."""

    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, _on_cover, _cover, _off = _supplied_and_on_cover(grid, cache)
    prepared = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(supplied), grid, geom, params, **_Q23_OPTIONS
    )

    _t, _diag, final_state, _fields = integrate_nonlinear_explicit_diagnostics_state(
        jnp.asarray(supplied), grid, geom, params, **_Q23_OPTIONS
    )
    prepared_final, _pdiag, _pfields = prepared.run_arrays()

    np.testing.assert_array_equal(np.asarray(final_state), np.asarray(prepared_final))


@requires_jax_07
def test_a_supplied_states_off_chain_rows_carry_no_gradient() -> None:
    """The VJP of the projection: exactly zero off the chains, unchanged on them."""

    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache)
    prepared = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(on_cover), grid, geom, params, **_Q23_OPTIONS
    )

    def final_energy(state):
        final_state, _diag, _fields = prepared.run_arrays(state)
        return jnp.sum(jnp.abs(final_state) ** 2)

    cotangent = np.asarray(jax.grad(final_energy)(jnp.asarray(supplied)))
    reference = np.asarray(jax.grad(final_energy)(jnp.asarray(on_cover)))

    assert np.max(np.abs(cotangent[off])) == 0.0
    assert np.max(np.abs(cotangent[~off])) > 0.0
    np.testing.assert_array_equal(cotangent[~off], reference[~off])


def test_the_objective_adjoint_projects_its_saturated_state() -> None:
    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, _off = _supplied_and_on_cover(grid, cache)
    geom_data = ensure_flux_tube_geometry_data(geom, grid.z)

    def window(state, drift_scale):
        scaled = replace(
            geom_data,
            gb_profile=geom_data.gb_profile * drift_scale,
            cv_profile=geom_data.cv_profile * drift_scale,
        )
        return nonlinear_heat_flux_window(
            jnp.asarray(state),
            grid,
            scaled,
            params,
            dt=1.0e-3,
            steps=3,
            method="rk2",
            terms=TermConfig(nonlinear=1.0),
        )

    one = jnp.asarray(1.0)
    value_s, grad_s = jax.value_and_grad(lambda a: window(supplied, a))(one)
    value_c, grad_c = jax.value_and_grad(lambda a: window(on_cover, a))(one)

    assert float(grad_c) != 0.0
    np.testing.assert_array_equal(np.asarray(value_s), np.asarray(value_c))
    np.testing.assert_array_equal(np.asarray(grad_s), np.asarray(grad_c))


def test_a_periodic_deck_is_untouched_by_the_supplied_state_contract() -> None:
    """No cover, no mask, no extra array op: these decks trace exactly as before."""

    grid, geom, params, cache = _linked_nonlinear_deck("periodic")
    supplied, _on_cover, cover, _off = _supplied_and_on_cover(grid, cache)
    assert cover is None
    assert linked_cover_mask_from_cache(cache) is None
    assert mask_supplied_state(supplied, cache) is supplied

    prepared = prepare_nonlinear_explicit_diagnostics(
        jnp.asarray(supplied), grid, geom, params, **_Q23_OPTIONS
    )

    assert prepared.cover_mask is None
    final_state, _diag, _fields = prepared.run_arrays(jnp.asarray(supplied))
    _t, _rdiag, runtime_final, _rfields = (
        integrate_nonlinear_explicit_diagnostics_state(
            jnp.asarray(supplied), grid, geom, params, **_Q23_OPTIONS
        )
    )
    np.testing.assert_array_equal(np.asarray(final_state), np.asarray(runtime_final))


# --- Q29: the raw drivers take the same view of a state they did not build ---

_Q29_RAW_OPTIONS = dict(
    dt=1.0e-3,
    steps=3,
    method="rk3",
    terms=TermConfig(nonlinear=1.0),
)


def _raw_cached(state, cache, params):
    G_final, _fields = integrate_nonlinear_cached(
        jnp.asarray(state), cache, params, **_Q29_RAW_OPTIONS
    )
    return np.asarray(G_final)


def test_integrate_nonlinear_cached_projects_a_supplied_state() -> None:
    """The raw cached driver runs the projected state, not the one handed in."""

    grid, _geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache, seed=2901)
    assert np.max(np.abs(supplied[off])) > 0.0

    from_supplied = _raw_cached(supplied, cache, params)
    from_on_cover = _raw_cached(on_cover, cache, params)

    assert np.max(np.abs(from_supplied[off])) == 0.0
    np.testing.assert_array_equal(from_supplied, from_on_cover)


def test_integrate_nonlinear_projects_a_supplied_state_like_its_cached_driver() -> None:
    """Both raw doors are one contract: the grid door delegates to the cached one."""

    grid, geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache, seed=2902)

    G_grid_door, _fields = integrate_nonlinear(
        jnp.asarray(supplied), grid, geom, params, cache=cache, **_Q29_RAW_OPTIONS
    )
    G_grid_door = np.asarray(G_grid_door)

    assert np.max(np.abs(G_grid_door[off])) == 0.0
    np.testing.assert_array_equal(G_grid_door, _raw_cached(on_cover, cache, params))


def test_a_raw_driver_gives_a_supplied_states_off_chain_rows_no_gradient() -> None:
    """Projection at a raw driver traces and differentiates, as it does above."""

    grid, _geom, params, cache = _linked_nonlinear_deck()
    supplied, on_cover, _cover, off = _supplied_and_on_cover(grid, cache, seed=2903)

    def final_energy(state):
        G_final, _fields = integrate_nonlinear_cached(
            state, cache, params, **_Q29_RAW_OPTIONS
        )
        return jnp.sum(jnp.abs(G_final) ** 2)

    cotangent = np.asarray(jax.grad(final_energy)(jnp.asarray(supplied)))
    reference = np.asarray(jax.grad(final_energy)(jnp.asarray(on_cover)))

    assert np.max(np.abs(cotangent[off])) == 0.0
    assert np.max(np.abs(cotangent[~off])) > 0.0
    np.testing.assert_array_equal(cotangent[~off], reference[~off])


def test_a_periodic_deck_reaches_the_raw_drivers_unprojected() -> None:
    """No cover means the same array object, so the driver's graph is unchanged."""

    grid, geom, params, cache = _linked_nonlinear_deck("periodic")
    supplied, _on_cover, cover, _off = _supplied_and_on_cover(grid, cache, seed=2904)
    assert cover is None
    assert linked_cover_mask_from_cache(cache) is None
    state = jnp.asarray(supplied)
    assert mask_supplied_state(state, cache) is state

    from_cached = _raw_cached(supplied, cache, params)
    G_grid_door, _fields = integrate_nonlinear(
        jnp.asarray(supplied), grid, geom, params, cache=cache, **_Q29_RAW_OPTIONS
    )
    np.testing.assert_array_equal(from_cached, np.asarray(G_grid_door))


# ---- from test_nonlinear_helpers_extra.py ----

from functools import partial
import jax
from gkx import runtime as rt
from gkx.geometry.core import apply_geometry_grid_defaults
from gkx.operators.linear.dissipation import multispecies_collision_invariant_rates
from gkx.operators.nonlinear.policies import measured_streaming_frequency
from gkx.solvers.nonlinear.imex import (
    _LocalCollisions,
    ARS_TABLEAUX,
    build_chain_implicit_linear,
    collisions_bind,
    refactor_chain_implicit_linear,
)
from gkx.operators.linear.cache_arrays import keep_moments
from gkx.solvers.nonlinear.diagnostics import species_moments, stiff_linear_split
from gkx.terms.assembly import assemble_rhs_cached, compute_fields_cached
from gkx.terms.config import TermConfig
from gkx.workflows.runtime.toml import load
from support.paths import REPO_ROOT

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields as dataclass_fields
from gkx.diagnostics.metadata import ResolvedDiagnostics, SimulationDiagnostics
from gkx.operators.fluxes import heat_flux_species
from gkx.operators.linear.cache_builder import (
    update_linear_cache_for_sheared_kx,
)
from gkx.operators.linear.params import (
    Species,
    build_linear_params,
)
from gkx.operators.nonlinear import projection as nonlinear_projection
from gkx.operators.nonlinear.collisions import (
    _collision_damping,
)
from gkx.solvers.nonlinear.diagnostics import (
    _sample_indices_with_final,
    finalize_nonlinear_scan_diagnostics,
    run_sampled_explicit_diagnostic_scan,
    sampled_scan_intervals,
    _integrate_nonlinear_explicit_diagnostics_impl,
    integrate_nonlinear_imex_diagnostics,
)
from gkx.operators.nonlinear.policies import (
    _nonlinear_cfl_frequency_components,
)
from gkx.operators.nonlinear.projection import (
    _make_hermitian_projector,
)
from gkx.solvers.nonlinear.transport_window import (
    integrate_nonlinear_sheared,
    integrate_nonlinear_sheared_transport,
)
from gkx.workflows.runtime.chunks import run_adaptive_runtime_chunk_loop
from pathlib import Path
import gc
import pytest
from support.helpers import by_precision, only_terms, patch_attrs, spectral_grid
from support.helpers import uniform_moments


_SPECIES_PARAMS = SimpleNamespace(tz=jnp.asarray([1.0]), vth=jnp.asarray([1.0]))


def _raise(message: str):
    def _fail(*args, **kwargs):
        raise AssertionError(message)

    return _fail


def test_sample_indices_with_final_preserves_last_step() -> None:
    np.testing.assert_array_equal(
        _sample_indices_with_final(6, 4), np.asarray([0, 4, 5])
    )
    np.testing.assert_array_equal(_sample_indices_with_final(6, 5), np.asarray([0, 5]))
    assert isinstance(_sample_indices_with_final(6, 1), slice)


def test_sampled_scan_intervals_and_runner_retain_final_step() -> None:
    np.testing.assert_array_equal(
        sampled_scan_intervals(5, 2), np.asarray([1, 2, 2], dtype=np.int32)
    )

    def run(scale, steps=5, stride=2):
        def step_fn(carry, _idx):
            G, _G_prev, fields_prev, _diag_prev, t_prev, dt_prev = carry
            G_new = G * scale + 1
            saved = (G_new * 100, t_prev + dt_prev, dt_prev)
            return (G_new, G_new, fields_prev + 10, *saved), saved

        return run_sampled_explicit_diagnostic_scan(
            step_fn,
            (jnp.asarray(0.0),) * 5 + (jnp.asarray(0.1),),
            steps=steps,
            stride=stride,
        )

    final_carry, diag_out = run(1.0)
    for steps, stride in ((5, 2), (6, 4), (1, 7), (7, 1), (0, 3)):
        value, grad = jax.jit(
            jax.value_and_grad(lambda scale: run(scale, steps, stride)[0][0])
        )(1.0)
        np.testing.assert_allclose(value, steps)
        np.testing.assert_allclose(grad, steps * (steps - 1) / 2)

    G_final, _G_prev, fields_final, diag_final, t_final, dt_final = final_carry
    diag_t, t_t, dt_t = diag_out
    np.testing.assert_allclose(np.asarray(G_final), 5)
    np.testing.assert_allclose(np.asarray(fields_final), 50)
    np.testing.assert_allclose(np.asarray(diag_final), 500)
    np.testing.assert_allclose(np.asarray(t_final), 0.5, rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(dt_final), 0.1, rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(diag_t), [100, 300, 500])
    np.testing.assert_allclose(np.asarray(t_t), [0.1, 0.3, 0.5], rtol=1.0e-6)
    np.testing.assert_allclose(np.asarray(dt_t), [0.1, 0.1, 0.1], rtol=1.0e-6)


def test_finalize_nonlinear_scan_diagnostics_applies_output_sampling() -> None:
    series = tuple(jnp.arange(5, dtype=jnp.float32) + offset for offset in range(12))
    diag = (*series, (), ())
    t = jnp.linspace(0.1, 0.5, 5, dtype=jnp.float32)
    dt = jnp.ones((5,), dtype=jnp.float32) * 0.1

    sampled, retained = (
        finalize_nonlinear_scan_diagnostics(
            diag,
            t=t,
            dt_series=dt,
            stride=3,
            sampled_scan=sampled_scan,
            resolved_diagnostics=False,
        )
        for sampled_scan in (False, True)
    )

    np.testing.assert_allclose(np.asarray(sampled.t), [0.1, 0.4, 0.5])
    np.testing.assert_allclose(np.asarray(sampled.gamma_t), [0.0, 3.0, 4.0])
    np.testing.assert_allclose(np.asarray(retained.t), np.asarray(t))
    np.testing.assert_allclose(np.asarray(retained.gamma_t), np.arange(5))


def _advance(state, kx, ky, rate, previous_time, time, *, x0=1.0, **kwargs):
    return nonlinear_projection.advance_shearing_coordinates(
        state,
        kx=kx,
        ky=ky,
        x0=x0,
        shear_rate=rate,
        previous_time=previous_time,
        time=time,
        **kwargs,
    )


def test_shearing_coordinates_follow_analytic_wave_and_inverse_remap() -> None:
    kx = jnp.asarray([0.0, 1.0, 2.0, 3.0, -4.0, -3.0, -2.0, -1.0])
    ky = jnp.asarray([0.0, 1.0])
    state = jnp.zeros((1, 2, 8, 1), dtype=jnp.complex64)
    state = state.at[0, 1, 0, 0].set(2.0 - 0.5j)

    update = _advance(state, kx, ky, 1.0, 0.0, 1.2)

    assert int(update.cumulative_mode_shift[0]) == 0
    assert int(update.cumulative_mode_shift[1]) == -1
    np.testing.assert_allclose(update.state[0, 1, 7, 0], 2.0 - 0.5j)
    np.testing.assert_allclose(update.effective_kx[1, 7], -1.2, atol=2.0e-7)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(update.state)),
        np.linalg.norm(np.asarray(state)),
        atol=2.0e-7,
    )

    restored = _advance(update.state, kx, ky, 1.0, 1.2, 0.0)
    np.testing.assert_allclose(restored.state, state, atol=2.0e-7)


def test_shearing_coordinate_tangent_matches_finite_difference() -> None:
    kx = jnp.asarray([0.0, 1.0, -2.0, -1.0])
    ky = jnp.asarray([0.0, 0.75])
    state = jnp.ones((1, 2, 4, 1), dtype=jnp.complex64)

    def observables(rate):
        update = _advance(state, kx, ky, rate, 0.0, 0.2)
        return update.effective_kx[1, 0], update.phase[1, 1]

    rate = jnp.asarray(0.4, dtype=jnp.float32)
    _, tangent = jax.jvp(observables, (rate,), (jnp.ones_like(rate),))
    step = jnp.asarray(1.0e-3, dtype=jnp.float32)
    plus = observables(rate + step)
    minus = observables(rate - step)
    finite_difference = tuple((hi - lo) / (2.0 * step) for hi, lo in zip(plus, minus))
    np.testing.assert_allclose(tangent[0], finite_difference[0], rtol=2.0e-4)
    np.testing.assert_allclose(tangent[1], finite_difference[1], rtol=3.0e-4)

    def radial_scale_observable(x0):
        return _advance(state, kx, ky, rate, 0.0, 0.2, x0=x0).phase[1, 1]

    x0 = jnp.asarray(1.1, dtype=jnp.float32)
    _, x0_tangent = jax.jvp(radial_scale_observable, (x0,), (jnp.ones_like(x0),))
    x0_plus = radial_scale_observable(x0 + step)
    x0_minus = radial_scale_observable(x0 - step)
    x0_finite_difference = (x0_plus - x0_minus) / (2.0 * step)
    np.testing.assert_allclose(x0_tangent, x0_finite_difference, rtol=3.0e-4)


def test_sheared_integrator_zero_shear_identity_and_full_step_remap() -> None:
    # The comparison is between the compressed bracket and the full-complex one
    # the sheared integrator uses by default, and the state is Hermitian-
    # completed, so both sides need the two-sided ky axis.
    grid = spectral_grid(4, 4, 4, ky_layout="full")
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(rho_star=1.0, nu_hyper=0.0, nu_hyper_m=0.0)
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=1)
    state = jnp.zeros((1, 1, 4, 4, 4), dtype=jnp.complex64)
    state = state.at[0, 0, 1, 0, :].set(0.2 + 0.1j)
    project_state = _make_hermitian_projector(np.asarray(grid.ky), nx=grid.kx.size)
    state = project_state(state)
    nonlinear_only = only_terms(nonlinear=1.0)
    run = partial(integrate_nonlinear_sheared, state, grid, geom, params, cache=cache)
    for method in ("rk2", "rk3"):
        reference_state, reference_fields = integrate_nonlinear_cached(
            jnp.asarray(np.asarray(state).copy()),
            cache,
            params,
            dt=0.02,
            steps=2,
            method=method,
            terms=nonlinear_only,
            compressed_real_fft=True,
        )
        options = dict(dt=0.02, steps=2, shear_rate=0.0, method=method)
        sheared_state, sheared_fields = run(terms=nonlinear_only, **options)
        np.testing.assert_allclose(sheared_state, reference_state, atol=2.0e-7)
        np.testing.assert_allclose(sheared_fields.phi, reference_fields.phi, atol=2e-7)
        np.testing.assert_allclose(
            sheared_state, project_state(sheared_state), atol=1e-7
        )
        state_only = run(terms=nonlinear_only, return_fields=False, **options)
        np.testing.assert_allclose(state_only, reference_state, atol=2.0e-7)

    disabled = TermConfig(*([0.0] * 12))
    remapped_state, _ = run(
        dt=0.4, steps=3, shear_rate=1.0, method="rk2", terms=disabled
    )
    expected = nonlinear_projection.advance_shearing_coordinates(
        state,
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=1.0,
        previous_time=0.0,
        time=1.2,
        dealias_mask=grid.dealias_mask,
    ).state
    np.testing.assert_allclose(remapped_state, project_state(expected), atol=2.0e-7)

    with pytest.raises(ValueError, match="steps must be at least one"):
        run(dt=0.1, steps=0, shear_rate=1.0)
    with pytest.raises(ValueError, match="method must be"):
        run(dt=0.1, steps=1, shear_rate=1.0, method="rk4")


@pytest.mark.parametrize("method", ["rk2", "rk3", "imex"])
def test_linked_sheared_integrator_has_exact_zero_shear_trajectory_identity(
    method: str,
) -> None:
    # Both trajectories run with ``compressed_real_fft=False``, and that bracket
    # is defined on the two-sided ky axis only.
    grid = spectral_grid(8, 4, 8, boundary="linked", ky_layout="full")
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(rho_star=0.3, nu_hyper=0.0, nu_hyper_m=0.0)
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)
    state = jnp.zeros((1, 2, 4, 8, 8), dtype=jnp.complex64)
    state = state.at[0, 0, 1, 0, :].set(0.2 + 0.1j)
    state = _make_hermitian_projector(np.asarray(grid.ky), nx=grid.kx.size)(state)
    streaming_only = only_terms(streaming=1.0)
    state_host = np.asarray(state)

    reference_state, reference_fields = integrate_nonlinear_cached(
        jnp.asarray(state_host.copy()),
        cache,
        params,
        dt=0.01,
        steps=2,
        method=method,
        terms=streaming_only,
        compressed_real_fft=False,
    )
    sheared_state, sheared_fields = integrate_nonlinear_sheared(
        jnp.asarray(state_host.copy()),
        grid,
        geom,
        params,
        dt=0.01,
        steps=2,
        shear_rate=0.0,
        method=method,
        cache=cache,
        terms=streaming_only,
        compressed_real_fft=False,
    )

    # Same arithmetic on two routes, but a GPU fuses them differently: in float32
    # the identity holds to about 20 ulp of the 0.2 peak (2.7e-7 on an A100).
    atol = by_precision(2.0e-7, 1.0e-6)
    np.testing.assert_allclose(sheared_state, reference_state, atol=atol)
    np.testing.assert_allclose(sheared_fields.phi, reference_fields.phi, atol=atol)


def test_linked_sheared_cache_preserves_chains_and_has_correct_tangent() -> None:
    grid = spectral_grid(8, 4, 8, boundary="linked")
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(rho_star=0.3, nu_hyper=0.0, nu_hyper_m=0.0)
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)

    def shifted_cache(displacement):
        effective_kx = cache.kx_grid - cache.ky_grid * displacement
        return update_linear_cache_for_sheared_kx(
            cache, grid, geom, params, effective_kx
        )

    updated = shifted_cache(jnp.asarray(0.17, dtype=cache.kx_grid.dtype))
    np.testing.assert_array_equal(updated.kx_link_plus, cache.kx_link_plus)
    np.testing.assert_array_equal(updated.kx_link_minus, cache.kx_link_minus)
    for ky_index in range(cache.kx_link_plus.shape[0]):
        valid = np.asarray(cache.kx_link_mask_plus[ky_index])
        linked = np.asarray(cache.kx_link_plus[ky_index])[valid]
        source = np.arange(cache.kx_link_plus.shape[1])[valid]
        before = np.asarray(
            cache.kx_grid[ky_index, linked] - cache.kx_grid[ky_index, source]
        )
        after = np.asarray(
            updated.kx_grid[ky_index, linked] - updated.kx_grid[ky_index, source]
        )
        np.testing.assert_allclose(after, before, atol=2.0e-7)

    def objective(displacement):
        return jnp.sum(shifted_cache(displacement).kperp2 ** 2)

    displacement = jnp.asarray(0.17, dtype=cache.kx_grid.dtype)
    _, tangent = jax.jvp(objective, (displacement,), (jnp.ones_like(displacement),))
    step = jnp.asarray(1.0e-3, dtype=displacement.dtype)
    finite_difference = (
        objective(displacement + step) - objective(displacement - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=2.0e-3, atol=2.0e-4)


def _small_sheared_transport_case():
    # The sheared-transport routes evaluate the bracket with full complex
    # transforms unless asked otherwise, and the state is built by completing
    # the Hermitian partners, so this case lives on the two-sided ky axis.
    grid = spectral_grid(4, 4, 4, ky_layout="full")
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(
        rho_star=1.0, nu_hyper=0.0, nu_hyper_m=0.0, tprim=2.0, fprim=0.5
    )
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=4)
    state = jnp.zeros((1, 4, 4, 4, 4), dtype=jnp.complex64)
    state = state.at[0, 0, 1, 0, :].set(
        jnp.asarray([0.2 + 0.1j, 0.1 - 0.05j, 0.15 + 0.02j, 0.07 - 0.03j])
    )
    state = state.at[0, 2, 1, 1, :].set(0.03 + 0.02j)
    state = _make_hermitian_projector(np.asarray(grid.ky), nx=grid.kx.size)(state)
    terms = TermConfig(collisions=0.0, hypercollisions=0.0, end_damping=0.0)
    return grid, geom, params, cache, state, terms


def _transport_runner():
    """The small sheared case and a runner ``run(state, **options)`` bound to it."""
    grid, geom, params, cache, state, terms = _small_sheared_transport_case()

    def run(G, *, route=integrate_nonlinear_sheared_transport, **options):
        options = {"cache": cache, "terms": terms, **options}
        return route(G, grid, geom, params, **options)

    return SimpleNamespace(
        grid=grid, geom=geom, params=params, cache=cache, state=state, terms=terms
    ), run


def test_sheared_imex_rejects_unvalidated_adaptive_and_collision_routes() -> None:
    case, run = _transport_runner()
    options = dict(dt=0.02, steps=2, shear_rate=0.1, method="imex")
    with pytest.raises(ValueError, match="requires fixed_dt=True"):
        run(case.state, fixed_dt=False, **options)
    with pytest.raises(NotImplementedError, match="custom collision operators"):
        run(
            case.state,
            route=integrate_nonlinear_sheared,
            collision_operator=object(),
            **options,
        )


@pytest.mark.parametrize("method", ["rk2", "imex"])
def test_sheared_transport_trace_matches_canonical_final_heat_flux(method: str) -> None:
    case, run = _transport_runner()
    trace = run(case.state, dt=0.02, steps=3, shear_rate=0.0, method=method)

    np.testing.assert_allclose(trace.time, [0.02, 0.04, 0.06], rtol=1.0e-6)
    assert trace.heat_flux.shape == (3, 1)
    _, flux_fac = fieldline_quadrature_weights(case.geom, case.grid)
    _, final_fields = nonlinear_rhs_cached(
        trace.final_state,
        case.cache,
        case.params,
        case.terms,
        compressed_real_fft=False,
    )
    zeros = jnp.zeros_like(final_fields.phi)
    expected = heat_flux_species(
        trace.final_state,
        final_fields.phi,
        zeros,
        zeros,
        case.cache,
        case.grid,
        case.params,
        flux_fac,
    )
    np.testing.assert_allclose(trace.heat_flux[-1], expected, rtol=2.0e-6, atol=2.0e-7)


def test_sheared_transport_compressed_bracket_matches_full_fractional_phase() -> None:
    case, run = _transport_runner()
    options = dict(
        dt=0.017, steps=3, shear_rate=0.37, method="rk3", differentiable=False
    )
    full = run(case.state, compressed_real_fft=False, **options)
    compressed = run(case.state, compressed_real_fft=True, **options)

    np.testing.assert_allclose(compressed.time, full.time, atol=1.0e-7)
    for name in ("final_state", "heat_flux"):
        np.testing.assert_allclose(
            getattr(compressed, name), getattr(full, name), rtol=2.0e-5, atol=2.0e-7
        )


def test_sheared_transport_scale_does_not_change_trajectory() -> None:
    case, run = _transport_runner()
    options = dict(dt=0.02, steps=2, shear_rate=0.2)
    base = run(case.state, **options)
    scaled = run(case.state, flux_scale=3.0, **options)
    fast = run(case.state, differentiable=False, **options)

    np.testing.assert_allclose(scaled.final_state, base.final_state, atol=2.0e-7)
    np.testing.assert_allclose(scaled.heat_flux, 3.0 * base.heat_flux, atol=2.0e-7)
    np.testing.assert_allclose(fast.final_state, base.final_state, atol=2.0e-7)
    np.testing.assert_allclose(fast.heat_flux, base.heat_flux, atol=2.0e-7)


def test_sheared_transport_adaptive_cfl_records_accepted_time_steps() -> None:
    case, run_case = _transport_runner()

    def run(amplitude):
        return run_case(
            amplitude * case.state,
            dt=0.02,
            steps=4,
            shear_rate=0.1,
            method="rk3",
            fixed_dt=False,
            dt_min=1.0e-7,
            dt_max=0.02,
            cfl=0.9,
        )

    amplitude = jnp.asarray(1.0e5, dtype=jnp.float32)
    trace = run(amplitude)

    accepted_dt = np.diff(np.concatenate(([0.0], np.asarray(trace.time))))
    assert np.all(np.isfinite(accepted_dt))
    assert np.all(accepted_dt > 0.0)
    assert np.max(accepted_dt) <= 0.02 + 1.0e-7
    assert np.min(accepted_dt) < 0.019
    assert np.all(np.isfinite(np.asarray(trace.heat_flux)))

    def final_time(scale):
        return run(scale).time[-1]

    _, tangent = jax.jvp(final_time, (amplitude,), (jnp.ones_like(amplitude),))
    step = 100.0
    finite_difference = (
        final_time(amplitude + step) - final_time(amplitude - step)
    ) / (2.0 * step)
    np.testing.assert_allclose(tangent, finite_difference, rtol=1.0e-3, atol=1.0e-12)


def test_sheared_transport_restart_preserves_physical_time_and_state() -> None:
    case, run = _transport_runner()
    options = dict(dt=0.02, shear_rate=0.2, method="rk3", differentiable=False)
    complete = run(case.state, steps=4, **options)
    first = run(case.state, steps=2, **options)
    second = run(
        first.final_state,
        steps=2,
        initial_time=first.time[-1],
        initial_dt=first.time[-1] - first.time[-2],
        **options,
    )

    np.testing.assert_allclose(second.final_state, complete.final_state, atol=3.0e-7)
    np.testing.assert_allclose(
        jnp.concatenate((first.time, second.time)), complete.time, atol=1.0e-7
    )
    np.testing.assert_allclose(
        jnp.concatenate((first.heat_flux, second.heat_flux)),
        complete.heat_flux,
        rtol=2.0e-6,
        atol=2.0e-7,
    )


@pytest.mark.parametrize("method", ["rk2", "imex"])
def test_sheared_transport_gradient_matches_tangent_and_finite_difference(
    method: str,
) -> None:
    jax.clear_caches()
    case, run = _transport_runner()

    def objective(shear_rate):
        trace = run(case.state, dt=0.02, steps=2, shear_rate=shear_rate, method=method)
        return jnp.mean(trace.heat_flux)

    shear_rate = jnp.asarray(0.2, dtype=jnp.float32)
    _, tangent = jax.jvp(objective, (shear_rate,), (jnp.ones_like(shear_rate),))
    gradient = jax.grad(objective)(shear_rate)
    step = jnp.asarray(0.05, dtype=shear_rate.dtype)
    finite_difference = (
        objective(shear_rate + step) - objective(shear_rate - step)
    ) / (2.0 * step)

    assert np.isfinite(float(gradient))
    np.testing.assert_allclose(tangent, gradient, rtol=3.0e-5, atol=1.0e-11)
    np.testing.assert_allclose(gradient, finite_difference, rtol=5.0e-3, atol=1.0e-10)
    jax.clear_caches()
    gc.collect()


@pytest.mark.parametrize(
    ("method", "minimum_order"),
    [("rk2", 1.8), ("rk3", 2.6), ("imex", 0.8)],
)
def test_sheared_runge_kutta_recovers_observed_order_on_physical_rhs(
    method: str,
    minimum_order: float,
) -> None:
    jax.clear_caches()
    # ``integrate_nonlinear_sheared`` brackets with full complex transforms by
    # default, and the initial state is Hermitian-completed, so the convergence
    # study is run on the two-sided ky axis.
    grid = spectral_grid(4, 4, 4, ky_layout="full")
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(
        rho_star=1.0,
        nu_hyper=0.0,
        nu_hyper_m=0.0,
        tprim=2.0,
        fprim=0.5,
    )
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)
    initial = np.zeros((1, 2, 4, 4, 4), dtype=np.complex64)
    initial[0, 0, 1, 0, :] = np.asarray(
        [0.2 + 0.1j, 0.1 - 0.05j, 0.15 + 0.02j, 0.07 - 0.03j]
    )
    initial[0, 1, 1, 1, :] = 0.03 + 0.02j
    initial = np.asarray(
        _make_hermitian_projector(np.asarray(grid.ky), nx=grid.kx.size)(initial)
    )
    drift_drive = only_terms(curvature=1.0, gradb=1.0, diamagnetic=1.0)

    solutions = []
    final_time = 0.08
    with jax.disable_jit():
        for steps in (2, 4, 8):
            state, _ = integrate_nonlinear_sheared(
                jnp.asarray(initial.copy()),
                grid,
                geom,
                params,
                dt=final_time / steps,
                steps=steps,
                shear_rate=0.3,
                method=method,
                cache=cache,
                terms=drift_drive,
            )
            solutions.append(np.asarray(state))

    coarse_difference = np.linalg.norm(solutions[0] - solutions[1])
    fine_difference = np.linalg.norm(solutions[1] - solutions[2])
    observed_order = np.log(coarse_difference / fine_difference) / np.log(2.0)
    assert observed_order > minimum_order


def test_strong_flow_shear_suppresses_linear_itg_amplitude_after_dt_refinement() -> (
    None
):
    # ``integrate_nonlinear_sheared`` brackets with full complex transforms by
    # default, and the seed is Hermitian-completed, so this deck asks for the
    # two-sided ky axis.
    grid = spectral_grid(
        8, 4, 8, lx=2.0 * np.pi / 0.2, ly=2.0 * np.pi / 0.3, ky_layout="full"
    )
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams(
        rho_star=1.0,
        nu_hyper=0.0,
        nu_hyper_m=0.0,
        tprim=6.9,
        fprim=2.2,
        damp_ends_rate=0.0,
    )
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=4)
    rng = np.random.default_rng(10)
    initial = np.zeros((2, 4, 4, 8, 8), dtype=np.complex64)
    initial[:, :, 1, 0, :] = 1.0e-4 * (
        rng.normal(size=(2, 4, 8)) + 1j * rng.normal(size=(2, 4, 8))
    )
    initial = np.asarray(
        _make_hermitian_projector(np.asarray(grid.ky), nx=grid.kx.size)(initial)
    )
    linear_itg = only_terms(
        streaming=1.0, mirror=1.0, curvature=1.0, gradb=1.0, diamagnetic=1.0
    )

    amplitudes: dict[tuple[float, float], float] = {}
    for dt in (0.02, 0.01):
        for shear_rate in (0.0, 0.5):
            _, fields = integrate_nonlinear_sheared(
                jnp.asarray(initial.copy()),
                grid,
                geom,
                params,
                dt=dt,
                steps=int(round(2.0 / dt)),
                shear_rate=shear_rate,
                method="rk2",
                cache=cache,
                terms=linear_itg,
            )
            amplitudes[(dt, shear_rate)] = float(jnp.linalg.norm(fields.phi[-1]))

    for shear_rate in (0.0, 0.5):
        coarse = amplitudes[(0.02, shear_rate)]
        fine = amplitudes[(0.01, shear_rate)]
        assert abs(coarse - fine) / fine < 0.01
    assert amplitudes[(0.01, 0.5)] / amplitudes[(0.01, 0.0)] < 0.8


def test_collision_damping_and_imex_operator_builder(monkeypatch) -> None:
    cache = SimpleNamespace(lb_lam=jnp.ones((2, 2, 1, 1, 1), dtype=jnp.float32))
    params = SimpleNamespace(nu=0.1)
    term_cfg = TermConfig(collisions=0.5, hypercollisions=2.0)
    monkeypatch.setattr(
        "gkx.operators.nonlinear.collisions.hypercollision_damping",
        lambda cache, params, dtype: jnp.ones_like(cache.lb_lam, dtype=dtype) * 3.0,
    )
    damp = _collision_damping(
        cache, params, term_cfg, jnp.float32, squeeze_species=False
    )
    np.testing.assert_allclose(np.asarray(damp), 2.0 * 3.0)

    cache6 = SimpleNamespace(lb_lam=jnp.ones((1, 2, 2, 1, 1, 1), dtype=jnp.float32))
    monkeypatch.setattr(
        "gkx.operators.nonlinear.collisions.hypercollision_damping",
        lambda cache, params, dtype: jnp.ones_like(cache.lb_lam, dtype=dtype),
    )
    squeezed = _collision_damping(
        cache6,
        SimpleNamespace(nu=0.4),
        TermConfig(collisions=1.0, hypercollisions=1.0),
        jnp.float32,
        squeeze_species=True,
    )
    assert squeezed.shape == (2, 2, 1, 1, 1)

    cache_low_rank = SimpleNamespace(
        lb_lam=jnp.ones((2, 2), dtype=jnp.float32),
        b=jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
    )
    monkeypatch.setattr(
        "gkx.operators.nonlinear.collisions.hypercollision_damping",
        lambda cache, params, dtype: jnp.ones((1, 2, 2, 1, 1, 1), dtype=dtype),
    )
    squeezed_low_rank = _collision_damping(
        cache_low_rank,
        SimpleNamespace(nu=jnp.asarray([0.4], dtype=jnp.float32)),
        TermConfig(collisions=1.0, hypercollisions=1.0),
        jnp.float32,
        squeeze_species=True,
    )
    assert squeezed_low_rank.shape == (2, 2, 1, 1, 1)
    np.testing.assert_allclose(np.asarray(squeezed_low_rank), 1.0)

    monkeypatch.setattr(
        "gkx.operators.nonlinear.policies._build_implicit_operator",
        lambda *args, **kwargs: (
            jnp.zeros((1, 2, 2, 1, 1, 1), dtype=jnp.complex64),
            (1, 2, 2, 1, 1, 1),
            4,
            jnp.asarray(0.1, dtype=jnp.float32),
            None,
            lambda x: x,
            True,
        ),
    )
    op = build_nonlinear_imex_operator(
        jnp.zeros((2, 2, 1, 1, 1), dtype=jnp.complex64),
        SimpleNamespace(),
        SimpleNamespace(),
        dt=0.1,
    )
    assert op.shape == (1, 2, 2, 1, 1, 1)
    assert op.squeeze_species is True


def test_nonlinear_cfl_frequency_components_recovers_spectral_gradient_cfl() -> None:
    """CFL estimate should reduce to the pseudo-spectral derivative maximum."""

    ny = nx = 4
    kx = jnp.asarray([0.0, 1.0, -2.0, -1.0], dtype=jnp.float32)
    ky = jnp.asarray([0.0, 1.0, -2.0, -1.0], dtype=jnp.float32)
    ky_grid, kx_grid = jnp.meshgrid(ky, kx, indexing="ij")
    grid = SimpleNamespace(ky=ky, kx=kx)
    cache = SimpleNamespace(kx_grid=kx_grid, ky_grid=ky_grid)

    def _sin_x_hat(amplitude: float) -> jnp.ndarray:
        # Coefficients for amplitude * sin(x); irfft/ifft paths multiply by N.
        field = jnp.zeros((ny, nx, 1), dtype=jnp.complex64)
        field = field.at[0, 1, 0].set(-0.5j * amplitude)
        return field.at[0, -1, 0].set(0.5j * amplitude)

    phi_amp = 1.25
    apar_amp = 0.5
    bpar_amp = 0.25
    vpar_max = 2.0
    muB_max = 3.0
    fields = FieldState(
        phi=_sin_x_hat(phi_amp),
        apar=_sin_x_hat(apar_amp),
        bpar=_sin_x_hat(bpar_amp),
    )

    omega_x, omega_y = _nonlinear_cfl_frequency_components(
        fields,
        grid,
        cache,
        compressed_real_fft=False,
        kx_max=5.0,
        ky_max=3.0,
        kxfac=-2.0,
        vpar_max=vpar_max,
        muB_max=muB_max,
    )

    expected_vmax_y = phi_amp + vpar_max * apar_amp + muB_max * bpar_amp
    assert float(omega_x) == pytest.approx(0.0, abs=1.0e-6)
    assert float(omega_y) == pytest.approx(
        0.5 * 2.0 * 3.0 * expected_vmax_y, rel=1.0e-6
    )


_SI = "gkx.solvers.nonlinear.diagnostics"
_DI = "gkx.solvers.nonlinear.diagnostics"


def _diag_call(fn, G0=None, **kwargs):
    if G0 is None:
        G0 = jnp.zeros((2, 2, 1, 1, 2), dtype=jnp.complex64)
    ns3 = (SimpleNamespace(), SimpleNamespace(), SimpleNamespace())
    return fn(G0, *ns3, dt=0.1, steps=2, **kwargs)


def test_integrate_nonlinear_builds_cache_and_rejects_bad_shape(monkeypatch) -> None:
    calls: list[tuple[int, int]] = []
    patch_attrs(
        monkeypatch,
        _SI,
        ensure_flux_tube_geometry_data=lambda geom, z: "geom_eff",
        build_linear_cache=lambda grid, geom, params, Nl, Nm: (
            calls.append((Nl, Nm)) or "cache"
        ),
        integrate_nonlinear_cached=lambda *a, **k: ("G_out", "fields_out"),
    )
    grid = SimpleNamespace(z=np.array([-1.0, 0.0, 1.0, 2.0]))
    for shape in ((2, 3, 1, 1, 4), (1, 2, 3, 1, 1, 4)):
        G0 = jnp.zeros(shape, dtype=jnp.complex64)
        out = integrate_nonlinear(G0, grid, object(), object(), dt=0.1, steps=2)
        assert out == ("G_out", "fields_out")
    assert calls == [(2, 3), (2, 3)]

    with pytest.raises(ValueError):
        integrate_nonlinear(
            jnp.zeros((2, 2), dtype=jnp.complex64),
            SimpleNamespace(z=np.array([0.0])),
            object(),
            object(),
            dt=0.1,
            steps=2,
        )


def test_nonlinear_diagnostics_routes_explicit_imex_and_state(monkeypatch) -> None:
    payload = ("t_explicit", "diag_explicit", "G_final", "fields_final")
    patch_attrs(
        monkeypatch,
        _DI,
        integrate_nonlinear_imex_diagnostics=lambda *a, **k: ("t_imex", "diag_imex"),
        _integrate_nonlinear_explicit_diagnostics_impl=lambda *a, **k: payload,
    )
    imex = _diag_call(integrate_nonlinear_explicit_diagnostics, method="imex")
    assert imex == ("t_imex", "diag_imex")
    explicit = _diag_call(integrate_nonlinear_explicit_diagnostics, method="rk3")
    assert explicit == payload[:2]
    state = _diag_call(integrate_nonlinear_explicit_diagnostics_state, method="rk3")
    assert state == payload
    with pytest.raises(ValueError):
        _diag_call(integrate_nonlinear_explicit_diagnostics_state, method="imex")


def test_explicit_diagnostics_impl_rejects_imex_and_bad_state_rank(
    monkeypatch,
) -> None:
    monkeypatch.setattr(f"{_DI}.ensure_flux_tube_geometry_data", lambda geom, z: geom)
    grid = SimpleNamespace(z=np.array([0.0]))
    cases = [
        (
            (1, 1, 1, 1, 1),
            "imex",
            object(),
            "Final-state runtime diagnostics helper only supports explicit methods",
        ),
        ((2, 2), "rk2", None, "G0 must have shape"),
    ]
    for shape, method, cache, match in cases:
        with pytest.raises(ValueError, match=match):
            _integrate_nonlinear_explicit_diagnostics_impl(
                jnp.zeros(shape, dtype=jnp.complex64),
                grid,
                object(),
                object(),
                dt=0.1,
                steps=1,
                method=method,
                cache=cache,
            )


def _ones_tuple(*shapes):
    return tuple(jnp.ones(shape, dtype=jnp.float32) for shape in shapes)


def _diag_grid_cache(ky, kx, **cache_extra):
    grid = SimpleNamespace(
        ky=np.array(ky, dtype=float),
        kx=np.array(kx, dtype=float),
        z=np.array([0.0, 1.0], dtype=float),
        dealias_mask=np.ones((len(ky), len(kx)), dtype=bool),
    )
    cache = SimpleNamespace(
        ky=jnp.asarray(grid.ky),
        kx=jnp.asarray(grid.kx),
        kxfac=1.0,
        l=jnp.asarray([0], dtype=jnp.int32),
        m=jnp.asarray([[0]], dtype=jnp.int32),
        **cache_extra,
    )
    return grid, cache


def _diag_stubs(mask_shape, *, rhs, fields_fn) -> dict[str, object]:
    """The geometry, quadrature, CFL and RHS stubs every diagnostic-impl test uses."""
    return dict(
        ensure_flux_tube_geometry_data=lambda geom, z: geom,
        fieldline_quadrature_weights=lambda geom, grid: (
            jnp.ones((grid.z.size,), dtype=jnp.float32),
            jnp.asarray(1.0),
        ),
        _diagnostic_omega_mode_mask=lambda *a, **k: jnp.ones(mask_shape, dtype=bool),
        _linear_frequency_bound=lambda *a, **k: np.zeros(3, dtype=float),
        _laguerre_velocity_max=lambda nl, **_: 0.0,
        nonlinear_rhs_cached=rhs,
        compute_fields_cached=fields_fn,
    )


def _null_cache() -> SimpleNamespace:
    names = "Jl JlB sqrt_m sqrt_m_p1 kx_grid ky_grid dealias_mask laguerre_to_grid"
    names += " laguerre_to_spectral laguerre_roots laguerre_j0 laguerre_j1_over_alpha b"
    return SimpleNamespace(kxfac=1.0, **dict.fromkeys(names.split()))


def _identity_operator(shape) -> SimpleNamespace:
    return SimpleNamespace(
        shape=shape,
        dt_val=jnp.asarray(0.1, dtype=jnp.float32),
        precond_op=lambda x: x,
        matvec=lambda x: x,
        squeeze_species=False,
        state_dtype=jnp.complex64,
    )


def _zero_phi_fields(nz: int = 2) -> FieldState:
    phi = jnp.zeros((1, 1, nz), dtype=jnp.complex64)
    return FieldState(phi=phi, apar=None, bpar=None)


def test_explicit_diagnostics_impl_applies_fixed_mode_collision_and_stride(
    monkeypatch,
) -> None:
    grid, cache = _diag_grid_cache(
        [0.0, 0.2], [0.0], lb_lam=jnp.ones((1, 1, 1, 2, 1, 2), dtype=jnp.float32)
    )
    params = SimpleNamespace(tz=jnp.asarray([1.0]), vth=jnp.asarray([1.0]), nu=0.2)
    fields = FieldState(
        phi=jnp.ones((2, 1, 2), dtype=jnp.complex64), apar=None, bpar=None
    )
    five = ((1,), (1, 1), (1, 1), (1, 1), (1, 1))

    def _fake_collision_split(G_state, damping, dt_local, scheme):
        assert scheme == "exp"
        return G_state + 5.0

    patch_attrs(
        monkeypatch,
        _DI,
        **_diag_stubs(
            (2, 1),
            rhs=lambda G, *a, **k: (jnp.ones_like(G), fields),
            fields_fn=lambda *a, **k: fields,
        ),
        _instantaneous_growth_rate_step=lambda *a, **k: (
            jnp.ones((2, 1), dtype=jnp.float32) * 2.0,
            jnp.ones((2, 1), dtype=jnp.float32) * -3.0,
        ),
        phi2_resolved=lambda *a, **k: (jnp.asarray(1.0), *_ones_tuple(*[(1,)] * 7)),
        distribution_free_energy_resolved=lambda *a, **k: _ones_tuple(*five, (1, 1)),
        electrostatic_field_energy_resolved=lambda *a, **k: _ones_tuple(*five),
        magnetic_vector_potential_energy_resolved=lambda *a, **k: _ones_tuple(*five),
        heat_flux_channel_resolved_species=lambda *a, **k: (_ones_tuple(*five),) * 3,
        particle_flux_channel_resolved_species=lambda *a, **k: (
            (_ones_tuple(*five),) * 3
        ),
        turbulent_heating_resolved_species=lambda *a, **k: _ones_tuple(*five),
        _collision_damping=lambda *a, **k: jnp.ones((1, 1, 2, 1, 2), jnp.float32),
        _apply_collision_split=_fake_collision_split,
        # the once-per-step collision update evaluates this, not the full RHS
        assemble_rhs_cached=lambda G, *a, **k: (jnp.ones_like(G), fields),
    )

    G0 = jnp.zeros((1, 1, 2, 1, 2), dtype=jnp.complex64)
    G0 = G0.at[..., 1:2, 0:1, :].set(7.0 + 0.0j)
    run = partial(
        _integrate_nonlinear_explicit_diagnostics_impl,
        G0,
        grid,
        SimpleNamespace(),
        params,
        dt=0.1,
        cache=cache,
    )

    for method in ("rk3", "rk4"):
        t_branch, diag_branch, G_branch, _fields_branch = run(
            steps=1,
            method=method,
            terms=TermConfig(),
            sample_stride=1,
            diagnostics_stride=1,
            omega_ky_index=1,
            omega_kx_index=0,
        )
        np.testing.assert_allclose(np.asarray(t_branch), [0.1])
        np.testing.assert_allclose(np.asarray(diag_branch.gamma_t), [2.0])
        assert G_branch.shape == G0.shape

    with pytest.raises(ValueError):
        run(steps=1, method="not-a-method")

    t, diag, G_final, fields_final = run(
        steps=3,
        method="rk2",
        terms=TermConfig(collisions=1.0, hypercollisions=0.0),
        sample_stride=1,
        diagnostics_stride=2,
        collision_split=True,
        collision_scheme="exp",
        fixed_mode_ky_index=1,
        fixed_mode_kx_index=0,
    )

    np.testing.assert_allclose(np.asarray(t), [0.1, 0.3])
    np.testing.assert_allclose(np.asarray(diag.gamma_t), [2.0, 2.0])
    np.testing.assert_allclose(np.asarray(G_final[..., 1:2, 0:1, :]), 7.0)
    assert np.all(np.asarray(G_final[..., 0:1, 0:1, :]) > 0.0)
    assert diag.resolved is not None
    for field_info in dataclass_fields(ResolvedDiagnostics):
        resolved_value = getattr(diag.resolved, field_info.name)
        assert resolved_value is not None
        assert np.asarray(resolved_value).shape[0] == np.asarray(t).shape[0]
    assert fields_final.phi.shape == (2, 1, 2)


def test_integrate_nonlinear_imex_diagnostics_rejects_bad_shape(monkeypatch) -> None:
    monkeypatch.setattr(f"{_DI}.ensure_flux_tube_geometry_data", lambda geom, z: geom)
    with pytest.raises(ValueError):
        integrate_nonlinear_imex_diagnostics(
            jnp.zeros((2, 2), dtype=jnp.complex64),
            SimpleNamespace(z=np.array([0.0])),
            object(),
            object(),
            dt=0.1,
            steps=2,
        )


def test_integrate_nonlinear_imex_cached_shape_mismatch_and_zero_nonlinear(
    monkeypatch,
) -> None:
    G0 = jnp.zeros((2, 2, 1, 1, 2), dtype=jnp.complex64)
    with pytest.raises(ValueError):
        integrate_nonlinear_imex_cached(
            G0,
            SimpleNamespace(),
            SimpleNamespace(),
            dt=0.1,
            steps=2,
            implicit_operator=_identity_operator((1, 2, 2, 1, 1, 2)),
        )

    gmres_calls: list[int] = []
    monkeypatch.setattr(
        "gkx.solvers.linear.implicit.gmres",
        lambda matvec, rhs, **kwargs: KrylovSolution(
            gmres_calls.append(rhs.size) or rhs,
            jnp.zeros((), dtype=jnp.float32),
            jnp.asarray(0, dtype=jnp.int32),
            True,
            None,
        ),
    )
    patch_attrs(
        monkeypatch,
        _SI,
        assemble_rhs_cached_jit=lambda G, *a, **k: (
            jnp.zeros_like(G),
            _zero_phi_fields(),
        ),
        compute_fields_cached=_raise("nonlinear path should stay off"),
    )

    G_out, fields_t = integrate_nonlinear_imex_cached(
        G0,
        _null_cache(),
        _SPECIES_PARAMS,
        dt=0.1,
        steps=2,
        terms=TermConfig(nonlinear=0.0),
        implicit_operator=_identity_operator(G0.shape),
    )

    assert gmres_calls
    assert G_out.shape == G0.shape
    assert fields_t.phi.shape[0] == 2


# ---- from test_adaptive_chunk_memory.py ----
# The adaptive chunk loop must not accumulate what it is about to discard.


CHUNK_SAMPLES = 7


CHUNK_COUNT = 5


DT_CHUNK_MEMORY = 0.5


T_MAX = (CHUNK_SAMPLES - 1) * DT_CHUNK_MEMORY * CHUNK_COUNT


def _chunk(index: int) -> SimulationDiagnostics:
    """A chunk whose payload carries its own global sample id."""

    sample_id = np.arange(CHUNK_SAMPLES, dtype=float) + index * CHUNK_SAMPLES
    zeros = np.zeros(CHUNK_SAMPLES)
    return SimulationDiagnostics(
        t=np.arange(CHUNK_SAMPLES, dtype=float) * DT_CHUNK_MEMORY,
        dt_t=np.full(CHUNK_SAMPLES, DT_CHUNK_MEMORY),
        dt_mean=np.asarray(DT_CHUNK_MEMORY),
        gamma_t=sample_id,
        omega_t=zeros,
        Wg_t=zeros,
        Wphi_t=zeros,
        Wapar_t=zeros,
        heat_flux_t=sample_id,
        particle_flux_t=zeros,
        energy_t=zeros,
        resolved=ResolvedDiagnostics(Phi2_kxt=sample_id.reshape(-1, 1)),
    )


def _run(*, stride: int, spill_dir: Path | None = None):
    remaining = iter(range(CHUNK_COUNT))

    def integrate_chunk(_show_progress, _remaining_time):
        return None, _chunk(next(remaining)), object(), object()

    return run_adaptive_runtime_chunk_loop(
        integrate_chunk=integrate_chunk,
        t_max=T_MAX,
        chunk_steps=CHUNK_SAMPLES,
        label="memory-test",
        diagnostics_stride=stride,
        spill_dir=spill_dir,
    )


def test_disk_spill_is_a_storage_choice_not_a_different_answer(tmp_path) -> None:
    in_ram = _run(stride=3).diagnostics
    on_disk = _run(stride=3, spill_dir=tmp_path / "spill").diagnostics

    assert np.array_equal(np.asarray(in_ram.gamma_t), np.asarray(on_disk.gamma_t)), (
        "spilling chunks to disk changed the retained time series"
    )
    assert in_ram.resolved is not None and on_disk.resolved is not None
    assert np.array_equal(
        np.asarray(in_ram.resolved.Phi2_kxt), np.asarray(on_disk.resolved.Phi2_kxt)
    ), "the resolved payload did not survive the spill round trip"


# ---- from test_nonlinear_window_gradient_matrix.py ----
# AD-vs-finite-difference coverage matrix for the production heat-flux window.


NX, NY, NZ = 16, 16, 8


NL, NM = 2, 4


DT_WINDOW_GRADIENT = 0.004


STEPS = 6


TAIL = 4


ES_TERMS = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)


EM_TERMS = TermConfig(nonlinear=1.0, apar=1.0, bpar=1.0)


IONS = Species(
    charge=1.0, mass=1.0, density=1.0, temperature=1.0, tprim=2.49, fprim=0.8
)


ELECTRONS = Species(
    charge=-1.0, mass=2.7e-4, density=1.0, temperature=1.0, tprim=2.49, fprim=0.8
)


SECOND_ION = Species(
    charge=1.0, mass=2.0, density=0.2, temperature=1.0, tprim=1.8, fprim=0.5
)


# The steps below were chosen for float64, where they leave the centered
# difference truncation-limited. Under float32 the same difference is
# roundoff-limited, with relative error about eps32 |Q| / (h |dQ/dp|): 3e-3 to
# 1.2 at these steps, because the window is only weakly sensitive to its design
# parameters (|p dQ/dp| / |Q| is 2.7e-4 for the hypercollision rate). A float32
# run therefore keeps its float32 adjoint and checks it against the same centered
# difference evaluated in float64.
X64_WINDOW_RTOL = 1.0e-6


# Float32 roundoff of this six-step window relative to the same window in
# float64, for the value and the reverse-mode gradient alike: at most 5.7e-6
# (48 float32 ulps) across the matrix on XLA:CPU. The bound carries a 4x margin
# for another CPU's fusion choices. Measured in plan/log.md, Q14.
F32_WINDOW_ROUNDOFF = 2.5e-5


def _float64_active() -> bool:
    return bool(jax.config.read("jax_enable_x64"))


def _build_case_grid():
    cfg = CycloneBaseCase(grid=GridConfig(Nx=NX, Ny=NY, Nz=NZ, Lx=6.0, Ly=6.0))
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    return grid, geom


@pytest.fixture(scope="module")
def case_grid():
    return _build_case_grid()


def _seed(grid, n_species: int, key: int) -> jnp.ndarray:
    """Deterministic low-amplitude state standing in for a saturated one."""

    rng = np.random.default_rng(key)
    shape = (n_species, NL, NM, grid.ky.size, grid.kx.size, grid.z.size)
    draw = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    return jnp.asarray(1.0e-4 * draw, dtype=jnp.complex128)


class HermiteLaguerreDrag:
    """Custom collision model whose rate is a traced design parameter.

    ``integrate_nonlinear`` has always accepted ``collision_operator``; the
    differentiable window did not, so a run saturated with a custom operator and
    then differentiated returned the derivative of a *different* model. This
    operator exists to test that the rate reaches the gradient at all.
    """

    def __init__(self, nu):
        self.nu = nu

    def apply(self, context):
        state = context.distribution
        offset = state.ndim - 5
        n_laguerre, n_hermite = state.shape[offset : offset + 2]
        ell = jnp.arange(n_laguerre).reshape((n_laguerre, 1, 1, 1, 1))
        hermite = jnp.arange(n_hermite).reshape((1, n_hermite, 1, 1, 1))
        rate = jnp.asarray(self.nu) * (hermite + 2.0 * ell)
        return -rate * state


def _window(grid, geom, state, params, *, terms, method, collision, checkpoint):
    return nonlinear_heat_flux_window(
        state,
        grid,
        geom,
        params,
        dt=DT_WINDOW_GRADIENT,
        steps=STEPS,
        method=method,
        tail_steps=TAIL,
        terms=terms,
        checkpoint=checkpoint,
        compressed_real_fft=True,
        collision_operator=collision,
    )


def _drive_case(grid, geom, params, terms, method, state, collision=None):
    """Differentiate a uniform multiplier on the per-species ``a/L_T`` drive."""

    def evaluate(scale, checkpoint=True):
        scaled = replace(params, tprim=jnp.asarray(params.tprim) * scale)
        return _window(
            grid,
            geom,
            state,
            scaled,
            terms=terms,
            method=method,
            collision=collision,
            checkpoint=checkpoint,
        )

    return evaluate, jnp.asarray(1.0), 1.0e-4


def _rk2_window_by(grid, geom, state, make_params, terms, collision=None):
    """The rk2 window as a function of one scalar design parameter."""

    def evaluate(value, checkpoint=True):
        return _window(
            grid,
            geom,
            state,
            make_params(value),
            terms=terms,
            method="rk2",
            collision=None if collision is None else collision(value),
            checkpoint=checkpoint,
        )

    return evaluate


def _build_case(name, grid, geom):
    if name in ("baseline_es_rk2", "baseline_es_rk3", "baseline_es_rk4"):
        method = name.rsplit("_", 1)[1]
        return _drive_case(
            grid, geom, LinearParams(), ES_TERMS, method, _seed(grid, 1, 17)
        )

    if name == "multispecies_kinetic_electrons":
        params = build_linear_params([IONS, ELECTRONS], tau_e=1.0)
        return _drive_case(grid, geom, params, ES_TERMS, "rk2", _seed(grid, 2, 19))

    if name == "multispecies_two_ions":
        params = build_linear_params([IONS, SECOND_ION], tau_e=1.0)
        return _drive_case(grid, geom, params, ES_TERMS, "rk2", _seed(grid, 2, 19))

    if name == "electromagnetic_d_beta":
        base = LinearParams(beta=0.02, fapar=1.0)
        by_beta = _rk2_window_by(
            grid, geom, _seed(grid, 1, 23), lambda b: replace(base, beta=b), EM_TERMS
        )
        return by_beta, jnp.asarray(0.02), 1.0e-6

    if name == "electromagnetic_d_drive":
        return _drive_case(
            grid,
            geom,
            LinearParams(beta=0.02, fapar=1.0),
            EM_TERMS,
            "rk2",
            _seed(grid, 1, 23),
        )

    if name == "custom_collisions_d_nu":
        terms = TermConfig(nonlinear=1.0, collisions=1.0, apar=0.0, bpar=0.0)
        by_nu = _rk2_window_by(
            grid,
            geom,
            _seed(grid, 1, 29),
            lambda _nu: LinearParams(),
            terms,
            collision=HermiteLaguerreDrag,
        )
        return by_nu, jnp.asarray(0.3), 1.0e-5

    if name == "hypercollisions_d_nu_hyper_m":
        base = LinearParams(
            nu_hyper_m=0.5, nu_hyper_l=0.5, p_hyper_m=6.0, p_hyper_l=6.0
        )
        terms = TermConfig(nonlinear=1.0, hypercollisions=1.0, apar=0.0, bpar=0.0)
        by_hyper = _rk2_window_by(
            grid, geom, _seed(grid, 1, 31), lambda v: replace(base, nu_hyper_m=v), terms
        )
        # The hypercollisional sensitivity is ~3 decades below the window value,
        # so a 1e-5 step differences two nearly equal numbers; 1e-3 is where the
        # centered difference is truncation- rather than roundoff-limited.
        return by_hyper, jnp.asarray(0.5), 1.0e-3

    if name == "combined_ms_em_coll_hyper_rk3":
        params = build_linear_params(
            [IONS, ELECTRONS],
            tau_e=1.0,
            beta=0.02,
            fapar=1.0,
            nu_hyper_m=0.5,
            nu_hyper_l=0.5,
            p_hyper_m=6.0,
            p_hyper_l=6.0,
        )
        terms = TermConfig(
            nonlinear=1.0, apar=1.0, bpar=1.0, collisions=1.0, hypercollisions=1.0
        )
        return _drive_case(
            grid,
            geom,
            params,
            terms,
            "rk3",
            _seed(grid, 2, 37),
            collision=HermiteLaguerreDrag(0.2),
        )

    raise AssertionError(f"unknown gradient-matrix case {name}")


COVERAGE_MATRIX = (
    "baseline_es_rk2",
    "baseline_es_rk3",
    "baseline_es_rk4",
    "multispecies_kinetic_electrons",
    "multispecies_two_ions",
    "electromagnetic_d_beta",
    "electromagnetic_d_drive",
    "custom_collisions_d_nu",
    "hypercollisions_d_nu_hyper_m",
    "combined_ms_em_coll_hyper_rk3",
)


def _float64_centered_difference(case: str) -> float:
    """The case's centered difference, evaluated in float64 in this process.

    Grid, seed and parameters are rebuilt inside the context, so nothing
    captured at float32 enters the reference.
    """

    with jax.enable_x64(True):
        grid, geom = _build_case_grid()
        evaluate, point, step = _build_case(case, grid, geom)
        upper, lower = evaluate(point + step), evaluate(point - step)
        assert upper.dtype == jnp.float64 and lower.dtype == jnp.float64
        return float((upper - lower) / (2.0 * step))


@pytest.mark.parametrize("case", COVERAGE_MATRIX)
def test_window_gradient_matches_centered_finite_difference(case, case_grid):
    """Every production switch must reach the adjoint of the physical flux."""

    grid, geom = case_grid
    evaluate, point, step = _build_case(case, grid, geom)
    value, gradient = jax.value_and_grad(evaluate)(point)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(gradient) != 0.0, f"{case} left the design parameter disconnected"

    if _float64_active():
        centered = (evaluate(point + step) - evaluate(point - step)) / (2.0 * step)
        rtol = X64_WINDOW_RTOL
    else:
        # The float64 assertion holds the reference within X64_WINDOW_RTOL; the
        # float32 adjoint adds its own roundoff on top.
        centered = _float64_centered_difference(case)
        rtol = X64_WINDOW_RTOL + F32_WINDOW_ROUNDOFF
    np.testing.assert_allclose(
        np.asarray(gradient), np.asarray(centered), rtol=rtol, atol=0.0
    )


def test_block_checkpointed_window_matches_plain_reverse_pass(case_grid):
    """Block checkpointing must not change the value or the gradient.

    Run on the 6-D kinetic-electron state, where the retained block boundaries
    carry a species axis the existing single-species parity test never saw.
    """

    grid, geom = case_grid
    evaluate, point, _step = _build_case("multispecies_kinetic_electrons", grid, geom)
    blocked = jax.value_and_grad(evaluate)(point)
    plain = jax.value_and_grad(lambda value: evaluate(value, False))(point)
    # Blocked and plain are two compilations of the same arithmetic. Each lies
    # within its precision's roundoff of the exact window, so under float32 they
    # lie within twice F32_WINDOW_ROUNDOFF of each other. Float64 keeps 1e-12.
    rtol = 1.0e-12 if _float64_active() else 2.0 * F32_WINDOW_ROUNDOFF
    np.testing.assert_allclose(
        np.asarray(blocked), np.asarray(plain), rtol=rtol, atol=0.0
    )


def test_custom_collision_operator_changes_the_differentiated_window(case_grid):
    """A window that ignored ``collision_operator`` would differentiate other physics."""

    grid, geom = case_grid
    evaluate, point, _step = _build_case("custom_collisions_d_nu", grid, geom)
    with_operator = float(evaluate(point))
    without_operator = float(
        _window(
            grid,
            geom,
            _seed(grid, 1, 29),
            LinearParams(),
            terms=TermConfig(nonlinear=1.0, collisions=1.0, apar=0.0, bpar=0.0),
            method="rk2",
            collision=None,
            checkpoint=True,
        )
    )
    assert with_operator != without_operator


def test_electromagnetic_window_actually_solves_apar_and_bpar(case_grid):
    """Guard the EM rows: a silently electrostatic field solve would still pass FD."""

    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached

    grid, geom = case_grid
    params = LinearParams(beta=0.02, fapar=1.0)
    state = _seed(grid, 1, 23)
    cache = build_linear_cache(grid, geom, params, Nl=NL, Nm=NM)
    _derivative, fields = nonlinear_rhs_cached(
        state, cache, params, EM_TERMS, differentiable=True
    )
    assert fields.apar is not None and float(jnp.max(jnp.abs(fields.apar))) > 0.0
    assert fields.bpar is not None and float(jnp.max(jnp.abs(fields.bpar))) > 0.0


def test_window_beyond_the_divergence_knee_warns(case_grid):
    """A window past the measured knee must say so before it burns the compute.

    The knee is lowered to one step here so the guard is tested for the price of
    a two-step window rather than the 1025 the shipped default would cost.
    """

    with pytest.warns(RuntimeWarning, match="divergence knee"):
        _short_window(case_grid, divergence_knee_steps=1)


def _short_window(case_grid, **kwargs):
    grid, geom = case_grid
    return nonlinear_heat_flux_window(
        _seed(grid, 1, 17),
        grid,
        geom,
        LinearParams(),
        dt=DT_WINDOW_GRADIENT,
        steps=2,
        terms=ES_TERMS,
        **kwargs,
    )


def test_window_at_or_below_the_knee_is_silent(case_grid, recwarn):
    """QA_optimization runs at exactly the knee; that must not warn."""

    _short_window(case_grid, divergence_knee_steps=2)
    _short_window(case_grid)
    assert not [w for w in recwarn if "divergence knee" in str(w.message)]


# --- Q29: the sheared IMEX route carries the same solve status ----------------


def _sheared_imex_deck(ky_layout):
    grid = spectral_grid(4, 4, 4, ky_layout=ky_layout)
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.1)
    params = LinearParams(rho_star=1.0, nu_hyper=0.0, nu_hyper_m=0.0)
    cache = build_linear_cache(grid, geom, params, Nl=1, Nm=2)
    state = jnp.zeros(
        (1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    )
    state = state.at[0, 0, 0, 1, 0, :].set(0.2 + 0.1j)
    return grid, geom, params, cache, state


_Q29_SHEARED = dict(dt=0.02, steps=3, shear_rate=0.5, terms=TermConfig(nonlinear=1.0))
_Q29_STARVED_BUDGET = dict(implicit_tol=1.0e-14, implicit_maxiter=1, implicit_restart=1)
_Q29_GENEROUS_BUDGET = dict(
    implicit_tol=max(1.0e-8, 10 * float(jnp.finfo(jnp.asarray(0.0).dtype).eps)),
    implicit_maxiter=200,
    implicit_restart=20,
)


def _q29_runner(ky_layout, route, method="imex"):
    grid, geom, params, cache, state = _sheared_imex_deck(ky_layout)
    return partial(
        route,
        state,
        grid,
        geom,
        params,
        method=method,
        cache=cache,
        compressed_real_fft=ky_layout == "half",
        **_Q29_SHEARED,
    )


@pytest.mark.parametrize("ky_layout", ["full", "half"])
def test_sheared_imex_carries_unconverged_solves_to_the_host_gate(ky_layout) -> None:
    """A starved inner budget is visible on the sheared IMEX route and refused."""

    from gkx.solvers.linear.implicit import require_converged_implicit_solves

    run_route = _q29_runner(ky_layout, integrate_nonlinear_sheared)

    def run(budget):
        return run_route(return_solve_stats=True, **budget)[2]

    starved = run(_Q29_STARVED_BUDGET)
    assert int(starved.solves) == 3
    assert int(starved.unconverged_solves) == 3
    assert float(starved.max_relative_residual) > 1.0e-14
    with pytest.raises(RuntimeError, match="3 of 3 implicit GMRES solves did not"):
        require_converged_implicit_solves(starved, label="sheared probe")

    summary = require_converged_implicit_solves(
        run(_Q29_GENEROUS_BUDGET), label="sheared probe"
    )
    assert summary.converged and summary.solves == 3
    assert summary.unconverged_solves == 0


@pytest.mark.parametrize("ky_layout", ["full", "half"])
def test_sheared_transport_trace_carries_the_same_status(ky_layout) -> None:
    """The transport door reports through the trace it already returns."""

    from gkx.solvers.linear.implicit import require_converged_implicit_solves

    run = _q29_runner(ky_layout, integrate_nonlinear_sheared_transport)
    trace = run(return_solve_stats=True, **_Q29_STARVED_BUDGET)
    assert trace.solve_stats is not None
    with pytest.raises(RuntimeError, match="3 of 3 implicit GMRES solves did not"):
        require_converged_implicit_solves(trace.solve_stats, label="sheared transport")

    unasked = run(**_Q29_GENEROUS_BUDGET)
    assert unasked.solve_stats is None
    asked = run(return_solve_stats=True, **_Q29_GENEROUS_BUDGET)
    np.testing.assert_array_equal(
        np.asarray(unasked.final_state), np.asarray(asked.final_state)
    )


@contextmanager
def _counting_backend_compiles(name: str = "") -> Iterator[dict[str, int]]:
    """Count compiles of modules named like ``name`` (skip if JAX moves the hook)."""

    compiler = pytest.importorskip("jax._src.compiler")
    original = getattr(compiler, "backend_compile_and_load", None)
    if original is None:
        pytest.skip("jax._src.compiler.backend_compile_and_load is not available")
    counter = {"compiles": 0}

    def counting(backend, module, *args, **kwargs):
        counter["compiles"] += name in str(module.operation.attributes["sym_name"])
        return original(backend, module, *args, **kwargs)

    compiler.backend_compile_and_load = counting
    try:
        yield counter
    finally:
        compiler.backend_compile_and_load = original


def _window_value_and_grad(grid, geom, state, params):
    """Differentiate the window through the drive, the way callers do."""

    def objective(tprim):
        return nonlinear_heat_flux_window(
            state,
            grid,
            geom,
            replace(params, tprim=tprim),
            dt=DT_WINDOW_GRADIENT,
            steps=STEPS,
            terms=ES_TERMS,
            method="rk2",
        )

    return jax.value_and_grad(objective)


def _moved_geometry(grid, *, epsilon: float, alpha: float):
    """Change differentiable shape while preserving linked-chain topology."""

    cfg = CycloneBaseCase(grid=GridConfig(Nx=NX, Ny=NY, Nz=NZ, Lx=6.0, Ly=6.0))
    shape = replace(
        SAlphaGeometry.from_config(cfg.geometry), epsilon=epsilon, alpha=alpha
    )
    return ensure_flux_tube_geometry_data(shape, grid.z)


def test_window_adjoint_compiles_one_graph_and_reuses_it(case_grid):
    """Repeated objective evaluations reuse the compiled adjoint window."""

    grid, geom = case_grid
    state = _seed(grid, 1, 17)
    params = LinearParams()
    value_and_grad = _window_value_and_grad(grid, geom, state, params)
    drive = jnp.asarray(params.tprim)
    jax.block_until_ready(value_and_grad(drive))
    with _counting_backend_compiles("heat_flux_window") as counter:
        jax.block_until_ready(value_and_grad(drive))
        jax.block_until_ready(value_and_grad(drive * 1.01))
    assert counter["compiles"] == 0


def test_window_adjoint_takes_the_saturated_state_as_an_operand(case_grid):
    """A new saturated state reuses the compiled window: no state constant."""

    grid, geom = case_grid
    params = LinearParams()
    drive = jnp.asarray(params.tprim)
    jax.block_until_ready(
        _window_value_and_grad(grid, geom, _seed(grid, 1, 17), params)(drive)
    )
    with _counting_backend_compiles() as counter:
        jax.block_until_ready(
            _window_value_and_grad(grid, geom, _seed(grid, 1, 23), params)(drive)
        )
    assert counter["compiles"] == 0


def test_window_adjoint_reuses_its_graph_for_a_new_geometry(case_grid):
    """Differentiable geometry changes do not trigger recompilation."""

    grid, geom = case_grid
    state = _seed(grid, 1, 17)
    params = LinearParams()
    jax.block_until_ready(
        _window_value_and_grad(grid, geom, state, params)(jnp.asarray(params.tprim))
    )
    moved = _moved_geometry(grid, epsilon=0.19, alpha=0.1)
    with _counting_backend_compiles() as counter:
        jax.block_until_ready(
            _window_value_and_grad(grid, moved, state, params)(
                jnp.asarray(params.tprim)
            )
        )
    assert counter["compiles"] == 0


def test_window_adjoint_shared_graph_is_not_stale_for_a_new_geometry(case_grid):
    """A reused graph retains no stale geometry in values or gradients."""

    grid, geom = case_grid
    state = _seed(grid, 1, 17)
    params = LinearParams()
    drive = jnp.asarray(params.tprim)
    moved = _moved_geometry(grid, epsilon=0.19, alpha=0.1)

    jax.clear_caches()
    cold = jax.block_until_ready(
        _window_value_and_grad(grid, moved, state, params)(drive)
    )
    jax.clear_caches()
    jax.block_until_ready(_window_value_and_grad(grid, geom, state, params)(drive))
    warm = jax.block_until_ready(
        _window_value_and_grad(grid, moved, state, params)(drive)
    )

    assert np.asarray(cold[0]).tobytes() == np.asarray(warm[0]).tobytes()
    assert np.asarray(cold[1]).tobytes() == np.asarray(warm[1]).tobytes()


# --- kinetic-electron step: measured streaming bound, per-chain IMEX operator

KE_NL, KE_NM = 2, 3


def _tiny_kinetic_electron_box(
    layout: str = "half",
    nu: float = 0.0,
    nl: int = KE_NL,
    nm: int = KE_NM,
    ion_counts=None,
):
    cfg = uniform_moments(load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml"))
    cfg = replace(
        cfg, grid=replace(cfg.grid, Nx=4, Ny=4, Nz=8, ntheta=8, ky_layout=layout)
    )
    if nu:  # ion rate nu, electron rate nu / sqrt(m_e / m_i)
        ion, electron = cfg.species
        cfg = replace(
            cfg,
            species=(
                replace(ion, nu=nu),
                replace(electron, nu=nu / electron.mass**0.5),
            ),
        )
    if ion_counts:  # the ion keeps fewer moments than the state
        ions, electron = cfg.species
        counts = dict(zip(("Nl", "Nm"), ion_counts))
        cfg = replace(cfg, species=(replace(ions, **counts), electron))
    geom = rt.build_runtime_geometry(cfg)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    params = rt.build_runtime_linear_params(cfg, Nm=nm, geom=geom)
    cache = build_linear_cache(grid, geom, params, nl, nm)
    shape = (2, nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    return cfg, params, cache, shape


def _species_collision_actions(model, counts, nus=None):
    """``(params, shape, equal, unequal)``: the collision term, on the same box, with every
    species at the state's counts and with ``counts`` per species (fields default to 0)."""

    from gkx.terms.assembly import assemble_rhs_cached_with_fields

    cfg = load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    ion, electron = cfg.species
    species = (ion, electron, replace(ion, mass=3.0, density=0.5))[: len(counts)]
    nus = nus or [0.05 * s.density / s.mass**0.5 for s in species]  # reciprocal rates
    species = tuple(
        replace(s, nu=nu, Nl=nl, Nm=nm) for s, nu, (nl, nm) in zip(species, nus, counts)
    )
    cfg = replace(
        cfg, species=species, grid=replace(cfg.grid, Nx=4, Ny=4, Nz=8, ntheta=8)
    )
    geom = rt.build_runtime_geometry(cfg)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    nl, nm = (max(c[i] for c in counts) for i in (0, 1))
    params = replace(
        rt.build_runtime_linear_params(cfg, Nm=nm, geom=geom), collision_model=model
    )
    zero = jnp.zeros((grid.ky.size, grid.kx.size, grid.z.size))
    terms = TermConfig(
        **dict.fromkeys(TermConfig.__dataclass_fields__, 0.0)
        | dict.fromkeys(("collisions", "apar", "bpar"), 1.0)
    )

    def action(p):
        cache = build_linear_cache(grid, geom, p, nl, nm)
        assert (cache.groups is None) == (p.moments is None)

        def apply(G, nu=p.nu, fields=FieldState(zero, zero, zero), **kwargs):
            return assemble_rhs_cached_with_fields(
                G, cache, replace(p, nu=nu), fields, terms=terms, **kwargs
            )

        apply.cache = cache
        return apply

    shape = (len(counts), nl, nm, *zero.shape)
    return params, shape, action(replace(params, moments=None)), action(params)


@pytest.mark.parametrize("model", ["landau", "sugama", "improved_sugama"])
@pytest.mark.parametrize("counts", [((2, 4), (3, 6)), ((2, 4), (3, 6), (2, 4))])
def test_species_with_unequal_moment_counts_collide(model, counts) -> None:
    """Each pair of species collides as with equal counts, on states and rows they keep.

    With ions, electrons and a second ion species the two ion species share counts but
    not a group. Compared: action, both derivatives, invariants.
    """

    params, shape, equal, unequal = _species_collision_actions(model, counts)
    ns = len(counts)

    def keep(x):
        return keep_moments(x, params.moments)

    draws = np.random.default_rng(663).normal(size=(6, *shape))
    G, dG, probe = (keep(jnp.asarray(a + 1j * b)) for a, b in zip(draws[:3], draws[3:]))
    nu = jnp.asarray(params.nu)
    tol = by_precision(1e-12, 2e-5)

    def close(value, reference):
        reference = np.asarray(reference)
        np.testing.assert_allclose(
            value, reference, rtol=0, atol=tol * np.abs(reference).max()
        )

    for source in range(ns):  # one species perturbed: the others respond
        one = jnp.zeros_like(G).at[source].set(G[source])
        reference = keep(equal(one))
        assert all(float(jnp.abs(reference[s]).max()) > 0 for s in range(ns))
        for row, expected in zip(unequal(one), reference):
            close(row, expected)
    close(unequal(G, collisions_only=True), keep(equal(G)))
    close(unequal(G, per_term=True)["collisions"], keep(equal(G)))

    def derivatives(action):
        _, forward = jax.jvp(action, (G, nu), (dG, 0.3 * nu))
        reverse = jax.grad(
            lambda g, rate: jnp.vdot(probe, action(g, rate)).real, argnums=(0, 1)
        )(G, nu)
        return keep(forward), keep(reverse[0]), reverse[1]

    for value, reference in zip(derivatives(unequal), derivatives(equal)):
        close(value, reference)

    n, mass, temp = (
        np.asarray(getattr(params, k)) for k in ("density", "mass", "temp")
    )
    C = np.asarray(unequal(G))
    momentum = (n * np.sqrt(mass * temp))[:, None, None, None] * C[:, 0, 1]
    energy = (n * temp)[:, None, None, None] * (C[:, 0, 2] / np.sqrt(2) + C[:, 1, 0])
    for terms, total in (
        (C[:, 0, 0], C[:, 0, 0]),
        (momentum, momentum.sum(0)),
        (energy, energy.sum(0)),
    ):
        assert np.abs(total).max() <= tol * max(np.abs(terms).max(), np.abs(C).max())


@pytest.mark.parametrize(
    "name, ions",
    [("phi", (2, 4)), ("apar", (2, 4)), ("bpar", (2, 4)), ("apar", (3, 1))],
)
def test_unequal_moment_counts_collide_on_the_field_part(name, ions) -> None:
    """Each field enters through H, cut to the moments each species keeps."""

    from gkx.operators.linear.moments import build_H

    params, shape, equal, unequal = _species_collision_actions("landau", (ions, (3, 6)))
    draws = np.random.default_rng(664).normal(size=(2, *shape[3:]))
    fields = dict.fromkeys(("phi", "apar", "bpar"), jnp.zeros(shape[3:], complex))
    fields[name] = jnp.asarray(draws[0] + 1j * draws[1])
    zero = jnp.zeros(shape, complex)
    H = build_H(
        zero,
        equal.cache.Jl,
        tz=params.tz,
        vth=params.vth,
        JlB=equal.cache.JlB,
        **fields,
    )
    reference = np.asarray(
        keep_moments(equal(keep_moments(H, params.moments)), params.moments)
    )
    value = unequal(zero, fields=FieldState(**fields))
    assert np.abs(reference[1]).max() > 0
    for row, expected in zip(value, reference):
        atol = by_precision(1e-12, 2e-5) * np.abs(reference).max()
        np.testing.assert_allclose(row, expected, rtol=0, atol=atol)


def test_unequal_moment_counts_collide_with_one_zero_rate() -> None:
    """A species of rate zero stays collisionless and still acts on the others."""

    params, shape, equal, unequal = _species_collision_actions(
        "landau", ((2, 4), (3, 6)), nus=(0.0, 2.0)
    )
    G = jnp.zeros(shape).at[0, 0, 1].set(1.0)
    value = np.asarray(unequal(G))
    assert np.abs(value[0]).max() == 0.0 < np.abs(value[1]).max()
    reference = np.asarray(keep_moments(equal(G), params.moments))
    np.testing.assert_allclose(
        value, reference, rtol=0, atol=by_precision(1e-12, 1e-6) * np.abs(value).max()
    )


def test_unequal_moment_zero_rate_preserves_nu_grad_and_static_zero_skip() -> None:
    """Concrete zero-nu rows are skipped without breaking AD w.r.t. nu at nu=0."""

    from gkx.terms.assembly import assemble_rhs_cached_with_fields

    params, shape, equal, unequal = _species_collision_actions(
        "landau", ((2, 4), (3, 6)), nus=(0.05, 0.0)
    )
    rng = np.random.default_rng(772)
    G = keep_moments(
        jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)),
        params.moments,
    )
    probe = keep_moments(
        jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)),
        params.moments,
    )
    tol = by_precision(1e-13, 2e-6)

    value = np.asarray(unequal(G))
    reference = np.asarray(keep_moments(equal(G), params.moments))
    assert np.abs(value[0]).max() > 0.0 == np.abs(value[1]).max()
    np.testing.assert_allclose(
        value, reference, rtol=0, atol=tol * np.abs(reference).max()
    )

    # Differentiating w.r.t. nu at nu=(0.05, 0.0) must keep traced electron rows live.
    nu0 = jnp.asarray(params.nu)
    grad_u = np.asarray(
        jax.grad(lambda rate: jnp.vdot(probe, unequal(G, nu=rate)).real)(nu0)
    )
    grad_e = np.asarray(
        jax.grad(
            lambda rate: (
                jnp.vdot(probe, keep_moments(equal(G, nu=rate), params.moments)).real
            )
        )(nu0)
    )
    assert abs(grad_e[1]) > 0.0
    np.testing.assert_allclose(
        grad_u, grad_e, rtol=0, atol=by_precision(1e-12, 2e-5) * np.abs(grad_e).max()
    )

    # Static zero collision weight on grouped RHS returns exact zeros.
    zero_f = jnp.zeros(shape[3:], dtype=G.dtype)
    fields = FieldState(zero_f, zero_f, zero_f)
    terms_off = TermConfig(collisions=0.0, nonlinear=0.0)
    off = assemble_rhs_cached_with_fields(
        G, unequal.cache, params, fields, terms=terms_off, collisions_only=True
    )
    np.testing.assert_array_equal(np.asarray(off), 0.0)
    per = assemble_rhs_cached_with_fields(
        G, unequal.cache, params, fields, terms=terms_off, per_term=True
    )
    np.testing.assert_array_equal(np.asarray(per["collisions"]), 0.0)


@pytest.mark.parametrize("model", ["landau", "sugama", "improved_sugama"])
def test_landau_parity_subblock_matches_block_fallback_for_all_models(
    model: str,
) -> None:
    """Dense Hermite-parity subblocks match the _apply_blocks fallback across models."""

    from gkx.operators.linear.collision_tables import linearized_landau_blocks

    nl, nm = 3, 6
    moments = ((2, 4, 2.0), (3, 6, 3.0))
    blocks = linearized_landau_blocks(nl, nm, [1.0, 1.0 / 3670.0], [1.0, 1.0], model)
    freq = dict(
        nu=jnp.asarray([0.05, 0.0]),
        density=jnp.asarray([1.0, 1.0]),
        charge=jnp.asarray([1.0, -1.0]),
    )
    rng = np.random.default_rng(773)
    tol = by_precision(1e-14, 1e-6)

    for n_pts in (
        64,
        4,
    ):  # 64 > k_in=26 (dense parity path); 4 <= k_in (block fallback)
        shape = (2, nl, nm, 1, 1, n_pts)
        H = keep_moments(
            jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)), moments
        )
        got = np.asarray(blocks.apply(H, moments=moments, **freq))
        ref = np.asarray(keep_moments(blocks._apply_blocks(H, **freq), moments))
        np.testing.assert_allclose(got, ref, rtol=0, atol=tol * np.abs(ref).max())
        assert np.abs(got[1]).max() == 0.0

        # Hermite parity decoupling: even-m input produces zero odd-m output and vice versa.
        even_only = H.at[:, :, 1::2].set(0)
        odd_only = H.at[:, :, 0::2].set(0)
        assert (
            np.abs(
                np.asarray(blocks.apply(even_only, moments=moments, **freq))[:, :, 1::2]
            ).max()
            == 0.0
        )
        assert (
            np.abs(
                np.asarray(blocks.apply(odd_only, moments=moments, **freq))[:, :, 0::2]
            ).max()
            == 0.0
        )


def test_grouped_collision_flag_precedence_and_real_static_zero_dtype() -> None:
    """Grouped RHS matches ungrouped precedence and normalized complex dtype."""

    from gkx.terms.assembly import assemble_rhs_cached_with_fields

    params, shape, equal, unequal = _species_collision_actions(
        "landau", ((2, 4), (3, 6)), nus=(0.05, 0.0)
    )
    zero_f = jnp.zeros(
        shape[3:], dtype=jnp.complex128 if jax.config.x64_enabled else jnp.complex64
    )
    fields = FieldState(zero_f, zero_f, zero_f)
    G_cplx = jnp.zeros(shape, dtype=zero_f.dtype).at[1, 0, 1].set(1.0)
    terms_on = TermConfig(
        **dict.fromkeys(TermConfig.__dataclass_fields__, 0.0) | {"collisions": 1.0}
    )
    tol = by_precision(1e-13, 2e-6)

    # 1. collisions_only=True overrides skip_dissipation=True, matching ungrouped.
    got_skip = assemble_rhs_cached_with_fields(
        G_cplx,
        unequal.cache,
        params,
        fields,
        terms=terms_on,
        collisions_only=True,
        skip_dissipation=True,
    )
    ref_skip = keep_moments(
        assemble_rhs_cached_with_fields(
            G_cplx,
            equal.cache,
            replace(params, moments=None),
            fields,
            terms=terms_on,
            collisions_only=True,
            skip_dissipation=True,
        ),
        params.moments,
    )
    assert float(jnp.max(jnp.abs(got_skip[0]))) > 0.0
    np.testing.assert_allclose(
        np.asarray(got_skip),
        np.asarray(ref_skip),
        rtol=0,
        atol=tol * float(jnp.max(jnp.abs(ref_skip))),
    )

    # 2. per_term=True takes precedence over collisions_only=True, matching ungrouped.
    got_pt = assemble_rhs_cached_with_fields(
        G_cplx,
        unequal.cache,
        params,
        fields,
        terms=terms_on,
        per_term=True,
        collisions_only=True,
    )
    ref_pt = assemble_rhs_cached_with_fields(
        G_cplx,
        equal.cache,
        replace(params, moments=None),
        fields,
        terms=terms_on,
        per_term=True,
        collisions_only=True,
    )
    assert isinstance(got_pt, dict) and set(got_pt) == set(ref_pt)
    np.testing.assert_allclose(
        np.asarray(got_pt["collisions"]),
        np.asarray(keep_moments(ref_pt["collisions"], params.moments)),
        rtol=0,
        atol=tol * float(jnp.max(jnp.abs(ref_skip))),
    )

    # 3. Real G with collisions_only=True and static collisions=0 returns complex dtype.
    real_dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    G_real = jnp.zeros(shape, dtype=real_dtype)
    terms_off = TermConfig(collisions=0.0, nonlinear=0.0)
    got_zero = assemble_rhs_cached_with_fields(
        G_real, unequal.cache, params, fields, terms=terms_off, collisions_only=True
    )
    ref_zero = assemble_rhs_cached_with_fields(
        G_real,
        equal.cache,
        replace(params, moments=None),
        fields,
        terms=terms_off,
        collisions_only=True,
    )
    assert got_zero.dtype == ref_zero.dtype == jnp.result_type(G_real, jnp.complex64)
    np.testing.assert_array_equal(np.asarray(got_zero), 0.0)


def test_collision_split_matches_grouped_electromagnetic_rhs():
    from gkx.solvers.nonlinear.diagnostics import _explicit_collision_split_fn

    _, params, cache, shape = _tiny_kinetic_electron_box(
        nu=0.05, nl=3, nm=6, ion_counts=(2, 4)
    )
    assert cache.groups is not None and len(cache.groups) == 2
    dtype = jnp.complex128 if jax.config.x64_enabled else jnp.complex64
    G = jnp.zeros(shape, dtype=dtype)
    G = G.at[1, 0, 1, 1, 0, :].set(0.3 + 0.2j)
    G = G.at[1, 1, 2, 1, 0, :].set(-0.4)
    G = G.at[0, 0, 3, 1, 0, :].set(0.5)
    off = dict.fromkeys(TermConfig.__dataclass_fields__, 0.0)
    terms = TermConfig(**{**off, "collisions": 1.0, "apar": 1.0})
    rhs, fields = nonlinear_rhs_cached(G, cache, params, terms)
    assert fields.apar is not None and float(jnp.abs(fields.apar).max()) > 0
    assert float(jnp.abs(rhs).max()) > 1e-4

    update = _explicit_collision_split_fn(terms, cache, params, None)
    dt = 0.01
    tol = 1e-12 if G.dtype == jnp.complex128 else 1e-6
    np.testing.assert_allclose(
        update(G, None, dt, "implicit"), G + dt * rhs, rtol=tol, atol=tol
    )


def _ke_dense(op, shape, dtype):
    n = int(np.prod(shape))
    eye = jnp.eye(n, dtype=dtype).reshape((n, *shape))
    return np.asarray(jax.lax.map(op, eye)).reshape(n, n).T


@pytest.mark.parametrize("on_host", [True, False])
def test_measured_streaming_frequency_is_the_operator_spectral_radius(
    monkeypatch, on_host
):
    """The radius matches a dense eigensolve with the Krylov basis in host memory
    (a CPU backend reports no free memory) or on the device. In host memory each
    operator call sees no more state-sized device arrays than the first one. The
    iteration runs on the kept (ky, kx) block, 2 x 3 of the 3 x 4 modes."""
    import gkx.operators.nonlinear.policies as policies

    assert policies._krylov_basis_module(1) is np
    _, params, cache, shape = _tiny_kinetic_electron_box()
    held, apply, modes = [], policies._streaming_operator, set()

    def counting(G, **kw):
        modes.add(G.shape[3:5])
        held.append(sum(a.shape == G.shape for a in jax.live_arrays()))
        return apply(G, **kw)

    xp = np if on_host else jnp
    monkeypatch.setattr(policies, "_krylov_basis_module", lambda _nbytes: xp)
    monkeypatch.setattr(policies, "_streaming_operator", counting)
    terms = TermConfig(
        **dict.fromkeys(
            "mirror curvature gradb diamagnetic collisions hypercollisions".split(), 0.0
        ),
        end_damping=0.0,
    )
    dtype = jnp.complex64

    def op(G):
        return assemble_rhs_cached(G, cache, params, terms=terms)[0]

    radius = np.max(np.abs(np.linalg.eigvals(_ke_dense(op, shape, dtype))))
    measured = measured_streaming_frequency(params, cache, nl=KE_NL, nm=KE_NM)
    assert measured > 0.0
    np.testing.assert_allclose(measured, radius, rtol=1e-3)
    assert len(held) == 30 and (max(held) == held[0]) == on_host
    assert shape[3:5] == (3, 4) and modes == {(2, 3)}


def test_measured_streaming_frequency_skips_adiabatic_like_decks():
    _, params, cache, _ = _tiny_kinetic_electron_box()
    heavy = replace(params, vth=jnp.ones_like(jnp.asarray(params.vth)))
    assert measured_streaming_frequency(heavy, cache, nl=KE_NL, nm=KE_NM) == 0.0


def test_end_layer_damps_g_at_nu_end_where_h_would_be_amplified():
    """Spectrum of the end layer alone on a kinetic-electron box (derived here).

    Damping ``g`` gives ``-nu_end d`` per damped point. Damping ``h = (I + P Q) g``
    (``Q`` the electrostatic field solve, ``P`` the ``(Z/T) J_l phi`` term) gives
    ``-nu_end d (1 + Q P)``, ``1 + Q P = sum Z^2 n/T / sum Z^2 n/T (1 - Gamma_0)``,
    about ``2/b_i`` with kinetic electrons (GX PR #77: ``1 + 2/b_i``).
    """
    from gkx.operators.linear.dissipation import end_damping_contribution
    from gkx.operators.linear.moments import build_H

    cfg, params, cache, shape = _tiny_kinetic_electron_box()
    params = replace(params, damp_ends_rate=100.0, beta=0.0)
    off = "streaming mirror curvature gradb diamagnetic collisions hypercollisions"
    terms = TermConfig(**dict.fromkeys(off.split(), 0.0), apar=0.0)
    layer = dict(
        ky=cache.ky,
        damp_profile=cache.damp_profile,
        linked_damp_profile=cache.linked_damp_profile,
        damp_amp=jnp.asarray(100.0),
        weight=jnp.asarray(1.0),
    )

    def damp_h(G):
        phi = compute_fields_cached(G, cache, params, terms=terms).phi
        return end_damping_contribution(build_H(G, cache.Jl, phi, params.tz), **layer)

    def op(G):
        return assemble_rhs_cached(G, cache, params, terms=terms)[0]

    d = np.asarray(cache.linked_damp_profile)
    on_g = np.sort(np.linalg.eigvals(_ke_dense(op, shape, jnp.complex128)).real)
    expected = np.sort(
        -100.0 * np.broadcast_to(d, (int(np.prod(shape[:3])), *d.shape)).ravel()
    )
    np.testing.assert_allclose(on_g, expected, atol=1e-6)
    gamma0 = np.sum(np.asarray(cache.Jl) ** 2, axis=1)
    w = np.asarray(params.density * params.charge_sign / params.tz)[:, None, None, None]
    with np.errstate(invalid="ignore"):  # 0/0 on the undamped zonal row
        gain = np.sum(w, 0) / np.sum(w * (1.0 - gamma0), 0)  # w = Z^2 n / T
    on_h = np.abs(np.linalg.eigvals(_ke_dense(damp_h, shape, jnp.complex128))).max()
    np.testing.assert_allclose(
        on_h, 100.0 * np.max(np.where(d > 0, d * gain, 0)), rtol=1e-6
    )
    assert on_h > 50.0 * 100.0 * d.max()


def test_measured_streaming_frequency_includes_the_end_absorber():
    """The Arnoldi radius of streaming plus the absorber is the dense one; at a
    rate above the streaming radius (350 here) the rate sets it."""
    _, params, cache, shape = _tiny_kinetic_electron_box()
    params = replace(params, damp_ends_rate=1000.0)
    terms = TermConfig(
        **dict.fromkeys(
            "mirror curvature gradb diamagnetic collisions hypercollisions".split(), 0.0
        )
    )

    def op(G):
        return assemble_rhs_cached(G, cache, params, terms=terms)[0]

    radius = np.max(np.abs(np.linalg.eigvals(_ke_dense(op, shape, jnp.complex64))))
    measured = measured_streaming_frequency(
        params, cache, nl=KE_NL, nm=KE_NM, absorber_vs=0.0
    )
    assert measured > 0.99e3
    np.testing.assert_allclose(measured, radius, rtol=1e-3)
    # a periodic box has no absorber and keeps the streaming-only radius
    quiet = replace(cache, damp_profile=jnp.zeros_like(cache.damp_profile))
    assert (
        measured_streaming_frequency(params, quiet, nl=KE_NL, nm=KE_NM, absorber_vs=0.0)
        < measured
    )


def test_measured_streaming_frequency_skips_the_absorber_below_the_streaming_bound():
    _, params, cache, _ = _tiny_kinetic_electron_box()
    params = replace(params, damp_ends_rate=1000.0)
    base = measured_streaming_frequency(params, cache, nl=KE_NL, nm=KE_NM)
    # twice the rate stays below the analytic bound: no absorber
    skipped = measured_streaming_frequency(
        params, cache, nl=KE_NL, nm=KE_NM, absorber_vs=1.0e12
    )
    assert skipped == base
    with_absorber = measured_streaming_frequency(
        params, cache, nl=KE_NL, nm=KE_NM, absorber_vs=0.0
    )
    assert with_absorber > base


def test_measured_streaming_frequency_zero_damp_profile_keeps_streaming_only():
    _, params, cache, _ = _tiny_kinetic_electron_box()
    quiet = replace(cache, damp_profile=jnp.zeros_like(cache.damp_profile))
    base = measured_streaming_frequency(params, quiet, nl=KE_NL, nm=KE_NM)
    assert base > 0.0  # light species: streaming-only measure still runs
    # rate == 0 must not select the absorber even though 0 >= absorber_vs holds
    assert (
        measured_streaming_frequency(params, quiet, nl=KE_NL, nm=KE_NM, absorber_vs=0.0)
        == base
    )


@pytest.mark.parametrize("method", ["rk4", "rk4-pi"])
def test_explicit_step_respects_a_large_end_damping_rate(method):
    """A stiff absorber keeps the adaptive explicit run finite and inside RK4's real axis.

    The layer damps g, so the step follows streaming plus the rate itself: the
    radius stays below their sum (damping h put it 56 times above the rate).
    """
    import gkx

    cfg, params, cache, _ = _tiny_kinetic_electron_box()
    stream = measured_streaming_frequency(params, cache, nl=KE_NL, nm=KE_NM)
    time = replace(
        cfg.time, method=method, damp_ends_rate=600.0, t_max=2.0e-4, run_to="t_max"
    )
    out = gkx.solve(cfg.replace(time=time), ky_target=cfg.run.ky, Nl=KE_NL, Nm=KE_NM)
    d = out.diagnostics
    assert np.isfinite(np.asarray(d.heat_flux_species_t)).all()
    radius = float(np.asarray(d.cfl_scales)[2])  # streaming + absorber, measured
    assert 599.94 < radius <= 600.0 + stream  # dense: 600 (the layer), Arnoldi 1e-5
    cap = 2.785 * (
        2.0 if method.endswith("pi") else 1.0
    )  # rk4-pi may take 2x the CFL step
    assert float(np.max(np.asarray(d.dt_t))) * radius <= cap


def test_fixed_step_cfl_report_falls_back_when_the_estimate_does_not_fit(monkeypatch):
    """The estimate refused (a mesh device too small for its Krylov basis): the
    report says so, warns, and still gives the analytic margin, which omits the
    field-solve gain on the absorber."""
    from gkx.operators.nonlinear import policies
    from gkx.workflows.nonlinear import _prepare_context, _report_nonlinear_cfl_margin

    cfg, *_ = _tiny_kinetic_electron_box()
    time = replace(cfg.time, method="rk4", fixed_dt=True, damp_ends_rate=600.0)
    cfg = cfg.replace(time=replace(time, dt=1.0e-6, run_to="t_max"))
    ctx, _ = _prepare_context(
        cfg, ky_target=cfg.run.ky, kx_target=None, Nl=KE_NL, Nm=KE_NM,
        dt=None, steps=1, status=lambda _line: None,
    )  # fmt: skip

    def refused(*_args, **_kwargs):
        raise MemoryError("the estimate needs 85 GB per device")

    monkeypatch.setattr(policies, "measured_streaming_frequency", refused)
    lines: list[str] = []
    with pytest.warns(RuntimeWarning, match="could not be computed"):
        total = _report_nonlinear_cfl_margin(cfg, ctx, Nl=KE_NL, Nm=KE_NM, status=lines.append)  # fmt: skip
    assert total is not None and total < 600.0  # analytic: no absorber gain
    assert "estimate not run (MemoryError" in lines[-1]


def test_fixed_step_cfl_bound_counts_the_end_absorber():
    """rk4 at the reported fixed-step bound stays finite on a kinetic-electron box.

    At rate 600 the absorber's eigenvalue exceeds the analytic streaming estimate,
    which alone would report a step that overflows within a few steps.
    """
    import gkx
    from gkx.workflows.nonlinear import _nonlinear_cfl_margin, _prepare_context

    cfg, *_ = _tiny_kinetic_electron_box()
    time = replace(cfg.time, method="rk4", fixed_dt=True, damp_ends_rate=600.0)
    cfg = cfg.replace(time=replace(time, dt=1.0e-6, run_to="t_max"))
    ctx, _ = _prepare_context(
        cfg, ky_target=cfg.run.ky, kx_target=None, Nl=KE_NL, Nm=KE_NM,
        dt=None, steps=1, status=lambda _line: None,
    )  # fmt: skip
    bound, _ratio, omega = _nonlinear_cfl_margin(cfg, ctx, Nl=KE_NL, Nm=KE_NM)
    np.testing.assert_allclose(omega[2], 600.0, rtol=1e-4)  # the layer's eigenvalue
    for method in ("imex-ars3", "imex"):  # streaming implicit, no absorber term
        imex = cfg.replace(time=replace(cfg.time, method=method))
        assert _nonlinear_cfl_margin(imex, ctx, Nl=KE_NL, Nm=KE_NM)[2][2] == 0.0
    run = cfg.replace(time=replace(cfg.time, dt=bound, t_max=200 * bound))
    out = gkx.solve(run, ky_target=cfg.run.ky, Nl=KE_NL, Nm=KE_NM)
    wg = np.asarray(out.diagnostics.Wg_t)
    wg = wg.reshape(wg.shape[0], -1).sum(axis=1)
    assert np.isfinite(wg).all() and wg[-1] < 10.0 * wg[0]


def test_chain_solve_inverts_the_stiff_linear_operator(monkeypatch):
    cfg, params, cache, shape = _tiny_kinetic_electron_box()
    terms = rt.build_runtime_term_config(cfg)
    split, fields, mirror, _coll = stiff_linear_split(
        cache, params, terms, compute_fields_cached
    )
    dt = 0.05
    op = build_chain_implicit_linear(
        split,
        fields,
        shape,
        dt,
        modes=np.ones(shape[3:5], bool),
        scheme="imex-ars3",
        mirror_rhs=mirror,
    )
    assert op.spec == ((0,), (1,))  # the electron mirror is implicit
    key = jax.random.PRNGKey(3)
    G = (jax.random.normal(key, shape) + 1j * jax.random.normal(key + 1, shape)).astype(
        jnp.complex64
    )
    gamma = ARS_TABLEAUX["imex-ars3"][1][1][1]
    x = op.solve(G - gamma * dt * op.linear(G))
    assert float(jnp.linalg.norm(x - G) / jnp.linalg.norm(G)) < 2e-3
    block = int(np.prod(shape[:3])) * shape[-1]
    dense = sum(np.size(g.ky) * np.shape(g.ky)[1] * block**2 * 8 for g in op.groups)
    assert op.nbytes < dense
    # A new dt refactors from the stored probes, keeping the pytree structure.
    op2 = refactor_chain_implicit_linear(op, 4 * dt)
    assert jax.tree.structure(op2) == jax.tree.structure(op)
    x = op2.solve(G - gamma * 4 * dt * op.linear(G))
    assert float(jnp.linalg.norm(x - G) / jnp.linalg.norm(G)) < 2e-3

    # Verify chain sharding helpers match the local path (including edge padding).
    from gkx.parallel.state import _pad_axis, _pad_factor, shard_chain_apply
    from gkx.solvers.nonlinear.imex import _gather

    g0 = op.groups[0]
    x_g = _gather(np.asarray(g0.ky), np.asarray(g0.kx), G).astype(g0.cap.dtype)
    assert _pad_axis(x_g, 0, 0).shape == x_g.shape
    assert _pad_axis(x_g, 0, 2).shape[0] == x_g.shape[0] + 2
    assert _pad_factor(g0.factors[0], 1)[1].shape[0] == x_g.shape[0] + 1
    ref = op._apply_inverse(g0, x_g)
    ixs, cols, gdt = op._ix(x_g), list(op.cols_m), op.gamma_dt

    def _local(factors, bu, w, cap, dr, dc, x_in):
        from gkx.solvers.nonlinear.imex import _HI, _thomas_solve

        x0 = [_thomas_solve(f, x_in[i]) for f, i in zip(factors, ixs)]
        f_val = sum(
            jnp.einsum("cfslmn,cslmn->cfn", wg, v[:, :, :, cols], precision=_HI)
            for wg, v in zip(w, x0)
        )
        y = dc * jnp.einsum(
            "cij,cj->ci", cap, dr * f_val.reshape(f_val.shape[0], -1), precision=_HI
        )
        out = x_in
        for i, v, bug in zip(ixs, x0, bu):
            r = v + gdt * jnp.einsum("cslmni,ci->cslmn", bug, y, precision=_HI)
            out = r if len(ixs) == 1 else out.at[i].set(r)
        return out

    sharded = shard_chain_apply(_local, g0, x_g, jax.devices())
    assert float(jnp.linalg.norm(sharded - ref) / jnp.linalg.norm(ref)) < 1e-6

    from gkx.parallel.state import replicate_for_multiprocess

    arr = jnp.ones((2,), dtype=jnp.float32)
    assert replicate_for_multiprocess(arr) is arr
    orig_pc, orig_dc = jax.process_count, jax.device_count
    orig_make = jax.make_array_from_process_local_data
    try:
        jax.process_count = lambda: 2  # type: ignore[assignment]
        jax.device_count = lambda: len(jax.devices()) + 1  # type: ignore[assignment]
        jax.make_array_from_process_local_data = lambda _s, a: jnp.asarray(a)  # type: ignore[assignment]
        out = replicate_for_multiprocess((arr, "meta"))
        assert out[1] == "meta" and np.allclose(out[0], arr)
    finally:
        jax.process_count, jax.device_count = orig_pc, orig_dc  # type: ignore[assignment]
        jax.make_array_from_process_local_data = orig_make  # type: ignore[assignment]
    if len(jax.devices()) > 1:  # a multi-process run's chain placement, in process
        monkeypatch.setattr(jax, "process_count", lambda: 2)
        op3 = refactor_chain_implicit_linear(op, 4 * dt)
        assert len(op3.groups[0].cap.sharding.device_set) == len(jax.devices())
        y = op3.solve(G - gamma * 4 * dt * op.linear(G))
        np.testing.assert_allclose(y, x, rtol=0, atol=1e-6 * float(jnp.abs(x).max()))


_TWO_TASK_CHILD = """
import sys
from dataclasses import replace
from gkx.cli import _start_distributed

_start_distributed()
import jax, jax.numpy as jnp, numpy as np
from gkx import runtime as rt
from gkx.core_grid import build_spectral_grid
from gkx.geometry.core import apply_geometry_grid_defaults
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.solvers.nonlinear.diagnostics import stiff_linear_split
from gkx.solvers.nonlinear.imex import ARS_TABLEAUX, build_chain_implicit_linear
from gkx.solvers.nonlinear.imex import refactor_chain_implicit_linear
from gkx.terms.assembly import compute_fields_cached
from gkx.workflows.runtime.toml import load

cfg = load(sys.argv[1])
cfg = replace(cfg, species=tuple(replace(s, Nl=None, Nm=None) for s in cfg.species))
cfg = replace(cfg, grid=replace(cfg.grid, Nx=4, Ny=4, Nz=8, ntheta=8))
geom = rt.build_runtime_geometry(cfg)
grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
params = rt.build_runtime_linear_params(cfg, Nm=3, geom=geom)
shape = (2, 2, 3, grid.ky.size, grid.kx.size, grid.z.size)
cache = build_linear_cache(grid, geom, params, 2, 3)
terms = rt.build_runtime_term_config(cfg)
split, fields, mirror, _ = stiff_linear_split(cache, params, terms, compute_fields_cached)
modes = np.ones(shape[3:5], bool)
modes[0] = False  # 8 chains: three tasks pad them to 9
op = build_chain_implicit_linear(split, fields, shape, 0.05, modes=modes,
                                 scheme="imex-ars3", mirror_rhs=mirror)
k = jax.random.PRNGKey(3)
G = (jax.random.normal(k, shape) + 1j * jax.random.normal(k + 1, shape)).astype(jnp.complex64)
solve = jax.jit(lambda o, r: o.solve(r))
gdt = ARS_TABLEAUX["imex-ars3"][1][1][1] * 0.05
x = solve(op, G - gdt * op.linear(G))
x2 = solve(refactor_chain_implicit_linear(op, 0.2), G - 4 * gdt * op.linear(G))
held = sum(s.data.nbytes for g in op.groups for a in jax.tree.leaves((g.factors, g.bu, g.cap))
           for s in a.addressable_shards)
np.savez(sys.argv[2] + str(jax.process_index()), x=x.addressable_data(0),
         x2=x2.addressable_data(0), held=held)
"""


def test_chain_solve_on_three_tasks_equals_one_task(tmp_path):
    """Three real processes (Gloo on CPU) solve as one does, each holding a third of the factors."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "JAX_PLATFORMS": "cpu", "XLA_FLAGS": "", "GKX_JAX_CACHE": "0"}
    env = {k: v for k, v in env.items() if not k.startswith(("SLURM_", "OMPI_"))}
    deck = str(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    cmd = [sys.executable, "-c", _TWO_TASK_CHILD, deck]
    step = {"SLURM_JOB_ID": str(20000 + os.getpid() % 20000), "SLURM_NTASKS": "3"}
    step |= {"SLURM_STEP_NUM_TASKS": "3", "SLURM_STEP_NUM_NODES": "1"}
    step |= {"SLURM_STEP_NODELIST": "localhost"}
    procs = [subprocess.Popen([*cmd, str(tmp_path / "one")], env=env)]
    for i in range(3):
        task = {**env, **step, "SLURM_PROCID": str(i), "SLURM_LOCALID": str(i)}
        procs.append(subprocess.Popen([*cmd, str(tmp_path / "three")], env=task))
    assert [p.wait(timeout=300) for p in procs] == [0] * 4
    one, *three = (
        np.load(tmp_path / f"{f}.npz")
        for f in ("one0", *[f"three{i}" for i in range(3)])
    )
    for got in three:
        for key in ("x", "x2"):
            scale = np.abs(one[key]).max()
            np.testing.assert_allclose(got[key], one[key], rtol=0, atol=1e-6 * scale)
        assert got["held"] <= 0.4 * one["held"]  # 3 of 8 chains, from 9 padded


def test_chain_factor_follows_each_species_moment_count():
    """Ions keeping fewer moments: the factor and the collision sub-step shrink, same result."""
    cfg, params, cache, shape = _tiny_kinetic_electron_box(
        nu=0.05, nl=3, nm=6, ion_counts=(2, 4)
    )
    terms = rt.build_runtime_term_config(cfg)
    split, fields, mirror, coll = stiff_linear_split(
        cache, params, terms, compute_fields_cached
    )
    moments = species_moments(cache)
    assert moments == ((2, 4), (3, 6))

    def build(counts):
        return build_chain_implicit_linear(
            split,
            fields,
            shape,
            0.05,
            modes=np.ones(shape[3:5], bool),
            scheme="imex-ars3",
            dtype=jnp.complex128,
            mirror_rhs=mirror,
            collision_rhs=coll,
            moments=counts,
        )

    grouped, padded = build(moments), build(None)
    assert grouped.dims == ((2, 4), (3, 6)) and padded.dims == ((3, 6), (3, 6))
    assert grouped.nbytes < 0.9 * padded.nbytes
    key = jax.random.PRNGKey(3)
    G = jax.random.normal(key, shape) + 1j * jax.random.normal(key + 1, shape)
    G = keep_moments(G, params.moments)
    ref = padded.solve(G)
    error = float(jnp.abs(grouped.solve(G) - ref).max() / jnp.abs(ref).max())
    assert error < by_precision(1e-12, 1e-5)  # float32: 2.1e-6 on an A100
    again = refactor_chain_implicit_linear(grouped, 0.1)
    assert again.dims == grouped.dims
    cols = grouped.collisions, padded.collisions
    assert (cols[0].cmat.shape[0], cols[1].cmat.shape[0]) == (2 * 4 + 3 * 6, 36)
    # The sub-step couples the species as with equal counts, on the moments they keep.
    _, equal, uniform, _ = _tiny_kinetic_electron_box(nu=0.05, nl=3, nm=6)
    _, fields_u, _, coll_u = stiff_linear_split(
        uniform, equal, terms, compute_fields_cached
    )
    every = _LocalCollisions(coll_u, fields_u, shape, jnp.complex128).cmat
    kept = cols[0].act
    assert np.abs(every[np.ix_(kept[:8], kept[8:])]).max() > 0
    error = np.abs(cols[0].cmat - every[np.ix_(kept, kept)]).max()
    assert error < by_precision(1e-12, 1e-5) * np.abs(every).max()
    ya = cols[0].apply(G, cols[0].factor(5.0), 5.0)
    yb = cols[1].apply(G, cols[1].factor(5.0), 5.0)
    assert float(jnp.abs(ya - yb).max() / jnp.abs(yb).max()) < 1e-12


def test_chain_collisions_are_a_conserving_local_implicit_substep():
    cfg, params, cache, shape = _tiny_kinetic_electron_box(nu=0.05)
    terms = rt.build_runtime_term_config(cfg)
    split, fields, mirror, coll = stiff_linear_split(
        cache, params, terms, compute_fields_cached
    )
    op = build_chain_implicit_linear(
        split,
        fields,
        shape,
        0.05,
        modes=np.ones(shape[3:5], bool),
        scheme="imex-ars3",
        dtype=jnp.complex128,
        mirror_rhs=mirror,
        collision_rhs=coll,
    )
    key = jax.random.PRNGKey(3)
    G = jax.random.normal(key, shape) + 1j * jax.random.normal(key + 1, shape)
    # tau = 100 dt: far beyond the explicit bound, 1 / tau still resolves C.
    tau = 5.0
    y = op.collisions.apply(G, op.collisions.factor(tau), tau)
    # It solves (I - tau C_H) y = G with C_H the operator acting on H(G).
    residual = y - tau * coll(y, fields(y)) - G
    # float32: about 80 ulp; 4e-7 (residual) and 8e-7 (invariants) measured on CPU.
    bound = by_precision(1e-12, 1e-5)
    assert float(jnp.linalg.norm(residual) / jnp.linalg.norm(G)) < bound
    # Particle number, total momentum and total energy are untouched.
    rates = multispecies_collision_invariant_rates(
        y - G, density=params.density, mass=params.mass, temperature=params.temp
    )
    for rate in rates:
        bound = by_precision(1e-9, 1e-5)
        assert float(jnp.abs(rate).max()) < bound * float(jnp.abs(G).max())
    assert float(jnp.linalg.norm(y - G)) > 0.1 * float(jnp.linalg.norm(G))
    # A new dt refactors the sub-step too, keeping the pytree structure.
    again = refactor_chain_implicit_linear(op, 4 * 0.05)
    assert jax.tree.structure(again) == jax.tree.structure(op)
    assert not np.allclose(again.cfac[0], op.cfac[0])
    # ... and equals the factor built at that dt from scratch (stella test 3d).
    fresh = build_chain_implicit_linear(
        split, fields, shape, 4 * 0.05, modes=np.ones(shape[3:5], bool),
        scheme="imex-ars3", dtype=jnp.complex128, mirror_rhs=mirror, collision_rhs=coll,
    )  # fmt: skip
    # float32: the two factorizations round apart, 4.5e-5 measured on CPU.
    bound = by_precision(1e-12, 4e-4)
    for apply in (lambda o: o.solve(G), lambda o: o.collide(G)):
        ref = apply(fresh)
        assert float(jnp.abs(apply(again) - ref).max() / jnp.abs(ref).max()) < bound


def test_collision_substep_is_used_only_when_explicit_collisions_would_bind():
    for nu, binds in ((0.002, False), (0.5, True)):  # nu_e = nu / sqrt(m_e)
        cfg, params, cache, shape = _tiny_kinetic_electron_box(nu=nu)
        terms = rt.build_runtime_term_config(cfg)
        _split, fields, _mirror, coll = stiff_linear_split(
            cache, params, terms, compute_fields_cached
        )
        assert collisions_bind(coll, fields, shape, jnp.complex128, 0.05) is binds


def test_chain_imex_dt_is_not_bound_by_the_electron_collision_rate():
    """nu_e rho(C) dt = 7: past the explicit bound, finite with the sub-step."""
    import gkx

    deck = uniform_moments(
        gkx.load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    )
    ion, electron = deck.species
    case = deck.replace(
        species=(replace(ion, nu=0.6), replace(electron, nu=36.5)),
        grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
        time=replace(
            deck.time,
            method="imex-ars3",
            fixed_dt=True,
            dt=0.05,
            t_max=2.0,
            run_to="t_max",
            # The weak layer the deck used to pin: the default rate (598) damps the
            # explicit-collision blow-up this test needs.
            damp_ends_rate=0.1,
        ),
    )

    def run(scheme):
        timed = replace(case.time, collision_scheme=scheme)
        return gkx.solve(
            case.replace(time=timed), ky_target=case.run.ky, Nl=2, Nm=3
        ).diagnostics

    assert np.isfinite(np.asarray(run("implicit").Wg_t)).all()
    with pytest.raises(RuntimeError, match="non-finite"):
        run("explicit")


def test_chain_imex_applies_collisions_of_unequal_moment_counts_once(monkeypatch):
    """The sub-step replaces the explicit collisions: the runs differ by the splitting
    error, far below the effect of the collisions, which a second application doubles."""
    import gkx
    from gkx.solvers.nonlinear import diagnostics

    monkeypatch.setattr(diagnostics, "collisions_bind", lambda *_args: True)
    deck = gkx.load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    ion, electron = deck.species

    def run(scheme, nu):
        case = deck.replace(
            species=(
                replace(ion, nu=nu, Nl=2, Nm=4),
                replace(electron, nu=nu / electron.mass**0.5, Nl=3, Nm=6),
            ),
            grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
            time=replace(
                deck.time, method="imex-ars3", fixed_dt=True, dt=0.002, t_max=0.1,
                run_to="t_max", collision_scheme=scheme,
            ),
        )  # fmt: skip
        out = gkx.solve(case, ky_target=case.run.ky, Nl=3, Nm=6).diagnostics
        return np.asarray(out.Wg_t)[-1]

    explicit = run("explicit", 0.05)
    effect = abs(explicit - run("explicit", 0.0))
    assert effect > 1e-4 * explicit  # 8e-4; 7e-6 without the pairs of species
    assert 0 < abs(run("implicit", 0.05) - explicit) < 0.1 * effect


def test_second_identical_solve_compiles_nothing_and_repeats_bits():
    """A rebuilt run closure reuses the executable of an identical first run."""

    import gkx

    deck = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    case = deck.replace(
        grid=replace(deck.grid, Nx=8, Ny=8, Nz=8, ntheta=8),
        time=replace(deck.time, method="rk3", fixed_dt=True, t_max=4 * deck.time.dt),
    )

    def run():
        out = gkx.solve(case, ky_target=case.run.ky, Nl=2, Nm=2).diagnostics
        return np.asarray(out.Wg_t).tobytes()

    first = run()
    with _counting_backend_compiles() as counter:
        second = run()
    assert counter["compiles"] == 0 and first == second


def test_chain_factor_is_reused_for_an_identical_deck_and_dt():
    cfg, params, cache, shape = _tiny_kinetic_electron_box()
    terms = rt.build_runtime_term_config(cfg)
    modes = np.ones(shape[3:5], bool)

    def build(dt):
        split, fields, mirror, _coll = stiff_linear_split(
            cache, params, terms, compute_fields_cached
        )
        return build_chain_implicit_linear(
            split, fields, shape, dt, modes=modes, scheme="imex-ars3", mirror_rhs=mirror
        )

    first = build(0.05)
    assert build(0.05) is first
    assert build(0.04) is not first


@pytest.mark.parametrize(
    "horizon, initial_dt, dt_max, chunk_steps",
    [
        (4.0, 0.05, 1.0, None),
        (0.1, 0.05, 1.0, None),
        (0.1, 0.1, 0.05, None),
        (0.1, 0.05, None, None),
        (0.1, 0.01, 0.01, 3),
    ],
)
def test_adaptive_chain_imex_grows_dt_between_chunks(
    horizon, initial_dt, dt_max, chunk_steps, monkeypatch
):
    """fixed_dt = false: the chain IMEX step adapts dt between chunks."""
    import gkx
    import gkx.workflows.nonlinear as workflow

    original_controller = workflow.ImexDtControl
    controllers = []

    def controller(op, *args, **kwargs):
        controllers.append(op)
        assert float(op.dt) <= kwargs["dt_max"]
        return original_controller(op, *args, **kwargs)

    monkeypatch.setattr(workflow, "ImexDtControl", controller)

    deck = uniform_moments(
        gkx.load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    )
    case = deck.replace(
        grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
        time=replace(
            deck.time,
            method="imex-ark3",
            fixed_dt=False,
            dt=initial_dt,
            dt_max=dt_max,
            t_max=horizon,
            chunk_steps=chunk_steps,
            diagnostics_interval=0.025 if chunk_steps is not None else None,
            # The weak layer the deck used to pin: on this 4x4x8 grid the default rate (598)
            # keeps the error-controlled step at or below 0.05 and dt never grows.
            damp_ends_rate=0.1,
        ),
    )
    d = gkx.solve(case, ky_target=case.run.ky, Nl=2, Nm=3).diagnostics
    assert controllers  # Require the IMEX controller to execute.
    if chunk_steps is not None:
        np.testing.assert_allclose(d.t, [0.03, 0.05, 0.08, 0.1], atol=1e-12)
    dt = np.asarray(d.dt_t)
    assert np.isfinite(np.asarray(d.Wg_t)).all()
    if dt_max is not None:
        assert np.all(dt <= dt_max * (1.0 + 1e-12))
    assert dt[0] == pytest.approx(min(initial_dt, dt_max or initial_dt))
    assert np.all(np.diff(np.asarray(d.t)) > 0)
    assert float(d.t[-1]) == pytest.approx(horizon)
    if horizon > 1.0:
        assert dt[-1] > 1.2 * dt[0]  # the linear phase allows far more than 0.05


def test_adaptive_chain_imex_ends_on_the_first_step_past_t_max_with_its_state():
    """An adaptive chain IMEX run ends on its first whole step at or past t_max.

    The chain step advances its factor's dt whatever the clock says: a horizon
    that clipped the last step left the clock at t_max = 0.054 and the state
    one full step later, at 0.06. Now the clock and the state both read 0.06,
    as for the other adaptive methods. ``imex-ars3`` has no embedded pair to
    choose dt with, and is refused for ``fixed_dt = false``.
    """
    import gkx

    deck = uniform_moments(
        gkx.load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    )
    case = deck.replace(
        grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
        time=replace(
            deck.time, method="imex-ark3", dt=0.01, t_max=0.054, chunk_steps=8
        ),
    )

    def run(steps=None, **time):
        timed = case.replace(time=replace(case.time, **time))
        return gkx.solve(
            timed, ky_target=case.run.ky, Nl=2, Nm=3, steps=steps, return_state=True
        )

    adaptive = run(fixed_dt=False)
    fixed = run(6, fixed_dt=True)
    tol = 1e-12 if jax.config.jax_enable_x64 else 1e-5
    np.testing.assert_allclose(adaptive.t, fixed.t, rtol=tol)
    assert float(adaptive.t[-1]) == pytest.approx(0.06, rel=tol)
    np.testing.assert_allclose(
        adaptive.state, fixed.state, rtol=0, atol=tol * np.abs(fixed.state).max()
    )
    with pytest.raises(ValueError, match="set fixed_dt = true or use imex-ark3"):
        run(fixed_dt=False, method="imex-ars3")


def test_fixed_step_budget_ending_short_of_t_max_adds_no_empty_chunk():
    """Regression: dt=0.05 over 8000 steps sums to t_max - 1e-10, not t_max.

    The loop then asked for a zero-step chunk and the runaway check raised on
    its empty ``Wg_t`` (a ``diagnostics_interval`` run made the same chunk
    empty). The Cyclone deck is shrunk only in grid and moments.
    """
    import gkx
    from gkx.workflows.nonlinear import _chunk_runaway

    assert _chunk_runaway(np.empty(0)) is False
    deck = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case_full.toml")
    case = deck.replace(
        grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
        time=replace(
            deck.time,
            fixed_dt=True,
            dt=0.05,
            dt_max=0.05,
            t_max=400.0,
            diagnostics_interval=0.5,
            run_to="t_max",
        ),
    )
    d = gkx.solve(case, ky_target=case.run.ky, Nl=2, Nm=3).diagnostics
    assert len(d.t) == 800 and float(d.t[-1]) == pytest.approx(400.0, abs=1e-6)


def test_explicit_chunk_retries_at_half_cfl_fac_on_non_finite_state(monkeypatch):
    """A non-finite or runaway chunk is redone at half the CFL factor, and it sticks."""
    import gkx
    import gkx.workflows.nonlinear as workflow

    real = workflow.integrate_nonlinear_explicit_diagnostics_state
    seen, steps = [], []

    def flaky(G, *args, **kwargs):
        seen.append(kwargs["cfl_fac"])
        t, diag, G_next, fields = real(G, *args, **kwargs)
        steps.append(float(np.asarray(diag.dt_t)[0]))
        if kwargs["cfl_fac"] > 2.0:  # non-finite, then a finite energy jump past 1e3
            G_next = G_next * jnp.nan
        elif kwargs["cfl_fac"] > 1.0:
            wg = jnp.asarray(diag.Wg_t)
            diag = replace(diag, Wg_t=jnp.concatenate([wg, 1e6 * wg + 1e4]))
        return t, diag, G_next, fields

    monkeypatch.setattr(
        workflow, "integrate_nonlinear_explicit_diagnostics_state", flaky
    )
    deck = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    case = deck.replace(
        grid=replace(deck.grid, Nx=4, Ny=4, Nz=8, ntheta=8),
        time=replace(
            deck.time,
            method="rk3",
            fixed_dt=False,
            dt_max=10.0,
            cfl_fac=3.0,
            t_max=0.5,
            chunk_steps=2,
            run_to="t_max",
        ),
    )
    d = gkx.solve(case, ky_target=case.run.ky, Nl=2, Nm=3).diagnostics
    assert seen[:3] == [3.0, 1.5, 0.75]
    assert steps[2] == pytest.approx(
        steps[1] / 2
    )  # the smaller factor reaches the step
    assert max(seen[3:]) == 0.75
    assert np.isfinite(np.asarray(d.Wg_t)).all()


def _cadence_diag(times, values=None):
    times = np.asarray(times)
    values = times if values is None else np.asarray(values)
    zeros = np.zeros_like(times)
    return SimulationDiagnostics(
        t=times,
        dt_t=np.full_like(times, 0.1),
        dt_mean=np.asarray(0.1),
        gamma_t=values,
        omega_t=zeros,
        Wg_t=values,
        Wphi_t=values,
        Wapar_t=zeros,
        heat_flux_t=values,
        particle_flux_t=zeros,
        energy_t=2 * values,
        resolved=ResolvedDiagnostics(Phi2_kxt=values[:, None]),
    )


@pytest.mark.parametrize(("stop_at", "n_reports"), [(None, 1), (0.4, 2)])
def test_progress_reports_first_chunk_horizon_and_saturation_stop(stop_at, n_reports):
    times, cursor, reports = np.arange(1, 11, dtype=float) / 10, [0], []

    def integrate(show_progress, remaining):
        lo, hi = cursor[0], min(cursor[0] + (10 if stop_at is None else 2), 10)
        cursor[0] = hi
        offset = 0.0 if lo == 0 else times[lo - 1]
        diag = _cadence_diag(times[lo:hi] - offset, times[lo:hi])
        return diag.t, diag, object(), object()

    def monitor(t, q, final):
        return {
            "stop": stop_at is not None and t[-1] >= stop_at,
            "mean": 1.0,
            "sem": 0.1,
        }

    run_adaptive_runtime_chunk_loop(
        integrate_chunk=integrate,
        t_max=1.0,
        chunk_steps=2,
        label="edge",
        stop_condition=monitor,
        progress=lambda *args: reports.append(args),
    )
    assert len(reports) == n_reports
    assert reports[-1][0] == pytest.approx(1.0 if stop_at is None else stop_at)
    assert reports[-1][3]["mean"] == 1.0


@pytest.mark.parametrize("partition", [1, 3, 7])
def test_physical_cadence_keeps_fresh_samples_across_chunk_partitions(partition):
    times = np.arange(1, 11, dtype=float) / 10
    cursor = 0
    flags, messages, monitoring, reports = [], [], [], []

    def integrate(show_progress, remaining):
        nonlocal cursor
        stop = min(cursor + partition, times.size)
        offset = 0.0 if cursor == 0 else times[cursor - 1]
        diag = _cadence_diag(times[cursor:stop] - offset, times[cursor:stop])
        flags.append(show_progress)
        cursor = stop
        return diag.t, diag, object(), object()

    def monitor(t, q, final):
        monitoring.append((t.copy(), q.copy()))
        return {"stop": False}

    result = run_adaptive_runtime_chunk_loop(
        integrate_chunk=integrate,
        t_max=1.0,
        chunk_steps=partition,
        label="cadence",
        diagnostics_stride=7,
        diagnostics_interval=0.25,
        stop_condition=monitor,
        show_progress=True,
        status_callback=messages.append,
        progress=lambda *args: reports.append(args),
        time_offset=3.0,
        progress_t_max=4.0,
    )
    expected = np.asarray([0.3, 0.5, 0.8, 1.0])
    np.testing.assert_allclose(result.diagnostics.t, expected, atol=1e-14)
    np.testing.assert_allclose(result.diagnostics.heat_flux_t, expected, atol=1e-14)
    np.testing.assert_allclose(result.diagnostics.resolved.Phi2_kxt[:, 0], expected)
    np.testing.assert_allclose(result.diagnostics.dt_t, 0.1)
    np.testing.assert_allclose(monitoring[-1][0], times)
    np.testing.assert_allclose(monitoring[-1][1], times)
    assert flags and all(flags)  # a chunk reports inside itself too
    assert "from t=3 up to t_max=4" in messages[0]
    assert reports[-1][:2] == (4.0, 4.0) and reports[-1][2].shape == (1,)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_physical_cadence_deduplicates_crossings_and_keeps_final(dtype):
    from gkx.workflows.runtime.diagnostic_arrays import _time_sample_runtime_diagnostics

    diag = _cadence_diag(np.asarray([0.1, 0.9, 1.0], dtype=dtype))
    selected = _time_sample_runtime_diagnostics(diag, 0.2)
    np.testing.assert_allclose(selected.t, [0.9, 1.0])
    final_only = _time_sample_runtime_diagnostics(diag, 2.0)
    np.testing.assert_allclose(final_only.t, [1.0])
    boundary = _cadence_diag(np.asarray([0.25, 0.25, 0.5], dtype=dtype))
    selected = _time_sample_runtime_diagnostics(boundary, 0.25, previous_time=0.25)
    np.testing.assert_allclose(selected.t, [0.5])
    exact = _cadence_diag(np.asarray([0.1, 0.2, 0.3], dtype=dtype))
    np.testing.assert_allclose(_time_sample_runtime_diagnostics(exact, 0.1).t, exact.t)


def test_physical_cadence_keeps_the_accepted_terminal_row_before_padding():
    from gkx.workflows.runtime.diagnostic_arrays import _time_sample_runtime_diagnostics

    diag = replace(_cadence_diag([0.1, 0.3, 0.3]), dt_t=np.asarray([0.1, 0.2, 0.0]))
    selected = _time_sample_runtime_diagnostics(diag, 0.25)
    np.testing.assert_allclose(selected.t, [0.3])
    np.testing.assert_allclose(selected.dt_t, [0.2])
    diag = _cadence_diag(np.arange(1, 11) / 10)
    selected = _time_sample_runtime_diagnostics(
        diag, 0.25, previous_time=1.13, time_offset=1.13
    )
    np.testing.assert_allclose(selected.t, [0.2, 0.4, 0.7, 0.9, 1.0])


def _lawson_box(nl, nm, n=4):
    import gkx

    case = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    case = case.replace(grid=replace(case.grid, Nx=n, Ny=n, Nz=n, ntheta=n))
    geom = rt.build_runtime_geometry(case)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, case.grid))
    params = rt.build_runtime_linear_params(case, Nm=nm, geom=geom)
    cache = build_linear_cache(
        grid, ensure_flux_tube_geometry_data(geom, grid.z), params, nl, nm
    )
    return case, grid, geom, params, cache


@pytest.mark.parametrize("kron_moments", [0, 128], ids=["separable", "dense"])
def test_lawson_drift_factor_is_the_matrix_exponential_of_the_truncated_operator(
    monkeypatch, kron_moments
):
    """exp(h L_d) from the eigenbasis equals ``expm`` of the production drift operator."""
    import gkx.solvers.nonlinear.lawson as lawson
    from scipy.linalg import expm
    from gkx.terms.linear_terms import drift_contributions

    monkeypatch.setattr(lawson, "_KRON_MOMENTS", kron_moments)
    with jax.enable_x64(True):
        nl, nm = 3, 5
        case, _grid, _geom, params, cache = _lawson_box(nl, nm)
        terms = rt.build_runtime_term_config(case)
        factor = lawson.build_drift_factor(cache, params, terms, 1, jnp.float64)
        shape = (1, nl, nm, *cache.cv_d.shape)
        size = int(np.prod(shape))
        ones, zero = jnp.ones(()), jnp.zeros(())

        def drift(x):  # the production curvature + grad-B terms, mirror off
            _, curv, gradb = drift_contributions(
                x.reshape(shape),
                cache,
                vth=jnp.ones(1),
                tz=jnp.asarray(params.tz).reshape(1),
                omega_d_scale=params.omega_d_scale,
                weights=(zero, ones, ones),
                imag=jnp.asarray(1j),
            )
            return np.asarray(curv + gradb).reshape(-1)

        eye = jnp.eye(size, dtype=jnp.complex128)
        operator = np.stack([drift(eye[i]) for i in range(size)], axis=1)
        h = 40.0 / np.abs(np.linalg.eigvals(operator)).max()  # |h L_d| = 40
        x = np.random.default_rng(0).standard_normal((2, size))
        x = (x[0] + 1j * x[1]).reshape(shape)
        eigen = factor.forward(jnp.asarray(x))
        got = np.asarray(factor.inverse(factor.rotate(eigen, h))).reshape(-1)
        want = expm(h * operator) @ x.reshape(-1)
        assert np.linalg.norm(got - want) < 1e-12 * np.linalg.norm(want)
        np.testing.assert_allclose(np.asarray(factor.inverse(eigen)), x, atol=1e-13)


@pytest.mark.parametrize("method", ["rk3", "rk4"])
def test_lawson_steppers_follow_the_explicit_ones_at_a_small_step(method):
    """At a step far inside both stability limits the two routes integrate one system."""
    import gkx

    case = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    case = case.replace(
        grid=replace(case.grid, Nx=8, Ny=8, Nz=8, ntheta=8),
        init=replace(case.init, init_amp=0.05),  # the bracket is not negligible
    )
    wg = {}
    for name in (method, f"lawson-{method}"):
        time = replace(
            case.time, method=name, dt=0.01, fixed_dt=True, t_max=0.4, run_to="t_max"
        )
        out = gkx.solve(case.replace(time=time), ky_target=case.run.ky, Nl=3, Nm=6)
        wg[name] = np.asarray(out.diagnostics.Wg_t)
    assert np.ptp(wg[method]) > 0.01 * wg[method][0]
    np.testing.assert_allclose(wg[f"lawson-{method}"], wg[method], rtol=2e-4)


def _cyclone_tutorial_box(**collisions):
    import gkx
    from support.paths import REPO_ROOT

    case = gkx.load(str(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml"))
    return replace(
        case,
        grid=replace(case.grid, Nx=8, Ny=8),
        time=replace(
            case.time, method="rk4", fixed_dt=False, t_max=1.0, run_to="t_max",
            sample_stride=1, diagnostics_stride=1,
        ),
        collisions=replace(case.collisions, **collisions),
    )  # fmt: skip


def test_adaptive_step_bound_counts_hypercollisions():
    """rk4 at nu_hyper_m = 16 takes stable steps from the start.

    The bound used to leave the hypercollision rate out: the first chunk blew up
    and was repeated at a half and then a quarter of the CFL factor.
    """
    import gkx
    from gkx.workflows.nonlinear import _nonlinear_cfl_margin, _prepare_context

    case = _cyclone_tutorial_box(nu_hyper_m=16.0)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        out = gkx.solve(case, ky_target=0.3, Nl=2, Nm=8)
    assert not [w for w in seen if "unstable" in str(w.message)]
    assert np.isfinite(np.asarray(out.diagnostics.Wg_t)).all()

    # The report of a fixed step counts it too.
    omega = {}
    for nu in (1.0, 16.0):
        cfg = _cyclone_tutorial_box(nu_hyper_m=nu)
        cfg = replace(cfg, time=replace(cfg.time, fixed_dt=True, dt=1.0e-3))
        ctx, cfg = _prepare_context(
            cfg, ky_target=0.3, kx_target=None, Nl=2, Nm=8,
            dt=None, steps=1, status=lambda _line: None,
        )  # fmt: skip
        omega[nu] = _nonlinear_cfl_margin(cfg, ctx, Nl=2, Nm=8)[2][2]
    assert omega[16.0] > 2.0 * omega[1.0]


@pytest.mark.parametrize(
    "collisions, species_nm",
    [
        ({"nu_hyper_m": 16.0}, None),
        ({"nu_hyper_m": 0.0, "nu_hyper_l": 2.0, "nu_hyper": 1.0,
          "hypercollisions_const": 1.0, "hypercollisions_kz": 0.0}, None),
        ({"nu_hyper_m": 64.0}, 4),  # a species with fewer moments than the state
    ],
    ids=["kz", "const", "species_moments"],
)  # fmt: skip
def test_max_hypercollision_rate_is_that_of_the_operator(collisions, species_nm):
    """Power iteration on the hypercollision term alone gives the same rate."""
    from gkx.operators.nonlinear.policies import max_hypercollision_rate
    from gkx.terms.assembly import assemble_rhs_cached
    from gkx.workflows.nonlinear import _prepare_context

    cfg = _cyclone_tutorial_box(**collisions)
    cfg = replace(cfg, species=tuple(replace(s, Nm=species_nm) for s in cfg.species))
    ctx, _ = _prepare_context(
        cfg, ky_target=0.3, kx_target=None, Nl=3, Nm=8,
        dt=None, steps=1, status=lambda _line: None,
    )  # fmt: skip
    geom = ensure_flux_tube_geometry_data(ctx.geom, ctx.grid.z)
    cache = build_linear_cache(ctx.grid, geom, ctx.params, Nl=3, Nm=8)
    only = TermConfig(
        streaming=0.0, mirror=0.0, curvature=0.0, gradb=0.0, diamagnetic=0.0,
        collisions=0.0, hyperdiffusion=0.0, end_damping=0.0, apar=0.0, bpar=0.0,
    )  # fmt: skip
    measured = collision_rate_bound(
        lambda G: assemble_rhs_cached(G, cache, ctx.params, terms=only)[0],
        jnp.zeros_like(ctx.G0),
        iterations=200,
        margin=1.0,
    )
    rate = max_hypercollision_rate(ctx.params, cache)
    assert measured > 0.0
    np.testing.assert_allclose(rate, measured, rtol=2e-2)
    assert max_hypercollision_rate(ctx.params, cache, 0.0) == 0.0
    both = measured_streaming_frequency(
        ctx.params, cache, nl=3, nm=8, hypercollisions=1.0, absorber_vs=1.0
    )
    assert both > 0.98 * rate


def test_step_bound_holds_for_a_mode_that_streams_and_is_damped(monkeypatch):
    """Periodic slab with Laguerre damping at the streaming estimate: |lambda| of the
    mode that does both is 1.2 times either rate, outside rk4 at the larger of them.
    """
    from gkx.operators.nonlinear import policies
    from gkx.solvers.nonlinear.diagnostics import _laguerre_velocity_max
    from gkx.terms.assembly import assemble_rhs_cached
    from gkx.workflows.nonlinear import _nonlinear_cfl_margin, _prepare_context

    cfg = _cyclone_tutorial_box(
        nu_hyper_m=0.0, nu_hyper_l=1031.0, hypercollisions_const=1.0,
        hypercollisions_kz=0.0,
    )  # fmt: skip
    cfg = replace(
        cfg,
        geometry=replace(cfg.geometry, model="slab", s_hat=0.0, epsilon=0.0),
        grid=replace(cfg.grid, Nx=1, boundary="periodic", ntheta=96, nperiod=1),
        time=replace(cfg.time, fixed_dt=True, dt=1.0e-3),
        terms=replace(cfg.terms, end_damping=0.0),
    )
    ctx, cfg = _prepare_context(
        cfg, ky_target=0.3, kx_target=None, Nl=3, Nm=8,
        dt=None, steps=1, status=lambda _line: None,
    )  # fmt: skip
    geom = ensure_flux_tube_geometry_data(ctx.geom, ctx.grid.z)
    cache = build_linear_cache(ctx.grid, geom, ctx.params, Nl=3, Nm=8)
    streaming = _linear_frequency_bound(ctx.grid, geom, ctx.params, 3, 8)[2]
    damping = policies.max_hypercollision_rate(ctx.params, cache)
    np.testing.assert_allclose(damping, streaming, rtol=1e-3)

    # Top Hermite streaming vector of l = 2 on parallel harmonic 47.
    ladder = np.diag(np.sqrt(np.arange(1, 8)), 1)
    hermite = np.linalg.eigh(ladder + ladder.T)[1][:, -1]
    wave = np.exp(2j * np.pi * 47 * np.arange(96) / 96)
    G = jnp.zeros_like(ctx.G0).at[0, 2, :, 0, 0, :].set(hermite[:, None] * wave)
    only = TermConfig(
        mirror=0.0, curvature=0.0, gradb=0.0, diamagnetic=0.0, collisions=0.0,
        hyperdiffusion=0.0, end_damping=0.0, apar=0.0, bpar=0.0,
    )  # fmt: skip
    dG = assemble_rhs_cached(G, cache, ctx.params, terms=only)[0]
    lam = complex(jnp.vdot(G, dG) / jnp.vdot(G, G))
    assert jnp.linalg.norm(dG - lam * G) < 1e-4 * jnp.linalg.norm(dG)

    bounds = policies._build_nonlinear_cfl_bounds(
        ctx.grid, geom, ctx.params, cache, real_dtype=jnp.float32,
        linear_frequency_bound_fn=_linear_frequency_bound,
        laguerre_velocity_max_fn=_laguerre_velocity_max, hypercollisions=1.0,
    )  # fmt: skip
    reported = _nonlinear_cfl_margin(cfg, ctx, Nl=3, Nm=8)[0]
    for dt in (reported, 0.9 * 2.7 / float(jnp.sum(bounds.linear_omega))):
        z = lam * dt
        assert abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) <= 1.0

    # A mesh without room for the basis still gets a bound, and says so once.
    def refuse(*_args):
        raise MemoryError("85 GB per device")

    def mesh(*_args):
        return None, jnp.zeros(()).sharding

    monkeypatch.setattr(policies, "_require_basis_memory", refuse)
    measure = partial(
        policies.measured_streaming_frequency,
        ctx.params, nl=3, nm=8, hypercollisions=1.0, mesh_operator=mesh,
    )  # fmt: skip
    with pytest.warns(RuntimeWarning, match="85 GB per device") as record:
        fallback = measure(cache, absorber_vs=streaming)
    assert fallback == streaming + damping
    assert [w.category for w in record] == [RuntimeWarning]
    # Where the end absorber needs the measurement, running out of memory still raises.
    absorbing = replace(cache, damp_profile=jnp.ones_like(cache.damp_profile))
    with pytest.raises(MemoryError):
        measure(absorbing, absorber_vs=1e-6)


@pytest.mark.parametrize("rate", [0.2, 0.75])
def test_step_bound_holds_for_a_mode_the_fields_lift(rate):
    """Adiabatic electrons at tau_e = 0.101: the field solve lifts the undamped mode
    to 1.16 times the streaming estimate and 3 times the Hermite matrix alone.

    At 0.2 of the estimate nothing is measured and the mode stays inside RK4's
    region; at 0.75 the step needs the measured 1.167 times the estimate.
    """
    from gkx.operators.nonlinear.policies import measured_streaming_frequency
    from gkx.terms.assembly import assemble_rhs_cached
    from gkx.workflows.nonlinear import _nonlinear_cfl_margin, _prepare_context

    only = TermConfig(
        mirror=0.0, curvature=0.0, gradb=0.0, diamagnetic=0.0, collisions=0.0,
        hyperdiffusion=0.0, end_damping=0.0, apar=0.0, bpar=0.0,
    )  # fmt: skip
    base = _cyclone_tutorial_box(
        nu_hyper_m=0.0, hypercollisions_const=0.0, hypercollisions_kz=0.0
    )
    base = replace(
        base,
        physics=replace(base.physics, tau_e=0.101),
        geometry=replace(base.geometry, model="slab", s_hat=0.0, epsilon=0.0),
        grid=replace(base.grid, boundary="periodic", ntheta=31, nperiod=1),
        time=replace(base.time, fixed_dt=True, dt=1.0e-3),
        terms=only,
    )
    streaming = 42.426407  # the analytic estimate of this box
    cfg = replace(base, collisions=replace(base.collisions, nu_hyper=rate * streaming))
    ctx, cfg = _prepare_context(
        cfg, ky_target=0.02, kx_target=None, Nl=1, Nm=2,
        dt=None, steps=1, status=lambda _line: None,
    )  # fmt: skip
    geom = ensure_flux_tube_geometry_data(ctx.geom, ctx.grid.z)
    cache = build_linear_cache(ctx.grid, geom, ctx.params, Nl=1, Nm=2)
    dt, _, omega = _nonlinear_cfl_margin(cfg, ctx, Nl=1, Nm=2)

    # The (ky, kx) = (0.035, 0) harmonic 15 block of the whole RHS, two by two.
    wave = np.exp(2j * np.pi * 15 * np.arange(31) / 31)

    def rhs(v):
        G = jnp.zeros_like(ctx.G0).at[0, 0, :, 1, 0, :].set(v[:, None] * wave)
        return assemble_rhs_cached(G, cache, ctx.params, terms=only)[0]

    block = [rhs(v)[0, 0, :, 1, 0, :] @ wave.conj() / 31 for v in np.eye(2)]
    lam = np.linalg.eigvals(np.column_stack(block))
    z = lam[np.argmax(np.abs(lam))] * dt
    assert abs(1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24) <= 1.0

    measured = measured_streaming_frequency(
        ctx.params, cache, nl=1, nm=2, hypercollisions=1.0, absorber_vs=streaming
    )
    if rate < 0.25:
        assert measured == 0.0
        np.testing.assert_allclose(omega[2], streaming, rtol=1e-5)
    else:
        np.testing.assert_allclose([measured, omega[2]], 49.52024, rtol=1e-4)


def test_lawson_cfl_bound_leaves_out_the_drift_frequencies():
    from gkx.operators.nonlinear.policies import _build_nonlinear_cfl_bounds
    from gkx.solvers.nonlinear.diagnostics import _laguerre_velocity_max
    from gkx.solvers.time_explicit import _linear_frequency_bound

    _case, grid, geom, params, cache = _lawson_box(2, 4, n=8)
    omega = {}
    for exact in (False, True):
        bounds = _build_nonlinear_cfl_bounds(
            grid,
            ensure_flux_tube_geometry_data(geom, grid.z),
            params,
            cache,
            real_dtype=jnp.float32,
            linear_frequency_bound_fn=_linear_frequency_bound,
            laguerre_velocity_max_fn=_laguerre_velocity_max,
            drift_exact=exact,
        )
        omega[exact] = np.asarray(bounds.linear_omega)
    assert omega[False][0] > 0.0 and omega[False][1] > 0.0
    np.testing.assert_array_equal(omega[True][:2], 0.0)
    assert omega[True][2] == omega[False][2] > 0.0


@pytest.mark.parametrize(
    ("omega", "cap_ratio", "sharded", "method"),
    [
        # Frequency bounds (radial drift, binormal drift, streaming) and step cap over the
        # rk4-pi bound step measured on the decks of the Lawson study (cap dt = 0.1 unless
        # noted), with the faster stepper of each.
        ([21.1, 26.7, 24.7], 2.86, False, "lawson-rk4-pi"),  # Cyclone (8, 16)
        ([19.2, 24.2, 24.7], 2.68, False, "lawson-rk4-pi"),  # Cyclone (4, 16)
        ([62.9, 23.3, 24.7], 4.37, False, "lawson-rk4-pi"),  # Miller (8, 16)
        ([774.3, 4839.2, 1416.4], 2.78, False, "lawson-rk4-pi"),  # ETG, dt_max 0.001
        (
            [10.5, 13.3, 17.5],
            16.3,
            False,
            "lawson-rk4-pi",
        ),  # Cyclone (4, 8), cap lifted
        ([10.5, 13.3, 17.5], 1.63, False, "rk4-pi"),  # Cyclone (4, 8): the cap binds
        ([8.4, 10.6, 15.1], 1.34, False, "rk4-pi"),  # Cyclone (4, 6)
        ([31.4, 11.6, 17.4], 2.38, False, "rk4-pi"),  # Cyclone Miller
        ([15.5, 14.0, 31.6], 2.41, False, "rk4-pi"),  # W7-X QI
        ([8.6, 9.4, 18.8], 1.45, False, "rk4-pi"),  # HSX
        ([17.3, 18.9, 26.6], 2.48, False, "rk4-pi"),  # HSX (8, 16)
        ([4.6, 5.7, 1001.5], 90.0, False, "rk4-pi"),  # kinetic electrons: streaming
        ([21.1, 26.7, 24.7], 2.86, True, "rk4-pi"),  # the sharded routes keep rk4-pi
    ],
)
def test_auto_stepper_follows_the_drift_share_and_the_step_cap(
    omega, cap_ratio, sharded, method
):
    from gkx.config import RuntimeConfig, TimeConfig
    from gkx.workflows.nonlinear import _resolve_auto_stepper

    cfg = RuntimeConfig(time=TimeConfig(method="auto"))
    messages: list[str] = []
    out = _resolve_auto_stepper(
        cfg,
        (0.05, cap_ratio, np.asarray(omega)),
        exact_drift_ok=not sharded,
        status=messages.append,
    )
    assert out.time.method == method
    assert method in messages[0]
    # a mesh run that would take lawson says why its steps differ from serial
    assert ("differ from a serial auto run" in messages[0]) == sharded


def test_auto_stepper_without_a_bound_takes_rk4_pi():
    from gkx.config import RuntimeConfig, TimeConfig
    from gkx.workflows.nonlinear import _resolve_auto_stepper

    cfg = RuntimeConfig(time=TimeConfig(method="auto"))
    out = _resolve_auto_stepper(cfg, None, exact_drift_ok=True, status=lambda _: None)
    assert out.time.method == "rk4-pi"


def test_chunk_runaway_ignores_small_seeds_and_zero_start():
    from gkx.workflows.nonlinear import _chunk_runaway

    assert not _chunk_runaway(np.asarray([1e-12, 1e-6]))  # linear growth, tiny seed
    assert not _chunk_runaway(np.asarray([0.0, 5.0]))  # no starting energy to compare
    assert not _chunk_runaway(np.asarray([-1.0, 1e9]))
    assert _chunk_runaway(np.asarray([1.0, 1e5]))
    assert _chunk_runaway(np.asarray([1.0, np.nan]))
    assert _chunk_runaway(np.asarray([0.0, np.inf]))


def _tutorial_fixed_rk4(dt: float, t_max: float):
    import gkx

    deck = gkx.load(REPO_ROOT / "examples/03_nonlinear_tokamak/case.toml")
    time_cfg = replace(
        deck.time, method="rk4", fixed_dt=True, dt=dt, t_max=t_max, sample_stride=1
    )
    case = deck.replace(time=replace(time_cfg, diagnostics_stride=1))
    return gkx.solve(case, ky_target=case.run.ky).diagnostics


@pytest.mark.skipif(not jax.config.jax_enable_x64, reason="float32 overflows first")
def test_fixed_step_growth_guard_on_the_tutorial_deck():
    """An unstable fixed step raises before Wg overflows; the default step does not.

    The rk4 stability edge of the tutorial deck is between dt = 0.21 (Wg follows
    the ITG growth to t = 10) and 0.22, measured by bisection like the expm edge
    of the numerics report (e1). At 1.5 times the edge, dt = 0.32, Wg grows by
    e^3.7 per step and reaches 1.5e42 at t = 4.8 while staying finite in float64.
    """

    with pytest.warns(RuntimeWarning, match="explicit CFL bound"):
        with pytest.raises(
            RuntimeError, match=r"Wg grew by a factor .* sample 5 at t=1\.92"
        ):
            _tutorial_fixed_rk4(0.32, 4.8)
    wg = np.asarray(_tutorial_fixed_rk4(0.1, 10.0).Wg_t)
    assert np.isfinite(wg).all() and wg[-1] < 1e-4


_FIXED_STEP_NONLINEAR_DECKS = (
    "kbm_nonlinear",
    "kbm_nonlinear_seed",
    "kbm_nonlinear_short",
    "kbm_nonlinear_t100",
    "kbm_nonlinear_t100_nx4ny8_dt9e4",
    "cyclone_nonlinear_short",
)


def test_every_fixed_step_nonlinear_deck_is_in_the_growth_guard_list():
    import gkx

    found = set()
    for path in sorted(REPO_ROOT.glob("examples/*/*.toml")) + sorted(
        REPO_ROOT.glob("benchmarks/cases/*.toml")
    ):
        try:
            case = gkx.load(path)
        except Exception:  # a deck whose equilibrium file is not in the checkout
            continue
        if case.physics.nonlinear and case.time.fixed_dt:
            found.add(path.stem)
    assert found == set(_FIXED_STEP_NONLINEAR_DECKS)


@pytest.mark.parametrize("name", _FIXED_STEP_NONLINEAR_DECKS)
def test_fixed_step_growth_guard_passes_the_start_up_of_the_shipped_decks(name):
    """The first 16 steps of each shipped fixed-step deck do not trip the guard.

    The two KBM replay decks start from a seed in the electrons only, and Wg
    doubles per step over the first steps while the fields and the ions
    respond: 0.36 of gamma_max dt, above the per-sample limit, at the deck step
    and at a quarter of it. Sampling every step in 16-step chunks is the
    strictest way the guard sees a deck (sample spacing = dt).
    """
    import gkx

    deck = gkx.load(REPO_ROOT / f"benchmarks/cases/{name}.toml")
    time = replace(
        deck.time,
        t_max=16.5 * deck.time.dt,
        sample_stride=1,
        diagnostics_stride=1,
        chunk_steps=16,
        run_to="t_max",
    )
    wg = np.asarray(gkx.solve(deck.replace(time=time)).diagnostics.Wg_t)
    assert wg.size >= 16 and np.isfinite(wg).all()


def _growth_diag(wg, dt=1.0):
    wg = np.asarray(wg, dtype=float)
    return SimpleNamespace(t=dt * np.arange(wg.size), Wg_t=wg)


def test_growth_guard_judges_persistence_not_a_single_sample():
    from gkx.workflows.runtime.diagnostic_arrays import validate_runtime_growth

    gamma_max = 1.0  # limit: exp(0.25) per unit time
    start_up = [1.0, 2.0, 3.6, 5.0, 6.0, 6.5] + [6.8] * 10  # algebraic, then flat
    validate_runtime_growth(_growth_diag(start_up), gamma_max)
    # factor 4 per sample sustained: the raise names the first sample over the limit
    with pytest.raises(
        RuntimeError, match=r"factor 2 from sample 0 to sample 1 at t=1"
    ):
        validate_runtime_growth(
            _growth_diag([1.0, 2.0] + list(2.0 * 4.0 ** np.arange(1, 9))), gamma_max
        )
    # a dip below the limit between two bursts does not reset the sum
    burst = [1.0, 1e2, 90.0, 9e3, 8.1e3, 8.1e5, 7.3e5, 7.3e7]
    with pytest.raises(RuntimeError, match="stayed above it"):
        validate_runtime_growth(_growth_diag(burst), gamma_max)


@pytest.mark.parametrize("size", [1, 100, 128, 1024])
def test_growth_guard_judges_chunks_like_the_whole_run(size):
    """1 % per step above the limit passes ln(100) after 461 steps, however the
    1024 steps are cut; 1 % below it never does, also after a start-up burst."""

    from gkx.workflows.runtime.diagnostic_arrays import validate_runtime_growth

    def judge(wg, size, dt=0.01):
        before = None
        for i in range(0, wg.size, size):
            part = wg[i : i + size]
            chunk = SimpleNamespace(t=dt * np.arange(1, part.size + 1), Wg_t=part)
            before = validate_runtime_growth(chunk, 1.0, before=before)
        return before

    steps, limit = np.arange(1024), 0.25 * 0.01
    match = r"sample 0 to sample 1 at t=0\.02, .* above it to sample 461 "
    with pytest.raises(RuntimeError, match=match):
        judge(np.exp((limit + 0.01) * steps), size)
    burst = np.where(steps < 300, 0.01 * steps, 3.0 - 0.01 * (steps - 300))
    whole, parts = (judge(np.exp(limit * steps + burst), n) for n in (1024, size))
    assert parts.sample == whole.sample == 1023 and parts.total == whole.total == 0.0
    assert parts.t == pytest.approx(whole.t) and parts.wg == whole.wg


@pytest.mark.parametrize(
    "wg",
    [
        pytest.param([0.0, 0.0, 0.0, 0.0], id="zero everywhere"),
        pytest.param([0.0, 1e-30, 2e-30, 3e-30], id="starts from zero"),
        pytest.param([1.0], id="one sample"),
        pytest.param([1.0, 1.0, np.nan], id="not a number"),
    ],
)
def test_growth_guard_does_not_judge_a_ratio_without_a_finite_ratio(wg):
    from gkx.workflows.runtime.diagnostic_arrays import validate_runtime_growth

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no divide-by-zero warning either
        validate_runtime_growth(_growth_diag(wg), 1.0)


def test_growth_guard_is_off_without_a_frequency():
    from gkx.workflows.runtime.diagnostic_arrays import validate_runtime_growth

    runaway = _growth_diag(10.0 ** np.arange(8))
    for gamma_max in (None, 0.0, np.nan):
        validate_runtime_growth(runaway, gamma_max)
    with pytest.raises(RuntimeError, match="stayed above it"):
        validate_runtime_growth(runaway, 1.0)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("stride", [1, 7])
def test_growth_guard_catches_unstable_growth_at_any_sample_spacing(dtype, stride):
    from gkx.workflows.runtime.diagnostic_arrays import validate_runtime_growth

    # e^3.7 per step of dt = 0.1 and gamma_max = 4: ln growth / (gamma_max dt) = 9
    wg = (1e-20 * np.exp(3.7 * stride * np.arange(5))).astype(dtype)
    with pytest.raises(RuntimeError, match="the fixed step is unstable"):
        validate_runtime_growth(_growth_diag(wg, dt=0.1 * stride), 4.0)


# ``[time] compact_modes`` carries only the kept 2/3 (ky, kx) block inside the
# compiled explicit step and zero-pads it for the bracket transforms. Same
# operators on the same modes, so the two code paths agree to round-off; the
# tests below are identities between the two paths, not physics references.
def _compact_modes_deck(method: str = "rk4-pi", **time):
    """The G1 Cyclone deck at 12 x 12 x 8: Miller, linked with s_hat 0.8 (chains
    of up to 7 kx links on the 4 x 7 kept block), hyperdiffusion, hypercollisions,
    end damping and Lenard-Bernstein collisions at nu_ii = 0.01, amplitude 1 so
    the bracket is not negligible."""

    cfg = load(REPO_ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml")
    return replace(
        cfg,
        species=(replace(cfg.species[0], nu=0.01),),
        grid=replace(cfg.grid, Nx=12, Ny=12, Nz=8, ntheta=8),
        init=replace(cfg.init, init_amp=1.0),
        time=replace(
            cfg.time,
            run_to="t_max",
            method=method,
            chunk_steps=16,
            sample_stride=1,
            diagnostics_stride=1,
            **{"collision_operator": "lenard_bernstein", "t_max": 3.0, **time},
        ),
    )


def test_compact_cache_builds_inside_a_trace() -> None:
    """A named mesh RHS rebuilds its kept-block closures inside a jitted call, where
    the chain indices are traced: the cut is the same, the cover check is skipped."""
    from gkx.geometry import apply_geometry_grid_defaults
    from gkx.operators.linear.cache_model import compact_cache
    from gkx.workflows.runtime.startup import (
        build_runtime_geometry,
        build_runtime_linear_params,
    )

    cfg = _compact_modes_deck()
    geom = build_runtime_geometry(cfg)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    params = build_runtime_linear_params(cfg, Nm=3, geom=geom, nonlinear=True)
    geom = ensure_flux_tube_geometry_data(geom, grid.z)
    cache = build_linear_cache(grid, geom, params, 2, 3)
    concrete = compact_cache(cache).linked_inverse_permutation
    traced = jax.jit(lambda c: compact_cache(c).linked_inverse_permutation)(cache)
    np.testing.assert_array_equal(np.asarray(traced), np.asarray(concrete))


def test_a_repeated_collisional_run_compiles_nothing_new() -> None:
    """The collision-rate power iteration reuses its executable across runs of a
    deck: the first run compiles (the listener sees it), an identical second run
    compiles nothing."""
    from gkx.runtime import run_runtime_nonlinear

    cfg = _compact_modes_deck(method="rk4", fixed_dt=True, dt=0.02)
    compiles: list[float] = []
    live = [True]

    def count(event, duration, **_):
        if live[0] and event == "/jax/core/compile/backend_compile_duration":
            compiles.append(duration)

    jax.monitoring.register_event_duration_secs_listener(count)
    jax.clear_caches()  # the first run below must compile
    seen = []
    try:
        for _ in range(2):
            compiles.clear()
            run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=4, return_state=True)
            seen.append(len(compiles))
    finally:
        live[0] = False  # jax < 0.10 has no public unregister
        unregister = getattr(jax.monitoring, "unregister_event_duration_listener", None)
        if unregister is not None:
            unregister(count)
    assert seen[0] > 0, "the listener saw no compilation on a cold run"
    assert seen[1] == 0, f"{seen[1]} compilations on a repeated run"


def _compact_and_full(cfg, nl=2, nm=4, monkeypatch=None):
    """Run ``cfg`` with the flag off and on; return both results."""
    from gkx.runtime import run_runtime_nonlinear

    def run(compact):
        case = replace(cfg, time=replace(cfg.time, compact_modes=compact))
        return run_runtime_nonlinear(case, Nl=nl, Nm=nm, return_state=True)

    return run(False), run(True)


def _assert_same_run(full, compact, tol=1e-11):
    """State, heat flux, free energy and the ky spectra agree to ``tol`` of their scale.

    Adaptive steps differ by about 1e-14 between the paths (the CFL Arnoldi of
    streaming plus the end layer sums in another order), which 30 steps carry to
    about 1e-12; at a fixed step the two paths agree exactly (Landau case).

    In float32 the two paths round differently (their FFTs and sums run on
    different layouts); the adaptive step and the stiff kinetic-electron IMEX
    factor amplify that to 8e-5 (measured), so the bound there is ``3e-4``.
    """

    tol = by_precision(tol, 3.0e-4)
    assert compact.state.shape == full.state.shape
    pairs = [(full.state, compact.state)]
    for d_full, d_compact in ((full.diagnostics, compact.diagnostics),):
        assert np.asarray(d_full.t).size >= 3
        np.testing.assert_allclose(d_compact.t, d_full.t, rtol=tol, atol=0.0)
        pairs += [(d_full.heat_flux_t, d_compact.heat_flux_t)]
        pairs += [(d_full.Wg_t, d_compact.Wg_t)]
        for name in ("Wg_kyst", "Phi2_kyt", "HeatFlux_kyst"):
            pairs += [
                (getattr(d_full.resolved, name), getattr(d_compact.resolved, name))
            ]
    for a, b in pairs:
        a, b = np.asarray(a), np.asarray(b)
        scale = np.max(np.abs(a))
        assert scale > 0.0
        assert np.max(np.abs(b - a)) <= tol * scale


@pytest.mark.parametrize(
    "operator", ["none", "lenard_bernstein", "landau", "sugama", "improved_sugama"]
)
def test_compact_modes_step_is_identical_for_every_collision_operator(
    operator, monkeypatch
):
    """Identity between two code paths, flag on and off, over about 30 steps.

    The operators act on whatever (ky, kx) block they are handed: the velocity
    blocks of Landau and Sugama do not depend on k, Lenard-Bernstein reads the
    block's own b. Same sums in a different order: float64 round-off.
    """
    from gkx.solvers.nonlinear import diagnostics as step_module

    built = []
    compact_cache = step_module.compact_cache

    def counting(cache):
        built.append(compact_cache(cache))
        return built[-1]

    monkeypatch.setattr(step_module, "compact_cache", counting)
    full, compact = _compact_and_full(_compact_modes_deck(collision_operator=operator))
    # The flag reached the step: it ran on the 4 x 7 kept block of the 7 x 12 grid.
    assert built and (built[-1].ky.size, built[-1].kx.size) == (4, 7)
    _assert_same_run(full, compact)


def _ke_deck(**time):
    """Example 05 at 12 x 12 x 8, Landau at nu_i = 0.01, ions (2, 2) and
    electrons (2, 3) moments: kinetic electrons with per-species counts."""
    cfg = load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml")
    ion, electron = cfg.species
    return replace(
        cfg,
        species=(
            replace(ion, nu=0.01, Nl=2, Nm=2),
            replace(electron, nu=0.01 / electron.mass**0.5, Nl=2, Nm=3),
        ),
        grid=replace(cfg.grid, Nx=12, Ny=12, Nz=8, ntheta=8),
        init=replace(cfg.init, init_amp=1e-3),
        time=replace(
            cfg.time,
            run_to="t_max",
            chunk_steps=16,
            sample_stride=1,
            diagnostics_stride=1,
            **time,
        ),
    )


# Each case changes one thing of the Cyclone deck (or uses the kinetic-electron or
# KBM deck); all are float64 round-off identities. ``rk4-pi`` with kinetic
# electrons is left out on purpose: its controller swings dt by 5x per step there
# and amplifies round-off (3e-15 -> 4e-7 over 80 steps, the same with the flag off
# and fixed dt gives 2e-14), so it is not an identity test.
_COMPACT_CASES = {
    "rk2": lambda: _compact_modes_deck("rk2"),
    "rk3": lambda: _compact_modes_deck("rk3"),
    "rk4": lambda: _compact_modes_deck("rk4"),
    "sspx3": lambda: _compact_modes_deck("sspx3"),
    "lawson-rk4-pi": lambda: _compact_modes_deck("lawson-rk4-pi"),
    "collision_split": lambda: _compact_modes_deck(
        collision_operator="landau", collision_split=True
    ),
    "periodic": lambda: _grid_case(boundary="periodic"),
    "odd Ny": lambda: _grid_case(Ny=13),
    "single ky": lambda: _grid_case(Ny=4),
    "Nx = 1": lambda: _grid_case(Nx=1),
    "odd Nx": lambda: _grid_case(Nx=13),
    "kinetic electrons, rk4": lambda: _ke_deck(
        method="rk4", fixed_dt=True, dt=5e-5, t_max=2e-3
    ),
    # fixed dt: the Landau operator becomes the implicit sub-step of the chain
    "kinetic electrons, imex-ars3": lambda: _ke_deck(
        method="imex-ars3", fixed_dt=True, dt=0.01, t_max=0.05
    ),
}


def _grid_case(**grid):
    cfg = _compact_modes_deck(collision_operator="landau")
    return replace(cfg, grid=replace(cfg.grid, **grid))


@pytest.mark.parametrize("case", list(_COMPACT_CASES))
def test_compact_modes_step_is_identical_across_steppers_and_grids(case):
    cfg = _COMPACT_CASES[case]()
    full, compact = _compact_and_full(cfg, nm=3 if "electrons" in case else 4)
    # Kinetic electrons: a heat flux 1e-10 of its own terms in the linear phase,
    # and for imex the chain factor eliminated in a different order.
    _assert_same_run(full, compact, tol=1e-10 if "electrons" in case else 1e-11)


def test_compact_modes_step_is_identical_electromagnetic():
    """KBM deck (kinetic electrons, A_parallel, beta 0.015) at 12 x 12 x 8."""
    cfg = load(REPO_ROOT / "benchmarks/cases/kbm_nonlinear_short.toml")
    cfg = replace(
        cfg,
        species=tuple(replace(s, Nl=None, Nm=None) for s in cfg.species),
        grid=replace(cfg.grid, Nx=12, Ny=12, Nz=8, ntheta=8),
        init=replace(cfg.init, init_amp=1e-3),
        time=replace(cfg.time, t_max=0.01, chunk_steps=16),
    )
    _assert_same_run(*_compact_and_full(cfg, nm=3))


@pytest.mark.parametrize("first", [False, True])
def test_compact_modes_restarts_across_the_two_paths(first, tmp_path):
    """A restart file written by one path continues on the other.

    The file holds the full grid in either case. Half a run with the flag
    ``first``, the second half from its file with the flag flipped and, for the
    reference, with the flag kept: same file in, round-off out.
    """
    from gkx.runtime import run_runtime_nonlinear

    deck = _compact_modes_deck(collision_operator="landau", t_max=1.5)
    half = run_runtime_nonlinear(
        replace(deck, time=replace(deck.time, compact_modes=first)),
        Nl=2,
        Nm=4,
        return_state=True,
    )
    path = tmp_path / "half.bin"
    np.asarray(half.state, dtype=np.complex64).tofile(path)
    resumed = replace(deck, init=replace(deck.init, init_file=str(path)))
    same, flipped = (
        _compact_and_full(resumed) if not first else _compact_and_full(resumed)[::-1]
    )
    _assert_same_run(same, flipped)


@pytest.mark.parametrize(
    "change",
    [
        {"grid": {"ky_layout": "full"}},
        {"grid": {"ky_layout": "full"}, "time": {"compressed_real_fft": False}},
        {"grid": {"non_twist": True}},
        {"time": {"nonlinear_dealias": False}},
        {"grid": {"boundary": "periodic"}, "outside": True},
    ],
)
def test_compact_modes_falls_back_to_the_full_grid(change, monkeypatch, tmp_path):
    """Runs the kept block cannot carry exactly take the full grid, flag on.

    Each needs modes or a layout outside the block: the two-sided ky axis (and
    the full-complex bracket on it), the non-twisting tube's kx shift, an
    undealiased bracket, or a periodic start with power outside the block.
    """
    from gkx.runtime import run_runtime_nonlinear
    from gkx.solvers.nonlinear import diagnostics as step_module

    def refuse(cache):
        raise AssertionError("the kept block was built")

    monkeypatch.setattr(step_module, "compact_cache", refuse)
    cfg = _compact_modes_deck(t_max=0.05)
    cfg = replace(
        cfg,
        grid=replace(cfg.grid, **change.get("grid", {})),
        time=replace(cfg.time, **change.get("time", {})),
    )
    if change.get("outside"):  # every stored mode set, the dealiased ones too
        path = tmp_path / "noise.bin"
        np.full((1, 2, 4, 7, 12, 8), 1e-3, np.complex64).tofile(path)
        cfg = replace(cfg, init=replace(cfg.init, init_file=str(path)))
    out = run_runtime_nonlinear(cfg, ky_target=0.2, Nl=2, Nm=4, return_state=True)
    assert np.all(np.isfinite(np.asarray(out.state)))


@pytest.mark.parametrize("ny_full", [16, 13])
def test_kept_block_layout_is_carried_not_inferred(ny_full):
    """A row count equal to the kept 2/3 block is not read as the half layout.

    At ``Ny = 16`` the kept block has 6 rows; a full-ky selection grid of 6
    rows (``ny_full = None``) is full, and an axis of 6 rows that claims
    ``Ny = 16`` is neither layout and is refused rather than guessed. The
    compact bracket takes its layout from ``nx_full`` instead.
    """
    from gkx.core_ky_layout import FULL, kept_rows, ky_layout_of, nyc_from_ny

    rows = kept_rows(ny_full)
    assert rows not in (ny_full, nyc_from_ny(ny_full))
    assert ky_layout_of(rows, None) == FULL
    with pytest.raises(ValueError, match="neither the full axis"):
        ky_layout_of(rows, ny_full)


def _collision_runs(deck, runner, **kwargs):
    """Results with ``none`` at nu, ``none`` at nu = 0 and ``lenard_bernstein`` at nu."""

    def run(operator, scale):
        species = tuple(replace(s, nu=s.nu * scale) for s in deck.species)
        time = replace(deck.time, collision_operator=operator)
        return runner(replace(deck, species=species, time=time), **kwargs)

    return run("none", 1.0), run("none", 0.0), run("lenard_bernstein", 1.0)


@pytest.mark.parametrize(
    "deck",
    [
        pytest.param(lambda: _compact_modes_deck(t_max=0.5), id="cyclone-rk3"),
        pytest.param(
            lambda: _compact_modes_deck(t_max=0.5, collision_split=True), id="split"
        ),
        pytest.param(lambda: _ke_deck(t_max=0.1), id="kinetic-electrons"),
        pytest.param(
            lambda: _ke_deck(method="imex-ars3", fixed_dt=True, dt=0.01, t_max=0.05),
            id="kinetic-electrons-imex",
        ),
    ],
)
def test_collision_operator_none_ignores_species_nu(deck):
    """``none`` with nu > 0 is the nu = 0 run to the last bit; Lenard-Bernstein
    at the same nu is not (it damps the moments, Dougherty 1964)."""
    from gkx.runtime import run_runtime_nonlinear

    cfg = deck()
    assert any(s.nu > 0.0 for s in cfg.species)
    off, zero, lb = _collision_runs(
        cfg, run_runtime_nonlinear, Nl=2, Nm=4, return_state=True
    )
    np.testing.assert_array_equal(np.asarray(off.state), np.asarray(zero.state))
    np.testing.assert_array_equal(
        off.diagnostics.heat_flux_t, zero.diagnostics.heat_flux_t
    )
    assert not np.array_equal(np.asarray(off.state), np.asarray(lb.state))
    # Nothing is built for it: no collision term, no rates.
    off_cfg = replace(cfg, time=replace(cfg.time, collision_operator="none"))
    assert rt.build_runtime_term_config(off_cfg).collisions == 0.0
    params = rt.build_runtime_linear_params(off_cfg, Nm=4)
    assert not np.any(np.asarray(params.nu)) and params._nu_ei is None


def test_collision_operator_none_linear_growth_rate_ignores_nu():
    """Linear Cyclone growth rate: ``none`` at nu_i = 0.05 equals nu = 0 exactly."""
    from gkx.runtime import run_runtime_linear

    cfg = load(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    cfg = replace(
        cfg,
        species=tuple(replace(s, nu=0.05) for s in cfg.species),
        grid=replace(cfg.grid, Nz=16, ntheta=16),
    )
    kw = dict(Nl=2, Nm=4, solver="time", dt=0.05, steps=200, auto_window=False)
    off, zero, lb = _collision_runs(cfg, run_runtime_linear, ky_target=0.3, **kw)
    assert off.gamma == zero.gamma and off.omega == zero.omega
    assert off.gamma != lb.gamma


def test_collision_operator_none_with_electron_ion_is_refused():
    """The e-i model needs the Dougherty term; ``none`` switches it off."""

    cfg = _ke_deck()
    cfg = replace(
        cfg,
        collisions=replace(cfg.collisions, electron_ion=True),
        time=replace(cfg.time, collision_operator="none"),
    )
    with pytest.raises(ValueError, match="electron_ion"):
        cfg._electron_ion_rates()


def test_full_complex_route_projects_a_two_sided_state_onto_the_reality_condition():
    """Without the projection the anti-Hermitian part of a two-sided state, an
    imaginary real-space field, evolves unprojected on the full-complex route."""
    from gkx.operators.nonlinear.projection import _make_nonlinear_state_projector

    grid = build_spectral_grid(GridConfig(Nx=6, Ny=8, Nz=4, ky_layout="full"))
    project = _make_nonlinear_state_projector(
        None,
        ky_vals=np.asarray(grid.ky),
        nx=grid.kx.size,
        compressed_real_fft=False,
        fixed_mode_ky_index=None,
        fixed_mode_kx_index=None,
    )
    rng = np.random.default_rng(3)
    shape = (1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size)
    G = project(jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)))
    flip = np.roll(np.flip(np.asarray(G), axis=(-3, -2)), 1, axis=(-3, -2))
    np.testing.assert_allclose(np.asarray(G), np.conj(flip), atol=1e-6)
    np.testing.assert_allclose(np.asarray(project(G)), np.asarray(G), atol=1e-6)


@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
def test_rk4_pi_stationary_zero_state(dtype):
    """The relative estimate must permit a second step at exact rest."""
    from gkx.solvers.nonlinear.explicit import advance_rk4_pi_state

    if dtype == jnp.complex128 and not jax.config.x64_enabled:
        pytest.skip("requires double precision")

    def advance(g, dt):
        return advance_rk4_pi_state(
            g,
            jnp.zeros_like(g),
            dt,
            rhs_fn=lambda x: (jnp.zeros_like(x), None),
            project_state=lambda x: x,
            state_dtype=g.dtype,
        )

    g = jnp.zeros((4,), dtype=dtype)
    step = jax.jit(advance)
    dt = g.real.dtype.type(0.01)
    for _ in range(2):
        g, used, proposed = step(g, dt)
        np.testing.assert_array_equal(g, 0)
        assert used == dt
        np.testing.assert_allclose(proposed, 1.3 * dt, rtol=1e-6)
        dt = proposed


@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
def test_rk4_pi_preserves_relative_error_when_squared_norms_underflow(dtype):
    """A tiny decaying mode must reject the same oversized step as a unit mode."""
    from gkx.solvers.nonlinear.explicit import advance_rk4_pi_state

    if dtype == jnp.complex128 and not jax.config.x64_enabled:
        pytest.skip("requires double precision")

    @jax.jit
    def step(g):
        return advance_rk4_pi_state(
            g,
            -g,
            g.real.dtype.type(1),
            rhs_fn=lambda x: (-x, None),
            project_state=lambda x: x,
            state_dtype=g.dtype,
        )[1:]

    unit = jnp.ones((4,), dtype=dtype)
    used, proposed = step(unit)
    assert used == 0
    np.testing.assert_allclose(
        step(unit * (1e-26 if dtype == jnp.complex64 else 1e-200)),
        (used, proposed),
        rtol=1e-5,
    )


@pytest.mark.parametrize("dtype", [jnp.complex64, jnp.complex128])
def test_rk4_pi_batched_scale_and_step_derivatives(dtype):
    from gkx.solvers.nonlinear.explicit import advance_rk4_pi_state

    double = dtype == jnp.complex128
    if double and not jax.config.x64_enabled:
        pytest.skip("requires double precision")
    real = jnp.float64 if double else jnp.float32
    amps = jnp.array(
        [0.0, 1.0, 1e-300, 1e-80, 1e300]
        if double
        else [0.0, 1.0, 1e-35, 1e-29, 1e-10, 1e15, 1e35],
        dtype=real,
    )

    def proposal(rate, amp):
        g = jnp.full((4,), amp, dtype=dtype)
        return advance_rk4_pi_state(
            g,
            -rate * g,
            real(1),
            rhs_fn=lambda x: (-rate * x, None),
            project_state=lambda x: x,
            state_dtype=dtype,
        )[2]

    @jax.jit
    @jax.vmap
    def check(amp):
        def at(rate):
            y, dy = jax.jvp(lambda r: proposal(r, amp), (rate,), (real(1),))
            return jnp.stack([y, dy, jax.grad(proposal)(rate, amp)])

        return jax.vmap(at)(jnp.array([0.0, 0.4, 1.0], dtype=real))

    values = np.asarray(check(amps))
    assert np.isfinite(values).all()
    np.testing.assert_allclose(
        values[1:],
        np.broadcast_to(values[1], values[1:].shape),
        rtol=1e-10 if double else 1e-4,
        atol=1e-6,
    )
    np.testing.assert_allclose(values[:, :, 1], values[:, :, 2], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(values[1:, 2, 0], 0.5)
    np.testing.assert_allclose(values[:, 0, 1:], 0.0)
    h = real(1e-5 if double else 1e-3)
    fd = (proposal(real(0.4) + h, real(1)) - proposal(real(0.4) - h, real(1))) / (2 * h)
    assert abs(fd) > 0.1
    np.testing.assert_allclose(values[1, 1, 1], fd, rtol=1e-7 if double else 2e-3)


def test_rk4_pi_zero_projection_rejects_with_finite_derivatives():
    from gkx.solvers.nonlinear.explicit import _PI_REDO, _rk4_normalized_error

    def estimate(x):
        return _rk4_normalized_error(jnp.ones(2), jnp.full((2,), x))

    value, tangent = jax.jvp(estimate, (0.0,), (1.0,))
    assert value > _PI_REDO
    assert tangent == jax.grad(estimate)(0.0) == 0


def test_rk4_pi_nonfinite_and_ordinary_errors():
    from gkx.solvers.nonlinear.explicit import _PI_RTOL, _rk4_normalized_error

    rng = np.random.default_rng(101)
    for dtype in (
        [jnp.complex64, jnp.complex128] if jax.config.x64_enabled else [jnp.complex64]
    ):

        def sample():
            return jnp.asarray(
                rng.normal(size=64) + 1j * rng.normal(size=64), dtype=dtype
            )

        err, state = sample() * 0.01, sample()

        def original(e, s):
            return (
                jnp.sqrt(jnp.sum(jnp.abs(e) ** 2) / jnp.sum(jnp.abs(s) ** 2)) / _PI_RTOL
            )

        actual = jax.jit(_rk4_normalized_error)
        np.testing.assert_array_equal(actual(err, state), jax.jit(original)(err, state))
        for bad in (jnp.nan, jnp.inf):
            assert jnp.isnan(actual(err.at[1].set(bad), state))
            assert jnp.isnan(actual(err, state.at[1].set(bad)))


def test_ensemble_window_matches_weighted_sum_and_ad_matches_fd():
    """Ensemble window equals weighted per-seed mean and matches FD in both AD modes."""
    from gkx.solvers.nonlinear.transport_window import (
        nonlinear_heat_flux_ensemble_window,
    )

    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=12.0, Ly=12.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams(tprim=2.49, fprim=0.8, D_hyper=0.05)
    terms = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)
    dtype = jnp.complex128 if _float64_active() else jnp.complex64
    real_dtype = jnp.float64 if _float64_active() else jnp.float32

    seeds = []
    for k, amp in enumerate((0.04, 0.06, 0.05)):
        g = jnp.zeros((1, 2, 4, grid.ky.size, grid.kx.size, grid.z.size), dtype=dtype)
        g = g.at[0, 0, 0, 1, 1, :].set(amp * np.exp(1j * (0.4 + 0.7 * k)))
        g = g.at[0, 0, 1, 1, 0, :].set(0.3 * amp * np.exp(-1j * (0.2 + 0.5 * k)))
        seeds.append(g)
    weights = jnp.asarray([1.0, 2.0, 3.0], dtype=real_dtype)
    dt, steps = 0.05, 4

    # Single-seed ensemble matches nonlinear_heat_flux_window to roundoff
    single = nonlinear_heat_flux_window(
        seeds[0], grid, geom, params, dt=dt, steps=steps, method="rk4", terms=terms
    )
    ens_single = nonlinear_heat_flux_ensemble_window(
        [seeds[0]], grid, geom, params, dt=dt, steps=steps, method="rk4", terms=terms
    )
    np.testing.assert_allclose(
        np.asarray(ens_single),
        np.asarray(single),
        rtol=1e-13 if _float64_active() else 1e-6,
    )

    # Sequence and stacked array match explicit weighted mean of individual windows
    per_seed = jnp.stack(
        [
            nonlinear_heat_flux_window(
                s, grid, geom, params, dt=dt, steps=steps, method="rk4", terms=terms
            )
            for s in seeds
        ]
    )
    expected = jnp.sum(weights * per_seed) / jnp.sum(weights)
    ens_seq = nonlinear_heat_flux_ensemble_window(
        seeds,
        grid,
        geom,
        params,
        dt=dt,
        steps=steps,
        weights=weights,
        method="rk4",
        terms=terms,
    )
    ens_arr = nonlinear_heat_flux_ensemble_window(
        jnp.stack(seeds, axis=0),
        grid,
        geom,
        params,
        dt=dt,
        steps=steps,
        weights=weights,
        method="rk4",
        terms=terms,
    )
    tol = 1e-13 if _float64_active() else 1e-6
    np.testing.assert_allclose(np.asarray(ens_seq), np.asarray(expected), rtol=tol)
    np.testing.assert_allclose(np.asarray(ens_arr), np.asarray(expected), rtol=tol)

    # Reverse AD and forward JVP match central FD for both drive and geometry
    def objective(vec):
        tprim_val, shat_val = vec[0], vec[1]
        g_local = SAlphaGeometry(q=1.4, s_hat=shat_val, epsilon=0.18)
        p_local = replace(params, tprim=jnp.asarray([tprim_val]))
        return nonlinear_heat_flux_ensemble_window(
            seeds,
            grid,
            g_local,
            p_local,
            dt=dt,
            steps=steps,
            weights=weights,
            method="rk4",
            terms=terms,
        )

    x0 = jnp.asarray([2.49, 0.8], dtype=real_dtype)
    val_rev, grad_rev = jax.value_and_grad(objective)(x0)
    tangents = jnp.eye(2, dtype=real_dtype)
    grad_fwd = jnp.stack(
        [jax.jvp(objective, (x0,), (tangents[i],))[1] for i in range(2)]
    )
    assert bool(jnp.isfinite(val_rev)) and bool(jnp.all(jnp.isfinite(grad_rev)))
    np.testing.assert_allclose(
        np.asarray(grad_fwd),
        np.asarray(grad_rev),
        rtol=1e-12 if _float64_active() else 1e-5,
    )
    if _float64_active():
        eps = 1e-6
        fd = np.array(
            [
                float(
                    (
                        objective(x0 + eps * tangents[i])
                        - objective(x0 - eps * tangents[i])
                    )
                    / (2.0 * eps)
                )
                for i in range(2)
            ]
        )
        np.testing.assert_allclose(np.asarray(grad_rev), fd, rtol=1e-7)

    # Traced weights: valid weights match analytic & FD gradient; invalid fail closed to NaN
    def by_weights(w):
        return nonlinear_heat_flux_ensemble_window(
            seeds,
            grid,
            geom,
            params,
            dt=dt,
            steps=steps,
            weights=w,
            method="rk4",
            terms=terms,
        )

    jit_by_weights = jax.jit(by_weights)
    val_and_grad_w = jax.jit(jax.value_and_grad(by_weights))
    val_w, grad_w = val_and_grad_w(weights)
    expected_grad_w = (per_seed - expected) / jnp.sum(weights)
    np.testing.assert_allclose(
        np.asarray(val_w),
        np.asarray(expected),
        rtol=1e-12 if _float64_active() else 1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(grad_w),
        np.asarray(expected_grad_w),
        rtol=1e-12 if _float64_active() else 1e-5,
        atol=1e-14 if _float64_active() else 1e-7,
    )
    if _float64_active():
        eps_w = 1e-6
        fd_w = np.array(
            [
                float(
                    (
                        jit_by_weights(weights.at[i].add(eps_w))
                        - jit_by_weights(weights.at[i].add(-eps_w))
                    )
                    / (2.0 * eps_w)
                )
                for i in range(len(seeds))
            ]
        )
        np.testing.assert_allclose(np.asarray(grad_w), fd_w, rtol=1e-7, atol=1e-12)

    for bad_w in (
        jnp.asarray([-1.0, 2.0, 1.0], dtype=real_dtype),
        jnp.asarray([0.0, 0.0, 0.0], dtype=real_dtype),
        jnp.asarray([jnp.nan, 1.0, 1.0], dtype=real_dtype),
    ):
        bad_val = jit_by_weights(bad_w)
        bad_v2, bad_g2 = val_and_grad_w(bad_w)
        assert bool(jnp.isnan(bad_val)) and bool(jnp.isnan(bad_v2))
        assert bool(jnp.all(jnp.isnan(bad_g2)))

    # Extreme weight scaling: val(a * w) == val(w) across full range including near-max,
    # and a * grad(a * w) == grad(w) across normal-gradient scales (no sum(w)^2 overflow)
    unit_w = jnp.ones((len(seeds),), dtype=real_dtype)
    v_ref, g_ref = val_and_grad_w(unit_w)
    normal_scales = (
        (1e-200, 1.0, 1e200, 1e300) if _float64_active() else (1e-20, 1.0, 1e20, 1e30)
    )
    near_max = 1e308 if _float64_active() else 2e38
    for alpha in (*normal_scales, near_max):
        w_s = jnp.full((len(seeds),), alpha, dtype=real_dtype)
        v_s, g_s = val_and_grad_w(w_s)
        assert bool(jnp.isfinite(v_s)) and bool(jnp.all(jnp.isfinite(g_s)))
        np.testing.assert_allclose(
            np.asarray(v_s),
            np.asarray(v_ref),
            rtol=1e-12 if _float64_active() else 1e-5,
        )
        if alpha != near_max:
            np.testing.assert_allclose(
                np.asarray(g_s * jnp.asarray(alpha, dtype=real_dtype)),
                np.asarray(g_ref),
                rtol=1e-12 if _float64_active() else 1e-5,
                atol=1e-14 if _float64_active() else 1e-7,
            )
    # Value-only jax.jit near-max check (3 seeds) and eager near-max check
    jit_huge = jit_by_weights(jnp.full((len(seeds),), near_max, dtype=real_dtype))
    np.testing.assert_allclose(
        np.asarray(jit_huge),
        np.asarray(v_ref),
        rtol=1e-12 if _float64_active() else 1e-5,
    )
    eager_huge = nonlinear_heat_flux_ensemble_window(
        seeds,
        grid,
        geom,
        params,
        dt=dt,
        steps=steps,
        weights=jnp.full((len(seeds),), near_max, dtype=real_dtype),
        method="rk4",
        terms=terms,
    )
    np.testing.assert_allclose(
        np.asarray(eager_huge),
        np.asarray(v_ref),
        rtol=1e-12 if _float64_active() else 1e-5,
    )

    # Verify FP32 extreme scales explicitly even when running under x64
    with jax.enable_x64(False):
        grid32 = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=4, Lx=12.0, Ly=12.0))
        geom32 = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
        params32 = LinearParams(tprim=2.49, fprim=0.8, D_hyper=0.05)
        s32 = [
            jnp.zeros(
                (1, 2, 2, grid32.ky.size, grid32.kx.size, grid32.z.size),
                dtype=jnp.complex64,
            )
            .at[0, 0, 0, 1, 1, :]
            .set(a)
            for a in (0.04, 0.06)
        ]
        vg32 = jax.jit(
            jax.value_and_grad(
                lambda w: nonlinear_heat_flux_ensemble_window(
                    s32,
                    grid32,
                    geom32,
                    params32,
                    dt=0.05,
                    steps=2,
                    weights=w,
                    method="rk2",
                    terms=terms,
                )
            )
        )
        v32_ref, g32_ref = vg32(jnp.ones((2,), dtype=jnp.float32))
        for alpha32 in (1e-20, 1.0, 1e20, 1e30, 2e38):
            v32, g32 = vg32(jnp.full((2,), alpha32, dtype=jnp.float32))
            assert bool(jnp.isfinite(v32)) and bool(jnp.all(jnp.isfinite(g32)))
            np.testing.assert_allclose(np.asarray(v32), np.asarray(v32_ref), rtol=1e-5)
            if alpha32 != 2e38:
                np.testing.assert_allclose(
                    np.asarray(g32 * jnp.asarray(alpha32, dtype=jnp.float32)),
                    np.asarray(g32_ref),
                    rtol=1e-5,
                    atol=1e-7,
                )

    # Checkpointed vs uncheckpointed ensemble gradients agree
    grad_unckpt = jax.grad(
        lambda t: nonlinear_heat_flux_ensemble_window(
            seeds,
            grid,
            geom,
            replace(params, tprim=jnp.asarray([t])),
            dt=dt,
            steps=steps,
            weights=weights,
            method="rk4",
            terms=terms,
            checkpoint=False,
        )
    )(x0[0])
    np.testing.assert_allclose(
        np.asarray(grad_unckpt),
        np.asarray(grad_rev[0]),
        rtol=1e-12 if _float64_active() else 1e-5,
    )

    # Two-seed RK2 near-max weight patterns must not overflow via XLA scale cancellation
    two_seeds = seeds[:2]

    def two_seed_fn(w):
        return nonlinear_heat_flux_ensemble_window(
            two_seeds,
            grid,
            geom,
            params,
            dt=dt,
            steps=2,
            weights=w,
            method="rk2",
            terms=terms,
        )

    jit_two = jax.jit(two_seed_fn)
    vg_two = jax.jit(jax.value_and_grad(two_seed_fn))
    near_max_two = 1e308 if _float64_active() else 2e38
    half_max_two = 5e307 if _float64_active() else 1e38
    two_tol = 1e-12 if _float64_active() else 1e-5
    for ref_pair, huge_pair in (
        ([1.0, 1.0], [near_max_two, near_max_two]),
        ([1.0, 0.5], [near_max_two, half_max_two]),
        ([0.0, 1.0], [0.0, near_max_two]),
    ):
        w_huge_pair = jnp.asarray(huge_pair, dtype=real_dtype)
        v_pair_ref, g_pair_ref = vg_two(jnp.asarray(ref_pair, dtype=real_dtype))
        v_pair_jit = jit_two(w_huge_pair)
        v_pair_huge, g_pair_huge = vg_two(w_huge_pair)
        assert float(v_pair_ref) > 1.0e-7
        assert bool(jnp.isfinite(v_pair_jit))
        assert bool(jnp.isfinite(v_pair_huge)) and bool(
            jnp.all(jnp.isfinite(g_pair_huge))
        )
        np.testing.assert_allclose(
            np.asarray(v_pair_jit), np.asarray(v_pair_ref), rtol=two_tol
        )
        np.testing.assert_allclose(
            np.asarray(v_pair_huge), np.asarray(v_pair_ref), rtol=two_tol
        )
    # Normal-scale a * grad(a * w) == grad(w) on the exact same two-seed RK2 graph
    v_two_unit, g_two_unit = vg_two(jnp.asarray([1.0, 1.0], dtype=real_dtype))
    for alpha_two in (1e-200, 1e200) if _float64_active() else (1e-20, 1e20):
        v_t, g_t = vg_two(jnp.asarray([alpha_two, alpha_two], dtype=real_dtype))
        np.testing.assert_allclose(
            np.asarray(v_t), np.asarray(v_two_unit), rtol=two_tol
        )
        np.testing.assert_allclose(
            np.asarray(g_t * jnp.asarray(alpha_two, dtype=real_dtype)),
            np.asarray(g_two_unit),
            rtol=two_tol,
            atol=1e-14 if _float64_active() else 1e-7,
        )

    # Reverse-mode compiled temporary memory stays flat between 2 and 8 seeds
    def temp_bytes(n_seeds: int) -> int:
        batch = jnp.stack([seeds[i % len(seeds)] for i in range(n_seeds)], axis=0)
        fn = jax.jit(
            jax.value_and_grad(
                lambda t: nonlinear_heat_flux_ensemble_window(
                    batch,
                    grid,
                    geom,
                    replace(params, tprim=jnp.asarray([t])),
                    dt=dt,
                    steps=16,
                    method="rk4",
                    terms=terms,
                    checkpoint=True,
                )
            )
        )
        return int(fn.lower(x0[0]).compile().memory_analysis().temp_size_in_bytes)

    mem_2, mem_8 = temp_bytes(2), temp_bytes(8)
    assert mem_8 <= int(1.1 * mem_2)


def test_ensemble_window_validation_errors():
    from gkx.solvers.nonlinear.transport_window import (
        nonlinear_heat_flux_ensemble_window,
    )

    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=4, Lx=12.0, Ly=12.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams()
    s5 = jnp.zeros((2, 2, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64)
    with pytest.raises(ValueError, match="at least one"):
        nonlinear_heat_flux_ensemble_window([], grid, geom, params, dt=0.05, steps=2)
    with pytest.raises(ValueError, match="share one 5D or 6D"):
        nonlinear_heat_flux_ensemble_window(
            [s5, s5[None, ...]], grid, geom, params, dt=0.05, steps=2
        )
    with pytest.raises(ValueError, match="leading seed axis"):
        nonlinear_heat_flux_ensemble_window(s5, grid, geom, params, dt=0.05, steps=2)
    with pytest.raises(ValueError, match="length-2"):
        nonlinear_heat_flux_ensemble_window(
            [s5, s5], grid, geom, params, dt=0.05, steps=2, weights=[1.0]
        )
    with pytest.raises(ValueError, match="non-negative"):
        nonlinear_heat_flux_ensemble_window(
            [s5, s5], grid, geom, params, dt=0.05, steps=2, weights=[-1.0, 2.0]
        )


def test_tangent_growth_matches_finite_difference_and_physical_regimes():
    """Step-renormalized JVP tangent growth matches central FD and tracks damping/drive."""
    from gkx.solvers.nonlinear.transport_window import (
        _make_window_step,
        _prepare_window_setup,
        nonlinear_window_tangent_growth,
    )

    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=12.0, Ly=12.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams(tprim=2.49, fprim=0.8, D_hyper=0.05)
    terms = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)
    dtype = jnp.complex128 if _float64_active() else jnp.complex64

    g0 = jnp.zeros((1, 2, 4, grid.ky.size, grid.kx.size, grid.z.size), dtype=dtype)
    g0 = g0.at[0, 0, 0, 1, 1, :].set(0.05 + 0.02j)
    pert = jnp.zeros_like(g0).at[0, 0, 0, 1, 0, :].set(0.3 - 0.1j)
    dt, steps = 0.05, 5

    res = nonlinear_window_tangent_growth(
        g0,
        grid,
        geom,
        params,
        dt=dt,
        steps=steps,
        perturbation=pert,
        method="rk4",
        terms=terms,
    )
    assert res.steps == steps
    assert res.horizon == pytest.approx(steps * dt)
    assert res.log_amplification_trace.shape == (steps,)
    assert res.log_amplification == pytest.approx(
        float(res.log_amplification_trace[-1])
    )
    assert res.ftle == pytest.approx(res.log_amplification / res.horizon)
    assert float(jnp.linalg.norm(res.final_tangent)) == pytest.approx(1.0, abs=1e-6)

    # Compare against unrenormalized central FD of the exact same discrete map
    cache, _, bound, options = _prepare_window_setup(
        g0.shape,
        grid,
        geom,
        params,
        dt,
        steps,
        None,
        terms,
        "rk4",
        False,
        True,
        "grid",
        None,
        None,
        None,
        "saturated_state",
    )
    _, step_fn = _make_window_step(cache, params, bound, options)
    from gkx.operators.nonlinear.projection import hermitian_projector_for_signature

    proj = hermitian_projector_for_signature(options.projector_signature)
    v0 = proj(pert)
    v0 = v0 / jnp.linalg.norm(v0)

    def rollout(state):
        cur = proj(state)
        for _ in range(steps):
            cur = step_fn(cur)
        return cur

    if _float64_active():
        eps = 1e-6
        fd_tangent = (rollout(g0 + eps * v0) - rollout(g0 - eps * v0)) / (2.0 * eps)
        fd_norm = float(jnp.linalg.norm(fd_tangent))
        np.testing.assert_allclose(np.exp(res.log_amplification), fd_norm, rtol=1e-7)
        np.testing.assert_allclose(
            np.asarray(res.final_tangent),
            np.asarray(fd_tangent / fd_norm),
            rtol=1e-7,
            atol=1e-8,
        )

    # Default seeded perturbation runs cleanly and strong damping gives negative FTLE
    damped = nonlinear_window_tangent_growth(
        g0,
        grid,
        geom,
        LinearParams(tprim=0.0, fprim=0.0, D_hyper=2.0, nu_hyper=1.0),
        dt=0.02,
        steps=6,
        seed=7,
        method="rk2",
        terms=terms,
    )
    assert damped.ftle < 0.0

    # Validation guards
    with pytest.raises(ValueError, match="dt must be positive"):
        nonlinear_window_tangent_growth(g0, grid, geom, params, dt=0.0, steps=2)
    with pytest.raises(ValueError, match="shape"):
        nonlinear_window_tangent_growth(
            g0, grid, geom, params, dt=0.05, steps=2, perturbation=g0[0]
        )
    with pytest.raises(ValueError, match="zero or non-finite"):
        nonlinear_window_tangent_growth(
            g0, grid, geom, params, dt=0.05, steps=2, perturbation=jnp.zeros_like(g0)
        )

    # Non-finite states must propagate NaN, never -inf (which reads as damped)
    for bad in (jnp.nan, jnp.inf):
        bad_state = g0.at[0, 0, 0, 1, 1, 0].set(bad)
        bad_res = nonlinear_window_tangent_growth(
            bad_state,
            grid,
            geom,
            params,
            dt=dt,
            steps=3,
            perturbation=pert,
            method="rk2",
            terms=terms,
        )
        assert np.isnan(bad_res.log_amplification)
        assert np.isnan(bad_res.ftle)
        assert np.all(np.isnan(bad_res.log_amplification_trace))
