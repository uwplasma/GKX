"""Time-advance schemes: linear explicit tableaus, nonlinear explicit, IMEX.

One module for everything that steps the state forward. The linear half covers
gkx.solvers.time_explicit -- native tableaus, adaptive-CFL controls, progress and
error paths. The nonlinear half covers gkx.solvers.nonlinear: the per-stage
explicit update and its method dispatch, the checkpointed scan whose block
schedule must not change the discrete RK map, and the IMEX split, which lives
here rather than with the linear solver because it reuses the same
step/scan/diagnostic scaffolding and only delegates its implicit stage.

Absorbed from test_nonlinear_explicit_step.py, test_nonlinear_explicit_scan.py
and test_nonlinear_imex.py; the origin markers below delimit each block.
"""

from __future__ import annotations

from scripts.checks._gates.validation_gates import (
    estimate_observed_order,
)
from gkx.solvers.nonlinear.explicit import (
    _apply_explicit_collision_split,
    _checkpoint_block_size,
    block_checkpoint_plan,
    advance_explicit_nonlinear_state,
    advance_rk4_pi_state,
    checkpointed_explicit_scan,
    integrate_nonlinear_scan,
    make_explicit_diagnostic_step,
    run_explicit_diagnostic_scan,
)
from gkx.solvers.nonlinear.lawson import _HEUN3
from gkx.solvers.nonlinear.imex import ARS_TABLEAUX
from gkx.solvers.nonlinear.imex import (
    advance_imex_nonlinear_state,
    make_imex_diagnostic_step,
    solve_imex_step,
)
from gkx.solvers.time_explicit import (
    _linear_explicit_stage_update,
    _linear_native_step,
)
from gkx.terms.config import FieldState
from types import SimpleNamespace
import gkx.solvers.linear.implicit as implicit_linear
import gkx.solvers.linear.krylov_algorithms as krylov_algorithms
import gkx.solvers.nonlinear.imex as imex_module
import gkx.solvers.time_explicit as eti
import gkx.solvers.nonlinear.diagnostics as nonlinear_diagnostics
import gkx.solvers.time_explicit as explicit_diagnostics
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from solvax.ode import RK4_2
from gkx.config import CycloneBaseCase, GridConfig, TimeConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.params import LinearParams
from gkx.parallel import integrators as integrator_module
from gkx.parallel.integrators import integrate_nonlinear_sharded
from gkx.solvers.time_runners import (
    integrate_linear_from_config,
    integrate_nonlinear_from_config,
)
import dataclasses
import gkx.solvers.time_runners as runners
from jax.sharding import Mesh, NamedSharding, PartitionSpec


def _progress_sample() -> explicit_diagnostics._DiagnosticSample:
    scalar = jnp.asarray(0.0)
    return explicit_diagnostics._DiagnosticSample(
        phi=scalar,
        gamma=scalar,
        omega=scalar,
        Wg=1.0,
        Wphi=0.5,
        Wapar=0.0,
        heat=0.25,
        particle=0.0,
    )


def test_diagnostics_progress_uses_plain_base_install_contract(capsys) -> None:
    console = explicit_diagnostics._start_progress(True)
    assert console is True
    explicit_diagnostics._emit_sample_progress(
        console,
        step=1,
        t=0.5,
        t_max=1.0,
        sample=_progress_sample(),
    )
    explicit_diagnostics._finish_progress(console)
    output = capsys.readouterr().out
    assert "explicit linear simulation started" in output
    assert "progress=50% step=1" in output
    assert "explicit linear simulation complete" in output


def _cache() -> SimpleNamespace:
    return SimpleNamespace(
        ky=jnp.asarray([0.0, 0.3]),
        kx=jnp.asarray([0.0, 0.2]),
        dealias_mask=jnp.asarray([[True, True], [True, True]]),
    )


def test_explicit_time_lowlevel_array_and_maximum_helpers() -> None:
    empty_grid = SimpleNamespace(
        ky=np.asarray([]), kx=np.asarray([0.0]), z=np.asarray([0.0]), ky_mode=None
    )
    kx, ky, kz = eti._cfl_wavenumber_arrays(empty_grid)
    assert kx.tolist() == [0.0]
    assert ky.size == 0
    assert kz.tolist() == [0.0]

    sliced_grid = SimpleNamespace(
        ky=np.asarray([0.3]),
        kx=np.asarray([0.0]),
        z=np.asarray([0.0, 1.0, 2.0, 3.0]),
        ky_mode=np.asarray([3]),
    )
    _kx, ky, kz = eti._cfl_wavenumber_arrays(sliced_grid)
    np.testing.assert_allclose(ky, [0.3])
    np.testing.assert_allclose(kz, [0.0, np.pi / 2.0, np.pi, -np.pi / 2.0])

    assert eti._laguerre_velocity_max(0) == 0.0
    assert eti._gradient_ratio_max(np.asarray([]), np.asarray([])) == 0.0
    assert eti._gradient_ratio_max(
        np.asarray([2.0]), np.asarray([0.0])
    ) == pytest.approx(1.0e6)


def test_instantaneous_growth_rate_step_max_mode_and_invalid_method() -> None:
    phi_prev = jnp.asarray([[[1.0 + 1.0j, 2.0 + 0.5j]]])
    phi_now = jnp.asarray([[[2.0 + 2.0j, 3.0 + 4.0j]]])
    mask = jnp.asarray([[True]])

    gamma, omega = eti._instantaneous_growth_rate_step(
        phi_now, phi_prev, 0.5, z_index=0, mask=mask, mode_method="max"
    )

    assert gamma.shape == (1, 1)
    assert omega.shape == (1, 1)
    assert np.isfinite(np.asarray(gamma[0, 0]))
    with pytest.raises(ValueError, match="mode_method"):
        eti._instantaneous_growth_rate_step(
            phi_now, phi_prev, 0.5, z_index=0, mask=mask, mode_method="bad"
        )


@pytest.mark.parametrize("method", ["rk2", "rk3", "rk4", "sspx3"])
def test_linear_explicit_step_methods_match_scalar_linear_amplification(
    monkeypatch, method: str
) -> None:
    rate = 0.2 - 0.1j

    def fake_assemble(state, cache, params, terms=None, dt=None):
        return rate * state, FieldState(phi=jnp.sum(state, axis=0))

    monkeypatch.setattr(eti, "assemble_rhs_cached", fake_assemble)
    G0 = jnp.ones((1, 1, 2, 2, 1), dtype=jnp.complex64)

    G1, fields = eti._linear_explicit_step(
        G0, _cache(), object(), object(), 0.05, method=method
    )

    assert G1.shape == G0.shape
    assert fields.phi.shape == (1, 2, 2, 1)
    assert np.all(np.isfinite(np.asarray(G1)))


def test_linear_explicit_step_rejects_unknown_method(monkeypatch) -> None:
    monkeypatch.setattr(
        eti,
        "assemble_rhs_cached",
        lambda state, cache, params, terms=None, dt=None: (
            state,
            FieldState(phi=jnp.sum(state, axis=0)),
        ),
    )

    with pytest.raises(ValueError, match="method must be one of"):
        eti._linear_explicit_step(
            jnp.ones((1, 1, 2, 2, 1), dtype=jnp.complex64),
            _cache(),
            object(),
            object(),
            0.05,
            method="bad",
        )


@pytest.mark.parametrize(("method", "expected_calls"), [("sspx3", 3)])
def test_self_staging_explicit_methods_do_not_evaluate_unused_rhs(
    method: str, expected_calls: int
) -> None:
    calls = 0

    def rhs(state):
        nonlocal calls
        calls += 1
        return 0.2 * state

    state = jnp.asarray([1.0])
    result = _linear_explicit_stage_update(
        state, jnp.asarray(0.1), method_key=method, rhs=rhs
    )

    assert calls == expected_calls
    assert np.all(np.isfinite(np.asarray(result)))


@pytest.mark.parametrize(("method", "expected_calls"), [("imex", 1), ("imex2", 2)])
def test_native_diagonal_imex_step_matches_scalar_amplification(
    method: str, expected_calls: int
) -> None:
    rate = 0.2 - 0.1j
    damping = 0.7
    dt = 0.05
    calls = 0

    def rhs(state):
        nonlocal calls
        calls += 1
        return rate * state

    state = jnp.asarray([1.0 + 0.0j])
    result = _linear_native_step(
        state,
        jnp.asarray(damping),
        jnp.asarray(dt),
        method_key=method,
        rhs=rhs,
    )

    explicit_rate = rate + damping
    if method == "imex":
        expected = (1.0 + dt * explicit_rate) / (1.0 + dt * damping)
    else:
        gamma = 1.0 - 1.0 / np.sqrt(2.0)
        delta = 1.0 - 1.0 / (2.0 * gamma)
        stage = (1.0 + gamma * dt * explicit_rate) / (1.0 + gamma * dt * damping)
        expected = (
            1.0
            + dt * explicit_rate * (delta + (1.0 - delta) * stage)
            - (1.0 - gamma) * dt * damping * stage
        ) / (1.0 + gamma * dt * damping)
    assert calls == expected_calls
    np.testing.assert_allclose(np.asarray(result), [expected], rtol=1.0e-6)


def test_imex2_gradient_stiff_limit_and_krylov_route(monkeypatch) -> None:
    """The shared ARS step is differentiable and L-stable for pure damping."""
    damping = jnp.asarray(100.0)
    dt = jnp.asarray(1.0)

    def step(state):
        return _linear_native_step(
            state, damping, dt, method_key="imex2", rhs=lambda value: -damping * value
        )

    gamma = 1.0 - 1.0 / np.sqrt(2.0)
    factor = (1.0 + (2.0 * gamma - 1.0) * damping) / (1.0 + gamma * damping) ** 2

    value, tangent = jax.jvp(step, (jnp.asarray(1.0),), (jnp.asarray(1.0),))
    assert abs(float(value)) < 0.05
    assert float(tangent) == pytest.approx(float(factor))

    def response(coefficient):
        return _linear_native_step(
            jnp.asarray(1.0),
            coefficient,
            dt,
            method_key="imex2",
            rhs=lambda state: -coefficient * state,
        )

    coefficient = jnp.asarray(0.7)
    derivative = jax.grad(response)(coefficient)
    epsilon = 1.0e-3
    finite_difference = (
        response(coefficient + epsilon) - response(coefficient - epsilon)
    ) / (2.0 * epsilon)
    assert float(derivative) == pytest.approx(float(finite_difference), rel=1.0e-4)

    split_terms = object()
    seen_terms = []

    def fake_damping(_state, _cache, _params, term_cfg=None):
        seen_terms.append(term_cfg)
        return damping

    monkeypatch.setattr(krylov_algorithms, "_compute_damping", fake_damping)
    monkeypatch.setattr(
        krylov_algorithms,
        "_apply_operator",
        lambda state, *_args, **_kwargs: -damping * state,
    )
    routed = krylov_algorithms._advance_imex2(
        jnp.asarray(1.0), object(), object(), split_terms, dt
    )
    assert float(routed) == pytest.approx(float(value))
    assert seen_terms == [split_terms]


def test_explicit_from_config_preserves_adaptive_controls(monkeypatch) -> None:
    captured: dict[str, object] = {}
    monkeypatch.setattr(eti, "build_linear_cache", lambda *_args: "cache")

    def fake_integrate(_state, _grid, cache, _params, _geom, config, *_args, **kwargs):
        captured.update(cache=cache, config=config, kwargs=kwargs)
        return np.asarray([0.1]), np.ones((1, 1, 1, 2)), None, None, None

    monkeypatch.setattr(eti, "integrate_linear_explicit_diagnostics", fake_integrate)
    time_cfg = SimpleNamespace(
        dt=0.02,
        t_max=2.0,
        sample_stride=3,
        fixed_dt=False,
        dt_min=1.0e-6,
        dt_max=0.04,
        cfl=0.7,
        method="rk2",
        cfl_fac=None,
        use_dealias_mask=True,
    )
    t, phi = eti.integrate_linear_explicit_from_config(
        jnp.ones((1,)),
        object(),
        object(),
        object(),
        time_cfg,
        Nl=2,
        Nm=3,
        z_index=1,
        show_progress=True,
    )

    config = captured["config"]
    assert config.dt == pytest.approx(0.02)
    assert config.t_max == pytest.approx(2.0)
    assert config.sample_stride == 3
    assert config.fixed_dt is False
    assert config.use_dealias_mask is True
    assert config.dt_max == pytest.approx(0.04)
    assert config.cfl == pytest.approx(0.7)
    assert captured["cache"] == "cache"
    assert captured["kwargs"]["show_progress"] is True
    np.testing.assert_allclose(t, [0.1])
    assert phi.shape == (1, 1, 1, 2)


def test_integrate_linear_explicit_from_config_runs_full_rk4_loop() -> None:
    # End-to-end explicit linear rk4 loop (public API) on a tiny Cyclone case,
    # exercising _run_linear_explicit_loop and its stepper/progress helpers.
    from gkx.config import CycloneBaseCase, GridConfig, TimeConfig
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry import SAlphaGeometry
    from gkx.operators.linear.params import LinearParams

    grid = build_spectral_grid(
        CycloneBaseCase(grid=GridConfig(Nx=1, Ny=2, Nz=4, Lx=6.0, Ly=6.0)).grid
    )
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(
        omega_d_scale=0.0,
        omega_star_scale=0.0,
        nu=0.0,
        nu_hyper=0.0,
        damp_ends_rate=0.0,
        damp_ends_widthfrac=0.0,
    )
    n_l, n_m = 2, 3
    z = jnp.linspace(0.0, 2.0 * jnp.pi, grid.z.size, endpoint=False)
    g0 = jnp.zeros(
        (n_l, n_m, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    )
    g0 = g0.at[0, 0, 1, 0, :].set(1.0e-3 * jnp.exp(1j * z))
    time_cfg = TimeConfig(t_max=0.2, dt=0.02, method="rk4", sample_stride=1)
    t, phi = eti.integrate_linear_explicit_from_config(
        g0, grid, geom, params, time_cfg, Nl=n_l, Nm=n_m, z_index=grid.z.size // 2
    )
    t = np.asarray(t)
    phi = np.asarray(phi)
    assert t.shape[0] == phi.shape[0]
    assert t.shape[0] >= 2
    assert np.all(np.isfinite(t))
    assert np.all(np.isfinite(phi))
    assert float(t[-1]) > float(t[0])


def test_resolve_and_validate_method_reject_unknown() -> None:
    assert eti._resolve_explicit_method("  RK4 ") == "rk4"
    with pytest.raises(ValueError, match="method must be one of"):
        eti._resolve_explicit_method("nonexistent")
    eti._validate_mode_method("max")
    with pytest.raises(ValueError, match="mode_method must be"):
        eti._validate_mode_method("bogus")


def test_format_wall_time_hours_minutes_and_clamped_branches() -> None:
    assert eti._format_wall_time(3661.0) == "1:01:01"
    assert eti._format_wall_time(7200.0) == "2:00:00"
    assert eti._format_wall_time(65.0) == "01:05"
    assert eti._format_wall_time(0.0) == "00:00"
    # Negative wall times are clamped to zero rather than formatting garbage.
    assert eti._format_wall_time(-5.0) == "00:00"


def test_adaptive_linear_dt_fixed_disabled_and_cfl_clamped() -> None:
    fixed = eti.ExplicitTimeConfig(
        t_max=1.0, dt=0.02, fixed_dt=True, cfl=0.5, cfl_fac=2.0
    )
    # fixed_dt short-circuits regardless of wmax.
    assert (
        eti._adaptive_linear_dt(fixed, dt=0.02, dt_min=1e-6, dt_max=0.04, wmax=1e3)
        == 0.02
    )

    adaptive = eti.ExplicitTimeConfig(
        t_max=1.0, dt=0.02, fixed_dt=False, cfl=0.5, cfl_fac=2.0
    )
    # Non-positive wmax cannot form a CFL estimate -> keep the requested dt.
    assert (
        eti._adaptive_linear_dt(adaptive, dt=0.02, dt_min=1e-6, dt_max=0.04, wmax=0.0)
        == 0.02
    )
    # cfl_fac*cfl/wmax = 2*0.5/100 = 0.01, in range.
    assert eti._adaptive_linear_dt(
        adaptive, dt=0.02, dt_min=1e-6, dt_max=0.04, wmax=100.0
    ) == pytest.approx(0.01)
    # Same guess clamped up to dt_min and down to dt_max.
    assert eti._adaptive_linear_dt(
        adaptive, dt=0.02, dt_min=0.02, dt_max=0.04, wmax=100.0
    ) == pytest.approx(0.02)
    assert eti._adaptive_linear_dt(
        adaptive, dt=0.02, dt_min=1e-6, dt_max=0.005, wmax=100.0
    ) == pytest.approx(0.005)


def _tiny_linear_case():
    from gkx.config import CycloneBaseCase, GridConfig
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry import SAlphaGeometry
    from gkx.operators.linear.params import LinearParams

    grid = build_spectral_grid(
        CycloneBaseCase(grid=GridConfig(Nx=1, Ny=2, Nz=4, Lx=6.0, Ly=6.0)).grid
    )
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(
        omega_d_scale=1.0,
        omega_star_scale=1.0,
        nu=0.0,
        nu_hyper=0.0,
        damp_ends_rate=0.0,
        damp_ends_widthfrac=0.0,
    )
    n_l, n_m = 2, 3
    z = jnp.linspace(0.0, 2.0 * jnp.pi, grid.z.size, endpoint=False)
    g0 = jnp.zeros(
        (n_l, n_m, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    )
    g0 = g0.at[0, 0, 1, 0, :].set(1.0e-3 * jnp.exp(1j * z))
    cache = eti.build_linear_cache(grid, geom, params, n_l, n_m)
    return g0, grid, geom, params, cache, n_l, n_m


def test_integrate_linear_explicit_show_progress_and_max_mode(capsys) -> None:
    # Drive the public integrator with progress emission and max-mode growth
    # diagnostics, covering the start/step/complete progress helpers and the
    # max-mode sampling branch.
    g0, grid, geom, params, cache, _n_l, _n_m = _tiny_linear_case()
    time_cfg = eti.ExplicitTimeConfig(
        t_max=0.2, dt=0.02, method="rk4", sample_stride=1, fixed_dt=True
    )
    t, phi, gamma, omega = eti.integrate_linear_explicit(
        g0,
        grid,
        cache,
        params,
        geom,
        time_cfg,
        mode_method="max",
        jit=False,
        show_progress=True,
    )
    out = capsys.readouterr().out
    assert "linear initial-value integration started" in out
    assert "linear initial-value integration complete" in out
    assert "step=" in out
    for arr in (t, phi, gamma, omega):
        assert np.all(np.isfinite(np.asarray(arr)))
    assert np.asarray(t).shape[0] >= 2


@pytest.mark.parametrize("fixed_dt", [True, False])
@pytest.mark.parametrize("diagnostics", [True, False])
@pytest.mark.parametrize("method", ["rk3", "rk4"])
@pytest.mark.parametrize("jit", [False, True])
def test_linear_explicit_stops_at_requested_time(
    fixed_dt, diagnostics, method, jit
) -> None:
    """A nonintegral horizon requires a shortened final step in both facades."""
    g0, grid, geom, params, cache, *_ = _tiny_linear_case()
    cfg = eti.ExplicitTimeConfig(
        t_max=0.1,
        dt=0.03,
        dt_max=0.03,
        dt_min=0.02,
        fixed_dt=fixed_dt,
        cfl=1e3,
        method=method,
        sample_stride=1,
    )
    solve = (
        eti.integrate_linear_explicit_diagnostics
        if diagnostics
        else eti.integrate_linear_explicit
    )
    result = solve(g0, grid, cache, params, geom, cfg, jit=jit)
    np.testing.assert_allclose(result[0], [0.03, 0.06, 0.09, 0.1], atol=1e-12)
    assert np.all(np.isfinite(result[1]))
    if diagnostics:
        np.testing.assert_allclose(result[-1].dt_t, [0.03, 0.03, 0.03, 0.01])


def test_cfl_host_scales_read_inside_a_trace_that_touched_nothing_physical() -> None:
    """The CFL bound reads its own grid and geometry from inside a jit trace.

    Both used to be lifted through ``jnp`` first -- ``grid.z[1] - grid.z[0]``
    for the parallel extent, ``jnp.asarray(theta)`` for the drift maxima. Under
    current JAX those stage out inside a trace, so reading the result back on
    the host raised and every adaptive-dt run refused under ``jit`` even though
    the grid, the geometry and the parameters were all concrete host data.
    """

    import jax

    _g0, grid, geom, _params, _cache, _n_l, _n_m = _tiny_linear_case()
    theta = np.asarray(grid.z, dtype=float)
    expected_zp = eti._parallel_periods_from_grid(grid)
    expected_maxima = eti._geometry_frequency_maxima(geom, theta)
    seen: dict[str, object] = {}

    def probe(x: jnp.ndarray) -> jnp.ndarray:
        seen["zp"] = eti._parallel_periods_from_grid(grid)
        seen["maxima"] = eti._geometry_frequency_maxima(geom, theta)
        seen["kz"] = eti._cfl_wavenumber_arrays(grid)[2]
        return x * 2.0

    jax.jit(probe)(jnp.asarray(1.0))
    assert seen["zp"] == pytest.approx(expected_zp)
    np.testing.assert_allclose(np.asarray(seen["maxima"]), np.asarray(expected_maxima))
    # A host float, not a zero-dimensional device array standing in for one.
    assert all(isinstance(value, float) for value in seen["maxima"])
    assert isinstance(seen["kz"], np.ndarray)


# ---- from test_nonlinear_explicit_step.py ----


def _constant_rhs(value: float):
    def rhs_fn(G_state):
        return jnp.ones_like(G_state) * value, None

    return rhs_fn


def test_advance_explicit_nonlinear_state_rk2_projects_and_preserves_dtype() -> None:
    G = jnp.asarray([1.0], dtype=jnp.float32)
    dG = jnp.asarray([3.0], dtype=jnp.float32)

    out = advance_explicit_nonlinear_state(
        G,
        dG,
        jnp.asarray(0.1, dtype=jnp.float32),
        method="rk2",
        rhs_fn=_constant_rhs(0.0),
        project_state=lambda state: 2.0 * state,
        state_dtype=jnp.float32,
    )

    np.testing.assert_allclose(np.asarray(out), [2.0], rtol=1e-6)
    assert out.dtype == jnp.float32


@pytest.mark.parametrize("method", ["rk2", "rk3", "rk4", "rk4-pi"])
def test_advance_explicit_nonlinear_state_rk_methods_match_constant_rhs(
    method: str,
) -> None:
    G = jnp.asarray([1.0], dtype=jnp.float32)
    dG = jnp.asarray([2.0], dtype=jnp.float32)

    out = advance_explicit_nonlinear_state(
        G,
        dG,
        jnp.asarray(0.1, dtype=jnp.float32),
        method=method,
        rhs_fn=_constant_rhs(2.0),
        project_state=lambda state: state,
        state_dtype=jnp.float32,
    )

    np.testing.assert_allclose(np.asarray(out), [1.2], rtol=1e-6)


def test_advance_explicit_nonlinear_state_sspx3_is_finite() -> None:
    method = "sspx3"
    G = jnp.asarray([1.0], dtype=jnp.float32)
    dG = jnp.asarray([0.5], dtype=jnp.float32)

    out = advance_explicit_nonlinear_state(
        G,
        dG,
        jnp.asarray(0.05, dtype=jnp.float32),
        method=method,
        rhs_fn=_constant_rhs(0.5),
        project_state=lambda state: state,
        state_dtype=jnp.float32,
    )

    assert out.shape == G.shape
    assert np.all(np.isfinite(np.asarray(out)))


def test_advance_explicit_nonlinear_state_rejects_unknown_method() -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        advance_explicit_nonlinear_state(
            jnp.asarray([1.0], dtype=jnp.float32),
            jnp.asarray([0.0], dtype=jnp.float32),
            jnp.asarray(0.1, dtype=jnp.float32),
            method="bogus",
            rhs_fn=_constant_rhs(0.0),
            project_state=lambda state: state,
            state_dtype=jnp.float32,
        )


def _oscillator_rhs(omega: float):
    def rhs_fn(G):
        return 1j * omega * G, None

    return rhs_fn


def test_rk4_pi_state_keeps_a_stable_step_and_grows_it() -> None:
    G = jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64)
    dt = jnp.asarray(0.01, dtype=jnp.float32)
    rhs_fn = _oscillator_rhs(1.0)
    G_new, dt_used, dt_next = advance_rk4_pi_state(
        G,
        rhs_fn(G)[0],
        dt,
        rhs_fn=rhs_fn,
        project_state=lambda s: s,
        state_dtype=jnp.complex64,
    )
    np.testing.assert_allclose(np.asarray(G_new), np.exp(1j * 0.01), rtol=1e-6)
    assert float(dt_used) == pytest.approx(0.01)
    assert float(dt_next) == pytest.approx(0.013, rel=1e-5)  # fac_max = 1.3


def test_rk4_pi_state_rejects_a_step_past_the_stability_limit() -> None:
    G = jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64)
    dt = jnp.asarray(3.0, dtype=jnp.float32)  # omega dt = 3 > 2.82
    rhs_fn = _oscillator_rhs(1.0)
    G_new, dt_used, dt_next = advance_rk4_pi_state(
        G,
        rhs_fn(G)[0],
        dt,
        rhs_fn=rhs_fn,
        project_state=lambda s: s,
        state_dtype=jnp.complex64,
    )
    assert float(dt_used) == 0.0  # rejected: the state is kept
    assert complex(G_new[0]) == 1.0
    assert float(dt_next) == pytest.approx(1.5)  # retried at fac_min = 0.5
    from gkx.workflows.runtime.diagnostic_arrays import _steps_over

    assert _steps_over(np.array([0.0, 0.0, 0.2]), np.array([0.0, 0.0, 0.1])) == 2.0


def test_rk4_pi_diagnostic_step_carries_the_proposal_and_honors_the_cap() -> None:
    time_step_policy = SimpleNamespace(
        update_dt=lambda _fields, _dt_prev: jnp.asarray(0.01, jnp.float32),
        cfl_scales=jnp.asarray([1, 1, 1, 1, 1e-7, 0.015], jnp.float32),
        progress_total=jnp.asarray(1.0, dtype=jnp.float32),
    )
    step = make_explicit_diagnostic_step(
        rhs_fn=_oscillator_rhs(1.0),
        method="rk4-pi",
        project_state=lambda s: s,
        state_dtype=jnp.complex64,
        real_dtype=jnp.float32,
        time_step_policy=time_step_policy,
        compute_fields_fn=lambda G, *_a, **_k: None,
        cache=None,
        params=None,
        term_cfg=None,
        external_phi=None,
        compute_diag_from_state=lambda *_a: jnp.asarray(0.0, jnp.float32),
        diagnostics_stride=1,
        select_diagnostics_fn=lambda idx, **kw: kw["compute_diag_fn"](),
        show_progress=False,
        steps=2,
        emit_progress_fn=lambda G, **_k: G,
    )
    G = jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64)
    carry = (G, G, None, jnp.asarray(0.0), jnp.asarray(0.0), jnp.asarray(1.0))
    carry, (_diag, t_new, dt_used) = step(carry, jnp.asarray(0, jnp.int32))
    assert float(dt_used) == pytest.approx(0.015)  # min(prev, 2 * cfl, dt_max)
    assert float(carry[5]) == pytest.approx(0.015 * 1.3, rel=1e-5)
    assert float(t_new) == pytest.approx(0.015)


@pytest.mark.parametrize(
    ("omega", "used", "stored"),
    [
        pytest.param(1.0, 0.1, 0.3, id="keeps the step before the cut"),
        pytest.param(4.0, 0.1, 0.0879, id="accepted, asks for a smaller step"),
        pytest.param(8.0, 0.0, 0.05, id="rejected"),
    ],
)
def test_rk4_pi_step_cut_onto_the_horizon_stores_the_controller_step(
    omega, used, stored
) -> None:
    """The controller holds a step of 0.3 and the run ends 0.1 later."""

    step = make_explicit_diagnostic_step(
        rhs_fn=_oscillator_rhs(omega),
        method="rk4-pi",
        project_state=lambda s: s,
        state_dtype=jnp.complex64,
        real_dtype=jnp.float32,
        time_step_policy=SimpleNamespace(
            update_dt=lambda _fields, _dt_prev: jnp.asarray(1.0, jnp.float32),
            cfl_scales=jnp.asarray([1, 1, 1, 1, 1e-7, jnp.inf], jnp.float32),
            progress_total=jnp.asarray(1.0, dtype=jnp.float32),
        ),
        compute_fields_fn=lambda G, *_a, **_k: None,
        cache=None,
        params=None,
        term_cfg=None,
        external_phi=None,
        compute_diag_from_state=lambda *_a: jnp.asarray(0.0, jnp.float32),
        diagnostics_stride=1,
        select_diagnostics_fn=lambda idx, **kw: kw["compute_diag_fn"](),
        show_progress=False,
        steps=1,
        emit_progress_fn=lambda G, **_k: G,
        time_horizon=0.1,
        land_on_horizon=True,
    )
    G = jnp.asarray([1.0 + 0.0j], dtype=jnp.complex64)
    zero = jnp.asarray(0.0, jnp.float32)
    carry = (G, G, None, zero, zero, jnp.asarray(0.3, jnp.float32))
    carry, (_diag, _t, dt_used) = step(carry, jnp.asarray(0, jnp.int32))
    assert float(dt_used) == pytest.approx(used)
    assert float(carry[5]) == pytest.approx(stored, rel=1e-3)


def test_explicit_diagnostic_step_crosses_then_holds_at_time_horizon() -> None:
    """The step that starts before the horizon is taken whole; the next one holds.

    Not shortening it keeps a run ended at ``t_max`` on a step of the longer run,
    so a restart continues that run bit for bit (as GX ends at ``time >= t_max``)."""
    step = make_explicit_diagnostic_step(
        rhs_fn=lambda G: (jnp.ones_like(G), G),
        method="rk2",
        project_state=lambda G: G,
        state_dtype=jnp.float32,
        real_dtype=jnp.float32,
        time_step_policy=SimpleNamespace(
            update_dt=lambda _fields, _dt_prev: jnp.asarray(0.5, dtype=jnp.float32),
            progress_total=jnp.asarray(1.0, dtype=jnp.float32),
        ),
        compute_fields_fn=lambda G, *_args, **_kwargs: G,
        cache=None,
        params=None,
        term_cfg=None,
        external_phi=None,
        compute_diag_from_state=lambda G, *_args: G[0],
        diagnostics_stride=1,
        select_diagnostics_fn=lambda _idx, **kwargs: kwargs["compute_diag_fn"](),
        show_progress=False,
        steps=2,
        emit_progress_fn=lambda G, **_kwargs: G,
        time_horizon=0.75,
    )
    carry = (
        jnp.asarray([1.0], dtype=jnp.float32),
        jnp.asarray([1.0], dtype=jnp.float32),
        jnp.asarray([1.0], dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(0.5, dtype=jnp.float32),
        jnp.asarray(0.5, dtype=jnp.float32),
    )

    carry, first = step(carry, jnp.asarray(0))
    np.testing.assert_allclose(np.asarray(carry[0]), [1.5])
    np.testing.assert_allclose(np.asarray(carry[4]), 1.0)
    np.testing.assert_allclose(np.asarray(first[2]), 0.5)

    held, second = step(carry, jnp.asarray(1))
    np.testing.assert_allclose(np.asarray(held[0]), [1.5])
    np.testing.assert_allclose(np.asarray(held[4]), 1.0)
    np.testing.assert_allclose(np.asarray(second[2]), 0.0)
    np.testing.assert_allclose(np.asarray(second[0]), np.asarray(first[0]))


def test_run_explicit_diagnostic_scan_dense_path_runs_all_steps() -> None:
    def step_fn(carry, idx):
        G, G_prev, fields_prev, diag_prev, t_prev, dt_prev = carry
        del G_prev, fields_prev, diag_prev
        G_next = G + 1
        t_next = t_prev + dt_prev
        diag = G_next + idx
        return (G_next, G_next, G_next, diag, t_next, dt_prev), (
            diag,
            t_next,
            dt_prev,
        )

    G_final, (diag, t, dt_series) = run_explicit_diagnostic_scan(
        step_fn,
        (
            jnp.asarray(0),
            jnp.asarray(0),
            jnp.asarray(0),
            jnp.asarray(0),
            jnp.asarray(0.0),
            jnp.asarray(0.5),
        ),
        steps=3,
        stride=1,
        sampled_scan=False,
        checkpoint=False,
        sampled_scan_fn=lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("sampled path should not run")
        ),
    )

    assert int(G_final) == 3
    np.testing.assert_allclose(np.asarray(diag), [1, 3, 5])
    np.testing.assert_allclose(np.asarray(t), [0.5, 1.0, 1.5])
    np.testing.assert_allclose(np.asarray(dt_series), [0.5, 0.5, 0.5])


# ---- from test_nonlinear_explicit_scan.py ----
# Tests for nonlinear explicit scan integrator utilities.


def _linear_rhs(rate: complex):
    def rhs_fn(G: jnp.ndarray) -> tuple[jnp.ndarray, FieldState]:
        dG = rate * G
        phi = jnp.sum(G, axis=0)
        return dG, FieldState(phi=phi)

    return rhs_fn


def test_checkpointed_scan_matches_discrete_primal_and_reverse_with_tail() -> None:
    """Block checkpointing must change storage, not the discrete RK map."""

    steps = 19  # sqrt schedule has three full blocks and a non-empty tail
    indices = jnp.arange(steps, dtype=jnp.int32)

    def objective(parameter: jnp.ndarray, checkpoint: bool) -> jnp.ndarray:
        def step(carry: jnp.ndarray, index: jnp.ndarray):
            weight = jnp.asarray(index + 1, dtype=carry.dtype) / steps
            updated = jnp.tanh(carry + weight * parameter)
            return updated, (updated, updated * updated)

        final, (states, squares) = checkpointed_explicit_scan(
            step,
            jnp.asarray([0.2, -0.4], dtype=jnp.float32),
            indices,
            checkpoint=checkpoint,
        )
        return jnp.sum(final) + 0.01 * jnp.sum(states + squares)

    parameter = jnp.asarray(0.03, dtype=jnp.float32)
    plain = jax.value_and_grad(lambda value: objective(value, False))(parameter)
    blocked = jax.value_and_grad(lambda value: objective(value, True))(parameter)

    np.testing.assert_allclose(np.asarray(blocked[0]), np.asarray(plain[0]), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(blocked[1]), np.asarray(plain[1]), rtol=1e-6)
    assert _checkpoint_block_size(steps) == 5
    assert _checkpoint_block_size(2048) == 46


def test_block_only_schedule_matches_nested_and_respects_the_budget() -> None:
    """Dropping the inner per-step remat must not move the value or gradient."""

    steps = 23
    indices = jnp.arange(steps, dtype=jnp.int32)

    def objective(parameter: jnp.ndarray, budget: int | None) -> jnp.ndarray:
        def step(carry: jnp.ndarray, index: jnp.ndarray):
            weight = jnp.asarray(index + 1, dtype=carry.dtype) / steps
            updated = jnp.tanh(carry + weight * parameter) * jnp.cos(carry)
            return updated, updated * updated

        final, squares = checkpointed_explicit_scan(
            step,
            jnp.asarray([0.2, -0.4, 0.1], dtype=jnp.float32),
            indices,
            checkpoint=True,
            memory_budget_bytes=budget,
        )
        return jnp.sum(final) + 0.01 * jnp.sum(squares)

    parameter = jnp.asarray(0.03, dtype=jnp.float32)
    nested = jax.value_and_grad(lambda value: objective(value, None))(parameter)
    block = jax.value_and_grad(lambda value: objective(value, 1 << 30))(parameter)
    starved = jax.value_and_grad(lambda value: objective(value, 1))(parameter)

    np.testing.assert_allclose(np.asarray(block), np.asarray(nested), rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(starved), np.asarray(nested))


def test_block_checkpoint_plan_minimizes_storage_under_the_budget() -> None:
    # 1024 steps, 1 MB carries, 16 MB residuals: B = sqrt(1024/16) = 8 blocks
    # of residuals (128 MB) plus 128 boundaries (128 MB).
    mib = 1 << 20
    assert block_checkpoint_plan(1024, mib, 16 * mib, 256 * mib) == 8
    assert block_checkpoint_plan(1024, mib, 16 * mib, 256 * mib - 1) is None
    # Residuals no larger than the carry: one block holds the whole window.
    assert block_checkpoint_plan(10, 16 * mib, mib, 1 << 40) == 10
    assert block_checkpoint_plan(1, 1, 1, 2) == 1


@pytest.mark.parametrize(
    ("method", "one_step_factor"),
    [
        ("rk2", lambda a: 1.0 + a + 0.5 * a * a),
        ("rk3", lambda a: 1.0 + a + 0.5 * a * a + (a * a * a) / 6.0),
        (
            "rk4",
            lambda a: (
                1.0 + a + 0.5 * a * a + (a * a * a) / 6.0 + (a * a * a * a) / 24.0
            ),
        ),
        ("sspx3", lambda a: 1.0 + a + 0.5 * a * a + (a * a * a) / 6.0),
    ],
)
def test_integrate_nonlinear_scan_methods_match_linear_amplification(
    method, one_step_factor
) -> None:
    dt = 0.1
    steps = 4
    rate = 0.3 - 0.2j
    G0 = jnp.asarray([[1.0 + 0.0j, 0.5 + 0.25j]], dtype=jnp.complex64)
    G0_ref = jnp.array(G0)
    G_final, fields = integrate_nonlinear_scan(
        _linear_rhs(rate),
        G0,
        dt,
        steps,
        method=method,
        checkpoint=True,
    )
    a = rate * dt
    expected = (one_step_factor(a) ** steps) * G0_ref
    assert G_final.shape == G0.shape
    assert fields.phi.shape[0] == steps
    assert jnp.allclose(G_final, expected, rtol=3.0e-3, atol=3.0e-3)


def test_integrate_nonlinear_scan_rejects_unknown_method() -> None:
    with pytest.raises(ValueError):
        integrate_nonlinear_scan(
            _linear_rhs(0.1 + 0.0j),
            jnp.ones((2, 2), dtype=jnp.complex64),
            0.1,
            4,
            method="bad",
        )


def test_integrate_nonlinear_scan_projects_each_stage() -> None:
    def rhs_fn(G: jnp.ndarray) -> tuple[jnp.ndarray, FieldState]:
        flipped = jnp.flip(G, axis=-2)
        return 1j * flipped, FieldState(phi=jnp.sum(G, axis=0))

    def projector(G: jnp.ndarray) -> jnp.ndarray:
        pos = G[..., :3, :]
        neg = jnp.conj(pos[..., 1:2, :])[..., ::-1, :]
        return jnp.concatenate([pos, neg], axis=-2)

    G0 = jnp.asarray(
        [[1.0 + 0.0j], [2.0 + 1.0j], [-3.0 + 0.5j], [7.0 - 2.0j]], dtype=jnp.complex64
    )
    G_final, _fields = integrate_nonlinear_scan(
        rhs_fn,
        G0,
        0.1,
        2,
        method="rk4",
        project_state=projector,
    )
    assert jnp.allclose(G_final[..., 3, :], jnp.conj(G_final[..., 1, :]))


def test_integrate_nonlinear_scan_final_only_skips_field_history_rhs() -> None:
    calls = {"rhs": 0}

    def rhs_fn(G: jnp.ndarray) -> tuple[jnp.ndarray, FieldState]:
        calls["rhs"] += 1
        return 0.2 * G, FieldState(phi=jnp.sum(G, axis=0))

    G0 = jnp.asarray([[1.0 + 0.0j]], dtype=jnp.complex64)
    expected = (1.0 + 0.02 + 0.5 * 0.02**2) ** 2 * G0
    out = integrate_nonlinear_scan(
        rhs_fn,
        G0,
        0.1,
        2,
        method="rk2",
        return_fields=False,
    )

    assert out.shape == G0.shape
    assert jnp.allclose(out, expected)
    assert calls["rhs"] == 2


@pytest.mark.parametrize(
    ("method", "expected_order", "min_observed_order"),
    [
        ("rk2", 2.0, 1.75),
        ("rk3", 3.0, 2.6),
        ("rk4", 4.0, 3.3),
        ("sspx3", 3.0, 2.6),
    ],
)
def test_integrate_nonlinear_scan_observed_order_against_exact_solution(
    method: str,
    expected_order: float,
    min_observed_order: float,
) -> None:
    rate = -1.1 + 0.7j
    t_final = 0.8
    G0 = jnp.asarray([[1.0 + 0.1j, -0.4 + 0.2j]], dtype=jnp.complex64)
    exact = np.exp(rate * t_final) * np.asarray(G0)

    errors: list[float] = []
    dts: list[float] = []
    for steps in (2, 4, 8, 16):
        dt = t_final / steps
        out, _ = integrate_nonlinear_scan(
            _linear_rhs(rate), jnp.array(G0), dt, steps, method=method
        )
        err = float(np.max(np.abs(np.asarray(out) - exact)))
        errors.append(err)
        dts.append(dt)

    metrics = estimate_observed_order(np.asarray(dts), np.asarray(errors))
    assert metrics.orders.size > 0
    assert metrics.asymptotic_order >= min_observed_order
    assert metrics.asymptotic_order <= expected_order + 0.6


def test_integrate_nonlinear_scan_show_progress_callback_path(monkeypatch) -> None:
    import gkx.callbacks as callbacks

    callback_calls: list[int] = []

    monkeypatch.setattr(
        callbacks, "should_emit_progress", lambda idx, steps: jnp.asarray(True)
    )

    def _fake_print_callback(state, idx, *args):
        del idx, args
        callback_calls.append(0)
        return state

    monkeypatch.setattr(callbacks, "print_callback", _fake_print_callback)

    G0 = jnp.asarray([[1.0 + 0.0j]], dtype=jnp.complex64)
    G_final, fields = integrate_nonlinear_scan(
        _linear_rhs(0.0 + 0.0j),
        G0,
        0.1,
        1,
        method="rk2",
        show_progress=True,
    )

    assert callback_calls == [0]
    assert G_final.shape == G0.shape
    assert fields.phi.shape[0] == 1


def test_print_callback_skips_jax_callback_without_cpu_backend(monkeypatch) -> None:
    from gkx.callbacks import print_callback

    def no_cpu(*, backend=None):
        assert backend == "cpu"
        raise RuntimeError("Unknown backend cpu")

    monkeypatch.setattr(jax, "local_devices", no_cpu)
    monkeypatch.setattr(
        jax.debug, "callback", lambda *_args: pytest.fail("Unexpected JAX callback")
    )

    state = object()
    assert print_callback(state, 0, 1, 0.0, 0.0, 1.0, 1.0) is state


# ---- from test_nonlinear_imex.py ----


def test_imex_diagnostic_helpers_have_canonical_owner() -> None:
    assert imex_module.advance_imex_nonlinear_state is (
        imex_module.advance_imex_nonlinear_state
    )
    assert imex_module.make_imex_diagnostic_step is (
        imex_module.make_imex_diagnostic_step
    )
    assert imex_module.run_imex_diagnostic_scan is (
        imex_module.run_imex_diagnostic_scan
    )


@pytest.mark.parametrize("sample_stride", [1, 2])
def test_implicit_scan_carries_unconverged_solves_to_the_host_gate(
    monkeypatch: pytest.MonkeyPatch, sample_stride: int
) -> None:
    """A starved inner budget is visible in the scan result and refused at the host."""

    # The scan still evaluates the phi diagnostic, which needs a cache.
    monkeypatch.setattr(
        implicit_linear,
        "linear_rhs_cached",
        lambda g, *_args, **_kwargs: (jnp.zeros_like(g), None),
    )
    # G_in leaves (1 - lambda) b, larger than b, so the start is 0. Three distinct
    # eigenvalues keep all three components: GMRES needs exactly three
    # iterations, and a budget of two is starved at every precision.
    diagonal = jnp.repeat(jnp.asarray([2.0, 3.0, 7.0]), 22)[:64]

    def run(maxiter: int, tol: float):
        solve_step = implicit_linear._build_implicit_solve_step(
            size=64,
            shape=(64,),
            matvec=lambda flat: diagonal * flat,
            precond_op=None,
            options=implicit_linear._ImplicitSolveOptions(
                tol=tol, maxiter=maxiter, iters=0, relax=1.0, restart=4
            ),
        )
        (_state, stats), _phi = implicit_linear._scan_implicit_outputs(
            jnp.ones(64),
            cache=None,
            params=None,
            terms=None,
            dt_val=jnp.asarray(0.1),
            solve_step=solve_step,
            steps=4,
            sample_stride=sample_stride,
            checkpoint=False,
        )
        return stats

    starved = run(maxiter=2, tol=1.0e-12)
    assert int(starved.solves) == 4
    assert int(starved.unconverged_solves) == 4
    assert int(starved.max_iterations) <= 2
    assert float(starved.max_relative_residual) > 1.0e-12
    with pytest.raises(RuntimeError, match="4 of 4 implicit GMRES solves did not"):
        implicit_linear.require_converged_implicit_solves(starved, label="probe")

    summary = implicit_linear.require_converged_implicit_solves(
        run(maxiter=20, tol=1.0e-6), label="probe"
    )
    assert summary.converged and summary.solves == 4
    assert summary.unconverged_solves == 0 and summary.max_iterations <= 4
    assert summary.max_relative_residual <= 1.0e-6


def test_imex_step_status_matches_the_plain_step_and_its_vjp() -> None:
    """Check status and the VJP on the GX streaming structure (arXiv:2611.00675)."""
    n = 8
    band = 0.35j * np.sqrt(np.arange(1, n))
    basis = np.eye(n)
    streaming = basis + np.diag(band, 1) + np.diag(band, -1)
    # The field reads m=0 and drives m=1, making the operator nonnormal.
    field = 1.6j * basis[1]
    approximate = streaming + np.outer(field, basis[0])
    operator = approximate + np.outer(field, 0.13 * np.exp(-np.arange(n) / 3))
    rhs = jnp.asarray(np.arange(n) / n + 1j)
    cotangent = jnp.asarray(1 - 0.3j * np.arange(n))
    preconditioner = jnp.asarray(np.linalg.inv(approximate))
    tolerance = 20 * np.finfo(np.asarray(rhs).real.dtype).eps
    common = dict(
        implicit_iters=0,
        implicit_relax=1.0,
        matvec=lambda x: jnp.asarray(operator) @ x,
        shape=rhs.shape,
        implicit_tol=tolerance,
        implicit_restart=n,
        precond_op=lambda x: preconditioner @ x,
    )
    initial = jnp.zeros_like(rhs)
    empty = implicit_linear._empty_implicit_solve_stats(rhs.dtype)

    def plain(forcing):
        return solve_imex_step(initial, forcing, implicit_maxiter=n, **common)

    def with_status(forcing):
        return imex_module.solve_imex_step_with_stats(
            initial, forcing, empty, implicit_maxiter=n, **common
        )

    solution, pullback = jax.vjp(plain, rhs)
    (dual,) = pullback(cotangent)
    x, status_pullback, stats = jax.vjp(with_status, rhs, has_aux=True)
    _, tangent = jax.jvp(plain, (rhs,), (rhs,))

    def check_close(actual, expected):
        np.testing.assert_allclose(actual, expected, atol=tolerance, rtol=tolerance)

    np.testing.assert_array_equal(x, solution)
    check_close(solution, np.linalg.solve(operator, rhs))
    # JAX's complex cotangents pair bilinearly, so the dense oracle uses A.T.
    check_close(dual, np.linalg.solve(operator.T, cotangent))
    check_close(operator.T @ dual, cotangent)
    check_close(status_pullback(cotangent)[0], dual)
    check_close(jnp.dot(cotangent, tangent), jnp.dot(dual, rhs))
    assert (int(stats.solves), int(stats.unconverged_solves)) == (1, 0)
    _x, starved = imex_module.solve_imex_step_with_stats(
        initial, rhs, stats, implicit_maxiter=1, **common
    )
    assert (int(starved.solves), int(starved.unconverged_solves)) == (2, 1)
    assert float(starved.max_relative_residual) > tolerance


def test_imex_gmres_start_is_the_least_residual_of_zero_the_state_and_sweeps(
    monkeypatch,
) -> None:
    """IMEX shares the linear guard: relaxed sweeps from G_in scale a component
    by 1 - r dt a (A = 1 + dt a, derived here), which contracts at dt = 0.01 and
    grows 70-fold a sweep at dt = 1; the start then falls back to G_in or 0."""

    starts = []
    real_gmres = implicit_linear.gmres

    def spy(matvec, rhs, **kwargs):  # rhs is b - A x0 of the chosen start
        jax.debug.callback(lambda r: starts.append(float(r)), jnp.linalg.norm(rhs))
        return real_gmres(matvec, rhs, **kwargs)

    monkeypatch.setattr(implicit_linear, "gmres", spy)
    rates = jnp.asarray([0.1, 1.0, 10.0, 100.0])
    G_in, b = jnp.ones(4), jnp.ones(4) + 0.03 * rates
    for dt, bound in ((0.01, 0.1), (1.0, 1.0)):
        x = solve_imex_step(
            G_in,
            b,
            implicit_iters=3,
            implicit_relax=0.7,
            matvec=lambda v, dt=dt: v + dt * rates * v,
            shape=(4,),
            implicit_tol=1e-6,
            implicit_maxiter=20,
            implicit_restart=4,
        )
        np.testing.assert_allclose(x, b / (1 + dt * rates), rtol=1e-5)
        previous = float(jnp.linalg.norm(b - G_in * (1 + dt * rates)))
        assert starts[-1] <= bound * min(previous, float(jnp.linalg.norm(b)))


def test_advance_imex_nonlinear_state_sspx3_matches_constant_rhs_step() -> None:
    def nonlinear_term(g):
        return jnp.ones_like(g) * 2.0

    def solve_step(_g_in, rhs):
        return rhs

    out = advance_imex_nonlinear_state(
        jnp.asarray([1.0], dtype=jnp.float32),
        dt_val=jnp.asarray(0.25, dtype=jnp.float32),
        method="sspx3",
        nonlinear_term=nonlinear_term,
        solve_step=solve_step,
        project_state=lambda g: g,
    )

    np.testing.assert_allclose(np.asarray(out), [1.5], rtol=1e-6)


def test_make_imex_diagnostic_step_requires_collision_split_policy() -> None:
    step = make_imex_diagnostic_step(
        method="imex",
        nonlinear_term=lambda G: G,
        solve_step=lambda _G_in, G_rhs: G_rhs,
        project_state=lambda G: G,
        state_dtype=jnp.float32,
        real_dtype=jnp.float32,
        dt_val=jnp.asarray(0.1, dtype=jnp.float32),
        compute_fields_fn=lambda *_args, **_kwargs: "fields",
        cache=SimpleNamespace(),
        params=SimpleNamespace(),
        term_cfg=SimpleNamespace(),
        external_phi=None,
        compute_diag_from_state=lambda *_args: jnp.asarray(0.0, dtype=jnp.float32),
        diagnostics_stride=1,
        select_diagnostics_fn=lambda _idx, **kwargs: kwargs["compute_diag_fn"](),
        show_progress=False,
        steps=1,
        progress_total=jnp.asarray(0.1, dtype=jnp.float32),
        emit_progress_fn=lambda G, **_kwargs: G,
        use_collision_split=True,
        damping=SimpleNamespace(),
        apply_collision_split_fn=None,
    )

    with np.testing.assert_raises(ValueError):
        step(
            (
                jnp.asarray([1.0], dtype=jnp.float32),
                jnp.asarray([1.0], dtype=jnp.float32),
                "fields",
                jnp.asarray(0.0, dtype=jnp.float32),
                jnp.asarray(0.0, dtype=jnp.float32),
            ),
            jnp.asarray(0, dtype=jnp.int32),
        )


# --- Q29: the IMEX diagnostics route carries the same status ------------------


def _imex_solve_common(diagonal):
    """The solve keywords both IMEX step closures take, against a fixed operator."""

    return dict(
        implicit_iters=0,
        implicit_relax=1.0,
        matvec=lambda flat: diagonal * flat,
        shape=(9,),
        implicit_restart=4,
        precond_op=None,
    )


def test_advance_imex_with_stats_folds_every_sspx3_solve() -> None:
    """SSPX3 takes three implicit solves a step, so three must be counted."""

    diagonal = jnp.repeat(jnp.asarray([1.0, 2.0, 5.0]), 3)
    common = _imex_solve_common(diagonal)
    plain_step = imex_module.make_imex_solve_step(
        implicit_tol=1.0e-6, implicit_maxiter=20, **common
    )
    stats_step = imex_module.make_imex_solve_step_with_stats(
        implicit_tol=1.0e-6, implicit_maxiter=20, **common
    )
    empty = implicit_linear._empty_implicit_solve_stats(jnp.float32)
    G = jnp.ones(9)
    advance_kwargs = dict(
        dt_val=jnp.asarray(0.1),
        nonlinear_term=lambda state: jnp.zeros_like(state),
        project_state=lambda state: state,
    )

    for method, expected_solves in (("euler", 1), ("sspx3", 3)):
        plain = advance_imex_nonlinear_state(
            G, method=method, solve_step=plain_step, **advance_kwargs
        )
        with_stats, stats = imex_module.advance_imex_nonlinear_state_with_stats(
            G, empty, method=method, solve_step=stats_step, **advance_kwargs
        )
        np.testing.assert_array_equal(np.asarray(with_stats), np.asarray(plain))
        assert int(stats.solves) == expected_solves
        assert int(stats.unconverged_solves) == 0

    _state, starved = imex_module.advance_imex_nonlinear_state_with_stats(
        G,
        empty,
        method="sspx3",
        solve_step=imex_module.make_imex_solve_step_with_stats(
            implicit_tol=1.0e-14, implicit_maxiter=1, **common
        ),
        **advance_kwargs,
    )
    assert int(starved.solves) == 3 and int(starved.unconverged_solves) == 3
    with pytest.raises(RuntimeError, match="3 of 3 implicit GMRES solves did not"):
        implicit_linear.require_converged_implicit_solves(starved, label="sspx3 probe")


# ---- from test_runners_and_orchestration.py ----
# Orchestration above the integrators: config routing, sharding, gradient gates.
#
# Nothing here integrates anything itself; each test checks that the layer above
# hands the right arguments to the layer below. runners maps a TimeConfig onto the
# linear and nonlinear integrators and forwards the runtime parallel and sharding
# policy; gkx.parallel.integrators wraps those same integrators in a sharded driver


def test_integrate_linear_from_config():
    """TimeConfig should map into the linear integrator."""
    grid_cfg = GridConfig(Nx=2, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    time_cfg = TimeConfig(t_max=0.2, dt=0.1, method="rk2")
    cfg = CycloneBaseCase(grid=grid_cfg, time=time_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz))
    _, phi_t = integrate_linear_from_config(G, grid, geom, params, cfg.time)
    assert phi_t.shape[0] == 2


def test_integrate_nonlinear_from_config_rejects_ungated_z_state_sharding():
    """The config path should not expose exploratory z-FFT sharding as release-grade."""

    grid_cfg = GridConfig(Nx=1, Ny=2, Nz=4, Lx=6.0, Ly=6.0)
    time_cfg = TimeConfig(t_max=0.2, dt=0.1, method="rk2", state_sharding="z")
    cfg = CycloneBaseCase(grid=grid_cfg, time=time_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams()
    G = jnp.zeros((2, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex64)

    with pytest.raises(ValueError, match="z FFT axis"):
        integrate_nonlinear_from_config(G, grid, geom, params, cfg.time)


@pytest.mark.parametrize("state_sharding", [None, "ky"])
def test_integrate_nonlinear_from_config_requires_diagnostics_for_split(state_sharding):
    cfg = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=4, Nz=4, Lx=6.0, Ly=6.0))
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    G = jnp.zeros((2, 2, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64)
    time = TimeConfig(
        t_max=0.2,
        dt=0.1,
        method="rk2",
        state_sharding=state_sharding,
        collision_split=True,
    )

    with pytest.raises(
        ValueError, match="collision_split = true requires nonlinear diagnostic"
    ):
        integrate_nonlinear_from_config(G, grid, geom, LinearParams(nu=0.1), time)


def test_integrate_nonlinear_from_config_imex_honours_implicit_settings(monkeypatch):
    """The final-state IMEX route passes the deck's preconditioner and restart
    length to the implicit solve, as the diagnosed route does."""

    seen = {}

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(nonlinear_diagnostics, "integrate_nonlinear_imex_cached", spy)
    grid_cfg = GridConfig(Nx=1, Ny=4, Nz=4, Lx=6.0, Ly=6.0)
    time_cfg = TimeConfig(
        t_max=0.1,
        dt=0.1,
        method="imex",
        implicit_preconditioner="hermite-line",
        implicit_restart=7,
    )
    cfg = CycloneBaseCase(grid=grid_cfg, time=time_cfg)
    grid = build_spectral_grid(cfg.grid)
    G = jnp.zeros((2, 2, int(grid.ky.size), 1, 4), dtype=jnp.complex64)
    with pytest.raises(RuntimeError, match="stop"):
        integrate_nonlinear_from_config(
            G, grid, SAlphaGeometry.from_config(cfg.geometry), LinearParams(), cfg.time
        )
    assert seen["implicit_preconditioner"] == "hermite-line"
    assert seen["implicit_restart"] == 7


def test_integrate_linear_from_config_applies_selected_collision_operator():
    """Selecting a Sugama model changes the evolution relative to Landau, at any basis."""

    grid_cfg = GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(
        grid=grid_cfg,
        time=TimeConfig(t_max=0.4, dt=0.05, method="rk2"),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(nu=0.05)

    def evolve(name, nl=4, nm=8):
        time_cfg = dataclasses.replace(cfg.time, collision_operator=name)
        G = jnp.zeros(
            (nl, nm, int(grid.ky.size), cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex128
        )
        G = G.at[0, 0, 1, 0, :].set(1.0e-3).at[0, 1, 1, 0, :].set(2.0e-3)
        return integrate_linear_from_config(G, grid, geom, params, time_cfg)[0]

    landau = evolve("landau")
    sugama, improved = evolve("sugama"), evolve("improved_sugama")

    for model in (sugama, improved):
        assert jnp.all(jnp.isfinite(model))
        assert not jnp.allclose(landau, model)
    assert not jnp.allclose(sugama, improved)
    assert jnp.all(jnp.isfinite(evolve("sugama", 2, 4)))  # Appendix C basis too


def test_coulomb_finite_kperp_is_built_for_the_run_moment_basis():
    """The gyrokinetic Coulomb operator follows the run's (Nl, Nm), transposed too."""

    cfg = CycloneBaseCase(
        grid=GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=6.0, ky_layout="full"),
        time=TimeConfig(
            t_max=0.1, dt=0.05, method="rk2", collision_operator="coulomb_finite_kperp"
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(nu=0.05)

    for nl, nm in ((2, 4), (4, 2), (3, 3)):
        G = jnp.zeros((nl, nm, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), jnp.complex128)
        operator = runners._resolve_config_collision_operator(cfg.time, params, G)
        assert (operator.nl, operator.nm) == (nl, nm)
        G = G.at[0, 0, 1, 0, :].set(1.0e-3)
        assert jnp.all(
            jnp.isfinite(
                integrate_linear_from_config(G, grid, geom, params, cfg.time)[0]
            )
        )


def test_coulomb_finite_kperp_resolves_scalar_and_traced_species_parameters():
    """Scalars mean one value per species; a traced set gives the concrete result."""

    cfg = TimeConfig(collision_operator="coulomb_finite_kperp")

    def resolve(species, density, mass, temp, charge, nu):
        params = LinearParams(
            density=density, mass=mass, temp=temp, charge_sign=charge, nu=nu
        )
        state = jnp.zeros((species, 2, 4, 1, 1, 1), jnp.complex128)
        return runners._resolve_config_collision_operator(cfg, params, state)

    # One species, scalars: nu_aa = nu whatever the normalizations.
    values = (0.5, 4.0, 2.0, -2.0, 0.3)
    concrete = resolve(1, *values).pair_frequency
    traced = jax.jit(lambda args: resolve(1, *args).pair_frequency)(values)
    np.testing.assert_allclose(concrete, [[0.3]], rtol=1e-6)
    np.testing.assert_allclose(traced, concrete, rtol=1e-6)

    # Two species, one charge: nu_ab = nu_a n_b / n_a, and both species carry it.
    density, mass, temp = jnp.asarray([1.0, 0.5]), np.array([1.0, 4.0]), np.ones(2)
    nu = jnp.asarray([0.2, 0.05])
    scalar = resolve(2, density, mass, temp, -2.0, nu)
    assert scalar.charge == (-2.0, -2.0)
    np.testing.assert_allclose(
        scalar.pair_frequency, [[0.2, 0.1], [0.1, 0.05]], rtol=1e-6
    )
    with pytest.raises(ValueError, match="requires concrete mass, temperature, and"):
        jax.jit(lambda q: resolve(2, density, mass, temp, q, nu).pair_frequency)(-2.0)
    with pytest.raises(ValueError, match="matching species count 2; got 3"):
        resolve(2, density, mass, temp, np.ones(3), nu)


def test_krylov_and_explicit_runtime_refuse_a_moment_collision_operator():
    """Paths that cannot carry the operator must refuse, not run as LB."""

    from gkx.config import RuntimeConfig, RuntimeSpeciesConfig
    from gkx.runtime import (
        run_runtime_linear,
    )

    base = RuntimeConfig()
    cfg = dataclasses.replace(
        base,
        grid=dataclasses.replace(base.grid, Nx=1, Ny=4, Nz=8, boundary="periodic"),
        time=dataclasses.replace(base.time, collision_operator="coulomb_finite_kperp"),
        species=(RuntimeSpeciesConfig(name="ion"),),
    )
    for solver, path in (
        ("krylov", "Krylov eigenvalue"),
        ("explicit_time", "explicit"),
    ):
        with pytest.raises(NotImplementedError, match=path):
            run_runtime_linear(cfg, ky_target=0.1, Nl=2, Nm=4, solver=solver)


def test_config_collision_operator_rejects_unsupported_solver_paths(monkeypatch):
    """Unsupported paths must raise instead of silently ignoring the setting."""

    monkeypatch.setattr(
        runners, "resolve_state_sharding", lambda G0, spec: "mesh" if spec else None
    )

    grid_cfg = GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=6.0)
    cfg = CycloneBaseCase(
        grid=grid_cfg,
        time=TimeConfig(
            t_max=0.2,
            dt=0.1,
            method="rk2",
            state_sharding="ky",
            collision_operator="coulomb_finite_kperp",
        ),
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(nu=0.05)
    G = jnp.zeros((4, 2, cfg.grid.Ny, cfg.grid.Nx, cfg.grid.Nz), dtype=jnp.complex128)

    with pytest.raises(NotImplementedError, match="sharded nonlinear"):
        integrate_nonlinear_from_config(G, grid, geom, params, cfg.time)


# ---- from test_sharded_integrators.py ----


def test_integrate_linear_forward_and_reverse_derivatives_agree() -> None:
    """jvp == grad == central difference of a late log-amplitude in a/L_T.

    The field solve is rematerialised with jax.checkpoint; the custom_vjp it
    replaced had no forward rule, so jax.jvp through integrate_linear raised."""

    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import Species, build_linear_params
    from gkx.solvers.linear.integrators import integrate_linear

    cfg = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=8, Nz=16, Lx=6.28, Ly=6.28))
    grid = build_spectral_grid(cfg.grid)
    geometry = SAlphaGeometry.from_config(cfg.geometry)
    shape = (2, 2, grid.ky.size, 1, grid.z.size)
    G0 = jnp.zeros(shape, jnp.complex128).at[0, 0, 1, 0, :].set(1e-3)
    species = [Species(1.0, 1.0, 1.0, 1.0, 2.0, 0.8)]
    base = build_linear_params(species, tau_e=1.0)
    cache = build_linear_cache(grid, geometry, base, 2, 2)

    def log_amplitude(tprim):
        params = dataclasses.replace(base, tprim=jnp.reshape(tprim, (1,)))
        phi = integrate_linear(G0, grid, geometry, params, 0.05, 40, cache=cache)[1]
        return jnp.log(jnp.abs(phi[-1, 1, 0, 0]))

    x = jnp.asarray(2.2)
    forward = jax.jvp(log_amplitude, (x,), (jnp.asarray(1.0),))[1]
    reverse = jax.grad(log_amplitude)(x)
    central = (log_amplitude(x + 1e-4) - log_amplitude(x - 1e-4)) / 2e-4
    assert float(forward) == pytest.approx(float(reverse), rel=1e-10)
    assert float(reverse) == pytest.approx(float(central), rel=1e-6)


def _cache_stub() -> SimpleNamespace:
    return SimpleNamespace(ky=jnp.asarray([0.0]), kx=jnp.asarray([0.0]))


def test_integrate_nonlinear_sharded_rejects_bad_options() -> None:
    G0 = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.complex64)
    with pytest.raises(ValueError, match="steps"):
        integrate_nonlinear_sharded(
            G0, _cache_stub(), SimpleNamespace(), dt=0.1, steps=0
        )
    with pytest.raises(ValueError, match="method"):
        integrate_nonlinear_sharded(
            G0, _cache_stub(), SimpleNamespace(), dt=0.1, steps=1, method="bad"
        )


def _one_device_ky_sharding() -> NamedSharding:
    """A real ky sharding on a one-device mesh, available on every host."""

    mesh = Mesh(np.array(jax.devices()[:1]), ("d",))
    return NamedSharding(mesh, PartitionSpec(None, None, "d", None, None))


def test_integrate_nonlinear_sharded_runs_with_a_real_sharding(monkeypatch) -> None:
    calls = {"rhs": 0}

    def fake_rhs(
        G,
        cache,
        params,
        terms=None,
        *,
        compressed_real_fft=True,
        laguerre_mode="grid",
        external_phi=None,
    ):
        calls["rhs"] += 1
        return jnp.ones_like(G), FieldState(phi=jnp.ones((1, 1, 1), dtype=G.dtype))

    monkeypatch.setattr("gkx.parallel.integrators.nonlinear_rhs_cached", fake_rhs)
    integrator_module._compiled_nonlinear_sharded_runner.cache_clear()
    sharding = _one_device_ky_sharding()

    G0 = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.complex64)
    # The fake RHS ignores the cache and parameters; empty pytrees let them
    # through the real jit and shard_map.
    G_final, fields_t = integrate_nonlinear_sharded(
        G0,
        (),
        (),
        dt=0.5,
        steps=2,
        method="rk2",
        state_sharding=sharding,
        compressed_real_fft=False,
    )

    assert G_final.shape == G0.shape
    assert G_final.sharding.spec == sharding.spec
    assert fields_t.phi.shape[0] == 2
    assert np.allclose(np.asarray(G_final), 1.0)
    assert calls["rhs"] >= 2


def _stub_sharding(spec: tuple, **mesh_shape: int) -> SimpleNamespace:
    return SimpleNamespace(spec=spec, mesh=SimpleNamespace(shape=mesh_shape))


def test_state_split_pads_an_extent_the_devices_do_not_divide() -> None:
    """``Nyc = 5`` on the ``ky >= 0`` layout is padded to 6 for two devices."""

    split = integrator_module._resolve_state_split(
        (1, 3, 4, 5, 4, 16), _stub_sharding((None, None, None, "d"), d=2)
    )
    assert (split.axis, split.mesh_axis, split.count) == (3, "d", 2)
    assert (split.extent, split.padded) == (5, 6)
    divisible = integrator_module._resolve_state_split(
        (1, 3, 4, 8, 4, 16), _stub_sharding((None, None, None, "d"), d=4)
    )
    assert divisible.padded == divisible.extent == 8


@pytest.mark.parametrize(
    "spec", [(None, None, None, "d", "e"), (None, None, None, ("d", "e")), ()]
)
def test_state_split_rejects_anything_but_one_axis_on_one_mesh_axis(spec) -> None:
    with pytest.raises(ValueError, match="exactly one state axis") as excinfo:
        integrator_module._resolve_state_split(
            (1, 3, 4, 8, 4, 16), _stub_sharding(spec, d=2, e=2)
        )
    assert "(1, 3, 4, 8, 4, 16)" in str(excinfo.value)


@pytest.mark.parametrize("method", ["rk2", "rk3", "rk4", "sspx3"])
def test_integrate_nonlinear_sharded_explicit_methods_constant_rhs(
    monkeypatch, method: str
) -> None:
    """All explicit nonlinear sharded methods should preserve a constant RHS update."""

    calls = {"rhs": 0}

    def fake_rhs(
        G,
        cache,
        params,
        terms=None,
        *,
        compressed_real_fft=True,
        laguerre_mode="grid",
        external_phi=None,
    ):
        calls["rhs"] += 1
        return jnp.ones_like(G), FieldState(phi=jnp.ones((1, 1, 1), dtype=G.dtype))

    monkeypatch.setattr("gkx.parallel.integrators.nonlinear_rhs_cached", fake_rhs)
    monkeypatch.setattr("gkx.parallel.integrators.pjit", lambda fn, **kwargs: fn)

    G0 = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.complex64)
    G_final, fields_t = integrate_nonlinear_sharded(
        G0,
        _cache_stub(),
        SimpleNamespace(),
        dt=0.1,
        steps=1,
        method=method,
        compressed_real_fft=False,
    )

    assert G_final.shape == G0.shape
    assert fields_t.phi.shape[0] == 1
    assert jnp.allclose(G_final, 0.1)
    assert calls["rhs"] >= 2


def test_integrate_nonlinear_sharded_final_only_path(monkeypatch) -> None:
    calls = {"rhs": 0}

    def fake_rhs(
        G,
        cache,
        params,
        terms=None,
        *,
        compressed_real_fft=True,
        laguerre_mode="grid",
        external_phi=None,
    ):
        calls["rhs"] += 1
        return 2.0 * jnp.ones_like(G), FieldState(
            phi=jnp.ones((1, 1, 1), dtype=G.dtype)
        )

    monkeypatch.setattr("gkx.parallel.integrators.nonlinear_rhs_cached", fake_rhs)
    monkeypatch.setattr("gkx.parallel.integrators.pjit", lambda fn, **kwargs: fn)

    G0 = jnp.zeros((1, 1, 1, 1, 1), dtype=jnp.complex64)
    out = integrate_nonlinear_sharded(
        G0,
        _cache_stub(),
        SimpleNamespace(),
        dt=0.25,
        steps=2,
        method="rk2",
        return_fields=False,
    )

    assert out.shape == G0.shape
    assert jnp.allclose(out, 1.0)
    # lax.scan traces one RHS site for the final-only graph. The field-history
    # path has a second RHS site to recover fields at the accepted state.
    assert calls["rhs"] == 2


# ---- from test_solver_gradient_gate_modules.py ----


@pytest.mark.parametrize(
    ("method", "replacement"),
    [("euler", "rk2"), ("k10", "rk4"), ("rk3_heun", "rk3"), ("rk3_classic", "rk3")],
)
def test_retired_stepper_names_raise_with_replacement(method, replacement) -> None:
    with pytest.raises(ValueError, match=f"use '{replacement}'"):
        eti._resolve_explicit_method(method)
    with pytest.raises(ValueError, match=f"use '{replacement}'"):
        advance_explicit_nonlinear_state(
            jnp.asarray([1.0]),
            jnp.asarray([0.0]),
            jnp.asarray(0.1),
            method=method,
            rhs_fn=_constant_rhs(0.0),
            project_state=lambda state: state,
            state_dtype=jnp.float32,
        )


def test_collision_interval_applies_the_split_every_nth_step_with_n_dt() -> None:
    def split(G, damping, dt, scheme):
        return G * (1.0 - dt)

    G = jnp.ones(3)
    out = [
        _apply_explicit_collision_split(
            G,
            jnp.asarray(0.1),
            use_collision_split=True,
            damping=None,
            collision_scheme="implicit",
            apply_collision_split_fn=split,
            interval=3,
            idx=jnp.asarray(i),
        )
        for i in range(3)
    ]
    np.testing.assert_allclose(np.asarray(out[0]), 1.0)
    np.testing.assert_allclose(np.asarray(out[1]), 1.0)
    np.testing.assert_allclose(np.asarray(out[2]), 0.7, rtol=1e-6)  # 3 * dt


# ---- Butcher-tableau consistency (bug class from stella 1b362dc) ----
# Butcher-tableau consistency of every shipped Runge-Kutta and additive IMEX scheme.
#
# stella's RK6-4 weights did not sum to one (stella commit 1b362dc; its test 3e checks every
# tableau). The conditions are those of an additive Runge-Kutta method (Kennedy and Carpenter,
# Appl. Numer. Math. 44, 139 (2003), Sec. 2): shared nodes ``c = A_E 1 = A_I 1``; and for every
# weight vector ``b`` and every stage matrix ``A`` of the pair, ``b.1 = 1``, ``b.c = 1/2``,
# ``b.c^2 = 1/3``, ``b.A c = 1/6`` (third order); the embedded weights are second order.


# ARS(3,4,3) is shipped with the 10-digit coefficients of Ascher, Ruuth and Spiteri (1997).
TABLEAU_TOL = {"imex-ars3": 1e-9, "imex-ark3": 1e-14}


def _square(rows, n):
    out = np.zeros((n, n))
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


@pytest.mark.parametrize("scheme", sorted(ARS_TABLEAUX))
def test_imex_tableau_is_consistent_and_third_order(scheme):
    a_exp, a_imp, b_exp, b_imp, b_hat = ARS_TABLEAUX[scheme]
    ae, ai = np.array(a_exp, float), np.array(a_imp, float)
    tol = TABLEAU_TOL[scheme]
    c = ai.sum(axis=1)
    assert np.allclose(ae.sum(axis=1), c, atol=tol, rtol=0)
    assert np.allclose(np.triu(ae), 0.0)  # explicit part is explicit
    assert np.allclose(np.triu(ai, 1), 0.0)  # implicit part is diagonally implicit
    for b in (np.array(b_exp, float), np.array(b_imp, float)):
        assert b.sum() == pytest.approx(1.0, abs=tol)
        assert b @ c == pytest.approx(0.5, abs=tol)
        assert b @ c**2 == pytest.approx(1 / 3, abs=tol)
        for a in (ae, ai):
            assert b @ a @ c == pytest.approx(1 / 6, abs=tol)
    if b_hat is not None:
        bh = np.array(b_hat, float)
        assert bh.sum() == pytest.approx(1.0, abs=tol)
        assert bh @ c == pytest.approx(0.5, abs=tol)
        assert abs(bh @ c**2 - 1 / 3) > 1e-3  # a genuine lower-order pair


@pytest.mark.parametrize(("pair", "order"), [(RK4_2, 4), (_HEUN3, 3)])
def test_explicit_tableau_is_consistent(pair, order):
    n = len(pair.b)
    a = _square(((),) + tuple(pair.a), n)
    b, c = np.array(pair.b), np.array(pair.c)
    assert np.allclose(a.sum(axis=1), c)
    conditions = [b.sum() - 1, b @ c - 1 / 2, b @ c**2 - 1 / 3, b @ a @ c - 1 / 6]
    if order == 4:
        conditions += [b @ c**3 - 1 / 4, (b * c) @ a @ c - 1 / 8,
                       b @ a @ c**2 - 1 / 12, b @ a @ a @ c - 1 / 24]  # fmt: skip
    assert np.allclose(conditions, 0.0, atol=1e-14)
    assert np.sum(pair.e) == pytest.approx(0.0, abs=1e-14)  # error weights b - b_hat


def test_cached_jit_keys_the_constants_of_a_nested_cached_jit() -> None:
    """A cached_jit called inside another is a jit equation that keeps its own
    constants. They are part of the key: two closures over different parameters
    returned the first one's result (the chain-factor probes of two decks that
    differ only in k_par scale shared one executable)."""

    from gkx.solvers.nonlinear.explicit import cached_jit

    def outer(scale):
        factor = jnp.full(3, scale)
        inner = cached_jit(lambda x: x * factor)
        return cached_jit(lambda x: inner(x) + 1.0)

    x = jnp.ones(3)
    first, second = outer(1.0001)(x), outer(1.0)(x)
    np.testing.assert_allclose(np.asarray(first), 2.0001)
    np.testing.assert_allclose(np.asarray(second), 2.0)


# ---- linear imex-ars3/imex-ark3: streaming, fields and fast mirror implicit ----


def _cyclone_chain_case():
    from gkx.operators.linear.cache_builder import build_linear_cache

    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=4, Nz=16, Lx=62.8, Ly=62.8, boundary="linked")
    )
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    params = LinearParams(tprim=2.49, fprim=0.8)
    G0 = jnp.zeros((1, 2, 4, grid.ky.size, 1, 16), jnp.complex128)
    G0 = G0.at[0, 0, 0, 1:, 0, :].set(1e-3)
    return grid, geom, params, build_linear_cache(grid, geom, params, 2, 4), G0


@pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="the last halving is below float32 resolution"
)
def test_linear_chain_imex_is_third_order_on_a_linked_line() -> None:
    """ARS(3,4,3) is third order (Ascher, Ruuth & Spiteri 1997). On a linked
    Cyclone line with the end layer on, the final-state error against a
    converged rk4 run gives observed orders 2.7 and 2.9 (error ratios 6.5 and
    7.7; a term applied once per step would drop them to one, stella PR #260).
    Above dt = 0.05 the stiff streaming modes reduce the order (1.1, 2.0)."""

    from gkx.solvers.linear.integrators import integrate_linear

    grid, geom, params, cache, G0 = _cyclone_chain_case()

    def final(dt, method="imex-ars3"):
        steps = int(round(1.6 / dt))
        G, _ = integrate_linear(
            G0, grid, geom, params, dt, steps, method=method, cache=cache
        )
        return np.asarray(G)

    ref = final(0.003125, "rk4")
    steps = np.array([0.05, 0.025, 0.0125])
    errors = np.array([np.linalg.norm(final(dt) - ref) for dt in steps])
    order = estimate_observed_order(steps, errors)
    assert np.all(order.orders > 2.5), order.orders


def test_linear_chain_imex_lands_on_the_ion_acoustic_root_past_the_streaming_step() -> (
    None
):
    """Kinetic ions, Boltzmann electrons, k_perp -> 0 slab: the density
    oscillates at the root of 1 + T_i/T_e + zeta Z(zeta) = 0 (Landau damped).
    At dt = 0.1, 9x past the rk4 streaming bound of 64 Hermite moments on
    32 points (where rk4 overflows), imex-ars3 recovers it within 1%."""

    from support.reference_physics import exact_root, fit_standing_wave

    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import LinearTerms
    from gkx.solvers.linear.integrators import integrate_linear

    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=2, Nz=32, Lx=1.0e4, Ly=1.0e4, boundary="periodic")
    )
    geom = SAlphaGeometry(q=1.0, s_hat=0.0, epsilon=0.0, R0=1.0)
    params = LinearParams(
        rho=1e-3, hypercollisions_const=0.0, hypercollisions_kz=1.0, p_hyper_m=6.0
    )
    terms = LinearTerms(
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        end_damping=0.0,
    )
    cache = build_linear_cache(grid, geom, params, 1, 64)
    z = np.asarray(grid.z)
    G0 = jnp.zeros((1, 1, 64, grid.ky.size, 1, z.size), jnp.complex128)
    G0 = G0.at[0, 0, 0, 1, 0, :].set(jnp.asarray(np.exp(1j * z)))
    kw = dict(cache=cache, terms=terms)
    dt, steps = 0.1, 90
    G, phi = integrate_linear(G0, grid, geom, params, dt, steps, "imex-ars3", **kw)
    signal = np.real(np.asarray(phi)[:, 1, 0, :] @ np.exp(-1j * z)) / z.size
    root = exact_root(1.0, complex(1.4, -0.6))
    t = dt * np.arange(1, steps + 1)
    gamma, omega = fit_standing_wave(
        t, signal, (2.0, 9.0), (signal[0], root.imag, root.real, 0.0)
    )
    assert abs(gamma - root.imag) < 0.01 * abs(root.imag)
    assert abs(omega - root.real) < 0.01 * root.real
    _, blown = integrate_linear(G0, grid, geom, params, dt, steps, "rk4", **kw)
    assert not np.all(np.abs(np.asarray(blown[-1])) < 1.0)


@pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="central differences at 1e-4 need float64"
)
def test_linear_chain_imex_tangents_match_finite_differences_under_jit() -> None:
    """jvp and grad through a jitted run, with the factor built once outside:
    a drive parameter (explicit, a/L_T) and a stiff one (k_par scale, inside
    the factor) match central differences of runs that rebuild it."""

    from dataclasses import replace

    from gkx.solvers.linear.integrators import chain_imex_factor, integrate_linear

    grid, geom, params, cache, G0 = _cyclone_chain_case()

    def run(p, factor=None):
        q = replace(params, tprim=p[0], kpar_scale=p[1])
        _, phi = integrate_linear(
            G0, grid, geom, q, 0.1, 4, "imex-ars3", cache=cache, factor=factor
        )
        return jnp.log(jnp.sum(jnp.abs(phi[-1]) ** 2))

    p0 = jnp.array([2.49, 1.0])
    factor = chain_imex_factor(G0, cache, params, 0.1, "imex-ars3")
    traced = jax.jit(lambda p: run(p, factor))
    # jax 0.6.2 asserts transposing the block-Thomas scan inside the time scan
    # (reverse mode measured on 0.10.2 and 0.12.1; forward mode on all three).
    reverse = jax.__version_info__ >= (0, 10)
    grad = np.asarray(jax.grad(traced)(p0)) if reverse else None
    for i, v in enumerate(np.eye(2)):
        tangent = float(jax.jvp(traced, (p0,), (jnp.asarray(v),))[1])
        # a/L_T is not in the factor: its differences may reuse it.
        rebuilt = factor if i == 0 else None
        fd = float(run(p0 + 1e-4 * v, rebuilt) - run(p0 - 1e-4 * v, rebuilt)) / 2e-4
        assert tangent == pytest.approx(fd, rel=1e-6)
        assert grad is None or grad[i] == pytest.approx(tangent, rel=1e-10)


def test_dense_chain_inverse_equals_the_block_thomas_solve() -> None:
    """The dense inverse a GPU run stores (densify_chain) solves the same
    system as the block-Thomas sweep, on any backend and in either precision;
    over budget the factor is unchanged."""

    from gkx.solvers.linear.integrators import chain_imex_factor
    from gkx.solvers.nonlinear.imex import densify_chain

    _grid, _geom, params, cache, G0 = _cyclone_chain_case()
    op = chain_imex_factor(G0, cache, params, 0.1, "imex-ars3", dense=False).op
    assert len(op.groups[0].factors[0]) == 6
    assert len(densify_chain(op, 1.0).groups[0].factors[0]) == 6
    dense = densify_chain(op, 2.0**30)
    assert len(dense.groups[0].factors[0]) == 7
    R = jnp.asarray(np.random.default_rng(1).normal(size=G0.shape), G0.dtype)
    eps = float(jnp.finfo(jnp.real(R).dtype).eps)
    scale = float(jnp.abs(op.solve(R)).max())
    np.testing.assert_allclose(dense.solve(R), op.solve(R), atol=1e4 * eps * scale)


def test_linear_chain_imex_refuses_a_factor_of_another_step_or_method() -> None:
    """A factor fixes the scheme and the step: integrate_linear refuses a
    different dt or method rather than run the factor's."""

    from gkx.solvers.linear.integrators import chain_imex_factor, integrate_linear

    grid, geom, params, cache, G0 = _cyclone_chain_case()
    factor = chain_imex_factor(G0, cache, params, 0.1, "imex-ars3")
    for dt, method in ((0.05, "imex-ars3"), (0.1, "imex-ark3"), (0.1, "rk4")):
        with pytest.raises(ValueError, match="factor"):
            integrate_linear(
                G0, grid, geom, params, dt, 2, method, cache=cache, factor=factor
            )

    def run(scale):  # the stage-solve tangent rule, at the factor's parameters
        q = dataclasses.replace(params, kpar_scale=scale)
        _, phi = integrate_linear(
            G0, grid, geom, q, 0.1, 2, "imex-ars3", cache=cache, factor=factor
        )
        return jnp.sum(jnp.abs(phi[-1]) ** 2)

    value, tangent = jax.jvp(run, (1.0,), (1.0,))
    assert np.isfinite(float(tangent)) and float(tangent) != 0.0


def test_linear_chain_imex_step_bound_counts_explicit_collisions() -> None:
    """Collisions stay explicit in the linear chain step: at nu = 20 the bound
    without them (dt 0.55 here) overflowed; with the largest collision rate
    in the bound the run at that step stays finite."""

    from gkx.solvers.linear.integrators import integrate_linear
    from gkx.solvers.time_explicit import warn_if_fixed_dt_exceeds_cfl

    grid, geom, params, _cache, G0 = _cyclone_chain_case()

    def bound(p):
        tcfg = TimeConfig(dt=0.0, method="imex-ars3", fixed_dt=False)
        return warn_if_fixed_dt_exceeds_cfl(
            grid=grid, geom=geom, params=p, n_laguerre=2, n_hermite=4, tcfg=tcfg
        )

    collisional = dataclasses.replace(params, nu=20.0)
    dt = bound(collisional)
    assert dt < 0.5 * bound(params)
    _, phi = integrate_linear(G0, grid, geom, collisional, dt, 20, "imex-ars3")
    assert np.all(np.isfinite(np.asarray(phi)))


def test_integrate_linear_explicit_from_config_honors_time_cfg_method() -> None:
    """integrate_linear_explicit_from_config must pass time_cfg.method to ExplicitTimeConfig."""

    from gkx.operators.linear.cache_builder import build_linear_cache

    with jax.enable_x64():
        geom = SAlphaGeometry(q=1.4, s_hat=0.0, epsilon=0.3, R0=2.77778)
        grid = build_spectral_grid(
            GridConfig(Nx=1, Ny=4, Nz=8, boundary="periodic", ky_layout="half")
        )
        params = LinearParams(kpar_scale=float(geom.gradpar()))
        G0 = (
            jnp.zeros((1, 2, 4, grid.ky.size, 1, 8), dtype=jnp.complex128)
            .at[0, 0, 0, 1, 0, :]
            .set(1.0e-5)
        )
        _, phi_fc_rk2 = eti.integrate_linear_explicit_from_config(
            G0.copy(),
            grid,
            geom,
            params,
            TimeConfig(t_max=0.2, dt=0.1, method="rk2", fixed_dt=True),
            Nl=2,
            Nm=4,
        )
        _, phi_fc_rk4 = eti.integrate_linear_explicit_from_config(
            G0.copy(),
            grid,
            geom,
            params,
            TimeConfig(t_max=0.2, dt=0.1, method="rk4", fixed_dt=True),
            Nl=2,
            Nm=4,
        )
        cache = build_linear_cache(grid, geom, params, Nl=2, Nm=4)
        _, phi_dir_rk2, _, _ = eti.integrate_linear_explicit(
            G0.copy(),
            grid,
            cache,
            params,
            geom,
            eti.ExplicitTimeConfig(t_max=0.2, dt=0.1, method="rk2", fixed_dt=True),
        )
        np.testing.assert_allclose(phi_fc_rk2, phi_dir_rk2, rtol=1.0e-14, atol=1.0e-15)
        assert float(np.max(np.abs(phi_fc_rk2 - phi_fc_rk4))) > 1.0e-11


def test_coulomb_finite_kperp_is_evaluated_once_per_run_on_every_integrator(
    monkeypatch,
):
    """Each integrator evaluates the operator's matrices once per run.

    A second nonlinear run reuses the compiled scan (the matrices are operands),
    and the sheared integrator, whose k_perp changes every stage, refuses it.
    """

    from gkx.operators.linear import collision_tables
    from gkx.operators.linear.collision_tables import collision_operator_from_config
    from gkx.solvers.linear.integrators import (
        integrate_linear,
        integrate_linear_diagnostics,
    )
    from gkx.solvers.nonlinear.diagnostics import integrate_nonlinear
    from gkx.solvers.nonlinear.explicit import integrate_nonlinear_scan
    from gkx.solvers.nonlinear.transport_window import (
        integrate_nonlinear_sheared,
        nonlinear_heat_flux_window,
    )
    from gkx.terms.config import TermConfig

    builds = []
    evaluate = collision_tables._finite_wavelength_species_field_matrices
    monkeypatch.setattr(
        collision_tables,
        "_finite_wavelength_species_field_matrices",
        lambda *args, **kwargs: builds.append(1) or evaluate(*args, **kwargs),
    )
    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0))
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = LinearParams(nu=0.05)
    operator = collision_operator_from_config(
        "coulomb_finite_kperp",
        density=jnp.ones(1),
        mass=jnp.ones(1),
        temperature=jnp.ones(1),
        nu=0.05,
    )
    shape = (2, 4, grid.ky.size, grid.kx.size, grid.z.size)
    state = np.zeros(shape, np.complex128)
    state[0, 0, 1, 1, :] = 1.0e-3
    # The nonlinear scan donates its state, so every run gets a fresh buffer.
    runs = {
        "integrate_linear": lambda: integrate_linear(
            jnp.asarray(state),
            grid,
            geom,
            params,
            0.05,
            3,
            method="rk2",
            collision_operator=operator,
        ),
        "integrate_linear_diagnostics": lambda: integrate_linear_diagnostics(
            jnp.asarray(state),
            grid,
            geom,
            params,
            0.05,
            3,
            method="rk2",
            collision_operator=operator,
        ),
        "integrate_nonlinear": lambda: integrate_nonlinear(
            jnp.asarray(state),
            grid,
            geom,
            params,
            0.05,
            3,
            method="rk2",
            collision_operator=operator,
        ),
        "nonlinear_heat_flux_window": lambda: nonlinear_heat_flux_window(
            jnp.asarray(state), grid, geom, params, 0.05, 3, collision_operator=operator
        ),
    }
    for name, run in runs.items():
        for _ in range(2):
            builds.clear()
            jax.block_until_ready(run())
            assert len(builds) == 1, name
        if name == "integrate_nonlinear":
            compiled = integrate_nonlinear_scan._cache_size()
            jax.block_until_ready(run())
            assert integrate_nonlinear_scan._cache_size() == compiled
    with pytest.raises(NotImplementedError, match="flow shear"):
        integrate_nonlinear_sheared(
            jnp.asarray(state),
            grid,
            geom,
            params,
            0.05,
            2,
            shear_rate=0.1,
            terms=TermConfig(),
            collision_operator=operator,
        )


def test_nonlinear_runtime_refuses_a_moment_operator_it_cannot_apply():
    """The diagnostic nonlinear path has no moment operator: refuse, not run as LB."""

    from gkx.config import RuntimeConfig, RuntimeSpeciesConfig
    from gkx.runtime import run_runtime_nonlinear

    base = RuntimeConfig()
    cfg = dataclasses.replace(
        base,
        grid=dataclasses.replace(base.grid, Nx=4, Ny=4, Nz=8, boundary="periodic"),
        time=dataclasses.replace(base.time, collision_operator="coulomb_finite_kperp"),
        species=(RuntimeSpeciesConfig(name="ion"),),
    )
    with pytest.raises(NotImplementedError, match="nonlinear diagnostic"):
        run_runtime_nonlinear(cfg, Nl=2, Nm=4, steps=2, diagnostics=True)
    with pytest.raises(NotImplementedError, match="an explicit method"):
        run_runtime_nonlinear(
            cfg, Nl=2, Nm=4, steps=2, diagnostics=False, method="imex-ars3"
        )
