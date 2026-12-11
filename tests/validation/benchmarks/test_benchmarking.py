from __future__ import annotations


from support.reference_physics import (
    cht_alpha_crit,
    fit_zonal_response,
    pkj_beta_mhd,
    rosenbluth_hinton,
    sw_gam_formula,
    sw_gam_root,
    xiao_catto,
    xiao_catto_short_wavelength,
)

from types import SimpleNamespace

import numpy as np
import pytest
from dataclasses import replace

from gkx.diagnostics.modes import (
    normalize_eigenfunction,
)
from gkx.diagnostics.analysis import (
    LateTimeLinearMetrics,
    NonlinearWindowMetrics,
)
from scripts.checks._gates.validation_gates import (
    estimate_observed_order,
)
from scripts.checks._gates.zonal_validation import (
    _analytic_signal,
    _explicit_time_window,
    _leading_window,
)
from scripts.checks._gates.validation_gates import (
    GateReport,
    ScalarGateResult,
    ZonalFlowResponseMetrics,
    eigenfunction_gate_report,
    evaluate_scalar_gate,
    gate_report,
    gate_report_to_dict,
    linear_metrics_gate_report,
    nonlinear_window_gate_report,
    observed_order_gate_report,
    zonal_response_gate_report,
)
from gkx.diagnostics.modes import EigenfunctionComparisonMetrics
from scripts.checks._gates.zonal_validation import zonal_flow_response_metrics
from dataclasses import fields
import math
import subprocess
import jax
import jax.numpy as jnp
from support.paths import REPO_ROOT
from gkx.core_velocity import (
    J_l_all,
)
from scripts.checks._gates.validation_gates import (
    single_precision_factorial,
)
from gkx.config import resolve_cfl_fac
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.params import LinearParams, LinearTerms
from gkx.terms import linear_terms as linear_terms_module
from gkx.terms.linear_terms import (
    diamagnetic_contribution,
    end_damping_contribution,
    hypercollisions_contribution,
    hyperdiffusion_contribution,
    linked_streaming_contribution,
    streaming_contribution,
)
from gkx.benchmarking_shared import (
    KBM_OMEGA_D_SCALE,
    KBM_OMEGA_STAR_SCALE,
    KBM_RHO_STAR,
    TEM_OMEGA_D_SCALE,
    TEM_OMEGA_STAR_SCALE,
    TEM_RHO_STAR,
)
from support.reference_physics import (
    _build_initial_condition as build_benchmark_initial_condition,
    _two_species_params,
)
from gkx.core_grid import build_spectral_grid, select_ky_grid
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.time_explicit import _linear_frequency_bound
from gkx.runtime import (
    _build_initial_condition as build_runtime_initial_condition,
    build_runtime_geometry,
    build_runtime_linear_params,
    build_runtime_linear_terms,
)
from gkx.workflows.runtime.toml import load_runtime_from_toml
from support.reference_physics import (
    _build_gaussian_profile,
    _build_initial_condition,
)
from gkx.benchmarking_shared import (
    load_cyclone_reference,
    load_cyclone_reference_kinetic,
    load_etg_reference,
    load_kbm_reference,
)
from support.reference_physics import (
    _apply_reference_hypercollisions,
    _reference_hypercollision_power,
)
from gkx.config import InitializationConfig


def test_normalize_eigenfunction_uses_nearest_zero() -> None:
    eig = np.array([2.0 + 0.0j, 4.0 + 0.0j, 8.0 + 0.0j])
    z = np.array([-1.0, 0.1, 0.9])

    out = normalize_eigenfunction(eig, z)

    np.testing.assert_allclose(out, eig / eig[1])


def test_normalize_eigenfunction_leaves_zero_scale_unchanged() -> None:
    eig = np.array([1.0 + 0.0j, 0.0 + 0.0j, 3.0 + 0.0j])
    z = np.array([-1.0, 0.0, 1.0])

    out = normalize_eigenfunction(eig, z)

    np.testing.assert_allclose(out, eig)


def test_benchmarking_window_helpers_respect_bounds_and_validation() -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0])

    mask, tmin, tmax = _leading_window(t, 0.4)
    np.testing.assert_array_equal(mask, np.array([True, True, False, False, False]))
    assert tmin == pytest.approx(0.0)
    assert tmax == pytest.approx(1.0)

    mask_explicit, window_tmin, window_tmax = _explicit_time_window(
        t, tmin=1.2, tmax=3.1
    )
    np.testing.assert_array_equal(
        mask_explicit, np.array([False, False, True, True, False])
    )
    assert window_tmin == pytest.approx(2.0)
    assert window_tmax == pytest.approx(3.0)

    with pytest.raises(ValueError):
        _leading_window(t.reshape(1, -1), 0.5)
    with pytest.raises(ValueError):
        _leading_window(np.array([]), 0.5)
    with pytest.raises(ValueError):
        _leading_window(t, 0.0)
    with pytest.raises(ValueError):
        _explicit_time_window(t, tmin=5.0, tmax=6.0)


def test_analytic_signal_recovers_quadrature_for_periodic_cosine() -> None:
    t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    signal = np.cos(3.0 * t)

    analytic = _analytic_signal(signal)

    np.testing.assert_allclose(np.real(analytic), signal, atol=1.0e-12)
    np.testing.assert_allclose(np.imag(analytic), np.sin(3.0 * t), atol=1.0e-12)
    np.testing.assert_allclose(np.abs(analytic), 1.0, atol=1.0e-12)

    with pytest.raises(ValueError):
        _analytic_signal(np.array([]))
    with pytest.raises(ValueError):
        _analytic_signal(np.ones((2, 2)))


def test_scalar_gate_reports_near_zero_and_failure_modes() -> None:
    gate = evaluate_scalar_gate(
        "omega", 1.0e-4, 0.0, atol=2.0e-4, rtol=0.0, units="v_t/R"
    )

    assert isinstance(gate, ScalarGateResult)
    assert gate.passed is True
    assert gate.rel_error == float("inf")
    assert gate.units == "v_t/R"

    failed = evaluate_scalar_gate("gamma", 1.3, 1.0, atol=0.0, rtol=0.1)
    assert failed.passed is False
    assert failed.abs_error == pytest.approx(0.3)
    assert failed.rel_error == pytest.approx(0.3)

    with pytest.raises(ValueError):
        evaluate_scalar_gate("bad", 1.0, 1.0, atol=-1.0, rtol=0.0)
    with pytest.raises(ValueError):
        evaluate_scalar_gate("bad", 1.0, 1.0, atol=0.0, rtol=-1.0)


def test_gate_report_is_json_ready_and_requires_gates() -> None:
    passed = evaluate_scalar_gate("gamma", 1.01, 1.0, atol=0.0, rtol=0.02)
    failed = evaluate_scalar_gate("omega", 0.7, 1.0, atol=0.0, rtol=0.02)
    report = gate_report("cyclone_linear", "GX", [passed, failed])

    assert isinstance(report, GateReport)
    assert report.passed is False
    assert report.max_abs_error == pytest.approx(0.3)
    as_dict = gate_report_to_dict(report)
    assert as_dict["case"] == "cyclone_linear"
    assert as_dict["source"] == "GX"
    assert as_dict["passed"] is False
    assert len(as_dict["gates"]) == 2

    with pytest.raises(ValueError):
        gate_report("empty", "none", [])


def test_linear_metrics_gate_report_uses_growth_and_frequency() -> None:
    ref = LateTimeLinearMetrics(
        gamma_fit=0.1,
        omega_fit=0.3,
        gamma_tail_mean=0.1,
        omega_tail_mean=0.3,
        gamma_tail_std=0.0,
        omega_tail_std=0.0,
        tmin=5.0,
        tmax=10.0,
        nsamples=20,
        signal_source="reference",
    )
    obs = replace(
        ref,
        gamma_fit=0.104,
        omega_fit=0.298,
        gamma_tail_mean=0.104,
        omega_tail_mean=0.298,
        gamma_tail_std=0.001,
        omega_tail_std=0.002,
        signal_source="gkx",
    )

    report = linear_metrics_gate_report(
        obs, ref, case="cyclone_linear", source="GX", gamma_rtol=0.05, omega_rtol=0.01
    )

    assert report.passed is True
    assert [gate.metric for gate in report.gates] == ["gamma_fit", "omega_fit"]


def test_nonlinear_and_zonal_gate_reports_cover_publication_metrics() -> None:
    ref_nonlin = NonlinearWindowMetrics(
        tmin=20.0,
        tmax=50.0,
        nsamples=12,
        heat_flux_mean=4.0,
        heat_flux_std=0.4,
        heat_flux_rms=4.1,
        wphi_mean=2.0,
        wphi_std=0.2,
        wg_mean=3.0,
        wg_std=0.3,
        phi_mode_envelope_mean=0.5,
        phi_mode_envelope_std=0.05,
        phi_mode_envelope_max=0.7,
    )
    obs_nonlin = replace(
        ref_nonlin,
        heat_flux_mean=4.2,
        heat_flux_std=0.5,
        heat_flux_rms=4.25,
        wphi_mean=2.1,
        wphi_std=0.25,
        wg_mean=3.1,
        wg_std=0.35,
        phi_mode_envelope_mean=0.52,
        phi_mode_envelope_max=0.72,
    )

    nonlin_report = nonlinear_window_gate_report(
        obs_nonlin,
        ref_nonlin,
        case="w7x_nonlinear",
        source="GX",
        rtol=0.1,
    )
    assert nonlin_report.passed is True
    assert "heat_flux_mean" in {gate.metric for gate in nonlin_report.gates}
    assert "phi_mode_envelope_mean" in {gate.metric for gate in nonlin_report.gates}

    ref_zonal = ZonalFlowResponseMetrics(
        initial_level=1.0,
        initial_policy="first_abs",
        residual_level=0.19,
        residual_std=0.01,
        response_rms=0.2,
        gam_frequency=2.24,
        gam_damping_rate=0.17,
        damping_method="branchwise_extrema",
        frequency_method="hilbert_phase",
        peak_count=6,
        peak_fit_count=4,
        tmin=30.0,
        tmax=60.0,
        fit_tmin=0.0,
        fit_tmax=30.0,
        peak_times=np.array([1.0, 2.0]),
        peak_envelope=np.array([0.5, 0.4]),
        max_peak_times=np.array([1.0]),
        max_peak_values=np.array([0.5]),
        min_peak_times=np.array([2.0]),
        min_peak_values=np.array([-0.4]),
    )
    obs_zonal = replace(
        ref_zonal,
        residual_level=0.192,
        residual_std=0.012,
        response_rms=0.21,
        gam_frequency=2.20,
        gam_damping_rate=0.176,
    )

    zonal_report = zonal_response_gate_report(
        obs_zonal,
        ref_zonal,
        case="merlo_case_iii",
        source="Merlo et al.",
        residual_atol=0.01,
        frequency_atol=0.1,
        damping_atol=0.02,
    )
    assert zonal_report.passed is True
    assert [gate.metric for gate in zonal_report.gates] == [
        "residual_level",
        "gam_frequency",
        "gam_damping_rate",
    ]


def test_eigenfunction_gate_report_handles_open_and_closed_artifacts() -> None:
    closed = eigenfunction_gate_report(
        EigenfunctionComparisonMetrics(overlap=0.97, relative_l2=0.12, phase_shift=0.4),
        case="kbm_eigenfunction",
        source="GX",
        min_overlap=0.95,
        max_relative_l2=0.25,
    )
    assert closed.passed is True
    assert [gate.metric for gate in closed.gates] == [
        "eigenfunction_overlap",
        "eigenfunction_relative_l2",
    ]

    open_report = eigenfunction_gate_report(
        EigenfunctionComparisonMetrics(overlap=0.63, relative_l2=0.79, phase_shift=0.0),
        case="kbm_eigenfunction",
        source="GX",
        min_overlap=0.95,
        max_relative_l2=0.25,
    )
    assert open_report.passed is False
    assert open_report.gates[0].passed is False
    assert open_report.gates[1].passed is False

    perfect = EigenfunctionComparisonMetrics(
        overlap=1.0, relative_l2=0.0, phase_shift=0.0
    )
    for bad in ({"min_overlap": 1.2}, {"max_relative_l2": -1.0}):
        with pytest.raises(ValueError):
            eigenfunction_gate_report(perfect, case="bad", source="GX", **bad)


def test_zonal_flow_response_metrics_recover_residual_and_gam_envelope() -> None:
    t = np.linspace(0.0, 30.0, 3001)
    response = 0.2 + np.exp(-0.1 * t) * np.cos(2.0 * t)

    metrics = zonal_flow_response_metrics(
        t, response, tail_fraction=0.25, initial_fraction=0.05
    )

    assert metrics.initial_policy == "window_abs_mean"
    assert metrics.residual_level * metrics.initial_level == pytest.approx(
        0.2, abs=0.05
    )
    assert metrics.gam_frequency == pytest.approx(2.0, rel=0.1)
    assert metrics.gam_damping_rate == pytest.approx(0.1, rel=0.2)
    assert metrics.peak_count >= 3


@pytest.mark.parametrize(
    ("t", "response", "kwargs", "initial", "residual", "atol"),
    [
        (  # first-sample (Rosenbluth-Hinton) normalization
            np.linspace(0.0, 10.0, 101),
            lambda t: 5.0 * (0.2 + 0.8 * np.exp(-0.7 * t) * np.cos(1.5 * t)),
            dict(tail_fraction=0.2, initial_fraction=0.2, initial_policy="first-abs"),
            None,
            0.2,
            0.03,
        ),
        (  # an external initial level overrides the measured one
            np.linspace(0.0, 12.0, 241),
            lambda t: 0.6 + np.exp(-0.7 * t) * np.cos(1.5 * t),
            dict(
                tail_fraction=0.25,
                initial_policy="first_abs",
                initial_level_override=3.0,
            ),
            3.0,
            0.2,
            0.02,
        ),
    ],
)
def test_zonal_flow_response_metrics_initial_level_policies(
    t, response, kwargs, initial, residual, atol
) -> None:
    signal = response(t)
    metrics = zonal_flow_response_metrics(t, signal, **kwargs)

    assert metrics.initial_policy == "first_abs"
    expected_initial = abs(signal[0]) if initial is None else initial
    assert metrics.initial_level == pytest.approx(expected_initial)
    assert metrics.residual_level == pytest.approx(residual, abs=atol)


def test_zonal_flow_response_metrics_can_limit_damping_fit_to_early_peaks() -> None:
    t = np.linspace(0.0, 24.0, 2401)
    envelope = np.exp(-0.22 * np.minimum(t, 9.0)) * np.exp(
        0.08 * np.maximum(t - 9.0, 0.0)
    )
    response = 0.2 + envelope * np.cos(2.2 * t)

    metrics_all = zonal_flow_response_metrics(
        t, response, tail_fraction=0.25, initial_policy="first_abs"
    )
    metrics_early = zonal_flow_response_metrics(
        t,
        response,
        tail_fraction=0.25,
        initial_policy="first_abs",
        peak_fit_max_peaks=5,
    )

    assert metrics_all.peak_count >= metrics_early.peak_fit_count
    assert metrics_early.peak_fit_count == 5
    assert metrics_early.gam_damping_rate > metrics_all.gam_damping_rate
    assert metrics_early.gam_damping_rate == pytest.approx(0.22, abs=0.08)


def test_zonal_flow_response_metrics_support_branchwise_merlo_style_fits() -> None:
    t = np.linspace(0.0, 60.0, 6001)
    base = 0.2 + np.exp(-0.06 * t) * np.cos(0.8 * t)
    recurrence = np.where(
        t > 30.0,
        0.18 * (1.0 - np.exp(-0.12 * (t - 30.0))) * np.cos(0.8 * t + 0.2),
        0.0,
    )
    response = base + recurrence

    metrics = zonal_flow_response_metrics(
        t,
        response,
        initial_policy="first_abs",
        damping_fit_mode="branchwise_extrema",
        frequency_fit_mode="hilbert_phase",
        fit_window_tmax=30.0,
        peak_fit_max_peaks=4,
    )

    assert metrics.damping_method == "branchwise_extrema"
    assert metrics.frequency_method == "hilbert_phase"
    assert metrics.gam_damping_rate == pytest.approx(0.06, abs=0.01)
    assert metrics.gam_frequency == pytest.approx(0.8, abs=0.05)
    assert metrics.peak_fit_count == 7
    assert metrics.fit_tmax == pytest.approx(30.0, abs=0.1)


def test_zonal_flow_response_metrics_validate_input_and_handle_nonoscillatory_signal() -> (
    None
):
    with pytest.raises(ValueError):
        zonal_flow_response_metrics(np.array([0.0, 1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        zonal_flow_response_metrics(np.array([0.0, 1.0, 2.0]), np.zeros(3))
    for bad in (
        {"initial_policy": "unknown"},
        {"peak_fit_max_peaks": 0},
        {"damping_fit_mode": "unknown"},
        {"frequency_fit_mode": "unknown"},
        {"hilbert_trim_fraction": 0.5},
        {"initial_level_override": 0.0},
    ):
        with pytest.raises(ValueError):
            zonal_flow_response_metrics(np.arange(5.0), np.ones(5), **bad)

    t = np.linspace(0.0, 5.0, 101)
    response = np.exp(-t)
    metrics = zonal_flow_response_metrics(t, response)
    assert np.isnan(metrics.gam_frequency)
    assert np.isnan(metrics.gam_damping_rate)


def test_zonal_flow_response_metrics_rejects_insufficient_finite_samples() -> None:
    with pytest.raises(ValueError, match="four finite samples"):
        zonal_flow_response_metrics(
            np.array([0.0, 1.0, 2.0, 3.0, 4.0]),
            np.array([1.0, np.nan, 0.8, np.nan, 0.6]),
        )


def test_estimate_observed_order_returns_asymptotic_pairwise_orders() -> None:
    step_sizes = np.array([0.4, 0.2, 0.1, 0.05])
    errors = 3.0 * step_sizes**2

    metrics = estimate_observed_order(step_sizes, errors)

    np.testing.assert_allclose(metrics.orders, [2.0, 2.0, 2.0], atol=1.0e-12)
    assert metrics.asymptotic_order == pytest.approx(2.0)

    for steps, errs in (
        ([0.1], [0.01]),
        ([0.2, 0.2], [0.1, 0.025]),
        ([0.2, np.nan], [0.1, 0.025]),
        ([0.2, -0.1], [0.1, 0.025]),
        ([0.2, 0.1], [0.1, 0.0]),
    ):
        with pytest.raises(ValueError):
            estimate_observed_order(np.array(steps), np.array(errs))


def test_observed_order_gate_report_tracks_rate_and_final_error() -> None:
    metrics = estimate_observed_order(
        np.array([0.4, 0.2, 0.1]), 2.0 * np.array([0.4, 0.2, 0.1]) ** 2
    )

    report = observed_order_gate_report(
        metrics,
        case="rk2_manufactured",
        source="closed-form",
        min_asymptotic_order=1.95,
        min_pairwise_order=1.95,
        max_final_error=0.03,
    )

    assert report.passed is True
    assert [gate.metric for gate in report.gates] == [
        "observed_order_deficit",
        "min_pairwise_order_deficit",
        "final_error",
    ]

    failed = observed_order_gate_report(
        metrics,
        case="rk2_manufactured",
        source="closed-form",
        min_asymptotic_order=2.5,
        min_pairwise_order=2.5,
        max_final_error=0.01,
    )
    assert failed.passed is False
    nonmonotone = observed_order_gate_report(
        estimate_observed_order(
            np.array([0.4, 0.2, 0.1]), np.array([0.01, 0.02, 0.002])
        ),
        case="nonmonotone",
        source="synthetic",
        min_asymptotic_order=1.0,
        min_pairwise_order=0.0,
    )
    assert nonmonotone.passed is False

    for bad in (
        {"min_asymptotic_order": -1.0},
        {"min_asymptotic_order": 1.0, "max_final_error": -1.0},
        {"min_asymptotic_order": 1.0, "min_pairwise_order": -1.0},
    ):
        with pytest.raises(ValueError):
            observed_order_gate_report(metrics, case="bad", source="closed-form", **bad)


# ---- from test_benchmark_contracts.py ----


ROOT = REPO_ROOT
MAX_ROOT_BENCHMARK_PAYLOAD_BYTES = 200_000


def _assert_same_parameters(actual, expected):
    for field in fields(actual):
        left, right = getattr(actual, field.name), getattr(expected, field.name)
        if left is None or right is None:
            assert left is right, field.name
        elif isinstance(left, str):
            assert left == right, field.name
        else:
            np.testing.assert_allclose(
                left, right, rtol=1.0e-7, atol=1.0e-9, err_msg=field.name
            )


@pytest.mark.parametrize("rates", [(None, 0.0), (0.0, None), (0.1, 0.2)])
def test_parameter_contract_rejects_optional_and_numeric_mismatches(rates):
    with pytest.raises(AssertionError, match="damp_ends_rate"):
        _assert_same_parameters(*(LinearParams(damp_ends_rate=r) for r in rates))


_NL, _NM = 2, 4


def _transitional_case(relative: str):
    runtime_cfg, raw = load_runtime_from_toml(ROOT / relative)
    geometry = build_runtime_geometry(runtime_cfg)
    grid_full = build_spectral_grid(runtime_cfg.grid)
    ky_index = int(np.argmin(np.abs(np.asarray(grid_full.ky) - 0.3)))
    grid = select_ky_grid(grid_full, ky_index)
    params = build_runtime_linear_params(runtime_cfg, Nm=_NM, geom=geometry)
    return runtime_cfg, raw, geometry, grid, params


def _assert_fixed_step_within_cfl(runtime_cfg, raw, grid, geometry, method, stride):
    time = runtime_cfg.time
    assert not [key for key in raw["time"] if "diffrax" in key]
    assert time.fixed_dt is True
    assert time.method == method
    assert time.sample_stride == stride
    assert raw["run"]["solver"] == "auto"
    steps = round(time.t_max / time.dt)
    assert steps * time.dt == pytest.approx(time.t_max)
    assert steps % time.sample_stride == 0

    cfl_params = build_runtime_linear_params(runtime_cfg, Nm=32, geom=geometry)
    omega_bound = _linear_frequency_bound(grid, geometry, cfl_params, 12, 32)
    cfl_numerator = resolve_cfl_fac(time.method, time.cfl_fac) * float(time.cfl)
    assert time.dt * float(np.sum(omega_bound)) <= cfl_numerator


def _legacy_params(model, geometry, *, scales, damp_ends):
    omega_d_scale, omega_star_scale, rho_star = scales
    return _two_species_params(
        model,
        kpar_scale=float(geometry.gradpar()),
        omega_d_scale=omega_d_scale,
        omega_star_scale=omega_star_scale,
        rho_star=rho_star,
        damp_ends_rate=damp_ends[0],
        damp_ends_widthfrac=damp_ends[1],
        nhermite=_NM,
    )


def _runtime_and_legacy_states(runtime_cfg, grid, geometry):
    modes = dict(ky_index=0, kx_index=0, Nl=_NL, Nm=_NM)
    runtime_state = build_runtime_initial_condition(
        grid, geometry, runtime_cfg, nspecies=2, **modes
    )
    legacy_single = build_benchmark_initial_condition(
        grid, geometry, init_cfg=runtime_cfg.init, **modes
    )
    legacy_state = np.zeros_like(np.asarray(runtime_state))
    legacy_state[1] = np.asarray(legacy_single)
    return runtime_state, legacy_state


def _rhs_pair(runtime_cfg, grid, geometry, runtime_params, legacy_params, states):
    runtime_state, legacy_input = states
    cache = build_linear_cache(grid, geometry, runtime_params, _NL, _NM)
    runtime_rhs, _ = linear_rhs_cached(
        runtime_state,
        cache,
        runtime_params,
        terms=build_runtime_linear_terms(runtime_cfg),
    )
    legacy_rhs, _ = linear_rhs_cached(
        legacy_input, cache, legacy_params, terms=LinearTerms(bpar=0.0)
    )
    return runtime_rhs, legacy_rhs


def _two_species_model(tprim, fprim, mass_ratio, beta) -> SimpleNamespace:
    return SimpleNamespace(
        tprim_i=tprim,
        tprim_e=tprim,
        fprim=fprim,
        Te_over_Ti=1.0,
        mass_ratio=mass_ratio,
        nu_i=0.0,
        nu_e=0.0,
        beta=beta,
    )


def test_runtime_tem_case_matches_transitional_operator_contract() -> None:
    """The canonical runtime case must preserve the established TEM operator."""

    cfg, raw, geometry, grid, runtime_params = _transitional_case(
        "benchmarks/cases/tem_linear.toml"
    )
    _assert_fixed_step_within_cfl(cfg, raw, grid, geometry, "rk2", 20)
    legacy_params = _legacy_params(
        _two_species_model(20.0, 20.0, 370.0, 1.0e-4),
        geometry,
        scales=(TEM_OMEGA_D_SCALE, TEM_OMEGA_STAR_SCALE, TEM_RHO_STAR),
        damp_ends=(0.0, 0.0),
    )
    _assert_same_parameters(runtime_params, legacy_params)

    runtime_state, legacy_state = _runtime_and_legacy_states(cfg, grid, geometry)
    np.testing.assert_allclose(runtime_state, legacy_state, rtol=0.0, atol=1.0e-19)

    runtime_rhs, legacy_rhs = _rhs_pair(
        cfg, grid, geometry, runtime_params, legacy_params, (runtime_state,) * 2
    )
    np.testing.assert_allclose(runtime_rhs, legacy_rhs, rtol=1.0e-6, atol=1.0e-18)


def test_runtime_kinetic_case_matches_transitional_operator_contract() -> None:
    """The canonical kinetic-electron case preserves the executed operator."""

    cfg, raw, geometry, grid, runtime_params = _transitional_case(
        "examples/05_kinetic_electrons/case_full.toml"
    )
    _assert_fixed_step_within_cfl(cfg, raw, grid, geometry, "rk4", 10)
    legacy_params = _legacy_params(
        _two_species_model(2.49, 0.8, 1.0 / 0.00027, 1.0e-5),
        geometry,
        scales=(1.0, 1.0, 1.0),
        damp_ends=(cfg.time.damp_ends_rate, 0.125),
    )
    _assert_same_parameters(runtime_params, legacy_params)

    runtime_state, legacy_state = _runtime_and_legacy_states(cfg, grid, geometry)
    phase_scale = np.vdot(legacy_state, runtime_state) / np.vdot(
        legacy_state, legacy_state
    )
    np.testing.assert_allclose(
        runtime_state, phase_scale * legacy_state, rtol=1.0e-7, atol=1.0e-12
    )

    runtime_rhs, legacy_rhs = _rhs_pair(
        cfg,
        grid,
        geometry,
        runtime_params,
        legacy_params,
        (runtime_state, legacy_state),
    )
    rhs_error = np.linalg.norm(
        np.asarray(runtime_rhs) - phase_scale * np.asarray(legacy_rhs)
    ) / np.linalg.norm(np.asarray(runtime_rhs))
    assert rhs_error < 2.0e-6


def test_runtime_kbm_case_matches_transitional_operator_contract() -> None:
    """The canonical runtime case preserves the established KBM operator."""

    cfg, _raw, geometry, grid, runtime_params = _transitional_case(
        "examples/06_electromagnetic/case_full.toml"
    )
    legacy_params = _legacy_params(
        _two_species_model(2.49, 0.8, 1.0 / 0.00027, cfg.physics.beta),
        geometry,
        scales=(KBM_OMEGA_D_SCALE, KBM_OMEGA_STAR_SCALE, KBM_RHO_STAR),
        damp_ends=(None, 0.125),
    )
    _assert_same_parameters(runtime_params, legacy_params)
    assert build_runtime_linear_terms(cfg).hypercollisions == 1.0

    runtime_state, legacy_state = _runtime_and_legacy_states(cfg, grid, geometry)
    np.testing.assert_allclose(runtime_state, legacy_state, rtol=2.0e-7, atol=1.0e-17)

    runtime_rhs, legacy_rhs = _rhs_pair(
        cfg,
        grid,
        geometry,
        runtime_params,
        legacy_params,
        (runtime_state, legacy_state),
    )
    np.testing.assert_allclose(runtime_rhs, legacy_rhs, rtol=1.0e-6, atol=2.0e-16)


def test_root_benchmark_payload_stays_lightweight() -> None:
    tracked_benchmark_files = [
        ROOT / path
        for path in subprocess.check_output(
            ["git", "ls-files", "benchmarks"],
            cwd=ROOT,
            text=True,
        ).splitlines()
    ]
    assert tracked_benchmark_files
    total_bytes = sum(path.stat().st_size for path in tracked_benchmark_files)
    assert total_bytes <= MAX_ROOT_BENCHMARK_PAYLOAD_BYTES


def _gx_jflr(ell: int, b: jnp.ndarray) -> jnp.ndarray:
    """GX Jflr: exp(-b/2) * (-b/2)^ell / ell!."""

    return (
        jnp.exp(-0.5 * b)
        * ((-0.5 * b) ** ell)
        / jnp.asarray(math.factorial(ell), dtype=b.dtype)
    )


def test_gyroaverage_matches_gx_jflr():
    b = jnp.asarray([0.0, 0.3, 1.0], dtype=jnp.float32)
    Jl = J_l_all(b, l_max=4)
    for ell in range(5):
        expected = _gx_jflr(ell, b)
        assert jnp.allclose(Jl[ell], expected, rtol=1.0e-6, atol=1.0e-7)


def test_single_precision_factorial_matches_stirling_branch():
    m = jnp.asarray([7.0, 8.0, 12.0], dtype=jnp.float32)
    expected = jnp.asarray(
        [
            math.sqrt(2.0 * math.pi * x)
            * (x**x)
            * math.exp(-x)
            * (1.0 + 1.0 / (12.0 * x) + 1.0 / (288.0 * x * x))
            for x in (7.0, 8.0, 12.0)
        ],
        dtype=jnp.float32,
    )
    assert jnp.allclose(
        single_precision_factorial(m), expected, rtol=1.0e-7, atol=1.0e-7
    )


def test_gyroaverage_matches_gx_jflr_stirling_branch():
    b = jnp.asarray([0.3, 1.0, 2.5], dtype=jnp.float32)
    ell = 7
    expected = (
        jnp.exp(-0.5 * b)
        * ((-0.5 * b) ** ell)
        / single_precision_factorial(jnp.asarray(float(ell), dtype=b.dtype))
    )
    Jl = J_l_all(b, l_max=ell)
    assert jnp.allclose(Jl[ell], expected, rtol=1.0e-7, atol=1.0e-8)


def test_salpha_geometry_matches_gx_formulas():
    geom = SAlphaGeometry(
        q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778, B0=1.0, alpha=0.0, drift_scale=1.0
    )
    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)
    shear = geom.s_hat * theta - geom.alpha * jnp.sin(theta)

    bmag = 1.0 / (1.0 + geom.epsilon * jnp.cos(theta))
    bgrad = geom.gradpar() * geom.epsilon * jnp.sin(theta) * bmag
    gds2 = 1.0 + shear * shear
    gds21 = -geom.s_hat * shear
    gds22 = jnp.asarray(geom.s_hat * geom.s_hat, dtype=jnp.float32)
    cv = (jnp.cos(theta) + shear * jnp.sin(theta)) / geom.R0
    gb = cv
    cv0 = (-geom.s_hat * jnp.sin(theta)) / geom.R0
    gb0 = cv0

    bmag_gx = geom.bmag(theta)
    bgrad_gx = geom.bgrad(theta)
    gds2_gx, gds21_gx, gds22_gx = geom.metric_coeffs(theta)
    cv_d, gb_d = geom.drift_components(jnp.asarray([0.1]), jnp.asarray([0.2]), theta)
    cv_d = cv_d[0, 0]
    gb_d = gb_d[0, 0]

    assert jnp.allclose(bmag_gx, bmag, rtol=1.0e-10, atol=1.0e-12)
    assert jnp.allclose(bgrad_gx, bgrad, rtol=1.0e-10, atol=1.0e-12)
    assert jnp.allclose(gds2_gx, gds2, rtol=1.0e-10, atol=1.0e-12)
    assert jnp.allclose(gds21_gx, gds21, rtol=1.0e-10, atol=1.0e-12)
    assert jnp.allclose(gds22_gx, gds22, rtol=1.0e-6, atol=1.0e-8)

    kx0 = jnp.asarray([0.1])
    ky0 = jnp.asarray([0.2])
    kx_hat = kx0 / geom.s_hat
    cv_d_expected = ky0[:, None] * cv + kx_hat[:, None] * cv0
    gb_d_expected = ky0[:, None] * gb + kx_hat[:, None] * gb0
    assert jnp.allclose(cv_d, cv_d_expected[0], rtol=1.0e-10, atol=1.0e-12)
    assert jnp.allclose(gb_d, gb_d_expected[0], rtol=1.0e-10, atol=1.0e-12)

    kperp2 = geom.k_perp2(kx0, ky0, theta)
    bmag_inv = 1.0 / bmag
    shat_inv = 1.0 / geom.s_hat
    gds22_match = jnp.asarray(gds22_gx, dtype=gds2.dtype)
    kperp2_expected = (
        ky0[:, None] * (ky0[:, None] * gds2 + 2.0 * kx0[:, None] * shat_inv * gds21)
        + (kx0[:, None] * shat_inv) ** 2 * gds22_match
    ) * (bmag_inv * bmag_inv)
    # Allow one-ulp level differences from mixed float32/float64 intermediates.
    assert jnp.allclose(kperp2, kperp2_expected[0], rtol=1.0e-8, atol=5.0e-10)


def test_salpha_geometry_kperp2_matches_alternate_formula():
    """Alternate kperp2 convention omits the bmag^{-2} factor."""
    geom = SAlphaGeometry(
        q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778, B0=1.0, alpha=0.0, kperp2_bmag=False
    )
    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)
    shear = geom.s_hat * theta - geom.alpha * jnp.sin(theta)
    gds2 = 1.0 + shear * shear
    gds21 = -geom.s_hat * shear
    gds22 = jnp.asarray(geom.s_hat * geom.s_hat, dtype=jnp.float32)

    kx0 = jnp.asarray([0.1])
    ky0 = jnp.asarray([0.2])
    kx_hat = kx0 / geom.s_hat
    kperp2 = geom.k_perp2(kx0, ky0, theta)
    kperp2_expected = (
        ky0[:, None] * (ky0[:, None] * gds2 + 2.0 * kx_hat[:, None] * gds21)
        + (kx_hat[:, None] ** 2) * gds22
    )
    # Allow one-ulp level differences from mixed float32/float64 intermediates.
    assert jnp.allclose(kperp2, kperp2_expected[0], rtol=1.0e-8, atol=5.0e-10)


def test_hypercollisions_matches_gx_formula():
    Nl, Nm = 6, 12
    G = jnp.ones((1, Nl, Nm, 1, 1, 1), dtype=jnp.complex64)
    ell = jnp.arange(Nl, dtype=jnp.float32)[:, None, None, None, None]
    m = jnp.arange(Nm, dtype=jnp.float32)[None, :, None, None, None]
    vth = jnp.asarray([1.0], dtype=jnp.float32)
    nu_hyper_l = jnp.asarray(0.5, dtype=jnp.float32)
    nu_hyper_m = jnp.asarray(0.5, dtype=jnp.float32)
    nu_hyper_lm = jnp.asarray(0.0, dtype=jnp.float32)
    p_hyper_l = jnp.asarray(6.0, dtype=jnp.float32)
    p_hyper_m = jnp.asarray(6.0, dtype=jnp.float32)
    p_hyper_lm = jnp.asarray(6.0, dtype=jnp.float32)
    nu_hyper = jnp.asarray(0.0, dtype=jnp.float32)
    hyper_ratio = jnp.zeros((Nl, Nm, 1, 1, 1), dtype=jnp.float32)
    ratio_l = (ell / float(Nl)) ** p_hyper_l
    ratio_m = (m / float(Nm)) ** p_hyper_m
    ratio_lm = ((2.0 * ell + m) / (2.0 * float(Nl) + float(Nm))) ** p_hyper_lm
    mask_const = (m > 2.0) | (ell > 1.0)
    mask_kz = jnp.zeros_like(mask_const)
    m_pow = m**p_hyper_m
    m_norm_kz = float(max(Nm - 1, 1))
    m_norm_kz_factor = (p_hyper_m + 0.5) / (m_norm_kz ** (p_hyper_m + 0.5))
    kz = jnp.asarray([0.0], dtype=jnp.float32)
    kpar_scale = jnp.asarray(1.0, dtype=jnp.float32)

    out = hypercollisions_contribution(
        G,
        vth=vth,
        nu_hyper=nu_hyper,
        nu_hyper_l=nu_hyper_l,
        nu_hyper_m=nu_hyper_m,
        nu_hyper_lm=nu_hyper_lm,
        hyper_ratio=hyper_ratio,
        ratio_l=ratio_l,
        ratio_m=ratio_m,
        ratio_lm=ratio_lm,
        mask_const=mask_const,
        mask_kz=mask_kz,
        m_pow=m_pow,
        m_norm_kz_factor=m_norm_kz_factor,
        kz=kz,
        kpar_scale=kpar_scale,
        hypercollisions_const=jnp.asarray(1.0, dtype=jnp.float32),
        hypercollisions_kz=jnp.asarray(0.0, dtype=jnp.float32),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
    )

    l_norm = float(Nl)
    m_norm = float(Nm)
    scaled_nu_l = l_norm * nu_hyper_l
    scaled_nu_m = m_norm * nu_hyper_m
    hyper_term = (
        -vth[:, None, None, None, None, None]
        * (scaled_nu_l * ratio_l + scaled_nu_m * ratio_m)
        - nu_hyper_lm * ratio_lm
    )
    expected = jnp.where(mask_const, hyper_term, 0.0) * G

    assert jnp.allclose(out, expected, rtol=1.0e-6, atol=1.0e-7)


def _f32(value):
    return jnp.asarray(value, dtype=jnp.float32)


def _kz_hyper_kwargs(Nl: int, Nm: int, kz, **overrides) -> dict[str, object]:
    """Hypercollision arguments with only the kz (|d/dz|) channel active."""
    zeros_lm = jnp.zeros((Nl, Nm, 1, 1, 1), dtype=jnp.float32)
    block = (1, Nl, Nm, 1, 1, 1)
    kwargs = dict(
        vth=_f32([1.0]),
        nu_hyper=_f32([0.0]),
        nu_hyper_l=_f32(0.0),
        nu_hyper_m=_f32(1.0),
        nu_hyper_lm=_f32(0.0),
        hyper_ratio=zeros_lm,
        ratio_l=zeros_lm,
        ratio_m=zeros_lm,
        ratio_lm=zeros_lm,
        mask_const=jnp.zeros(block, dtype=bool),
        mask_kz=jnp.ones(block, dtype=bool),
        m_pow=jnp.ones(block, dtype=jnp.float32),
        m_norm_kz_factor=_f32(1.0),
        kz=_f32(kz),
        kpar_scale=_f32(1.0),
        hypercollisions_const=_f32(1.0),
        hypercollisions_kz=_f32(0.0),
        weight=_f32(1.0),
        linked_indices=(jnp.asarray([[0]], dtype=jnp.int32),),
        linked_kz=(_f32(kz),),
        linked_inverse_permutation=jnp.asarray([0], dtype=jnp.int32),
        linked_full_cover=True,
    )
    return kwargs | overrides


_GATHER = dict(
    linked_gather_map=jnp.asarray([0], dtype=jnp.int32),
    linked_gather_mask=jnp.asarray([True], dtype=bool),
    linked_use_gather=True,
)


@pytest.mark.parametrize("linked", [False, True])
def test_kz_hypercollisions_preserve_periodic_fourier_modes(linked):
    Nl, Nm, Nz = 2, 4, 4
    kwargs = _kz_hyper_kwargs(
        Nl,
        Nm,
        [0.0, 1.0, -2.0, -1.0],
        hypercollisions_const=_f32(0.0),
        hypercollisions_kz=_f32(1.0),
    )
    if not linked:
        kwargs.update(linked_indices=(), linked_kz=())

    constant = jnp.ones((1, Nl, Nm, 1, 1, Nz), dtype=jnp.complex64)
    z_varying = constant * jnp.asarray([0.0, 1.0, 0.0, -1.0], dtype=jnp.complex64)

    constant_out = hypercollisions_contribution(constant, **kwargs)
    varying_out = hypercollisions_contribution(z_varying, **kwargs)

    assert jnp.linalg.norm(constant_out) < 1.0e-6
    # |d/dz| exp(i*k*z) = |k| exp(i*k*z), independent of the origin.
    np.testing.assert_allclose(varying_out, -2.3 * z_varying, atol=1e-6)
    shifted_out = hypercollisions_contribution(jnp.roll(z_varying, 1, -1), **kwargs)
    np.testing.assert_allclose(shifted_out, jnp.roll(varying_out, 1, -1), atol=1e-6)
    # Real quadratic loss: JAX's complex cotangent is the conjugate of 2 L G
    # for this self-adjoint Fourier multiplier (constant coefficients here).
    state = z_varying * (1.0 + 0.3j)

    def loss(value):
        return jnp.real(jnp.vdot(value, hypercollisions_contribution(value, **kwargs)))

    np.testing.assert_allclose(
        jax.grad(loss)(state), 2 * jnp.conj(-2.3 * state), rtol=2e-6, atol=1e-6
    )


def test_static_zero_linear_term_guards_skip_expensive_operators(monkeypatch):
    def _fail_streaming(*args, **kwargs):
        raise AssertionError(
            "streaming_ladder_term should not run when streaming weight is zero"
        )

    def _fail_grad(*args, **kwargs):
        raise AssertionError(
            "grad_z_periodic should not run when linked streaming weight is zero"
        )

    monkeypatch.setattr(linear_terms_module, "streaming_ladder_term", _fail_streaming)
    monkeypatch.setattr(linear_terms_module, "grad_z_periodic", _fail_grad)

    G = jnp.ones((1, 2, 3, 1, 1, 4), dtype=jnp.complex64)
    out = streaming_contribution(
        G,
        kz=jnp.ones((4,), dtype=jnp.float32),
        dz=jnp.asarray(1.0, dtype=jnp.float32),
        vth=jnp.asarray([1.0], dtype=jnp.float32),
        sqrt_p=jnp.ones((2, 3, 1, 1, 1), dtype=jnp.float32),
        sqrt_m=jnp.ones((2, 3, 1, 1, 1), dtype=jnp.float32),
        kpar_scale=jnp.asarray(1.0, dtype=jnp.float32),
        weight=jnp.asarray(0.0, dtype=jnp.float32),
    )
    assert jnp.allclose(out, jnp.zeros_like(G))

    field = jnp.zeros((1, 1, 4), dtype=jnp.complex64)
    out_linked = linked_streaming_contribution(
        G,
        phi=field,
        apar=field,
        bpar=field,
        Jl=jnp.ones((1, 2, 1, 1, 4), dtype=jnp.float32),
        JlB=jnp.ones((1, 2, 1, 1, 4), dtype=jnp.float32),
        tz=jnp.asarray([1.0], dtype=jnp.float32),
        vth=jnp.asarray([1.0], dtype=jnp.float32),
        sqrt_p=jnp.ones((2, 3, 1, 1, 1), dtype=jnp.float32),
        sqrt_m=jnp.ones((2, 3, 1, 1, 1), dtype=jnp.float32),
        kpar_scale=jnp.asarray(1.0, dtype=jnp.float32),
        weight=jnp.asarray(0.0, dtype=jnp.float32),
        kz=jnp.ones((4,), dtype=jnp.float32),
        dz=jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert jnp.allclose(out_linked, jnp.zeros_like(G))


def test_disabled_em_fields_match_explicit_zero_arrays_in_streaming_and_diamagnetic():
    G = jnp.arange(1 * 2 * 4 * 2 * 1 * 3, dtype=jnp.float32).reshape(1, 2, 4, 2, 1, 3)
    G = (G + 1j * (G + 1.0)).astype(jnp.complex64) * 1.0e-3
    phi = jnp.ones((2, 1, 3), dtype=jnp.complex64) * (0.2 + 0.1j)
    zero_field = jnp.zeros_like(phi)
    Jl = jnp.ones((1, 2, 2, 1, 3), dtype=jnp.float32)
    JlB = 0.5 * Jl
    tz = jnp.asarray([1.0], dtype=jnp.float32)
    vth = jnp.asarray([1.2], dtype=jnp.float32)
    sqrt_p = jnp.ones((2, 4, 1, 1, 1), dtype=jnp.float32)
    sqrt_m = 0.75 * sqrt_p
    common_streaming = dict(
        G=G,
        phi=phi,
        Jl=Jl,
        JlB=JlB,
        tz=tz,
        vth=vth,
        sqrt_p=sqrt_p,
        sqrt_m=sqrt_m,
        kpar_scale=jnp.asarray(1.0, dtype=jnp.float32),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
        kz=jnp.asarray([0.0, 1.0, -1.0], dtype=jnp.float32),
        dz=jnp.asarray(1.0, dtype=jnp.float32),
    )
    explicit_streaming = linked_streaming_contribution(
        apar=zero_field, bpar=zero_field, **common_streaming
    )
    pruned_streaming = linked_streaming_contribution(
        apar=None, bpar=None, **common_streaming
    )
    assert jnp.allclose(pruned_streaming, explicit_streaming, rtol=1.0e-6, atol=1.0e-7)

    l4 = jnp.arange(2, dtype=jnp.float32)[:, None, None, None]
    common_diamagnetic = dict(
        dG=jnp.zeros_like(G),
        phi=phi,
        Jl=Jl,
        b=jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
        JlB=JlB,
        l4=l4,
        tprim=jnp.asarray([2.0], dtype=jnp.float32),
        fprim=jnp.asarray([0.8], dtype=jnp.float32),
        tz=tz,
        vth=vth,
        omega_star_scale=jnp.asarray(1.0, dtype=jnp.float32),
        ky=jnp.asarray([0.0, 0.3], dtype=jnp.float32),
        imag=jnp.asarray(1j, dtype=jnp.complex64),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
    )
    explicit_diamagnetic = diamagnetic_contribution(
        apar=zero_field, bpar=zero_field, **common_diamagnetic
    )
    pruned_diamagnetic = diamagnetic_contribution(
        apar=None, bpar=None, **common_diamagnetic
    )
    assert jnp.allclose(
        pruned_diamagnetic, explicit_diamagnetic, rtol=1.0e-6, atol=1.0e-7
    )


def test_diamagnetic_drive_populates_only_expected_hermite_modes():
    dG = jnp.zeros((1, 2, 4, 1, 1, 1), dtype=jnp.complex64)
    phi = jnp.ones((1, 1, 1), dtype=jnp.complex64)
    Jl = jnp.ones((1, 2, 1, 1, 1), dtype=jnp.float32)
    JlB = jnp.ones_like(Jl)
    out = diamagnetic_contribution(
        dG,
        phi=phi,
        apar=None,
        bpar=None,
        Jl=Jl,
        b=jnp.zeros((1, 1, 1, 1), dtype=jnp.float32),
        JlB=JlB,
        l4=jnp.arange(2, dtype=jnp.float32)[:, None, None, None],
        tprim=jnp.asarray([2.0], dtype=jnp.float32),
        fprim=jnp.asarray([0.8], dtype=jnp.float32),
        tz=jnp.asarray([1.0], dtype=jnp.float32),
        vth=jnp.asarray([1.0], dtype=jnp.float32),
        omega_star_scale=jnp.asarray(1.0, dtype=jnp.float32),
        ky=jnp.asarray([0.3], dtype=jnp.float32),
        imag=jnp.asarray(1j, dtype=jnp.complex64),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
    )

    mode_norm = jnp.sum(jnp.abs(out), axis=(0, 1, 3, 4, 5))
    assert mode_norm[0] > 0.0
    assert mode_norm[2] > 0.0
    assert jnp.allclose(mode_norm[jnp.asarray([1, 3])], 0.0)


def test_static_zero_damping_guards_return_zero_without_profiles():
    G = jnp.ones((1, 2, 3, 2, 2, 4), dtype=jnp.complex64)

    hyperdiff = hyperdiffusion_contribution(
        G,
        kx=jnp.asarray([], dtype=jnp.float32),
        ky=jnp.asarray([], dtype=jnp.float32),
        dealias_mask=jnp.zeros((0, 0), dtype=bool),
        D_hyper=jnp.asarray(0.0, dtype=jnp.float32),
        p_hyper_kperp=jnp.asarray(2.0, dtype=jnp.float32),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert jnp.allclose(hyperdiff, jnp.zeros_like(G))

    damp = end_damping_contribution(
        G,
        ky=jnp.asarray([0.0, 1.0], dtype=jnp.float32),
        damp_profile=jnp.ones((4,), dtype=jnp.float32),
        linked_damp_profile=jnp.ones((3, 5), dtype=jnp.float32),
        damp_amp=jnp.asarray(0.0, dtype=jnp.float32),
        weight=jnp.asarray(1.0, dtype=jnp.float32),
    )
    assert jnp.allclose(damp, jnp.zeros_like(G))


# ---- from test_benchmarks_helpers.py ----


def _linear_params() -> LinearParams:
    return LinearParams(
        charge_sign=np.array([1.0]),
        mass=np.array([1.0]),
        density=np.array([1.0]),
        temp=np.array([1.0]),
        nu=np.array([0.0]),
        tau_e=1.0,
        vth=np.array([1.0]),
        rho=np.array([1.0]),
        kpar_scale=1.0,
        fprim=np.array([1.0]),
        tprim=np.array([1.0]),
        tprim_e=np.array([1.0]),
        omega_d_scale=1.0,
        omega_star_scale=1.0,
        energy_const=1.0,
        energy_par_coef=1.0,
        energy_perp_coef=1.0,
        nu_hermite=0.0,
        nu_laguerre=0.0,
        rho_star=1.0,
        beta=0.0,
        fapar=0.0,
        apar_beta_scale=0.5,
        ampere_g0_scale=0.5,
        bpar_beta_scale=0.5,
        nu_hyper=1.0,
        nu_hyper_l=0.0,
        nu_hyper_m=0.0,
        nu_hyper_lm=0.0,
        p_hyper=2.0,
        p_hyper_l=2.0,
        p_hyper_m=2.0,
        p_hyper_lm=2.0,
        hypercollisions_const=1.0,
        hypercollisions_kz=0.0,
        D_hyper=0.0,
        p_hyper_kperp=2.0,
        damp_ends_rate=0.0,
        damp_ends_widthfrac=0.0,
        tz=np.array([1.0]),
    )


def test_reference_loaders_return_data() -> None:
    for loader in (
        load_cyclone_reference,
        load_cyclone_reference_kinetic,
        load_kbm_reference,
        load_etg_reference,
    ):
        ref = loader()
        assert ref.ky.size > 0
        assert ref.gamma.shape == ref.omega.shape == ref.ky.shape


def test_checked_in_references_keep_literature_scale_and_sign_conventions() -> None:
    cyclone = load_cyclone_reference()
    kinetic = load_cyclone_reference_kinetic()
    kbm = load_kbm_reference()
    etg = load_etg_reference()

    for ref in (cyclone, kinetic, kbm, etg):
        assert np.all(np.diff(ref.ky) > 0.0)
        assert np.all(np.isfinite(ref.gamma))
        assert np.all(np.isfinite(ref.omega))

    cyclone_peak = int(np.argmax(cyclone.gamma))
    assert cyclone.ky[cyclone_peak] == pytest.approx(0.30000001)
    assert cyclone.gamma[cyclone_peak] == pytest.approx(0.09302951)
    assert np.all(cyclone.gamma > 0.0)
    assert np.all(cyclone.omega > 0.0)

    assert kinetic.ky[0] == pytest.approx(0.1)
    assert np.all(kinetic.gamma > 0.0)
    assert np.all(kinetic.omega > 0.0)

    assert kbm.gamma[np.argmin(np.abs(kbm.ky - 0.2))] == pytest.approx(0.33845928)
    assert np.all(kbm.gamma > 0.0)
    assert np.all(kbm.omega > 0.0)

    assert etg.ky.tolist() == [10.0, 20.0, 30.0]
    assert np.all(etg.gamma > 0.0)
    assert np.all(etg.omega < 0.0)


def test_reference_hypercollision_helpers() -> None:
    params = _apply_reference_hypercollisions(_linear_params(), nhermite=12)
    assert _reference_hypercollision_power(None) == 20.0
    assert _reference_hypercollision_power(1) == 1.0
    assert _reference_hypercollision_power(12) == 6.0
    assert params.nu_hyper == 0.0
    assert params.nu_hyper_m == 1.0
    assert params.hypercollisions_kz == 1.0
    assert params.p_hyper_m == 6.0


def test_initial_gaussian_profiles() -> None:
    init_cfg = InitializationConfig(
        init_field="density",
        init_amp=1.5,
        gaussian_init=True,
        gaussian_width=0.3,
        gaussian_envelope_constant=1.0,
        gaussian_envelope_sine=0.1,
    )
    z = np.linspace(-1.0, 1.0, 5)
    profile = _build_gaussian_profile(z, kx=0.2, ky=0.4, s_hat=0.5, init_cfg=init_cfg)
    assert profile.shape == z.shape
    assert np.max(np.abs(profile)) > 0.0
    with pytest.raises(ValueError):
        _build_gaussian_profile(
            z,
            kx=0.2,
            ky=0.4,
            s_hat=0.5,
            init_cfg=SimpleNamespace(**{**init_cfg.__dict__, "gaussian_width": 0.0}),
        )


def test_build_initial_condition_supports_all_and_invalid_fields() -> None:
    grid = SimpleNamespace(
        kx=np.array([0.0, 0.5]),
        ky=np.array([0.0, 0.4]),
        z=np.linspace(-1.0, 1.0, 5),
    )
    geom = SimpleNamespace(s_hat=0.8)
    init_cfg = InitializationConfig(init_field="all", init_amp=2.0, gaussian_init=False)
    G0 = _build_initial_condition(
        grid, geom, ky_index=[0, 1], kx_index=1, Nl=2, Nm=4, init_cfg=init_cfg
    )
    assert G0.shape == (2, 4, 2, 2, 5)
    assert np.count_nonzero(np.asarray(G0)[:, :, 0, 1, :]) == 0
    assert np.count_nonzero(np.asarray(G0)[:, :, 1, 1, :]) > 0

    too_small = InitializationConfig(
        init_field="qpar", init_amp=1.0, gaussian_init=False
    )
    with pytest.raises(ValueError, match="moment exceeds"):
        _build_initial_condition(
            grid, geom, ky_index=1, kx_index=1, Nl=1, Nm=1, init_cfg=too_small
        )

    bad = InitializationConfig(init_field="banana")
    with pytest.raises(ValueError):
        _build_initial_condition(
            grid, geom, ky_index=1, kx_index=1, Nl=2, Nm=4, init_cfg=bad
        )


def test_build_initial_condition_all_uses_gx_moment_normalization() -> None:
    grid = SimpleNamespace(
        kx=np.array([0.0]),
        ky=np.array([0.0, 0.4]),
        z=np.array([0.0, 1.0]),
    )
    geom = SimpleNamespace(s_hat=0.8)
    base = 2.0 * (1.0 + 1.0j)

    G0 = np.asarray(
        _build_initial_condition(
            grid,
            geom,
            ky_index=[0, 1],
            kx_index=0,
            Nl=2,
            Nm=4,
            init_cfg=InitializationConfig(
                init_field="all",
                init_amp=2.0,
                gaussian_init=False,
            ),
        )
    )

    np.testing.assert_allclose(G0[:, :, 0, 0, :], 0.0)
    np.testing.assert_allclose(G0[0, 0, 1, 0, :], base)
    np.testing.assert_allclose(G0[0, 1, 1, 0, :], base)
    np.testing.assert_allclose(G0[0, 2, 1, 0, :], base / np.sqrt(2.0))
    np.testing.assert_allclose(G0[1, 0, 1, 0, :], base)
    np.testing.assert_allclose(G0[0, 3, 1, 0, :], base / np.sqrt(6.0))
    np.testing.assert_allclose(G0[1, 1, 1, 0, :], base)
    np.testing.assert_allclose(G0[1, 2:, 1, 0, :], 0.0)


def test_build_initial_condition_field_map_and_zonal_mode_safety() -> None:
    grid = SimpleNamespace(
        kx=np.array([0.0]),
        ky=np.array([0.0, 0.4]),
        z=np.linspace(-1.0, 1.0, 3),
    )
    geom = SimpleNamespace(s_hat=0.8)
    expected_moments = {
        "density": (0, 0),
        "upar": (0, 1),
        "tpar": (0, 2),
        "tperp": (1, 0),
        "qpar": (0, 3),
        "qperp": (1, 1),
    }

    for field_name, (l_idx, m_idx) in expected_moments.items():
        G0 = np.asarray(
            _build_initial_condition(
                grid,
                geom,
                ky_index=[0, 1],
                kx_index=0,
                Nl=2,
                Nm=4,
                init_cfg=InitializationConfig(
                    init_field=field_name,
                    init_amp=2.0,
                    gaussian_init=False,
                ),
            )
        )
        assert np.count_nonzero(G0[:, :, 0, 0, :]) == 0
        assert np.count_nonzero(G0[:, :, 1, 0, :]) == grid.z.size
        assert np.count_nonzero(G0[l_idx, m_idx, 1, 0, :]) == grid.z.size
        seeded_slice = G0[:, :, 1, 0, :].copy()
        seeded_slice[l_idx, m_idx, :] = 0.0
        assert np.count_nonzero(seeded_slice) == 0


# ---- analytic benchmarks: GKX against closed-form theory
# Independent closed-form controls and live gyrokinetic zonal solves.

R_OVER_A = 2.77778


def test_closed_forms_reproduce_the_specification() -> None:
    """REPORT.md sections 2.1-2.3 and 2.6, to the digits it prints."""
    assert rosenbluth_hinton(1.4, 0.18) == pytest.approx(0.1192, abs=5e-5)
    assert xiao_catto(1.4, 0.18) == pytest.approx(0.1018, abs=5e-5)
    assert xiao_catto(2.0, 0.2, kappa=3.0, shift=0.04) == pytest.approx(
        0.2396, abs=5e-5
    )
    assert xiao_catto(2.0, 0.2, kappa=1.8, delta=0.4, shift=0.04) == pytest.approx(
        0.1461, abs=5e-5
    )
    assert xiao_catto_short_wavelength(1.0, 0.18, 0.2778) == pytest.approx(
        0.1871, abs=5e-5
    )
    assert xiao_catto_short_wavelength(1.4, 0.18, 0.3889) == pytest.approx(
        0.1068, abs=5e-5
    )
    assert xiao_catto_short_wavelength(1.4, 0.1, 0.7) == pytest.approx(0.0879, abs=5e-5)
    assert xiao_catto_short_wavelength(1.4, 0.1, 0.35) == pytest.approx(
        0.0838, abs=5e-5
    )
    assert sw_gam_formula(1.4) == pytest.approx((2.7376, -0.0632), abs=5e-5)
    assert sw_gam_root(1.4) == pytest.approx((2.8367, -0.0409), abs=5e-5)
    assert sw_gam_root(1.5, krai=0.131) == pytest.approx((2.7738, -0.1316), abs=5e-5)
    assert pkj_beta_mhd(0.786, 1.4, 2.22, 6.89, 6.89) == pytest.approx(
        0.013206, abs=1e-6
    )
    assert cht_alpha_crit(1.0, bracket=(0.5, 0.7)) == pytest.approx(0.6087, abs=2e-3)


@pytest.mark.parametrize("q", [1.0, 1.4, 2.0])
@pytest.mark.parametrize("eps", [0.02, 0.1, 0.18, 0.3])
def test_short_wavelength_formula_limits(q: float, eps: float) -> None:
    """k rho_p -> 0 is the long-wavelength polarization of the same paper, which
    differs from the 082307 formula only by the 1.6 against 1.635 of the leading
    coefficient (1.2% to 2.1% here); eps -> 0 approaches Rosenbluth-Hinton from
    below with the 0.5 sqrt(eps) / 1.6 correction of the eps^2 term; the
    residual rises with k rho_p."""
    f0 = xiao_catto_short_wavelength(q, eps, 0.0)
    assert f0 == pytest.approx(xiao_catto(q, eps), rel=0.025)
    assert f0 < rosenbluth_hinton(q, eps)
    assert xiao_catto_short_wavelength(q, eps, 0.3) > f0
    assert xiao_catto_short_wavelength(q, eps, 1.0) > xiao_catto_short_wavelength(
        q, eps, 0.5
    )
    if eps <= 0.02:
        assert f0 == pytest.approx(rosenbluth_hinton(q, eps), rel=0.5 * 1.1 * eps**0.5)


@pytest.mark.parametrize(
    ("eps", "k_rho_p"), [(0.0, 0.3), (0.31, 0.3), (0.1, 1.01), (0.1, -0.1)]
)
def test_short_wavelength_formula_refuses_outside_its_range(
    eps: float, k_rho_p: float
) -> None:
    """The helper guards eps <= 0.3 and k rho_p <= 1 (the paper's check range)."""
    with pytest.raises(ValueError, match="outside"):
        xiao_catto_short_wavelength(1.4, eps, k_rho_p)


def test_zonal_response_bounded_run() -> None:
    """The ky = 0 path at low resolution: q = 1 (strong GAM damping), Nm = 24.

    Collisionless and without hypercollisions (they erode the residual); the
    free-streaming recurrence spoils the damping fit at this Nm, so only the
    residual and the GAM frequency (5% of the SW root) are gated. The residual
    is compared with Xiao & Catto PoP 13, 102311 (2006) Eqs. (13)-(16) at
    k rho_p = 0.28 (0.1871; the long-wavelength formula of 082307 gives 0.1818).
    The 7% is the low-resolution bound: the Nm = 24 recurrence, since the
    formula's own truncation is about 2%.
    """
    from support.reference_physics import zonal_run

    rec = zonal_run(1.0, 0.18, 0.05, Nm=24, Nz=16, t_max_R0=12.0, dt=0.01)
    residual, omega, _ = fit_zonal_response(rec["t"], rec["phi"])
    k_rho_p = 0.05 * 1.0 / 0.18
    assert residual == pytest.approx(
        xiao_catto_short_wavelength(1.0, 0.18, k_rho_p), rel=0.07
    )
    assert omega == pytest.approx(sw_gam_root(1.0, krai=0.05)[0], rel=0.05)


@pytest.mark.slow
def test_resolved_zonal_response_matches_theory() -> None:
    """Resolved q = 1.4 solve against Xiao & Catto 102311 Eq. (16) (slow).

    k rho_p = 0.39 gives 0.1068 (the long-wavelength formula of 082307 gives
    0.1018). The residual is computed at Nm = 32, 64, 128; the last refinement
    must change it by less than 1% before the 3% is asserted, which is the
    formula's truncation, O(eps^(7/2)) with (k rho_p)^4 = 0.02.

    The setting comes from a scan (float64, fit of residual + damped cosine
    over t >= 2; dt and Nz had no effect, 0.10242 against 0.10242 and 0.10241):
    - Nl = 4, 8, 12, 16 at Nm = 32, t_max = 22 R0: 0.10667, 0.10242, 0.10334,
      0.10325. Nl = 4 is 3% off; Nl >= 8 is converged to 0.9% and 0.1%.
    - t_max = 22 R0 is too short: the GAM amplitude is still 0.1 of phi(0) at
      the end, and the fit moves by 8% with its start time. At Nl = 8 the
      residual is 0.10242 and 0.10231 for Nm = 32 and 64.
    - t_max = 66 R0, Nl = 8, Nz = 16, dt = 5e-3: Nm = 32, 64, 128 give
      0.1131, 0.1084, 0.1088 (last step +0.4%), 1.9% above 0.1068.
    The fit start time still moves the converged value: t >= 8 gives 0.1105
    (+3.5%), t >= 32 gives 0.1079. Without hypercollisions the GAM is damped
    only weakly in this window (fitted gamma -0.008 against the root's -0.041,
    a recurrence of the Hermite ladder), so the damping is not asserted. With
    hypercollisions at Nm = 64 gamma is -0.058 but the residual drops to 0.093.
    The GAM frequency is 5% of the Sugama-Watanabe root.
    """
    from support.reference_physics import zonal_run

    residuals = []
    for nm in (32, 64, 128):
        rec = zonal_run(1.4, 0.18, 0.05, Nm=nm, Nl=8, Nz=16, t_max_R0=66.0, dt=5e-3)
        residuals.append(fit_zonal_response(rec["t"], rec["phi"]))
    sequence = [r[0] for r in residuals]
    assert abs(sequence[2] / sequence[1] - 1.0) < 0.01, sequence
    residual, omega, _ = residuals[-1]
    assert residual == pytest.approx(
        xiao_catto_short_wavelength(1.4, 0.18, 0.05 * 1.4 / 0.18), rel=0.03
    ), sequence
    omega_ref, _ = sw_gam_root(1.4, krai=0.05)
    assert omega == pytest.approx(omega_ref, rel=0.05)


# ---- GKX against GX's shipped reference output ----
# GKX against reference values published by other codes, with no other code run.
#
# GX ships its linear benchmark outputs in its repository (MIT licence). The Miller
# geometry group of ``benchmarks/linear/ITG_cyclone/itg_miller_adiabatic_electrons_correct.out.nc``
# (GX commit ``8c7cbc59``, bitbucket.org/gyrokinetics/gx) is the field-line geometry GX
# solved the circular Miller Cyclone case on: rhoc = 0.5, R0 = R_geo = 2.77778, q = 1.4,
# s_hat = 0.8, ntheta = 32, nperiod = 2 (96 points over theta in [-3 pi, 3 pi)). GKX's
# Miller builder must give the same coefficients; on this geometry GKX's eigenvalues match the
# growth rates of the same file to 5e-4 for k_y rho_i = 0.2 to 0.7 (docs/validation.rst).


# GX values (float32 in the file) at theta = -3 pi, -3 pi/2, -pi/2, 0 (indices 0, 24, 40, 48).
GX_MILLER_GEOMETRY = {
    "bmag_profile": (1.229753, 1.008734, 1.008734, 0.854574),
    "gds2_profile": (59.493164, 19.677504, 1.580387, 0.72549),
    "gds21_profile": (6.154133, 3.491525, 0.611279, 0.0),
    "gds22_profile": (0.652974, 0.652982, 0.652982, 0.652974),
    "cv_profile": (-0.398356, -1.500451, 0.301141, 0.33341),
    "cv0_profile": (0.0, -0.286732, 0.286732, 0.0),
    "jacobian_profile": (1.137435, 1.386654, 1.386654, 1.636796),
}
GX_MILLER_GRADPAR = 0.25790647
GX_SAMPLE_INDEX = (0, 24, 40, 48)


def test_miller_geometry_matches_the_gx_reference_output(tmp_path, monkeypatch) -> None:
    from gkx.workflows.runtime.startup import build_runtime_geometry
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    cfg, _ = load_runtime_from_toml(
        ROOT / "examples/01_linear_tokamak/case_miller.toml"
    )
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=32, nperiod=2))
    geom = build_runtime_geometry(cfg)

    theta = np.asarray(geom.theta, dtype=float)
    assert theta.size == 96
    assert theta[list(GX_SAMPLE_INDEX)] == pytest.approx(
        [-3 * np.pi, -1.5 * np.pi, -0.5 * np.pi, 0.0], abs=1e-6
    )
    assert float(geom.gradpar_value) == pytest.approx(GX_MILLER_GRADPAR, rel=1e-4)
    # GKX and GX differ by at most 2.1e-4 of each profile's maximum (measured over all
    # 96 points); the bound leaves room for float32.
    for name, reference in GX_MILLER_GEOMETRY.items():
        profile = np.asarray(getattr(geom, name), dtype=float)[list(GX_SAMPLE_INDEX)]
        scale = np.max(np.abs(np.asarray(getattr(geom, name), dtype=float)))
        assert np.max(np.abs(profile - np.asarray(reference))) <= 5e-4 * scale, name
    np.testing.assert_allclose(geom.gb_profile, geom.cv_profile)
