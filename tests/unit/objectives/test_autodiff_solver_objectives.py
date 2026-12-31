"""Unit contracts: autodiff solver objectives."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
from support.helpers import requires_paired_solvax
from support.paths import REPO_ROOT

# ---- test_autodiff_validation.py ----

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import solvax

import gkx
import gkx.objectives.autodiff_validation as adv
from gkx.objectives.autodiff_validation import (
    autodiff_finite_difference_report,
    central_finite_difference_jacobian,
    covariance_diagnostics,
    explicit_complex_operator_matrix,
    implicit_eigenpair_observable_sensitivity_report,
    isolated_eigenpair_observable_sensitivity_report,
    isolated_eigenvalue_sensitivity_report,
)
from gkx.config import CycloneBaseCase, GridConfig
from gkx.geometry import SAlphaGeometry
from gkx.geometry.core import ensure_flux_tube_geometry_data
from gkx.core_grid import build_spectral_grid, select_ky_grid
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
)
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.diagnostics import fieldline_quadrature_weights
from gkx.diagnostics.quasilinear_transport import (
    effective_kperp2,
    quasilinear_feature_objective,
)
import sys
from types import SimpleNamespace
import re


requires_solvax_reverse_eigenpair = requires_paired_solvax(
    "eigenpair_reverse", "propagator_eigenpairs"
)


def _actual_linear_rhs_objective_functions():
    """Build the shared physical operator and phase-invariant ITG objective."""

    cfg = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=6, Nz=4, Lx=6.0, Ly=12.0))
    grid = select_ky_grid(build_spectral_grid(cfg.grid), 1)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    state_shape = (2, 1, grid.ky.size, grid.kx.size, grid.z.size)
    base_params = LinearParams(
        fprim=2.2,
        tprim=6.9,
        nu=0.0,
        nu_hyper=0.0,
        hypercollisions_const=0.0,
        hypercollisions_kz=0.0,
        D_hyper=0.0,
        beta=0.0,
        fapar=0.0,
    )
    cache = build_linear_cache(grid, geom, base_params, 2, 1)
    vol_fac, _flux_fac = fieldline_quadrature_weights(geom, grid)
    terms = LinearTerms(
        streaming=1.0,
        mirror=1.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    def params_from_features(x):
        return LinearParams(
            fprim=x[0],
            tprim=x[1],
            nu=0.0,
            nu_hyper=0.0,
            hypercollisions_const=0.0,
            hypercollisions_kz=0.0,
            D_hyper=0.0,
            beta=0.0,
            fapar=0.0,
        )

    def rhs_with_params(state, params):
        return linear_rhs_cached(
            state,
            cache,
            params,
            terms=terms,
            use_jit=False,
            use_custom_vjp=False,
        )

    def matrix_fn(x):
        params = params_from_features(x)
        return explicit_complex_operator_matrix(
            lambda state: rhs_with_params(state, params)[0], state_shape
        )

    def objective_fn(eigenvalue, eigenvector, x):
        params = params_from_features(x)
        state = jnp.reshape(eigenvector, state_shape)
        _rhs, phi = rhs_with_params(state, params)
        kperp_eff = effective_kperp2(phi, cache, vol_fac)
        gamma = jnp.real(eigenvalue)
        return jnp.asarray([gamma, kperp_eff, gamma / jnp.maximum(kperp_eff, 1.0e-12)])

    return matrix_fn, objective_fn


def test_covariance_diagnostics_matches_closed_form_gauss_newton() -> None:
    jac = np.eye(2)
    residual = np.array([2.0e-3, -4.0e-3])

    out = covariance_diagnostics(jac, residual, regularization=0.0)
    sigma2 = float(np.mean(residual**2) + 1.0e-12)

    np.testing.assert_allclose(np.asarray(out["covariance"]), sigma2 * np.eye(2))
    np.testing.assert_allclose(
        np.asarray(out["covariance_std"]), np.sqrt(sigma2) * np.ones(2)
    )
    np.testing.assert_allclose(np.asarray(out["covariance_correlation"]), np.eye(2))
    np.testing.assert_allclose(float(out["uq_ellipse_area_1sigma"]), np.pi * sigma2)
    assert out["sensitivity_map_rank"] == 2
    assert float(out["jacobian_condition_number"]) == 1.0


def test_covariance_diagnostics_flags_rank_deficient_sensitivity_map() -> None:
    jac = np.array([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]])
    residual = np.array([1.0e-3, 2.0e-3, -1.0e-3])

    out = covariance_diagnostics(jac, residual, regularization=1.0e-6)

    assert out["sensitivity_map_rank"] == 1
    assert np.isinf(float(out["jacobian_condition_number"]))
    cov = np.asarray(out["covariance"])
    assert np.allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) >= 0.0)
    assert np.asarray(out["covariance_std"])[1] > np.asarray(out["covariance_std"])[0]


def test_covariance_diagnostics_handles_scalar_and_empty_parameter_maps() -> None:
    scalar = covariance_diagnostics(np.ones((3, 1)), np.array([1.0e-3, -1.0e-3, 0.0]))
    assert scalar["sensitivity_map_rank"] == 1
    assert np.asarray(scalar["covariance"]).shape == (1, 1)
    assert float(scalar["uq_ellipse_area_1sigma"]) == 0.0

    with pytest.raises(ValueError, match="at least one parameter column"):
        covariance_diagnostics(np.empty((2, 0)), np.array([1.0e-3, -1.0e-3]))


def test_covariance_diagnostics_rejects_inconsistent_shapes() -> None:
    with pytest.raises(ValueError):
        covariance_diagnostics(np.ones((2, 2, 1)), np.ones(2))
    with pytest.raises(ValueError):
        covariance_diagnostics(np.ones((2, 2)), np.ones(3))
    with pytest.raises(ValueError):
        covariance_diagnostics(np.ones((2, 2)), np.ones(2), regularization=-1.0)
    with pytest.raises(ValueError, match="jacobian.*finite"):
        covariance_diagnostics(np.asarray([[1.0, np.nan]]), np.ones(1))
    with pytest.raises(ValueError, match="residual.*finite"):
        covariance_diagnostics(np.ones((1, 1)), np.asarray([np.inf]))


def test_autodiff_finite_difference_report_matches_closed_form_jacobian() -> None:
    def fn(x):
        return jnp.asarray([x[0] ** 2 + 3.0 * x[1], x[0] * x[1]])

    p = jnp.asarray([0.4, -0.2])
    report = autodiff_finite_difference_report(
        fn, p, step=1.0e-3, rtol=5.0e-4, atol=5.0e-6
    )
    parallel_report = autodiff_finite_difference_report(
        fn,
        p,
        step=1.0e-3,
        rtol=5.0e-4,
        atol=5.0e-6,
        workers=2,
    )

    assert report["passed"] is True
    assert parallel_report["passed"] is True
    assert parallel_report["finite_difference_parallel"]["requested_workers"] == 2
    jac_ad = np.asarray(report["jacobian_ad"])
    np.testing.assert_allclose(
        jac_ad, np.asarray([[0.8, 3.0], [-0.2, 0.4]]), rtol=1.0e-6
    )
    np.testing.assert_allclose(parallel_report["jacobian_fd"], report["jacobian_fd"])
    assert float(report["tangent_max_abs_error"]) < 1.0e-4


def test_autodiff_report_matches_jvp_and_vjp_on_tiny_analytic_function() -> None:
    def fn(x):
        return jnp.asarray([jnp.sin(x[0]) + x[1] ** 2, x[0] * jnp.exp(x[1])])

    p = jnp.asarray([0.3, -0.4])
    direction = jnp.asarray([0.6, -0.8])
    cotangent = jnp.asarray([1.25, -0.5])

    report = autodiff_finite_difference_report(
        fn,
        p,
        step=1.0e-3,
        rtol=2.0e-3,
        atol=2.0e-5,
        direction=direction,
    )
    _value, jvp_tangent = jax.jvp(fn, (p,), (direction,))
    _value, pullback = jax.vjp(fn, p)
    (vjp_cotangent,) = pullback(cotangent)
    jac_ad = np.asarray(report["jacobian_ad"])
    expected_jac = np.asarray(
        [
            [np.cos(0.3), -0.8],
            [np.exp(-0.4), 0.3 * np.exp(-0.4)],
        ]
    )

    assert report["passed"] is True
    np.testing.assert_allclose(jac_ad, expected_jac, rtol=1.0e-6, atol=1.0e-6)
    np.testing.assert_allclose(
        report["tangent_ad"], jvp_tangent, rtol=1.0e-6, atol=1.0e-6
    )
    np.testing.assert_allclose(
        report["tangent_fd"], jvp_tangent, rtol=2.0e-3, atol=2.0e-5
    )
    np.testing.assert_allclose(
        cotangent @ jac_ad, vjp_cotangent, rtol=1.0e-6, atol=1.0e-6
    )


def test_central_finite_difference_handles_empty_parameter_vector() -> None:
    jac = central_finite_difference_jacobian(
        lambda x: jnp.asarray([1.0, 2.0]), jnp.asarray([])
    )
    assert jac.shape == (2, 0)
    assert jac.dtype == jnp.asarray([]).dtype


def test_finite_difference_report_rejects_invalid_worker_contracts() -> None:
    def fn(x):
        return jnp.asarray([x[0] ** 2])

    with pytest.raises(ValueError, match="step"):
        central_finite_difference_jacobian(fn, jnp.asarray([1.0]), step=0.0)
    with pytest.raises(ValueError, match="workers"):
        autodiff_finite_difference_report(fn, jnp.asarray([1.0]), workers=0)
    with pytest.raises(ValueError, match="parallel_executor"):
        autodiff_finite_difference_report(
            fn, jnp.asarray([1.0]), parallel_executor="mpi"
        )
    with pytest.raises(ValueError, match="thread executor"):
        central_finite_difference_jacobian(
            fn,
            jnp.asarray([1.0, 2.0]),
            workers=2,
            parallel_executor="process",
        )
    with pytest.raises(ValueError, match="direction"):
        autodiff_finite_difference_report(fn, jnp.asarray([1.0]), direction=jnp.ones(2))


def test_quasilinear_feature_objective_derivative_gate() -> None:
    features = jnp.asarray([0.2, 0.8, 1.5])
    report = autodiff_finite_difference_report(
        lambda x: quasilinear_feature_objective(x, csat=0.7),
        features,
        step=1.0e-3,
        rtol=1.0e-4,
        atol=1.0e-5,
    )

    assert report["passed"] is True
    jac = np.asarray(report["jacobian_ad"]).reshape(3)
    expected = np.asarray([0.7 * 1.5 / 0.8, -0.7 * 1.5 * 0.2 / 0.8**2, 0.7 * 0.2 / 0.8])
    np.testing.assert_allclose(jac, expected, rtol=1.0e-6)


def test_quasilinear_sweep_rule_objectives_have_fd_checked_derivatives() -> None:
    features = jnp.asarray([-0.25, 0.8, 1.5])
    for rule in ("linear_weight", "absolute_growth_mixing_length"):
        report = autodiff_finite_difference_report(
            lambda x, rule=rule: quasilinear_feature_objective(x, rule=rule, csat=0.7),
            features,
            step=1.0e-3,
            rtol=2.0e-4,
            atol=1.0e-5,
        )
        assert report["passed"] is True


def test_isolated_eigenvalue_sensitivity_report_tracks_branch_derivatives() -> None:
    def matrix_fn(x):
        return jnp.asarray(
            [
                [0.30 + x[0], 0.02],
                [0.00, -0.40 + 0.50 * x[1]],
            ]
        )

    report = isolated_eigenvalue_sensitivity_report(
        matrix_fn,
        jnp.asarray([0.1, -0.2]),
        step=1.0e-3,
        rtol=1.0e-4,
        atol=1.0e-5,
    )

    assert report["passed"] is True
    assert report["branch_isolated"] is True
    assert report["selected_index"] == 0
    jac = np.asarray(report["jacobian_ad"])
    np.testing.assert_allclose(jac, np.asarray([[1.0, 0.0], [0.0, 0.0]]), rtol=1.0e-6)


def test_actual_linear_rhs_eigenvalue_derivative_gate() -> None:
    """Gate AD through a tiny GKX linear RHS dense fixture."""

    cfg = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=4, Nz=4, Lx=6.0, Ly=6.0))
    grid = select_ky_grid(build_spectral_grid(cfg.grid), 1)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    n_laguerre = 1
    n_hermite = 1
    state_shape = (n_laguerre, n_hermite, grid.ky.size, grid.kx.size, grid.z.size)
    base_params = LinearParams(
        fprim=2.2,
        tprim=6.9,
        nu=0.0,
        nu_hyper=0.0,
        hypercollisions_const=0.0,
        hypercollisions_kz=0.0,
        D_hyper=0.0,
        beta=0.0,
        fapar=0.0,
    )
    cache = build_linear_cache(grid, geom, base_params, n_laguerre, n_hermite)
    terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    def matrix_fn(x):
        params = LinearParams(
            fprim=x[0],
            tprim=x[1],
            nu=0.0,
            nu_hyper=0.0,
            hypercollisions_const=0.0,
            hypercollisions_kz=0.0,
            D_hyper=0.0,
            beta=0.0,
            fapar=0.0,
        )
        return explicit_complex_operator_matrix(
            lambda state: linear_rhs_cached(
                state,
                cache,
                params,
                terms=terms,
                use_jit=False,
                use_custom_vjp=False,
            )[0],
            state_shape,
        )

    report = isolated_eigenvalue_sensitivity_report(
        matrix_fn,
        jnp.asarray([2.2, 6.9]),
        step=1.0e-3,
        rtol=2.0e-2,
        atol=2.0e-4,
        gap_floor=1.0e-6,
    )

    assert report["passed"] is True
    assert report["branch_isolated"] is True
    jac_ad = np.asarray(report["jacobian_ad"])
    jac_fd = np.asarray(report["jacobian_fd"])
    np.testing.assert_allclose(jac_ad, jac_fd, rtol=2.0e-2, atol=2.0e-4)


def test_actual_linear_rhs_branch_objective_derivative_gate() -> None:
    """Gate a phase-invariant reduced quasilinear objective on the RHS branch."""

    matrix_fn, objective_fn = _actual_linear_rhs_objective_functions()

    report = isolated_eigenpair_observable_sensitivity_report(
        matrix_fn,
        objective_fn,
        jnp.asarray([2.2, 6.9]),
        step=1.0e-3,
        rtol=2.5e-2,
        atol=5.0e-4,
        gap_floor=1.0e-6,
    )

    assert report["passed"] is False
    assert report["ad_supported"] is False
    assert report["branch_isolated"] is True
    # jax 0.6 words this "derivatives of eigenvectors are not implemented".
    assert "eigenvectors" in str(report["failure_reason"])


def test_implicit_eigenpair_observable_gate_matches_closed_form_branch() -> None:
    def matrix_fn(x):
        return jnp.asarray(
            [
                [0.7 + x[0] + 0.2j, 0.2 + 0.1j * x[1]],
                [0.0, -0.4 + 0.3 * x[1] - 0.1j],
            ],
            dtype=jnp.complex64,
        )

    def observable_fn(eigenvalue, eigenvector, x):
        norm = jnp.sum(jnp.abs(eigenvector) ** 2)
        participation = jnp.abs(eigenvector[0]) ** 2 / norm
        return jnp.asarray(
            [jnp.real(eigenvalue), jnp.imag(eigenvalue), participation + 0.1 * x[0]]
        )

    report = implicit_eigenpair_observable_sensitivity_report(
        matrix_fn,
        observable_fn,
        jnp.asarray([0.2, -0.1]),
        step=1.0e-3,
        rtol=1.0e-3,
        atol=2.0e-5,
    )

    assert report["passed"] is True
    assert report["ad_supported"] is True
    assert report["sensitivity_method"] == "implicit_left_right_eigenpair"
    assert report["observable_chain_rule"] == "split_eigenpair_and_explicit_parameter"
    jac_impl = np.asarray(report["jacobian_implicit"])
    jac_fd = np.asarray(report["jacobian_fd"])
    np.testing.assert_allclose(jac_impl, jac_fd, rtol=1.0e-3, atol=2.0e-5)


def test_implicit_eigenpair_observable_gate_handles_complex_observables() -> None:
    def matrix_fn(x):
        return jnp.asarray(
            [
                [0.8 + x[0] + 0.1j, 0.05 + 0.03j * x[1]],
                [0.0, -0.2 + 0.2 * x[1] - 0.05j],
            ],
            dtype=jnp.complex64,
        )

    def observable_fn(eigenvalue, eigenvector, x):
        norm = jnp.sum(jnp.abs(eigenvector) ** 2)
        phase_invariant_weight = jnp.abs(eigenvector[0]) ** 2 / norm
        return jnp.asarray([eigenvalue + 0.1 * x[0] + 1j * phase_invariant_weight])

    report = implicit_eigenpair_observable_sensitivity_report(
        matrix_fn,
        observable_fn,
        jnp.asarray([0.1, -0.2]),
        step=1.0e-3,
        rtol=1.0e-3,
        atol=3.0e-5,
    )

    assert report["passed"] is True
    assert report["observable_chain_rule"] == "split_eigenpair_and_explicit_parameter"
    assert np.asarray(report["jacobian_implicit"]).shape == (2, 2)
    np.testing.assert_allclose(
        report["jacobian_implicit"], report["jacobian_fd"], rtol=1.0e-3, atol=3.0e-5
    )


def test_actual_linear_rhs_branch_objective_implicit_derivative_gate() -> None:
    matrix_fn, objective_fn = _actual_linear_rhs_objective_functions()

    report = implicit_eigenpair_observable_sensitivity_report(
        matrix_fn,
        objective_fn,
        jnp.asarray([2.2, 6.9]),
        step=1.0e-3,
        rtol=3.0e-2,
        atol=7.5e-4,
        gap_floor=1.0e-6,
    )

    assert report["passed"] is True
    assert report["branch_isolated"] is True
    assert report["observable_chain_rule"] == "split_eigenpair_and_explicit_parameter"
    jac_impl = np.asarray(report["jacobian_implicit"])
    jac_fd = np.asarray(report["jacobian_fd"])
    np.testing.assert_allclose(jac_impl, jac_fd, rtol=3.0e-2, atol=7.5e-4)


def test_isolated_eigenvalue_sensitivity_report_flags_small_gaps() -> None:
    def matrix_fn(x):
        return jnp.diag(jnp.asarray([x[0], x[0] + 1.0e-9]))

    report = isolated_eigenvalue_sensitivity_report(
        matrix_fn,
        jnp.asarray([0.2]),
        step=1.0e-3,
        gap_floor=1.0e-6,
    )

    assert report["branch_isolated"] is False
    assert report["passed"] is False
    with pytest.raises(ValueError):
        isolated_eigenvalue_sensitivity_report(
            matrix_fn, jnp.asarray([0.2]), selector="index:4"
        )


def test_eigen_sensitivity_reports_validate_selectors_and_scalar_branches() -> None:
    def scalar_matrix_fn(x):
        return jnp.asarray([[0.5 + x[0] + 0.2j * x[1]]], dtype=jnp.complex64)

    value_report = isolated_eigenvalue_sensitivity_report(
        scalar_matrix_fn,
        jnp.asarray([0.1, -0.2]),
        selector="index:0",
        step=1.0e-3,
        rtol=1.0e-3,
        atol=2.0e-5,
    )
    assert value_report["passed"] is True
    assert value_report["eigenvalue_gap"] == float("inf")

    pair_report = isolated_eigenpair_observable_sensitivity_report(
        scalar_matrix_fn,
        lambda eigenvalue, eigenvector, x: jnp.asarray(
            [jnp.real(eigenvalue) + jnp.abs(eigenvector[0]) ** 2]
        ),
        jnp.asarray([0.1, -0.2]),
        selector="index:0",
        step=1.0e-3,
        rtol=1.0e-3,
        atol=2.0e-5,
    )
    assert pair_report["ad_supported"] is False
    assert pair_report["eigenvalue_gap"] == float("inf")

    with pytest.raises(ValueError):
        isolated_eigenvalue_sensitivity_report(scalar_matrix_fn, jnp.asarray([[0.1]]))
    with pytest.raises(ValueError):
        isolated_eigenvalue_sensitivity_report(
            scalar_matrix_fn, jnp.asarray([0.1]), selector="min_abs"
        )
    with pytest.raises(ValueError):
        isolated_eigenpair_observable_sensitivity_report(
            scalar_matrix_fn, lambda *_: jnp.asarray([1.0]), jnp.asarray([[0.1]])
        )
    with pytest.raises(ValueError):
        isolated_eigenpair_observable_sensitivity_report(
            scalar_matrix_fn,
            lambda *_: jnp.asarray([1.0]),
            jnp.asarray([0.1]),
            selector="index:3",
        )


def test_eigen_sensitivity_reports_cover_empty_matrices_and_ad_fallbacks(
    monkeypatch,
) -> None:
    def empty_matrix(x):
        return jnp.zeros((0, 0), dtype=jnp.complex64)

    with pytest.raises(ValueError, match="at least one eigenvalue"):
        isolated_eigenvalue_sensitivity_report(empty_matrix, jnp.asarray([0.1]))
    with pytest.raises(ValueError, match="at least one eigenvalue"):
        isolated_eigenpair_observable_sensitivity_report(
            empty_matrix, lambda *_: jnp.asarray([1.0]), jnp.asarray([0.1])
        )
    with pytest.raises(ValueError, match="at least one eigenvalue"):
        implicit_eigenpair_observable_sensitivity_report(
            empty_matrix, lambda *_: jnp.asarray([1.0]), jnp.asarray([0.1])
        )

    def matrix_fn(x):
        return jnp.asarray([[1.0 + x[0], 0.0], [0.0, -0.5 + x[0]]], dtype=jnp.complex64)

    def raise_not_implemented(*_args, **_kwargs):
        raise NotImplementedError("forced derivative fallback")

    monkeypatch.setattr(adv, "autodiff_finite_difference_report", raise_not_implemented)
    fallback = adv.isolated_eigenvalue_sensitivity_report(matrix_fn, jnp.asarray([0.1]))
    assert fallback["ad_supported"] is False
    assert "forced derivative fallback" in str(fallback["failure_reason"])


def test_isolated_eigenpair_report_realifies_complex_observable(monkeypatch) -> None:
    def matrix_fn(x):
        return jnp.asarray(
            [[1.0 + x[0] + 0.1j, 0.0], [0.0, -0.5 + 0.2j]], dtype=jnp.complex64
        )

    captured = {}

    def fake_fd_report(fn, params, **kwargs):
        values = fn(params)
        captured["values"] = np.asarray(values)
        return {
            "passed": True,
            "step": kwargs["step"],
            "rtol": kwargs["rtol"],
            "atol": kwargs["atol"],
            "max_abs_error": 0.0,
            "max_rel_error": 0.0,
            "tangent_max_abs_error": 0.0,
            "jacobian_ad": [[1.0], [0.0]],
            "jacobian_fd": [[1.0], [0.0]],
            "tangent_ad": [1.0, 0.0],
            "tangent_fd": [1.0, 0.0],
        }

    monkeypatch.setattr(adv, "autodiff_finite_difference_report", fake_fd_report)
    report = adv.isolated_eigenpair_observable_sensitivity_report(
        matrix_fn,
        lambda eigenvalue, eigenvector, x: jnp.asarray(
            [eigenvalue + 0.1j * jnp.abs(eigenvector[0]) ** 2]
        ),
        jnp.asarray([0.2]),
    )

    assert report["passed"] is True
    assert report["ad_supported"] is True
    assert captured["values"].shape == (2,)


def test_implicit_eigenpair_observable_report_validates_inputs() -> None:
    def matrix_fn(x):
        return jnp.asarray([[1.0 + x[0], 0.0], [0.0, -1.0 + x[0]]], dtype=jnp.complex64)

    def observable(eigenvalue, eigenvector, x):
        return jnp.asarray([jnp.real(eigenvalue)])

    with pytest.raises(ValueError):
        implicit_eigenpair_observable_sensitivity_report(
            matrix_fn, observable, jnp.asarray([[0.1]])
        )
    with pytest.raises(ValueError):
        implicit_eigenpair_observable_sensitivity_report(
            lambda x: jnp.ones((2, 3)), observable, jnp.asarray([0.1])
        )
    with pytest.raises(ValueError):
        implicit_eigenpair_observable_sensitivity_report(
            matrix_fn, observable, jnp.asarray([0.1]), selector="min_abs"
        )
    with pytest.raises(ValueError):
        implicit_eigenpair_observable_sensitivity_report(
            matrix_fn, observable, jnp.asarray([0.1]), selector="index:9"
        )


def test_autodiff_finite_difference_report_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        central_finite_difference_jacobian(lambda x: x, jnp.ones((2, 1)))
    with pytest.raises(ValueError):
        central_finite_difference_jacobian(lambda x: x, jnp.ones(2), step=0.0)
    with pytest.raises(ValueError):
        central_finite_difference_jacobian(lambda x: x, jnp.ones(2), workers=0)
    with pytest.raises(ValueError):
        central_finite_difference_jacobian(
            lambda x: x, jnp.ones(2), workers=2, parallel_executor="process"
        )
    with pytest.raises(ValueError):
        autodiff_finite_difference_report(lambda x: x, jnp.ones((2, 1)))
    with pytest.raises(ValueError):
        autodiff_finite_difference_report(
            lambda x: x, jnp.ones(2), direction=jnp.ones(3)
        )
    with pytest.raises(ValueError):
        autodiff_finite_difference_report(lambda x: x, jnp.ones(2), workers=0)
    with pytest.raises(ValueError):
        explicit_complex_operator_matrix(lambda x: x, (0,))
    with pytest.raises(ValueError):
        explicit_complex_operator_matrix(lambda x: jnp.zeros((2,), dtype=x.dtype), (1,))


# ---- test_solver_objective_gradients.py ----

from gkx.geometry import (
    MirrorGeometry,
    SlabGeometry,
    flux_tube_geometry_from_mapping,
    sample_flux_tube_geometry,
)
from gkx.objectives.core import (
    _default_gradient_linear_params,
    _default_gradient_linear_terms,
)
from gkx.objectives import (
    AdaptiveLinearEigensolverConfig,
    SOLVER_OBJECTIVE_NAMES,
    solver_linear_operator_matrix_from_geometry,
    solver_growth_rate_from_geometry,
    solver_objective_vector_from_geometry,
    solver_scalar_objective_from_vector,
)
from gkx.objectives.eigen import (
    dominant_eigenvalue_branch_locality_report,
    dominant_real_eigenvalue,
)


def default_solver_geometry_design_params() -> jnp.ndarray:
    """Return the small two-parameter geometry design vector these tests use."""

    return jnp.asarray([0.05, 0.20], dtype=jnp.float32)


def solver_ready_geometry_mapping(
    params: jnp.ndarray, theta: jnp.ndarray
) -> dict[str, Any]:
    """Map ``[bmag_ripple, curvature_drift_scale]`` onto solver-ready arrays."""

    ripple, drift = jnp.asarray(params)[0], jnp.asarray(params)[1]
    theta_arr = jnp.asarray(theta)
    ones = jnp.ones_like(theta_arr)
    zeros = jnp.zeros_like(theta_arr)
    bmag = 1.0 + ripple * jnp.cos(theta_arr)
    return {
        "theta": theta_arr,
        "gradpar": 0.7 * ones,
        "bmag": bmag,
        "bgrad": -ripple * jnp.sin(theta_arr),
        "gds2": 1.0 + 0.1 * ripple * jnp.cos(theta_arr),
        "gds21": 0.05 * ripple * jnp.sin(theta_arr),
        "gds22": 1.0 + 0.05 * ripple * jnp.cos(theta_arr),
        "cvdrift": drift * jnp.cos(theta_arr),
        "gbdrift": drift * jnp.cos(theta_arr),
        "cvdrift0": zeros,
        "gbdrift0": zeros,
        "jacobian": ones / (0.7 * bmag),
        "grho": ones,
        "q": 1.4,
        "s_hat": 0.0,
        "R0": 1.0,
        "nfp": 1,
    }


def test_solver_objective_vector_from_geometry_is_finite_and_exported() -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 4, endpoint=False)
    geom = flux_tube_geometry_from_mapping(
        solver_ready_geometry_mapping(default_solver_geometry_design_params(), theta),
        validate_finite=False,
    )

    vector = solver_objective_vector_from_geometry(
        geom,
        n_laguerre=1,
        n_hermite=1,
        ny=4,
        selected_ky_index=1,
    )

    assert vector.shape == (len(SOLVER_OBJECTIVE_NAMES),)
    assert np.all(np.isfinite(np.asarray(vector)))
    with pytest.raises(ValueError, match="selected_ky_index"):
        solver_objective_vector_from_geometry(geom, selected_ky_index=99)
    with pytest.raises(ValueError, match="positive"):
        solver_objective_vector_from_geometry(geom, n_laguerre=0)


@pytest.mark.parametrize(
    "kperp_eff2, denominator", [(1.0e-15, 1.0e-12), (4.0e-12, 4.0e-12)]
)
def test_solver_objective_vector_preserves_kperp_floor(
    monkeypatch, kperp_eff2: float, denominator: float
) -> None:
    import gkx.objectives.core as core

    geom = object()
    monkeypatch.setattr(
        core,
        "_solver_geometry_context",
        lambda geom, **_: SimpleNamespace(geometry=geom),
    )
    monkeypatch.setattr(
        core,
        "_dominant_linear_branch",
        lambda _: SimpleNamespace(eigenvalue=jnp.asarray(-0.25)),
    )
    monkeypatch.setattr(
        core,
        "_linear_transport_weights",
        lambda *_: SimpleNamespace(
            kperp_eff2=jnp.asarray(kperp_eff2),
            heat_flux_weight=jnp.asarray(2.0),
            particle_flux_weight=jnp.asarray(0.0),
        ),
    )
    vector = np.asarray(solver_objective_vector_from_geometry(geom))
    values = dict(zip(SOLVER_OBJECTIVE_NAMES, vector, strict=True))
    assert values["kperp_eff2"] == pytest.approx(kperp_eff2, abs=0)
    assert values["mixing_length_heat_flux_proxy"] == pytest.approx(-0.5 / denominator)


def _sparse_direct_geometry(parameter: jnp.ndarray):
    theta = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)
    return flux_tube_geometry_from_mapping(
        solver_ready_geometry_mapping(parameter, theta), validate_finite=False
    )


_SPARSE_DIRECT_GRID = dict(n_laguerre=2, n_hermite=3, ny=4, selected_ky_index=1)


def _sparse_direct_growth(parameter: jnp.ndarray, **kwargs) -> jnp.ndarray:
    return solver_growth_rate_from_geometry(
        _sparse_direct_geometry(parameter), **_SPARSE_DIRECT_GRID, **kwargs
    )


def test_sparse_direct_growth_rate_rejects_bad_selection() -> None:
    base = jnp.asarray([0.05, 0.20])
    with pytest.raises(ValueError, match="requires a shift"):
        _sparse_direct_growth(base, eigensolver="sparse-direct")
    with pytest.raises(ValueError, match="eigensolver must be"):
        _sparse_direct_growth(base, eigensolver="arnoldi")


@requires_paired_solvax("sparse_eigenvalue", "csr_data_from_products")
def test_sparse_direct_growth_rate_matches_dense_value_and_gradient() -> None:
    """One shifted host factor gives the dense growth rate and its gradient."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("the 1e-8 agreement gate is a float64 gate")
    base = jnp.asarray([0.05, 0.20])
    dense_value, dense_grad = jax.value_and_grad(_sparse_direct_growth)(base)
    spectrum = np.linalg.eigvals(
        np.asarray(
            solver_linear_operator_matrix_from_geometry(
                _sparse_direct_geometry(base), **_SPARSE_DIRECT_GRID
            )
        )
    )
    top = spectrum[np.argmax(spectrum.real)]
    shift = complex(round(top.real, 2), round(top.imag, 2))

    def sparse(parameter):
        return _sparse_direct_growth(
            parameter, eigensolver="sparse-direct", shift=shift
        )

    value, grad = jax.value_and_grad(sparse)(base)
    np.testing.assert_allclose(value, dense_value, rtol=1e-10)
    np.testing.assert_allclose(grad, dense_grad, rtol=1e-8, atol=1e-12)


def _central_difference_jacobian(function, base: jnp.ndarray, step: float):
    eye = jnp.eye(int(base.size), dtype=base.dtype)
    columns = [
        (function(base + step * row) - function(base - step * row)) / (2.0 * step)
        for row in eye
    ]
    return np.stack([np.asarray(column) for column in columns], axis=-1)


@requires_solvax_reverse_eigenpair
def test_adaptive_solver_objective_matches_dense_and_implicit_gradient() -> None:
    """The matrix-free primal and bordered tangent must preserve QL observables."""

    dtype = jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32
    step = 2.0e-5 if dtype == jnp.float64 else 2.0e-3
    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False, dtype=dtype)
    base = jnp.asarray([0.05, 0.20], dtype=dtype)
    direction = jnp.asarray([0.3, -0.2], dtype=dtype)
    weights = jnp.asarray([1.0, 0.2, 0.1, 0.05, 0.0, 0.01], dtype=dtype)

    def objective_vector(
        parameter: jnp.ndarray,
        *,
        eigensolver: str,
        adaptive_config: AdaptiveLinearEigensolverConfig | None = None,
    ) -> jnp.ndarray:
        geom = flux_tube_geometry_from_mapping(
            solver_ready_geometry_mapping(parameter, theta),
            validate_finite=False,
        )
        return solver_objective_vector_from_geometry(
            geom,
            n_laguerre=2,
            n_hermite=1,
            ny=4,
            selected_ky_index=1,
            eigensolver=eigensolver,  # type: ignore[arg-type]
            adaptive_config=adaptive_config,
        )

    dense = objective_vector(base, eigensolver="dense")
    adaptive = objective_vector(base, eigensolver="adaptive-propagator")
    np.testing.assert_allclose(
        np.asarray(adaptive),
        np.asarray(dense),
        rtol=2.0e-8 if dtype == jnp.float64 else 2.0e-3,
        atol=2.0e-9 if dtype == jnp.float64 else 2.0e-4,
    )
    exponential_config = None
    if callable(getattr(solvax, "exponential_eigenpairs", None)):
        exponential_config = AdaptiveLinearEigensolverConfig(
            krylov_dim=15,
            restart_krylov_dim=12,
            candidate_count=2,
            max_restarts=1,
            tolerance=1.0e-9 if dtype == jnp.float64 else 2.0e-4,
            exponential_krylov_dim=16,
            exponential_horizon=10.0,
            adjoint_krylov_dim=15,
            sensitivity_solver="gmres",
        )
        exponential = objective_vector(
            base,
            eigensolver="adaptive-propagator",
            adaptive_config=exponential_config,
        )
        np.testing.assert_allclose(
            np.asarray(exponential),
            np.asarray(dense),
            rtol=2.0e-8 if dtype == jnp.float64 else 2.0e-3,
            atol=2.0e-9 if dtype == jnp.float64 else 2.0e-4,
        )

    def scalar(offset: jnp.ndarray) -> jnp.ndarray:
        return jnp.vdot(
            weights,
            objective_vector(
                base + offset * direction,
                eigensolver="adaptive-propagator",
            ),
        )

    implicit = float(jax.grad(scalar)(jnp.asarray(0.0, dtype=dtype)))
    finite_difference = float(
        (
            scalar(jnp.asarray(step, dtype=dtype))
            - scalar(jnp.asarray(-step, dtype=dtype))
        )
        / (2.0 * step)
    )
    assert implicit == pytest.approx(
        finite_difference,
        rel=2.0e-5 if dtype == jnp.float64 else 2.0e-2,
        abs=2.0e-7 if dtype == jnp.float64 else 2.0e-3,
    )

    if exponential_config is not None:

        def exponential_scalar(offset: jnp.ndarray) -> jnp.ndarray:
            return jnp.vdot(
                weights,
                objective_vector(
                    base + offset * direction,
                    eigensolver="adaptive-propagator",
                    adaptive_config=exponential_config,
                ),
            )

        exponential_gradient = float(
            jax.grad(exponential_scalar)(jnp.asarray(0.0, dtype=dtype))
        )
        assert exponential_gradient == pytest.approx(
            implicit,
            rel=2.0e-5 if dtype == jnp.float64 else 2.0e-2,
            abs=2.0e-7 if dtype == jnp.float64 else 2.0e-3,
        )


def test_solver_scalar_objective_selector_aliases_and_errors() -> None:
    vector = jnp.asarray([1.0, -0.5, 2.0, 3.0, 4.0, 5.0])

    assert float(
        solver_scalar_objective_from_vector(vector, "growth")
    ) == pytest.approx(1.0)
    assert float(solver_scalar_objective_from_vector(vector, "gamma")) == pytest.approx(
        1.0
    )
    assert float(
        solver_scalar_objective_from_vector(vector, "frequency")
    ) == pytest.approx(-0.5)
    assert float(
        solver_scalar_objective_from_vector(vector, "quasilinear_flux")
    ) == pytest.approx(5.0)
    with pytest.raises(ValueError, match="unknown solver objective"):
        solver_scalar_objective_from_vector(vector, "bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length"):
        solver_scalar_objective_from_vector(jnp.ones(2), "growth")


def test_dominant_real_eigenvalue_both_modes_match_finite_difference() -> None:
    x64_enabled = bool(jax.config.read("jax_enable_x64"))
    dtype = jnp.float64 if x64_enabled else jnp.float32
    step = 1.0e-5 if x64_enabled else 2.0e-3
    rtol = 1.0e-4 if x64_enabled else 5.0e-2
    atol = 1.0e-6 if x64_enabled else 5.0e-4
    params = jnp.asarray([0.3, -0.2, 0.5, 0.1, 0.7], dtype=dtype)

    def matrix_from_params(x: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(
            [
                [1.0 + 0.2j * x[0], x[0] + 1j * x[1], 0.1 + 0.2j * x[4]],
                [0.2 * x[2] - 0.1j, -0.3 + 0.4j * x[3], 0.05 + 0.1j * x[1]],
                [0.01 + x[4], -0.2j * x[2], 0.2 + 0.3j],
            ],
            dtype=jnp.complex128 if x64_enabled else jnp.complex64,
        )

    def objective(x: jnp.ndarray) -> jnp.ndarray:
        return dominant_real_eigenvalue(matrix_from_params(x))

    grad_ad = np.asarray(jax.grad(objective)(params), dtype=float)
    grad_fd = _central_difference_jacobian(objective, params, step)

    np.testing.assert_allclose(jax.jacfwd(objective)(params), grad_ad, rtol=rtol)
    assert np.all(np.isfinite(grad_ad))
    np.testing.assert_allclose(grad_ad, np.asarray(grad_fd), rtol=rtol, atol=atol)


def test_dominant_real_eigenvalue_validates_shape_and_casts_real_matrices() -> None:
    assert float(
        dominant_real_eigenvalue(jnp.diag(jnp.asarray([1.0, 2.0])))
    ) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="matrix must be square"):
        dominant_real_eigenvalue(jnp.ones((2, 3)))


def test_dominant_eigenvalue_branch_locality_report_accepts_isolated_branch() -> None:
    base = jnp.diag(jnp.asarray([1.0 + 0.2j, 0.5 - 0.1j, -0.2 + 0.0j]))
    plus = jnp.diag(jnp.asarray([1.02 + 0.21j, 0.48 - 0.1j, -0.2 + 0.0j]))
    minus = jnp.diag(jnp.asarray([0.98 + 0.19j, 0.52 - 0.1j, -0.2 + 0.0j]))

    report = dominant_eigenvalue_branch_locality_report(
        base,
        plus,
        minus,
        step=1.0e-2,
        gap_floor=1.0e-3,
    )

    assert report["passed"] is True
    assert report["classification"] == "dominant_branch_locally_consistent"
    assert report["base_selected_index"] == 0
    assert report["dominant_growth_fd_slope"] == pytest.approx(2.0)
    assert report["nearest_branch_growth_fd_slope"] == pytest.approx(2.0)
    assert report["slope_relative_difference"] == pytest.approx(0.0)
    assert all(row["dominant_matches_nearest"] for row in report["branch_rows"])


def test_dominant_eigenvalue_branch_locality_report_rejects_branch_switch_fd() -> None:
    base = jnp.diag(jnp.asarray([1.0 + 0.0j, 0.8 + 0.0j, -0.1 + 0.0j]))
    plus = jnp.diag(jnp.asarray([0.92 + 0.0j, 1.12 + 0.0j, -0.1 + 0.0j]))
    minus = jnp.diag(jnp.asarray([1.08 + 0.0j, 0.7 + 0.0j, -0.1 + 0.0j]))

    report = dominant_eigenvalue_branch_locality_report(
        base,
        plus,
        minus,
        step=1.0e-2,
        gap_floor=1.0e-3,
    )

    assert report["passed"] is False
    assert report["classification"] == "dominant_branch_differs_from_nearest_branch"
    assert report["dominant_growth_fd_slope"] == pytest.approx(2.0)
    assert report["nearest_branch_growth_fd_slope"] == pytest.approx(-8.0)
    assert report["slope_relative_difference"] > 1.0
    branch_rows = list(report["branch_rows"])
    assert branch_rows[0]["side"] == "minus"
    assert branch_rows[0]["dominant_matches_nearest"] is True
    assert branch_rows[1]["side"] == "plus"
    assert branch_rows[1]["dominant_matches_nearest"] is False
    assert "do not use dominant-growth finite differences" in str(report["next_action"])

    with pytest.raises(ValueError, match="positive"):
        dominant_eigenvalue_branch_locality_report(base, plus, minus, step=0.0)
    with pytest.raises(ValueError, match="same eigenvalue count"):
        dominant_eigenvalue_branch_locality_report(
            base,
            jnp.diag(jnp.asarray([1.0, 2.0])),
            minus,
            step=1.0e-2,
        )


def test_solver_growth_rate_from_geometry_has_finite_fd_checked_gradient() -> None:
    x64_enabled = bool(jax.config.read("jax_enable_x64"))
    dtype = jnp.float64 if x64_enabled else jnp.float32
    step = 2.0e-4 if x64_enabled else 2.0e-3
    rtol = 5.0e-2 if x64_enabled else 2.0e-1
    atol = 2.0e-4 if x64_enabled else 2.0e-3
    params = default_solver_geometry_design_params().astype(dtype)
    theta = jnp.linspace(-jnp.pi, jnp.pi, 4, endpoint=False, dtype=dtype)

    def objective(x: jnp.ndarray) -> jnp.ndarray:
        geom = flux_tube_geometry_from_mapping(
            solver_ready_geometry_mapping(x, theta),
            source_model="solver_growth_custom_vjp_gate",
            validate_finite=False,
        )
        return solver_growth_rate_from_geometry(
            geom,
            n_laguerre=1,
            n_hermite=1,
            ny=4,
            selected_ky_index=1,
        )

    grad_ad = np.asarray(jax.grad(objective)(params), dtype=float)
    eye = jnp.eye(int(params.size), dtype=params.dtype)
    grad_fd = []
    for index in range(int(params.size)):
        plus = objective(params + step * eye[index])
        minus = objective(params - step * eye[index])
        grad_fd.append(float((plus - minus) / (2.0 * step)))

    assert np.all(np.isfinite(grad_ad))
    np.testing.assert_allclose(grad_ad, np.asarray(grad_fd), rtol=rtol, atol=atol)


_ANALYTIC_GRID = dict(nx=1, ny=4, lx=6.0, ly=12.0, selected_ky_index=1)


def _analytic_theta() -> jnp.ndarray:
    grid = GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0)
    return build_spectral_grid(grid).z


def _central_difference_convergence(objective, x0) -> tuple[np.ndarray, list]:
    """Reverse-mode gradient and its relative error against central differences.

    Steps are ``rel * max(|x_i|, 1)`` for ``rel`` = 1e-3 and 1e-4; a second-order
    difference should move about 100x closer to the gradient between them.
    """

    objective = jax.jit(objective)
    grad = np.asarray(jax.jit(jax.grad(objective))(x0))
    errors = []
    for rel in (1.0e-3, 1.0e-4):
        fd = []
        for index in range(int(x0.size)):
            step = rel * max(abs(float(x0[index])), 1.0)
            shift = jnp.zeros_like(x0).at[index].set(step)
            fd.append(float(objective(x0 + shift) - objective(x0 - shift)) / (2 * step))
        errors.append(np.abs(grad - np.asarray(fd)) / np.abs(np.asarray(fd)))
    return grad, errors


def _assert_second_order_agreement(errors, tol: float = 1.0e-5) -> None:
    coarse, fine = errors
    assert np.all(fine < tol), (coarse, fine)
    # Truncation error falls ~100x per 10x smaller step, until round-off.
    assert np.all((coarse > 30.0 * fine) | (coarse < 1.0e-9)), (coarse, fine)


def test_salpha_parameters_have_fd_checked_growth_rate_gradient() -> None:
    """jax.grad reaches q, s_hat and epsilon through SAlphaGeometry.

    ``params_linear`` is left at its default, so ``kpar_scale = 1/(q R0)`` is
    traced too; that is the extra q dependence the fixed-params case lacks.
    """

    with jax.enable_x64(True):
        theta = _analytic_theta()

        def growth(x):
            geom = sample_flux_tube_geometry(
                SAlphaGeometry(q=x[0], s_hat=x[1], epsilon=x[2], R0=2.77778), theta
            )
            return solver_growth_rate_from_geometry(
                geom, n_laguerre=2, n_hermite=3, **_ANALYTIC_GRID
            )

        grad, errors = _central_difference_convergence(
            growth, jnp.asarray([1.4, 0.8, 0.18])
        )
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    _assert_second_order_agreement(errors)


def test_three_turn_tube_has_fd_checked_growth_rate_gradient() -> None:
    """jax.grad through an s-alpha tube of three poloidal turns (npol = 3)."""

    with jax.enable_x64(True):
        theta = build_spectral_grid(
            GridConfig(
                Nx=1, Ny=4, Nz=24, Lx=6.0, Ly=12.0, z_min=-3 * np.pi, z_max=3 * np.pi
            )
        ).z

        def growth(x):
            geom = sample_flux_tube_geometry(
                SAlphaGeometry(q=x[0], s_hat=x[1], epsilon=x[2], R0=2.77778), theta
            )
            return solver_growth_rate_from_geometry(
                geom, n_laguerre=2, n_hermite=3, npol=3, **_ANALYTIC_GRID
            )

        grad, errors = _central_difference_convergence(
            growth, jnp.asarray([1.4, 0.8, 0.18])
        )
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    # s_hat theta reaches 3 pi: the s_hat difference is 6e-4 off at step 1e-4,
    # down 93x from 1e-3, so the bound is looser and the second-order drop decides
    _assert_second_order_agreement(errors, tol=1.0e-3)


def test_one_turn_default_builds_the_same_grid_as_before() -> None:
    geom = sample_flux_tube_geometry(
        SAlphaGeometry.from_config(CycloneBaseCase().geometry), _analytic_theta()
    )
    one_turn = select_ky_grid(
        build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0)), 1
    )
    kw = dict(n_laguerre=2, n_hermite=3)
    np.testing.assert_array_equal(
        solver_objective_vector_from_geometry(geom, npol=1, **kw),
        solver_objective_vector_from_geometry(geom, spectral_grid=one_turn, **kw),
    )


def _cyclone_deck_context(turns: int, n_laguerre: int, n_hermite: int) -> Any:
    """The Cyclone benchmark deck (Miller, linked, end damping) on ``turns`` turns."""

    from gkx.workflows.linear import _prepare_linear_runtime_context
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    path = REPO_ROOT / "benchmarks/cases/cyclone_miller_linear.toml"
    cfg, _ = load_runtime_from_toml(path)
    grid = replace(cfg.grid, nperiod=(turns + 1) // 2, ntheta=16, Nz=16 * turns)
    return _prepare_linear_runtime_context(
        replace(cfg, grid=grid),
        ky_target=0.3,
        n_laguerre=n_laguerre,
        n_hermite=n_hermite,
        solver="krylov",
        fit_signal="phi",
        return_state=False,
        initial_state=None,
        status_callback=None,
    )


def test_three_periodic_turns_reproduce_the_cyclone_deck_growth_rate() -> None:
    """On one periodic turn the extended Cyclone ITG mode at k_y = 0.3 reconnects to
    itself; three periodic turns (npol = 3) give the growth rate of the deck's
    three-turn linked tube with end damping. Same geometry and resolution (4 x 6,
    16 points per turn, dense eigenvalue); measured +0.05 % at npol = 3 and +11.8 %
    on one turn."""

    kw = dict(n_laguerre=4, n_hermite=6)
    deck = _cyclone_deck_context(3, **kw)
    reference = solver_growth_rate_from_geometry(
        deck.geom,
        spectral_grid=deck.grid,
        selected_ky_index=0,
        params_linear=deck.params,
        terms=deck.terms,
        **kw,
    )
    tube = dict(selected_ky_index=3, nx=1, ny=24, lx=62.8, ly=62.8, **kw)
    three = solver_growth_rate_from_geometry(deck.geom, npol=3, **tube)
    one = solver_growth_rate_from_geometry(
        _cyclone_deck_context(1, **kw).geom, npol=1, **tube
    )
    assert abs(float(three / reference) - 1.0) < 5.0e-3, (three, reference)
    assert float(one / reference) - 1.0 > 0.08, (one, reference)


def test_traced_gradpar_mapping_default_params_gradient() -> None:
    """``params_linear=None`` builds ``kpar_scale`` from a traced mapping gradpar."""

    with jax.enable_x64(True):
        theta = _analytic_theta()

        def growth(x):
            q = x[0]
            salpha = SAlphaGeometry(q=q, s_hat=0.8, epsilon=0.18, R0=2.77778)
            gds2, gds21, gds22 = salpha.metric_coeffs(theta)
            cv, gb, cv0, gb0 = salpha.drift_coeffs(theta)
            bmag = salpha.bmag(theta)
            gradpar = jnp.ones_like(theta) / (q * 2.77778)
            mapping = {
                "theta": theta, "gradpar": gradpar, "bmag": bmag,
                "bgrad": gradpar * 0.18 * jnp.sin(theta) * bmag,
                "gds2": gds2, "gds21": gds21, "gds22": gds22,
                "cvdrift": cv, "gbdrift": gb, "cvdrift0": cv0, "gbdrift0": gb0,
                "jacobian": 1.0 / (gradpar * bmag), "grho": jnp.ones_like(theta),
                "q": q, "s_hat": 0.8, "epsilon": 0.18, "R0": 2.77778, "nfp": 1,
            }  # fmt: skip
            geom = flux_tube_geometry_from_mapping(
                mapping, source_model="s-alpha", validate_finite=False
            )
            return solver_growth_rate_from_geometry(
                geom, n_laguerre=2, n_hermite=3, **_ANALYTIC_GRID
            )

        _, errors = _central_difference_convergence(growth, jnp.asarray([1.4]))
    _assert_second_order_agreement(errors)


def test_mirror_parameters_have_fd_checked_growth_rate_gradient() -> None:
    """jax.grad reaches mirror_ratio, z0 and rhoc through MirrorGeometry."""

    with jax.enable_x64(True):
        theta = _analytic_theta()

        def growth(x):
            geom = sample_flux_tube_geometry(
                MirrorGeometry(mirror_ratio=x[0], z0=x[1], rhoc=x[2]), theta
            )
            return solver_growth_rate_from_geometry(
                geom, n_laguerre=2, n_hermite=3, **_ANALYTIC_GRID
            )

        grad, errors = _central_difference_convergence(
            growth, jnp.asarray([4.0, 1.0, 0.5])
        )
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    _assert_second_order_agreement(errors)


def test_slab_shear_has_fd_checked_growth_rate_gradient() -> None:
    """jax.grad reaches SlabGeometry.s_hat (z0 is static pytree metadata)."""

    with jax.enable_x64(True):
        theta = _analytic_theta()
        params = replace(_default_gradient_linear_params(), tprim=10.0, fprim=0.0)

        def growth(x):
            geom = sample_flux_tube_geometry(SlabGeometry(s_hat=x[0]), theta)
            return solver_growth_rate_from_geometry(
                geom,
                params_linear=params,
                n_laguerre=2,
                n_hermite=6,
                **_ANALYTIC_GRID,
            )

        grad, errors = _central_difference_convergence(growth, jnp.asarray([0.8]))
    assert np.isfinite(grad[0]) and grad[0] != 0.0
    _assert_second_order_agreement(errors)


def test_summed_ky_growth_rate_forward_gradient_and_descent_step() -> None:
    """The objective of examples/10_vmex_optimization on a two-parameter geometry.

    The forward-mode gradient of a growth rate summed over two ky matches central
    differences, and one normalized gradient step lowers the sum.
    """

    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)

    def objective(x: jnp.ndarray) -> jnp.ndarray:
        geom = flux_tube_geometry_from_mapping(
            solver_ready_geometry_mapping(x, theta), validate_finite=False
        )
        return sum(
            solver_growth_rate_from_geometry(
                geom, n_laguerre=2, n_hermite=3, ny=6, selected_ky_index=k
            )
            for k in (1, 2)
        )

    x = default_solver_geometry_design_params()
    value = objective(x)
    grad = np.asarray(jax.jacfwd(objective)(x))
    # ky index 2 is near marginal and curved in the drift scale: at 1e-2 the
    # central difference is off by 87% (0.0041 vs 0.0310); it converges to the
    # forward-mode value as 1e-3 -> 1e-4 (0.03076, 0.03100).
    step = 1.0e-3
    fd = [
        float(objective(x + step * e) - objective(x - step * e)) / (2 * step)
        for e in jnp.eye(2, dtype=x.dtype)
    ]
    np.testing.assert_allclose(grad, fd, rtol=5.0e-2, atol=1.0e-3)
    assert float(objective(x - 0.05 * grad / np.linalg.norm(grad))) < float(value)


def test_solver_linear_operator_matrix_matches_growth_rate_path() -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 4, endpoint=False)
    geom = flux_tube_geometry_from_mapping(
        solver_ready_geometry_mapping(default_solver_geometry_design_params(), theta),
        validate_finite=False,
    )

    matrix = solver_linear_operator_matrix_from_geometry(
        geom,
        n_laguerre=1,
        n_hermite=1,
        ny=4,
        selected_ky_index=1,
    )
    growth = solver_growth_rate_from_geometry(
        geom,
        n_laguerre=1,
        n_hermite=1,
        ny=4,
        selected_ky_index=1,
    )

    assert matrix.shape == (4, 4)
    assert np.all(np.isfinite(np.asarray(matrix)))
    assert float(
        np.max(np.real(np.linalg.eigvals(np.asarray(matrix))))
    ) == pytest.approx(float(growth))


def test_solver_growth_rate_from_geometry_validates_small_grid_contracts() -> None:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 4, endpoint=False)
    geom = flux_tube_geometry_from_mapping(
        solver_ready_geometry_mapping(default_solver_geometry_design_params(), theta),
        source_model="solver_growth_contract_gate",
        validate_finite=False,
    )

    with pytest.raises(ValueError, match="positive"):
        solver_growth_rate_from_geometry(geom, n_laguerre=0)
    with pytest.raises(ValueError, match="selected_ky_index"):
        solver_growth_rate_from_geometry(geom, ny=4, selected_ky_index=99)

    class EmptyThetaGeometry:
        theta = jnp.asarray([])

    with pytest.raises(ValueError, match="at least one theta"):
        solver_growth_rate_from_geometry(EmptyThetaGeometry())


# ---- test_stellarator_objective_portfolio.py ----


from gkx.objectives.vmec_transport import (
    aggregate_objective_portfolio,
    portfolio_objective_weight_vector,
    portfolio_sample_weight_tensor,
    validate_objective_portfolio_contract,
)


def test_weighted_objective_portfolio_matches_manual_reduction() -> None:
    rows = jnp.arange(1.0, 1.0 + 2 * 2 * 2 * 3, dtype=jnp.float32).reshape((2, 2, 2, 3))
    surface_weights = jnp.asarray([2.0, 1.0])
    alpha_weights = jnp.asarray([1.0, 3.0])
    ky_weights = jnp.asarray([1.0, 2.0])
    objective_weights = jnp.asarray([0.5, 1.5, 1.0])

    value = aggregate_objective_portfolio(
        rows,
        surface_weights=surface_weights,
        alpha_weights=alpha_weights,
        ky_weights=ky_weights,
        objective_weights=objective_weights,
    )

    surface = np.asarray(surface_weights / jnp.sum(surface_weights))
    alpha = np.asarray(alpha_weights / jnp.sum(alpha_weights))
    ky = np.asarray(ky_weights / jnp.sum(ky_weights))
    objective = np.asarray(objective_weights / jnp.sum(objective_weights))
    sample = surface[:, None, None] * alpha[None, :, None] * ky[None, None, :]
    expected = np.sum(np.asarray(rows) * sample[..., None] * objective)

    np.testing.assert_allclose(float(value), float(expected), rtol=1.0e-6)
    np.testing.assert_allclose(
        float(
            jnp.sum(
                portfolio_sample_weight_tensor(rows, surface_weights=surface_weights)
            )
        ),
        1.0,
    )
    np.testing.assert_allclose(
        float(
            jnp.sum(
                portfolio_objective_weight_vector(
                    rows, objective_weights=objective_weights
                )
            )
        ),
        1.0,
    )

    contract = validate_objective_portfolio_contract(
        rows,
        surface_weights=surface_weights,
        alpha_weights=alpha_weights,
        ky_weights=ky_weights,
        objective_weights=objective_weights,
    )
    assert contract.row_shape == (2, 2, 2, 3)
    assert contract.sample_shape == (2, 2, 2)
    assert contract.n_samples == 8
    assert contract.uses_separable_sample_weights is True
    assert contract.uses_objective_weights is True
    assert contract.to_dict()["row_shape"] == [2, 2, 2, 3]


def test_objective_portfolio_gradient_jvp_and_finite_difference_parity() -> None:
    surface_weights = jnp.asarray([1.0, 2.0])
    alpha_weights = jnp.asarray([1.0, 3.0])
    ky_weights = jnp.asarray([2.0, 1.0, 1.5])
    objective_weights = jnp.asarray([0.75, 1.25])

    surface = jnp.asarray([0.2, 0.7])[:, None, None, None]
    alpha = jnp.asarray([-0.35, 0.45])[None, :, None, None]
    ky = jnp.asarray([0.15, 0.55, 0.9])[None, None, :, None]
    objective = jnp.asarray([0.8, 1.6])[None, None, None, :]

    def objective_fn(params: jnp.ndarray) -> jnp.ndarray:
        rows = (
            objective * params[0] ** 2
            + jnp.sin(params[1] + alpha) * (1.0 + surface)
            + params[2] * ky
            + 0.1 * params[0] * params[2] * surface * objective
        )
        return aggregate_objective_portfolio(
            rows,
            surface_weights=surface_weights,
            alpha_weights=alpha_weights,
            ky_weights=ky_weights,
            objective_weights=objective_weights,
        )

    params = jnp.asarray([0.42, -0.18, 0.31])
    direction = jnp.asarray([0.25, -0.40, 0.15])
    grad = jax.grad(objective_fn)(params)
    _value, tangent = jax.jvp(objective_fn, (params,), (direction,))
    step = 1.0e-3
    finite_difference = (
        objective_fn(params + step * direction)
        - objective_fn(params - step * direction)
    ) / (2.0 * step)

    np.testing.assert_allclose(
        float(tangent), float(jnp.vdot(grad, direction)), rtol=2.0e-5, atol=2.0e-5
    )
    np.testing.assert_allclose(
        float(tangent), float(finite_difference), rtol=1.5e-3, atol=1.5e-3
    )


def test_objective_portfolio_rejects_invalid_shape_and_weights() -> None:
    rows = jnp.ones((2, 2, 2, 2))

    with pytest.raises(ValueError, match="objective_rows"):
        aggregate_objective_portfolio(jnp.ones((2, 2, 2)))

    with pytest.raises(ValueError, match="sample_weights"):
        aggregate_objective_portfolio(rows, sample_weights=jnp.ones((2, 2)))

    with pytest.raises(ValueError, match="either sample_weights"):
        aggregate_objective_portfolio(
            rows, sample_weights=jnp.ones((2, 2, 2)), surface_weights=jnp.ones(2)
        )

    with pytest.raises(ValueError, match="surface_weights"):
        aggregate_objective_portfolio(rows, surface_weights=jnp.asarray([1.0, -0.2]))

    with pytest.raises(ValueError, match="alpha_weights"):
        aggregate_objective_portfolio(rows, alpha_weights=jnp.asarray([0.0, 0.0]))

    with pytest.raises(ValueError, match="ky_weights"):
        aggregate_objective_portfolio(rows, ky_weights=jnp.asarray([1.0, jnp.nan]))

    with pytest.raises(ValueError, match="objective_weights"):
        aggregate_objective_portfolio(rows, objective_weights=jnp.ones(3))

    with pytest.raises(ValueError, match="mean reduction"):
        aggregate_objective_portfolio(
            rows, surface_weights=jnp.ones(2), reduction="mean"
        )

    with pytest.raises(ValueError, match="max reduction"):
        aggregate_objective_portfolio(
            rows, sample_weights=jnp.ones((2, 2, 2)), reduction="max"
        )

    with pytest.raises(TypeError, match="real numeric"):
        aggregate_objective_portfolio(jnp.ones((1, 1, 1, 1), dtype=jnp.complex64))


def test_objective_portfolio_mean_and_max_reductions_are_explicit() -> None:
    rows = jnp.asarray(
        [
            [[1.0, 2.0], [3.0, 4.0]],
            [[5.0, 6.0], [7.0, 8.0]],
        ]
    ).reshape((2, 2, 1, 2))

    mean_contract = validate_objective_portfolio_contract(rows, reduction="mean")
    max_contract = validate_objective_portfolio_contract(
        rows,
        objective_weights=jnp.asarray([1.0, 3.0]),
        reduction="max",
    )

    assert mean_contract.reduction == "mean"
    assert max_contract.reduction == "max"
    np.testing.assert_allclose(
        float(aggregate_objective_portfolio(rows, reduction="mean")), 4.5
    )
    np.testing.assert_allclose(
        float(
            aggregate_objective_portfolio(
                rows,
                objective_weights=jnp.asarray([1.0, 3.0]),
                reduction="max",
            )
        ),
        7.75,
    )


def test_objective_portfolio_helpers_aggregate_one_row() -> None:
    from gkx.objectives import vmec_transport as vt

    rows = jnp.ones((1, 1, 2, 2))
    contract = vt.validate_objective_portfolio_contract(rows)

    assert isinstance(contract, vt.StellaratorObjectivePortfolioContract)
    np.testing.assert_allclose(float(vt.aggregate_objective_portfolio(rows)), 1.0)


# ---- test_stellarator_optimization.py ----


def test_public_optimization_examples_exclude_reduced_synthetic_workflows() -> None:
    examples = REPO_ROOT / "examples" / "10_vmex_optimization"
    names = {path.name for path in examples.iterdir() if path.is_file()}

    assert "run.py" in names
    assert not any(name.startswith("stellarator_itg_") for name in names)
    assert "_stellarator_itg_plotting.py" not in names
    assert "compare_stellarator_itg_optimizations.py" not in names


# ---- from test_vmec_transport_objectives.py ----
# Unit contracts: vmec transport objectives.


# ---- test_vmex_transport_admission.py ----


def test_transport_admission_is_not_installable_public_api() -> None:
    """Campaign admission policy lives in scripts/campaigns, not in the package."""

    for name in (
        "VMEXTransportAdmissionPolicy",
        "build_transport_admission_report",
        "candidate_transport_metric",
        "select_admitted_transport_candidate",
    ):
        assert not hasattr(gkx, name)


# ---- test_vmex_transport_gradient.py ----


# ---- test_vmex_transport_line_search.py ----


# ---- test_vmex_transport_objective.py ----

"""Tests for VMEX to GKX transport objective plumbing."""


from types import ModuleType


from gkx.objectives.vmec_transport import StellaratorITGSampleSet
from gkx.objectives import (
    VMEXGKXTransportObjective,
    VMEXTransportObjectiveConfig,
    vmex_transport_objective_from_state,
)
import gkx.objectives.vmec_transport as transport_config
import gkx.objectives.vmec_transport as transport_tables


def _fake_geometry() -> SimpleNamespace:
    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)
    return SimpleNamespace(
        theta=theta,
        bmag_profile=1.0 + 0.05 * jnp.cos(theta),
        jacobian_profile=jnp.ones_like(theta),
        gds2_profile=1.2 + 0.1 * jnp.cos(theta),
        gds21_profile=0.05 * jnp.sin(theta),
        gds22_profile=1.0 + 0.08 * jnp.cos(2.0 * theta),
        cv_profile=0.03 * jnp.sin(theta),
        gb_profile=0.04 * jnp.cos(theta),
        cv0_profile=0.02 * jnp.sin(2.0 * theta),
        gb0_profile=0.02 * jnp.cos(2.0 * theta),
    )


def _fake_solver_rows(scale: float = 1.0) -> jnp.ndarray:
    rows = []
    idx = {name: i for i, name in enumerate(SOLVER_OBJECTIVE_NAMES)}
    for gamma in (0.08, 0.10, 0.12, 0.14):
        row = np.zeros(len(SOLVER_OBJECTIVE_NAMES), dtype=float)
        row[idx["gamma"]] = scale * gamma
        row[idx["omega"]] = -0.2
        row[idx["kperp_eff2"]] = 0.42
        row[idx["linear_heat_flux_weight"]] = 1.5
        row[idx["linear_particle_flux_weight"]] = 0.3
        row[idx["mixing_length_heat_flux_proxy"]] = scale * 0.04
        rows.append(row)
    return jnp.asarray(rows)


def test_vmex_transport_objective_reduces_fake_solver_rows(monkeypatch) -> None:
    calls: list[dict[str, object]] = []
    growth_calls: list[dict[str, object]] = []
    rows = _fake_solver_rows()
    row_counter = {"i": 0}

    def fake_geom(state, static, indata, wout, **kwargs):
        calls.append(
            {"state": state, "static": static, "indata": indata, "wout": wout, **kwargs}
        )
        return _fake_geometry()

    def fake_growth(_geom, **kwargs):
        growth_calls.append(kwargs)
        value = rows[row_counter["i"], SOLVER_OBJECTIVE_NAMES.index("gamma")]
        row_counter["i"] += 1
        return value

    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", fake_geom
    )
    monkeypatch.setattr(
        transport_tables, "solver_growth_rate_from_geometry", fake_growth
    )
    samples = StellaratorITGSampleSet(
        surfaces=(0.5, 0.7), alphas=(0.0,), ky_values=(0.2, 0.4)
    )
    cfg = VMEXTransportObjectiveConfig(kind="growth", sample_set=samples, ny=4)

    value = vmex_transport_objective_from_state(
        object(),
        object(),
        object(),
        SimpleNamespace(signgs=-1, nfp=2, Aminor_p=1.0, phi=np.asarray([0.0, -np.pi])),
        cfg,
    )

    assert np.isclose(float(value), np.mean([0.08, 0.10, 0.12, 0.14]))
    assert calls[0]["mboz"] == 21
    assert calls[0]["nboz"] == 21
    assert [call["torflux"] for call in calls] == list(samples.surfaces)
    assert [call["selected_ky_index"] for call in growth_calls] == [1, 2, 1, 2]
    assert np.isclose(growth_calls[0]["ly"], 2.0 * np.pi / min(samples.ky_values))
    assert int(growth_calls[0]["ny"]) >= 6


def test_vmex_transport_surface_chunking_matches_unchunked_weighted_mean(
    monkeypatch,
) -> None:
    def fake_geom(*_args, **_kwargs):
        return _fake_geometry()

    rows = _fake_solver_rows()

    def evaluate(*, chunk_size: int) -> float:
        row_counter = {"i": 0}

        def fake_growth(_geom, **_kwargs):
            value = rows[row_counter["i"], SOLVER_OBJECTIVE_NAMES.index("gamma")]
            row_counter["i"] += 1
            return value

        monkeypatch.setattr(
            transport_tables, "solver_growth_rate_from_geometry", fake_growth
        )
        samples = StellaratorITGSampleSet(
            surfaces=(0.5, 0.7),
            alphas=(0.0,),
            ky_values=(0.2, 0.4),
            surface_weights=(3.0, 1.0),
        )
        cfg = VMEXTransportObjectiveConfig(
            kind="growth",
            sample_set=samples,
            ny=4,
            objective_transform="log1p",
            surface_chunk_size=chunk_size,
        )
        value = vmex_transport_objective_from_state(
            object(),
            object(),
            object(),
            SimpleNamespace(
                signgs=-1, nfp=2, Aminor_p=1.0, phi=np.asarray([0.0, -np.pi])
            ),
            cfg,
        )
        assert row_counter["i"] == 4
        return float(value)

    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", fake_geom
    )

    assert evaluate(chunk_size=1) == pytest.approx(evaluate(chunk_size=0))


def test_vmex_transport_objective_transform_scales_large_residuals(
    monkeypatch,
) -> None:
    def fake_geom(*_args, **_kwargs):
        return _fake_geometry()

    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", fake_geom
    )
    _patch_batched_table(monkeypatch, _row_values(mixing_length_heat_flux_proxy=20.0))
    samples = StellaratorITGSampleSet(surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2,))
    raw_cfg = VMEXTransportObjectiveConfig(
        kind="eigenvector_quasilinear_flux",
        sample_set=samples,
        objective_transform="raw",
    )
    scaled_cfg = VMEXTransportObjectiveConfig(
        kind="eigenvector_quasilinear_flux",
        sample_set=samples,
        objective_transform="scaled",
        objective_scale=10.0,
    )
    log_cfg = VMEXTransportObjectiveConfig(
        kind="eigenvector_quasilinear_flux",
        sample_set=samples,
        objective_transform="log1p",
        objective_scale=10.0,
    )

    raw = vmex_transport_objective_from_state(
        "state", "static", "indata", object(), raw_cfg
    )
    scaled = vmex_transport_objective_from_state(
        "state", "static", "indata", object(), scaled_cfg
    )
    logged = vmex_transport_objective_from_state(
        "state", "static", "indata", object(), log_cfg
    )

    assert float(raw) > 1.0
    assert float(scaled) == pytest.approx(float(raw) / 10.0)
    assert float(logged) == pytest.approx(float(jnp.log1p(jnp.abs(scaled))))
    assert float(logged) < float(scaled)


def test_vmex_transport_objective_vmec_callback_builds_reference_wout(
    monkeypatch,
) -> None:
    import gkx.objectives.vmec_transport as mod

    captured: dict[str, object] = {}

    def fake_eval(state, static, indata, wout_reference, config):
        captured["state"] = state
        captured["static"] = static
        captured["indata"] = indata
        captured["wout"] = wout_reference
        captured["config"] = config
        return jnp.asarray(0.125)

    monkeypatch.setattr(mod, "vmex_transport_objective_from_state", fake_eval)
    explicit_wout = SimpleNamespace(
        nfp=3, signgs=-1, Aminor_p=0.25, phi=np.asarray([0.0, 0.1])
    )
    objective = VMEXGKXTransportObjective(wout_reference=explicit_wout)
    ctx = SimpleNamespace(
        static=SimpleNamespace(cfg=SimpleNamespace(nfp=3)), indata="indata", signgs=-1
    )

    value = objective.J(ctx, "state")

    assert float(value) == 0.125
    assert captured["state"] == "state"
    assert captured["indata"] == "indata"
    assert captured["wout"] is explicit_wout
    assert captured["wout"].nfp == 3
    assert captured["wout"].signgs == -1

    with pytest.raises(ValueError, match="toroidal flux phi"):
        VMEXGKXTransportObjective().J(ctx, "state")


def test_vmex_transport_config_rejects_underresolved_boozer_modes() -> None:
    try:
        VMEXTransportObjectiveConfig(mboz=12, nboz=21)
    except ValueError as exc:
        assert "at least 21" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("underresolved Boozer mode count should fail")
    with pytest.raises(ValueError, match="objective_scale"):
        VMEXTransportObjectiveConfig(objective_scale=0.0)
    with pytest.raises(ValueError, match="objective transform"):
        VMEXTransportObjectiveConfig(objective_transform="bad")  # type: ignore[arg-type]


def test_module_search_root_handles_paths_and_missing_modules(
    monkeypatch, tmp_path
) -> None:
    namespace_root = tmp_path / "namespace_backend"
    namespace_root.mkdir()
    namespace_module = ModuleType("namespace_backend")
    namespace_module.__path__ = [str(namespace_root)]

    missing_path_module = ModuleType("missing_path_backend")
    missing_path_module.__path__ = [str(tmp_path / "does_not_exist")]

    no_path_module = ModuleType("no_path_backend")

    monkeypatch.setitem(sys.modules, "namespace_backend", namespace_module)
    monkeypatch.setitem(sys.modules, "missing_path_backend", missing_path_module)
    monkeypatch.setitem(sys.modules, "no_path_backend", no_path_module)

    assert transport_config._module_search_root(
        "namespace_backend"
    ) == namespace_root.resolve(strict=False)
    assert transport_config._module_search_root("missing_path_backend") is None
    assert transport_config._module_search_root("no_path_backend") is None
    assert transport_config._module_search_root("gkx_missing_backend_for_test") is None
    # vmex and booz_xform_jax set jax_enable_x64 on import; finding them must not
    # leave a float32 process in float64 (it did, for every later test).
    (tmp_path / "x64_flipping_backend.py").write_text(
        "import jax\njax.config.update('jax_enable_x64', not jax.config.jax_enable_x64)\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    before = jax.config.read("jax_enable_x64")
    assert transport_config._module_search_root("x64_flipping_backend") is not None
    assert jax.config.read("jax_enable_x64") == before


@pytest.mark.parametrize(
    ("ky_values", "message"),
    (
        ((), "finite non-empty vector"),
        ((0.2, np.nan), "finite non-empty vector"),
        ((0.0,), "positive"),
        ((0.2, 0.31), "integer multiples"),
        ((0.2, 0.2), "duplicate selected ky indices"),
    ),
)
def test_static_grid_options_rejects_invalid_ky_values(
    ky_values: tuple[float, ...],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        transport_tables._static_grid_options_from_ky_values(ky_values, min_ny=3)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    (
        ({"kind": "invalid"}, "unknown VMEX transport objective kind"),
        ({"ntheta": 3}, "ntheta must be >= 4"),
        ({"npol": 0}, "npol must be a positive integer"),
        ({"npol": True}, "npol must be a positive integer"),
        ({"n_laguerre": 0}, "n_laguerre and n_hermite must be positive"),
        ({"ny": 2}, "nx must be positive and ny must be at least 3"),
        ({"growth_softplus_beta": 0.0}, "growth_softplus_beta must be positive"),
        (
            {"kind": "growth", "growth_softplus_beta": 10.0},
            "is not for growth or geometric",
        ),
        ({"surface_chunk_size": -1}, "surface_chunk_size must be non-negative"),
        ({"transport_weights": "bad"}, "unknown transport_weights"),
        ({"propagator_horizon": 0.0}, "propagator_horizon must be positive"),
        ({"propagator_horizon": np.inf}, "propagator_horizon must be positive"),
        (
            {"kind": "growth", "transport_weights": "geometric_heuristic"},
            "applies to quasilinear_flux",
        ),
        (
            {
                "sample_set": StellaratorITGSampleSet(reduction="max"),
                "surface_chunk_size": 1,
            },
            "surface_chunk_size currently supports only mean or weighted_mean reductions",
        ),
        ({"propagator_metric": "energy"}, "unknown propagator_metric"),
    ),
)
def test_vmex_transport_config_rejects_invalid_edges(
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        VMEXTransportObjectiveConfig(**kwargs)


@pytest.mark.integration
@pytest.mark.slow
def test_three_turn_vmex_transport_objective_gradient_matches_central_difference():
    """jax.grad of the eigenvector heat-flux objective on three-turn tubes, through
    the solved LP-QA state, the Boozer transform and the batched table, against a
    central difference in a scale of the state's Z_sin (measured 1e-7)."""

    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    from gkx.geometry.vmec_boozer_core import (
        _resolve_boozer_core_request,
        load_solved_vmex_case,
    )

    inp, state, runtime, wout = load_solved_vmex_case("LandremanPaul2021_QA_lowres")
    with pytest.raises(ValueError, match="npol must be a positive integer"):
        _resolve_boozer_core_request(
            state, surface_index=None, torflux=0.5, ntheta=16, mboz=21, nboz=21,
            surface_stencil_width=None, npol=0,
        )  # fmt: skip
    samples = StellaratorITGSampleSet(
        surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2, 0.4)
    )
    cfg = VMEXTransportObjectiveConfig(
        sample_set=samples, npol=3, ntheta=16, validate_finite=False
    )

    def objective(x):
        scaled = replace(state, Z_sin=state.Z_sin * (1.0 + x))
        return vmex_transport_objective_from_state(scaled, runtime, inp, wout, cfg)

    grad = float(jax.grad(objective)(0.0))
    h = 1.0e-5
    fd = (float(objective(h)) - float(objective(-h))) / (2.0 * h)
    assert abs(fd - grad) <= 1.0e-5 * abs(grad), (grad, fd)


@pytest.mark.integration
@pytest.mark.slow
def test_free_energy_propagator_objective_gradient_matches_central_difference():
    """The trace route in the free-energy norm through the solved LP-QA state,
    the Boozer transform, A(x) and P(x), against a central difference."""

    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    from gkx.geometry.vmec_boozer_core import load_solved_vmex_case

    inp, state, runtime, wout = load_solved_vmex_case("LandremanPaul2021_QA_lowres")
    cfg = VMEXTransportObjectiveConfig(
        sample_set=StellaratorITGSampleSet(
            surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2, 0.4)
        ),
        ntheta=16,
        validate_finite=False,
        transport_weights="propagator",
        propagator_horizon=128.0,
        propagator_metric="free_energy",
    )

    def objective(x):
        scaled = replace(state, Z_sin=state.Z_sin * (1.0 + x))
        return vmex_transport_objective_from_state(scaled, runtime, inp, wout, cfg)

    grad = float(jax.grad(objective)(0.0))
    h = 1.0e-5
    fd = (float(objective(h)) - float(objective(-h))) / (2.0 * h)
    assert abs(fd - grad) <= 1.0e-5 * abs(grad), (grad, fd)


def test_transport_feature_table_rejects_empty_sample_rows() -> None:
    config = SimpleNamespace(
        sample_set=SimpleNamespace(surfaces=(), alphas=(0.0,), ky_values=(0.2,)),
        kind="growth",
    )

    with pytest.raises(RuntimeError, match="produced no sample rows"):
        transport_tables._transport_feature_table_from_state(
            "state",
            "static",
            "indata",
            object(),
            config,
            {"selected_ky_indices": (1,), "ny": 4, "ly": 2.0 * np.pi / 0.2},
        )


def _patch_batched_table(monkeypatch, row: jnp.ndarray) -> dict[str, object]:
    """Replace the batched solver table by ``row`` in every (tube, ky) slot."""

    seen: dict[str, object] = {}

    def fake_table(geometries, ky_indices, **kwargs):
        seen.update(tubes=len(geometries), ky=[int(k) for k in ky_indices], **kwargs)
        return jnp.broadcast_to(row, (len(geometries), len(ky_indices), row.size))

    monkeypatch.setattr(transport_tables, "stack_flux_tube_geometries", list)
    monkeypatch.setattr(
        transport_tables, "solver_objective_table_from_geometries", fake_table
    )
    return seen


def _row_values(**values: float) -> jnp.ndarray:
    row = np.zeros(len(SOLVER_OBJECTIVE_NAMES))
    for name, value in values.items():
        row[SOLVER_OBJECTIVE_NAMES.index(name)] = value
    return jnp.asarray(row)


def test_quasilinear_row_is_gamma_weight_over_kperp_from_the_eigenvector(
    monkeypatch,
) -> None:
    """Hand-computed: 0.2 * 3.0 / 0.5 = 1.2, with weight and kperp from the solver."""

    seen = _patch_batched_table(
        monkeypatch,
        _row_values(
            gamma=0.2,
            kperp_eff2=0.5,
            linear_heat_flux_weight=3.0,
            mixing_length_heat_flux_proxy=1.2,
        ),
    )
    samples = StellaratorITGSampleSet(surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2,))
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", lambda *a, **k: 0
    )
    value = vmex_transport_objective_from_state(
        "state",
        "static",
        "indata",
        object(),
        VMEXTransportObjectiveConfig(
            kind="eigenvector_quasilinear_flux", sample_set=samples
        ),
    )
    assert float(value) == pytest.approx(1.2)
    assert seen["ky"] == [1] and seen["tubes"] == 1


@pytest.mark.parametrize("gamma", [0.3, 0.0, -0.5])
def test_softplus_quasilinear_flux_matches_hand_value_and_stable_bound(
    monkeypatch, gamma: float
) -> None:
    beta, weight, kperp = 10.0, 2.0, 0.5
    monkeypatch.setattr(
        transport_tables,
        "solver_objective_vector_from_geometry",
        lambda _geom, **_kw: _row_values(
            gamma=gamma, kperp_eff2=kperp, linear_heat_flux_weight=weight
        ),
    )
    cfg = VMEXTransportObjectiveConfig(
        kind="eigenvector_quasilinear_flux", growth_softplus_beta=beta
    )
    row = transport_tables._transport_row_from_geometry(
        object(),
        selected_ky_index=1,
        config=cfg,
        grid_options={"ny": 4, "ly": 10.0},
    )
    flux = float(row[SOLVER_OBJECTIVE_NAMES.index("mixing_length_heat_flux_proxy")])
    pos = max(gamma, 0.0)
    plus = pos * np.tanh(beta * pos) ** 2
    assert flux == pytest.approx(weight * plus / kperp, rel=1e-12, abs=1e-300)
    assert (flux > 0.0) if gamma > 0.0 else (flux == 0.0)


def test_nonlinear_window_proxy_is_smooth_where_the_heat_weight_changes_sign() -> None:
    cfg = VMEXTransportObjectiveConfig()

    def proxy(weight):
        row = _row_values(gamma=0.2, kperp_eff2=0.5)
        row = row.at[SOLVER_OBJECTIVE_NAMES.index("linear_heat_flux_weight")].set(
            weight
        )
        return transport_tables._solver_table_to_nonlinear_window_proxy(row, cfg)

    slopes = [float(jax.grad(proxy)(w)) for w in (-1.0e-6, 0.0, 1.0e-6)]
    full_slope = float(jax.grad(proxy)(0.1))
    # max(W, 0) jumped from 0 to full_slope here; C^2 smooth positive part moves by O((beta h)^2)
    assert slopes[0] == 0.0 and slopes[1] == 0.0 and slopes[2] >= 0.0
    assert abs(slopes[2] - slopes[0]) < 1.0e-5 * full_slope
    fd = (float(proxy(1.0e-6)) - float(proxy(-1.0e-6))) / 2.0e-6
    assert abs(fd - slopes[1]) < 1.0e-6 * full_slope
    fd_pos = (float(proxy(1.0e-3 + 1.0e-7)) - float(proxy(1.0e-3 - 1.0e-7))) / 2.0e-7
    assert fd_pos == pytest.approx(float(jax.grad(proxy)(1.0e-3)), rel=1e-7)


def test_a_neutral_sample_adds_nothing_to_the_nonlinear_window_objective(
    monkeypatch,
) -> None:
    """Every mode neutral: gamma is degenerate (no derivative) and W_Q is 0.

    softplus(W) gave log 2 / beta there, times an energy whose gamma derivative
    is undefined; the gradient then disagreed with central differences.
    """

    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    samples = StellaratorITGSampleSet(
        surfaces=(0.4,), alphas=(0.0,), ky_values=(0.3, 0.6, 0.9), ky_weights=(0, 0, 1)
    )
    cfg = VMEXTransportObjectiveConfig(sample_set=samples)
    state = jnp.asarray([1.4, 0.8, 0.18])
    value, grad = jax.value_and_grad(
        lambda x: vmex_transport_objective_from_state(x, None, None, None, cfg)
    )(state)
    assert abs(float(value)) < 1.0e-15 and float(jnp.max(jnp.abs(grad))) < 1.0e-12


@pytest.mark.parametrize("kind", ["quasilinear_flux", "nonlinear_window_heat_flux"])
def test_growth_softplus_beta_sets_every_smooth_positive_part(
    monkeypatch, kind: str
) -> None:
    gamma, weight, kperp, beta = 0.08, 0.05, 0.5, 5.0
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", lambda *a, **k: 0
    )
    _patch_batched_table(
        monkeypatch,
        _row_values(gamma=gamma, kperp_eff2=kperp, linear_heat_flux_weight=weight),
    )
    samples = StellaratorITGSampleSet(surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2,))
    cfg = VMEXTransportObjectiveConfig(
        kind=kind, sample_set=samples, growth_softplus_beta=beta
    )
    got = float(vmex_transport_objective_from_state("s", "t", "i", object(), cfg))

    def plus(x):
        pos = max(x, 0.0)
        return pos * np.tanh(beta * pos) ** 2

    if kind == "quasilinear_flux":
        expected = plus(weight) * plus(gamma) / kperp
    else:
        energy = 2.0 * plus(gamma) / (1.0 + 2.2 * kperp + 0.15 * plus(gamma))
        expected = 0.85 * plus(weight) * energy
    assert got == pytest.approx(expected, rel=1e-12)

    # Damped mode with negative weight must stay zero, never flip to positive flux.
    _patch_batched_table(
        monkeypatch,
        _row_values(gamma=-0.005, kperp_eff2=kperp, linear_heat_flux_weight=-0.005),
    )
    assert (
        float(vmex_transport_objective_from_state("s", "t", "i", object(), cfg)) == 0.0
    )


def test_smooth_positive_part_has_no_offset_at_marginality() -> None:
    """Smooth positive part is non-negative, monotone, zero for x <= 0, and C^2."""

    beta = transport_tables._softplus_beta(VMEXTransportObjectiveConfig())
    gamma = jnp.asarray([0.0, 0.00265, 0.0239, 0.1])
    smooth = np.asarray(transport_tables._smooth_positive(gamma, beta=beta))
    assert smooth[0] == 0.0 and np.all(smooth[1:] <= np.asarray(gamma[1:]))
    np.testing.assert_allclose(smooth[2:], gamma[2:], rtol=1e-3)  # resolved growth
    assert float(transport_tables._smooth_positive(-0.002, beta=beta)) == 0.0
    slope = jax.grad(lambda x: transport_tables._smooth_positive(x, beta=beta))
    assert float(slope(0.0)) == 0.0 and float(slope(0.1)) == pytest.approx(
        1.0, abs=1e-12
    )
    xs = jnp.linspace(-0.05, 0.05, 401)
    vals = np.asarray(transport_tables._smooth_positive(xs, beta=beta))
    grads = np.asarray(jax.vmap(slope)(xs))
    assert np.all(vals >= 0.0) and np.all(grads >= 0.0)
    assert np.all(vals[np.asarray(xs) <= 0.0] == 0.0)
    assert float(slope(-0.005)) == 0.0


def test_geometric_heuristic_weights_keep_their_values(monkeypatch) -> None:
    gamma, ky = 0.2, 0.3
    geom = SimpleNamespace(theta=jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False))
    monkeypatch.setattr(
        transport_tables,
        "flux_tube_geometry_from_vmec_boozer_state",
        lambda *a, **k: geom,
    )
    monkeypatch.setattr(
        transport_tables,
        "solver_growth_rate_from_geometry",
        lambda *a, **k: jnp.asarray(gamma),
    )
    samples = StellaratorITGSampleSet(surfaces=(0.5,), alphas=(0.0,), ky_values=(ky,))
    weight = 0.08 + 0.08 * np.sqrt(2.0)
    kperp = ky**2
    drive = gamma / (1.0 + np.exp(-400.0 * gamma))
    saturation = 1.0 + 2.2 * kperp + 0.15 * drive

    for options, expected in (
        ({}, 0.85 * weight * 2.0 * drive / saturation),
        (
            {
                "kind": "nonlinear_window_heat_flux",
                "nonlinear_csat": 0.4,
                "nonlinear_saturation_floor": 10.0,
            },
            0.4 * weight * 2.0 * drive / 10.0,
        ),
        ({"kind": "quasilinear_flux"}, gamma * weight / kperp),
    ):
        cfg = VMEXTransportObjectiveConfig(
            sample_set=samples, transport_weights="geometric_heuristic", **options
        )
        got = vmex_transport_objective_from_state(
            "state", "static", "indata", object(), cfg
        )
        assert float(got) == pytest.approx(expected)


def test_quasilinear_flux_gradient_through_the_row_matches_central_differences() -> (
    None
):
    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("the 1e-6 agreement gate is a float64 gate")
    theta = jnp.linspace(-jnp.pi, jnp.pi, 8, endpoint=False)
    cfg = VMEXTransportObjectiveConfig(
        kind="eigenvector_quasilinear_flux", n_laguerre=1, n_hermite=2, ny=4
    )

    def flux(parameter: jnp.ndarray) -> jnp.ndarray:
        geom = flux_tube_geometry_from_mapping(
            solver_ready_geometry_mapping(parameter, theta), validate_finite=False
        )
        row = transport_tables._transport_row_from_geometry(
            geom,
            selected_ky_index=1,
            config=cfg,
            grid_options={"ny": 4, "ly": 2.0 * np.pi / 0.3},
        )
        return row[SOLVER_OBJECTIVE_NAMES.index("mixing_length_heat_flux_proxy")]

    base = jnp.asarray([0.05, 0.20])
    grad = np.asarray(jax.grad(flux)(base))
    h = 1e-5
    fd = np.asarray(
        [(flux(base + h * e) - flux(base - h * e)) / (2 * h) for e in jnp.eye(2)]
    )
    np.testing.assert_allclose(grad, fd, rtol=1e-6, atol=1e-9)


def _tube_from_state(state, _static, _indata, _wout, *, torflux, alpha, **_kwargs):
    """Analytic tube whose q, shear and epsilon follow ``state`` and the label."""

    q, shat, eps = state[0] * (1.0 + torflux), state[1] * 2.0 * torflux, state[2]
    theta = jnp.linspace(-jnp.pi, jnp.pi, 12, endpoint=False)
    base = jnp.cos(theta + alpha) + shat * theta * jnp.sin(theta + alpha)
    return flux_tube_geometry_from_mapping(
        {
            "theta": theta,
            "gradpar": jnp.ones_like(theta) / q,
            "bmag": 1.0 / (1.0 + eps * jnp.cos(theta)),
            "bgrad": eps * jnp.sin(theta) / (q * (1.0 + eps * jnp.cos(theta))),
            "gds2": 1.0 + (shat * theta) ** 2,
            "gds21": -(shat**2) * theta,
            "gds22": shat**2 * jnp.ones_like(theta),
            "cvdrift": base,
            "gbdrift": base,
            "cvdrift0": -shat * jnp.sin(theta),
            "gbdrift0": -shat * jnp.sin(theta),
            "q": q,
            "s_hat": shat,
            "epsilon": eps,
            "nfp": 1,
        },
        source_model="test",
        validate_finite=False,
    )


# every (tube, ky) is unstable, with branch gaps of at least 0.006
_TUBE_STATE = jnp.asarray([2.0, 0.3, 0.3])
_TUBE_SAMPLES = StellaratorITGSampleSet(
    surfaces=(0.4, 0.6), alphas=(0.0, 0.5), ky_values=(0.3, 0.6, 0.9)
)


@pytest.mark.parametrize("weights", ["eigenvector", "propagator"])
def test_default_transport_table_is_batched_and_equals_the_tube_loop(
    monkeypatch, weights: str
) -> None:
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    cfg = VMEXTransportObjectiveConfig(
        kind="quasilinear_flux", sample_set=_TUBE_SAMPLES, transport_weights=weights
    )
    grid = transport_tables._static_grid_options_from_ky_values(
        _TUBE_SAMPLES.ky_values, min_ny=cfg.ny
    )
    table = transport_tables._transport_feature_table_from_state(
        _TUBE_STATE, None, None, None, cfg, grid
    )
    loop = [
        [
            [
                transport_tables._transport_row_from_geometry(
                    _tube_from_state(_TUBE_STATE, 0, 0, 0, torflux=s, alpha=a),
                    selected_ky_index=k,
                    config=cfg,
                    grid_options=grid,
                )
                for k in grid["selected_ky_indices"]
            ]
            for a in _TUBE_SAMPLES.alphas
        ]
        for s in _TUBE_SAMPLES.surfaces
    ]
    assert table.shape == (2, 2, 3, len(SOLVER_OBJECTIVE_NAMES))
    assert float(jnp.max(jnp.abs(table - jnp.asarray(loop)))) < 1.0e-11
    # the eigenvector weights, not the fixed geometric formula
    heuristic = transport_tables._geometric_heuristic_row(
        _tube_from_state(_TUBE_STATE, 0, 0, 0, torflux=0.4, alpha=0.0),
        table[0, 0, 0, 0],
        selected_ky_index=1,
        ly=grid["ly"],
    )
    assert not np.allclose(table[0, 0, 0, 2:], heuristic[2:], rtol=1e-3)


@pytest.mark.parametrize("kind", ["nonlinear_window_heat_flux", "quasilinear_flux"])
def test_default_transport_objective_gradient_matches_central_differences(
    monkeypatch, kind: str
) -> None:
    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    cfg = VMEXTransportObjectiveConfig(kind=kind, sample_set=_TUBE_SAMPLES)
    objective = jax.jit(
        lambda x: vmex_transport_objective_from_state(x, None, None, None, cfg)
    )
    grad = np.asarray(jax.grad(objective)(_TUBE_STATE))
    errors = []
    for h in (1.0e-4, 1.0e-6):
        fd = np.asarray(
            [
                (
                    float(objective(_TUBE_STATE + h * e))
                    - float(objective(_TUBE_STATE - h * e))
                )
                / (2.0 * h)
                for e in jnp.eye(3)
            ]
        )
        errors.append(np.max(np.abs(grad - fd)) / np.max(np.abs(fd)))
    # the central-difference error falls as h^2, to 1e-9
    assert errors[0] < 1.0e-4 and errors[1] < 1.0e-8 and errors[0] / errors[1] > 1.0e3


def test_propagated_state_weights_tend_to_the_eigenvector_weights() -> None:
    """Strong drive (a/L_T = 8), a clear dominant mode: M(T) turns into its eigenvector."""

    geom = _tube_from_state(
        jnp.asarray([1.4, 0.8, 0.18]), 0, 0, 0, torflux=0.0, alpha=0.0
    )
    params = replace(_default_gradient_linear_params(), tprim=8.0, kpar_scale=0.7)
    options = dict(n_laguerre=2, n_hermite=3, ny=8, ly=12.0, params_linear=params)
    exact = np.asarray(solver_objective_vector_from_geometry(geom, **options))
    errors = []
    for horizon in (16.0, 32.0, 64.0):
        row = solver_objective_vector_from_geometry(
            geom, eigensolver="finite-time", horizon=horizon, **options
        )
        # two windows: gamma may land on either side of the eigenvalue
        errors.append(np.abs(np.asarray(row)[:4] - exact[:4]) / np.abs(exact[:4]))
    errors = np.max(np.asarray(errors), axis=1)  # gamma, omega, kperp_eff2, W_Q
    assert np.all(np.diff(errors) < 0.0) and errors[-1] < 1.0e-4


def _pair_observables(matrix_of, horizon):
    """gamma, omega and a ratio of traces, |X_0.|^2 / |X|^2, as the flux weights use it."""

    def observables(p):
        eigenvalue, block = finite_time_pair(matrix_of(p), horizon)
        ratio = jnp.sum(jnp.abs(block[0]) ** 2) / jnp.sum(jnp.abs(block) ** 2)
        return jnp.stack([jnp.real(eigenvalue), jnp.imag(eigenvalue), ratio])

    return observables


@pytest.mark.parametrize(
    ("case", "horizon"),
    [
        ("jordan2", 5.0),
        ("jordan4", 5.0),
        ("crossing", 32.0),
        ("shift+40", 10.0),
        ("shift-40", 10.0),
    ],
)
def test_propagated_state_observables_are_smooth(case: str, horizon: float) -> None:
    """Exceptional points, a high-frequency crossing and 2 T gamma = +-800."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    matrix_of = {
        "jordan2": lambda e: _jordan(e, 2),
        "jordan4": lambda e: _jordan(e, 4),
        "crossing": lambda p: jnp.asarray(
            [[p + 0.01 + 0.5j, 2.0], [0.0, -p - 0.01 - 0.5j]]
        ),
        "shift+40": lambda p: _two_branch(p) + 40.0 * jnp.eye(2),
        "shift-40": lambda p: _two_branch(p) - 40.0 * jnp.eye(2),
    }[case]
    observables = _pair_observables(matrix_of, horizon)
    assert np.all(np.isfinite(np.asarray(observables(0.0))))
    jacobian = np.asarray(jax.jacrev(observables)(0.0))
    errors = []
    for h in (1.0e-3, 1.0e-5):
        fd = (np.asarray(observables(h)) - np.asarray(observables(-h))) / (2.0 * h)
        errors.append(np.max(np.abs(jacobian - fd)) / np.max(np.abs(fd)))
    assert errors[1] < 1.0e-5 and errors[0] / errors[1] > 1.0e2


def _buried_mode(growth: float, n: int = 144) -> np.ndarray:
    """One mode at ``growth`` among n - 1 neutral and weakly damped ones."""

    omega = np.linspace(-5.0, 5.0, n - 1)
    eigenvalues = np.concatenate([[growth + 0.1j], 1j * omega - 0.001 * omega**2])
    basis = np.eye(n) + 0.3 * np.random.default_rng(0).standard_normal(
        (n, n)
    ) / np.sqrt(n)
    return basis @ np.diag(eigenvalues) @ np.linalg.inv(basis)


def _damped_transient(growth: float, weight: float, damping: float) -> np.ndarray:
    """A non-normal damped pair (transient growth) and a mode growing at ``growth``,
    which has weight ``weight`` in the golden-phase start vector of the earlier
    one-column route (its growth fell before that mode emerged)."""

    def unitary_with_first(v: np.ndarray) -> np.ndarray:
        rng = np.random.default_rng(1)
        q, _ = np.linalg.qr(np.column_stack([v, rng.standard_normal((4, 3))]))
        return q * (np.vdot(q[:, 0], v) / abs(np.vdot(q[:, 0], v)))

    start = np.exp(1j * 0.6180339887498948 * np.arange(1, 5)) / 2.0
    weights = np.asarray([weight, 1.0, 1.0, 1.0]) / np.sqrt(3.0 + weight**2)
    basis = unitary_with_first(start) @ unitary_with_first(weights).conj().T
    modes = np.diag([growth + 0.04j, -damping, -damping - 0.002, 0.1j])
    modes[1, 2] = 0.1
    return basis @ modes @ basis.conj().T


@pytest.mark.parametrize(
    ("matrix", "growth"),
    [
        (_damped_transient(0.013, 0.05, 0.02), 0.013),
        (_damped_transient(0.008, 0.2, 0.01), 0.008),
        (_buried_mode(0.02), 0.02),
        (np.diag([0.02, -0.5]), 0.02),
        (np.diag([0.05, -0.5]), 0.05),
    ],
    ids=["transient-0.013", "transient-0.008", "buried", "gapped-0.02", "gapped-0.05"],
)
def test_an_active_mode_is_kept_at_the_default_horizon(matrix, growth: float) -> None:
    """Damped transients, and one mode among 143 neutral and weakly damped ones."""

    horizon = VMEXTransportObjectiveConfig().propagator_horizon
    gamma = float(jnp.real(finite_time_pair(jnp.asarray(matrix), horizon)[0]))
    assert float(efolding_growth(gamma, horizon)) == pytest.approx(growth, rel=3e-2)


@pytest.mark.parametrize(
    "matrix",
    [
        np.diag([-1.0, -100.0]),
        np.asarray([[-0.5, 1.0e4], [0.0, 0.01]]),
        np.diag([100.0, -1000.0]),
        np.asarray([[0.3]]),
        np.diag([0.02, 0.02 + 1j]),
    ],
    ids=["damped-spread", "non-normal", "fast-growth", "1x1", "equal-real-parts"],
)
@pytest.mark.parametrize("horizon", [512.0, 1.0e4])
def test_propagator_stays_in_range_at_long_horizons(matrix, horizon: float) -> None:
    """One expm of T (A - mu) gave NaN once T (max Re - mu) > 709 or T ||A - mu||_1
    needed more than 16 squarings (the first three cases at T = 512)."""

    growth, block = finite_time_pair(jnp.asarray(matrix, complex), horizon)
    assert np.all(np.isfinite(np.asarray(block)))
    expected = np.max(np.linalg.eigvals(matrix).real)
    assert complex(growth).real == pytest.approx(expected, rel=1e-6, abs=1e-9)


@pytest.mark.parametrize(
    ("matrix", "limit"),
    [
        (np.diag([1.0, -1.0]), 709.78 * 2.0**16),  # T (max Re(lambda) - mu)
        (np.asarray([[0.0, 1.0], [-1.0, 0.0]]), 5.371920351148152 * 2.0**33),
    ],
    ids=["exp-range", "expm-squarings"],
)
def test_propagator_range_limits_are_the_documented_ones(matrix, limit) -> None:
    def finite(horizon):
        return np.isfinite(complex(finite_time_pair(jnp.asarray(matrix), horizon)[0]))

    assert finite(0.95 * limit) and not finite(1.05 * limit)
    for bad in (0.0, -1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="positive and finite"):
            finite_time_growth_rate(jnp.asarray(matrix), bad)


def _dressed(eigenvalues, t: Any, case: str) -> jnp.ndarray:
    """``U D(t) U^H`` with a fixed random unitary ``U``; ``t = 0`` is the degeneracy."""

    rng = np.random.default_rng(3)
    n = len(eigenvalues)
    u = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))[0]
    d = jnp.diag(jnp.asarray(eigenvalues, complex))
    if case == "semisimple":  # a double eigenvalue splits as +-t
        d = d.at[0, 0].add(t).at[1, 1].add(-t)
    elif case == "jordan":  # [[a, 0.1], [t, a]]: a +- sqrt(0.1 t)
        d = d.at[0, 1].set(0.1).at[1, 0].set(t)
    else:  # a non-normal pair, shifted by t
        d = d.at[0, 1].set(0.05).at[0, 0].add(t)
    return jnp.asarray(u) @ d @ jnp.asarray(u).conj().T


def _trace_weight(a: jnp.ndarray, horizon: float, h_q, h_phi) -> jnp.ndarray:
    """``gamma, omega, tr(X^H H_Q X) / tr(X^H H_phi X)`` of the propagated block."""

    eigenvalue, x = finite_time_pair(a, horizon)
    weight = jnp.real(jnp.vdot(x, h_q @ x)) / jnp.real(jnp.vdot(x, h_phi @ x))
    return jnp.stack([jnp.real(eigenvalue), jnp.imag(eigenvalue), weight])


_LEAD = 0.02 + 0.05j
_BATH = [-0.02 + 0.3j, -0.03 - 0.2j, -0.05 + 0.1j, -0.01 - 0.4j]


def _hermitian_pair(n: int):
    rng = np.random.default_rng(4)
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    h_phi = z @ z.conj().T / n + 0.1 * np.eye(n)
    return jnp.asarray((z + z.conj().T) / 2 + 2.0 * h_phi), jnp.asarray(h_phi)


@pytest.mark.parametrize(
    ("case", "eigenvalues"),
    [
        ("semisimple", [_LEAD, _LEAD, *_BATH]),
        ("jordan", [_LEAD, _LEAD, *_BATH]),
        ("gapped", [_LEAD, 0.2j, *_BATH]),
        ("damped", [-0.01 + 0.05j, -0.02 + 0.2j, *_BATH]),
    ],
)
def test_trace_weights_are_smooth_at_degeneracies(case: str, eigenvalues) -> None:
    """At t = 0: a double eigenvalue (the eigenvector is any vector of a plane), an
    exceptional point (eigenvector derivative infinite), and two regular spectra."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    h_q, h_phi = _hermitian_pair(6)

    def observables(t):
        return _trace_weight(_dressed(eigenvalues, t, case), 256.0, h_q, h_phi)

    jacobian = np.asarray(jax.jacrev(observables)(0.0))
    errors = []
    for h in (1.0e-5, 1.0e-6):  # the exceptional point is curved on a 1e-4 scale
        fd = (np.asarray(observables(h)) - np.asarray(observables(-h))) / (2.0 * h)
        errors.append(np.max(np.abs(jacobian - fd)) / np.max(np.abs(fd)))
    assert np.all(np.isfinite(jacobian)) and errors[0] < 1e-3 and errors[1] < 1e-5


def test_trace_weights_are_basis_invariant_and_tend_to_the_eigenvector() -> None:
    h_q, h_phi = _hermitian_pair(6)
    rng = np.random.default_rng(5)
    degenerate = _dressed([_LEAD, _LEAD, *_BATH], 0.0, "semisimple")
    values = []
    for _ in range(3):
        v = np.linalg.qr(rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6)))[0]
        v = jnp.asarray(v)
        rotated = (v @ m @ v.conj().T for m in (degenerate, h_q, h_phi))
        values.append(np.asarray(_trace_weight(next(rotated), 256.0, *rotated)))
    np.testing.assert_allclose(values[1:], [values[0]] * 2, rtol=1e-10)
    # in the degenerate plane the eigenvector weight depends on the chosen vector
    u = np.linalg.eig(np.asarray(degenerate))[1][:, :2]
    plane = [u @ [np.cos(a), np.sin(a)] for a in (0.0, 0.7)]
    eig_w = [np.real(x.conj() @ h_q @ x) / np.real(x.conj() @ h_phi @ x) for x in plane]
    assert abs(eig_w[0] - eig_w[1]) > 1.0e-2
    # gapped (0.02 above the next): the leading eigenpair's values
    gapped = np.asarray(_dressed([_LEAD, 0.2j, *_BATH], 0.0, "gapped"))
    eigenvalues, vectors = np.linalg.eig(gapped)
    k = np.argmax(eigenvalues.real)
    x = vectors[:, k]
    weight = np.real(x.conj() @ h_q @ x) / np.real(x.conj() @ h_phi @ x)
    got = np.asarray(_trace_weight(jnp.asarray(gapped), 512.0, h_q, h_phi))
    np.testing.assert_allclose(got[[0, 2]], [eigenvalues[k].real, weight], rtol=1e-6)


def test_neutral_sample_weights_are_the_bath_average_and_smooth() -> None:
    """All Re(lambda) = 0 (a unitary propagator): gamma = 0 and the weight is
    tr(H_Q) / tr(H_phi) whatever the operator; near-neutral (one mode 1e-5 above
    143 neutral and weakly damped ones) the weight moves smoothly."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    h_q, h_phi = _hermitian_pair(6)
    neutral = 1j * (h_q - 2.0 * h_phi)
    got = np.asarray(_trace_weight(neutral, 512.0, h_q, h_phi))
    assert abs(got[0]) < 1e-12
    assert got[2] == pytest.approx(float(jnp.trace(h_q).real / jnp.trace(h_phi).real))
    bath = jnp.asarray(_buried_mode(1.0e-5))
    direction = jnp.asarray(np.random.default_rng(6).normal(size=bath.shape))
    h_q = jnp.diag(jnp.linspace(-1.0, 3.0, bath.shape[0]))

    def weight(c):
        return _trace_weight(bath + c * direction, 512.0, h_q, jnp.eye(len(bath)))[2]

    slope = float(jax.grad(weight)(0.0))
    errors = [
        abs(slope - (float(weight(h)) - float(weight(-h))) / (2 * h)) / abs(slope)
        for h in (1.0e-5, 1.0e-6)
    ]
    # the one-start-vector state gave |dW/dc| ~ 1e5 at such a sample through VMEX
    assert abs(slope) < 1.0e3 and errors[1] < 1.0e-5 and errors[0] / errors[1] > 50


def test_per_sample_horizons_follow_surface_chunks_and_central_differences(
    monkeypatch,
) -> None:
    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    horizons = np.full((2, 2, 3), 512.0)
    horizons[1, :, 0] = 256.0
    cfg = VMEXTransportObjectiveConfig(
        kind="nonlinear_window_heat_flux",
        sample_set=_TUBE_SAMPLES,
        transport_weights="propagator",
        propagator_horizon=tuple(tuple(map(tuple, a)) for a in horizons.tolist()),
    )
    state, h = jnp.asarray([1.4, 0.8, 0.18]), 1.0e-5
    whole = vmex_transport_objective_from_state(state, None, None, None, cfg)
    chunked = vmex_transport_objective_from_state(
        state, None, None, None, replace(cfg, surface_chunk_size=1)
    )
    assert float(chunked) == pytest.approx(float(whole), rel=1e-12)
    objective = jax.jit(
        lambda x: vmex_transport_objective_from_state(x, None, None, None, cfg)
    )
    grad = np.asarray(jax.grad(objective)(state))
    fd = [
        (objective(state + h * e) - objective(state - h * e)) / (2 * h)
        for e in jnp.eye(3)
    ]
    np.testing.assert_allclose(grad, np.asarray(fd), rtol=1e-4)


def test_efolding_weight_keeps_resolved_growth_and_drops_neutral_samples() -> None:
    horizon = 128.0

    def weight(gamma):
        return efolding_growth(gamma, horizon)

    slope = jax.grad(weight)
    # resolved (N_e = 51): the growth rate itself, slope 1
    assert float(weight(0.4)) == pytest.approx(0.4, rel=1e-12)
    assert float(slope(0.4)) == pytest.approx(1.0, rel=1e-9)
    # neutral (N_e = 0): below 0.02 log 2 / (2 T), slope about 0.02
    assert 0.0 < float(weight(0.0)) < 0.02 * np.log(2.0) / (2.0 * horizon)
    assert float(slope(0.0)) == pytest.approx(0.0212, abs=1e-4)
    # half weight at N_e = 2 (e^2 over the window), smooth through it
    gamma = 2.0 / horizon
    assert float(weight(gamma)) == pytest.approx(
        0.5 * np.logaddexp(0.0, 4.0) / (2.0 * horizon), rel=1e-12
    )
    fd = (float(weight(gamma + 1e-7)) - float(weight(gamma - 1e-7))) / 2e-7
    assert fd == pytest.approx(float(slope(gamma)), rel=1e-7)


def test_quasilinear_flux_of_a_negative_heat_weight_is_negligible(monkeypatch) -> None:
    """A transient with W_Q < 0 must not lower the objective (it did: W gamma / kperp^2)."""

    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", lambda *a, **k: 0
    )
    _patch_batched_table(
        monkeypatch,
        _row_values(gamma=0.2, kperp_eff2=0.5, linear_heat_flux_weight=-0.5),
    )
    samples = StellaratorITGSampleSet(surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2,))
    cfg = VMEXTransportObjectiveConfig(kind="quasilinear_flux", sample_set=samples)
    value = float(vmex_transport_objective_from_state("s", "t", "i", object(), cfg))
    # Non-negative smooth positive part maps W = -0.5 to exact zero.
    assert value == 0.0


def test_propagator_table_takes_one_horizon_per_sample(monkeypatch) -> None:
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    grid = transport_tables._static_grid_options_from_ky_values(
        _TUBE_SAMPLES.ky_values, min_ny=4
    )

    def table(horizon):
        cfg = VMEXTransportObjectiveConfig(
            sample_set=_TUBE_SAMPLES,
            transport_weights="propagator",
            propagator_horizon=horizon,
        )
        return np.array(
            transport_tables._transport_feature_table_from_state(
                _TUBE_STATE, None, None, None, cfg, grid
            )
        )

    horizons = np.full((2, 2, 3), 8.0)
    horizons[1, 0, 2] = 16.0
    mixed = table(tuple(tuple(map(tuple, a)) for a in horizons.tolist()))
    np.testing.assert_allclose(mixed[1, 0, 2], table(16.0)[1, 0, 2], rtol=1e-12)
    mixed[1, 0, 2] = table(8.0)[1, 0, 2]
    np.testing.assert_allclose(mixed, table(8.0), rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize(
    ("ky_weights", "is_neutral"),
    [(None, False), ((1.0, 0.0, 0.0), False), ((0.0, 0.0, 1.0), True)],
    ids=["gaps", "weighted", "neutral"],
)
def test_propagator_weights_gradient_at_the_default_drive(
    monkeypatch, ky_weights, is_neutral
) -> None:
    """a/L_T = 2.49: narrow branch gaps, positive-drive ky_weights, and a neutral sample.

    The eigenvector weights gave 0.69 relative error at h = 1e-3 on the same tubes.
    """

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    monkeypatch.setattr(
        transport_tables, "flux_tube_geometry_from_vmec_boozer_state", _tube_from_state
    )
    samples = replace(_TUBE_SAMPLES, ky_weights=ky_weights)
    if ky_weights is not None:
        samples = replace(samples, surfaces=(0.4,), alphas=(0.0,))
    cfg = VMEXTransportObjectiveConfig(
        sample_set=samples, transport_weights="propagator"
    )
    objective = jax.jit(
        lambda x: vmex_transport_objective_from_state(x, None, None, None, cfg)
    )
    state = jnp.asarray([1.4, 0.8, 0.18])
    value = float(objective(state))
    grad = np.asarray(jax.grad(objective)(state))
    errors = []
    for h in (1.0e-5, 1.0e-7) if is_neutral else (1.0e-3, 1.0e-5):
        fd = np.asarray(
            [
                (float(objective(state + h * e)) - float(objective(state - h * e)))
                / (2.0 * h)
                for e in jnp.eye(3)
            ]
        )
        if is_neutral:
            assert value == 0.0
            assert np.max(np.abs(grad)) == 0.0 and np.max(np.abs(fd)) == 0.0
        else:
            errors.append(np.max(np.abs(grad - fd)) / np.max(np.abs(fd)))
    if not is_neutral:
        assert value > 0.0 and np.max(np.abs(grad)) > 0.0
        # falls as h^2 (no kink) across narrow branch gaps and weighted ky samples
        assert errors[1] < 1.0e-4 and errors[0] / errors[1] > 1.0e3


# ---- from test_vmex_qa_transport_optimization.py ----


ROOT = REPO_ROOT
EXAMPLES = ROOT / "examples" / "10_vmex_optimization"
QA_SCRIPT = EXAMPLES / "run.py"


def test_docs_scope_the_vmex_example_as_a_linear_proxy() -> None:
    for path in (
        ROOT / "README.md",
        ROOT / "docs/stellarator_optimization.rst",
        ROOT / "docs/examples.rst",
        ROOT / "docs/tutorials.rst",
    ):
        assert "examples/10_vmex_optimization/run.py" in path.read_text(
            encoding="utf-8"
        ), path
    readme = re.sub(r"\s+", " ", (EXAMPLES / "README.md").read_text(encoding="utf-8"))
    assert "[run.py](run.py)" in readme
    assert "not turbulent transport" in readme
    assert "not converged growth rates" in readme
    assert sorted(p.name for p in EXAMPLES.iterdir()) == ["README.md", "run.py"]


def test_readme_scopes_qa_claims_to_finite_window_derivatives() -> None:
    readme = " ".join((ROOT / "README.md").read_text(encoding="utf-8").split())
    docs = " ".join(
        (ROOT / "docs/stellarator_optimization.rst").read_text(encoding="utf-8").split()
    )
    manuscript = " ".join(
        (ROOT / "docs/manuscript_figures.rst").read_text(encoding="utf-8").split()
    )
    assert "finite post-saturation window" in readme
    assert "finite differences across perturbation sizes" in readme
    assert "independent long simulations" in readme
    assert "screening diagnostics" in docs
    assert "finite-difference check" in manuscript
    assert "differentiated window" in manuscript


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        (dict(krylov_dim=1), "at least two"),
        (dict(exponential_krylov_dim=1), "exponential Krylov"),
        (dict(exponential_krylov_dim=4, exponential_horizon=0.0), "exponential Krylov"),
        (dict(max_restarts=0), "must be positive"),
        (dict(sensitivity_krylov_dim=0), "must be positive"),
        (dict(candidate_count=0), "candidate_count"),
        (dict(candidate_count=13), "candidate_count"),
        (dict(max_stability_retries=-1), "non-negative"),
        (dict(tolerance=0.0), "tolerances"),
        (dict(sensitivity_rtol=-1.0), "tolerances"),
        (dict(chunk_horizon=0.0), "chunk_horizon"),
        (dict(stability_probe_count=0), "stability_probe_count"),
        (dict(stability_safety=1.0), "stability_safety"),
        (dict(condition_limit=1.0), "condition_limit"),
        (dict(branch_gap_floor=-1.0), "branch_gap_floor"),
        (dict(sensitivity_preconditioner="ilu"), "sensitivity_preconditioner"),
        (dict(sensitivity_solver="cg"), "sensitivity_solver"),
    ],
)
def test_adaptive_eigensolver_config_refuses_each_unsafe_setting(changes, match):
    AdaptiveLinearEigensolverConfig()
    with pytest.raises(ValueError, match=match):
        AdaptiveLinearEigensolverConfig(**changes)


def test_solver_objective_selector_and_geometry_context_refuse_bad_inputs():
    names = SOLVER_OBJECTIVE_NAMES
    vector = np.arange(len(names), dtype=float)
    assert float(solver_scalar_objective_from_vector(vector, " growth ")) == float(
        solver_scalar_objective_from_vector(vector, "gamma")
    )
    with pytest.raises(ValueError, match="unknown solver objective"):
        solver_scalar_objective_from_vector(vector, "entropy")
    with pytest.raises(ValueError, match="length"):
        solver_scalar_objective_from_vector(vector[:-1])

    analytic = SAlphaGeometry.from_config(CycloneBaseCase().geometry)

    def sampled(n):
        return ensure_flux_tube_geometry_data(
            analytic, jnp.linspace(-jnp.pi, jnp.pi, n, endpoint=False)
        )

    geom = sampled(8)
    for kwargs, match in (
        (dict(n_laguerre=0), "positive"),
        (dict(selected_ky_index=99), "outside the ky grid"),
        (dict(eigensolver="arnoldi"), "dense"),
        (dict(eigensolver="sparse-direct"), "requires a shift"),
        (dict(npol=0), "npol must be a positive integer"),
        (dict(npol=2.5), "npol must be a positive integer"),
    ):
        with pytest.raises(ValueError, match=match):
            solver_growth_rate_from_geometry(geom, **kwargs)
    full = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0))
    with pytest.raises(ValueError, match="exactly one ky"):
        solver_linear_operator_matrix_from_geometry(geom, spectral_grid=full)
    one_ky = select_ky_grid(full, 1)
    with pytest.raises(ValueError, match="spectral_grid carries its own z"):
        solver_growth_rate_from_geometry(geom, spectral_grid=one_ky, npol=3)
    with pytest.raises(ValueError, match="z size"):
        solver_linear_operator_matrix_from_geometry(
            sampled(6),
            spectral_grid=one_ky,
        )


def test_objective_frequency_has_the_sign_of_the_runtime_frequency() -> None:
    """The objective vector's omega equals the runtime eigen solve's on one Cyclone
    k_y (same geometry, grid, parameters and terms): both report -Im(lambda), so the
    ITG mode propagates in the ion diamagnetic direction with omega > 0 (Dimits et
    al., Phys. Plasmas 7, 969 (2000), Fig. 1)."""

    from gkx.workflows.runtime.toml import load_runtime_from_toml
    from gkx.workflows.linear import (
        _prepare_linear_runtime_context,
        run_runtime_linear,
    )

    cfg, _ = load_runtime_from_toml(REPO_ROOT / "examples/01_linear_tokamak/case.toml")
    cfg = replace(cfg, grid=replace(cfg.grid, ntheta=8, nperiod=1))
    kw = dict(n_laguerre=2, n_hermite=6)
    ctx = _prepare_linear_runtime_context(
        cfg,
        ky_target=0.3,
        solver="krylov",
        fit_signal="phi",
        return_state=False,
        initial_state=None,
        status_callback=None,
        **kw,
    )
    runtime = run_runtime_linear(cfg, ky_target=0.3, Nl=2, Nm=6, solver="krylov")
    vector = solver_objective_vector_from_geometry(
        ensure_flux_tube_geometry_data(ctx.geom, ctx.grid.z),
        spectral_grid=ctx.grid,
        params_linear=ctx.params,
        terms=ctx.terms,
        **kw,
    )
    gamma, omega = (
        float(vector[SOLVER_OBJECTIVE_NAMES.index(k)]) for k in ("gamma", "omega")
    )
    rel = 1e-4 if jax.config.read("jax_enable_x64") else 1e-2
    assert runtime.omega > 0.0
    assert gamma == pytest.approx(runtime.gamma, rel=rel)
    assert omega == pytest.approx(runtime.omega, rel=rel)


# ---- finite-time propagator growth ----

from gkx.objectives.finite_time import (
    efolding_growth,
    finite_time_pair,
)
from gkx.objectives.core import (
    finite_time_growth_rate,
    solver_finite_time_growth_from_geometry,
)


def _two_branch(p: jnp.ndarray) -> jnp.ndarray:
    """Non-normal pair ``p + i`` and ``-p - i``: the dominant branch swaps at p = 0."""

    return jnp.asarray([[p + 1j, 2.0], [0.0, -p - 1j]])


def test_finite_time_growth_tends_to_the_dominant_growth_rate() -> None:
    errors = [
        abs(float(finite_time_growth_rate(_two_branch(0.3), horizon)) - 0.3)
        for horizon in (2.0, 5.0, 10.0, 20.0)
    ]  # two windows: what is left decays as exp(-2 gap T)
    assert np.all(np.diff(errors) < 0.0) and errors[-1] < 1.0e-6
    with pytest.raises(ValueError, match="horizon must be positive"):
        finite_time_growth_rate(_two_branch(0.3), 0.0)
    with pytest.raises(ValueError, match="square"):
        finite_time_growth_rate(jnp.ones((2, 3)), 1.0)


def test_finite_time_growth_is_smooth_where_the_dominant_branch_swaps() -> None:
    """At p = 0 the eigenvalue route has slopes -1 and +1; the propagator has one slope."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")

    def growth(p):
        return finite_time_growth_rate(_two_branch(p), 10.0)

    errors = _central_errors(growth, 0.0, (1.0e-3, 1.0e-5))
    assert errors[0] < 1.0e-3 and errors[1] < 1.0e-7
    eigen = jax.grad(lambda p: dominant_real_eigenvalue(_two_branch(p)))(0.0)
    eigen_fd = float(dominant_real_eigenvalue(_two_branch(1.0e-5))) - float(
        dominant_real_eigenvalue(_two_branch(-1.0e-5))
    )
    assert abs(float(eigen)) == pytest.approx(1.0) and abs(eigen_fd) < 1.0e-12


def test_finite_time_growth_of_the_gyrokinetic_operator_matches_central_differences() -> (
    None
):
    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")
    params = replace(_default_gradient_linear_params(), tprim=8.0, kpar_scale=0.6)
    options = dict(
        n_laguerre=2,
        n_hermite=3,
        ny=8,
        ly=12.0,
        selected_ky_index=1,
        params_linear=params,
    )

    def tube(x):
        q, shat, eps = x[0], x[1], x[2]
        theta = jnp.linspace(-jnp.pi, jnp.pi, 16, endpoint=False)
        base = jnp.cos(theta) + shat * theta * jnp.sin(theta)
        return flux_tube_geometry_from_mapping(
            {
                "theta": theta,
                "gradpar": jnp.ones_like(theta) / q,
                "bmag": 1.0 / (1.0 + eps * jnp.cos(theta)),
                "bgrad": eps * jnp.sin(theta) / (q * (1.0 + eps * jnp.cos(theta))),
                "gds2": 1.0 + (shat * theta) ** 2,
                "gds21": -(shat**2) * theta,
                "gds22": shat**2 * jnp.ones_like(theta),
                "cvdrift": base,
                "gbdrift": base,
                "cvdrift0": -shat * jnp.sin(theta),
                "gbdrift0": -shat * jnp.sin(theta),
                "q": q,
                "s_hat": shat,
                "epsilon": eps,
                "nfp": 1,
            },
            source_model="test",
            validate_finite=False,
        )

    x0 = jnp.asarray([1.4, 0.8, 0.18])
    gamma = float(solver_growth_rate_from_geometry(tube(x0), **options))
    late = [
        float(solver_finite_time_growth_from_geometry(tube(x0), horizon=t, **options))
        for t in (32.0, 128.0)
    ]
    assert gamma > 0.3 and abs(late[1] - gamma) < 0.5 * abs(late[0] - gamma)
    growth = jax.jit(
        lambda x: solver_finite_time_growth_from_geometry(
            tube(x), horizon=8.0, **options
        )
    )
    grad = np.asarray(jax.grad(growth)(x0))
    h = 1.0e-5
    fd = np.asarray(
        [
            (float(growth(x0 + h * e)) - float(growth(x0 - h * e))) / (2 * h)
            for e in jnp.eye(3)
        ]
    )
    assert np.max(np.abs(grad - fd)) / np.max(np.abs(fd)) < 1.0e-7


def _central_errors(f, x, steps):
    grad = float(jax.grad(f)(x))
    return [
        abs(grad - (float(f(x + h)) - float(f(x - h))) / (2 * h)) / max(abs(grad), 1.0)
        for h in steps
    ]


@pytest.mark.parametrize("shift", [40.0, -40.0])
def test_finite_time_growth_survives_large_horizon_times_growth(shift: float) -> None:
    """2 T max Re(lambda) = +-800 for the two windows; exp(+-800) is out of range."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")

    def growth(p, c=shift):
        return finite_time_growth_rate(_two_branch(p) + c * jnp.eye(2), 10.0)

    value = float(growth(0.0))
    assert np.isfinite(value) and value == pytest.approx(
        shift + float(growth(0.0, 0.0))
    )
    errors = _central_errors(growth, 0.0, (1.0e-3, 1.0e-5))
    assert errors[0] < 1.0e-3 and errors[1] < 1.0e-7


def _jordan(eps, size):
    """Defective at eps = 0: blocks [[a, 1], [eps, a]] with eigenvalues a +- sqrt(eps)."""

    blocks = [(0.2 + 0.5j, 0.0), (0.1 - 0.3j, 0.5)][: size // 2]
    a = jnp.zeros((size, size), complex)
    for i, (diag, coupling) in enumerate(blocks):
        k = 2 * i
        a = a.at[k, k].set(diag).at[k + 1, k + 1].set(diag)
        a = a.at[k, k + 1].set(1.0).at[k + 1, k].set(eps)
        if i:
            a = a.at[0, k].set(coupling).at[1, k + 1].set(coupling)
    return a


@pytest.mark.parametrize("size", [2, 4])
def test_finite_time_growth_is_smooth_at_an_exceptional_point(size: int) -> None:
    """At eps = 0 the dominant Re(lambda) = 0.2 + sqrt(max(eps, 0)) has infinite slope."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")

    def growth(eps):
        return finite_time_growth_rate(_jordan(eps, size), 5.0)

    errors = _central_errors(growth, 0.0, (1.0e-3, 1.0e-5))
    assert errors[0] < 1.0e-4 and errors[1] < 1.0e-7
    # the eigenvalue route: its implicit derivative divides by the vanishing gap
    eigen = float(jax.grad(lambda e: dominant_real_eigenvalue(_jordan(e, size)))(0.0))
    assert not np.isfinite(eigen) or abs(eigen) > 1.0e6


def test_two_window_bias_at_a_jordan_block_is_log_2_over_t() -> None:
    """Size-2 block: ||M(t)||_F ~ t exp(0.2 t), so two windows leave log 2 / T + O(1/T^2)."""

    bias = float(finite_time_growth_rate(_jordan(0.0, 2), 128.0)) - 0.2
    assert bias == pytest.approx(np.log(2.0) / 128.0, rel=1e-2)


def test_two_window_growth_at_a_high_frequency_crossing() -> None:
    """Re(lambda) = +-0.01 swap at p = 0 with Im(lambda) = +-0.5 (the windows beat)."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 finite-difference gate")

    def crossing(p):
        a = jnp.asarray([[p + 0.01 + 0.5j, 2.0], [0.0, -p - 0.01 - 0.5j]])
        return finite_time_growth_rate(a, 64.0)

    assert abs(float(crossing(0.0)) - 0.01) < 2.0e-3
    errors = _central_errors(crossing, 0.0, (1.0e-3, 1.0e-5))
    assert errors[0] < 5.0e-3 and errors[1] < 1.0e-6 and errors[0] / errors[1] > 1.0e3


# ---- free-energy metric of the trace propagator ----

from gkx.objectives.finite_time import free_energy_metric


def _cyclone_context(nz: int = 16, **options: Any) -> Any:
    from gkx.objectives.core import _solver_geometry_context

    lx = options.pop("lx", 6.0)
    grid = GridConfig(Nx=options.get("nx", 1), Ny=4, Nz=nz, Lx=lx, Ly=12.0)
    geom = sample_flux_tube_geometry(
        SAlphaGeometry.from_config(CycloneBaseCase().geometry),
        build_spectral_grid(grid).z,
    )
    kw: dict[str, Any] = dict(selected_ky_index=1, nx=1, ny=4, lx=lx, ly=12.0)
    kw.update(n_laguerre=2, n_hermite=3, params_linear=None, terms=None)
    return _solver_geometry_context(geom, **{**kw, **options})


def _metric(context: Any) -> jnp.ndarray:
    vol = fieldline_quadrature_weights(context.geometry, context.grid)[0]
    return free_energy_metric(
        context.cache, context.linear_params, vol, context.state_shape
    )


@pytest.mark.parametrize(
    "options",
    [{}, {"selected_ky_index": 0, "nx": 4, "lx": 20.0 * np.pi}],
    ids=["ky>0", "zonal"],
)
def test_free_energy_metric_is_the_free_energy_budget(options) -> None:
    """g^H P g / 2 is free_energy_budget's W; the zonal case (kx_min 0.1) carries
    the adiabatic-electron <phi> correction, and P's 1/b eigenvalue with it."""

    from gkx.operators.linear.params import linear_terms_to_term_config
    from gkx.operators.nonlinear.rhs import free_energy_budget

    context = _cyclone_context(**options)
    p = np.asarray(_metric(context))
    vol = fieldline_quadrature_weights(context.geometry, context.grid)[0]
    terms = linear_terms_to_term_config(context.linear_terms)
    rng = np.random.default_rng(8)
    for _ in range(3):
        g = rng.normal(size=p.shape[0]) + 1j * rng.normal(size=p.shape[0])
        state = jnp.reshape(jnp.asarray(g), context.state_shape)
        args = (context.cache, context.linear_params, terms, vol)
        budget = float(free_energy_budget(state, state, 0.0, *args)[0])
        assert 0.5 * np.real(g.conj() @ p @ g) == pytest.approx(budget, rel=1e-13)
    eigenvalues = np.linalg.eigvalsh(p)
    assert eigenvalues[0] > 0.05 and (eigenvalues[-1] / eigenvalues[0] > 100) == (
        "nx" in options
    )


def test_zero_drive_operator_conserves_the_free_energy() -> None:
    """Collisionless, undriven: P A + A^H P = 0, so the weighted growth is zero
    at every horizon while the Euclidean norm reports transient growth."""

    from gkx.objectives.core import _solver_operator_matrix

    params = replace(_default_gradient_linear_params(), fprim=0.0, tprim=0.0)
    off = dict(collisions=0.0, hypercollisions=0.0, end_damping=0.0, apar=0.0)
    terms = LinearTerms(bpar=0.0, **off)
    context = _cyclone_context(params_linear=params, terms=terms, ly=2 * np.pi / 0.7)
    a, p = _solver_operator_matrix(context), _metric(context)
    residual = jnp.linalg.norm(p @ a + a.conj().T @ p) / jnp.linalg.norm(p @ a)
    assert float(residual) < 1e-14
    weighted = float(jnp.real(finite_time_pair(a, 1.0, p)[0]))
    euclidean = float(jnp.real(finite_time_pair(a, 1.0)[0]))
    assert abs(weighted) < 1e-10 and euclidean > 1e-3


def test_free_energy_and_euclidean_traces_agree_at_long_horizons_only() -> None:
    """Cyclone drive, ky 0.52 (gamma 0.067): equal at T = 512, apart at T = 8."""

    geom = sample_flux_tube_geometry(
        SAlphaGeometry.from_config(CycloneBaseCase().geometry), _analytic_theta()
    )

    def rows(horizon):
        return [
            np.asarray(
                solver_objective_vector_from_geometry(
                    geom,
                    eigensolver="finite-time",
                    horizon=horizon,
                    propagator_metric=metric,
                    **_ANALYTIC_GRID,
                )  # fmt: skip
            )
            for metric in ("euclidean", "free_energy")
        ]

    euclidean, weighted = rows(512.0)
    np.testing.assert_allclose(weighted[[0, 2, 3]], euclidean[[0, 2, 3]], rtol=1e-8)
    euclidean, weighted = rows(8.0)
    assert weighted[0] < 0.95 * euclidean[0] and weighted[3] < 0.97 * euclidean[3]
    with pytest.raises(ValueError, match="metric must be"):
        solver_objective_vector_from_geometry(
            geom, eigensolver="finite-time", propagator_metric="energy"
        )
    with pytest.raises(ValueError, match="metric must be"):
        solver_objective_vector_from_geometry(geom, propagator_metric="energy")
    grid = select_ky_grid(
        build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0)), 1
    )
    masked = replace(grid, dealias_mask=jnp.zeros_like(grid.dealias_mask))
    with pytest.raises(ValueError, match="dealias_mask"):
        solver_objective_vector_from_geometry(
            geom,
            spectral_grid=masked,
            eigensolver="finite-time",
            propagator_metric="free_energy",
        )
    with pytest.raises(ValueError, match="electrostatic"):
        solver_objective_vector_from_geometry(
            geom,
            eigensolver="finite-time",
            propagator_metric="free_energy",
            params_linear=replace(_default_gradient_linear_params(), beta=0.01),
            terms=replace(_default_gradient_linear_terms(), apar=1.0),
            **_ANALYTIC_GRID,
        )


def test_free_energy_metric_rejects_dealiased_cache_directly() -> None:
    """Direct free_energy_metric call fails loudly on dealiased grids instead of NaN Cholesky."""

    from gkx.operators.linear.cache_builder import build_linear_cache

    grid = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0))
    geom = SAlphaGeometry.from_config(CycloneBaseCase().geometry)
    params = _default_gradient_linear_params()
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=3)
    vol = fieldline_quadrature_weights(geom, grid)[0]
    shape = (1, 2, 3, grid.ky.size, grid.kx.size, grid.z.size)
    with pytest.raises(ValueError, match="dealias_mask has False entries"):
        free_energy_metric(cache, params, vol, shape)


def test_dominant_eigenpair_converges_for_odd_parity_and_slab_kz_modes() -> None:
    """Inverse-iteration seed basis handles eigenvectors orthogonal to ones."""

    if not bool(jax.config.read("jax_enable_x64")):
        pytest.skip("float64 eigenpair residual and gradient gate")

    from gkx.geometry import SlabGeometry
    from gkx.objectives.core import (
        _dominant_linear_branch,
        _solver_geometry_context,
        _solver_operator_matrix,
        solver_growth_rate_from_geometry,
    )
    from gkx.objectives.eigen import dominant_eigenpair, dominant_real_eigenvalue

    def odd_matrix(alpha: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray([[1.0 + alpha, -1.0], [-1.0, 1.0]], dtype=jnp.complex128)

    alpha0 = jnp.asarray(0.0, dtype=jnp.float64)
    eig, vec = dominant_eigenpair(
        lambda a, x: odd_matrix(a) @ x, 2, jnp.complex128, alpha0
    )
    residual = float(
        jnp.linalg.norm(odd_matrix(alpha0) @ vec - eig * vec) / jnp.linalg.norm(vec)
    )
    assert residual < 1.0e-14
    grad_ad = float(jax.grad(lambda a: dominant_real_eigenvalue(odd_matrix(a)))(alpha0))
    assert grad_ad == pytest.approx(0.5, rel=1.0e-12, abs=1.0e-12)

    slab_grid = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=16, Lx=6.0, Ly=10.0))
    slab = sample_flux_tube_geometry(SlabGeometry(), slab_grid.z)
    p_slab = LinearParams(tprim=8.0, fprim=0.0, nu=0.0, hypercollisions_const=0.0)
    ctx = _solver_geometry_context(
        slab,
        selected_ky_index=1,
        nx=1,
        ny=4,
        lx=6.0,
        ly=10.0,
        n_laguerre=2,
        n_hermite=4,
        params_linear=p_slab,
        terms=None,
    )
    matrix = _solver_operator_matrix(ctx)
    branch = _dominant_linear_branch(ctx)
    flat = branch.state.reshape(-1)
    slab_residual = float(
        jnp.linalg.norm(matrix @ flat - branch.eigenvalue * flat)
        / jnp.linalg.norm(flat)
    )
    assert float(jnp.real(branch.eigenvalue)) > 0.1
    assert slab_residual < 1.0e-13

    def slab_gamma(tprim: jnp.ndarray) -> jnp.ndarray:
        params = LinearParams(tprim=tprim, fprim=0.0, nu=0.0, hypercollisions_const=0.0)
        return solver_growth_rate_from_geometry(
            slab,
            selected_ky_index=1,
            nx=1,
            ny=4,
            lx=6.0,
            ly=10.0,
            n_laguerre=2,
            n_hermite=4,
            params_linear=params,
        )

    tp = jnp.asarray(8.0, dtype=jnp.float64)
    ad = float(jax.grad(slab_gamma)(tp))
    step = 1.0e-6
    fd = (float(slab_gamma(tp + step)) - float(slab_gamma(tp - step))) / (2.0 * step)
    assert ad == pytest.approx(fd, rel=1.0e-7)


def test_free_energy_trace_weight_gradient_reaches_the_metric() -> None:
    """jax.grad of W_Q at T = 64 in (q, s_hat, eps), through A(x) and P(x)."""

    theta = _analytic_theta()

    def weight(x):
        geom = sample_flux_tube_geometry(
            SAlphaGeometry(q=x[0], s_hat=x[1], epsilon=x[2], R0=2.77778), theta
        )
        return solver_objective_vector_from_geometry(
            geom, eigensolver="finite-time", horizon=64.0,
            propagator_metric="free_energy", **_ANALYTIC_GRID,
        )[3]  # fmt: skip

    grad, errors = _central_difference_convergence(
        weight, jnp.asarray([1.4, 0.8, 0.18])
    )
    assert np.all(np.isfinite(grad)) and np.all(grad != 0.0)
    _assert_second_order_agreement(errors)


def test_trace_weights_do_not_change_when_field_dark_columns_are_rotated() -> None:
    """95 of 96 columns carry no phi and the block's total |phi|^2 is 1e-28: a
    unitary mix of the columns must leave the traces, and so the weights, alone."""

    from gkx.objectives.core import (
        _DominantLinearBranch,
        _linear_rhs_phi,
        _linear_transport_weights,
    )

    context = _cyclone_context()
    n, shape = int(np.prod(context.state_shape)), context.state_shape
    rng = np.random.default_rng(7)
    x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    m0 = np.broadcast_to((np.arange(3) == 0)[None, :, None, None, None], shape)
    x[m0.reshape(-1), 1:] = 0.0  # columns 1.. have no m = 0 moment, so no phi

    def weights(block):
        state = jnp.reshape(block.T, (-1, *shape))
        phi = jax.vmap(lambda g: _linear_rhs_phi(g, context)[1])(state)
        w = _linear_transport_weights(
            context.geometry, context, _DominantLinearBranch(0j, state, phi)
        )
        return np.asarray([w.kperp_eff2, w.heat_flux_weight, w.particle_flux_weight])

    vol = fieldline_quadrature_weights(context.geometry, context.grid)[0]
    phi0 = _linear_rhs_phi(jnp.reshape(x[:, 0], shape), context)[1]
    norm = float(jnp.sum(jnp.abs(phi0) ** 2 * 2.0 * vol))  # fac 2 on ky > 0
    x = jnp.asarray(x * np.sqrt(1.0e-28 / norm))
    dft = jnp.asarray(np.fft.fft(np.eye(n)) / np.sqrt(n))
    np.testing.assert_allclose(weights(x @ dft), weights(x), rtol=1e-10, atol=1e-14)


def test_reference_wout_from_context_derives_real_scales_refuses_incomplete_and_preserves_ad(
    monkeypatch,
) -> None:
    """vmex_reference_wout_from_state rejects incomplete inputs, computes real
    Aminor_p/phi/pres without VMEX installed, and preserves JAX AD through scales."""

    from gkx.geometry.vmec_boozer_core import (
        _raw_metric_profiles,
        _resolve_reference_scales,
        vmex_reference_wout_from_state,
    )
    import gkx.objectives.vmec_transport as vmec_transport_mod
    from gkx.objectives.vmec_transport import _reference_wout_from_context

    # 1. Incomplete contexts (including mixed real phiedge without setup/trig/R_cos)
    # must raise ValueError instead of silently falling back to stub values.
    mixed_ctx = SimpleNamespace(
        static=SimpleNamespace(cfg=SimpleNamespace(nfp=2)),
        indata=SimpleNamespace(phiedge=0.0838573),
        signgs=-1,
    )
    with pytest.raises(ValueError, match="toroidal flux phi"):
        _reference_wout_from_context(mixed_ctx)

    phips = np.array([0.0, -0.0133463, -0.0133463, -0.0133463, -0.0133463])
    no_state_ctx = SimpleNamespace(
        static=SimpleNamespace(
            setup=SimpleNamespace(signgs=-1, phips=phips, sqrts=np.sqrt([0.0, 1.0])),
            trig=SimpleNamespace(wint=np.ones((4, 4)) / 16.0),
        ),
        indata=SimpleNamespace(nfp=2),
    )
    with pytest.raises(ValueError, match="Aminor_p"):
        _reference_wout_from_context(no_state_ctx, state=None)

    # 2. Synthetic VMEX state + runtime with monkeypatched statephysics._field_chain
    # exercises the full Aminor_p / phi / pres derivation without requiring vmex.
    theta_grid = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
    wint = np.full((theta_grid.size,), 1.0 / float(theta_grid.size))

    def fake_field_chain(state, _runtime):
        a = state.a_scale
        r0 = 1.5
        r_even = jnp.stack(
            [jnp.full_like(theta_grid, r0), r0 + a * jnp.cos(theta_grid)]
        )
        r_odd = jnp.zeros_like(r_even)
        dz_even = jnp.stack([jnp.zeros_like(theta_grid), a * jnp.cos(theta_grid)])
        dz_odd = jnp.zeros_like(dz_even)
        geom = SimpleNamespace(
            R_even=r_even,
            R_odd=r_odd,
            dZ_dtheta_even=dz_even,
            dZ_dtheta_odd=dz_odd,
        )
        mu0 = 4.0e-7 * np.pi
        fields = SimpleNamespace(pressure=jnp.asarray([99.0, 2.0 * mu0, 1.0 * mu0]))
        return geom, None, None, fields, None

    fake_vmex = ModuleType("vmex")
    fake_core = ModuleType("vmex.core")
    fake_sp = ModuleType("vmex.core.statephysics")
    fake_sp._field_chain = fake_field_chain  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vmex", fake_vmex)
    monkeypatch.setitem(sys.modules, "vmex.core", fake_core)
    monkeypatch.setitem(sys.modules, "vmex.core.statephysics", fake_sp)

    runtime_res = SimpleNamespace(
        setup=SimpleNamespace(signgs=None, phips=phips, sqrts=np.array([0.0, 1.0])),
        trig=SimpleNamespace(wint=wint),
        resolution=SimpleNamespace(nfp=3),
    )
    state_obj = SimpleNamespace(R_cos=jnp.ones((2, 2)), a_scale=jnp.asarray(0.25))
    ctx_res = SimpleNamespace(static=runtime_res, indata=SimpleNamespace(), signgs=-1)
    wout_res = _reference_wout_from_context(ctx_res, state=state_obj)
    rtol = 1.0e-12 if bool(jax.config.read("jax_enable_x64")) else 1.0e-5
    assert wout_res.nfp == 3
    assert wout_res.signgs == -1
    assert float(wout_res.Aminor_p) == pytest.approx(0.25, rel=rtol)
    assert float(wout_res.phi[-1]) == pytest.approx(
        -2.0 * np.pi * (-0.0133463), rel=rtol
    )
    np.testing.assert_allclose(
        np.asarray(wout_res.pres), np.array([0.0, 2.0, 1.0]), rtol=rtol
    )

    # Check nfp fallback via runtime.cfg when indata and resolution lack nfp.
    runtime_cfg = SimpleNamespace(
        setup=SimpleNamespace(signgs=-1, phips=phips, sqrts=np.array([0.0, 1.0])),
        trig=SimpleNamespace(wint=wint),
        cfg=SimpleNamespace(nfp=4),
    )
    wout_cfg = vmex_reference_wout_from_state(state_obj, runtime_cfg, SimpleNamespace())
    assert wout_cfg.nfp == 4

    # 3. JAX JIT + reverse-mode AD through vmex_reference_wout_from_state and
    # _resolve_reference_scales (both concrete and traced).
    def b_ref_from_state_scale(a_scale):
        st = SimpleNamespace(R_cos=jnp.ones((2, 2)), a_scale=a_scale)
        w = vmex_reference_wout_from_state(st, runtime_cfg, SimpleNamespace(nfp=2))
        scales = _resolve_reference_scales(w, reference_length=None, reference_b=None)
        return scales.magnetic_field

    b0 = float(jax.jit(b_ref_from_state_scale)(jnp.asarray(0.25)))
    da = float(jax.grad(b_ref_from_state_scale)(jnp.asarray(0.25)))
    assert da == pytest.approx(-2.0 * b0 / 0.25, rel=rtol)

    concrete_scales = _resolve_reference_scales(
        wout_cfg, reference_length=None, reference_b=None
    )
    assert isinstance(concrete_scales.length, float)
    assert isinstance(concrete_scales.magnetic_field, float)
    assert concrete_scales.magnetic_field == pytest.approx(b0, rel=rtol)
    explicit_b_scales = _resolve_reference_scales(
        wout_cfg, reference_length=0.5, reference_b=1.25
    )
    assert explicit_b_scales.length == pytest.approx(0.5)
    assert explicit_b_scales.magnetic_field == pytest.approx(1.25)

    # Explicit wout missing Aminor_p, missing/empty phi, or non-positive/non-finite
    # scales must raise ValueError rather than silently substituting 1.0.
    for bad_wout, match in (
        (SimpleNamespace(phi=np.array([0.0, 2.0 * np.pi]), signgs=-1), "Aminor_p"),
        (SimpleNamespace(Aminor_p=None, phi=np.array([0.0, 2.0 * np.pi])), "Aminor_p"),
        (SimpleNamespace(Aminor_p=0.25, signgs=-1), "wout.phi"),
        (SimpleNamespace(Aminor_p=0.25, phi=np.array([])), "wout.phi"),
        (SimpleNamespace(Aminor_p=0.0, phi=np.array([0.0, 2.0 * np.pi])), "positive"),
        (
            SimpleNamespace(Aminor_p=-0.25, phi=np.array([0.0, 2.0 * np.pi])),
            "positive",
        ),
        (
            SimpleNamespace(Aminor_p=np.nan, phi=np.array([0.0, 2.0 * np.pi])),
            "positive",
        ),
        (SimpleNamespace(Aminor_p=0.25, phi=np.array([0.0, 0.0])), "magnetic field"),
    ):
        with pytest.raises(ValueError, match=match):
            _resolve_reference_scales(bad_wout, reference_length=None, reference_b=None)

    # 4. _raw_metric_profiles stays differentiable with respect to traced scales.
    def gds2_mean_from_a(a_scale):
        st = SimpleNamespace(R_cos=jnp.ones((2, 2)), a_scale=a_scale)
        w = vmex_reference_wout_from_state(st, runtime_cfg, SimpleNamespace(nfp=2))
        scales = _resolve_reference_scales(w, reference_length=None, reference_b=None)
        req = SimpleNamespace(base_Rcos=jnp.ones((1,)), torflux=0.5)
        prof = SimpleNamespace(s_hat=jnp.asarray(0.4))
        mstate = SimpleNamespace(
            metric_bmag_sq=jnp.ones((4,)),
            g_sup_psi_psi_safe=jnp.full((4,), 2.0),
            local_shear_l1=jnp.full((4,), 0.5),
        )
        return jnp.mean(_raw_metric_profiles(req, scales, prof, mstate).gds2)

    assert np.isfinite(float(jax.grad(gds2_mean_from_a)(jnp.asarray(0.25))))

    # 5. vmex_transport_objective_from_state derives wout_reference when None
    # and static is supplied, and VMEXGKXTransportObjective.J delegates via ctx.
    seen_wout: list[Any] = []
    monkeypatch.setattr(
        vmec_transport_mod,
        "_transport_objective_raw_value_from_state",
        lambda _s, _rt, _inp, w_ref, _cfg: (
            seen_wout.append(w_ref) or jnp.asarray(float(w_ref.Aminor_p))
        ),
    )
    val_direct = vmex_transport_objective_from_state(
        state_obj,
        runtime_cfg,
        SimpleNamespace(nfp=4),
        None,
        VMEXTransportObjectiveConfig(),
    )
    assert float(val_direct) == pytest.approx(0.25, rel=rtol)
    assert len(seen_wout) == 1 and float(seen_wout[0].Aminor_p) == pytest.approx(0.25)
    val_cb = VMEXGKXTransportObjective().J(ctx_res, state_obj)
    assert float(val_cb) == pytest.approx(0.25, rel=rtol)


@pytest.mark.integration
@pytest.mark.slow
def test_vmex_transport_default_wout_matches_real_wout_and_differentiates_aminor() -> (
    None
):
    """VMEXGKXTransportObjective with default wout_reference=None matches real wout geometry,
    growth rate, and heat-flux objective to < 1e-12, and differentiates through Aminor_p(state)."""

    pytest.importorskip("vmex")
    pytest.importorskip("booz_xform_jax")
    from gkx.geometry.vmec_boozer_core import (
        flux_tube_geometry_from_vmec_boozer_state,
        load_solved_vmex_case,
    )
    from gkx.objectives.vmec_transport import _reference_wout_from_context

    inp, state, runtime, wout = load_solved_vmex_case("LandremanPaul2021_QA_lowres")
    ctx = SimpleNamespace(static=runtime, indata=inp, signgs=runtime.setup.signgs)
    wout_ctx = _reference_wout_from_context(ctx, state=state)
    assert float(wout_ctx.Aminor_p) == pytest.approx(float(wout.Aminor_p), rel=1.0e-12)
    assert float(wout_ctx.phi[-1]) == pytest.approx(float(wout.phi[-1]), rel=1.0e-12)

    g_real = flux_tube_geometry_from_vmec_boozer_state(
        state, runtime, inp, wout, torflux=0.5, alpha=0.0, ntheta=32, mboz=21, nboz=21
    )
    g_ctx = flux_tube_geometry_from_vmec_boozer_state(
        state,
        runtime,
        inp,
        wout_ctx,
        torflux=0.5,
        alpha=0.0,
        ntheta=32,
        mboz=21,
        nboz=21,
    )
    for attr in (
        "gradpar_value",
        "bmag_profile",
        "gds2_profile",
        "gds21_profile",
        "gds22_profile",
        "gb_profile",
        "cv_profile",
        "s_hat",
    ):
        np.testing.assert_allclose(
            np.asarray(getattr(g_ctx, attr), dtype=float),
            np.asarray(getattr(g_real, attr), dtype=float),
            rtol=1.0e-12,
            atol=1.0e-12,
        )

    samples = StellaratorITGSampleSet(
        surfaces=(0.5,), alphas=(0.0,), ky_values=(0.2, 0.4)
    )
    for kind in ("growth", "nonlinear_window_heat_flux"):
        cfg = VMEXTransportObjectiveConfig(
            kind=kind, sample_set=samples, ntheta=16, validate_finite=False
        )
        val_auto = float(VMEXGKXTransportObjective(config=cfg).J(ctx, state))
        val_real = float(
            VMEXGKXTransportObjective(config=cfg, wout_reference=wout).J(ctx, state)
        )
        assert val_auto == pytest.approx(val_real, rel=1.0e-12, abs=1.0e-14)

    cfg = VMEXTransportObjectiveConfig(
        sample_set=samples, ntheta=16, validate_finite=False
    )
    obj_auto = VMEXGKXTransportObjective(config=cfg)
    obj_real = VMEXGKXTransportObjective(config=cfg, wout_reference=wout)

    def loss_auto(x):
        return obj_auto.J(ctx, replace(state, Z_sin=state.Z_sin * (1.0 + x)))

    def loss_fixed(x):
        return obj_real.J(ctx, replace(state, Z_sin=state.Z_sin * (1.0 + x)))

    grad_auto = float(jax.grad(loss_auto)(0.0))
    h = 1.0e-6
    fd_auto = (float(loss_auto(h)) - float(loss_auto(-h))) / (2.0 * h)
    assert abs(fd_auto - grad_auto) <= 1.0e-5 * abs(fd_auto), (grad_auto, fd_auto)
    grad_fixed = float(jax.grad(loss_fixed)(0.0))
    assert abs(grad_auto - grad_fixed) > 0.01 * abs(grad_fixed)


def test_ensemble_gradient_diagnostics_coherence_edge_cases_and_gkx_window() -> None:
    """Ensemble gradient diagnostics track variance, SNR, cosine coherence, and GKX windows."""
    from dataclasses import replace
    from gkx.config import GridConfig
    from gkx.core_grid import build_spectral_grid
    from gkx.geometry import SAlphaGeometry
    from gkx.objectives.autodiff_validation import ensemble_gradient_diagnostics
    from gkx.operators.linear.params import LinearParams
    from gkx.solvers.nonlinear.transport_window import (
        nonlinear_heat_flux_ensemble_window,
        nonlinear_heat_flux_window,
    )
    from gkx.terms.config import TermConfig

    # 1. Coherent analytic ensemble
    scales = [jnp.asarray(1.0), jnp.asarray(2.0), jnp.asarray(3.0)]
    x0 = jnp.asarray([1.5, -2.0])
    diag = ensemble_gradient_diagnostics(
        lambda s, x: s * (2.0 * x[0] - 3.0 * x[1]), scales, x0
    )
    assert diag.n_seeds == 3
    np.testing.assert_allclose(diag.grad_mean, [4.0, -6.0], rtol=1e-12)
    assert diag.mean_pairwise_cosine == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(diag.sign_agreement, [1.0, 1.0])
    payload = diag.to_dict()
    assert payload["n_seeds"] == 3 and len(payload["value_per_seed"]) == 3

    # 2. Opposing directions, identical seeds (zero SEM -> inf SNR), and zero gradient
    opp = ensemble_gradient_diagnostics(
        lambda s, x: s * jnp.sum(x), [jnp.asarray(1.0), jnp.asarray(-1.0)], x0
    )
    assert opp.mean_pairwise_cosine == pytest.approx(-1.0, abs=1e-12)
    ident = ensemble_gradient_diagnostics(
        lambda _s, x: 3.0 * x[0], [jnp.asarray(0.0), jnp.asarray(1.0)], x0
    )
    assert np.isinf(ident.grad_snr[0]) and ident.grad_snr[1] == 0.0
    zero_g = ensemble_gradient_diagnostics(
        lambda _s, x: 0.0 * x[0], [jnp.asarray(0.0), jnp.asarray(1.0)], x0
    )
    assert zero_g.mean_pairwise_cosine == 0.0 and np.all(zero_g.grad_snr == 0.0)
    # Mixed valid + inf + nan columns: valid column intact, non-finite columns all NaN
    x3 = jnp.asarray([1.5, 2.0, 3.0])
    mixed_states = [
        jnp.asarray([1.0, 1.0, 1.0]),
        jnp.asarray([3.0, jnp.inf, jnp.nan]),
    ]
    mixed = ensemble_gradient_diagnostics(
        lambda s, x: s[0] * x[0] + s[1] * x[1] + s[2] * x[2], mixed_states, x3
    )
    assert np.isnan(mixed.value_mean) and np.isnan(mixed.value_sem)
    assert np.isnan(mixed.mean_pairwise_cosine)
    assert mixed.grad_mean[0] == pytest.approx(2.0)
    assert mixed.grad_sem[0] == pytest.approx(1.0)
    assert mixed.grad_snr[0] == pytest.approx(2.0)
    assert mixed.sign_agreement[0] == pytest.approx(1.0)
    for col in (1, 2):
        assert np.isnan(mixed.grad_mean[col])
        assert np.isnan(mixed.grad_sem[col])
        assert np.isnan(mixed.grad_snr[col])
        assert np.isnan(mixed.sign_agreement[col])

    # Single-component inf and nan cases never report inf/0 SNR or 1.0 sign agreement
    for bad in (jnp.inf, jnp.nan):
        bad_diag = ensemble_gradient_diagnostics(
            lambda s, x: s * x, [jnp.asarray(1.0), jnp.asarray(bad)], jnp.asarray(1.0)
        )
        assert np.isnan(bad_diag.value_mean) and np.isnan(bad_diag.value_sem)
        assert np.isnan(bad_diag.grad_mean[0]) and np.isnan(bad_diag.grad_sem[0])
        assert np.isnan(bad_diag.grad_snr[0]) and np.isnan(bad_diag.sign_agreement[0])
        assert np.isnan(bad_diag.mean_pairwise_cosine)

    # 3. Validation errors
    with pytest.raises(ValueError, match="at least two"):
        ensemble_gradient_diagnostics(
            lambda s, x: s * x, [jnp.asarray(1.0)], jnp.asarray(1.0)
        )
    with pytest.raises(ValueError, match="at least one scalar"):
        ensemble_gradient_diagnostics(
            lambda s, _x: s, [jnp.asarray(1.0), jnp.asarray(2.0)], ()
        )

    # 4. Real GKX nonlinear window consistency with nonlinear_heat_flux_ensemble_window
    grid = build_spectral_grid(GridConfig(Nx=4, Ny=4, Nz=8, Lx=12.0, Ly=12.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18)
    params = LinearParams(tprim=2.49, fprim=0.8, D_hyper=0.05)
    terms = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)
    dtype = jnp.complex128 if bool(jax.config.read("jax_enable_x64")) else jnp.complex64
    states = jnp.stack(
        [
            jnp.zeros((1, 2, 4, grid.ky.size, grid.kx.size, grid.z.size), dtype=dtype)
            .at[0, 0, 0, 1, 1, :]
            .set(amp + 0.01j * k)
            for k, amp in enumerate((0.04, 0.05, 0.06))
        ]
    )

    def one_seed(state, tprim_val):
        return nonlinear_heat_flux_window(
            state,
            grid,
            geom,
            replace(params, tprim=jnp.asarray([tprim_val])),
            dt=0.05,
            steps=3,
            method="rk2",
            terms=terms,
        )

    gkx_diag = ensemble_gradient_diagnostics(one_seed, states, jnp.asarray(2.49))
    ens_grad = jax.grad(
        lambda tprim_val: nonlinear_heat_flux_ensemble_window(
            states,
            grid,
            geom,
            replace(params, tprim=jnp.asarray([tprim_val])),
            dt=0.05,
            steps=3,
            method="rk2",
            terms=terms,
        )
    )(jnp.asarray(2.49))
    tol = 1e-12 if bool(jax.config.read("jax_enable_x64")) else 1e-5
    np.testing.assert_allclose(gkx_diag.grad_mean[0], float(ens_grad), rtol=tol)
    assert -1.0 <= gkx_diag.mean_pairwise_cosine <= 1.0
