"""Matrix-free linear solver core: Krylov/Arnoldi, shift-invert, preconditioners.

The first half exercises the matrix-free linear stack -- Arnoldi and its
breakdown thresholds, Ritz selection, shift-invert and its fallback policy, the
physics preconditioners and the adaptive propagator. The second half (absorbed
from test_dot_precision_guard.py) asserts the precision contract on the very
contractions the first half runs; its full rationale is kept verbatim at the
origin marker below.
"""

from __future__ import annotations

from dataclasses import replace
from gkx.config import CycloneBaseCase, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.geometry.differentiable import _damped_gauss_newton_step
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import (
    LinearParams,
    LinearTerms,
    Species,
    build_linear_params,
    linear_terms_to_term_config,
)
import gkx.solvers.linear.implicit as implicit
from support.helpers import by_precision, requires_paired_solvax
from types import SimpleNamespace
import inspect
import re
import gkx.solvers.linear.adaptive_propagator as ap
import gkx.solvers.linear.krylov as lk
import gkx.solvers.linear.krylov_algorithms as ka
import gkx.solvers.linear.adaptive_propagator as kp
import gkx.solvers.linear.preconditioner as pr3
import gc
import os

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg
import pytest
import solvax
from pathlib import Path
from gkx.core_grid import select_ky_grid
from gkx.geometry.flux_tube import FluxTubeGeometryData, sample_flux_tube_geometry
from gkx.objectives.autodiff_validation import explicit_complex_operator_matrix
from gkx.objectives.core import (
    AdaptiveLinearEigensolverConfig,
    solver_objective_vector_from_geometry,
)
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.runtime import (
    build_runtime_geometry,
    build_runtime_linear_params,
    build_runtime_linear_terms,
)
from gkx.solvers.linear.krylov import adaptive_propagator_eigenpair, dominant_eigenpair
from gkx.workflows.runtime.toml import load_runtime_from_toml


_TESTS_RUN = [0]


@pytest.fixture(autouse=True)
def _release_compiled_executables():
    """Drop compiled executables every few tests.

    One process runs this whole file, and the executables of its many distinct
    small decks accumulate (6.8 GB peak on a laptop); a CI shard runs four such
    workers. Clearing every fifth test holds the peak near 3.5 GB for about 50%
    more wall time.
    """

    yield
    _TESTS_RUN[0] += 1
    if _TESTS_RUN[0] % 5 == 0:
        jax.clear_caches()
        gc.collect()


requires_solvax_eigen_api = requires_paired_solvax(
    "adaptive_eigenpair",
    "eigenpair_reverse",
    "estimate_rk4_timestep",
    "propagator_eigenpairs",
    "sparse_eigenpairs",
    "sparse_operator_matrix",
)


def test_published_solvax_contract_matches_consumed_interfaces() -> None:
    """Check that the consumed solvax interfaces are available (no version pin)."""

    for name in (
        "chunked_jacfwd",
        "gmres",
        "linear_solve",
        "low_rank_corrected",
        "tridiagonal_factor",
        "tridiagonal_solve_factored",
    ):
        assert callable(getattr(solvax, name))


@requires_solvax_eigen_api
def test_experimental_solvax_eigen_contract() -> None:
    """The downstream branch must expose every experimental eigenmode API."""

    assert callable(solvax.adaptive_eigenpair)
    assert callable(solvax.eigenpair_reverse)
    assert callable(solvax.estimate_rk4_timestep)
    assert callable(solvax.propagator_eigenpairs)


def _tiny_krylov_setup(*, linked: bool = False, ky_layout: str | None = None):
    """Build a small linked or periodic cache and a state that fits its grid.

    ``ky_layout`` is left unset by default, so the grid follows the configured
    layout and these tests exercise whichever one ships.  A caller passes
    ``"full"`` only when the negative ``ky`` rows are themselves under test.
    """

    layout = {} if ky_layout is None else {"ky_layout": ky_layout}
    grid_cfg = GridConfig(
        Nx=4 if linked else 2,
        Ny=4 if linked else 2,
        Nz=8,
        Lx=6.0,
        Ly=6.0,
        boundary="linked" if linked else "periodic",
        y0=20.0 if linked else None,
        jtwist=1 if linked else None,
        **layout,
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(
        omega_d_scale=0.0,
        omega_star_scale=0.0,
        nu=0.01,
        nu_hyper=0.0,
        damp_ends_rate=0.0,
        damp_ends_widthfrac=0.0,
    )
    Nl, Nm = 2, 4
    cache = build_linear_cache(grid, geom, params, Nl=Nl, Nm=Nm)
    v0 = jnp.ones(
        (Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    ) * (1.0 + 0.1j)
    terms = LinearTerms(
        streaming=1.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=1.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )
    term_cfg = linear_terms_to_term_config(terms)
    return grid, cache, params, v0, term_cfg, terms


def _patch_shift_invert(monkeypatch: pytest.MonkeyPatch, fake) -> None:
    """Route a faked ``(eig, vec)`` solve through the inner-statistics seam."""

    def with_stats(*args, **kwargs):
        eig, vec = fake(*args, **kwargs)
        return eig, vec, ka._empty_inner_solve_stats(vec.dtype)

    monkeypatch.setattr(lk, "_shift_invert_eigenpair_with_inner_stats", with_stats)


def test_select_by_overlap_prefers_reference_branch() -> None:
    V = jnp.asarray([[1.0 + 0.0j, 0.0 + 0.0j], [0.0 + 0.0j, 1.0 + 0.0j]])
    eigvecs = jnp.eye(2, dtype=jnp.complex64)
    v_ref = jnp.asarray([1.0 + 0.0j, 0.0 + 0.0j])
    mask = jnp.asarray([True, True])
    idx = lk._select_by_overlap(eigvecs, V, v_ref, mask, fallback_idx=jnp.asarray(1))
    assert int(idx) == 0
    idx_fallback = lk._select_by_overlap(
        eigvecs, V, v_ref, jnp.asarray([False, False]), fallback_idx=jnp.asarray(1)
    )
    assert int(idx_fallback) == 1


def test_ritz_vector_uses_complex_eigenvector_without_conjugation() -> None:
    """Arnoldi Ritz vectors are ``V @ y``, not ``V @ conj(y)``."""

    basis = jnp.asarray(
        [
            [1.0 + 0.0j, 0.0 + 0.0j],
            [0.0 + 0.0j, 1.0 + 0.0j],
            [0.0 + 0.0j, 0.0 + 0.0j],
        ],
        dtype=jnp.complex64,
    )
    eigvecs = jnp.asarray(
        [[1.0 + 0.0j, 0.0 + 1.0j], [0.0 + 1.0j, 1.0 + 0.0j]],
        dtype=jnp.complex64,
    )

    vector = ka._ritz_vector_from_index(basis, eigvecs, jnp.asarray(0), krylov_dim=2)
    expected = jnp.asarray([1.0, 1.0j], dtype=jnp.complex64) / jnp.sqrt(2.0)

    assert jnp.allclose(vector, expected)


def test_residual_gate_never_sits_below_the_working_dtype_noise_floor() -> None:
    """A residual gate no precision can reach certifies nothing and never stops."""

    double = float(np.finfo(np.complex128).eps)
    single = float(np.finfo(np.complex64).eps)

    # A relative residual built from float32 operator applications bottoms out a
    # few eps above zero, so the historic 1e-10 gate was unreachable there while
    # remaining a genuine gate in float64.
    assert ap.certifiable_residual_tolerance(1.0e-10, np.complex128) == 1.0e-10
    assert ap.certifiable_residual_tolerance(1.0e-10, np.complex64) == pytest.approx(
        1.0e3 * single
    )
    assert 1.0e3 * single > 1.0e-10

    # The floor tracks the dtype rather than a hard-coded constant, and a request
    # the arithmetic can already meet is passed through untouched.
    assert ap.certifiable_residual_tolerance(0.0, np.complex128) == pytest.approx(
        1.0e3 * double
    )
    assert ap.certifiable_residual_tolerance(1.0e-3, np.complex64) == 1.0e-3
    assert ap.certifiable_residual_tolerance(1.0e-3, np.complex128) == 1.0e-3
    assert ap.certifiable_residual_tolerance(
        1.0e-10, np.float32
    ) == ap.certifiable_residual_tolerance(1.0e-10, np.complex64)


def test_rayleigh_quotient_minimizes_fixed_vector_residual(monkeypatch) -> None:
    matrix = jnp.asarray(
        [[1.0 + 0.2j, 0.4 - 0.1j], [-0.3 + 0.5j, 2.0 - 0.4j]],
        dtype=jnp.complex64,
    )
    vector = jnp.asarray([1.0 + 0.3j, -0.2 + 0.7j], dtype=jnp.complex64)
    monkeypatch.setattr(
        ka,
        "_apply_operator",
        lambda state, _cache, _params, _terms: matrix @ state,
    )

    eigenvalue = ka._rayleigh_quotient(vector, None, None, None)
    operator_vector = matrix @ vector
    residual = jnp.linalg.norm(operator_vector - eigenvalue * vector)
    perturbed_residual = jnp.linalg.norm(
        operator_vector - (eigenvalue + 0.3 - 0.2j) * vector
    )

    assert jnp.isfinite(eigenvalue)
    assert residual < perturbed_residual


def test_shift_invert_spectrum_rejects_arnoldi_breakdown_values() -> None:
    eigvals = jnp.asarray([0.0 + 0.0j, 0.5 - 0.25j], dtype=jnp.complex64)
    sigma = jnp.asarray(0.1 - 0.2j, dtype=jnp.complex64)

    transformed, real_part, imag_part, finite = ka._shift_invert_spectrum(
        eigvals, sigma
    )

    assert not bool(finite[0])
    assert not bool(jnp.isfinite(real_part[0]))
    assert not bool(jnp.isfinite(imag_part[0]))
    assert bool(finite[1])
    assert jnp.allclose(transformed[1], sigma + 1.0 / eigvals[1])


def test_normalize_handles_zero_and_tiny_vectors_without_nan() -> None:
    zero = jnp.zeros((3,), dtype=jnp.complex64)
    zero_normed = lk._normalize(zero)
    assert jnp.all(jnp.isfinite(jnp.real(zero_normed)))
    assert jnp.allclose(zero_normed, zero)

    tiny = jnp.asarray(
        [1.0e-12 + 0.0j, 0.0 + 1.0e-12j, 0.0 + 0.0j], dtype=jnp.complex64
    )
    tiny_normed = lk._normalize(tiny)
    assert jnp.all(jnp.isfinite(jnp.real(tiny_normed)))
    assert jnp.linalg.norm(tiny_normed) == pytest.approx(1.0)


def test_candidate_certification_rejects_zero_and_nonfinite_vectors() -> None:
    vectors = jnp.stack((jnp.zeros((2,)), jnp.ones((2,)), jnp.ones((2,))))
    certified = ap._certified_candidates(
        jnp.asarray([0.0, jnp.nan, 1.0]),
        vectors,
        jnp.asarray([0.0, 0.0, 1.0e-10]),
        1.0e-8,
    )
    np.testing.assert_array_equal(np.asarray(certified), (False, False, True))


def test_dominant_eigenpair_arnoldi_branch_normalizes_wrapper_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v0 = jnp.ones((2,), dtype=jnp.complex64)
    v_ref = jnp.asarray([0.0 + 0.0j, 2.0 + 0.0j], dtype=jnp.complex64)
    captured: dict[str, object] = {}

    def _fake_arnoldi(v0_in, v_ref_in, _cache, _params, term_cfg, **kwargs):
        captured["v0"] = v0_in
        captured["v_ref"] = v_ref_in
        captured["term_cfg"] = term_cfg
        captured.update(kwargs)
        return jnp.asarray(0.1 + 0.2j, dtype=v0.dtype), jnp.full_like(v0, 3.0 + 0.0j)

    monkeypatch.setattr(lk, "dominant_eigenpair_cached", _fake_arnoldi)
    monkeypatch.setattr(
        lk,
        "_apply_operator",
        lambda vector, *_args: jnp.asarray(0.1 + 0.2j, vector.dtype) * vector,
    )

    eig, vec = lk.dominant_eigenpair(
        v0,
        object(),
        object(),
        terms=LinearTerms(apar=0.0, bpar=0.0),
        v_ref=v_ref,
        select_overlap=True,
        krylov_dim=3,
        restarts=0,
        omega_sign=0,
        mode_family="etg",
        method=" Arnoldi ",
    )

    assert jnp.allclose(eig, jnp.asarray(0.1 + 0.2j, dtype=v0.dtype))
    assert jnp.allclose(vec, 3.0 + 0.0j)
    assert captured["krylov_dim"] == 3
    assert captured["restarts"] == 1
    assert captured["omega_sign"] == -1
    assert captured["select_overlap"] is True
    assert captured["v_ref"] is v_ref
    assert float(captured["term_cfg"].apar) == pytest.approx(0.0)
    assert float(captured["term_cfg"].bpar) == pytest.approx(0.0)


def testbuild_shift_invert_preconditioneritioner_modes() -> None:
    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    sigma = jnp.asarray(0.1j, dtype=v0.dtype)

    precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, None
    )
    assert precond is None and op is None
    # This used to assert that "unknown" returned (None, None), which pinned the
    # silent-drop behaviour as correct and is why the defect survived: an
    # unrecognized name disabled preconditioning while the solve reported itself
    # as preconditioned. Unknown names now raise; see the dedicated cases below.
    with pytest.raises(ValueError, match="unknown shift-invert preconditioner"):
        lk.build_shift_invert_preconditioner(
            v0, cache, params, term_cfg, sigma, "unknown"
        )

    precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "damping"
    )
    assert precond is not None and op is not None
    y = op(v0.reshape(-1))
    assert y.shape == (v0.size,)
    assert jnp.all(jnp.isfinite(jnp.real(y)))

    _precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "hermite-line"
    )
    assert op is not None
    y = op(v0.reshape(-1))
    assert y.shape == (v0.size,)
    assert jnp.all(jnp.isfinite(jnp.real(y)))

    precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "hermite-line-coarse"
    )
    assert op is not None
    y = op(v0.reshape(-1))
    assert y.shape == (v0.size,)
    assert jnp.all(jnp.isfinite(jnp.real(y)))


def test_shifted_hermite_preconditioner_has_the_correct_complex_scaling() -> None:
    """With a zero approximate operator, the inverse is exactly ``-I/sigma``."""

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    params = replace(
        params,
        nu=0.0,
        hypercollisions_const=0.0,
        hypercollisions_kz=0.0,
    )
    term_cfg = replace(term_cfg, streaming=0.0, collisions=0.0)
    sigma = jnp.asarray(0.3 - 0.7j, dtype=v0.dtype)

    _precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "hermite-line"
    )

    assert op is not None
    result = op(v0.reshape(-1)).reshape(v0.shape)
    assert jnp.allclose(result, -v0 / sigma, rtol=2e-6, atol=2e-6)


def test_hermite_line_inverts_additive_diagonal_and_streaming_symbol() -> None:
    """The line solve represents ``D + S``, not the old product ``D S``."""

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    state = implicit._prepare_implicit_state(v0, 0.4 - 0.2j, term_cfg)
    data = implicit._build_implicit_preconditioner_data(cache, params, state)
    mode, kz_index = jnp.arange(v0.shape[1], dtype=v0.dtype) + 0.3j, 1
    phase = jnp.exp(2j * jnp.pi * kz_index * jnp.arange(v0.shape[-1]) / v0.shape[-1])
    rhs = jnp.zeros_like(state.G).at[0, 0, :, 0, 0, :].set(mode[:, None] * phase)

    solved = implicit._hermite_line_solver(
        cache=cache, params=params, state=state, data=data
    )[0](rhs)
    observed = jnp.fft.fft(solved, axis=-1)[0, 0, :, 0, 0, kz_index]
    coefficient = (
        state.dt_val
        * data.w_stream
        * params.kpar_scale
        * data.vth[0]
        * data.imag
        * cache.kz[kz_index]
    )
    diagonal = jnp.reciprocal(data.precond_full)
    matrix = jnp.diag(jnp.mean(diagonal[0, 0, :, 0, 0], axis=-1))
    matrix += jnp.diag(coefficient * data.sqrt_m_line[1:], -1)
    matrix += jnp.diag(coefficient * data.sqrt_p_line[:-1], 1)

    expected = jnp.linalg.solve(matrix, mode * v0.shape[-1])
    assert jnp.allclose(observed, expected, rtol=2.0e-5, atol=2.0e-5)


@pytest.mark.skipif(
    jax.__version_info__ < (0, 10),
    reason="jax < 0.10 cannot linear_transpose solvax's scan-based Thomas solve",
)
@pytest.mark.parametrize("weight", [0.0, 0.4, 1.0])
@pytest.mark.parametrize("linked", [False, True])
def test_hermite_line_inverts_kz_hypercollisions(weight, linked) -> None:
    """The |kz| multiplier lives on each FFT chain, including its zero mode."""
    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=linked)
    params = replace(
        params,
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
        kpar_scale=-0.7,
        nu_hyper_m=0.8,
    )
    term_cfg = replace(term_cfg, streaming=0.0, collisions=0.0, hypercollisions=weight)
    sigma = jnp.asarray(0.3 - 0.7j, dtype=v0.dtype)
    apply = implicit._build_shifted_hermite_preconditioner(
        v0, cache, params, term_cfg, sigma
    )
    rng = np.random.default_rng(19)
    rhs = jnp.asarray(
        rng.normal(size=v0.shape) + 1j * rng.normal(size=v0.shape), dtype=v0.dtype
    )
    active = jnp.zeros(v0.shape[-3] * v0.shape[-2], dtype=bool)
    for indices in cache.linked_indices:
        active = active.at[indices.ravel()].set(True)
    if not linked:
        active = jnp.ones_like(active)
    active = active.reshape(v0.shape[-2], v0.shape[-3]).T[..., None]
    # The RHS also reconstructs conjugate ky rows. Certify the independent
    # chain-covered subspace, not an inverse on every redundant spectral row.
    rhs = rhs * active
    expected_coarse = np.zeros(v0.shape, dtype=np.asarray(rhs).dtype)
    for indices in cache.linked_indices:
        for chain in np.asarray(indices):
            kx, ky = chain // v0.shape[-3], chain % v0.shape[-3]
            expected_coarse[..., ky, kx, :] = np.mean(
                np.asarray(rhs)[..., ky, kx, :], axis=-2, keepdims=True
            )
    if not linked:
        expected_coarse = np.broadcast_to(
            np.mean(rhs, axis=-2, keepdims=True), rhs.shape
        )
    np.testing.assert_allclose(
        implicit._project_kx_coarse(rhs[None], cache)[0],
        expected_coarse,
        rtol=1e-6,
        atol=1e-6,
    )
    candidate = apply(rhs.ravel()).reshape(v0.shape)
    residual = (
        ka._apply_operator(candidate, cache, params, term_cfg) - sigma * candidate - rhs
    )
    relative = float(jnp.linalg.norm(residual * active) / jnp.linalg.norm(rhs))
    assert relative < 3e-6, relative
    # JAX's complex transpose is bilinear (not the Hermitian adjoint).
    dual = jnp.asarray(
        rng.normal(size=rhs.size) + 1j * rng.normal(size=rhs.size), dtype=v0.dtype
    )
    transpose = jax.linear_transpose(apply, rhs.ravel())(dual)[0]
    np.testing.assert_allclose(
        jnp.sum(dual * candidate.ravel()),
        jnp.sum(transpose * rhs.ravel()),
        rtol=3e-6,
        atol=3e-5,
    )

    def solve_rate(rate):
        return implicit._build_shifted_hermite_preconditioner(
            v0, cache, replace(params, nu_hyper_m=rate), term_cfg, sigma
        )(rhs.ravel())

    rate = jnp.asarray(params.nu_hyper_m)
    tangent = jax.jvp(solve_rate, (rate,), (jnp.ones_like(rate),))[1]
    # The line solve is complex64 at either precision, so h = 1e-2 (h = 1e-3 left
    # 1.4e-3 of rounding); in a float32 process the difference still carries
    # ~4e-4 of rounding on an A100 (0.15 to 0.55 peak), hence its atol.
    finite_difference = (solve_rate(rate + 1e-2) - solve_rate(rate - 1e-2)) / 2e-2
    atol = by_precision(2e-4, 1e-3)
    np.testing.assert_allclose(tangent, finite_difference, rtol=5e-3, atol=atol)


def test_shifted_hermite_preconditioner_handles_a_zero_shift() -> None:
    """A marginal target must use the finite damping fallback."""

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    sigma = jnp.asarray(0.0 + 0.0j, dtype=v0.dtype)
    _diagonal, damping_op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "damping"
    )
    _precond, line_op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "hermite-line"
    )

    assert damping_op is not None and line_op is not None
    expected = damping_op(v0.reshape(-1))
    result = line_op(v0.reshape(-1))
    assert jnp.all(jnp.isfinite(result))
    assert jnp.allclose(result, expected)


@pytest.mark.parametrize("kz_damping", [False, True])
def test_field_corrected_shifted_preconditioner_removes_low_moment_coupling(
    kz_damping,
) -> None:
    """Woodbury field correction must fix the Hermite line inverse's main defect."""

    _grid, cache, params, v0, _term_cfg, _terms = _tiny_krylov_setup(linked=False)
    params = replace(
        params,
        omega_star_scale=1.0,
        omega_d_scale=1.0,
        tprim=6.9,
        fprim=2.2,
        hypercollisions_const=float(not kz_damping),
        hypercollisions_kz=float(kz_damping),
    )
    term_cfg = linear_terms_to_term_config(
        LinearTerms(
            streaming=1.0,
            mirror=1.0,
            curvature=1.0,
            gradb=1.0,
            diamagnetic=1.0,
            collisions=1.0,
            hypercollisions=0.0,
            end_damping=0.0,
            apar=0.0,
            bpar=0.0,
        )
    )
    sigma = jnp.asarray(0.3 - 0.7j, dtype=v0.dtype)

    def preconditioned_residual(mode: str) -> jnp.ndarray:
        _diagonal, preconditioner = lk.build_shift_invert_preconditioner(
            v0,
            cache,
            params,
            term_cfg,
            sigma,
            mode,
        )
        assert preconditioner is not None
        candidate = preconditioner(jnp.ravel(v0)).reshape(v0.shape)
        residual = ka._apply_operator(candidate, cache, params, term_cfg)
        residual = residual - sigma * candidate - v0
        return jnp.linalg.norm(residual) / jnp.linalg.norm(v0)

    line_residual = preconditioned_residual("hermite-line")
    corrected_residual = preconditioned_residual("field-corrected")
    assert corrected_residual < 0.1 * line_residual
    assert corrected_residual < 0.2


@pytest.mark.parametrize(
    ("linked", "multi_species"),
    [(False, True), (True, False)],
)
def test_field_corrected_preconditioner_covers_em_species_and_linked_layouts(
    linked: bool,
    multi_species: bool,
) -> None:
    """The field map must retain EM/species axes and twist-linked state layout."""

    grid_cfg = GridConfig(
        Nx=4 if linked else 2,
        Ny=4 if linked else 2,
        Nz=8,
        Lx=6.0,
        Ly=6.0,
        boundary="linked" if linked else "periodic",
        y0=20.0 if linked else None,
        jtwist=1 if linked else None,
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    if multi_species:
        params = build_linear_params(
            (
                Species(1.0, 1.0, 1.0, 1.0, 6.9, 2.2),
                Species(-1.0, 0.01, 1.0, 1.0, 6.9, 2.2),
            ),
            beta=0.01,
            fapar=1.0,
            nu_hyper=0.0,
            damp_ends_rate=0.0,
            damp_ends_widthfrac=0.0,
        )
        species_shape = (2,)
    else:
        params = LinearParams(
            beta=0.01,
            fapar=1.0,
            nu_hyper=0.0,
            damp_ends_rate=0.0,
            damp_ends_widthfrac=0.0,
        )
        species_shape = ()
    n_laguerre, n_hermite = 2, 4
    cache = build_linear_cache(
        grid,
        geom,
        params,
        Nl=n_laguerre,
        Nm=n_hermite,
    )
    shape = (
        *species_shape,
        n_laguerre,
        n_hermite,
        grid.ky.size,
        grid.kx.size,
        grid.z.size,
    )
    vector = jnp.ones(shape, dtype=jnp.complex128) * (1.0 + 0.1j)
    terms = linear_terms_to_term_config(
        LinearTerms(
            hypercollisions=0.0,
            end_damping=0.0,
            apar=1.0,
            bpar=1.0,
        )
    )
    sigma = jnp.asarray(0.3 - 0.7j, dtype=vector.dtype)
    _diagonal, preconditioner = lk.build_shift_invert_preconditioner(
        vector,
        cache,
        params,
        terms,
        sigma,
        "field-corrected",
    )
    assert preconditioner is not None
    observed = preconditioner(jnp.ravel(vector))
    scaled = preconditioner(jnp.ravel((1.0 - 0.25j) * vector))
    assert observed.shape == (vector.size,)
    assert jnp.all(jnp.isfinite(observed))
    tol = by_precision(1.0e-10, 1.0e-5)
    assert jnp.allclose(scaled, (1.0 - 0.25j) * observed, rtol=tol, atol=tol)
    _, tangent = jax.jvp(
        preconditioner, (jnp.ravel(vector),), (jnp.ravel(0.2j * vector),)
    )
    assert jnp.allclose(tangent, 0.2j * observed, rtol=tol, atol=tol)


def testbuild_shift_invert_preconditioneritioner_linked_branch() -> None:
    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=True)
    sigma = jnp.asarray(0.2j, dtype=v0.dtype)
    _precond, op = lk.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "hermite-line"
    )
    assert op is not None
    y = op(v0.reshape(-1))
    assert y.shape == (v0.size,)
    assert jnp.all(jnp.isfinite(jnp.real(y)))


def test_shift_invert_uses_right_preconditioning_and_physical_fgmres_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The shifted solve must minimize the original, not transformed, residual.

    It must also start from zero. Under right preconditioning the first Krylov
    vector is ``M^-1 b``, so a cycle from zero already minimizes over a space
    containing the old ``x0 = M^-1 b``; handing that point in as the guess can
    only start the solve further from the answer, and with a weak ``M`` it does
    -- on the shipped Cyclone deck it started 25x behind ``x = 0`` and the
    reported inner residual said so. ``x0`` is therefore asserted *absent*.
    """

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    calls: list[tuple[bool, object, int]] = []
    monkeypatch.setattr(
        ka,
        "build_shift_invert_preconditioner",
        lambda *_args: (jnp.ones_like(v0), lambda value: 0.1 * value),
    )
    monkeypatch.setattr(ka, "_apply_operator", lambda value, *_args: value)

    def fake_gmres(_matvec, b, *, precond, max_restarts, **kwargs):
        calls.append((precond is not None, kwargs.get("x0", "absent"), max_restarts))
        return SimpleNamespace(
            x=b,
            residual_norm=jnp.asarray(0.5),
            iterations=jnp.asarray(2, dtype=jnp.int32),
            converged=jnp.asarray(False),
        )

    monkeypatch.setattr(ka, "gmres", fake_gmres)
    apply_inverse = ka._shift_invert_apply_factory(
        v0,
        cache,
        params,
        term_cfg,
        sigma_val=jnp.asarray(0.0, v0.dtype),
        gmres_tol=1.0e-4,
        gmres_maxiter=2,
        gmres_restart=2,
        shift_preconditioner="damping",
    )

    observed, stats = apply_inverse(v0, cache, params, term_cfg)

    assert len(calls) == 1
    assert calls[0][0]
    assert calls[0][1] == "absent", (
        "the shifted FGMRES must start from zero; passing M^-1 b as x0 begins "
        "the solve outside the space the first cycle already searches"
    )
    assert calls[0][2] == 1
    assert jnp.allclose(observed, v0)
    # SOLVAX's true residual is kept relative to ||b||, with the budget outcome.
    relative = 0.5 / float(jnp.linalg.norm(v0))
    assert np.isclose(float(stats.max_relative_residual), relative, rtol=1.0e-6)
    assert (int(stats.total_iterations), int(stats.solves)) == (2, 1)
    assert int(stats.unconverged_solves) == 1


def _shift_invert_options(tol: float, maxiter: int, restart: int) -> dict[str, object]:
    return dict(
        krylov_dim=3,
        restarts=2,
        sigma=0.5j,
        omega_min_factor=0.0,
        omega_target_factor=0.0,
        omega_cap_factor=2.0,
        omega_sign=0,
        gmres_tol=tol,
        gmres_maxiter=maxiter,
        gmres_restart=restart,
        shift_preconditioner="damping",
        select_targeted=False,
        select_growth=False,
        select_overlap=False,
    )


@pytest.mark.parametrize(
    ("maxiter", "tol", "converged"), [(1, 1.0e-10, False), (400, 1.0e-3, True)]
)
def test_shift_invert_inner_stats_cover_every_arnoldi_rhs(
    maxiter: int, tol: float, converged: bool
) -> None:
    """Every inner solve of the build reports its true residual and budget."""

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    _eig, _vec, stats = ka._shift_invert_eigenpair_with_inner_stats(
        v0, v0, cache, params, term_cfg, **_shift_invert_options(tol, maxiter, maxiter)
    )
    residual = float(stats.max_relative_residual)
    assert int(stats.solves) == 6
    assert (int(stats.unconverged_solves) == 0) is converged
    assert (residual <= tol) is converged
    assert 0 < int(stats.total_iterations) <= 6 * (maxiter + v0.size)
    summary = lk._inner_solve_summary(stats, tol)
    assert f"converged={converged}" in summary
    assert f"max_relative_residual={residual:.3g} tol={tol:.3g}" in summary


@pytest.mark.parametrize("method", ["power", "propagator", "arnoldi"])
def test_raw_eigenpair_routes_fail_closed_unless_certify_is_false(method: str) -> None:
    """A four-vector raw solve is unconverged: it must raise, or be flagged."""

    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    options = dict(
        terms=terms,
        method=method,
        krylov_dim=4,
        restarts=1,
        power_iters=4,
        power_dt=0.05,
    )
    tolerance = lk.certifiable_residual_tolerance(1.0e-6, v0.dtype)
    with pytest.raises(RuntimeError) as rejected:
        lk.dominant_eigenpair(v0, cache, params, **options)
    match = re.match(
        rf"{method} eigenpair failed the outer residual gate: "
        r"residual=(\S+), tolerance=(\S+); ",
        str(rejected.value),
    )
    assert match is not None, str(rejected.value)
    assert float(match.group(1)) > tolerance
    assert float(match.group(2)) == pytest.approx(tolerance, rel=1.0e-5)

    messages: list[str] = []
    eig, vec = lk.dominant_eigenpair(
        v0, cache, params, certify=False, status_callback=messages.append, **options
    )
    assert vec.shape == v0.shape
    assert jnp.isfinite(jnp.real(eig))
    assert jnp.isfinite(jnp.imag(eig))
    flagged = [item for item in messages if f"UNCERTIFIED {method} eigenpair" in item]
    assert flagged and f"residual={match.group(1)}" in flagged[0]


def test_a_zero_eigenvector_never_certifies(monkeypatch: pytest.MonkeyPatch) -> None:
    """A breakdown that returns ``(0, 0)`` scored ``0 / floor = 0`` and passed."""

    _grid, cache, params, v0, term_cfg, terms = _tiny_krylov_setup(linked=False)
    zero = jnp.zeros_like(v0)
    assert lk._eigenpair_relative_residual(
        jnp.asarray(0.0j, v0.dtype), zero, cache, params, term_cfg
    ) == float("inf")
    monkeypatch.setattr(
        lk,
        "dominant_eigenpair_cached",
        lambda *args, **kwargs: (jnp.asarray(0.0j, v0.dtype), zero),
    )
    with pytest.raises(RuntimeError, match="residual=inf, tolerance="):
        lk.dominant_eigenpair(v0, cache, params, terms=terms, method="arnoldi")


def test_default_krylov_config_and_wrapper_resolve_to_auto() -> None:
    from gkx.config import RuntimeConfig
    from gkx.solvers.linear.krylov import KrylovConfig
    from gkx.workflows.runtime.startup import _runtime_default_krylov_config

    assert KrylovConfig().method == "auto"
    assert KrylovConfig().certify is True
    assert _runtime_default_krylov_config(RuntimeConfig()) == KrylovConfig()
    parameters = inspect.signature(lk.dominant_eigenpair).parameters
    assert parameters["method"].default == "auto"
    assert parameters["certify"].default is True


def test_krylov_config_and_wrapper_agree_on_every_shared_default() -> None:
    """The two doors into one route must cost the same.

    ``KrylovConfig`` is what the runtime builds from a deck and what
    ``workflows.linear`` forwards field by field; the ``dominant_eigenpair``
    signature is what a direct caller gets. They are two entry points to one
    computation, so a field that means the same thing in both must default to
    the same value. ``power_iters`` used to be 200 in the dataclass and 40 in
    the signature -- the same nominal route at 5x the propagator applies
    depending on which door it was entered by, with no accuracy to show for it.
    Asserting the whole intersection guards the class of defect, not the one
    instance of it.
    """

    import dataclasses

    parameters = inspect.signature(lk.dominant_eigenpair).parameters
    shared = {
        field.name: field
        for field in dataclasses.fields(lk.KrylovConfig)
        if field.name in parameters
    }
    # The wrapper exposes every knob the dataclass carries except the two
    # continuation controls, which only the runtime's scan driver sets.
    assert set(shared) == {
        field.name for field in dataclasses.fields(lk.KrylovConfig)
    } - {"continuation", "continuation_selection"}
    disagreements = {
        name: (field.default, parameters[name].default)
        for name, field in shared.items()
        if field.default != parameters[name].default
    }
    assert disagreements == {}
    assert lk.KrylovConfig().power_iters == 40


def test_shift_invert_without_a_windowed_ritz_value_says_why_not_nan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every shipped deck stalled its inner solves and reported ``residual=nan``."""

    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    stalled = ka._empty_inner_solve_stats(v0.dtype)._replace(
        solves=jnp.asarray(4), unconverged_solves=jnp.asarray(4)
    )
    nan = jnp.asarray(jnp.nan + 1j * jnp.nan, v0.dtype)
    monkeypatch.setattr(
        lk,
        "_shift_invert_eigenpair_with_inner_stats",
        lambda *args, **kwargs: (nan, jnp.ones_like(v0), stalled),
    )
    with pytest.raises(RuntimeError) as rejected:
        lk.dominant_eigenpair(
            v0,
            cache,
            params,
            terms=terms,
            method="shift_invert",
            shift=0.4 + 0.2j,
            shift_source="reference",
            fallback_method="none",
        )
    text = str(rejected.value)
    assert "no Ritz value inside the frequency window" in text
    assert "inner FGMRES solves did not converge" in text and "nan" not in text


def test_long_horizon_propagator_selects_growth_and_recovers_frequency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phase wrapping may not corrupt growth selection or physical frequency."""

    _grid, cache, params, _v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    eigenvalues = jnp.asarray(
        [0.2 + 4.0j, 0.1 - 0.5j, -0.3 + 1.0j],
        dtype=jnp.complex128,
    )
    step_dt = 0.2
    monkeypatch.setattr(
        ka,
        "_apply_operator",
        lambda state, *_args: eigenvalues * state,
    )
    initial = jnp.ones((3,), dtype=jnp.complex128)

    value, vector = ka.dominant_eigenpair_propagator_cached(
        initial,
        initial,
        cache,
        params,
        term_cfg,
        krylov_dim=3,
        restarts=1,
        dt=step_dt,
        propagator_steps=10,
        omega_min_factor=0.0,
        omega_target_factor=0.0,
        omega_cap_factor=1.0,
        omega_sign=0,
        select_overlap=False,
    )

    assert complex(np.asarray(value)) == pytest.approx(
        complex(np.asarray(eigenvalues[0])),
        rel=by_precision(1.0e-10, 1.0e-6),
    )
    assert abs(complex(np.asarray(vector[0]))) > 1.0 - 1.0e-10


def test_adaptive_propagator_rejects_invalid_budgets_before_any_solve() -> None:
    v0 = jnp.ones(4, dtype=jnp.complex128)
    for bad, match in (
        (dict(chunk_horizon=0.0), "chunk_horizon must be positive"),
        (dict(max_stability_retries=-1), "retries non-negative"),
        (dict(krylov_dim=1), "at least two"),
        (dict(candidate_count=0), "candidate_count"),
        (dict(continuation_vector=jnp.ones(3)), "continuation_vector"),
        (dict(continuation_covector=jnp.ones(3)), "continuation_covector"),
        (dict(continuation_vector=v0), "at least two candidates"),
        (dict(continuation_overlap_floor=-1.0), "overlap_floor"),
        (dict(continuation_spectral_gap_floor=-1.0), "spectral_gap_floor"),
    ):
        with pytest.raises(ValueError, match=match):
            adaptive_propagator_eigenpair(v0, None, None, **bad)
    for kwargs, match in (
        (dict(candidates=0), "candidates"),
        (dict(propagator_steps=0), "propagator_steps"),
    ):
        with pytest.raises(ValueError, match=match):
            ap.dominant_eigenpairs_propagator_cached(
                v0,
                None,
                None,
                None,
                **{
                    "krylov_dim": 4,
                    "dt": 0.1,
                    "propagator_steps": 1,
                    "candidates": 1,
                    **kwargs,
                },
            )


@requires_solvax_eigen_api
def test_adaptive_propagator_selects_stable_step_and_stops_on_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The production adapter must infer dt and avoid its unused restart budget."""

    _grid, cache, params, _v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    eigenvalues = jnp.asarray(
        [
            0.3 + 0.2j,
            0.1 - 0.4j,
            -0.2 + 3.0j,
            -0.3 - 4.0j,
            -0.4 + 5.0j,
            -0.5 - 6.0j,
            -0.6 + 7.0j,
            -0.7 - 8.0j,
            -0.8 + 9.0j,
            -0.9 - 10.0j,
        ],
        dtype=jnp.complex128,
    )
    monkeypatch.setattr(
        ap,
        "_apply_operator",
        lambda state, *_args: eigenvalues * state,
    )
    monkeypatch.setattr(
        kp,
        "_apply_operator",
        lambda state, *_args: eigenvalues * state,
    )
    monkeypatch.setattr(
        ka,
        "_apply_operator",
        lambda state, *_args: eigenvalues * state,
    )
    initial = jnp.ones_like(eigenvalues)
    solution = lk.adaptive_propagator_eigenpair(
        initial,
        cache,
        params,
        terms=terms,
        krylov_dim=8,
        candidate_count=2,
        max_restarts=5,
        tol=1.0e-9,
        chunk_horizon=20.0,
        stability_dimension=8,
    )
    repeated = lk.adaptive_propagator_eigenpair(
        initial,
        cache,
        params,
        terms=terms,
        krylov_dim=8,
        candidate_count=2,
        max_restarts=5,
        tol=1.0e-9,
        chunk_horizon=20.0,
        stability_dimension=8,
    )

    # The requested gate is what x64 certifies against; single precision cannot
    # reach it, so the adapter certifies against its own dtype noise floor.
    gate = ap.certifiable_residual_tolerance(1.0e-9, eigenvalues.dtype)
    assert solution.converged
    assert solution.stable
    assert solution.restarts < 5
    assert solution.filter_dt < 2.8 / float(jnp.max(jnp.abs(eigenvalues)))
    assert complex(np.asarray(solution.eigenvalue)) == pytest.approx(
        complex(np.asarray(eigenvalues[0])), rel=gate
    )
    assert float(np.asarray(solution.residual)) < gate
    np.testing.assert_array_equal(
        np.asarray(solution.eigenvalue),
        np.asarray(repeated.eigenvalue),
    )
    np.testing.assert_array_equal(
        np.asarray(solution.eigenvector),
        np.asarray(repeated.eigenvector),
    )


@requires_solvax_eigen_api
def test_adaptive_propagator_halves_step_after_false_stable_residual(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Residual exhaustion must retry when the spectral sketch misses a mode."""

    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    attempted_steps: list[float] = []

    def fake_estimate(*_args, probe_count: int, **_kwargs):
        assert probe_count == 2
        return SimpleNamespace(dt=0.2, operator_applications=12)

    monkeypatch.setattr(
        solvax,
        "estimate_rk4_timestep",
        fake_estimate,
    )

    def fake_adaptive(*_args, filter_dt: float, **_kwargs):
        attempted_steps.append(filter_dt)
        converged = len(attempted_steps) == 2
        return solvax.AdaptiveEigenSolution(
            eigenvalue=jnp.asarray(0.2 + 0.1j),
            eigenvector=v0,
            residual=jnp.asarray(0.0 if converged else 1.0),
            converged=converged,
            stable=True,
            restarts=1,
            operator_applications=100,
            filter_dt=filter_dt,
            filter_steps=100,
            filter_horizon=20.0,
            filter_growth_defect=0.0,
        )

    monkeypatch.setattr(solvax, "adaptive_eigenpair", fake_adaptive)
    solution = lk.adaptive_propagator_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        chunk_horizon=20.0,
        max_stability_retries=2,
    )

    assert solution.converged
    assert attempted_steps == pytest.approx([0.2, 0.1])
    assert solution.operator_applications == 212


@requires_solvax_eigen_api
def test_adaptive_propagator_biorthogonally_continues_subdominant_branch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A previous left mode must outrank maximum growth across an exchange."""

    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    first = np.zeros(v0.size, dtype=complex)
    second = np.zeros(v0.size, dtype=complex)
    first[0] = 1.0
    second[1] = 1.0
    vectors = jnp.asarray(np.stack([first, second]).reshape((2, *v0.shape)))
    continuation_covector = vectors[1]
    values = jnp.asarray([0.31 + 0.2j, 0.30 - 0.4j], dtype=v0.dtype)

    monkeypatch.setattr(
        solvax,
        "estimate_rk4_timestep",
        lambda *_args, **_kwargs: SimpleNamespace(
            dt=0.2,
            operator_applications=12,
        ),
    )
    monkeypatch.setattr(
        ap,
        "dominant_eigenpairs_propagator_cached",
        lambda *_args, **_kwargs: (values, vectors, jnp.zeros((2,))),
    )

    def fake_adaptive(
        _apply,
        restart_once,
        vector,
        *,
        filter_dt: float,
        filter_steps: int,
        **_kwargs,
    ):
        value, selected = restart_once(vector)
        return solvax.AdaptiveEigenSolution(
            eigenvalue=value,
            eigenvector=selected,
            residual=jnp.asarray(0.0),
            converged=True,
            stable=True,
            restarts=1,
            operator_applications=2,
            filter_dt=filter_dt,
            filter_steps=filter_steps,
            filter_horizon=20.0,
            filter_growth_defect=0.0,
        )

    monkeypatch.setattr(solvax, "adaptive_eigenpair", fake_adaptive)
    solution = lk.adaptive_propagator_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        krylov_dim=8,
        candidate_count=2,
        continuation_vector=vectors[1],
        continuation_covector=continuation_covector,
        continuation_overlap_floor=0.95,
        continuation_spectral_gap_floor=0.1,
        chunk_horizon=20.0,
    )

    assert solution.converged
    assert solution.continued
    assert solution.continuation_passed
    assert solution.selected_candidate_index == 1
    assert complex(np.asarray(solution.eigenvalue)) == pytest.approx(0.30 - 0.4j)
    assert float(np.asarray(solution.continuation_overlap)) == pytest.approx(1.0)
    assert float(np.asarray(solution.selected_spectral_gap)) == pytest.approx(
        abs(complex(values[1] - values[0]))
    )
    np.testing.assert_allclose(
        np.asarray(solution.candidate_overlaps),
        np.asarray([0.0, 1.0]),
    )
    right_only = lk.adaptive_propagator_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        krylov_dim=8,
        candidate_count=2,
        continuation_vector=vectors[1],
        continuation_overlap_floor=0.95,
        chunk_horizon=20.0,
    )
    assert right_only.selected_candidate_index == 1
    assert float(np.asarray(right_only.continuation_overlap)) == pytest.approx(1.0)
    monkeypatch.setattr(
        ap,
        "dominant_eigenpairs_propagator_cached",
        lambda *_args, **_kwargs: (
            values,
            vectors,
            jnp.asarray([1.0, 0.0]),
        ),
    )
    rejected = lk.adaptive_propagator_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        krylov_dim=8,
        candidate_count=2,
        continuation_vector=vectors[1],
        continuation_covector=continuation_covector,
        continuation_overlap_floor=0.95,
        continuation_spectral_gap_floor=1.0,
        chunk_horizon=20.0,
    )
    assert rejected.continuation_passed is False
    assert rejected.converged is False
    assert float(np.asarray(rejected.selected_spectral_gap)) == pytest.approx(
        abs(complex(values[1] - values[0]))
    )


def test_dominant_eigenpair_shift_invert_rejects_unconverged_sources() -> None:
    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    for source in ("propagator", "target", "power"):
        with pytest.raises(RuntimeError, match="outer residual gate"):
            lk.dominant_eigenpair(
                v0,
                cache,
                params,
                terms=terms,
                method="shift_invert",
                shift=None,
                shift_source=source,
                shift_preconditioner="damping",
                krylov_dim=4,
                restarts=1,
                shift_maxiter=15,
                shift_restart=10,
                power_iters=4,
                power_dt=0.05,
            )
    with pytest.raises(ValueError):
        lk.dominant_eigenpair(v0, cache, params, terms=terms, method="bad")


@pytest.mark.parametrize("shift_source", ["propagator", "power"])
def test_dominant_eigenpair_explicit_shift_uses_requested_seed_source(
    monkeypatch: pytest.MonkeyPatch,
    shift_source: str,
) -> None:
    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    captured: dict[str, jnp.ndarray] = {}
    seed = jnp.full_like(v0, 3.0 + 0.0j)

    def _fake_shift(v_init, v_ref, *_args, sigma, **_kwargs):
        captured["v_init"] = v_init
        captured["v_ref"] = v_ref
        captured["sigma"] = sigma
        return jnp.asarray(0.4 + 0.2j, dtype=v0.dtype), jnp.full_like(v0, 5.0 + 0.0j)

    _patch_shift_invert(monkeypatch, _fake_shift)
    monkeypatch.setattr(
        lk,
        "_apply_operator",
        lambda vector, *_args: jnp.asarray(0.4 + 0.2j, vector.dtype) * vector,
    )
    if shift_source == "propagator":
        monkeypatch.setattr(
            lk,
            "dominant_eigenpair_propagator_cached",
            lambda *args, **kwargs: (jnp.asarray(0.1 + 0.0j, dtype=v0.dtype), seed),
        )
    else:
        monkeypatch.setattr(
            lk,
            "dominant_eigenpair_power",
            lambda *args, **kwargs: (jnp.asarray(0.1 + 0.0j, dtype=v0.dtype), seed),
        )

    eig, vec = lk.dominant_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        method="shift_invert",
        shift=0.2 - 1.1j,
        shift_source=shift_source,
        shift_selection="shift",
        krylov_dim=4,
        restarts=1,
        shift_maxiter=15,
        shift_restart=10,
        power_iters=4,
        power_dt=0.05,
    )

    assert jnp.allclose(captured["sigma"], jnp.asarray(0.2 - 1.1j, dtype=v0.dtype))
    assert jnp.allclose(captured["v_init"], seed)
    assert jnp.allclose(eig, jnp.asarray(0.4 + 0.2j, dtype=v0.dtype))
    assert jnp.allclose(vec, 5.0 + 0.0j)


def test_dominant_eigenpair_target_shift_uses_physical_omega_sign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    captured: dict[str, jnp.ndarray] = {}

    def _fake_shift(v_init, v_ref_in, *_args, sigma, **_kwargs):
        captured["sigma"] = sigma
        return jnp.asarray(0.4 + 0.2j, dtype=v0.dtype), jnp.full_like(v0, 5.0 + 0.0j)

    _patch_shift_invert(monkeypatch, _fake_shift)
    monkeypatch.setattr(
        lk,
        "_apply_operator",
        lambda vector, *_args: jnp.asarray(0.4 + 0.2j, vector.dtype) * vector,
    )
    monkeypatch.setattr(lk, "_omega_scale", lambda *_args, **_kwargs: jnp.asarray(2.0))

    lk.dominant_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        method="shift_invert",
        shift_source="target",
        shift_selection="shift",
        omega_target_factor=0.5,
        omega_sign=-1,
        krylov_dim=4,
        restarts=1,
        shift_maxiter=15,
        shift_restart=10,
        power_iters=4,
        power_dt=0.05,
    )

    assert jnp.allclose(captured["sigma"], jnp.asarray(0.0 + 1.0j, dtype=v0.dtype))


def _selected_linked_case(nx: int = 8, nl: int = 2, nm: int = 4):
    """One-ky linked grid; at Nx=8 its five-link chain skips kx rows {3, 4, 5}."""

    from gkx.core_grid import select_ky_grid

    grid_cfg = GridConfig(
        Nx=nx,
        Ny=4,
        Nz=8,
        Ly=2.0 * np.pi * 10.0,
        boundary="linked",
        y0=10.0,
        jtwist=1,
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = select_ky_grid(build_spectral_grid(cfg.grid), 1)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(damp_ends_rate=0.1)
    cache = build_linear_cache(grid, geom, params, Nl=nl, Nm=nm)
    shape = (nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    index = jnp.arange(int(np.prod(shape)), dtype=float)
    # Golden-angle start, nonzero on every row like gkx.objectives.core's.
    seed = jnp.reshape(jnp.exp(1j * (index + 1.0) * 0.6180339887498948), shape)
    return cache, params, seed, LinearTerms()


def _chain_modes(cache) -> np.ndarray:
    ny, nx = int(cache.ky.size), int(cache.kx.size)
    visited = np.zeros(ny * nx, dtype=bool)
    for chain in cache.linked_indices:
        visited[np.asarray(chain).reshape(-1)] = True  # flat index ky + ny * kx
    return visited.reshape(nx, ny).T


def _off_chain_weight(vector, mask) -> float:
    outside = np.asarray(vector)[..., ~np.asarray(mask), :]
    return float(np.max(np.abs(outside), initial=0.0))


def test_linked_cover_mask_is_the_chain_modes_and_none_when_all_are() -> None:
    cache, _params, seed, _terms = _selected_linked_case()
    mask = np.asarray(ka._linked_covered_mode_mask(cache))
    np.testing.assert_array_equal(mask, _chain_modes(cache))
    assert np.flatnonzero(mask[0]).tolist() == [0, 1, 2, 6, 7]  # GX Nakx = 5
    projected = ka._project_to_linked_cover(seed, jnp.asarray(mask))
    assert _off_chain_weight(projected, mask) == 0.0
    np.testing.assert_array_equal(
        np.asarray(projected)[..., mask, :], np.asarray(seed)[..., mask, :]
    )

    # Two-sided ky: chains visit rows {0, 1}; row -1 is rebuilt from the
    # conjugate (-ky, -kx) modes, so it is coupled; the Nyquist row is not.
    # The negative row only exists on the full axis, which is what the mirror
    # half of the cover mask is, so this grid asks for it by name.
    _grid, two_sided, _p, _v, _t, _terms2 = _tiny_krylov_setup(
        linked=True, ky_layout="full"
    )
    chain = _chain_modes(two_sided)
    two_sided_mask = np.asarray(ka._linked_covered_mode_mask(two_sided))
    np.testing.assert_array_equal(two_sided_mask[:3], chain[:3])
    np.testing.assert_array_equal(two_sided_mask[3], chain[1][[0, 3, 2, 1]])
    assert not two_sided_mask[2].any()

    _grid, periodic, _p, periodic_seed, _t, _terms3 = _tiny_krylov_setup()
    full_cover, _p1, _s1, _t1 = _selected_linked_case(nx=1)
    assert full_cover.linked_full_cover
    for unchanged in (periodic, full_cover):
        assert ka._linked_covered_mode_mask(unchanged) is None
    assert ka._project_to_linked_cover(periodic_seed, None) is periodic_seed


@pytest.mark.parametrize("two_sided", [False, True])
def test_modes_outside_linked_chains_are_decoupled_from_them(two_sided) -> None:
    if two_sided:
        # The parameter names the layout under test: on the full axis the
        # chains also cover the negative rows, so decoupling has to hold for
        # modes the half axis never stores.
        _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(
            linked=True, ky_layout="full"
        )
        state = jnp.asarray(np.random.default_rng(3).normal(size=v0.shape), v0.dtype)
    else:
        cache, params, state, terms = _selected_linked_case()
        term_cfg = linear_terms_to_term_config(terms)
    mask = ka._linked_covered_mode_mask(cache)
    on_chain = ka._project_to_linked_cover(state, mask)
    image_on = ka._apply_operator(on_chain, cache, params, term_cfg)
    image_off = ka._apply_operator(state - on_chain, cache, params, term_cfg)
    assert float(jnp.linalg.norm(image_on)) > 0.0
    assert _off_chain_weight(image_on, mask) == 0.0
    assert float(jnp.max(jnp.abs(ka._project_to_linked_cover(image_off, mask)))) == 0.0


def _dense_chain_target(cache, params, term_cfg, seed) -> complex:
    columns = jax.vmap(
        lambda column: ka._apply_operator(
            column.reshape(seed.shape), cache, params, term_cfg
        ).reshape(-1)
    )(jnp.eye(seed.size, dtype=seed.dtype))
    values, vectors = np.linalg.eig(np.asarray(columns).T)
    mask = np.broadcast_to(np.asarray(_chain_modes(cache))[:, :, None], seed.shape)
    chain = np.linalg.norm(vectors[mask.reshape(-1)], axis=0) > 0.5
    return complex(values[chain][np.argmax(values[chain].real)])


def test_sparse_shift_invert_assembles_linked_chain_columns_only(monkeypatch) -> None:
    cache, params, seed, terms = _selected_linked_case()
    term_cfg = linear_terms_to_term_config(terms)
    target = _dense_chain_target(cache, params, term_cfg, seed)
    mask = _chain_modes(cache)

    def solve():
        messages: list[str] = []
        pair = lk.dominant_eigenpair(
            seed,
            cache,
            params,
            terms=terms,
            method="sparse_shift_invert",
            shift=target + 0.01,
            status_callback=messages.append,
        )
        return pair, " ".join(messages)

    (value, vector), status = solve()
    assert "n=320 " in status and "(320 of 512 unknowns)" in status
    assert vector.shape == seed.shape
    assert _off_chain_weight(vector, mask) == 0.0
    assert abs(complex(value) - target) <= by_precision(1.0e-9, 1.0e-5) * abs(target)
    monkeypatch.setattr(lk, "_linked_covered_mode_mask", lambda _cache: None)
    (full_value, _full_vector), full_status = solve()
    assert "n=512 " in full_status
    tol = by_precision(1.0e-12, 1.0e-5)
    assert abs(complex(value) - complex(full_value)) <= tol * abs(target)


@pytest.mark.parametrize("nm", [4, 5])
@pytest.mark.parametrize("use_shift", [True, False])
def test_banded_shift_invert_finds_the_dense_chain_eigenvalue(nm, use_shift) -> None:
    """Hermite-pair blocks reproduce the operator, odd Nm included, on chain modes only."""

    cache, params, seed, terms = _selected_linked_case(nm=nm)
    target = _dense_chain_target(
        cache, params, linear_terms_to_term_config(terms), seed
    )
    messages: list[str] = []
    value, vector, status = lk.dominant_eigenpair(
        seed,
        cache,
        params,
        terms=terms,
        method="banded",
        shift=target + 0.01 if use_shift else None,
        status_callback=messages.append,
        return_status=True,
    )
    assert status.route == "banded" and status.certified
    assert abs(complex(value) - target) <= by_precision(1.0e-8, 1.0e-5) * abs(target)
    assert _off_chain_weight(vector, _chain_modes(cache)) == 0.0
    assert any("truncation" in m for m in messages) == (not use_shift)


def test_banded_refinement_requests_no_dtype_jax_has_disabled() -> None:
    """With x64 off the refinement runs in complex64 instead of asking for float64."""

    import warnings

    with jax.enable_x64(False), warnings.catch_warnings():
        warnings.filterwarnings("error", message="Explicitly requested dtype")
        cache, params, seed, terms = _selected_linked_case()
        values, _vectors, _shift, _spectrum = ap.banded_ritz_pairs(
            seed,
            cache,
            params,
            linear_terms_to_term_config(terms),
            None,
            None,
        )
    assert np.all(np.isfinite(np.asarray(values)))


def test_banded_shift_invert_refuses_what_it_cannot_certify(monkeypatch) -> None:
    cache, params, seed, terms = _selected_linked_case()
    with pytest.raises(ValueError, match="Nm >= 4"):
        c, p, v, t = _selected_linked_case(nm=2)
        lk.dominant_eigenpair(v, c, p, terms=t, method="banded")
    monkeypatch.setattr(lk, "_eigenpair_relative_residual", lambda *_a: 1.0)
    with pytest.raises(RuntimeError, match="no original-operator-certified"):
        lk.dominant_eigenpair(seed, cache, params, terms=terms, method="banded")


def test_dense_estimate_is_the_fastest_eigenvalue_of_the_leading_truncation(
    monkeypatch,
) -> None:
    """Whole operator when small; else Laguerre < _COARSE_NL of the leading pairs."""

    rng = np.random.default_rng(4)
    nb, nl, rest = 4, 3, 2
    laguerre = np.tile(np.repeat(np.arange(nl), rest), (nb, 1))  # (4, 6) per block
    size = laguerre.shape[1]
    lower, diag, upper = rng.standard_normal(
        (3, nb, size, size)
    ) + 1j * rng.standard_normal((3, nb, size, size))

    def dense(rows_per_block, n_blocks):
        edge = np.cumsum([0] + [len(r) for r in rows_per_block[:n_blocks]])
        out = np.zeros((edge[-1], edge[-1]), complex)
        for b in range(n_blocks):
            r = rows_per_block[b]
            out[edge[b] : edge[b + 1], edge[b] : edge[b + 1]] = diag[b][np.ix_(r, r)]
            if b:
                p = rows_per_block[b - 1]
                out[edge[b] : edge[b + 1], edge[b - 1] : edge[b]] = lower[b][
                    np.ix_(r, p)
                ]
            if b + 1 < n_blocks:
                q = rows_per_block[b + 1]
                out[edge[b] : edge[b + 1], edge[b + 1] : edge[b + 2]] = upper[b][
                    np.ix_(r, q)
                ]
        return out

    def fastest(matrix):
        values = np.linalg.eigvals(matrix)
        return values[np.argmax(values.real)]

    everything = [np.arange(size)] * nb
    value, spectrum = ap._dense_estimate(lower, diag, upper, laguerre, nl)
    assert value == pytest.approx(fastest(dense(everything, nb)))
    assert np.sort_complex(spectrum.values) == pytest.approx(
        np.sort_complex(np.linalg.eigvals(dense(everything, nb)))
    )
    assert spectrum.norm == pytest.approx(np.linalg.norm(dense(everything, nb)))
    monkeypatch.setattr(ap, "_DENSE_N", 12)
    monkeypatch.setattr(ap, "_COARSE_NL", 2)
    kept = [
        np.flatnonzero(row < 2) for row in laguerre
    ]  # 4 unknowns a block: 3 pairs fit
    value, spectrum = ap._dense_estimate(lower, diag, upper, laguerre, nl)
    assert value == pytest.approx(fastest(dense(kept, 3))) and spectrum is None


def _diagonal_auto(monkeypatch, spectrum, coupling=None, dense_n=320):
    """``auto`` on the linked test case with ``A = diag(spectrum)`` (+ ``coupling``)."""

    cache, params, seed, terms = _selected_linked_case(nm=8)
    unit = float(ka._omega_scale(cache, params)) / 1.0392
    lam = jnp.asarray(spectrum(seed.shape) * unit, seed.dtype)

    def apply(g, *_a):
        return lam * g if coupling is None else lam * g + coupling(g) * unit

    for module in (ap, lk, ka):
        monkeypatch.setattr(module, "_apply_operator", apply)
    monkeypatch.setattr(ap, "_DENSE_N", dense_n)  # 320: the first two Hermite pairs
    trail: list[str] = []
    value, _, status = lk.dominant_eigenpair(
        seed,
        cache,
        params,
        terms=terms,
        status_callback=trail.append,
        return_status=True,
    )
    assert not any("using adaptive" in m for m in trail), trail  # banded certified it
    return complex(value) / unit, trail, status


def _tem_spectrum(shape):
    """Damped bulk; fast oscillators fill the dense truncation (first Hermite pair)."""

    rng = np.random.default_rng(3)
    spectrum = -0.06 - rng.random(shape) + 1j * rng.uniform(-2, 2, shape)
    spectrum[0, 0] += 12.9j
    spectrum[0, 0, 0, 0, 0], spectrum[1, 1, 0, 0, 3] = (
        -0.002 + 12.963j,
        -0.0433 + 0.1583j,
    )
    spectrum[1, -1, 0, 0, 4] = 0.6114 + 1.2020j  # chain mode, last Hermite pair
    return spectrum


def test_auto_does_not_certify_a_damped_pair_beside_a_growing_mode(monkeypatch) -> None:
    """The Dannert-Jenko TEM deck (s-alpha) at (8, 24), k_y rho_s = 0.3 (Phys. Plasmas 12, 072309).

    Its dense truncation lands on a fast damped oscillator (-0.0020+12.963j), the
    stepped state's shift walks ARPACK to the damped edge -0.0433+0.1583j, and the
    TEM 0.6114+1.2020j lies outside both. A diagonal operator with those three
    eigenvalues (in units of that deck's drift frequency 1.0392), the TEM in the last
    Hermite pair, puts the same spectrum outside the truncation.
    """

    value, _, status = _diagonal_auto(monkeypatch, _tem_spectrum)
    assert abs(value - (0.6114 + 1.2020j)) < 1e-4
    assert status.dominance_verified is False  # found past a truncated estimate


def _damped_spectrum(shape):
    """Damped only: the truncation's fastest mode is not the rightmost one (#638)."""

    rng = np.random.default_rng(3)
    spectrum = -0.06 - rng.random(shape) + 1j * rng.uniform(-2, 2, shape)
    spectrum[0, 0, 0, 0, 0] = -0.010 + 0.5j  # inside the truncation
    spectrum[1, -1, 0, 0, 4] = -0.007 + 10.0j  # rightmost, last Hermite pair
    return spectrum


def test_auto_does_not_claim_dominance_past_a_truncated_estimate(monkeypatch) -> None:
    """The rightmost mode sits 0.003 right of the truncation's pick at frequency 10.

    For any real Cayley pole it gains at most asinh(0.003 / 10) = 3e-4 per step,
    under the 1% threshold, so the check passes the slower pair, as on the
    damped Cyclone probe of #638 (pair -0.0104 or -0.0059 for -0.0039). The pair
    is a true eigenpair; its status must not claim it is the rightmost. With the
    whole operator in the dense estimate the rightmost is found and shown.
    """

    value, _, status = _diagonal_auto(monkeypatch, _damped_spectrum)
    assert status.certified and status.residual < 1e-6
    tol = by_precision(1.0e-6, 1.0e-4)
    assert abs(value - (-0.010 + 0.5j)) < tol  # the slower pair, kept
    assert status.dominance_verified is False
    value, _, status = _diagonal_auto(monkeypatch, _damped_spectrum, dense_n=3072)
    assert abs(value - (-0.007 + 10.0j)) < tol
    assert status.dominance_verified is True


def _pair_residual(matrix, value, vector) -> float:
    image = matrix @ vector
    scale = max(np.linalg.norm(image), abs(value) * np.linalg.norm(vector))
    return float(np.linalg.norm(image - value * vector) / scale)


def test_dominance_is_an_identification_in_the_dense_spectrum() -> None:
    """A pair is the rightmost only if it is that dense eigenvalue, unambiguously.

    A non-normal 6 x 6 matrix with eigenvalues 0.001 + i and 0.0005 + i: the exact
    0.0005 pair lies 5e-4 from the rightmost, inside the old 1e-3 * scale search
    offset, and is not the rightmost. Ambiguous, tied, uncertified, loosely
    converged and non-finite cases are not shown; no dense spectrum makes no claim.
    """

    rng = np.random.default_rng(7)
    eigenvalues = np.array([0.001 + 1j, 0.0005 + 1j, -0.2, -0.3 + 2j, -0.5 - 1j, -1.0])
    basis = np.eye(6) + 0.3 * rng.standard_normal((6, 6))
    matrix = basis @ np.diag(eigenvalues) @ np.linalg.inv(basis)
    dense = ap.DenseSpectrum(np.linalg.eigvals(matrix), float(np.linalg.norm(matrix)))

    def shown(k, certified=True, values=dense.values, norm=dense.norm):
        value, vector = eigenvalues[k], basis[:, k]
        residual = _pair_residual(matrix, value, vector)
        spectrum = None if values is None else ap.DenseSpectrum(values, norm)
        return ap.dominance_shown(value, residual, spectrum, certified)

    assert shown(0) is True
    assert shown(1) is False  # exact pair, 5e-4 left of the rightmost
    assert shown(0, certified=False) is False
    assert shown(0, values=np.zeros(0, complex)) is False  # a truncation
    assert shown(0, values=None) is None  # an explicit shift
    assert shown(0, values=np.append(dense.values, 0.001 + 1j + 1e-9)) is False  # twin
    assert shown(0, values=np.append(dense.values, 0.001 - 1e-9 + 3j)) is False  # tied
    assert shown(0, norm=-1.0) is False

    def bare(value, residual, values, norm=1.0):
        return ap.dominance_shown(value, residual, ap.DenseSpectrum(values, norm), True)

    for bad in (np.nan, complex(0.0, np.nan), -np.inf):  # True before the guard
        assert bare(0.001 + 1j, 0.0, [0.001 + 1j, bad]) is False
    assert bare(complex(np.nan, 1.0), 0.0, [0.001 + 1j]) is False
    assert bare(0.001 + 1j, 0.0, [0.001 + 1j], norm=np.inf) is False
    assert bare(0.001 + 1j, -1e-12, [0.001 + 1j]) is False
    assert bare(0.001 + 1j, np.nan, [0.001 + 1j]) is False
    assert bare(0.001 + 1j, 0.0, [0.001 + 1j]) is True
    # A value the dense rounding cannot place on the rightmost: e = 0.119 < 1.
    assert bare(-1.0, 0.0, [0.0, -100.0, -1e6], norm=1e6) is False
    # Residuals of no pair: 0.05 and 1 relative.
    assert bare(50.0, 0.05, [1.0, -1000.0], norm=1e3) is False
    assert bare(-1000.0, 1.0, [0.001 + 1j], norm=1e6) is False


def test_explicit_shift_and_adaptive_make_no_dominance_claim(monkeypatch) -> None:
    """None for a pair asked for near a shift; False for adaptive's Krylov pick.

    The adaptive solve is replaced by one that returns the banded pair as
    converged, so the test checks the status the adaptive route attaches.
    """

    cache, params, seed, terms = _selected_linked_case()
    target = _dense_chain_target(
        cache, params, linear_terms_to_term_config(terms), seed
    )
    value, vector, status = lk.dominant_eigenpair(
        seed, cache, params, terms=terms, shift=target + 0.01, return_status=True
    )
    assert status.route == "banded" and status.dominance_verified is None
    assert lk.eigen_status_payload(status)["eigen_dominance_verified"] is None
    fields = ap.AdaptivePropagatorSolution._fields
    solution = ap.AdaptivePropagatorSolution._make(
        [value, vector, 0.0, True, True] + [0] * (len(fields) - 5)
    )
    monkeypatch.setattr(lk, "adaptive_propagator_eigenpair", lambda *a, **k: solution)
    _value, _vector, status = lk.dominant_eigenpair(
        seed, cache, params, terms=terms, method="adaptive", return_status=True
    )
    assert status.route == "adaptive" and status.dominance_verified is False
    assert lk.eigen_status_payload(status)["eigen_dominance_verified"] is False
    assert lk.eigen_status_payload(None)["eigen_dominance_verified"] is None


def test_auto_pins_the_dense_rightmost_kinetic_electron_mode(tmp_path) -> None:
    """Cyclone Miller with kinetic electrons at (Nl, Nm) = (2, 12), k_y = 0.3 alone.

    The pin is the rightmost eigenvalue of the dense operator assembled column by
    column from the solver's own action (1152 unknowns), 0.25482988 - 0.28188708i,
    on the grid Ny = 4, y0 = 1/0.3 set here: at the deck's Ny = 24, y0 = 20 the
    same k_y gives 0.25483549 - 0.28190678i, so the grid is part of the pin.
    A time fit reaches it only once settled: at t_max = 2 it reads 3.6 times high.
    """

    import gkx
    from gkx.workflows.runtime.toml import load

    deck = (
        Path(__file__).parents[3]
        / "benchmarks/cases/cyclone_miller_kinetic_linear.toml"
    )
    text = deck.read_text()
    for old, new in (
        ("ntheta = 32", "ntheta = 8"),
        ("Ny = 24", "Ny = 4"),
        ("y0 = 20.0", "y0 = 3.3333333333333335"),
    ):
        assert old in text
        text = text.replace(old, new)
    (tmp_path / "deck.toml").write_text(text)
    result = gkx.solve(
        load(tmp_path / "deck.toml"), ky_target=0.3, solver="krylov", Nl=2, Nm=12
    )
    tol = by_precision(1.0e-6, 1.0e-4)  # float32: 2.0e-5 measured
    assert result.gamma == pytest.approx(0.2548298757, rel=tol)
    assert result.omega == pytest.approx(0.2818870822, rel=tol)


def test_auto_accepts_a_defective_rightmost_pair(monkeypatch) -> None:
    """A Jordan block at the TEM: the Cayley state grows like n, not exponentially.

    Its last-quarter growth, ln(100/75)/25 = 0.0115 per step, passes the refusal
    threshold, but the grown state's shift returns the same pair: accepted on the
    second pass, not sent to the adaptive route.
    """

    def jordan(g):  # couples the TEM slot to a twin at the same eigenvalue
        return jnp.zeros_like(g).at[1, -1, 0, 0, 4].set(0.5 * g[1, -1, 0, 0, 5])

    def spectrum(shape):
        s = _tem_spectrum(shape)
        s[1, -1, 0, 0, 5] = s[1, -1, 0, 0, 4]
        return s

    value, trail, _ = _diagonal_auto(monkeypatch, spectrum, jordan)
    assert abs(value - (0.6114 + 1.2020j)) < 1e-3
    assert any("returns" in m and "accepted" in m for m in trail)


def test_auto_survives_a_zero_drift_frequency(monkeypatch) -> None:
    """k_y = 0 or no gradient gives omega_scale = 0; a real spectrum must not divide by it."""

    monkeypatch.setattr(ap, "_omega_scale", lambda *_a: jnp.asarray(0.0))
    value, _, _ = _diagonal_auto(
        monkeypatch, lambda shape: -0.1 - np.random.default_rng(5).random(shape) + 0j
    )
    assert -0.11 < value.real < -0.1 and abs(value.imag) < 1e-6


def test_complex64_gate_admits_a_pair_at_the_rounding_floor(monkeypatch) -> None:
    """The gate scales with eps ||A|| / |lambda|: a fast (|A| ~ 1e3) operator in complex64.

    The float32 Dannert-Jenko TEM pair sat at 1.55e-4, 0.9 of eps ||A|| / |lambda|
    and above the fixed 1000 eps = 1.19e-4; spurious pairs sat 25-80 times higher.
    """

    cache, params, seed, terms = _selected_linked_case(nm=8)
    shape = seed.shape
    lam = np.full(shape, -1.0e3 + 0j)
    lam[0, 0, 0, 0, 0] = 0.1 + 1.0j
    lam = jnp.asarray(lam, jnp.complex64)
    monkeypatch.setattr(lk, "_apply_operator", lambda g, *_a: lam * g)
    vectors = np.zeros((2, *shape), np.complex64)
    vectors[:, 0, 0, 0, 0, 0] = 1.0
    vectors[0, 0, 0, 0, 0, 1] = 2e-7  # residual 2e-4: rounding level here
    vectors[1, 0, 0, 0, 0, 1] = 1e-5  # residual 1e-2: not a pair
    term_cfg = linear_terms_to_term_config(terms)
    for vec, ok in zip(vectors, (True, False), strict=True):
        pick = lambda: lk._pick_certified(  # noqa: E731
            jnp.asarray([0.1 + 1.0j], jnp.complex64),
            jnp.asarray(vec[None]),
            np.ones(1, bool),
            seed,
            cache,
            params,
            term_cfg,
            lk.KrylovConfig(),
            None,
            shift=0.1 + 1.0j,
            select_overlap=False,
            route="banded",
        )
        if ok:
            assert pick()[2].residual > 1.0e3 * np.finfo(np.float32).eps
        else:
            with pytest.raises(RuntimeError, match="no original-operator-certified"):
                pick()


def test_banded_refuses_an_operator_with_long_range_hermite_coupling(
    monkeypatch,
) -> None:
    cache, params, seed, terms = _selected_linked_case(nm=8)
    real = ap._apply_operator
    monkeypatch.setattr(
        ap,
        "_apply_operator",
        lambda g, *a: real(g, *a) + 0.1 * jnp.roll(g, 3, axis=-4),  # m -> m + 3
    )
    with pytest.raises(ValueError, match="not Hermite-banded"):
        lk.dominant_eigenpair(seed, cache, params, terms=terms, method="banded")


def test_shift_invert_inner_solve_stays_on_linked_chain_modes() -> None:
    cache, params, seed, terms = _selected_linked_case()
    term_cfg = linear_terms_to_term_config(terms)
    mask = ka._linked_covered_mode_mask(cache)
    solve = ka._shift_invert_apply_factory(
        seed,
        cache,
        params,
        term_cfg,
        sigma_val=jnp.asarray(0.05 - 0.1j, dtype=seed.dtype),
        gmres_tol=1.0e-8,
        gmres_maxiter=40,
        gmres_restart=20,
        shift_preconditioner="hermite-line",
    )
    x, stats = solve(ka._project_to_linked_cover(seed, mask), cache, params, term_cfg)
    assert float(jnp.linalg.norm(x)) > 0.0
    assert _off_chain_weight(x, np.asarray(mask)) == 0.0
    assert np.isfinite(float(stats.max_relative_residual))


def test_seed_without_linked_chain_component_is_refused() -> None:
    cache, params, seed, terms = _selected_linked_case()
    mask = ka._linked_covered_mode_mask(cache)
    off_chain = seed - ka._project_to_linked_cover(seed, mask)
    with pytest.raises(ValueError, match="linked-chain modes"):
        lk.dominant_eigenpair(off_chain, cache, params, terms=terms)
    with pytest.raises(ValueError, match="linked-chain modes"):
        ap.adaptive_propagator_eigenpair(off_chain, cache, params, terms)


def test_shift_invert_outer_residual_triggers_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _grid, cache, params, v0, _term_cfg, terms = _tiny_krylov_setup(linked=False)
    _patch_shift_invert(
        monkeypatch,
        lambda *args, **kwargs: (
            jnp.asarray(0.4 + 0.2j, dtype=v0.dtype),
            jnp.ones_like(v0),
        ),
    )
    monkeypatch.setattr(
        lk, "_apply_operator", lambda vector, *_args: jnp.zeros_like(vector)
    )
    monkeypatch.setattr(
        lk,
        "dominant_eigenpair_propagator_cached",
        lambda *args, **kwargs: (
            jnp.asarray(0.1 + 0.05j, dtype=v0.dtype),
            jnp.full_like(v0, 2.0),
        ),
    )
    monkeypatch.setattr(
        lk,
        "_eigenpair_relative_residual",
        lambda eigenvalue, *_args: 1.0 if float(jnp.real(eigenvalue)) > 0.2 else 0.0,
    )

    eigenvalue, eigenvector = lk.dominant_eigenpair(
        v0,
        cache,
        params,
        terms=terms,
        method="shift_invert",
        fallback_method="propagator",
        shift_outer_residual_tol=0.1,
    )

    assert jnp.allclose(eigenvalue, jnp.asarray(0.1 + 0.05j, dtype=v0.dtype))
    assert jnp.allclose(eigenvector, 2.0)


def testbuild_shift_invert_preconditioneritioner_rejects_unknown_mode() -> None:
    """An unsupported name must raise, not silently disable preconditioning.

    This function used to return ``(None, None)`` for anything outside its
    whitelist. A benchmark passed ``"auto"`` -- plausible, since three sibling
    options accept it -- got no preconditioner at all, and published results
    claiming the physics-aware Hermite-line inverse was active.
    """

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    sigma = jnp.asarray(0.1j, dtype=v0.dtype)

    for mode in ("unknown", "hermitline", "damping-diagonal"):
        with pytest.raises(ValueError, match="unknown shift-invert preconditioner"):
            ka.build_shift_invert_preconditioner(
                v0, cache, params, term_cfg, sigma, mode
            )

    # "auto" is a real policy resolved by _automatic_shift_preconditioner one
    # level up, so reaching this function with it means that layer was bypassed.
    # The message has to say that rather than suggest a substitute: mapping it to
    # "damping" would hand a damping diagonal to a caller that asked for a
    # physics-aware line solve.
    with pytest.raises(ValueError, match="was bypassed"):
        ka.build_shift_invert_preconditioner(v0, cache, params, term_cfg, sigma, "auto")


@pytest.mark.parametrize("mode", sorted(ka.SHIFT_PRECOND_NAMES - {"none"}))
def testbuild_shift_invert_preconditioneritioner_documented_names_resolve(
    mode: str,
) -> None:
    """Every advertised name builds a usable operator.

    Only ``"damping"`` returns a diagonal array; the line and field-corrected
    variants return ``(None, operator)`` because they are not diagonal. What has
    to hold for all of them is that an operator comes back and produces finite
    output -- a name that is accepted but resolves to nothing is the same defect
    as one that is silently dropped.

    ``pr3-cm`` is the one name whose builder needs host-built factors, so this
    test supplies them the way ``_shift_invert_branch`` does. It must not be
    exempted instead: the point of the parametrization is that every advertised
    spelling reaches a working operator.
    """

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    sigma = jnp.asarray(0.1j, dtype=v0.dtype)

    factors = None
    if mode in pr3.PR3_PRECOND_NAMES:
        factors, _meta = pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma)
    precond, operator = ka.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, mode, factors
    )

    assert callable(operator), f"{mode!r} is advertised but resolved to no operator"
    if mode == "damping":
        assert precond is not None
    result = operator(v0.reshape(-1))
    assert result.shape == (v0.size,)
    assert bool(jnp.all(jnp.isfinite(jnp.real(result))))


def testbuild_shift_invert_preconditioneritioner_opt_out_and_normalisation() -> None:
    """``None``/``"none"`` stay the opt-out; names are case- and space-tolerant."""

    _grid, cache, params, v0, term_cfg, _terms = _tiny_krylov_setup(linked=False)
    sigma = jnp.asarray(0.1j, dtype=v0.dtype)

    for opt_out in (None, "none", "NONE", " none "):
        assert ka.build_shift_invert_preconditioner(
            v0, cache, params, term_cfg, sigma, opt_out
        ) == (None, None)

    spaced, _ = ka.build_shift_invert_preconditioner(
        v0, cache, params, term_cfg, sigma, "  DAMPING "
    )
    assert spaced is not None


def test_line_and_field_preconditioners_are_not_the_damping_diagonal() -> None:
    """The advertised variants must actually differ from ``"damping"``.

    ``test_..._documented_names_resolve`` only asserts each name yields a usable
    operator, and on the tiny fixture that is satisfied trivially: with the drift
    terms zeroed there is nothing but collisional damping, so the Hermite line
    solve legitimately collapses onto the diagonal and all sixteen names agree to
    1e-16. A name that resolved to nothing would pass that test.

    So this one uses a cache where parallel streaming matters. Measured on the
    Cyclone linear case at ``Nl=4, Nm=16``: both variants differ from the damping
    diagonal by a relative 0.99. If that collapses, a run asking for the
    physics-aware preconditioner is silently getting the diagonal -- which is the
    defect the whole name-validation change exists to prevent.
    """

    from pathlib import Path

    from gkx.core_grid import select_ky_grid
    from gkx.geometry.flux_tube import sample_flux_tube_geometry
    from gkx.runtime import (
        build_runtime_geometry,
        build_runtime_linear_params,
        build_runtime_linear_terms,
    )
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    runtime, _raw = load_runtime_from_toml(
        Path("examples/01_linear_tokamak/case_full.toml")
    )
    analytic = build_runtime_geometry(runtime)
    ntheta = int(runtime.grid.ntheta)
    theta = jnp.linspace(
        float(runtime.grid.z_min), float(runtime.grid.z_max), ntheta, endpoint=False
    )
    geom = sample_flux_tube_geometry(analytic, theta)
    n_laguerre, n_hermite = 4, 16
    params = build_runtime_linear_params(runtime, Nm=n_hermite, geom=analytic)
    term_cfg = linear_terms_to_term_config(build_runtime_linear_terms(runtime))
    grid = select_ky_grid(
        build_spectral_grid(GridConfig(Nx=1, Ny=12, Nz=ntheta, Lx=6.0, Ly=62.83)), 3
    )
    cache = build_linear_cache(grid, geom, params, Nl=n_laguerre, Nm=n_hermite)
    state = jnp.ones(
        (n_laguerre, n_hermite, 1, 1, grid.z.size), dtype=jnp.complex128
    ) * (1.0 + 0.1j)
    sigma = jnp.asarray(0.1j, dtype=state.dtype)

    def applied(mode: str) -> jnp.ndarray:
        _precond, operator = ka.build_shift_invert_preconditioner(
            state, cache, params, term_cfg, sigma, mode
        )
        return operator(state.reshape(-1))

    reference = applied("damping")
    scale = float(jnp.max(jnp.abs(reference)))
    for mode in ("hermite-line", "field-corrected"):
        relative = float(jnp.max(jnp.abs(applied(mode) - reference))) / scale
        assert relative > 0.1, (
            f"{mode!r} is within {relative:.2e} of the damping diagonal on a cache "
            "where streaming matters, so it is not applying the line solve"
        )


# ---- from test_dot_precision_guard.py ----
# Guard the contractions that XLA would otherwise satisfy with TF32.
#
# On Ampere and later NVIDIA GPUs XLA may answer an unpinned ``dot`` on the tensor
# cores in TF32, which keeps 10 mantissa bits: a relative error of 2^-11 = 4.9e-04
# where float32 would give ~1e-07. Two properties make the defect hard to see.
#
# Nothing on CPU can observe it. There is no TF32 path there, so an unpinned dot
# and ``Precision.HIGHEST`` produce bit-identical CPU numbers and no assertion on a
# *value* can fail. The precision request, however, is recorded in the jaxpr on
# every backend, so that is what these tests assert.
#
# And it is shape-dependent. Measured on an RTX A4000, XLA uses TF32 only when the
# contraction is a genuine matrix product -- a free dimension left on *both*
# operands. Every vector-shaped contraction measured exact: a vdot of two length
# 4096 vectors at 4.2e-08, a ``(16,) x (16, 4096)`` tensordot at 1.2e-07, a
# ``(512, 512) x (512,)`` matvec at 1.1e-07, an ``n,kn->k`` einsum at 1.8e-07, and
# the Arnoldi Gram-Schmidt vdot inside its ``fori_loop`` at 8.7e-07. The matrix
# products on the same GPU: ``(16, 16) x (16, 4096)`` at 3.0e-04 and a real
# ``(m, m) x (m, m)`` at 3.1e-04 for m = 8, 64 and 512, every one of them back to
# ~1e-07 when pinned.
#
# So the hazard is not "a dot" but "a dot that is matrix-shaped", and a contraction
# can cross that line without being edited -- ``dominant_eigenpairs_propagator_cached``
# lifts a ``(candidates, k) x (k, n)`` product that is exact at the default
# ``candidates = 1`` and TF32 from two candidates on. ``assert_matrix_dots_pinned``
# therefore classifies by shape rather than by call site, which is what lets it
# catch a contraction that becomes hazardous because a config value moved.


EXACT = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)


def _overlap_ranking_origin() -> str:
    """Locate the exact exempt overlap lift without depending on preceding prose."""
    import ast
    import textwrap

    function = ka._propagator_arnoldi_restart_step
    lines, start = inspect.getsourcelines(function)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    target = ast.dump(
        ast.parse("jnp.tensordot(eigvecs.T, V[:krylov_dim], axes=1)", mode="eval").body
    )
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.dump(node) == target
    ]
    assert len(calls) == 1, "overlap lift changed; review its precision exemption"
    filename = Path(inspect.getfile(function)).name
    return f"{filename}:{start + calls[0].lineno - 1}"


ALLOWED_UNPINNED_MATRIX_DOTS = {
    _overlap_ranking_origin(): "overlap ranking only; argmax provably unmoved",
}


def _iter_dots(jaxpr):
    """Yield every ``dot_general``, descending into nested jaxprs.

    ``fori_loop``, ``scan``, ``cond``, ``pjit`` and ``custom_vjp`` all park their
    equations in a sub-jaxpr, so a scan of ``jaxpr.eqns`` alone sees none of the
    Arnoldi contractions -- they live inside the loop body.
    """

    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            yield eqn
        for value in eqn.params.values():
            for item in value if isinstance(value, (list, tuple)) else [value]:
                inner = getattr(item, "jaxpr", item)
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    yield from _iter_dots(inner)


def _is_matrix_product(eqn) -> bool:
    """True when both operands keep a free axis, i.e. the tensor-core case."""

    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = eqn.params[
        "dimension_numbers"
    ]
    lhs, rhs = eqn.invars[0].aval, eqn.invars[1].aval
    lhs_free = [
        axis
        for axis in range(len(lhs.shape))
        if axis not in lhs_contract and axis not in lhs_batch
    ]
    rhs_free = [
        axis
        for axis in range(len(rhs.shape))
        if axis not in rhs_contract and axis not in rhs_batch
    ]
    return bool(lhs_free) and bool(rhs_free)


def _origin(eqn) -> str:
    """Return ``file.py:line`` inside gkx for one equation, for the allowlist."""

    traceback = eqn.source_info.traceback
    for frame in getattr(traceback, "frames", []) or []:
        name = getattr(frame, "file_name", "")
        if "/gkx/" in name and "site-packages" not in name:
            return f"{name.rsplit('/', 1)[-1]}:{frame.line_num}"
    return "<unknown>"


def matrix_dots(function, *args, **kwargs):
    """Return ``(origin, precision)`` for every matrix-shaped dot in a callable."""

    jaxpr = jax.make_jaxpr(function)(*args, **kwargs).jaxpr
    return [
        (_origin(eqn), eqn.params["precision"])
        for eqn in _iter_dots(jaxpr)
        if _is_matrix_product(eqn)
    ]


def assert_matrix_dots_pinned(label, function, *args, **kwargs) -> int:
    """Assert every matrix-shaped contraction is pinned; return how many there were."""

    found = matrix_dots(function, *args, **kwargs)
    unpinned = [
        origin
        for origin, precision in found
        if precision is None and origin not in ALLOWED_UNPINNED_MATRIX_DOTS
    ]
    assert not unpinned, (
        f"{label} contains matrix-shaped contractions with no precision request: "
        f"{sorted(set(unpinned))}. XLA satisfies these with TF32 on Ampere and "
        "later NVIDIA GPUs (10 mantissa bits, ~4.9e-04 relative). Pin them with "
        "precision=jax.lax.Precision.HIGHEST, or add the call site to "
        "ALLOWED_UNPINNED_MATRIX_DOTS with the measurement that says it is safe."
    )
    return len(found)


def _linear_setup():
    grid_cfg = GridConfig(Nx=4, Ny=4, Nz=8, Lx=6.0, Ly=6.0, boundary="periodic")
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(
        omega_d_scale=1.0,
        omega_star_scale=1.0,
        nu=0.01,
        nu_hyper=0.01,
        damp_ends_rate=0.0,
        damp_ends_widthfrac=0.0,
    )
    nl, nm = 2, 4
    cache = build_linear_cache(grid, geom, params, Nl=nl, Nm=nm)
    terms = LinearTerms(
        streaming=1.0,
        mirror=1.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        collisions=1.0,
        hypercollisions=1.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )
    term_cfg = linear_terms_to_term_config(terms)
    rng = np.random.default_rng(0)
    shape = (nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    v0 = jnp.asarray(
        rng.normal(size=shape) + 1j * rng.normal(size=shape), dtype=jnp.complex64
    )
    return cache, params, term_cfg, v0


def test_gauss_newton_normal_equations_pin_exact_dot_precision() -> None:
    """J^T J is the one matrix product in the inverse-design step.

    Forming the normal equations squares the conditioning, so TF32's 10 mantissa
    bits land directly in the step: 1.8e-04 on the entries and 1.7e-04 on the
    step against float64 on an RTX A4000, versus the 1.0e-04 rtol the geometry
    AD-versus-FD report gates on. The matvec and the vector dot on either side of
    it are vector-shaped and stay exact unpinned, so only one pin is expected.
    """

    jac = jnp.asarray(np.linspace(0.1, 1.6, 12).reshape(4, 3), dtype=jnp.float32)
    residual = jnp.asarray([0.3, -0.2, 0.5, 0.1], dtype=jnp.float32)
    found = matrix_dots(
        lambda j, r: _damped_gauss_newton_step(j, r, damping=1.0e-6), jac, residual
    )
    assert found, "the Gauss-Newton step lowered to no matrix dot; the guard is vacuous"
    assert all(precision == EXACT for _origin, precision in found), (
        f"the normal-equations product is unpinned ({found}); TF32 puts 1.7e-04 "
        "into a step whose own report gates at rtol 1.0e-04"
    )


def test_hot_path_matrix_contractions_are_pinned() -> None:
    """No matrix-shaped contraction in the solver hot paths may be left to TF32.

    A repo-wide ratchet scoped to the paths that actually run on a GPU. It is
    shape-aware on purpose: pinning every dot would cost throughput on the
    vector-shaped majority that measures exact anyway, while pinning by call site
    would miss the case this audit found -- a contraction that becomes a matrix
    product because a config value changed, with no edit to the line.
    """

    cache, params, term_cfg, v0 = _linear_setup()
    checked = 0
    checked += assert_matrix_dots_pinned(
        "_arnoldi",
        lambda value: ka._arnoldi(
            value, ka._apply_operator, cache, params, term_cfg, 8
        ),
        v0,
    )
    checked += assert_matrix_dots_pinned(
        "_operator_arnoldi_restart_step",
        lambda value: ka._operator_arnoldi_restart_step(
            value,
            value,
            cache,
            params,
            term_cfg,
            krylov_dim=8,
            omega_min_factor=0.0,
            omega_target_factor=2.0,
            omega_cap_factor=10.0,
            omega_sign=1,
            select_overlap=True,
        ),
        v0,
    )
    checked += assert_matrix_dots_pinned(
        "_propagator_arnoldi_restart_step",
        lambda value: ka._propagator_arnoldi_restart_step(
            value,
            value,
            ka._apply_operator,
            cache,
            params,
            term_cfg,
            krylov_dim=8,
            horizon=jnp.asarray(1.0),
            growth_only=True,
            omega_min_factor=0.0,
            omega_target_factor=2.0,
            omega_cap_factor=10.0,
            omega_sign=1,
            select_overlap=True,
        ),
        v0,
    )
    checked += assert_matrix_dots_pinned(
        "dominant_eigenpair_power",
        lambda value: ka.dominant_eigenpair_power(
            value, cache, params, term_cfg, iterations=2, dt=0.01
        ),
        v0,
    )
    for candidates in (1, 4):
        checked += assert_matrix_dots_pinned(
            f"dominant_eigenpairs_propagator_cached(candidates={candidates})",
            lambda value, count=candidates: kp.dominant_eigenpairs_propagator_cached(
                value,
                cache,
                params,
                term_cfg,
                krylov_dim=8,
                dt=0.01,
                propagator_steps=2,
                candidates=count,
            ),
            v0,
        )
    # Three today: the allowlisted overlap lift in the propagator restart, and the
    # candidate lift at each of the two candidate counts. The floor is here so that
    # a refactor which stops reaching these paths fails loudly instead of leaving a
    # sweep that asserts nothing.
    assert checked >= 3, (
        f"only {checked} matrix-shaped contractions were reached; the sweep has "
        "stopped exercising the paths it is supposed to guard"
    )


# --------------------------------------------------------------------------- #
# pr3-cm (Q28): the structured preconditioner and its exact z-block solve        #
# --------------------------------------------------------------------------- #
def _pr3_setup(*, Nx: int = 1, Nl: int = 6, Nm: int = 6, nu: float = 0.0):
    """A fixture with the terms ``pr3-cm`` actually splits switched on.

    ``_tiny_krylov_setup`` zeroes the drifts, the mirror, the drive and the end
    damping, which leaves the z-local block diagonal in ``(l, m)`` and would
    make every structural assertion below true for the wrong reason: a diagonal
    block is l-tridiagonal whatever the physics does. This one turns them on,
    and uses linked boundaries, because the z-mean drift bookkeeping is the
    whole content of the ``-cm`` suffix and the chain cover is what the
    Hermite-line solve restricts to.

    ``Nx`` and ``nu`` are the two knobs the guards react to: ``Nx > 1`` gives
    the grid zonal ``(ky = 0, kx > 0)`` rows, whose adiabatic ``<phi>`` sums
    over z and so is not z-local, and ``nu > 0`` switches on a collision
    operator that couples the Laguerre index beyond ``l +- 1``.
    """

    grid_cfg = GridConfig(
        Nx=Nx, Ny=4, Nz=8, Lx=6.0, Ly=6.0, boundary="linked", y0=20.0, jtwist=1
    )
    cfg = CycloneBaseCase(grid=grid_cfg)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(
        omega_d_scale=1.0,
        omega_star_scale=1.0,
        nu=nu,
        nu_hyper=0.0,
        damp_ends_rate=0.1,
        damp_ends_widthfrac=0.125,
    )
    cache = build_linear_cache(grid, geom, params, Nl=Nl, Nm=Nm)
    shape = (Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    rng = np.random.default_rng(0)
    v0 = jnp.asarray(
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape),
        dtype=jnp.complex128,
    )
    terms = LinearTerms(
        streaming=1.0,
        mirror=1.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        collisions=1.0,
        hypercollisions=1.0,
        end_damping=1.0,
        apar=0.0,
        bpar=0.0,
    )
    return cache, params, v0, linear_terms_to_term_config(terms)


_PR3_SIGMA = 0.05 - 0.2j


def _pr3_tol() -> float:
    """Exactness bound: float64 round-off, or float32 with TF32 GPU products."""

    return 1.0e-12 if jax.config.read("jax_enable_x64") else 1.0e-3


def test_pr3_block_thomas_and_dense_blocks_are_the_same_preconditioner() -> None:
    """Block-Thomas plus the Woodbury field correction is exact, not cheaper.

    Without collisions the field-free z-block is tridiagonal in the Laguerre
    index and the field part is ``R F``, rank one per active field. The
    structured solve must then equal the dense inverse of the whole probed
    block to rounding, both block models must reproduce the z-local operator
    itself on a random vector, and the structured factors must be smaller.
    """

    cache, params, v0, term_cfg = _pr3_setup()
    sigma = jnp.asarray(_PR3_SIGMA, dtype=v0.dtype)

    exact, exact_meta = pr3.build_pr3_factors(
        v0, cache, params, term_cfg, sigma, block_solve="block-thomas"
    )
    dense, dense_meta = pr3.build_pr3_factors(
        v0, cache, params, term_cfg, sigma, block_solve="dense"
    )
    _auto, auto_meta = pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma)
    assert auto_meta["block_solve"] == "block-thomas"
    assert exact_meta["locality_defect"] < _pr3_tol()
    assert dense_meta["locality_defect"] < _pr3_tol()
    assert exact_meta["alpha"] == pytest.approx(dense_meta["alpha"], rel=_pr3_tol())

    probe = v0.reshape(-1)
    fast = pr3.build_pr3_apply(v0, cache, params, term_cfg, exact)(probe)
    slow = pr3.build_pr3_apply(v0, cache, params, term_cfg, dense)(probe)
    relative = float(jnp.linalg.norm(fast - slow) / jnp.linalg.norm(slow))
    assert relative < _pr3_tol(), (
        f"block-Thomas and dense applies differ by {relative:.3g}"
    )
    stored = [sum(leaf.nbytes for leaf in jax.tree.leaves(f)) for f in (exact, dense)]
    assert stored[0] < stored[1]
    assert [exact_meta["factor_bytes"], dense_meta["factor_bytes"]] == stored
    # The pre-build estimate the memory limit uses bounds what is stored.
    for dense, actual in zip((False, True), stored):
        assert actual <= pr3.pr3_factor_bytes(v0.shape, v0.dtype, dense) < 2 * actual


@pytest.mark.parametrize("nl", [1, 2, 5])
def test_pr3_block_thomas_branches_solve_the_block_tridiagonal_system(
    monkeypatch, nl
) -> None:
    """Both platform branches of the substitution (scans on CPU, unrolled
    elsewhere) solve ``(T - s1) x = b`` for a random block-tridiagonal ``T``,
    one block row included; they differ only in evaluation order."""

    rng = np.random.default_rng(1)
    nb, nm, s1 = 3, 4, 0.7

    def c(*shape):
        return jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))

    diag = c(nb, nl, nm, nm) + 4.0 * jnp.eye(nm)
    lower, upper, b = c(nb, nl, nm, nm), c(nb, nl, nm, nm), c(nb, nl, nm, 1)
    dense = jnp.zeros((nb, nl, nm, nl, nm), diag.dtype)
    for a in range(nl):
        dense = dense.at[:, a, :, a, :].set(diag[:, a] - s1 * jnp.eye(nm))
        if a:
            dense = dense.at[:, a, :, a - 1, :].set(lower[:, a])
            dense = dense.at[:, a - 1, :, a, :].set(upper[:, a - 1])
    want = jnp.linalg.solve(dense.reshape(nb, nl * nm, nl * nm), b.reshape(nb, -1, 1))
    want = want.reshape(nb, -1)
    factors = pr3._thomas_factor(diag, lower, upper, s1)
    for branch in ("cpu", "default"):
        monkeypatch.setattr(
            jax.lax, "platform_dependent", lambda *a, **kw: kw[branch](*a)
        )
        got = pr3._thomas_solve(factors, b).reshape(nb, -1)
        np.testing.assert_allclose(
            np.asarray(got), np.asarray(want), rtol=0, atol=_pr3_tol() * 1e3
        )


def test_pr3_traced_build_refuses_a_zonal_grid_by_shape() -> None:
    """A traced build cannot measure the model, so a grid with zonal
    ``(ky = 0, kx > 0)`` rows is refused by shape before anything is built."""

    cache, params, v0, term_cfg = _pr3_setup(Nx=4)
    sigma = jnp.asarray(_PR3_SIGMA, dtype=v0.dtype)
    with pytest.raises(ValueError, match="not z-local.*several ky and kx"):
        jax.jit(lambda s: pr3.build_pr3_factors(v0, cache, params, term_cfg, s)[0])(
            sigma
        )


@pytest.mark.slow
def test_pr3_collisions_take_the_dense_blocks_and_nonlocal_grids_are_refused() -> None:
    """Collision conservation couples every Laguerre index; zonal rows sum over z.

    ``"auto"`` sends a collisional operator to the dense blocks by rule, an
    explicit ``"block-thomas"`` is checked and refused, and a grid with zonal
    ``(ky = 0, kx > 0)`` rows (adiabatic ``<phi>`` is a sum over z) is refused
    whatever the block solve, with the alternatives named.
    """

    cache, params, v0, term_cfg = _pr3_setup(nu=0.01)
    sigma = jnp.asarray(_PR3_SIGMA, dtype=v0.dtype)

    _factors, meta = pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma)
    assert meta["block_solve"] == "dense"
    assert "collisions" in meta["block_solve_reason"]
    assert meta["locality_defect"] < _pr3_tol()
    with pytest.raises(ValueError, match="not l-tridiagonal"):
        pr3.build_pr3_factors(
            v0, cache, params, term_cfg, sigma, block_solve="block-thomas"
        )

    cache, params, v0, term_cfg = _pr3_setup(Nx=4)
    with pytest.raises(ValueError, match="not z-local.*hermite-line' or the diagonal"):
        pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma)


@pytest.mark.slow
def test_pr3_shift_invert_certifies_the_cyclone_eigenpair() -> None:
    """Shift-invert with pr3-cm passes the outer residual gate and returns the
    eigenvalue the adaptive propagator route finds (Cyclone ITG, linked line,
    one ky, (Nl, Nm) = (4, 8); measured agreement 1.2e-10)."""

    cfg = CycloneBaseCase(
        grid=GridConfig(Nx=1, Ny=4, Nz=16, Lx=6.0, Ly=12.0, boundary="linked")
    )
    grid = select_ky_grid(build_spectral_grid(cfg.grid), 1)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(kpar_scale=float(geom.gradpar()))
    cache = build_linear_cache(grid, geom, params, Nl=4, Nm=8)
    shape = (4, 8, grid.ky.size, 1, grid.z.size)
    seed = jnp.exp(1j * (jnp.arange(np.prod(shape)) + 1.0) * 0.618).reshape(shape)
    reference, _ = dominant_eigenpair(
        seed, cache, params, terms=LinearTerms(), method="adaptive"
    )
    messages: list[str] = []
    value, _vector = dominant_eigenpair(
        seed, cache, params, terms=LinearTerms(), method="shift_invert",
        shift=complex(reference) + 0.01, shift_preconditioner="pr3-cm",
        shift_maxiter=300, shift_restart=60, shift_tol=1e-7,
        status_callback=messages.append,
    )  # fmt: skip
    assert any("block-thomas solve" in m for m in messages)
    assert abs(complex(value) - complex(reference)) < 1e-8 * abs(complex(reference))


def test_pr3_refuses_factors_above_the_memory_limit(monkeypatch) -> None:
    cache, params, v0, term_cfg = _pr3_setup()
    monkeypatch.setattr(pr3, "PR3_MAX_FACTOR_BYTES", 1024)
    with pytest.raises(ValueError, match="GiB of factors"):
        pr3.build_pr3_factors(v0, cache, params, term_cfg, _PR3_SIGMA)


_PR3_FLOAT32_SCRIPT = """
import json, sys
import jax, jax.numpy as jnp
assert not jax.config.read("jax_enable_x64")
import gkx.solvers.linear.preconditioner as pr3
from unit.solvers.test_linear_krylov_core import _pr3_setup, _PR3_SIGMA

def build(**kw):
    solve = kw.pop("block_solve", "auto")
    cache, params, v0, term_cfg = _pr3_setup(**kw)
    v0 = v0.astype(jnp.complex64)
    try:
        factors, meta = pr3.build_pr3_factors(
            v0, cache, params, term_cfg, _PR3_SIGMA, block_solve=solve
        )
    except ValueError as exc:
        return None, {"error": str(exc)}
    return pr3.build_pr3_apply(v0, cache, params, term_cfg, factors)(v0.reshape(-1)), meta

fast, exact = build(block_solve="block-thomas")
slow, dense = build(block_solve="dense")
exact["dtype"] = str(fast.dtype)
exact["apply_relative"] = float(jnp.linalg.norm(fast - slow) / jnp.linalg.norm(slow))
weak = build(nu=1e-3, block_solve="block-thomas")[1]
json.dump({"exact": exact, "weak_collisions": weak}, sys.stdout, default=str)
"""


@pytest.mark.slow
def test_pr3_builds_at_float32_and_still_refuses_what_float64_refuses() -> None:
    """Float32 builds both block solves, which agree, and still refuses a
    structured model that misses weak collisions: the check is against the
    dense model's defect at the same precision, not an absolute floor."""

    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    tests_root = Path(__file__).resolve().parents[2]
    repo_root = tests_root.parent
    # The child is not traced: under coverage it hangs shard 8 in CI.
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in {"JAX_ENABLE_X64", "GKX_X64"}
        and not key.startswith(("COV_CORE", "COVERAGE"))
    }
    env["JAX_ENABLE_X64"] = "false"
    env["PYTHONPATH"] = os.pathsep.join(
        [str(repo_root / "src"), str(repo_root), str(tests_root)]
        + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    result = subprocess.run(
        [sys.executable, "-c", _PR3_FLOAT32_SCRIPT],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        cwd=repo_root,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)

    exact = report["exact"]
    assert "error" not in exact, exact.get("error")
    assert exact["dtype"] == "complex64"
    assert exact["block_solve"] == "block-thomas"
    assert exact["locality_defect"] < 3.5e-4
    # Same preconditioner both ways; float32 GPU products default to TF32
    # (4.3e-5 measured on an RTX A4000), CPU agrees to 1e-6.
    assert exact["apply_relative"] < 1.0e-3
    # Weak collisions miss the structured model by 1e-5 of the operator: under
    # sqrt(eps) of float32, but far above the dense model's round-off.
    assert "not l-tridiagonal" in report["weak_collisions"]["error"]


def test_pr3_parameter_follows_the_symbol_rule_and_is_overridable() -> None:
    """``alpha = -sqrt(s d)`` by default; the shift split is ``s1 = sigma/2 - alpha``."""

    cache, params, v0, term_cfg = _pr3_setup()
    sigma = jnp.asarray(_PR3_SIGMA, dtype=v0.dtype)

    _f, auto = pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma)
    assert auto["alpha_source"] == "symbol-bounds"
    assert auto["alpha"][1] == 0.0 and auto["alpha"][0] < 0.0
    # 2 s1 + 2 alpha = sigma is what makes the two half-steps add up.
    s1 = complex(*auto["s1"])
    alpha = complex(*auto["alpha"])
    assert 2.0 * s1 + 2.0 * alpha == pytest.approx(complex(_PR3_SIGMA))
    assert auto["sweeps"] == 3

    _f, forced = pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma, alpha=-2.5)
    assert forced["alpha_source"] == "explicit"
    assert forced["alpha"] == [-2.5, 0.0]

    with pytest.raises(ValueError, match="shift_precond_block_solve must be one of"):
        pr3.build_pr3_factors(
            v0, cache, params, term_cfg, sigma, block_solve="tridiagonal"
        )
    with pytest.raises(ValueError, match="alpha must be non-zero"):
        pr3.build_pr3_factors(v0, cache, params, term_cfg, sigma, alpha=0.0)


def test_pr3_needs_its_factors() -> None:
    """Reaching the traced builder without factors is a caller error, not a typo."""

    cache, params, v0, term_cfg = _pr3_setup()
    sigma = jnp.asarray(_PR3_SIGMA, dtype=v0.dtype)

    with pytest.raises(ValueError, match="needs the factors"):
        ka.build_shift_invert_preconditioner(
            v0, cache, params, term_cfg, sigma, "pr3-cm"
        )


# ---- from test_adaptive_eigenmodes.py ----
# Small, executable physics gates for the optional adaptive eigensolver.


_ADAPTIVE_EIGEN_MARKS = [
    pytest.mark.integration,
    requires_paired_solvax(
        "adaptive_eigenpair",
        "eigenpair_reverse",
        "estimate_rk4_timestep",
        "propagator_eigenpairs",
    ),
]


def _adaptive_eigen_marked(fn):
    for mark in reversed(_ADAPTIVE_EIGEN_MARKS):
        fn = mark(fn)
    return fn


_ROOT = Path(__file__).resolve().parents[3]
# Open in float32 (GKX issue #664), measured on CPU with the fast config below: ETG
# (residual 1.86) and TEM (6.85) do not certify; KBM certifies 0.6% off the dense
# pair. ITG and Miller pass on CPU (they did not certify on an RTX A4000, jax 0.6.2).


def _f32_open(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(
        not jax.config.jax_enable_x64, reason=f"float32, #664: {reason}", strict=False
    )


_UNCERTIFIED = _f32_open("adaptive-propagator pair does not certify")
_KBM_OFF = _f32_open("adaptive-propagator pair 0.6% off the dense pair")
_PHYSICS_CASES = [
    pytest.param(*case, id=case[0], marks=marks)
    for case, marks in (
        (("ITG-adiabatic-electron", "examples/08_quasilinear/case_full.toml", False), ()),
        (("ETG-adiabatic-ion", "benchmarks/cases/etg_linear_scan.toml", False), _UNCERTIFIED),
        (("TEM-finite-electron-mass", "benchmarks/cases/tem_linear.toml", False), _UNCERTIFIED),
        (("KBM-Apar", "examples/06_electromagnetic/case_full.toml", False), _KBM_OFF),
        (("KBM-Apar-Bpar", "examples/06_electromagnetic/case_full.toml", True), _KBM_OFF),
        (("Miller", "benchmarks/cases/cyclone_miller_quasilinear.toml", False), ()),
        (("QHS", "examples/02_linear_stellarator/case_full.toml", False), ()),
        (("QI", "benchmarks/cases/w7x_linear_quasilinear_vmec.toml", False), ()),
    )
]  # fmt: skip
_FAST_CONFIG = AdaptiveLinearEigensolverConfig(
    krylov_dim=16,
    restart_krylov_dim=8,
    chunk_horizon=10.0,
    stability_dimension=8,
    adjoint_krylov_dim=16,
)


def _generated_vmec_eik(runtime, tmp_path):
    """Generate this runtime's own geometry from its wout, never reuse a cache entry.

    The user cache ``vmec_eik`` holds whatever earlier runs generated, keyed on the wout's
    mtime and the whole request, so a cached fixture is some other deck's geometry
    and the dominant eigenpair of some of them does not certify. A missing wout or
    backend skips, or fails when ``GKX_REQUIRE_VMEC_GEOMETRY`` is set, as the
    nightly slow job sets it.
    """

    from gkx.geometry.imported_vmec import internal_vmec_backend_available
    from gkx.geometry.vmec_eik import generate_runtime_vmec_eik

    if runtime.geometry.model != "vmec":
        return runtime
    missing = None
    if (
        runtime.geometry.vmec_file is None
        or not Path(runtime.geometry.vmec_file).exists()
    ):
        missing = "VMEC integration needs its wout (vmex input.NAME in examples/vmec)"
    elif not internal_vmec_backend_available():
        missing = "VMEC integration needs booz_xform_jax"
    if missing is not None:
        if os.environ.get("GKX_REQUIRE_VMEC_GEOMETRY", "").strip() not in ("", "0"):
            pytest.fail(f"GKX_REQUIRE_VMEC_GEOMETRY is set: {missing}")
        pytest.skip(missing)
    out = generate_runtime_vmec_eik(runtime, output_path=tmp_path / "geometry.eik.nc")
    return replace(
        runtime,
        geometry=replace(
            runtime.geometry, model="imported-eik", geometry_file=str(out)
        ),
    )


@pytest.mark.parametrize(
    ("_name", "relative_path", "enable_bpar"),
    _PHYSICS_CASES,
)
@_adaptive_eigen_marked
def test_adaptive_observables_match_dense_across_physics(
    _name: str,
    relative_path: str,
    enable_bpar: bool,
    tmp_path: Path,
) -> None:
    """Cover branch, field, species, boundary, and geometry dispatch."""

    runtime, raw = load_runtime_from_toml(_ROOT / relative_path)
    if _name == "KBM-Apar":  # example 06 is Miller; keep an s-alpha + A_par row
        runtime = replace(runtime, geometry=replace(runtime.geometry, model="s-alpha"))
    runtime = replace(
        runtime,
        grid=replace(
            runtime.grid,
            Nx=1,
            Nz=8,
            ntheta=8 if runtime.grid.ntheta is not None else None,
            nperiod=1 if runtime.grid.nperiod is not None else None,
        ),
    )
    runtime = _generated_vmec_eik(runtime, tmp_path)
    if runtime.geometry.model == "imported-eik":
        from gkx.geometry import load_imported_geometry_netcdf

        imported = load_imported_geometry_netcdf(runtime.geometry.geometry_file)
        if imported.theta_closed_interval:
            imported = imported.trim_terminal_theta_point()
        nz = int(imported.theta.size)
        runtime = replace(
            runtime,
            grid=replace(runtime.grid, Nz=nz, ntheta=nz),
        )
    if enable_bpar:
        runtime = replace(
            runtime,
            physics=replace(runtime.physics, use_bpar=True),
            terms=replace(runtime.terms, bpar=1.0),
        )
    runtime_geometry = build_runtime_geometry(runtime)
    full_grid = build_spectral_grid(runtime.grid)
    ky_index = int(
        np.argmin(np.abs(np.asarray(full_grid.ky) - float(raw["run"]["ky"])))
    )
    grid = select_ky_grid(full_grid, ky_index)
    geometry = (
        runtime_geometry
        if isinstance(runtime_geometry, FluxTubeGeometryData)
        else sample_flux_tube_geometry(runtime_geometry, grid.z)
    )
    params = build_runtime_linear_params(runtime, Nm=4, geom=runtime_geometry)
    terms = build_runtime_linear_terms(runtime)
    adaptive_config = (
        AdaptiveLinearEigensolverConfig() if _name in {"QHS", "QI"} else _FAST_CONFIG
    )

    def objective(eigensolver: str) -> jax.Array:
        return solver_objective_vector_from_geometry(
            geometry,
            spectral_grid=grid,
            n_laguerre=2,
            n_hermite=4,
            params_linear=params,
            terms=terms,
            eigensolver=eigensolver,
            adaptive_config=adaptive_config,
        )

    dense = objective("dense")
    adaptive = objective("adaptive-propagator")
    # float32 certifies the eigenpair at 1e3 eps32 (docs/differentiable_eigensolver.rst).
    rtol, atol = by_precision(1.0e-8, 1.0e-4), by_precision(1.0e-9, 1.0e-5)
    np.testing.assert_allclose(adaptive, dense, rtol=rtol, atol=atol)
    if callable(getattr(solvax, "exponential_eigenpairs", None)):
        exponential = solver_objective_vector_from_geometry(
            geometry,
            spectral_grid=grid,
            n_laguerre=2,
            n_hermite=4,
            params_linear=params,
            terms=terms,
            eigensolver="adaptive-propagator",
            adaptive_config=replace(
                adaptive_config,
                exponential_krylov_dim=128,
                exponential_horizon=10.0,
                max_restarts=6,
            ),
        )
        np.testing.assert_allclose(exponential, dense, rtol=rtol, atol=atol)


@pytest.mark.slow
@_adaptive_eigen_marked
def test_qi_sparse_shift_invert_matches_dense_dominant_mode(tmp_path: Path) -> None:
    """Sparse shift-invert agrees with the dense rightmost eigenvalue at each resolution.

    Each (Nl, Nm) pair is checked on its own: the sparse and dense solvers must
    return the same eigenvalue of the same operator. The test does not check
    convergence of that eigenvalue in (Nl, Nm).
    """

    from gkx.geometry import load_imported_geometry_netcdf

    case = _ROOT / "benchmarks/cases/w7x_linear_quasilinear_vmec.toml"
    runtime, raw = load_runtime_from_toml(case)
    runtime = _generated_vmec_eik(runtime, tmp_path)
    geometry = load_imported_geometry_netcdf(runtime.geometry.geometry_file)
    if geometry.theta_closed_interval:
        geometry = geometry.trim_terminal_theta_point()
    nz = int(geometry.theta.size)
    runtime = replace(
        runtime,
        grid=replace(runtime.grid, Nx=1, Nz=nz, ntheta=nz, nperiod=1),
    )
    full_grid = build_spectral_grid(runtime.grid)
    ky_index = int(
        np.argmin(np.abs(np.asarray(full_grid.ky) - float(raw["run"]["ky"])))
    )
    grid = select_ky_grid(full_grid, ky_index)
    terms = build_runtime_linear_terms(runtime)

    for nl, nm in ((8, 16), (10, 20)):
        params = build_runtime_linear_params(runtime, Nm=nm, geom=geometry)
        cache = build_linear_cache(grid, geometry, params, Nl=nl, Nm=nm)
        density = jnp.asarray(params.density)
        species_shape = () if density.ndim == 0 else (int(density.size),)
        shape = species_shape + (nl, nm, 1, 1, nz)
        size = int(np.prod(shape))

        def apply(state, cache=cache, params=params, shape=shape):
            return linear_rhs_cached(
                state.reshape(shape),
                cache,
                params,
                terms=terms,
                use_jit=False,
                use_custom_vjp=False,
            )[0]

        columns = jax.jit(
            jax.vmap(lambda unit: apply(unit).reshape(-1), in_axes=1, out_axes=1)
        )
        matrix = np.empty((size, size), dtype=np.complex128)
        for start in range(0, size, 512):
            stop = min(start + 512, size)
            units = jnp.eye(size, stop - start, -start, dtype=jnp.complex128)
            matrix[:, start:stop] = np.asarray(columns(units))
        spectrum = scipy.linalg.eigvals(matrix, overwrite_a=True, check_finite=False)
        del matrix
        dense = complex(spectrum[np.argmax(spectrum.real)])
        assert dense.real > 0.0
        # The shift sits 1% of |lambda| off the eigenvalue, inside its basin.
        seed = jnp.exp(1j * jnp.arange(size) * np.sqrt(2.0)).reshape(shape)
        value_array, vector = dominant_eigenpair(
            seed,
            cache,
            params,
            terms=terms,
            method="sparse_shift_invert",
            shift=dense * (1.0 + 0.01j),
            shift_selection="growth",
            shift_tol=1.0e-10,
            shift_maxiter=20_000,
            shift_outer_residual_tol=1.0e-10,
        )
        value = complex(value_array)
        image = apply(vector)
        residual = float(
            jnp.linalg.norm(image - value * vector)
            / jnp.maximum(jnp.linalg.norm(image), abs(value) * jnp.linalg.norm(vector))
        )
        assert residual < 1.0e-10
        # Solver agreement at this (Nl, Nm), not convergence across resolutions.
        # Measured |value - dense| / |dense|: 1.3e-12 at (8, 16), 6.5e-13 at (10, 20).
        assert abs(value - dense) < 1.0e-9 * abs(dense)


@_adaptive_eigen_marked
def test_linked_pilot_eigenpair_is_unchanged_on_linked_chain_modes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Q6: the Nx=8 linked Cyclone pilot solves on its 2560 chain unknowns.

    Rows {3, 4, 5} (1536 unknowns) have no coupling to the chains and host Re=0
    eigenvalues next to the shift (plan §5.1 L3). Dropping them must not move
    the certified target.
    """

    import gkx.solvers.linear.krylov as krylov
    from gkx.workflows.linear import _prepare_linear_runtime_context

    runtime, _ = load_runtime_from_toml(
        _ROOT / "examples/01_linear_tokamak/case_full.toml"
    )
    runtime = replace(
        runtime,
        grid=replace(runtime.grid, Nx=8, Ny=16, Nz=16, ntheta=16, nperiod=1, jtwist=1),
        time=replace(runtime.time, damp_ends_rate=0.1),
    )
    context = _prepare_linear_runtime_context(
        runtime,
        ky_target=0.3,
        n_laguerre=4,
        n_hermite=8,
        solver="krylov",
        fit_signal="auto",
        return_state=False,
        initial_state=None,
        status_callback=None,
    )
    cache = build_linear_cache(context.grid, context.geom, context.params, 4, 8)
    seed = jnp.asarray(np.asarray(context.initial_state), dtype=jnp.complex128)
    off_chain = np.ones(seed.shape, dtype=bool)
    off_chain[..., [0, 1, 2, 6, 7], :] = False

    def solve(method: str, **options):
        messages: list[str] = []
        value, vector = dominant_eigenpair(
            seed,
            cache,
            context.params,
            terms=context.terms,
            method=method,
            status_callback=messages.append,
            **options,
        )
        assert np.max(np.abs(np.asarray(vector)[off_chain])) == 0.0
        return complex(np.asarray(value)), " ".join(messages)

    sigma = 0.09302951 - 0.28199404j
    sparse, status = solve("sparse_shift_invert", shift=sigma)
    adaptive, _ = solve("adaptive")
    assert "n=2560 " in status and "(2560 of 4096 unknowns)" in status
    monkeypatch.setattr(krylov, "_linked_covered_mode_mask", lambda _cache: None)
    full_sparse, full_status = solve("sparse_shift_invert", shift=sigma)
    assert "n=4096 " in full_status
    assert abs(sparse - (0.116940 - 0.240590j)) < 1.0e-6
    tol = by_precision(1.0e-12, 1.0e-5)
    for value in (sparse, adaptive):
        assert abs(value - full_sparse) <= tol * abs(full_sparse)


@_adaptive_eigen_marked
@_f32_open("the continuation does not follow the tracked branch to tprim = 14")
def test_biorthogonal_continuation_crosses_real_growth_ordering() -> None:
    """Track a Cyclone ITG mode after it becomes the third-fastest branch."""

    scan = (12.0, 13.0, 13.25, 14.0)
    cfg = CycloneBaseCase(grid=GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=12.0))
    grid = select_ky_grid(build_spectral_grid(cfg.grid), 1)
    geometry = SAlphaGeometry.from_config(cfg.geometry)
    terms = LinearTerms(
        collisions=0.0,
        hypercollisions=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )
    shape = (2, 3, 1, 1, 8)
    phase = jnp.arange(np.prod(shape), dtype=jnp.float64) + 1.0
    broadband = jnp.exp(1j * phase * 0.6180339887498948).reshape(shape)
    right = left = None
    ranks: list[int] = []

    for parameter in scan:
        params = LinearParams(
            tprim=parameter,
            # Pinned, not defaulted: the rank sequence asserted below is a
            # property of this drive pair, and it used to ride on the field's
            # old default. Ordering is [0, 1, 1, 1] at the current default 0.8.
            fprim=2.2,
            nu=0.0,
            nu_hyper=0.0,
            hypercollisions_const=0.0,
            hypercollisions_kz=0.0,
            D_hyper=0.0,
            beta=0.0,
            fapar=0.0,
        )
        cache = build_linear_cache(grid, geometry, params, Nl=2, Nm=3)

        def apply(state: jax.Array) -> jax.Array:
            return linear_rhs_cached(
                state,
                cache,
                params,
                terms=terms,
                use_jit=False,
                use_custom_vjp=False,
            )[0]

        solution = adaptive_propagator_eigenpair(
            broadband if right is None else right,
            cache,
            params,
            terms=terms,
            krylov_dim=24,
            restart_krylov_dim=12,
            candidate_count=4,
            tol=1.0e-8,
            continuation_vector=right,
            continuation_covector=left,
            continuation_overlap_floor=0.9,
            continuation_spectral_gap_floor=0.05,
        )
        assert solution.converged and solution.continuation_passed

        matrix = np.asarray(explicit_complex_operator_matrix(apply, shape))
        dense_values, dense_vectors = np.linalg.eig(matrix)
        dense_vectors /= np.linalg.norm(dense_vectors, axis=0)
        if left is None:
            dense_index = int(np.argmax(dense_values.real))
        else:
            left_flat = np.asarray(left).reshape(-1)
            scores = np.abs(left_flat.conj() @ dense_vectors)
            dense_index = int(np.argmax(scores))
        rank = int(
            np.flatnonzero(np.argsort(dense_values.real)[::-1] == dense_index)[0]
        )
        ranks.append(rank)
        np.testing.assert_allclose(
            solution.eigenvalue,
            dense_values[dense_index],
            rtol=by_precision(1.0e-8, 1.0e-4),
        )

        transpose = jax.linear_transpose(apply, solution.eigenvector)

        @jax.jit
        def adjoint(vector: jax.Array) -> jax.Array:
            return jnp.conj(transpose(jnp.conj(vector))[0])

        left_modes = solvax.propagator_eigenpairs(
            adjoint,
            broadband,
            dt=solution.filter_dt,
            steps=solution.filter_steps,
            krylov_dim=24,
            candidates=4,
            tol=1.0e-8,
        )
        distances = np.where(
            np.asarray(left_modes.converged),
            np.abs(
                np.asarray(left_modes.eigenvalues)
                - np.conj(complex(np.asarray(solution.eigenvalue)))
            ),
            np.inf,
        )
        left = left_modes.eigenvectors[int(np.argmin(distances))]
        right = solution.eigenvector

    assert ranks == [0, 0, 1, 2]


def test_pr3_z_block_couples_kinetic_species_through_the_field() -> None:
    """Two kinetic species share phi at one z, so the block spans species.

    The block folds species into the Laguerre index; the block model then
    reproduces the kinetic-electron operator, field coupling included.
    """

    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=6.0, boundary="linked", y0=20.0)
    )
    geom = SAlphaGeometry.from_config(CycloneBaseCase(grid=GridConfig()).geometry)
    two = lambda a, b: jnp.asarray([a, b])  # noqa: E731
    params = LinearParams(
        charge_sign=two(1.0, -1.0),
        density=two(1.0, 1.0),
        temp=two(1.0, 1.0),
        mass=two(1.0, 0.01),
        tz=two(1.0, -1.0),
        vth=two(1.0, 10.0),
        rho=two(1.0, 0.1),
        fprim=two(0.8, 0.8),
        tprim=two(2.5, 2.5),
        tau_e=0.0,
        nu=0.0,
        nu_hyper=0.0,
    )
    cache = build_linear_cache(grid, geom, params, Nl=3, Nm=4)
    shape = (2, 3, 4, grid.ky.size, grid.kx.size, grid.z.size)
    rng = np.random.default_rng(0)
    v0 = jnp.asarray(rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    term_cfg = linear_terms_to_term_config(
        LinearTerms(collisions=0.0, apar=0.0, bpar=0.0)
    )
    _factors, meta = pr3.build_pr3_factors(v0, cache, params, term_cfg, _PR3_SIGMA)
    assert meta["block_size"] == 2 * 3 * 4
    assert meta["locality_defect"] < _pr3_tol()


def test_banded_route_ignores_moments_a_species_does_not_keep() -> None:
    """Unequal per-species Nm: the banded route sees only the moments each species keeps.

    The slots above a species' Nm are zero rows of the operator (eigenvalue 0). A start
    vector that touched them pulled the stepped state's Rayleigh quotient off the mode
    (0.13 against 0.29 on the full TEM deck), which moved the shift onto the zero modes
    and sent the route to the adaptive fallback. The whole operator of this small case is
    dense-solved for the shift, so that estimate is the exact fastest eigenvalue.
    """
    import dataclasses
    import gkx

    case = load_runtime_from_toml(Path("benchmarks/cases/tem_collisional.toml"))[0]
    case = dataclasses.replace(
        case,
        grid=dataclasses.replace(case.grid, Nz=16, ntheta=8, nperiod=1),
        species=tuple(
            dataclasses.replace(s, Nl=2, Nm=m) for s, m in zip(case.species, (4, 16))
        ),
    )
    notes: list[str] = []
    result = gkx.solve(
        case, ky_target=0.3, Nl=2, Nm=16, solver="krylov", status_callback=notes.append
    )

    def value(key: str) -> complex:
        line = next(n for n in notes if key in n)
        return complex(line.replace("=", ": ").split(": ")[-1])

    exact = value("dense truncation")
    assert not any("failed" in n for n in notes)
    assert abs(value("Rayleigh quotient") - exact) < 0.03 * abs(exact)
    np.testing.assert_allclose(result.gamma, exact.real, rtol=1e-3)
    np.testing.assert_allclose(result.omega, -exact.imag, rtol=1e-3)


def test_banded_fits_reads_a_device_this_process_owns(monkeypatch) -> None:
    class Remote:  # jax.devices()[0] of another process: its statistics raise
        def memory_stats(self):
            raise RuntimeError("MemoryStats is only supported for addressable devices")

    monkeypatch.setattr(ap.jax, "devices", lambda *a: [Remote()])
    assert ap.banded_fits((2, 1, 8, 1, 1, 4)) is True
