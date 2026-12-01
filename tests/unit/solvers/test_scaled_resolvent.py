"""Resolvent, exponential and phi functions of ``diag(s) (x) M`` against dense linear algebra."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss
from scipy.linalg import expm as dense_expm

from gkx.solvers.scaled_resolvent import phi_function, scaled_eigen_resolvent

X64 = bool(jax.config.jax_enable_x64)
TOL = {"c128": 1e-12 if X64 else 1e-5, "c64": 1e-5}


def hermite_ladder(n: int, nu: float = 0.0, sign: int = 1) -> np.ndarray:
    """``-(i sign T + nu D)``: the streaming ladder ``T`` (off-diagonal ``sqrt m``) and a hypercollision ``D``."""
    off = np.sqrt(np.arange(1, n))
    ladder = np.diag(off, 1) + np.diag(off, -1)
    damping = np.diag((np.arange(n) / n) ** 6)
    return -(1j * sign * ladder + nu * damping)


def kron_operator(mat: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The dense ``diag(s) (x) M`` for columns stacked as ``x[:, k]`` flattened column by column."""
    return np.kron(np.diag(s), mat)


def random_columns(n: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, k)) + 1j * rng.standard_normal((n, k))


def flat(x) -> np.ndarray:
    return np.asarray(x).T.reshape(-1)  # column by column


@pytest.mark.parametrize("nu", [0.0, 0.7])
@pytest.mark.parametrize("sign", [1, -1])
def test_solve_expm_and_phi_equal_the_dense_kronecker_operator(nu, sign):
    n, k = 8, 5
    mat = hermite_ladder(n, nu, sign)
    s = np.array([0.0, 0.3, 1.0, 2.5, 7.0])
    x = random_columns(n, k)
    op = scaled_eigen_resolvent(mat)
    dense = kron_operator(mat, s)
    big = np.eye(n * k)
    a = 0.05
    got = flat(op.solve(jnp.asarray(x), a, jnp.asarray(s)))
    ref = np.linalg.solve(big - a * dense, flat(x))
    assert np.linalg.norm(got - ref) <= TOL["c128"] * np.linalg.norm(ref)
    got = flat(op.expm(jnp.asarray(x), a, jnp.asarray(s)))
    ref = dense_expm(a * dense) @ flat(x)
    assert np.linalg.norm(got - ref) <= TOL["c128"] * np.linalg.norm(ref)
    # phi_1(z) = (e^z - 1) / z on the columns with s > 0
    got = flat(op.phi(jnp.asarray(x), a, jnp.asarray(s), 1))
    ref = np.linalg.solve(
        a * dense + 1e-300 * big, (dense_expm(a * dense) - big) @ flat(x)
    )
    live = np.repeat(s > 0, n)
    assert np.linalg.norm((got - ref)[live]) <= (
        1e-9 if X64 else 1e-4
    ) * np.linalg.norm(ref[live])
    assert np.allclose(got[~live], flat(x)[~live])  # s = 0: phi_1(0) = 1


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_state_precision_sets_the_error(dtype):
    if dtype is np.complex128 and not X64:
        pytest.skip("complex128 needs x64")
    n, k = 12, 4
    mat = hermite_ladder(n, 0.5)
    s = np.array([0.5, 1.0, 3.0, 9.0])
    x = random_columns(n, k).astype(dtype)
    op = scaled_eigen_resolvent(mat)
    got = op.solve(jnp.asarray(x), 0.05, jnp.asarray(s))
    assert got.dtype == dtype
    ref = np.linalg.solve(
        np.eye(n * k) - 0.05 * kron_operator(mat, s), flat(x.astype(complex))
    )
    tol = TOL["c64"] if dtype is np.complex64 else TOL["c128"]
    assert np.linalg.norm(flat(got) - ref) <= tol * np.linalg.norm(ref)


def test_hermite_ladder_eigenvalues_are_the_gauss_hermite_nodes():
    n = 12
    off = np.sqrt(np.arange(1, n))
    op = scaled_eigen_resolvent(np.diag(off, 1) + np.diag(off, -1))
    w = np.sort(np.asarray(op.w).real)
    assert np.max(np.abs(w - np.sort(hermegauss(n)[0]))) < (1e-13 if X64 else 1e-5)
    assert (
        op.condition < 1.0 + 1e-8
    )  # (host float64 value)  # real symmetric: orthogonal eigenvectors


def test_a_stack_of_matrices_is_applied_class_by_class():
    n, k = 6, 3
    mats = np.stack(
        [
            hermite_ladder(n, 0.4, 1),
            hermite_ladder(n, 0.4, -1),
            -0.4 * np.diag(np.arange(n) ** 2.0),
        ]
    )
    x = random_columns(n, k)[None].repeat(3, 0) * np.arange(1, 4)[:, None, None]
    s = np.array([[1.0, 2.0, 3.0], [0.5, 0.0, 4.0], [2.0, 2.0, 2.0]])
    op = scaled_eigen_resolvent(mats)
    got = np.asarray(op.solve(jnp.asarray(x), 0.1, jnp.asarray(s)))
    for c in range(3):
        ref = np.linalg.solve(
            np.eye(n * k) - 0.1 * kron_operator(mats[c], s[c]), flat(x[c])
        )
        assert np.linalg.norm(flat(got[c]) - ref) <= TOL["c128"] * np.linalg.norm(ref)


@pytest.mark.parametrize("n", [3, 5])
def test_a_defective_matrix_is_refused_with_its_condition_number(n):
    jordan = np.eye(n) * 0.3 + np.diag(np.ones(n - 1), 1)
    with pytest.raises(
        ValueError, match=r"defective: eigenvector condition number [0-9.e+]+"
    ):
        scaled_eigen_resolvent(jordan)
    scaled_eigen_resolvent(jordan, max_condition=1e300)  # an explicit limit is honoured


def test_one_by_one_and_zero_scalar_are_identity_or_scalar_formulas():
    op = scaled_eigen_resolvent(np.array([[-2.0]]))
    x = jnp.asarray([[1.0 + 1.0j, 2.0]])
    s = jnp.asarray([0.0, 3.0])
    assert np.allclose(op.solve(x, 0.5, s), [[1.0 + 1.0j, 2.0 / (1 + 3.0)]])
    assert np.allclose(op.expm(x, 0.5, s), [[1.0 + 1.0j, 2.0 * np.exp(-3.0)]])


@pytest.mark.parametrize("j", [0, 1, 2, 3])
def test_phi_functions_are_continuous_across_the_series_switch(j):
    zs = [1e-9, 1e-3, 0.5, 0.999999, 1.000001, 3.0, -2.0 + 1.0j, 2.9j]
    got = np.asarray(phi_function(jnp.asarray(zs), j))
    # reference: the power series with 90 terms (exact to round-off for |z| <= 3)
    ref = [sum(v**k / math.factorial(k + j) for k in range(90)) for v in zs]
    assert np.allclose(got, ref, rtol=TOL["c128"] * 10, atol=0)
    big = 30.0j  # recurrence branch: phi_1 = (e^z - 1) / z
    assert (
        abs(phi_function(jnp.asarray(big), 1) - (np.exp(big) - 1) / big) < 1e-12
        or not X64
    )


@pytest.mark.skipif(not X64, reason="central differences need float64")
@pytest.mark.parametrize("method", ["solve", "expm", "phi"])
def test_derivatives_match_central_differences(method):
    n, k = 6, 3
    op = scaled_eigen_resolvent(hermite_ladder(n, 0.5))
    x = jnp.asarray(random_columns(n, k, 3))
    weights = jnp.asarray(random_columns(n, k, 4))

    def loss(p):
        a, s = p[0], p[1:]
        y = {
            "solve": op.solve(x, a, s),
            "expm": op.expm(x, a, s),
            "phi": op.phi(x, a, s, 2),
        }[method]
        return jnp.real(jnp.vdot(weights, y))

    p0 = jnp.asarray([0.07, 0.4, 1.3, 2.2])
    grad = np.asarray(jax.grad(loss)(p0))
    h = 1e-6
    fd = np.array(
        [(loss(p0.at[i].add(h)) - loss(p0.at[i].add(-h))) / (2 * h) for i in range(4)]
    )
    assert np.max(np.abs(grad - fd)) < 1e-8 * max(1.0, np.max(np.abs(fd)))
    jitted = jax.jit(
        lambda a: op.solve(x, a, jnp.ones(k))
    )  # a pytree of arrays: it traces
    assert np.isfinite(np.asarray(jitted(0.1))).all()
