"""Multi-tube objective: smooth reductions over tubes and the batched table."""

from __future__ import annotations

import dataclasses

from gkx.geometry.flux_tube_contract import flux_tube_geometry_from_mapping
from gkx.objectives.core import (
    _default_gradient_linear_params,
    solver_objective_table_from_geometries,
    solver_objective_vector_from_geometry,
    solver_scalar_objective_from_vector,
    stack_flux_tube_geometries,
)

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx.objectives import vmec_transport as tr
from gkx.objectives.vmec_transport import mean_smooth_max

jax.config.update("jax_enable_x64", True)

N = 8


def _table(seed: int, shape=(3, N)):
    return jnp.asarray(np.random.default_rng(seed).uniform(0.5, 1.8, shape))


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("tau", [0.02, 0.1, 1.0])
def test_smooth_max_bounds(seed, tau):
    q = _table(seed)
    s, hard = tr.smooth_max(q, tau), jnp.max(q, -1)
    assert bool(jnp.all(hard <= s)) and bool(jnp.all(s <= hard + tau * np.log(N)))


def test_limits_and_equal_tubes():
    q = _table(0)
    assert jnp.allclose(tr.smooth_max(q, 1e-4), jnp.max(q, -1), atol=1e-3)
    assert jnp.allclose(tr.smooth_max(q, 1e4), 1e4 * np.log(N) + jnp.mean(q, -1))
    same = jnp.full((2, N), 1.3)
    # the smooth maximum of equal tubes carries the offset tau log N
    assert jnp.allclose(tr.smooth_max(same, 0.1), 1.3 + 0.1 * np.log(N))
    for lam in (0.0, 0.3, 1.0):
        f = tr.mean_smooth_max(same, smooth_weight=lam, temperature=0.1)
        assert jnp.allclose(f, 1.3 + lam * 0.1 * np.log(N))
    # smoothed CVaR of equal tubes: q + tau (log 3 + 4 log(4/3)) at level 0.75, analytic
    offset = 0.05 * (np.log(3.0) + 4.0 * np.log(4.0 / 3.0))
    assert jnp.allclose(tr.cvar(same, level=0.75, temperature=0.05), 1.3 + offset)


def test_permutation_invariance_and_weighted_mean():
    q, w, v = _table(1)[0], _table(2)[0], _table(3)[0]
    perm = np.random.default_rng(4).permutation(N)
    kw = dict(smooth_weight=0.3, temperature=0.1)
    a = tr.mean_smooth_max(q, weights=w, volumes=v, **kw)
    b = tr.mean_smooth_max(q[perm], weights=w[perm], volumes=v[perm], **kw)
    assert jnp.allclose(a, b, rtol=1e-14)
    c = tr.cvar(q, level=0.75, temperature=0.05, weights=w, volumes=v)
    d = tr.cvar(q[perm], level=0.75, temperature=0.05, weights=w[perm], volumes=v[perm])
    assert jnp.allclose(c, d, rtol=1e-12)
    # weights times volumes, normalized; equal volumes reduce to the plain mean
    assert jnp.allclose(
        tr.volume_weighted_mean(q, w, v), jnp.sum(q * w * v) / jnp.sum(w * v)
    )
    assert jnp.allclose(tr.volume_weighted_mean(q, None, jnp.ones(N)), jnp.mean(q))


@pytest.mark.parametrize("target", [1.5, 3.0, 6.0])
def test_solved_temperature_gives_effective_number(target):
    q = _table(5)[0]
    tau = tr.solve_temperature(q, target)
    assert abs(float(tr.effective_tubes(q, tau)) - target) < 1e-8


def test_solve_temperature_refuses_bad_input():
    with pytest.raises(ValueError):
        tr.solve_temperature(jnp.ones(N), 3.0)
    with pytest.raises(ValueError):
        tr.solve_temperature(_table(0)[0], float(N))
    with pytest.raises(ValueError):
        tr.solve_temperature(_table(0)[0], 1.0)


def test_cvar_limit_is_mean_of_worst_quarter():
    q = jnp.asarray([0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6])
    exact = float(jnp.mean(jnp.sort(q)[-2:]))
    assert abs(float(tr.cvar(q, level=0.75, temperature=1e-4)) - exact) < 1e-3
    assert float(tr.cvar(q, level=0.75, temperature=0.05)) >= exact  # smoothing adds


@pytest.mark.parametrize(
    "fn",
    [
        lambda q: tr.mean_smooth_max(
            q, smooth_weight=0.3, temperature=0.1, weights=jnp.arange(1.0, N + 1)
        ),
        lambda q: tr.cvar(q, level=0.75, temperature=0.05),
        lambda q: tr.smooth_max(q, 0.1),
    ],
)
def test_gradient_matches_central_differences(fn):
    q = _table(6)
    grad = jax.grad(lambda x: jnp.sum(fn(x)))(q)
    h, fd = 1e-6, np.zeros(q.shape)
    for idx in np.ndindex(*q.shape):
        e = jnp.zeros(q.shape).at[idx].set(h)
        fd[idx] = float(jnp.sum(fn(q + e)) - jnp.sum(fn(q - e))) / (2 * h)
    assert np.max(np.abs(np.asarray(grad) - fd)) < 1e-8
    fwd = jax.jvp(lambda x: jnp.sum(fn(x)), (q,), (jnp.ones_like(q),))[1]
    assert abs(float(fwd) - float(jnp.sum(grad))) < 1e-10


def test_hidden_bad_tube_raises_worst_case_reductions():
    """Lowering seven tubes by 10% and raising one by 50% lowers only the mean."""

    before = jnp.ones(N)
    after = jnp.asarray([0.9] * 7 + [1.5])
    tau = tr.solve_temperature(jnp.linspace(0.7, 1.3, N), 3.0)
    assert tr.volume_weighted_mean(after) < tr.volume_weighted_mean(before)
    assert tr.smooth_max(after, tau) > tr.smooth_max(before, tau)
    assert tr.cvar(after, level=0.75, temperature=0.05) > tr.cvar(
        before, level=0.75, temperature=0.05
    )


def test_normalization_and_surface_sum():
    q = _table(7)
    seed_mean = jnp.mean(q, -1)
    kw = dict(smooth_weight=0.0, temperature=0.1)
    assert jnp.allclose(tr.mean_smooth_max(q, normalization=seed_mean, **kw), 1.0)
    assert jnp.allclose(
        tr.surface_sum(jnp.asarray([1.0, 2.0, 3.0]), [2.0, 2.0, 2.0]), 2.0
    )


NT = 16
KY = (1, 2)
SOLVER = dict(n_laguerre=2, n_hermite=3, nx=1, ny=8, ly=12.0)
OBJECTIVE_TUBES = np.array([[1.4, 0.8, 0.18], [1.7, 0.9, 0.20], [2.0, 1.0, 0.22]])
HELD_OUT_TUBES = np.array([[1.55, 0.85, 0.19], [1.85, 0.95, 0.21]])
# a strong drive: every (tube, k_y) is unstable, so the dominant branch is isolated
PARAMS = dataclasses.replace(
    _default_gradient_linear_params(), tprim=8.0, kpar_scale=0.6
)
BUILDS: list[int] = []


def tube(params):
    """Analytic s-alpha tube from traced (q, s_hat, epsilon)."""

    BUILDS.append(1)
    q, shat, eps = params
    th = jnp.linspace(-jnp.pi, jnp.pi, NT, endpoint=False)
    shear = shat * th
    base = jnp.cos(th) + shear * jnp.sin(th)
    one = jnp.ones_like(th)
    mapping = dict(
        theta=th,
        gradpar=one / q,
        bmag=1 / (1 + eps * jnp.cos(th)),
        bgrad=eps * jnp.sin(th) / (q * (1 + eps * jnp.cos(th))),
        gds2=1 + shear**2,
        gds21=-shat * shear,
        gds22=shat**2 * one,
        cvdrift=base,
        gbdrift=base,
        cvdrift0=-shat * jnp.sin(th),
        gbdrift0=-shat * jnp.sin(th),
        q=q,
        s_hat=shat,
        epsilon=eps,
        nfp=1,
    )
    return flux_tube_geometry_from_mapping(
        mapping, source_model="test", validate_finite=False
    )


def table(tubes, ky=KY):
    geoms = stack_flux_tube_geometries([tube(p) for p in jnp.asarray(tubes)])
    return solver_objective_table_from_geometries(
        geoms, jnp.asarray(ky), params_linear=PARAMS, **SOLVER
    )


def loop_table(tubes, ky=KY):
    """The loop of main: one tube and one k_y per call."""

    rows = []
    for p in jnp.asarray(tubes):
        one = jax.jit(
            lambda p, k: solver_objective_vector_from_geometry(
                tube(p), selected_ky_index=k, params_linear=PARAMS, **SOLVER
            ),
            static_argnums=1,
        )
        rows.append([one(p, k) for k in ky])
    return jnp.asarray(rows)


def flux_per_tube(tubes, ky=KY):
    """Sum over k_y of the quasilinear flux of each tube."""

    t = table(tubes, ky)
    flux = jax.vmap(
        jax.vmap(lambda v: solver_scalar_objective_from_vector(v, "quasilinear_flux"))
    )(t)
    return jnp.sum(flux, axis=-1)


def objective(tubes):
    q = flux_per_tube(tubes)
    return mean_smooth_max(q, smooth_weight=0.3, temperature=0.2)


def test_batched_table_equals_python_loop_to_round_off():
    tubes = OBJECTIVE_TUBES[:2]
    batched = jax.jit(table)(tubes)
    assert batched.shape == (2, 2, 6)
    reference = loop_table(tubes)
    # absolute: some entries (the particle-flux weight) are zero to round-off
    assert float(jnp.max(jnp.abs(batched - reference))) < 1e-11


def test_one_compilation_for_the_whole_table_and_traced_ky():
    BUILDS.clear()
    f = jax.jit(table)
    f(OBJECTIVE_TUBES)
    f(OBJECTIVE_TUBES * 1.01)
    assert (
        len(BUILDS) == 3
    )  # one trace builds each tube once; a second call retraces nothing
    # a k_y index that is a traced value is accepted (static lists are the default use)
    g = jax.jit(
        lambda k: solver_objective_table_from_geometries(
            stack_flux_tube_geometries([tube(p) for p in jnp.asarray(OBJECTIVE_TUBES)]),
            k,
            **SOLVER,
        )
    )
    assert g(jnp.asarray([1])).shape == (3, 1, 6)


def test_tube_order_permutes_rows():
    perm = np.array([2, 0, 1])
    a = jax.jit(table)(OBJECTIVE_TUBES)
    b = jax.jit(table)(OBJECTIVE_TUBES[perm])
    assert float(jnp.max(jnp.abs(a[perm] - b))) < 1e-12


@pytest.mark.parametrize(
    "tubes", [OBJECTIVE_TUBES, HELD_OUT_TUBES], ids=["objective", "held_out"]
)
def test_table_gradient_matches_central_differences(tubes):
    tubes = jnp.asarray(tubes)
    grad_rev = jax.jit(jax.grad(objective))(tubes)
    if tubes.shape[0] == 3:  # forward mode on the objective set only (compile time)
        grad_fwd = jax.jit(jax.jacfwd(objective))(tubes)
        assert float(jnp.max(jnp.abs(grad_rev - grad_fwd))) < 1e-10
    f = jax.jit(objective)
    h, fd = 1e-5, np.zeros(tubes.shape)
    for idx in np.ndindex(*tubes.shape):
        e = jnp.zeros(tubes.shape).at[idx].set(h)
        fd[idx] = (float(f(tubes + e)) - float(f(tubes - e))) / (2 * h)
    err = np.max(np.abs(np.asarray(grad_rev) - fd)) / np.max(np.abs(fd))
    assert err < 1e-6
