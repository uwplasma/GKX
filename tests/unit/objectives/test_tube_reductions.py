"""Smooth reductions over tubes: bounds, limits, symmetry, derivatives."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx.objectives import vmec_transport as tr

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
