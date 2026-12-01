"""Linear gate of an implicit kinetic-electron step.

An implicit route for kinetic electrons earns its step only if the eigenvalues of its one-step linear map
agree with the eigenvalues of the operator at steps far past the explicit limit. This file is that gate,
written once so every route is held to it. For a step ``dt`` the one-step map ``M(dt)`` of a route has
eigenvalues ``mu``; ``log(mu) / dt`` must reproduce the leading (growing) eigenvalue of the linear
operator, and no eigenvalue of the map may grow faster than the operator's own leading mode.

The operator is the small linked kinetic-electron box of the Cyclone case with ``m_i / m_e = 3670`` and
``beta = 1e-3`` and the end-damping rate of the production deck; the gate acts on one ``(k_y, k_x)`` mode of it
(one twist-and-shift chain of one link, a few hundred unknowns), whose dense matrix is diagonalized directly.
A route is a function ``(box, dt) -> step`` with ``step`` a linear map of the state; add one to ``ROUTES``.
The explicit step ``dt0`` of the box is the largest step for which classical RK4 on the full operator is
stable, measured here; the gate asks every route for 1, 2.5, 5 and 10 times it.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx import runtime as rt
from gkx.core_grid import build_spectral_grid
from gkx.geometry.core import apply_geometry_grid_defaults
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.linked import linked_cover_mask_from_cache
from gkx.solvers.nonlinear.diagnostics import stiff_linear_split
from gkx.solvers.nonlinear.imex import _chains as imex_chains
from gkx.solvers.nonlinear.imex import build_chain_implicit_linear
from gkx.terms.assembly import assemble_rhs_cached, compute_fields_cached
from gkx.workflows.runtime.toml import load
from support.helpers import uniform_moments
from support.paths import REPO_ROOT

NL, NM = 2, 6
KY_ROW = 1  # k_y = 0.3 of the box
MULTIPLES = (1.0, 2.5, 5.0, 10.0)
LEAD_RTOL = 1.0e-2  # of |lambda_lead|: the step error at the largest multiple
# a mode of the map may not grow faster than the leading mode of the operator by more than this
GROWTH_SLACK = 1.0e-3


@dataclass(frozen=True)
class Box:
    """The small kinetic-electron box: its linear operator and what the gate compares against."""

    cache: object
    params: object
    terms: object
    shape: tuple[int, ...]
    cfg: object
    mode: np.ndarray  # (ky, kx) booleans of the one mode of the gate
    idx: np.ndarray  # flat indices of that mode in the state
    eigenvalues: np.ndarray

    def linear(self, G):
        return assemble_rhs_cached(G, self.cache, self.params, terms=self.terms)[0]

    @property
    def lead(self) -> complex:
        return self.eigenvalues[self.eigenvalues.real.argmax()]


def dense(op: Callable, b: Box) -> np.ndarray:
    """Matrix of a linear map of the state restricted to the box's mode, one unit vector per column."""
    n = int(np.prod(b.shape))
    eye = jnp.zeros((b.idx.size, n), jnp.complex128)
    eye = eye.at[np.arange(b.idx.size), b.idx].set(1.0).reshape((b.idx.size, *b.shape))
    return np.asarray(jax.lax.map(op, eye)).reshape(b.idx.size, -1)[:, b.idx].T


@lru_cache(maxsize=1)
def box() -> Box:
    cfg = uniform_moments(load(REPO_ROOT / "examples/05_kinetic_electrons/case.toml"))
    ion, electron = cfg.species
    cfg = replace(
        cfg,
        grid=replace(
            cfg.grid,
            Nx=10,
            Ny=4,
            Nz=16,
            ntheta=16,
            nperiod=1,
            ky_layout="half",
            y0=10.0 / 3.0,  # k_y = 0.3
        ),
        species=(
            replace(ion, nu=1.65e-4),
            replace(electron, mass=2.7248e-4, nu=1.0e-2),
        ),
        physics=replace(cfg.physics, beta=1.0e-3),
        time=replace(cfg.time, damp_ends_rate=83.0),
    )
    geom = rt.build_runtime_geometry(cfg)
    grid = build_spectral_grid(apply_geometry_grid_defaults(geom, cfg.grid))
    params = rt.build_runtime_linear_params(cfg, Nm=NM, geom=geom)
    cache = build_linear_cache(grid, geom, params, NL, NM)
    shape = (2, NL, NM, grid.ky.size, grid.kx.size, grid.z.size)
    terms = rt.build_runtime_term_config(cfg)
    cover = np.asarray(linked_cover_mask_from_cache(cache)).reshape(shape[3:5])
    rows = np.zeros(shape[3:5], bool)
    rows[KY_ROW] = cover[KY_ROW]  # the dealiased modes at k_y = 0.3

    def lin(G):
        return assemble_rhs_cached(G, cache, params, terms=terms)[0]

    links = [c for c in imex_chains(lin, shape, rows, jnp.complex128) if len(c) == 1]
    mode = np.zeros(shape[3:5], bool)
    mode[links[0][0]] = True  # one mode with no link to another kx: kx = 0
    sel = np.zeros(shape, bool)
    sel[:, :, :, mode] = True
    idx = np.flatnonzero(sel.reshape(-1))
    probe = Box(cache, params, terms, shape, cfg, mode, idx, np.empty(0))
    ev = np.linalg.eigvals(dense(lin, probe))
    return replace(probe, eigenvalues=ev)


def rk4_stable_step(ev: np.ndarray) -> float:
    """Largest dt with ``|R4(dt lambda)| <= max(1, |exp(dt lambda)|)`` for every eigenvalue."""

    def ok(dt: float) -> bool:
        z = dt * ev
        r4 = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
        return bool(
            np.all(np.abs(r4) <= np.maximum(1.0, np.abs(np.exp(z))) * (1 + 1e-9))
        )

    lo, hi = 0.0, 3.0 / np.abs(ev).max()
    for dt in np.linspace(0.0, hi, 3001)[1:]:
        if not ok(dt):
            hi = dt
            break
        lo = dt
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


def rk4_route(b: Box, dt: float) -> Callable:
    def step(G):
        k1 = b.linear(G)
        k2 = b.linear(G + 0.5 * dt * k1)
        k3 = b.linear(G + 0.5 * dt * k2)
        k4 = b.linear(G + dt * k3)
        return G + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

    return step


def imex_ark3_route(b: Box, dt: float) -> Callable:
    """``imex-ark3`` on the per-chain factor of the package: streaming, mirror and the fields implicit."""
    split, fields, mirror, _coll = stiff_linear_split(
        b.cache, b.params, b.terms, compute_fields_cached
    )
    op = build_chain_implicit_linear(
        split,
        fields,
        b.shape,
        float(dt),
        modes=b.mode,
        scheme="imex-ark3",
        dtype=jnp.complex128,
        mirror_rhs=mirror,
    )
    return lambda G: op.ars_step(G, b.linear(G), b.linear, lambda x: x)


ROUTES: dict[str, Callable[[Box, float], Callable]] = {
    "rk4": rk4_route,
    "imex-ark3": imex_ark3_route,
}


def gate(route: str, multiple: float) -> tuple[float, float]:
    """``(error of the leading eigenvalue relative to |lead|, growth beyond the leading mode)``."""
    b = box()
    dt = multiple * rk4_stable_step(b.eigenvalues)
    mu = np.linalg.eigvals(dense(ROUTES[route](b, dt), b))
    lam = np.log(np.where(np.abs(mu) > 0, mu, 1e-300) + 0j) / dt
    err = np.abs(lam - b.lead).min() / abs(b.lead)
    return float(err), float(lam.real.max() - b.lead.real)


def test_the_box_is_stiff_where_kinetic_electrons_are():
    b = box()
    assert b.lead.real > 0.0  # a growing mode to resolve
    rho = np.abs(b.eigenvalues).max()
    assert (
        rho > 1.0e3 * b.lead.real
    )  # stiff: electron streaming and the absorber, not the growth rate
    assert rk4_stable_step(b.eigenvalues) * b.lead.real < 0.02


@pytest.mark.skipif(
    not jax.config.jax_enable_x64,
    reason="the stable step is read off float64 eigenvalues; in float32 the operator's rounding moves it",
)
def test_the_gate_rejects_an_explicit_step_past_its_limit():
    """RK4 at 2.5 times its own stable step grows a mode: the gate is not vacuous."""
    _err, growth = gate("rk4", 2.5)
    assert growth > GROWTH_SLACK


def test_the_gate_accepts_rk4_below_its_limit():
    err, growth = gate("rk4", 0.9)
    assert err < LEAD_RTOL and growth < GROWTH_SLACK


@pytest.mark.parametrize("multiple", MULTIPLES)
def test_imex_ark3_holds_the_linear_gate(multiple):
    err, growth = gate("imex-ark3", multiple)
    assert err < LEAD_RTOL, (
        f"leading eigenvalue off by {err:.2e} at {multiple} x the explicit step"
    )
    assert growth < GROWTH_SLACK, (
        f"a mode grows {growth:.2e} faster than the leading one"
    )


@pytest.mark.skip(
    reason="the streaming-resolvent solve has not landed; register it in ROUTES and drop this skip"
)
@pytest.mark.parametrize("multiple", MULTIPLES)
def test_streaming_resolvent_route_holds_the_linear_gate(multiple):
    err, growth = gate("streaming-resolvent", multiple)
    assert err < LEAD_RTOL and growth < GROWTH_SLACK
