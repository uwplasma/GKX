"""Order and stability edge of the nonlinear-route steppers on the production linear operator.

The linear right-hand side ``linear_rhs_cached`` is assembled as a dense matrix ``A`` for the
Cyclone deck of ``examples/03_nonlinear_tokamak`` (linked boundary, end damping, hyperdiffusion and
kz hypercollisions on, as the deck sets them) at ``ky = 0.3``. The radial box is cut to
``jtwist = 1`` and ``Nx = 6`` so that the three kept ``kx`` modes form one linked chain of three
links; ``kperp`` is therefore larger than in a production box. Each stepper of
``advance_explicit_nonlinear_state`` is applied to the unit columns of the chain, with the
nonlinear term absent, which gives its one-step matrix ``M(h)``. The propagator ``M(h)^(T/h)`` is
compared with ``expm(A T)`` and the stability edge is the largest ``h`` with a bounded spectrum.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.linalg as sla
import scipy.sparse.linalg as spla

import gkx
import gkx.solvers.nonlinear.explicit as explicit
from gkx.geometry import apply_geometry_grid_defaults
from gkx.core_grid import build_spectral_grid
from gkx.core_ky_layout import kept_block, pad_kept_block
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.cache_model import compact_cache
from gkx.operators.linear.linked import linked_cover_mask_from_cache
from gkx.operators.linear.params import linear_terms_to_term_config
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.nonlinear.explicit import (
    advance_explicit_nonlinear_state,
    advance_rk4_pi_state,
)
from gkx.solvers.nonlinear.lawson import attach_drift_factor
from gkx.workflows.linear import _prepare_linear_runtime_context

X64 = bool(jax.config.jax_enable_x64)
CDTYPE = jnp.complex128 if X64 else jnp.complex64
T_END = 2.0
GROWTH_MARGIN = (
    1.05  # a step is "stable" when no mode of M grows faster than 1.05 * gamma
)
SIZES = {
    "pr": (2, 4, 16),
    "slow": (4, 8, 24),
}  # (Nl, Nm, Nz); the second is marked slow
# Formal order and stability polynomial (coefficients of z^k) of each explicit stepper. sspx3 is
# the three-stage SSP scheme; its one-step map is the third-order Taylor polynomial like Heun's.
POLY = {
    "rk2": (2, (1, 1, 1 / 2)),
    "rk3": (3, (1, 1, 1 / 2, 1 / 6)),
    "sspx3": (3, (1, 1, 1 / 2, 1 / 6)),
    "rk4": (4, (1, 1, 1 / 2, 1 / 6, 1 / 24)),
}
# Lawson (integrating-factor) steppers: the curvature and grad-B drift is in the factor and is
# advanced exactly; streaming, mirror, end damping and the hypers stay in the explicit remainder.
LAWSON = {"lawson-rk3": (3, "rk3"), "lawson-rk4": (4, "rk4")}
ORDERED = {
    **{m: o for m, (o, _) in POLY.items()},
    **{m: o for m, (o, _) in LAWSON.items()},
}


def build_operator(nl, nm, nz, *, ky=0.3, nx=6, ny=4, jtwist=1, terms=None):
    """The dense linear operator on the kept subspace of the linked chains."""
    case = gkx.load("examples/03_nonlinear_tokamak/case.toml")
    grid = replace(
        case.grid, Nx=nx, Ny=ny, y0=1 / 0.3, jtwist=jtwist, Nz=nz, ntheta=nz // 2
    )
    case = case.replace(grid=grid)
    ctx = _prepare_linear_runtime_context(
        case, ky_target=ky, n_laguerre=nl, n_hermite=nm, solver="time",
        fit_signal="auto", return_state=False, initial_state=None,
        status_callback=lambda *a, **k: None,
    )  # fmt: skip
    cache = build_linear_cache(ctx.grid, ctx.geom, ctx.params, nl, nm)
    lterms = ctx.terms if terms is None else replace(ctx.terms, **terms)
    shape = tuple(ctx.initial_state.shape)
    cover = linked_cover_mask_from_cache(cache)
    kept = np.ones(shape, bool) if cover is None else np.broadcast_to(
        np.asarray(cover)[None, None, None, :, :, None], shape
    )  # fmt: skip
    kidx = np.flatnonzero(kept.reshape(-1))
    op = SimpleNamespace(
        shape=shape, kidx=kidx, n=int(np.prod(shape)), ctx=ctx, cache=cache, terms=lterms,
        cover=cover,
    )  # fmt: skip
    op.rhs = lambda G: linear_rhs_cached(G, cache, ctx.params, terms=lterms)
    prepared = SimpleNamespace(
        G0=jnp.zeros(shape, CDTYPE), cache=cache, real_dtype=CDTYPE(0).real.dtype
    )
    op.rhs_drift = attach_drift_factor(
        op.rhs, prepared, ctx.params, linear_terms_to_term_config(lterms)
    )
    eye = np.zeros((len(kidx), op.n), dtype=complex)
    eye[np.arange(len(kidx)), kidx] = 1.0
    op.unit = jnp.asarray(eye, dtype=CDTYPE)
    op.jit = {}
    full = columns(lambda e: op.rhs(e.reshape(shape))[0].reshape(-1), op.unit)
    op.leak = float(np.abs(full[np.setdiff1d(np.arange(op.n), kidx), :]).max())
    op.A = full[kidx, :]
    op.lam = np.linalg.eigvals(op.A)
    op.rho = float(np.abs(op.lam).max())
    op.gamma = float(op.lam.real.max())
    return op


def columns(fn, unit, chunk=384):
    """``fn`` applied to every row of ``unit``, in chunks; returns an ``(n_out, n_in)`` matrix."""
    batched = jax.jit(jax.vmap(fn))
    out = [
        np.asarray(batched(unit[i : i + chunk])) for i in range(0, unit.shape[0], chunk)
    ]
    return np.concatenate(out, axis=0).T.astype(complex)


def step_matrix(op, method, h):
    """One-step matrix of ``method`` on the kept subspace (compiled once per method)."""
    if method not in op.jit:
        f = op.rhs_drift if method.startswith("lawson") else op.rhs

        def one(e, hh):
            G = e.reshape(op.shape)
            if method == "rk4-pi":
                return advance_rk4_pi_state(
                    G, f(G)[0], hh, rhs_fn=f, project_state=lambda x: x,
                    state_dtype=CDTYPE,
                )[0].reshape(-1)  # fmt: skip
            return advance_explicit_nonlinear_state(
                G, f(G)[0], hh, method=method, rhs_fn=f, project_state=lambda x: x,
                state_dtype=CDTYPE,
            ).reshape(-1)  # fmt: skip

        op.jit[method] = jax.jit(jax.vmap(one, in_axes=(0, None)))
    h = jnp.asarray(h, dtype=CDTYPE(0).real.dtype)
    chunks = [
        op.jit[method](op.unit[i : i + 384], h) for i in range(0, op.unit.shape[0], 384)
    ]
    return (
        np.concatenate([np.asarray(c) for c in chunks], axis=0)
        .T[op.kidx, :]
        .astype(complex)
    )


def radius(M):
    """Spectral radius (dense; Arnoldi did not converge on the 3456-dimensional matrix)."""
    return float(np.abs(np.linalg.eigvals(M)).max())


def poly_radius(coef, z):
    return float(np.abs(sum(c * z**k for k, c in enumerate(coef))).max())


def bisect_edge(stable, guess, tol=1.002):
    """Largest ``h`` with ``stable(h)``, bracketed around ``guess`` and bisected to ``tol``."""
    lo, hi = 0.5 * guess, 2.0 * guess
    assert stable(lo) and not stable(hi), "edge is not inside [guess/2, 2 guess]"
    while hi / lo > tol:
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if stable(mid) else (lo, mid)
    return lo


def edge_prediction(op, method):
    """Edge from the stability polynomial on a spectrum; Lawson uses eig(A - L_d), see notes."""
    thr = lambda h: np.exp(GROWTH_MARGIN * op.gamma * h) + 1e-12  # noqa: E731
    if method in POLY:
        lam, coef = op.lam, POLY[method][1]
    else:
        lam, coef = op.lam_remainder, POLY[LAWSON[method][1]][1]
    guess = {2: 1.1, 3: 2.2, 4: 2.9}[ORDERED[method]] / np.abs(lam).max()
    return bisect_edge(lambda h: poly_radius(coef, h * lam) <= thr(h), guess)


def drift_matrix(op):
    """Dense ``L_d`` from the drift factor of the Lawson steppers (diagonal in the eigenbasis)."""
    fac = op.rhs_drift.drift_factor
    cols = columns(
        lambda e: fac.inverse(-1j * (fac.wc + fac.wb) * fac.forward(e.reshape(op.shape))).reshape(-1),
        op.unit,
    )  # fmt: skip
    return cols[op.kidx, :]


def measured_edge(op, method, guess):
    thr = lambda h: np.exp(GROWTH_MARGIN * op.gamma * h) + 1e-12  # noqa: E731
    return bisect_edge(
        lambda h: radius(step_matrix(op, method, h)) <= thr(h),
        guess,
        tol=1.002 if op.n < 2000 else 1.01,
    )


def exact_propagation(op, n_vectors=4):
    """``expm(A T) V`` for a fixed block ``V`` of random vectors on the kept modes."""
    rng = np.random.default_rng(1)
    op.V = rng.normal(size=(op.A.shape[0], n_vectors)) + 1j * rng.normal(
        size=(op.A.shape[0], n_vectors)
    )
    return spla.expm_multiply(op.A, op.V, start=0.0, stop=T_END, num=2, endpoint=True)[
        -1
    ]


def propagator_error(op, method, steps, exact):
    h = T_END / steps
    M = step_matrix(op, method, h)
    Y = op.V
    for _ in range(steps):
        Y = M @ Y
    return float(np.linalg.norm(Y - exact) / np.linalg.norm(exact))


_OPS: dict = {}


def get_op(tier):
    """The operator of a tier with its spectra and exact propagation, built once per process."""
    if tier not in _OPS:
        op = build_operator(*SIZES[tier])
        op.lam_remainder = np.linalg.eigvals(op.A - drift_matrix(op))
        op.exact = exact_propagation(op)
        op.edges = {}
        _OPS[tier] = op
    return _OPS[tier]


@pytest.fixture(scope="module")
def op():
    return get_op("pr")


# Every stepper at the small size; the larger size for one stepper of each kind. All are marked slow:
# on a hosted runner the small-size cases took 62 to 255 s each (dense eigenvalues of a 576 x 576 matrix).
CASES = [
    pytest.param("pr", m, id=f"pr-{m}", marks=pytest.mark.slow) for m in ORDERED
] + [
    pytest.param("slow", m, id=f"slow-{m}", marks=pytest.mark.slow)
    for m in ("rk2", "rk4", "lawson-rk4")
]


def edge_of(op, method):
    if method not in op.edges:
        pred = edge_prediction(op, method)
        op.edges[method] = (measured_edge(op, method, pred), pred)
    return op.edges[method]


def error_table(op, method, floor):
    """Four step sizes: 0.3 of the measured edge, then halved; points below ``floor`` dropped."""
    top, _ = edge_of(op, method)
    top = min(0.3 * top, 0.9 / op.rho)
    n0 = int(np.ceil(T_END / top))
    rows = []
    for k in range(4):
        steps = n0 * 2**k
        rows.append((T_END / steps, propagator_error(op, method, steps, op.exact)))
    return [r for r in rows if r[1] > floor]


def test_production_operator_has_the_production_terms(op):
    t = op.terms
    assert (t.streaming, t.mirror, t.curvature, t.gradb) == (1.0, 1.0, 1.0, 1.0)
    assert (t.hypercollisions, t.hyperdiffusion, t.end_damping) == (1.0, 1.0, 1.0)
    # the chain: ky = 0.3 only, three links on the kept kx modes, nothing leaks off the cover
    assert float(op.ctx.grid.ky[0]) == pytest.approx(0.3, abs=1e-6)
    assert op.cache.linked_indices[0].shape == (1, 3)
    assert op.leak == 0.0
    assert op.gamma > 0.0  # the ITG mode is there: the operator is the physical one
    # end damping and hyperdiffusion are in A: switching them off changes it
    for off in ({"end_damping": 0.0}, {"hyperdiffusion": 0.0}):
        shape = op.shape
        B = columns(
            lambda e: linear_rhs_cached(e.reshape(shape), op.cache, op.ctx.params,
                                        terms=replace(op.terms, **off))[0].reshape(-1),
            op.unit,
        )[op.kidx, :]  # fmt: skip
        assert np.linalg.norm(B - op.A) > 1e-3 * np.linalg.norm(op.A)


@pytest.mark.parametrize(("tier", "method"), CASES)
def test_order_of_the_propagator(tier, method):
    op = get_op(tier)
    floor = 1e-12 if X64 else 3e-4  # float32: keep errors 1e3 above its rounding floor
    rows = error_table(op, method, floor)
    if len(rows) < 3:
        pytest.skip(f"fewer than three step sizes above the float32 floor ({floor:g})")
    h, err = np.array(rows).T
    print(f"\n{method} {op.shape}: h={h}, err={err}")
    assert np.all(np.diff(err) < 0)
    assert np.polyfit(np.log(h), np.log(err), 1)[0] == pytest.approx(
        ORDERED[method], abs=0.3
    )


@pytest.mark.parametrize(("tier", "method"), CASES)
def test_stability_edge(tier, method):
    op = get_op(tier)
    measured, predicted = edge_of(op, method)
    print(
        f"\n{method}: edge measured {measured:.5g} predicted {predicted:.5g} h*rho {measured * op.rho:.3f}"
    )
    if method in POLY:
        assert measured == pytest.approx(predicted, rel=0.05)
    else:
        # Lawson: M is not a polynomial in A, so eig(A - L_d) is only a guide. What is asserted:
        # the edge is above that of the plain scheme of the same tableau.
        assert measured > edge_of(op, LAWSON[method][1])[0]
    # above the edge the step is detected unstable, and the growth is real
    M = step_matrix(op, method, 1.5 * measured)
    assert radius(M) > 1.0 + 1e-3
    v = np.ones(M.shape[0], complex) / np.sqrt(M.shape[0])
    log_growth = 0.0
    for _ in range(200):  # renormalised power iteration: the log growth over 200 steps
        v = M @ v
        log_growth += np.log(np.linalg.norm(v))
        v /= np.linalg.norm(v)
    assert log_growth > 200 * 1e-3


def slope(h, err):
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def quick_orders(op, methods, top_rho=0.5):
    """Order of each method on four steps, from ``h rho = top_rho`` down (inside every edge)."""
    exact = exact_propagation(op)
    n0 = int(np.ceil(T_END * op.rho / top_rho))
    out = {}
    for m in methods:
        h = np.array([T_END / (n0 * 2**k) for k in range(4)])
        err = np.array([propagator_error(op, m, n0 * 2**k, exact) for k in range(4)])
        out[m] = (h, err)
    return out


def test_rk4_pi_embedded_pair_and_accepted_step(op, monkeypatch):
    """Accepted ``rk4-pi`` steps are RK4 steps; the embedded estimate scales as h^3 (order 2)."""
    h0 = 0.3 / op.rho
    f = op.rhs_drift

    def pi(method):
        def call(G, h):
            return advance_rk4_pi_state(
                G, f(G)[0], h, rhs_fn=f, project_state=lambda x: x, state_dtype=CDTYPE,
                method=method,
            )  # fmt: skip

        return jax.jit(call)

    rng = np.random.default_rng(3)
    coef = rng.normal(size=op.unit.shape[0]) + 1j * rng.normal(size=op.unit.shape[0])
    G = jnp.asarray(np.asarray(op.unit).T @ coef, dtype=CDTYPE).reshape(
        op.shape
    )  # kept modes
    for method, base in (("rk4-pi", "rk4"), ("lawson-rk4-pi", "lawson-rk4")):
        _, used, _ = pi(method)(G, jnp.asarray(h0))
        assert float(used) == pytest.approx(h0)  # accepted, not rejected
        M, R = step_matrix(op, method, h0), step_matrix(op, base, h0)
        assert np.linalg.norm(M - R) <= (1e-10 if X64 else 1e-4) * np.linalg.norm(R)
    # the controller's normalised error en = dt_next / dt when the factor is not clipped
    monkeypatch.setattr(explicit, "step_factor", lambda ctrl, err, prev, order: err)
    hs = h0 / 2 ** np.arange(4)
    for method in ("rk4-pi", "lawson-rk4-pi"):
        call = pi(method)
        en = np.array([float(call(G, jnp.asarray(h))[2]) / h for h in hs])
        print(f"\n{method}: h={hs} en={en} slope={slope(hs, en):.3f}")
        assert slope(hs, en) == pytest.approx(3.0, abs=0.3)


def test_lawson_factor_holds_the_local_drift_only_and_is_exact_on_it():
    """What stays explicit in ``lawson-*``, and exactness when the operator is the factor itself."""
    drift = dict(streaming=0.0, mirror=0.0, diamagnetic=0.0, hypercollisions=0.0,
                 hyperdiffusion=0.0, end_damping=0.0)  # fmt: skip
    only = build_operator(2, 4, 16, terms=drift)
    Ld = drift_matrix(only)
    rest = only.A - Ld
    # the curvature and grad-B terms also act on the field: that part (rows m = 0 and 2) is not
    # in the factor and is advanced explicitly
    m_of = np.unravel_index(only.kidx, only.shape)[2]
    assert np.abs(rest[~np.isin(m_of, (0, 2)), :]).max() <= 1e-6 * np.linalg.norm(Ld)
    assert 0.0 < np.linalg.norm(rest) < 1e-2 * np.linalg.norm(Ld)
    # a right-hand side equal to the factor: the Lawson step is exp(h L_d) to rounding
    fac = only.rhs_drift.drift_factor

    def ld(G):
        return fac.inverse(-1j * (fac.wc + fac.wb) * fac.forward(G)), None

    ld.drift_factor = fac
    h = 1.0  # far above any explicit edge of the drift
    for method in LAWSON:
        M = columns(
            lambda e: advance_explicit_nonlinear_state(
                e.reshape(only.shape), ld(e.reshape(only.shape))[0], jnp.asarray(h),
                method=method, rhs_fn=ld, project_state=lambda x: x, state_dtype=CDTYPE,
            ).reshape(-1),
            only.unit,
        )[only.kidx, :]  # fmt: skip
        assert np.linalg.norm(M - sla.expm(Ld * h)) <= (
            1e-12 if X64 else 1e-4
        ) * np.linalg.norm(M)
    # with the drift weights off the factor is the identity and the step is the plain scheme
    plain = build_operator(2, 4, 16, terms=dict(curvature=0.0, gradb=0.0))
    for method, (_, base) in LAWSON.items():
        h = 0.3 / plain.rho
        diff = step_matrix(plain, method, h) - step_matrix(plain, base, h)
        assert np.linalg.norm(diff) <= (1e-10 if X64 else 1e-4)


@pytest.mark.slow
@pytest.mark.parametrize(
    "variant",
    [
        pytest.param(dict(ky=0.0), id="ky0"),
        pytest.param(dict(nx=8, jtwist=2), id="two-chains"),
        pytest.param(dict(jtwist=None), id="deck-twist-single-links"),
    ],
)
def test_order_on_other_chain_layouts(variant):
    op = build_operator(2, 4, 16, **variant)
    got = quick_orders(op, ["rk4", "lawson-rk3"])
    for method, (h, err) in got.items():
        print(f"\n{variant} {method}: h={h} err={err}")
        if not X64 and err[-1] < 3e-4:
            pytest.skip("float32 rounding floor reached")
        assert slope(h, err) == pytest.approx(ORDERED[method], abs=0.3)


def test_compact_kept_mode_step_equals_the_full_grid_step_on_the_kept_modes():
    case = gkx.load("examples/03_nonlinear_tokamak/case.toml")
    nl, nm, nz = 2, 4, 16
    case = case.replace(
        grid=replace(case.grid, Nx=6, Ny=4, y0=1 / 0.3, jtwist=1, Nz=nz, ntheta=nz // 2)
    )
    ctx = _prepare_linear_runtime_context(
        case, ky_target=0.3, n_laguerre=nl, n_hermite=nm, solver="time", fit_signal="auto",
        return_state=False, initial_state=None, status_callback=lambda *a, **k: None,
    )  # fmt: skip
    grid = build_spectral_grid(apply_geometry_grid_defaults(ctx.geom, case.grid))
    full = build_linear_cache(grid, ctx.geom, ctx.params, nl, nm)
    small = compact_cache(full)
    rows, nkx = small.ky.size, small.kx.size
    nyc, nx = full.ky.size, full.kx.size
    shape_c = (
        1,
        nl,
        nm,
        rows,
        nkx,
        ctx.initial_state.shape[-1],
    )
    n = int(np.prod(shape_c))
    unit = jnp.eye(n, dtype=CDTYPE)
    h = 0.02

    def matrix(cache, shape, method, pad, cut):
        prepared = SimpleNamespace(
            G0=jnp.zeros(shape, CDTYPE), cache=cache, real_dtype=CDTYPE(0).real.dtype
        )
        rhs = lambda G: linear_rhs_cached(G, cache, ctx.params, terms=ctx.terms)  # noqa: E731
        f = attach_drift_factor(
            rhs, prepared, ctx.params, linear_terms_to_term_config(ctx.terms)
        )

        def one(e):
            G = pad(e.reshape(shape_c))
            out = advance_explicit_nonlinear_state(
                G, f(G)[0], jnp.asarray(h), method=method, rhs_fn=f, project_state=lambda x: x,
                state_dtype=CDTYPE,
            )  # fmt: skip
            return cut(out).reshape(-1)

        return np.asarray(jax.jit(jax.vmap(one))(unit)).T

    pad = lambda x: pad_kept_block(x, rows=nyc, nx=nx, axis=3)  # noqa: E731
    cut = lambda x: kept_block(x, rows=rows, nkx=nkx, axis=3)  # noqa: E731
    ident = lambda x: x  # noqa: E731
    shape_full = (1, nl, nm, nyc, nx, shape_c[-1])
    for method in ("rk4", "lawson-rk4"):
        on = matrix(small, shape_c, method, ident, ident)
        off = matrix(full, shape_full, method, pad, cut)
        assert np.linalg.norm(on - off) <= (1e-12 if X64 else 1e-5) * np.linalg.norm(
            on
        ), method
