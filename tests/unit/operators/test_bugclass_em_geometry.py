"""Electromagnetic and geometry-sign bug classes found in other gyrokinetic codes.

Each test is anchored to an analytic identity; the code commit or issue that
made the bug class visible elsewhere is cited in the test.
"""

from __future__ import annotations

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import eval_laguerre, ive, j1

from gkx.config import GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.core_velocity import laguerre_transform
from gkx.geometry import SAlphaGeometry, SlabGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearParams, Species, build_linear_params
from gkx.solvers.nonlinear.transport_window import integrate_nonlinear_sheared
from gkx.terms.assembly import assemble_rhs_cached_with_fields
from gkx.terms.config import FieldState, TermConfig
from gkx.terms.nonlinear import nonlinear_em_contribution

_X64 = jax.config.jax_enable_x64
_LINEAR = ("streaming", "mirror", "curvature", "gradb", "diamagnetic")
_OFF = dict.fromkeys(
    _LINEAR + ("collisions", "hypercollisions", "hyperdiffusion", "end_damping"), 0.0
)


def _bpar_kernel(alpha2: np.ndarray, energy: np.ndarray) -> np.ndarray:
    """``x 2 J1(a)/a`` with ``a^2 = alpha2``, from scipy (independent of GKX)."""

    a = np.sqrt(alpha2)
    safe = np.where(a > 0.0, a, 1.0)
    return energy * np.where(a > 0.0, 2.0 * j1(safe) / safe, 1.0)


def _laguerre_bpar_coefficients(b: np.ndarray, nl: int) -> np.ndarray:
    """Laguerre coefficients of ``x 2J1(a)/a``, ``a^2 = 2 b x``, by quadrature."""

    x, w = np.polynomial.laguerre.laggauss(120)
    kernel = _bpar_kernel(2.0 * x[:, None] * b.ravel()[None, :], x[:, None])
    rows = [
        np.sum(w[:, None] * (-1) ** ell * eval_laguerre(ell, x)[:, None] * kernel, 0)
        for ell in range(nl)
    ]
    return np.stack(rows).reshape((nl,) + b.shape)


@pytest.mark.parametrize("mu_vperp_max", [None, np.inf])
def test_bpar_enters_every_term_through_the_j1_kernel(mu_vperp_max):
    """B_par enters every term as phi does, with ``Z J0(a)/T -> x 2J1(a)/a``.

    The drifts, mirror, streaming and diamagnetic drive act on
    ``h = g + (Z F/T)(J0 phi + (T/Z) x 2J1(a)/a B_par)`` (Mandell, Dorland and
    Landreman, JPP 84, 905840108 (2018), Eq. (2.16) and the Laguerre
    coefficients of Sec. 3). stella b14cd69 (2026) found its x-drift
    gyroaveraging B_par with J0 instead. Reference: the phi path of the same
    term with ``Jl`` replaced by ``tz`` times scipy's ``x 2J1(a)/a``. The grid
    has kx != 0 with magnetic shear (x-drift on) and ``b`` from 0 to above 10.
    The Laguerre route is compared for ``l <= Nl - 2``: at ``l = Nl - 1`` the
    drifts drop the analytic ``J_{Nl}`` neighbour, the diamagnetic drive keeps it.
    """

    nl, nm, tz = 6, 6, 1.3
    grid = build_spectral_grid(GridConfig(Nx=6, Ny=6, Nz=8, Lx=6.0, Ly=6.0))
    geom = SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778)
    params = LinearParams(
        beta=0.01,
        fapar=1.0,
        tz=tz,
        temp=tz,
        vth=np.sqrt(tz),
        rho=np.sqrt(tz),
        tprim=2.3,
        fprim=0.9,
        hypercollisions_const=0.0,
        damp_ends_rate=0.0,
        mu_vperp_max=mu_vperp_max,
    )
    cache = build_linear_cache(grid, geom, params, nl, nm)
    b = np.asarray(cache.b)
    assert b.min() == 0.0 and b.max() > 10.0
    assert np.ptp(np.asarray(cache.cv_d), axis=1).max() > 0.1  # kx enters the drift
    if mu_vperp_max is None:
        kernel = _laguerre_bpar_coefficients(b[0], nl)[None]
        keep = nl - 1
    else:
        from gkx.core_velocity import mu_grid_nodes

        x, weights = mu_grid_nodes(nl, mu_vperp_max)
        bmag = np.asarray(cache.bmag)
        energy = (x[:, None] * bmag[None, :])[:, None, None, :]
        amp = np.sqrt(weights[:, None] * bmag[None, :])[:, None, None, :]
        kernel = (amp * np.exp(-0.5 * energy) * _bpar_kernel(2 * energy * b, energy))[
            None
        ]
        keep = nl
    tol = 1e-11 if _X64 else 3e-5
    tol_cache = 1e-11 if (_X64 and mu_vperp_max is None) else 3e-5
    scale = np.abs(kernel).max()
    assert np.abs(np.asarray(cache.JlB) - kernel).max() < tol_cache * scale
    reference = replace(cache, Jl=jnp.asarray(tz * kernel, dtype=cache.Jl.dtype))

    rng = np.random.default_rng(3)
    shape = (grid.ky.size, grid.kx.size, grid.z.size)
    field = (
        jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape)).at[0].set(0)
    )
    zero = jnp.zeros_like(field)
    G = jnp.zeros((1, nl, nm) + shape, dtype=field.dtype)
    terms = TermConfig(**{**_OFF, **dict.fromkeys(_LINEAR, 1.0)})

    def linear(c, fields):
        rhs = assemble_rhs_cached_with_fields(G, c, params, fields, terms=terms)
        return np.asarray(rhs)[..., :keep, :, :, :, :]

    got = linear(cache, FieldState(zero, zero, field))
    want = linear(reference, FieldState(field, zero, zero))
    scale = np.abs(want).max()
    assert np.abs(got - want).max() < (5e-8 if mu_vperp_max and _X64 else tol) * scale
    # Negative control: the J0 kernel for B_par (the stella bug) is far off.
    j0_kernel = linear(replace(cache, JlB=cache.Jl), FieldState(zero, zero, field))
    assert np.abs(j0_kernel - want).max() > 0.3 * scale

    if mu_vperp_max is not None:
        return
    # Nonlinear bracket: spectral Laguerre route and the Laguerre-grid route.
    G = jnp.asarray(rng.normal(size=(1, nl, nm) + shape) + 0j)
    to_grid, to_spec, roots = (jnp.asarray(a) for a in laguerre_transform(nl))
    r = np.asarray(roots)[None, :, None, None, None]
    grid_kernel = tz * _bpar_kernel(2.0 * r * b[:, None], r)
    common = dict(
        tz=jnp.asarray([tz]),
        vth=jnp.asarray([np.sqrt(tz)]),
        sqrt_m=cache.sqrt_m,
        sqrt_m_p1=cache.sqrt_m_p1,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=1.0,
        compressed_real_fft=True,
        laguerre_to_grid=to_grid,
        laguerre_to_spectral=to_spec,
        laguerre_roots=roots,
        b=jnp.asarray(b),
        apar=None,
        JlB=cache.JlB,
    )
    for mode, extra in (("spectral", {}), ("grid", {"laguerre_j0": grid_kernel})):
        got = nonlinear_em_contribution(
            G, phi=zero, bpar=field, Jl=cache.Jl, laguerre_mode=mode, **common
        )
        want = nonlinear_em_contribution(
            G,
            phi=field,
            bpar=None,
            Jl=reference.Jl,
            laguerre_mode=mode,
            **extra,
            **common,
        )
        err = np.abs(np.asarray(got - want)).max() / np.abs(np.asarray(want)).max()
        # the grid route evaluates J1 by a Cephes fit, ~1e-8 relative in float64
        assert err < (5e-8 if _X64 else 2e-5), mode


def test_sheared_apar_follows_the_continuous_kperp_law_across_remaps():
    """stella #249 / PR #256 exact slab test: A_par is continuous at remaps.

    Every term off except E x B shear; one current-carrying mode,
    ``ky rho_i = 0.05``, crosses ``kx = 0``. GKX evolves ``gbar`` (its Ampere law
    carries the skin term ``(beta/2) sum Z^2 n/m Gamma0``) and puts the residual
    ``kx*`` in the field solve, so ``gbar`` is frozen in the sheared frame and

        A(t) = (beta/2) sum_s Z n v_t e^{-b_s/2} g_s
               / (kperp*^2 + (beta/2) sum_s Z^2 n/m Gamma0(b_s)),
        kperp*^2 = (kx0 - ky gamma_E t)^2 + ky^2,  b_s = kperp*^2 rho_s^2.

    Remapping ``g`` without the inductive part makes A_par jump by
    ``kperp_old^2/kperp_new^2`` at each remap (3507 % error in stella). At this
    beta the skin term and kperp^2 are comparable, so A_par changes by 2.3x
    along the path and a wrong kperp law is visible.
    """

    ky0, rate, beta, me = 0.05, 1.0, 1e-5, 1.0 / 1836.0
    grid = build_spectral_grid(
        GridConfig(
            Nx=32,
            Ny=4,
            Nz=4,
            Lx=200.0,
            Ly=2 * np.pi / ky0,
            boundary="periodic",
            ky_layout="full",
        )
    )
    species = [
        Species(1.0, 1.0, 1.0, 1.0, 0.0, 0.0),
        Species(-1.0, me, 1.0, 1.0, 0.0, 0.0),
    ]
    params = build_linear_params(
        species,
        beta=beta,
        fapar=1.0,
        tau_e=0.0,
        nu_hyper=0.0,
        nu_hyper_m=0.0,
        hypercollisions_const=0.0,
        damp_ends_rate=0.0,
    )
    kx = np.asarray(grid.kx)
    iy = int(np.argmin(np.abs(np.asarray(grid.ky) - ky0)))
    ix0 = 4
    seed = np.array([1.0, -0.3])
    G = np.zeros((2, 2, 2) + (grid.ky.size, kx.size, grid.z.size), complex)
    G[:, 0, 1, iy, ix0] = seed[:, None]
    dt = 0.04
    steps = int(round(2 * kx[ix0] / (ky0 * rate) / dt))
    _, fields = integrate_nonlinear_sheared(
        jnp.asarray(G),
        grid,
        SlabGeometry(),
        params,
        dt,
        steps,
        shear_rate=rate,
        terms=replace(TermConfig(*([0.0] * 12)), apar=1.0),
    )
    apar = np.asarray(fields.apar)[:, iy, :, 0]
    where = np.abs(apar).argmax(axis=1)
    assert np.unique(where).size >= 8  # the mode is remapped across kx = 0
    got = apar[np.arange(steps), where]

    t = dt * np.arange(1, steps + 1)
    kp2 = (kx[ix0] - ky0 * rate * t) ** 2 + ky0**2
    mass, charge = np.array([1.0, me]), np.array([1.0, -1.0])
    b = kp2[:, None] * mass[None]  # rho_s^2 = m_s T_s / Z_s^2
    num = 0.5 * beta * np.sum(charge / np.sqrt(mass) * np.exp(-b / 2) * seed, axis=1)
    den = kp2 + 0.5 * beta * np.sum(charge**2 / mass * ive(0, b), axis=1)
    exact = num / den
    assert exact.max() / exact.min() > 2.0
    np.testing.assert_allclose(got, exact, rtol=1e-10 if _X64 else 2e-5)


# ---- Geometry signs: B -> -B, left-handed angles, NFP relabelling, gradpar < 0 ----
# stella 85face1/acde68e (PR #266, tests 2g/2h) and GX PR #35 (hypercollisions
# anti-damped when gradpar < 0). Exact statements: docs of these tests and
# backups/geometry-sign-invariants.md of the 2026-12-04 lane.

_PROFILES = ("bmag", "gradpar", "gds2", "gds22", "gbdrift", "cvdrift", "jacob", "grho")
_ODD = ("gds21", "gbdrift0", "cvdrift0")  # odd in the radial (x) direction
_DECK = """schema_version = 1
[[species]]
name = "ion"
charge = 1.0
mass = 1.0
density = 1.0
temperature = 1.0
tprim = 3.0
fprim = 1.0
nu = 0.0
kinetic = true
[grid]
Nx = 1
Ny = 4
Nz = 32
Lx = 62.8
Ly = 62.8
boundary = "linked"
y0 = 5.0
ntheta = 32
[geometry]
model = "vmec"
vmec_file = "{path}"
torflux = 0.5
npol = 1.0
alpha = {alpha}
[physics]
adiabatic_electrons = true
"""


def _read_wout(path):
    import netCDF4 as nc

    with nc.Dataset(path) as d:
        dims = {k: len(v) for k, v in d.dimensions.items()}
        arrays = {
            k: (v.dimensions, np.array(v[:]))
            for k, v in d.variables.items()
            if v.dtype.kind != "S"
        }
    arrays.setdefault("signgs", ((), np.array(-1, dtype=np.int32)))
    return dims, arrays


def _write_wout(wout, path):
    import netCDF4 as nc

    dims, arrays = wout
    with nc.Dataset(path, "w") as d:
        for k, n in dims.items():
            d.createDimension(k, n)
        for k, (shape, value) in arrays.items():
            d.createVariable(k, value.dtype, shape)[:] = value
    return path


def _transform_wout(wout, kind):
    """Rewrite a stellarator-symmetric wout; every case is the same device.

    VMEC basis ``cos/sin(m theta - n zeta)``, ``xn = n nfp``; checked on vmex wouts:
    ``phips = signgs phipf / 2 pi`` and ``sqrt(g) B^zeta = phips (1 + lambda_theta)``.
    ``reverse_b``: every B and flux component negated (|B|, sqrt(g), iota kept).
    ``flip_zeta`` (theta, zeta -> theta, -zeta) and ``flip_theta`` (-> -theta, zeta):
    mode (m, n) -> (m, -n); the angle's covariant and contravariant components,
    sqrt(g), signgs and iota change sign; phi with zeta, chi with theta.
    ``nfp_to_one``: the same xn written with nfp = 1.
    """

    dims, arrays = dict(wout[0]), {k: (s, v.copy()) for k, (s, v) in wout[1].items()}

    def negate(*keys):
        for k in keys:
            if k in arrays:
                arrays[k] = (arrays[k][0], -arrays[k][1])

    def remap(build, only=None):
        for nyq in only or ("", "_nyq"):
            xm, xn = arrays["xm" + nyq][1], arrays["xn" + nyq][1]
            for k, (shape, value) in list(arrays.items()):
                if shape[-1:] == ("mn_mode" + nyq,) and len(shape) == 2:
                    arrays[k] = (shape, build(k, value, xm, xn, nyq))

    def mirror_n(sin_m, sin_m0, lam=1.0):
        def build(k, c, xm, xn, _):
            index = {(a, b): i for i, (a, b) in enumerate(zip(xm, xn))}
            perm = [
                index[(a, -b)] if a > 0 else i for i, (a, b) in enumerate(zip(xm, xn))
            ]
            sign = np.where(xm == 0, sin_m0, sin_m) if k.endswith("s") else 1.0
            return c[:, perm] * sign * (lam if k == "lmns" else 1.0)

        remap(build)

    if kind == "reverse_b":
        negate("bsubumnc", "bsubvmnc", "bsubsmns", "bsupumnc", "bsupvmnc", "currumnc")
        negate("currvmnc", "phi", "phipf", "phips", "chi", "chipf", "buco", "bvco")
    elif kind == "flip_zeta":
        mirror_n(1.0, -1.0)
        negate("gmnc", "bsubvmnc", "bsupvmnc", "currvmnc", "bvco", "signgs", "iotas")
        negate("iotaf")
        negate("phi", "phipf")
    elif kind == "flip_theta":
        mirror_n(-1.0, 1.0, lam=-1.0)
        negate("gmnc", "bsubumnc", "bsupumnc", "currumnc", "buco", "signgs", "iotas")
        negate("iotaf")
        negate("phips", "chi", "chipf")
    elif kind == "nfp_to_one":
        nfp = int(arrays["nfp"][1])
        for nyq, dim, ntor in (("", "mn_mode", "ntor"), ("_nyq", "mn_mode_nyq", None)):
            xm, xn = arrays["xm" + nyq][1], arrays["xn" + nyq][1]
            nmax = int(np.abs(xn).max())
            modes = [(0, n) for n in range(nmax + 1)] + [
                (m, n)
                for m in range(1, int(xm.max()) + 1)
                for n in range(-nmax, nmax + 1)
            ]
            old = {(a, b): i for i, (a, b) in enumerate(zip(xm, xn))}
            dims[dim] = len(modes)

            def build(k, c, _xm, _xn, _nyq, modes=modes, old=old):
                out = np.zeros((c.shape[0], len(modes)))
                for j, mn in enumerate(modes):
                    if mn in old:
                        out[:, j] = c[:, old[mn]]
                return out

            remap(build, only=(nyq,))
            arrays["xm" + nyq] = ((dim,), np.array([m for m, _ in modes], float))
            arrays["xn" + nyq] = ((dim,), np.array([n for _, n in modes], float))
            if ntor:
                arrays["ntor"] = ((), np.array(nmax * 1, dtype=np.int32))
                arrays["mnmax"] = ((), np.array(len(modes), dtype=np.int32))
            else:
                arrays["mnmax_nyq"] = ((), np.array(len(modes), dtype=np.int32))
        assert nfp > 1
        arrays["nfp"] = ((), np.array(1, dtype=np.int32))
    return dims, arrays


def _synthetic_wout(path):
    """Helically shaped large-aspect torus (nfp = 3, sheared iota) via write_wout."""

    from gkx.geometry.vmec_eik import write_wout

    r0, nfp, delta = 6.0, 3, 0.08

    def sample(fields, s, th, ze):
        r = np.sqrt(s)[:, None, None] * np.ones((1, len(th), len(ze)))
        T, Zt = th[None, :, None], ze[None, None, :]
        helix = T - nfp * Zt
        R = r0 + r * np.cos(T) + delta * r * np.cos(helix)
        full = dict(
            R=R,
            Z=r * np.sin(T) - delta * r * np.sin(helix),
            lam=0.05 * r * np.sin(helix),
            B=r0 / R,
            Bu=r**2 * (0.42 + 0.25 * s[:, None, None]) / r0 + 0 * R,
            Bv=r0 + 0 * R,
        )
        return {k: full[k] for k in fields}

    return write_wout(
        path,
        nfp=nfp,
        mpol=3,
        ntor=2,
        ns=12,
        sample=sample,
        iota=lambda s: 0.42 + 0.25 * s,
        pres=lambda s: 0 * s,
        phiedge=np.pi,
        aminor=1.0,
        raxis=r0,
    )


@pytest.fixture(scope="module", params=["synthetic", "vmex_qhs", "desc", "gvec"])
def wout_route(request, tmp_path_factory):
    """A wout from every reader route on main (all funnel into the wout reader)."""

    from support.paths import REPO_ROOT

    tmp = tmp_path_factory.mktemp(request.param)
    data = REPO_ROOT / "tests" / "support" / "data" / "stellarator_equilibria"
    if request.param == "synthetic":
        return _read_wout(_synthetic_wout(tmp / "wout_synthetic.nc"))
    if request.param == "vmex_qhs":
        path = REPO_ROOT / "examples" / "vmec" / "wout_NuhrenbergZille_1988_QHS.nc"
        if not path.is_file():
            pytest.skip("solve examples/vmec/input.NuhrenbergZille_1988_QHS with vmex")
        return _read_wout(path)
    from gkx.geometry.vmec_eik import _convert_equilibrium

    pytest.importorskip({"desc": "desc.equilibrium", "gvec": "gvec"}[request.param])
    native = {"desc": "qa_small.desc.h5", "gvec": "gvec/GVEC_State_0000_00000000.dat"}
    return _read_wout(
        _convert_equilibrium(request.param, data / native[request.param], tmp)
    )


def _flux_tube(wout, alpha, tmp_path, name):
    import netCDF4 as nc

    from gkx.geometry.vmec_eik import generate_runtime_vmec_eik
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    path = _write_wout(wout, tmp_path / f"wout_{name}.nc")
    deck = tmp_path / f"{name}.toml"
    deck.write_text(_DECK.format(path=path, alpha=alpha))
    cfg, _ = load_runtime_from_toml(deck)
    out = generate_runtime_vmec_eik(
        cfg, output_path=tmp_path / f"{name}.eik.nc", force=True
    )
    with nc.Dataset(out) as d:
        tube = {k: np.ravel(np.asarray(d[k][:])) for k in _PROFILES + _ODD + ("theta",)}
        tube |= {k: float(d[k][:]) for k in ("q", "shat")}
    return tube


@pytest.mark.parametrize("kind", ["reverse_b", "flip_zeta", "flip_theta", "nfp_to_one"])
def test_wout_field_reversal_and_handedness_keep_the_flux_tube(
    wout_route, kind, tmp_path
):
    """The same device in four disguises gives the same flux tube.

    Field line alpha = 0.4 (no stellarator symmetry about its centre), s = 0.5.
    ``flip_zeta``/``nfp_to_one``: identical arrays (same field line and angle theta).
    ``flip_theta`` read at -alpha (alpha = theta - iota zeta changes sign): the
    same line traversed backwards, every array reversed in z, gradpar > 0.
    ``reverse_b`` (Phi, chi, all B and J components negated): even arrays equal,
    gds21, gbdrift0, cvdrift0 negated, the x -> -x mirror that GKX uses for a
    reversed field (#332). Before the reader took psi_t = signgs * phi, a
    left-handed wout (signgs = +1) was read as a reversed field (odd arrays negated).
    """

    if kind == "nfp_to_one" and int(wout_route[1]["nfp"][1]) == 1:
        pytest.skip("already nfp = 1")
    base = _flux_tube(wout_route, 0.4, tmp_path, "base")
    alpha = -0.4 if kind == "flip_theta" else 0.4
    got = _flux_tube(_transform_wout(wout_route, kind), alpha, tmp_path, kind)
    np.testing.assert_allclose(
        [got["q"], got["shat"]], [base["q"], base["shat"]], rtol=1e-10
    )
    assert np.all(got["gradpar"] > 0.0)
    if kind == "flip_theta":
        np.testing.assert_allclose(got["theta"], -base["theta"][::-1], atol=1e-14)
    for name in _PROFILES + _ODD:
        want = base[name][::-1] if kind == "flip_theta" else base[name]
        if kind == "reverse_b" and name in _ODD:
            want = -want
        scale = np.abs(want).max()
        assert np.abs(got[name] - want).max() < 1e-9 * scale, name
    if kind != "flip_theta":  # the field line is not up-down symmetric
        assert (
            np.abs(base["gds21"] + base["gds21"][::-1]).max()
            > 1e-3 * np.abs(base["gds21"]).max()
        )


def test_negative_gradpar_is_the_parallel_velocity_reversal():
    """gradpar -> -gradpar equals v_par -> -v_par: L(-) = P L(+) P, P = (-1)^m.

    Streaming, mirror, field drives, drifts, collisions, the |k_par|
    hypercollisions and end damping, two kinetic species, A_par on. GX PR #35:
    hypercollisions with a signed k_par become anti-damping when gradpar < 0.
    """

    from gkx.geometry import ensure_flux_tube_geometry_data
    from gkx.terms.assembly import assemble_rhs_terms_cached

    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=6, Nz=16, Lx=30.0, Ly=30.0, boundary="linked")
    )
    base = ensure_flux_tube_geometry_data(
        SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18, R0=2.77778), grid.z
    )
    nl, nm = 3, 6
    rng = np.random.default_rng(0)
    shape = (2, nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    G = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    parity = jnp.asarray((-1.0) ** np.arange(nm))[None, None, :, None, None, None]

    def terms_for(gradpar, kpar_scale, state):
        params = LinearParams(
            charge_sign=jnp.asarray([1.0, -1.0]),
            density=jnp.ones(2),
            temp=jnp.ones(2),
            mass=jnp.asarray([1.0, 0.01]),
            tz=jnp.asarray([1.0, -1.0]),
            vth=jnp.asarray([1.0, 10.0]),
            rho=jnp.asarray([1.0, 0.1]),
            fprim=jnp.asarray([1.0, 1.0]),
            tprim=jnp.asarray([3.0, 2.0]),
            nu=jnp.asarray([0.01, 0.1]),
            beta=0.01,
            fapar=1.0,
            tau_e=0.0,
            kpar_scale=kpar_scale,
            hypercollisions_kz=1.0,
            damp_ends_rate=0.5,
        )
        geom = replace(base, gradpar_value=gradpar)
        cache = build_linear_cache(grid, geom, params, nl, nm)
        return assemble_rhs_terms_cached(
            state, cache, params, terms=TermConfig(), use_custom_vjp=False
        )[2]

    g = float(base.gradpar_value)
    plus = terms_for(g, g, G)
    minus = terms_for(-g, -g, parity * G)
    tol = 1e-12 if _X64 else 1e-5
    for name, value in plus.items():
        scale = float(jnp.abs(value).max())
        assert float(jnp.abs(minus[name] - parity * value).max()) <= tol * scale, name
    for name in ("hypercollisions", "end_damping", "collisions"):
        assert float(jnp.real(jnp.vdot(parity * G, minus[name]))) < 0.0, name
    # Negative control: flipping the streaming sign alone breaks the identity.
    broken = terms_for(-g, g, parity * G)["streaming"]
    assert float(jnp.abs(broken - parity * plus["streaming"]).max()) > 0.5
