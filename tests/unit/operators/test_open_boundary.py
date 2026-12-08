"""Open field-line ends (``grid.boundary = "open"``): exact outflow checks.

Units: the code advances ``dG/dt = -k_par v_th A dH/dz`` with the probabilists'
Hermite ladder ``A``, so a discrete velocity ``x`` (a standard normal variable)
moves at ``c x`` with ``c = k_par v_th``; here ``c = 1``. The ``Nz`` points are
cell centres between walls half a cell outside them: ``L = Nz dz``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import newton
from scipy.special import erf, wofz

from gkx.artifacts.io import _write_runtime_linear_wall_flux
from gkx.config import GridConfig, RuntimeConfig, RuntimeParallelConfig, TimeConfig
from gkx.core_grid import build_spectral_grid
from gkx.diagnostics_contract import FREE_ENERGY_BUDGET_LABELS
from gkx.geometry import SlabGeometry, effective_boundary
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.cache_model import compact_cache
from gkx.core_ky_layout import kept_block, kept_rows
from gkx.operators.linear.moments import build_H
from gkx.operators.linear.open_boundary import (
    hermite_characteristics,
    open_stream,
    upwind_dz,
    wall_fluxes,
)
from gkx.operators.linear.params import LinearParams, LinearTerms
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.solvers.linear.integrators import (
    integrate_linear,
    integrate_linear_diagnostics,
)
from gkx.terms.assembly import assemble_rhs_cached
from gkx.terms.config import TermConfig
from gkx.workflows.runtime.startup import end_damping_status

STREAMING_ONLY = LinearTerms(
    streaming=1.0,
    mirror=0.0,
    curvature=0.0,
    gradb=0.0,
    diamagnetic=0.0,
    collisions=0.0,
    hypercollisions=0.0,
    hyperdiffusion=0.0,
    end_damping=0.0,
    apar=0.0,
    bpar=0.0,
)


def _params(tau_e: float = 1.0, **kw) -> LinearParams:
    one = lambda v: jnp.asarray([v])  # noqa: E731
    base = dict(charge_sign=one(1.0), density=one(1.0), mass=one(1.0), temp=one(1.0))
    base.update(vth=one(1.0), rho=one(1.0), tz=one(1.0), fprim=one(0.0), tprim=one(0.0))
    return LinearParams(**base, tau_e=tau_e, kpar_scale=1.0, nu_hyper_m=0.0, **kw)


def _world(Nz, Nm, boundary="open", *, span=1, Ny=1, Ly=2.0 * np.pi, tau_e=1.0):
    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=Ny, Nz=Nz * span, Lx=2.0 * np.pi, Ly=Ly,
                   boundary=boundary, z_min=-span * np.pi, z_max=span * np.pi)
    )  # fmt: skip
    params = _params(tau_e)
    cache = build_linear_cache(grid, SlabGeometry(), params, Nl=1, Nm=Nm)
    return grid, cache, params


def _run(cache, params, G0, T, Nm, record):
    """RK4 at half the upwind CFL limit; ``record(G, phi)`` per step."""

    dz = float(cache.dz)
    steps = int(np.ceil(T / (0.5 * dz / hermegauss(Nm)[0].max())))
    dt = T / steps

    def rhs(G):
        return linear_rhs_cached(G, cache, params, terms=STREAMING_ONLY, use_jit=False)

    @jax.jit
    def scan(G):
        def step(G, _):
            k1 = rhs(G)[0]
            k2 = rhs(G + 0.5 * dt * k1)[0]
            k3 = rhs(G + 0.5 * dt * k2)[0]
            G = G + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + rhs(G + dt * k3)[0])
            return G, record(G, rhs(G)[1])

        return jax.lax.scan(step, G0, None, length=steps)

    G, trace = scan(G0)
    return np.asarray(G), jax.tree_util.tree_map(np.asarray, trace), dt


def _density_state(grid, Nm, profile, ky_row=0):
    G = np.zeros((1, 1, Nm, grid.ky.size, 1, grid.z.size), complex)
    G[0, 0, 0, ky_row, 0] = profile
    return jnp.asarray(G)


def test_characteristics_diagonalize_the_hermite_ladder() -> None:
    """``A = V diag(x) V^T`` to round-off; ``x`` are the Gauss-Hermite nodes."""

    nm = 24
    nodes, V = hermite_characteristics(nm)
    ladder = np.diag(np.sqrt(np.arange(1.0, nm)), 1)
    ladder = ladder + ladder.T
    x, w = hermegauss(nm)
    assert np.abs(V @ np.diag(nodes) @ V.T - ladder).max() < 1e-13
    assert np.abs(V @ V.T - np.eye(nm)).max() < 1e-14
    assert np.abs(nodes - x).max() < 1e-12
    # the density row of V is the square root of the normalized weights
    assert np.abs(V[0] ** 2 - w / w.sum()).max() < 1e-14


@pytest.mark.parametrize("Nz", [3, 16, 256])
def test_upwind_operator_is_stable_with_absorbing_walls(Nz) -> None:
    """Every eigenvalue of ``-c d/dz`` has a negative real part, radius < 1.5/dz."""

    eye = jnp.eye(Nz).reshape(Nz, 1, 1, 1, 1, Nz)
    right = jnp.asarray([True]).reshape(1, 1, 1, 1)
    D = np.asarray(upwind_dz(eye, right, 1.0))[:, 0, 0, 0, 0, :].T
    eigenvalues = np.linalg.eigvals(-D)
    assert eigenvalues.real.max() < -0.1
    assert np.abs(eigenvalues).max() < 1.5  # the stencil symbol's peak: the CFL bound
    with pytest.raises(ValueError, match="Nz >= 3"):
        upwind_dz(eye[..., :2], right, 1.0)


def test_uniform_slab_empties_as_the_free_streaming_formula() -> None:
    r"""A uniform Maxwellian between absorbing walls keeps

    .. math:: N(t)/N_0 = \int F_M \max(0, 1 - |v| t / L) dv
              = \mathrm{erf}(a) - (1 - e^{-a^2}) / (a \sqrt\pi),
              \quad a = L / (\sqrt 2 c t).

    ``Nm`` Hermite moments replace the integral by the ``Nm``-point
    Gauss-Hermite rule exactly, which converges as ``1/Nm`` (the kink of
    ``|v|`` at ``v = 0``). The wall jump of the initial state costs
    ``0.27 dz / L`` in ``N/L``, at first order in ``dz``.
    """

    Nz, s = 128, 0.25  # s = c t / L
    a = 1.0 / (np.sqrt(2.0) * s)
    exact = erf(a) - (1.0 - np.exp(-a * a)) / (a * np.sqrt(np.pi))
    errors = {}
    for Nm in (16, 64):
        grid, cache, params = _world(Nz, Nm)
        dz = float(cache.dz)
        L = Nz * dz
        G0 = _density_state(grid, Nm, np.ones(Nz))
        _, N, dt = _run(cache, params, G0, s * L, Nm, lambda G, p: G[0, 0, 0, 0, 0])
        remaining = float(np.sum(N[-1].real) * dz / L)
        x, w = hermegauss(Nm)
        rule = float(np.sum(w * np.maximum(0.0, 1.0 - np.abs(x) * s)) / w.sum())
        assert 0.0 < remaining - rule < 0.3 * dz / L
        errors[Nm] = abs(rule - exact)
    assert 0.0045 < errors[16] < 0.0055  # 5.2e-3
    assert 3.8 < errors[16] / errors[64] < 4.3  # first order in Nm


def test_smooth_profile_outflow_converges_in_z_and_matches_the_ray_solution() -> None:
    """``n0 = sin^2(pi (z - z_l) / L)``: ``N(t)`` and ``n(z, t)`` against the rays.

    Each node carries ``n0(z - x_k c t)`` (zero once it has left), so
    ``N_k(t) = F(z_r - |x_k| c t) - F(z_l)`` with ``F`` the antiderivative of
    ``n0``. Measured ``N`` errors at ``Nz = 32, 64, 128``: 8.1e-5, 2.9e-5,
    8.6e-6 (orders 1.5, 1.8). The profile is compared with the
    continuous-velocity ray solution, which the 16 moments resolve to 3e-3.
    """

    Nm, s = 16, 0.25
    x, w = hermegauss(Nm)
    w = w / w.sum()
    errors = []
    for Nz in (32, 64, 128):
        grid, cache, params = _world(Nz, Nm)
        dz = float(cache.dz)
        L = Nz * dz
        z = np.asarray(grid.z)
        z_l = z[0] - 0.5 * dz

        def n0(u):
            inside = (u >= z_l) & (u <= z_l + L)
            return np.where(inside, np.sin(np.pi * (u - z_l) / L) ** 2, 0.0)

        def F(u):
            return 0.5 * (u - z_l) - L / (4.0 * np.pi) * np.sin(
                2.0 * np.pi * (u - z_l) / L
            )

        N0 = float(np.sum(n0(z)) * dz)
        G0 = _density_state(grid, Nm, n0(z))
        G, N, dt = _run(cache, params, G0, s * L, Nm, lambda G, p: G[0, 0, 0, 0, 0])
        t = s * L
        rule = np.sum(w * np.where(np.abs(x) * t < L, F(z_l + L - np.abs(x) * t), 0.0))
        errors.append(abs(float(np.sum(N[-1].real) * dz) / N0 - rule / (L / 2)))
    orders = np.log2(np.asarray(errors[:-1]) / np.asarray(errors[1:]))
    assert errors[-1] < 1.2e-5 and orders.min() > 1.4, (errors, orders)
    v, wv = hermegauss(200)
    rays = np.sum((wv / wv.sum())[:, None] * n0(z[None, :] - v[:, None] * t), axis=0)
    assert np.abs(G[0, 0, 0, 0, 0].real - rays).max() < 5e-3


def test_pulse_leaves_and_does_not_come_back() -> None:
    """A ``k_perp = 0`` pulse: the open line equals a three-times-longer line.

    Nothing re-enters, so on the original line the open run matches the run on
    ``[-3 pi, 3 pi)`` (the outflow closure costs 3e-4 of the initial peak, at the wall), whereas the
    periodic run brings the pulse back around. The free energy ``sum |G|^2``
    never grows.
    """

    Nz, Nm, T = 64, 16, 2.0 * np.pi
    profiles = {}
    for boundary, span in (("open", 1), ("open", 3), ("periodic", 1)):
        grid, cache, params = _world(Nz, Nm, boundary, span=span)
        z = np.asarray(grid.z)
        G0 = _density_state(grid, Nm, np.exp(-0.5 * (z / 0.3) ** 2))
        G, energy, _ = _run(
            cache, params, G0, T, Nm, lambda G, p: jnp.sum(jnp.abs(G) ** 2)
        )
        inside = np.abs(z + 0.25 * (z[1] - z[0])) < np.pi  # [-pi, pi), float32-safe
        profiles[boundary, span] = G[0, 0, 0, 0, 0, inside].real
        if boundary == "open":
            assert np.diff(energy).max() <= 0.0
    assert np.abs(profiles["open", 1] - profiles["open", 3]).max() < 5e-4
    assert np.abs(profiles["periodic", 1] - profiles["open", 3]).max() > 0.05


def test_recorded_wall_flux_accounts_for_the_particles_that_leave(tmp_path) -> None:
    """``dN/dt = -(Gamma(z_max) + Gamma(z_min))`` for a free-streaming pulse.

    The per-sample wall-flux record of the linear diagnostics, integrated in
    time (trapezoid), equals the drop of ``N = sum n dz`` to 3.2e-4 of ``N``
    at ``Nz = 64`` (1.2e-3 at 32, 8.2e-5 at 128: second order in ``dz``).
    """

    Nz, Nm = 64, 16
    grid, cache, params = _world(Nz, Nm)
    z = np.asarray(grid.z)
    G0 = _density_state(grid, Nm, np.exp(-0.5 * (z / 0.3) ** 2))
    dt = 0.25 * float(cache.dz) / hermegauss(Nm)[0].max()
    out = integrate_linear_diagnostics(
        G0, grid, None, params, dt, int(2.0 * np.pi / dt), cache=cache,
        terms=STREAMING_ONLY,
    )  # fmt: skip
    number = np.asarray(out[2])[:, 0, 0].real.sum(axis=-1) * float(cache.dz)
    outflow = np.asarray(out[3])[:, 0, :, 0, 0, 0].real.sum(axis=-1)
    left = number[0] - number
    crossed = np.cumsum(0.5 * dt * (outflow[1:] + outflow[:-1]))
    assert left[-1] > 0.4 * number[0]  # the fast nodes have gone
    assert np.abs(left[1:] - crossed).max() < 5e-4 * number[0]

    run = SimpleNamespace(wall_flux=out[3], t=np.arange(len(number)) * dt)
    run.selection = SimpleNamespace(ky_index=0, kx_index=0)
    table = np.genfromtxt(
        _write_runtime_linear_wall_flux(tmp_path / "r", run), names=True, delimiter=","
    )
    np.testing.assert_allclose(
        table["particle_zmax_s0"], np.asarray(out[3])[:, 0, 0, 0, 0, 0].real
    )


def test_ion_acoustic_pulse_travels_at_the_kinetic_sound_speed_and_reflects() -> None:
    r"""Boltzmann electrons, ``tau_e = T_i/T_e = 0.1``, ``k_perp rho_i = 0.05``.

    Ions obey ``tau_e + 1 + J_0^2 \zeta Z(\zeta) = 0`` with
    ``\zeta = \omega / (\sqrt 2 k_par c)`` and ``Z`` the plasma dispersion
    function (Fried & Conte 1961): ``\zeta = 2.613 - 0.045 i``, so the pulse
    moves at ``\sqrt 2 Re \zeta c = 3.695 c`` (measured 1.2% faster here, 0.5%
    at ``Nz = 128``, ``Nm = 32``). The absorbing wall is not transparent to this
    collective wave: against the same run on a three-times longer line, 0.30 of
    the pulse amplitude has come back at ``t = 1.6`` (0.26 to 0.34 over
    ``t = 1`` to ``1.6`` at ``Nz = 128, 256`` with ``Nm = 32, 64``; incoming
    ``g = 0`` instead of ``h = 0`` changes it by 0.01). The free energy
    ``sum |G|^2 / 2 + sum Q |phi|^2 / 2`` never grows.
    """

    Nz, Nm, tau_e = 64, 16, 0.1
    phis = {}
    for span in (1, 3):
        grid, cache, params = _world(
            Nz, Nm, span=span, Ny=4, Ly=2.0 * np.pi / 0.05, tau_e=tau_e
        )  # row 1: ky = 0.05
        J2 = float(np.asarray(cache.Jl)[0, 0, 1, 0, 0]) ** 2
        z = np.asarray(grid.z)
        G0 = _density_state(grid, Nm, np.exp(-0.5 * (z / 0.3) ** 2), ky_row=1)
        Q = tau_e + 1.0 - J2

        def record(G, phi):
            energy = jnp.sum(jnp.abs(G[..., 1, :, :]) ** 2) + Q * jnp.sum(
                jnp.abs(phi[1]) ** 2
            )
            return phi[1, 0].real, energy

        _, (phi, energy), dt = _run(cache, params, G0, 1.6, Nm, record)
        assert np.diff(energy).max() <= 1e-12 * energy[0]
        inside = np.abs(z + 0.25 * (z[1] - z[0])) < np.pi  # [-pi, pi), float32-safe
        phis[span] = phi[:, inside]
    zeta = newton(lambda q: tau_e + 1.0 + J2 * q * 1j * np.sqrt(np.pi) * wofz(q), 2.2)
    z = z[inside]

    def peak(t):
        row = phis[1][int(round(t / dt)) - 1] * (z > 0)
        j = int(np.argmax(row))
        a, b, c = row[j - 1 : j + 2]
        return z[j] + 0.5 * (a - c) / (a - 2.0 * b + c) * float(cache.dz), b

    (z0, _), (z1, amplitude) = peak(0.2), peak(0.7)
    assert abs((z1 - z0) / 0.5 / (np.sqrt(2.0) * zeta.real) - 1.0) < 0.02
    returned = np.abs(phis[1][-1] - phis[3][-1]).max() / amplitude
    assert 0.25 < returned < 0.35, returned
    assert np.abs(phis[3][-1]).max() < 0.15 * amplitude  # the long line has emptied


def test_landau_damping_leaves_through_the_hermite_closure() -> None:
    r"""Ion acoustic wave, Boltzmann electrons (``tau_e = 1``), ``k_par = 1``,
    ``k_perp rho_i = 0.05``, periodic slab, ``Nm = 32`` with the constant
    Hermite hypercollisions (``p = 6``) as the only sink.

    The least-damped eigenmode has the Landau root of
    ``tau_e + 1 + J_0^2 \zeta Z(\zeta) = 0``, ``omega = sqrt 2 zeta`` (Fried &
    Conte 1961), to 2e-5, and its free-energy budget puts all of
    ``dW/dt = 2 gamma W`` in the hypercollisions (1.1e-4 from ``2 gamma_L W``):
    streaming conserves ``W`` and only carries it up the Hermite ladder.
    """

    from gkx.operators.nonlinear.rhs import free_energy_budget

    Nm, tau_e = 32, 1.0
    params = replace(_params(tau_e), nu_hyper_m=1.0, p_hyper_m=6.0)
    params = replace(params, hypercollisions_const=1.0, hypercollisions_kz=0.0)
    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=4, Nz=8, Ly=2.0 * np.pi / 0.05, boundary="periodic")
    )
    cache = build_linear_cache(grid, SlabGeometry(), params, Nl=1, Nm=Nm)
    terms = replace(TermConfig(), **{k: 0.0 for k in ("mirror", "curvature")})
    terms = replace(terms, gradb=0.0, diamagnetic=0.0, hyperdiffusion=0.0)
    terms = replace(terms, end_damping=0.0, apar=0.0, bpar=0.0)
    wave = jnp.exp(1j * jnp.asarray(grid.z))

    def embed(c):
        G = jnp.zeros((1, 1, Nm, grid.ky.size, 1, grid.z.size), complex)
        return G.at[0, 0, :, 1, 0].set(c[:, None] * wave)

    def apply(c):
        dG = assemble_rhs_cached(embed(c), cache, params, terms=terms)[0]
        return jnp.mean(dG[0, 0, :, 1, 0] * jnp.conj(wave), axis=-1)

    M = np.stack([np.asarray(apply(e)) for e in jnp.eye(Nm, dtype=complex)], 1)
    lam, V = np.linalg.eig(M)
    lam, v = lam[np.argmax(lam.real)], V[:, np.argmax(lam.real)]
    J2 = float(np.asarray(cache.Jl)[0, 0, 1, 0, 0]) ** 2
    zeta = newton(
        lambda q: tau_e + 1.0 + J2 * q * 1j * np.sqrt(np.pi) * wofz(q), 1.5 - 0.5j
    )
    gamma = np.sqrt(2.0) * zeta.imag
    assert abs(lam.real / gamma - 1.0) < 2e-4
    assert abs(abs(lam.imag) / (np.sqrt(2.0) * zeta.real) - 1.0) < 3e-5
    G = embed(jnp.asarray(v))
    vol = jnp.full(grid.z.size, 1.0 / grid.z.size)
    budget = dict(
        zip(
            FREE_ENERGY_BUDGET_LABELS,
            np.asarray(free_energy_budget(G, G, 0.0, cache, params, terms, vol)),
        )
    )
    assert np.isnan(budget["dWdt"]) and np.isnan(budget["residual"])
    W = budget["W"]
    assert abs(budget["streaming"]) < 1e-14 * W
    assert abs(budget["hypercollisions"] / (2.0 * lam.real * W) - 1.0) < 1e-12
    assert abs(budget["hypercollisions"] / (2.0 * gamma * W) - 1.0) < 2e-4


def test_open_line_streaming_loss_is_the_recorded_wall_flux() -> None:
    """Between absorbing walls the streaming column of the budget is the
    free-energy outflow that ``wall_fluxes`` records, over the line length.

    A pulse that has streamed for ``t = 0.5`` straddles ``z_max``: the two agree
    to 3.9e-3 and 9.7e-4 at ``Nz = 128, 256`` (3.7e-4 at 512; second order).
    Inside the line the third-order upwind stencil also removes ``W``: 1.5e-3
    and 1.9e-4 of the pulse's ``W`` per unit time for a centred pulse at the
    same ``Nz`` (third order). A pulse that has not streamed violates the
    incoming-wall condition and loses 4/3 of the recorded outflow instead.
    """

    from gkx.operators.nonlinear.rhs import free_energy_budget

    terms = replace(TermConfig(), **{k: 0.0 for k in ("mirror", "curvature")})
    terms = replace(terms, gradb=0.0, diamagnetic=0.0, hypercollisions=0.0)
    terms = replace(terms, end_damping=0.0, collisions=0.0, apar=0.0, bpar=0.0)
    errors, interior = [], []
    for Nz in (128, 256):
        grid, cache, params = _world(Nz, 16)
        z, vol = np.asarray(grid.z), jnp.full(Nz, 1.0 / Nz)
        for centre, out in ((2.6, errors), (0.0, interior)):
            pulse = _density_state(grid, 16, np.exp(-0.5 * ((z - centre) / 0.3) ** 2))
            G = jnp.asarray(_run(cache, params, pulse, 0.5, 16, lambda G, p: 0.0)[0])
            budget = np.asarray(
                free_energy_budget(
                    G, G, 0.0, cache, params, terms, vol, use_dealias=False
                )
            )
            phi = linear_rhs_cached(G, cache, params, terms=STREAMING_ONLY)[1]
            H = build_H(G, cache.Jl, phi, params.tz, vth=params.vth)
            species = SimpleNamespace(charge=params.charge_sign)
            outflow = float(jnp.sum(wall_fluxes(H, G, cache, species)["free_energy"]))
            loss = outflow / (2.0 * np.pi)  # vol sums to one over z_max - z_min
            out.append(abs(budget[3] + loss) / (abs(loss) if centre else budget[0]))
    assert errors[0] < 5e-3 and errors[1] < 0.3 * errors[0]
    assert interior[0] < 2e-3 and interior[1] < 0.15 * interior[0]


def test_open_rhs_matches_the_spectral_rhs_away_from_the_walls() -> None:
    """Every term, electromagnetic fields on (beta = 0.05), at variable
    ``|B| = exp(0.3 sin z)``: the open RHS of a pulse far from the walls is the
    periodic one to third order in ``dz``.

    Both routes stream the same ``H`` (``G`` plus the field terms on
    ``m = 0, 1``) and share the mirror term, so any ``b'(z) H`` part of streaming
    that one route drops shows here as a difference that does not converge.
    Measured relative differences at ``Nz = 64, 128, 256``: 4.8e-3, 6.2e-4, 7.9e-5.
    """

    params = replace(_params(), fprim=jnp.asarray([1.0]), tprim=jnp.asarray([3.0]))
    params = replace(params, beta=0.05, fapar=1.0)
    rng = np.random.default_rng(0)
    coefficients = rng.normal(size=(1, 2, 6)) + 1j * rng.normal(size=(1, 2, 6))
    errors = []
    for Nz in (64, 128):
        rhs = {}
        for boundary in ("open", "periodic"):
            grid = build_spectral_grid(
                GridConfig(Nx=1, Ny=4, Nz=Nz, Ly=2 * np.pi / 0.3, boundary=boundary)
            )
            cache = build_linear_cache(grid, SlabGeometry(), params, Nl=2, Nm=6)
            z = np.asarray(grid.z)
            # kpar_scale = 1, so bgrad = d ln|B|/dz
            cache = replace(
                cache, bmag=jnp.exp(0.3 * jnp.sin(z)), bgrad=0.3 * jnp.cos(z)
            )
            G = np.zeros((1, 2, 6, grid.ky.size, 1, Nz), complex)
            G[..., 1, 0, :] = coefficients[..., None] * np.exp(-0.5 * (z / 0.4) ** 2)
            rhs[boundary] = np.asarray(
                linear_rhs_cached(jnp.asarray(G), cache, params, use_jit=False)[0]
            )
        scale = np.abs(rhs["periodic"]).max()
        errors.append(np.abs(rhs["open"] - rhs["periodic"]).max() / scale)
    assert errors[1] < 7e-4 and np.log2(errors[0] / errors[1]) > 2.8, errors


def test_compact_mode_cache_slices_the_open_rhs() -> None:
    """The kept 2/3 block of the open RHS is the RHS on the compact cache."""

    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=6, Nz=8, Lx=2 * np.pi, Ly=2 * np.pi, boundary="open")
    )
    params = _params()
    cache = build_linear_cache(grid, SlabGeometry(), params, Nl=2, Nm=5)
    rng = np.random.default_rng(3)
    shape = (1, 2, 5, grid.ky.size, grid.kx.size, 8)
    G = jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))
    full, _ = linear_rhs_cached(G, cache, params, use_jit=False)
    rows, nkx = kept_rows(grid.ny_full), 1 + 2 * ((grid.kx.size - 1) // 3)

    def cut(a):
        return kept_block(a, rows=rows, nkx=nkx, axis=-3)

    small, _ = linear_rhs_cached(cut(G), compact_cache(cache), params, use_jit=False)
    assert np.allclose(small, cut(full), rtol=1e-13, atol=1e-13)


def test_open_refuses_what_needs_a_periodic_or_linked_z() -> None:
    with pytest.raises(ValueError, match="unknown"):
        GridConfig(boundary="sheath")
    assert GridConfig(boundary=" Open ").boundary == "open"
    assert effective_boundary("open", s_hat=0.0) == "open"
    assert effective_boundary("linked", s_hat=0.0) == "periodic"
    with pytest.raises(ValueError, match="zero magnetic shear"):
        effective_boundary("open", s_hat=0.8)
    grid = build_spectral_grid(GridConfig(Nx=1, Ny=4, Nz=8, boundary="open"))
    for change, match in (
        (dict(hypercollisions_kz=1.0, nu_hyper_m=1.0), "hypercollisions_kz"),
        (dict(closure=jnp.asarray([1.0])), "closure"),
    ):
        bad = replace(_params(), **change)
        with pytest.raises(NotImplementedError, match=match):
            build_linear_cache(grid, SlabGeometry(), bad, Nl=1, Nm=4)
    with pytest.raises(NotImplementedError, match="shear"):
        build_linear_cache(grid, SlabGeometry(s_hat=0.5), _params(), Nl=1, Nm=4)
    cache = build_linear_cache(grid, SlabGeometry(), _params(), Nl=1, Nm=4)
    assert cache.open_ends and not np.any(np.asarray(cache.damp_profile))
    G0 = jnp.zeros((1, 1, 4, grid.ky.size, 1, 8), jnp.complex128)
    for kwargs in (
        dict(method="implicit"),
        dict(parallel=RuntimeParallelConfig(strategy="shard_map")),
    ):
        with pytest.raises(NotImplementedError, match="boundary = 'open'"):
            integrate_linear(
                G0, grid, SlabGeometry(), _params(), 0.1, 2, cache=cache, **kwargs
            )
    with pytest.raises(ValueError, match="electrostatic, explicit and serial"):
        RuntimeConfig(
            grid=GridConfig(boundary="open"), time=TimeConfig(method="imex")
        ).validate()
    with pytest.raises(NotImplementedError, match="unsharded in Hermite"):
        open_stream(G0, cache, None, None, None, window=object())
    assert (
        end_damping_status(_params(), grid, "open")
        == "end damping: off (open boundary)"
    )


def test_open_stream_contractions_keep_full_precision() -> None:
    """The Hermite-characteristic contractions run at Precision.HIGHEST: an A100's
    default float32 product (TF32) moved the absorbing-wall rate by 1.3%."""

    grid, cache, params = _world(8, 4)
    G = jnp.ones((1, 1, 4, grid.ky.size, 1, 8), complex)

    def dots(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "dot_general":
                yield eqn.params["precision"]
            for value in eqn.params.values():
                inner = getattr(value, "jaxpr", value)
                if hasattr(inner, "eqns"):
                    yield from dots(inner)

    closed = jax.make_jaxpr(
        lambda g: linear_rhs_cached(g, cache, params, use_jit=False)
    )
    precisions = list(dots(closed(G).jaxpr))
    highest = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)
    assert precisions.count(highest) >= 2, precisions
