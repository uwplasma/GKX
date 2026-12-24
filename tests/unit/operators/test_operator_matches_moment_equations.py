"""The assembled linear right-hand side against the paper's moment equations.

Reference: Mandell et al., "GX: a GPU-native gyrokinetic turbulence code for
tokamak and stellarator design", J. Plasma Phys. 90, 905900402 (2024), journal
numbering: Eq. (4.7) Laguerre coefficients, (4.8) auxiliary distribution,
(4.9) streaming, mirror, curvature and grad-B terms, (4.10) the spectral
parallel derivative, (4.12) the equilibrium-gradient drive.  Every coefficient
below is transcribed from those equations and cited where it is used; nothing
is imported from ``gkx.terms.linear_terms``.

The reference is a direct loop over ``(ell, m)`` in NumPy, written on the
*left-hand side* of (4.9) as the paper prints it and then moved to the right, so
a sign slip in either place shows up.  The unknown is ``G`` and the fields
``phi``, ``A_par``, ``delta B_par / B`` are given independently of ``G``
(``assemble_rhs_cached_with_fields``), which isolates the operator from the
field solve (tested elsewhere).  Collisions, hypercollisions, hyperdiffusion and
end damping are off.

Conversions to the paper's units (the plan, sections 6 and 7):

* ``tau_s/Z_s`` of the paper is ``T_s/Z_s`` here and ``Z_s/tau_s`` is ``Z_s/T_s``.
* ``i omega_d^kappa = i (k_y c_v + k_x/s_hat c_v0)`` and likewise for grad-B,
  with ``c_v``, ``g_b`` the stored half-scaled drift arrays.
* ``i omega_* = i k_y``; ``1/L_n`` is ``fprim`` and ``1/L_T`` is ``tprim``.
* ``bpar`` is ``delta B_par / B`` (local fraction) as in the paper.
* ``nabla_par ln B`` is the ``bgrad`` array; ``b . grad z`` is ``gradpar``.

Two forms of the parallel streaming and mirror terms are written out.  ``"paper"``
is (4.9) as printed: streaming ``vth d_par(ladder)`` and the mirror coefficients
``(ell+1), ell, ell, (ell+1)``.  ``"skew"`` is what the code discretises since the
skew-symmetric streaming change: the parallel derivative is applied as
``B^{1/2} d_par(B^{-1/2} .)`` (``J ~ 1/B``), which equals ``d_par - (1/2) b' .`` in
the continuum, and the mirror term takes the compensating ``+ (1/2) b'`` times
the streaming ladder, so its same-``ell`` coefficients read ``ell + 1/2``.  The sum
of the two terms is the paper's operator in the continuum; on the grid, and term
by term, it is not (``test_skew_form_is_the_papers_operator_in_the_continuum``).
Where a test compares the whole operator it uses ``"skew"``; the paper's own
printed form is compared where the two coincide (uniform ``|B|``) and is pinned
to disagree where they do not.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx.config import GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry.flux_tube import FluxTubeGeometryData
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearParams
from gkx.operators.linear.streaming import skew_mirror_bgrad
from gkx.terms.assembly import assemble_rhs_cached, assemble_rhs_cached_with_fields
from gkx.terms.config import FieldState, TermConfig

X64 = bool(jax.config.x64_enabled)


@dataclass(frozen=True, eq=False)
class Case:
    """One random problem: grid, geometry, species and the state."""

    grid: object
    geom: FluxTubeGeometryData
    params: LinearParams
    cache: object
    G: np.ndarray
    phi: np.ndarray
    apar: np.ndarray
    bpar: np.ndarray
    charge: np.ndarray
    temp: np.ndarray
    mass: np.ndarray
    fprim: np.ndarray
    tprim: np.ndarray
    gradpar: float
    shat: float
    Nl: int
    Nm: int

    def terms(self, **on: float) -> TermConfig:
        names = ("streaming", "mirror", "curvature", "gradb", "diamagnetic")
        weights = {n: float(on.get(n, 0.0)) for n in names}
        return TermConfig(
            collisions=0.0,
            hypercollisions=0.0,
            hyperdiffusion=0.0,
            end_damping=0.0,
            apar=float(on.get("apar", 1.0)),
            bpar=float(on.get("bpar", 1.0)),
            **weights,
        )


@functools.lru_cache(maxsize=None)
def make_case(
    *,
    Nl: int,
    Nm: int,
    species: int = 1,
    em: bool = True,
    ky_layout: str = "half",
    seed: int = 0,
    Nx: int = 7,
    Ny: int = 10,
    Nz: int = 8,
    b_profile: str = "random",
) -> Case:
    rng = np.random.default_rng(seed)
    grid = build_spectral_grid(
        GridConfig(Nx=Nx, Ny=Ny, Nz=Nz, Lx=6.0, Ly=7.0, boundary="periodic"),
        ky_layout=ky_layout,
    )
    z = np.asarray(grid.z, dtype=float)
    nyc, nkx = int(grid.ky.size), int(grid.kx.size)
    gradpar, shat = 0.37, 0.8

    def positive() -> np.ndarray:
        return rng.uniform(0.6, 1.4, Nz)

    bmag = positive()
    if b_profile == "uniform":  # |B| constant: streaming and mirror need no split
        bmag = np.full(Nz, 1.15)
    elif b_profile == "smooth":  # band-limited |B|
        bmag = 1.0 + 0.1 * np.cos(z) + 0.05 * np.sin(2 * z)
    bgrad = skew_mirror_bgrad(np, bmag, gradpar, z)  # the code's grad_par ln B
    geom = FluxTubeGeometryData(
        theta=jnp.asarray(z),
        gradpar_value=gradpar,
        bmag_profile=jnp.asarray(bmag),
        bgrad_profile=jnp.asarray(bgrad),
        gds2_profile=jnp.asarray(positive()),
        gds21_profile=jnp.asarray(rng.normal(size=Nz) * 0.3),
        gds22_profile=jnp.asarray(positive()),
        cv_profile=jnp.asarray(rng.normal(size=Nz)),
        gb_profile=jnp.asarray(rng.normal(size=Nz)),
        cv0_profile=jnp.asarray(rng.normal(size=Nz)),
        gb0_profile=jnp.asarray(rng.normal(size=Nz)),
        jacobian_profile=jnp.ones(Nz),
        grho_profile=jnp.ones(Nz),
        q=1.4,
        s_hat=shat,
        epsilon=0.18,
        R0=2.77778,
        source_model="random-test",
    )
    charge = np.array([1.0, -1.0])[:species]
    temp = np.array([1.0, 0.8])[:species]
    mass = np.array([1.0, 0.37])[:species]
    fprim = np.array([0.8, 1.3])[:species]
    tprim = np.array([2.49, 1.7])[:species]
    params = LinearParams(
        charge_sign=jnp.asarray(charge),
        density=jnp.asarray(np.array([1.0, 1.0])[:species]),
        mass=jnp.asarray(mass),
        temp=jnp.asarray(temp),
        vth=jnp.asarray(np.sqrt(temp / mass)),
        rho=jnp.asarray(np.sqrt(temp * mass) / np.abs(charge)),
        tz=jnp.asarray(temp / charge),
        fprim=jnp.asarray(fprim),
        tprim=jnp.asarray(tprim),
        kpar_scale=gradpar,
        beta=0.02 if em else 0.0,
        fapar=1.0 if em else 0.0,
        nu=jnp.zeros(species),
    )
    cache = build_linear_cache(grid, geom, params, Nl, Nm)
    shape = (species, Nl, Nm, nyc, nkx, Nz)

    def cplx(*s: int) -> np.ndarray:
        return rng.normal(size=s) + 1j * rng.normal(size=s)

    def smooth_z(a: np.ndarray) -> np.ndarray:  # keep |k_z| <= 2: a smooth state
        f = np.fft.fft(a, axis=-1)
        k = np.abs(np.fft.fftfreq(Nz, 1.0 / Nz))
        return np.fft.ifft(np.where(k <= 2, f, 0), axis=-1)

    return Case(
        grid=grid,
        geom=geom,
        params=params,
        cache=cache,
        G=smooth_z(cplx(*shape)) if b_profile == "smooth" else cplx(*shape),
        phi=cplx(nyc, nkx, Nz),
        apar=cplx(nyc, nkx, Nz) if em else np.zeros((nyc, nkx, Nz), complex),
        bpar=cplx(nyc, nkx, Nz) if em else np.zeros((nyc, nkx, Nz), complex),
        charge=charge,
        temp=temp,
        mass=mass,
        fprim=fprim,
        tprim=tprim,
        gradpar=gradpar,
        shat=shat,
        Nl=Nl,
        Nm=Nm,
    )


def gkx_rhs(case: Case, **on: float) -> np.ndarray:
    return _gkx_rhs(case, tuple(sorted(on.items())))


@functools.lru_cache(maxsize=None)
def _gkx_rhs(case: Case, on_items: tuple[tuple[str, float], ...]) -> np.ndarray:
    on = dict(on_items)
    cdtype = jnp.complex128 if X64 else jnp.complex64
    fields = FieldState(
        phi=jnp.asarray(case.phi, cdtype),
        apar=jnp.asarray(case.apar, cdtype),
        bpar=jnp.asarray(case.bpar, cdtype),
    )
    out = assemble_rhs_cached_with_fields(
        jnp.asarray(case.G, cdtype),
        case.cache,
        case.params,
        fields,
        terms=case.terms(**on),
    )
    return np.asarray(out)


# --------------------------------------------------------------------------
# The reference: the paper's equations as NumPy stencils.
# --------------------------------------------------------------------------

#: Coefficient classes that the sensitivity self-check perturbs one at a time,
#: each with the term it belongs to.
COEFFICIENTS: dict[str, str] = {
    # (4.9), second term and (4.10)
    "stream": "streaming",
    "stream_m_up": "streaming",
    "stream_m_down": "streaming",
    # (4.9), third term
    "mirror_l_mp1": "mirror",
    "mirror_lm1_mp1": "mirror",
    "mirror_l_mm1": "mirror",
    "mirror_lp1_mm1": "mirror",
    # (4.9), fourth and fifth terms
    "curv_up": "curvature",
    "curv_diag": "curvature",
    "curv_down": "curvature",
    "gradb_up": "gradb",
    "gradb_diag": "gradb",
    "gradb_down": "gradb",
    # (4.12), m = 0, phi
    "d0_phi_n": "diamagnetic",
    "d0_phi_T_lm1": "diamagnetic",
    "d0_phi_T_l": "diamagnetic",
    "d0_phi_T_lp1": "diamagnetic",
    # (4.12), m = 0, delta B_par
    "d0_bpar_n_l": "diamagnetic",
    "d0_bpar_n_lm1": "diamagnetic",
    "d0_bpar_T_lm2": "diamagnetic",
    "d0_bpar_T_lm1": "diamagnetic",
    "d0_bpar_T_l": "diamagnetic",
    "d0_bpar_T_lp1": "diamagnetic",
    "d0_bpar_tz": "diamagnetic",
    # (4.12), m = 1, A_par
    "d1_apar_n": "diamagnetic",
    "d1_apar_T_lm1": "diamagnetic",
    "d1_apar_T_l": "diamagnetic",
    "d1_apar_T_lp1": "diamagnetic",
    # (4.12), m = 2 and 3
    "d2_phi": "diamagnetic",
    "d2_bpar_l": "diamagnetic",
    "d2_bpar_lm1": "diamagnetic",
    "d3_apar": "diamagnetic",
    # (4.8): the field part of H
    "H_phi": "all",
    "H_apar": "all",
    "H_bpar_l": "all",
    "H_bpar_lm1": "all",
}


def laguerre_coefficients(b: np.ndarray, Nl: int) -> np.ndarray:
    """Eq. (4.7): ``J_l = (-b/2)^l exp(-b/2) / l!``, zero for ``l >= N_l``."""

    return np.stack(
        [
            (-b / 2.0) ** ell / math.factorial(ell) * np.exp(-b / 2.0)
            for ell in range(Nl)
        ]
    )


def slope_multiplier(ky: np.ndarray, nz: int, dz: float) -> np.ndarray:
    """``i k_z`` of (4.10) per ``(k_y, k_z)``, for the rows of a real field.

    A real field has the row at ``-k_y`` conjugate to the row at ``k_y``, and so has
    its slope. The two signs of ``k_z`` alias at the z-Nyquist mode, so there the
    row at ``-k_y`` needs the opposite sign written out
    (``test_slope_of_a_real_field_at_the_z_nyquist_mode``).
    """

    ik = np.tile(2j * np.pi * np.fft.fftfreq(nz, d=dz), (ky.size, 1))
    if nz % 2 == 0:
        ik[(ky < 0) & np.isin(-ky, ky), nz // 2] *= -1
    return ik


def reference_rhs(
    case: Case,
    on: tuple[str, ...],
    pert: dict[str, float] | None = None,
    top: str = "paper",
    closure: str = "paper",
    form: str = "skew",
) -> np.ndarray:
    """Right-hand side ``dG/dt`` of Eqs. (4.9) and (4.12) without ``C``.

    ``on`` lists the terms kept; ``pert`` multiplies the named coefficient
    classes of :data:`COEFFICIENTS` by ``1 + value``.  ``top="paper"`` sets
    ``J_l = 0`` for ``l >= N_l`` as below Eq. (4.7); ``top="analytic"`` keeps the
    exact ``J_{N_l} = -J_{N_l - 1} b / (2 N_l)`` where an upper neighbour enters
    the drive (the one place where GKX differs, see ``test_drive_top_row``).
    ``closure="field_beyond_Nm"`` keeps the ``A_par`` part of ``H_{ell,1}`` in the
    streaming term when ``N_m = 1`` (``H_{ell,1}`` is not an evolved moment there).
    ``form`` is ``"skew"`` or ``"paper"``, see the module docstring.
    """

    skew = form == "skew"

    pert = pert or {}

    def f(name: str) -> float:
        return 1.0 + pert.get(name, 0.0)

    g = case.geom
    Nl, Nm = case.Nl, case.Nm
    ky = np.asarray(case.grid.ky, float)[:, None, None]
    kx = np.asarray(case.grid.kx, float)[None, :, None]
    kxh = kx / case.shat
    B = np.asarray(g.bmag_profile)[None, None, :]
    gds2, gds21, gds22 = (
        np.asarray(a)[None, None, :]
        for a in (g.gds2_profile, g.gds21_profile, g.gds22_profile)
    )
    bgrad = np.asarray(g.bgrad_profile)[None, None, :]
    # plan 6.4: k_perp^2 (with the local gyroradius, B^-2), omega_d^kappa and omega_d^gradB
    kperp2 = (ky * (ky * gds2 + 2 * kxh * gds21) + kxh**2 * gds22) / B**2
    w_kappa = ky * np.asarray(g.cv_profile) + kxh * np.asarray(g.cv0_profile)
    w_gradb = ky * np.asarray(g.gb_profile) + kxh * np.asarray(g.gb0_profile)
    # (4.10): spectral derivative along z on an equispaced periodic grid
    nz = case.grid.z.size
    dz = float(case.grid.z[1] - case.grid.z[0])
    ik = slope_multiplier(ky.ravel(), nz, dz)[:, None]
    if skew and nz % 2 == 0:
        # GKX drops the z-Nyquist derivative of the k_y = 0 row inside the
        # derivative, before the B^{1/2} factor; ``view`` can only do it afterwards.
        ik[0, :, nz // 2] = 0.0

    def d_plain(h: np.ndarray) -> np.ndarray:
        return case.gradpar * np.fft.ifft(ik * np.fft.fft(h, axis=-1), axis=-1)

    def d_par(h: np.ndarray) -> np.ndarray:
        if skew:  # B^{1/2} d_par (B^{-1/2} h)
            return np.sqrt(B) * d_plain(h / np.sqrt(B))
        return d_plain(h)

    half = 0.5 if skew else 0.0  # the (1/2) b' streaming ladder moved into the mirror

    out = np.zeros_like(case.G)
    for s in range(case.G.shape[0]):
        Z, T = case.charge[s], case.temp[s]
        vth = math.sqrt(T / case.mass[s])
        rho2 = (T * case.mass[s]) / Z**2
        tz = T / Z  # tau_s / Z_s
        inv_Ln, inv_LT = case.fprim[s], case.tprim[s]
        J = laguerre_coefficients(rho2 * kperp2, Nl)

        def Jl(ell: int) -> np.ndarray | float:  # J_l = 0 outside 0 <= ell < N_l
            if ell == Nl and top == "analytic":
                return -J[Nl - 1] * rho2 * kperp2 / (2.0 * Nl)
            return J[ell] if 0 <= ell < Nl else 0.0

        def JB(ell: int) -> np.ndarray | float:  # J_l + J_{ell-1}
            return Jl(ell) + Jl(ell - 1)

        # (4.8): H = G + (Z/tau) J phi d_m0 - (Z v/tau) J A d_m1 + (J_l + J_{ell-1}) dB/B d_m0
        H = case.G[s].copy()
        for ell in range(Nl):
            H[ell, 0] += f("H_phi") * Z / T * J[ell] * case.phi
            if Nm > 1:
                H[ell, 1] -= f("H_apar") * Z * vth / T * J[ell] * case.apar
            H[ell, 0] += (
                f("H_bpar_l") * Jl(ell) + f("H_bpar_lm1") * Jl(ell - 1)
            ) * case.bpar

        def h(ell: int, m: int) -> np.ndarray:
            return (
                H[ell, m] if 0 <= ell < Nl and 0 <= m < Nm else np.zeros_like(H[0, 0])
            )

        def h_stream(ell: int, m: int) -> np.ndarray:
            if closure == "field_beyond_Nm" and Nm == 1 and m == 1 and 0 <= ell < Nl:
                return (
                    -Z * vth / T * J[ell] * case.apar
                )  # (4.8) at m = 1, G_{ell,1} = 0
            return h(ell, m)

        for ell in range(Nl):
            for m in range(Nm):
                lhs = 0.0  # everything of (4.9) except dG/dt, on the left-hand side
                if "streaming" in on:  # (4.9) second term
                    lhs = lhs + vth * d_par(
                        f("stream")
                        * (
                            f("stream_m_up") * math.sqrt(m + 1) * h_stream(ell, m + 1)
                            + f("stream_m_down") * math.sqrt(m) * h_stream(ell, m - 1)
                        )
                    )
                if "mirror" in on:  # (4.9) third term
                    lhs = lhs + vth * bgrad * (
                        -f("mirror_l_mp1")
                        * (ell + 1 - half)
                        * math.sqrt(m + 1)
                        * h(ell, m + 1)
                        - f("mirror_lm1_mp1")
                        * ell
                        * math.sqrt(m + 1)
                        * h(ell - 1, m + 1)
                        + f("mirror_l_mm1")
                        * (ell + half)
                        * math.sqrt(m)
                        * h(ell, m - 1)
                        + f("mirror_lp1_mm1")
                        * (ell + 1)
                        * math.sqrt(m)
                        * h(ell + 1, m - 1)
                    )
                if "curvature" in on:  # (4.9) fourth term
                    lhs = lhs + 1j * tz * w_kappa * (
                        f("curv_up") * math.sqrt((m + 1) * (m + 2)) * h(ell, m + 2)
                        + f("curv_diag") * (2 * m + 1) * h(ell, m)
                        + f("curv_down") * math.sqrt(m * (m - 1)) * h(ell, m - 2)
                    )
                if "gradb" in on:  # (4.9) fifth term
                    lhs = lhs + 1j * tz * w_gradb * (
                        f("gradb_up") * (ell + 1) * h(ell + 1, m)
                        + f("gradb_diag") * (2 * ell + 1) * h(ell, m)
                        + f("gradb_down") * ell * h(ell - 1, m)
                    )
                rhs = -lhs
                if "diamagnetic" in on:  # (4.12), i omega_* = i k_y
                    iw = 1j * ky
                    if m == 0:
                        rhs = (
                            rhs
                            + iw
                            * (
                                f("d0_phi_n") * inv_Ln * Jl(ell)
                                + inv_LT
                                * (
                                    f("d0_phi_T_lm1") * ell * Jl(ell - 1)
                                    + f("d0_phi_T_l") * 2 * ell * Jl(ell)
                                    + f("d0_phi_T_lp1") * (ell + 1) * Jl(ell + 1)
                                )
                            )
                            * case.phi
                            + iw
                            * tz
                            * (
                                inv_Ln
                                * (
                                    f("d0_bpar_n_l") * Jl(ell)
                                    + f("d0_bpar_n_lm1") * Jl(ell - 1)
                                )
                                + inv_LT
                                * (
                                    f("d0_bpar_T_lm2") * ell * Jl(ell - 2)
                                    + f("d0_bpar_T_lm1") * 3 * ell * Jl(ell - 1)
                                    + f("d0_bpar_T_l") * (3 * ell + 1) * Jl(ell)
                                    + f("d0_bpar_T_lp1") * (ell + 1) * Jl(ell + 1)
                                )
                            )
                            * f("d0_bpar_tz")
                            * case.bpar
                        )
                    if m == 1:
                        rhs = (
                            rhs
                            - vth
                            * iw
                            * (
                                f("d1_apar_n") * inv_Ln * Jl(ell)
                                + inv_LT
                                * (
                                    f("d1_apar_T_lm1") * ell * Jl(ell - 1)
                                    + f("d1_apar_T_l") * (2 * ell + 1) * Jl(ell)
                                    + f("d1_apar_T_lp1") * (ell + 1) * Jl(ell + 1)
                                )
                            )
                            * case.apar
                        )
                    if m == 2:
                        rhs = rhs + (
                            f("d2_phi")
                            * iw
                            * inv_LT
                            * Jl(ell)
                            * case.phi
                            / math.sqrt(2)
                            + tz
                            * iw
                            * inv_LT
                            * (
                                f("d2_bpar_l") * Jl(ell)
                                + f("d2_bpar_lm1") * Jl(ell - 1)
                            )
                            * case.bpar
                            / math.sqrt(2)
                        )
                    if m == 3:
                        rhs = (
                            rhs
                            - f("d3_apar")
                            * vth
                            * math.sqrt(1.5)
                            * iw
                            * inv_LT
                            * Jl(ell)
                            * case.apar
                        )
                out[s, ell, m] = rhs
    return out


# --------------------------------------------------------------------------
# Comparison.
# --------------------------------------------------------------------------

# float32: 2.3e-6 measured on an AMD EPYC 7763 (1e-6 held on macOS only).
TOL = 1e-12 if X64 else 1e-5
TERMS = ("streaming", "mirror", "curvature", "gradb", "diamagnetic")


def view(case: Case, a: np.ndarray) -> np.ndarray:
    """The part of ``a`` where the paper's equation and GKX are comparable.

    Two restrictions, each with its own test below:

    * only the dealiased modes (``grid.dealias_mask``): GKX zeroes the rest of
      the linear operator, the paper's (4.9) is silent about the mask;
    * the ``z``-Nyquist component of the ``k_y = 0`` row is dropped: GKX sets
      the derivative of that one component to zero (it is self-conjugate), the
      literal (4.10) gives ``i k_nyq`` times it (``test_ky0_nyquist``).
    """

    out = np.where(
        np.asarray(case.grid.dealias_mask)[None, None, None, :, :, None], a, 0
    )
    nz = out.shape[-1]
    if nz % 2 == 0:
        alt = (-1.0) ** np.arange(nz)
        row = out[..., 0, :, :]
        out = out.copy()
        out[..., 0, :, :] = row - np.mean(row * alt, axis=-1, keepdims=True) * alt
    return out


def rel_err(case: Case, got: np.ndarray, ref: np.ndarray) -> float:
    got, ref = view(case, got), view(case, ref)
    scale = max(float(np.abs(ref).max()), float(np.abs(got).max()))
    return 0.0 if scale == 0.0 else float(np.abs(got - ref).max()) / scale


def lower_rows(case: Case, a: np.ndarray) -> np.ndarray:
    """Rows ``l < N_l - 1``: those that need no ``J_{N_l}``."""

    return a[:, : case.Nl - 1]


CASES = {
    "full": dict(Nl=3, Nm=6, species=2, em=True),
    "es": dict(Nl=3, Nm=6, species=1, em=False),
    "nl1_nm1": dict(Nl=1, Nm=1, species=1, em=True),
    "nl1_nm2": dict(Nl=1, Nm=2, species=2, em=True),
    "nl2_nm3": dict(Nl=2, Nm=3, species=1, em=True),
    "nl3_nm4": dict(Nl=3, Nm=4, species=2, em=True),
}


@pytest.fixture(scope="module", params=sorted(CASES))
def case(request: pytest.FixtureRequest) -> Case:
    return make_case(**CASES[request.param], seed=11)


def closure_of(case: Case) -> str:
    """GKX keeps the ``A_par`` part of ``H_{ell,1}`` in streaming at ``N_m = 1``."""

    return "field_beyond_Nm" if case.Nm == 1 else "paper"


@pytest.mark.parametrize("term", ["curvature", "gradb"])
def test_term_matches_the_paper(case: Case, term: str) -> None:
    """(4.9): curvature and grad-B, term by term (no ``|B|``-dependent split)."""

    ref = reference_rhs(case, (term,), closure=closure_of(case))
    assert rel_err(case, gkx_rhs(case, **{term: 1.0}), ref) < TOL


@pytest.mark.parametrize("term", ["streaming", "mirror"])
def test_term_follows_the_skew_symmetric_form(case: Case, term: str) -> None:
    """(4.9) streaming and mirror as the code discretises them at variable ``|B|``."""

    ref = reference_rhs(case, (term,), closure=closure_of(case), form="skew")
    assert rel_err(case, gkx_rhs(case, **{term: 1.0}), ref) < TOL


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("term", ["streaming", "mirror"])
def test_term_matches_the_paper_at_uniform_b(name: str, term: str) -> None:
    """At constant ``|B|`` (``b' = 0``) the split is the identity: the paper's form."""

    case = make_case(**CASES[name], seed=11, b_profile="uniform")
    ref = reference_rhs(case, (term,), closure=closure_of(case), form="paper")
    assert rel_err(case, gkx_rhs(case, **{term: 1.0}), ref) < TOL


@pytest.mark.parametrize("name", sorted(CASES))
def test_all_terms_match_the_paper_at_uniform_b(name: str) -> None:
    case = make_case(**CASES[name], seed=11, b_profile="uniform")
    got = gkx_rhs(case, **dict.fromkeys(TERMS, 1.0))
    ref = reference_rhs(
        case, TERMS, top="analytic", closure=closure_of(case), form="paper"
    )
    assert rel_err(case, got, ref) < TOL


@pytest.mark.xfail(
    strict=True,
    reason="at variable |B| GKX applies streaming as B^(1/2) d_par B^(-1/2) and the mirror "
    "term with same-ell coefficients ell + 1/2: each term differs from (4.9) as printed "
    "(only their sum agrees, in the continuum)",
)
@pytest.mark.parametrize("term", ["streaming", "mirror"])
def test_term_at_variable_b_follows_the_paper_literally(term: str) -> None:
    case = make_case(**CASES["full"], seed=11)
    ref = reference_rhs(case, (term,), form="paper")
    assert rel_err(case, gkx_rhs(case, **{term: 1.0}), ref) < TOL


def test_skew_form_coefficients_are_the_derived_ones() -> None:
    """The difference from the paper is exactly the half ladder, derived here.

    Streaming: ``vth [B^{1/2} d (B^{-1/2} L) - d L]`` with ``L`` the Hermite ladder
    of ``G``.  Mirror: ``-(+1/2) vth b' L`` on the left-hand side moved right,
    i.e. ``+1/2 b'`` times the ladder is added to the mirror coefficients of
    ``(ell, m+1)`` and ``(ell, m-1)`` (``ell + 1`` -> ``ell + 1/2`` and
    ``ell`` -> ``ell + 1/2``).  Fields are zero so ``H = G``.
    """

    base = make_case(**CASES["nl3_nm4"], seed=17)
    zero = np.zeros_like(base.phi)
    case = replace(base, phi=zero, apar=zero, bpar=zero)
    G = case.G
    nm = case.Nm
    Gp = np.concatenate([G[:, :, 1:], np.zeros_like(G[:, :, :1])], axis=2)
    Gm = np.concatenate([np.zeros_like(G[:, :, :1]), G[:, :, :-1]], axis=2)
    m = np.arange(nm)[None, None, :, None, None, None]
    ladder = np.sqrt(m + 1) * Gp + np.sqrt(m) * Gm
    vth = np.sqrt(case.temp / case.mass)[:, None, None, None, None, None]
    B = np.asarray(case.geom.bmag_profile)
    bgrad = np.asarray(case.geom.bgrad_profile)
    kz = 2 * np.pi * np.fft.fftfreq(B.size, d=float(case.grid.z[1] - case.grid.z[0]))

    ik = np.broadcast_to(1j * kz, (case.grid.ky.size, 1, B.size)).copy()
    ik[0, :, B.size // 2] = 0.0  # GKX drops the k_y = 0 z-Nyquist derivative

    def d(a: np.ndarray, mult: np.ndarray) -> np.ndarray:
        return case.gradpar * np.fft.ifft(mult * np.fft.fft(a, axis=-1), axis=-1)

    plain = d(ladder, 1j * kz)
    d_stream = -vth * (np.sqrt(B) * d(ladder / np.sqrt(B), ik) - plain)
    d_mirror = -0.5 * vth * bgrad * ladder
    for term, want in (("streaming", d_stream), ("mirror", d_mirror)):
        diff = gkx_rhs(case, **{term: 1.0}) - reference_rhs(case, (term,), form="paper")
        assert float(np.abs(view(case, diff)).max()) > 1e-2  # not the paper's form
        assert rel_err(case, diff, want) < TOL


def test_skew_form_is_the_papers_operator_in_the_continuum() -> None:
    """Streaming plus mirror agree with (4.9) as printed once ``|B|`` is smooth.

    ``|B|`` is a two-harmonic profile, ``b' = gradpar d ln B / dz`` is consistent
    with it, and the state has ``|k_z| <= 2`` (fields off).  Each term differs from the paper
    by an O(1) amount; their sum differs by the aliasing of ``B^{+-1/2}`` only,
    which falls geometrically with ``N_z`` (here to round-off).
    """

    spec = dict(Nl=3, Nm=4, species=1, em=False, seed=8, b_profile="smooth")
    errs, single = {}, {}
    for nz in (16, 32):
        base = make_case(**spec, Nz=nz)
        zero = np.zeros_like(
            base.phi
        )  # J_l(k_perp(z)) of random geometry is not smooth
        case = replace(base, phi=zero, apar=zero, bpar=zero)
        both = gkx_rhs(case, streaming=1.0, mirror=1.0)
        ref = reference_rhs(case, ("streaming", "mirror"), form="paper")
        errs[nz] = rel_err(case, both, ref)
        alone = gkx_rhs(case, mirror=1.0)
        single[nz] = rel_err(
            case, alone, reference_rhs(case, ("mirror",), form="paper")
        )
    assert min(single.values()) > 1e-2
    assert errs[32] < (1e-10 if X64 else 3e-6)  # float32 round-off floor
    assert errs[16] > 1e-5  # N_z = 16 still shows the aliasing of B^(-1/2)


@pytest.mark.xfail(
    strict=True,
    reason="at N_m = 1 GKX streams the A_par part of H_{ell,1}, which is not an evolved "
    "moment; the paper's (4.9) has no H_{ell,1} there",
)
def test_streaming_at_one_hermite_moment_follows_the_paper_literally() -> None:
    case = make_case(**CASES["nl1_nm1"], seed=11)
    ref = reference_rhs(case, ("streaming",))
    assert rel_err(case, gkx_rhs(case, streaming=1.0), ref) < TOL


def test_drive_matches_the_paper_below_the_top_row(case: Case) -> None:
    """(4.12) for ``l < N_l - 1``, all ``m``: no ``J_{N_l}`` enters there."""

    if case.Nl == 1:
        pytest.skip("no row below the top")
    got = gkx_rhs(case, diamagnetic=1.0)
    ref = reference_rhs(case, ("diamagnetic",))
    assert rel_err(case, lower_rows(case, got), lower_rows(case, ref)) < TOL


def test_drive_with_the_analytic_top_laguerre_coefficient(case: Case) -> None:
    """(4.12) on every row, with ``J_{N_l}`` analytic instead of zero.

    This is GKX's treatment (plan 7.1); the paper sets ``J_l = 0`` for
    ``l >= N_l`` (below 4.7).  The two differ only on the row ``l = N_l - 1``.
    """

    got = gkx_rhs(case, diamagnetic=1.0)
    ref = reference_rhs(case, ("diamagnetic",), top="analytic")
    assert rel_err(case, got, ref) < TOL


@pytest.mark.xfail(
    strict=True,
    reason="GKX uses the analytic J_{N_l} in the drive where the paper has J_l = 0 "
    "for ell >= N_l (plan step 2.21)",
)
def test_drive_top_row_follows_the_paper_literally() -> None:
    case = make_case(**CASES["full"], seed=11)
    got = gkx_rhs(case, diamagnetic=1.0)
    ref = reference_rhs(case, ("diamagnetic",))
    assert rel_err(case, got, ref) < TOL


def test_all_terms_together(case: Case) -> None:
    """(4.9) with (4.12): the assembled right-hand side, every term on."""

    got = gkx_rhs(case, **dict.fromkeys(TERMS, 1.0))
    ref = reference_rhs(case, TERMS, top="analytic", closure=closure_of(case))
    assert rel_err(case, got, ref) < TOL


def test_full_ky_layout_matches_too() -> None:
    """The two-sided ``k_y`` layout (negative ``k_y`` rows included)."""

    case = make_case(**CASES["full"], ky_layout="full", seed=5)
    assert np.asarray(case.grid.ky).min() < 0
    got = gkx_rhs(case, **dict.fromkeys(TERMS, 1.0))
    ref = reference_rhs(case, TERMS, top="analytic")
    assert rel_err(case, got, ref) < TOL


def test_zonal_row_has_no_drive_and_agrees() -> None:
    """``k_y = 0``: ``i omega_* = 0`` so the drive vanishes; the rest agrees."""

    case = make_case(**CASES["full"], seed=3)
    got = gkx_rhs(case, diamagnetic=1.0)
    assert float(np.abs(got[..., 0, :, :]).max()) == 0.0
    total = gkx_rhs(case, **dict.fromkeys(TERMS, 1.0))
    ref = reference_rhs(case, TERMS, top="analytic")
    row = (..., slice(0, 1), slice(None), slice(None))
    err = np.abs(view(case, total)[row] - view(case, ref)[row]).max()
    assert err < TOL * np.abs(ref).max()


def test_slope_of_a_real_field_at_the_z_nyquist_mode() -> None:
    """Keeping the ``+k_y`` convention at the z-Nyquist mode fixes its ``-k_y`` partner.

    ``cos(y + k z)`` and ``cos(y - k z)`` agree on the grid at the z-Nyquist
    wavenumber and have different slopes, so the samples do not choose a sign. The
    waves below have ``k_y > 0`` and ``k_z`` in ``[-nz/2, nz/2)``, the sign that
    (4.10) gives the ``k_y > 0`` rows. The field is real, so its ``k_y < 0`` rows
    follow. The slope is measured by eighth-order differences between points of a
    line 256 times finer than the solver grid. Its transform has to equal the
    multiplier times the transform of the function on every ``k_y`` row. One
    multiplier for both signs of ``k_y`` gives the ``k_y > 0`` rows and misses the
    ``k_y < 0`` rows: its slope is not a real field.
    """

    from gkx.operators.linear.streaming import grad_z_periodic

    ny, nx, nz, fine = 8, 4, 8, 256
    rng = np.random.default_rng(12)
    y = 2 * np.pi * np.arange(ny)[:, None, None] / ny
    x = 2 * np.pi * np.arange(nx)[None, :, None] / nx
    h = 2 * np.pi / (nz * fine)
    waves = [
        (m, n, k, *rng.uniform((0.5, 0.0), (1.5, 2 * np.pi)))
        for m in (1, 2, 3)
        for n in (-1, 0, 1)
        for k in range(-nz // 2, nz // 2)
    ]

    def field(z: np.ndarray) -> np.ndarray:
        return sum(a * np.cos(m * y + n * x + k * z + p) for m, n, k, a, p in waves)

    z = 2 * np.pi * np.arange(nz) / nz
    weights = {1: 4 / 5, 2: -1 / 5, 3: 4 / 105, 4: -1 / 280}
    slope = sum(w * (field(z + j * h) - field(z - j * h)) for j, w in weights.items())
    f, df = (np.fft.fft2(a, axes=(0, 1)) for a in (field(z), slope / h))

    def times(ik: np.ndarray) -> np.ndarray:
        return np.fft.ifft(ik[:, None] * np.fft.fft(f, axis=-1), axis=-1)

    ky = np.fft.fftfreq(ny, 1 / ny)
    size, dz = np.abs(df).max(), 2 * np.pi / nz
    right = times(slope_multiplier(ky, nz, dz))
    same_sign = times(np.tile(1j * np.fft.fftfreq(nz, 1 / nz), (ny, 1)))
    np.testing.assert_allclose(right, df, rtol=0, atol=1e-10 * size)
    np.testing.assert_allclose(
        np.asarray(grad_z_periodic(f, dz=dz, ny_full=ny)), df, rtol=0, atol=1e-10 * size
    )
    np.testing.assert_allclose(same_sign[ky > 0], df[ky > 0], rtol=0, atol=1e-10 * size)
    assert np.abs(same_sign[ky < 0] - df[ky < 0]).max() > 0.1 * size
    assert np.abs(np.fft.ifft2(same_sign, axes=(0, 1)).imag).max() > 0.01 * size / ny


def test_ky0_nyquist() -> None:
    """GKX zeroes the ``z``-Nyquist derivative on the ``k_y = 0`` row.

    The literal (4.10) multiplies that component by ``i k_nyq``; GKX removes it
    (``_real_fft_nyquist_derivative``: the sampled Nyquist cosine of a real row
    has zero slope).  The test pins the size of the disagreement as the
    alternating component of the paper's result, and that every other
    ``k_y`` row follows the paper's signed derivative.
    """

    case = make_case(**CASES["full"], seed=9, b_profile="uniform")
    got = gkx_rhs(case, streaming=1.0)
    ref = reference_rhs(case, ("streaming",), form="paper")
    mask = np.asarray(case.grid.dealias_mask)
    alt = (-1.0) ** np.arange(case.grid.z.size)
    nyq = np.mean(ref[..., 0, :, :] * alt, axis=-1, keepdims=True) * alt
    assert float(np.abs(nyq).max()) > 1e-2  # the paper's value is not small
    np.testing.assert_allclose(
        np.where(mask[0][None, None, None, :, None], got[..., 0, :, :], 0),
        np.where(mask[0][None, None, None, :, None], ref[..., 0, :, :] - nyq, 0),
        rtol=0,
        atol=TOL * np.abs(ref).max(),
    )
    rest = np.where(mask[None, None, None, 1:, :, None], got[..., 1:, :, :], 0)
    want = np.where(mask[None, None, None, 1:, :, None], ref[..., 1:, :, :], 0)
    np.testing.assert_allclose(rest, want, rtol=0, atol=TOL * np.abs(ref).max())


def test_outside_the_dealias_mask_gkx_is_not_the_paper() -> None:
    """Why the comparison is restricted to the 2/3-dealiased modes.

    The cache zeroes the drift arrays outside the mask, so curvature and grad-B
    vanish there; the other terms are not the paper's there either (their
    geometry-dependent ``J_l`` is built from a masked ``k_perp``).
    """

    case = make_case(**CASES["full"], seed=2)
    outside = ~np.asarray(case.grid.dealias_mask)
    assert outside.any()
    for term in ("curvature", "gradb"):
        got = gkx_rhs(case, **{term: 1.0})
        assert float(np.abs(got[..., outside, :]).max()) == 0.0
    got = gkx_rhs(case, mirror=1.0)
    ref = reference_rhs(case, ("mirror",))
    assert float(np.abs(got - ref)[..., outside, :].max()) > 1e-3


def test_entry_point_with_its_own_field_solve() -> None:
    """``assemble_rhs_cached`` (fields solved from ``G``) feeds the same operator."""

    case = make_case(**CASES["full"], seed=4)
    cdtype = jnp.complex128 if X64 else jnp.complex64
    rhs, fields = assemble_rhs_cached(
        jnp.asarray(case.G, cdtype),
        case.cache,
        case.params,
        terms=case.terms(**dict.fromkeys(TERMS, 1.0)),
        use_custom_vjp=False,
    )
    solved = replace(
        case,
        phi=np.asarray(fields.phi),
        apar=np.asarray(fields.apar),
        bpar=np.asarray(fields.bpar),
    )
    assert float(np.abs(solved.bpar).max()) > 0 and float(np.abs(solved.apar).max()) > 0
    ref = reference_rhs(solved, TERMS, top="analytic")
    assert rel_err(case, np.asarray(rhs), ref) < TOL


@pytest.mark.parametrize("fields", ["apar_only", "bpar_only", "phi_only"])
def test_each_field_alone(fields: str) -> None:
    """Every field's own coefficients are exercised alone (beta finite)."""

    base = make_case(**CASES["full"], seed=6)
    keep = {"apar_only": "apar", "bpar_only": "bpar", "phi_only": "phi"}[fields]
    zero = np.zeros_like(base.phi)
    case = replace(
        base,
        phi=base.phi if keep == "phi" else zero,
        apar=base.apar if keep == "apar" else zero,
        bpar=base.bpar if keep == "bpar" else zero,
    )
    got = gkx_rhs(case, **dict.fromkeys(TERMS, 1.0))
    ref = reference_rhs(case, TERMS, top="analytic")
    assert rel_err(case, got, ref) < TOL


@pytest.mark.parametrize("name", sorted(COEFFICIENTS))
def test_a_one_part_in_a_million_error_in_any_coefficient_is_seen(name: str) -> None:
    """Sensitivity: perturbing one coefficient class of the reference by 1e-6
    makes the comparison exceed the tolerance, so the match above is not vacuous.
    """

    if not X64:
        pytest.skip("1e-6 is at the float32 tolerance")
    case = make_case(**CASES["full"], seed=21)
    term = COEFFICIENTS[name]
    on = TERMS if term == "all" else (term,)
    got = gkx_rhs(case, **dict.fromkeys(on, 1.0))
    clean = rel_err(case, got, reference_rhs(case, on, top="analytic"))
    bad = rel_err(case, got, reference_rhs(case, on, {name: 1e-6}, top="analytic"))
    print(f"{name}: clean {clean:.2e}  perturbed {bad:.2e}")
    assert clean < TOL
    assert bad > 1e-9
