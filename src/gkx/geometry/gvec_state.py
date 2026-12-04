"""GVEC state files (``*_State_*.dat``) read and evaluated without GVEC.

GVEC writes its solution as ASCII (``WriteStateToASCII`` in src/restart/restart.F90 of
gitlab.mpcdf.mpg.de/gvec-group/gvec, read back by src/readstate/readstate.F90) in one
layout from release 0.1.0 to 1.5.1: the radial grid; for X1, X2 and lambda the radial
basis (B-splines of degree p and continuity p - 1, or discontinuous Lagrange
polynomials on Chebyshev-Lobatto nodes, src/base/sbase.F90) and one row
(m, n, coefficients) per Fourier mode sin/cos(m theta - n zeta), n carrying the
field-period factor (src/base/fbase.F90); then rho, Phi, chi, iota, p at the
interpolation points of the X1 radial basis; then a_minor, r_major, volume.

Only the default map is read (which_hmap = 1, src/hmap/hmap_RZ.F90): X1 = R, X2 = Z and
x = (R cos zeta, -R sin zeta, Z), so the toroidal angle is phi = -zeta. Its state file
is complete on its own; ``parameter.ini`` is not read. The field follows GVEC's
python/gvec/quantities.py: B = (iota - d_zeta lambda) Phi' / J e_theta
+ (1 + d_theta lambda) Phi' / J e_zeta, J = R (R_rho Z_theta - R_theta Z_rho).
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Any

import jax.numpy as jnp
import numpy as np
from scipy.interpolate import BSpline

from gkx.geometry.backend_discovery import geometry_precision

_HEADERS = (
    "MHD3D Solution",
    "grid: nElems",
    "grid: sp",
    "global: nfp",
    "X1_base",
    "X2_base",
    "LA_base",
    "X1:",
    "X2:",
    "LA:",
    "at X1_base IP",
    "a_minor",
)
_HMAPS = {3: "periodic cylinder", 10: "knot", 20: "Frenet frame", 21: "axis frame"}


@dataclass(frozen=True)
class GvecField:
    """One of X1, X2, LA: radial basis, Fourier modes and coefficients (basis, mode)."""

    deg: int
    cont: int
    m: np.ndarray
    n: np.ndarray
    sin: np.ndarray
    coef: Any


@dataclass(frozen=True)
class GvecState:
    path: Path
    nfp: int
    sp: np.ndarray
    X1: GvecField
    X2: GvecField
    LA: GvecField
    profiles: np.ndarray  # at the X1 interpolation points: rho, Phi, chi, iota, p
    a_minor: float


def gvec_state_file(path: str | Path) -> Path:
    """The state file itself, or the last ``*_State_*.dat`` of a run directory."""

    path = Path(path).expanduser()
    if path.is_dir():
        found = sorted(path.glob("*_State_*.dat"))
        if not found:
            raise FileNotFoundError(f"no GVEC state (*_State_*.dat) in {path}")
        return found[-1]
    if not path.exists():
        raise FileNotFoundError(f"GVEC state {path} does not exist")
    return path


def _numbers(lines: list[str]) -> np.ndarray:
    # Fortran drops the E of three-digit exponents (0.1-100); D marks double precision.
    tokens = re.split(r"[,\s]+", " ".join(lines).upper().replace("D", "E").strip())
    return np.array([float(re.sub(r"(\d)([+-]\d{3})$", r"\1E\2", t)) for t in tokens])


def read_gvec_state(path: str | Path) -> GvecState:
    """Parse a GVEC state file; a run directory gives its last state."""

    path = gvec_state_file(path)
    blocks: list[tuple[str, list[str]]] = []
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("##"):
            blocks.append((line[2:].strip(), []))
        elif line.strip() and blocks:
            blocks[-1][1].append(line)
    heads = [h for h, _ in blocks]
    if len(heads) != len(_HEADERS) or not all(map(str.startswith, heads, _HEADERS)):
        raise ValueError(
            f"{path.name} is not a GVEC state file (the layout of GVEC 0.1 to 1.5)"
        )
    num = [_numbers(rows) for _, rows in blocks]
    n_el, sp = int(num[1][0]), num[2]
    nfp, hmap = int(num[3][0]), int(num[3][4])
    if hmap != 1:
        raise ValueError(
            f"{path.name} uses GVEC's {_HMAPS.get(hmap, str(hmap))} map (which_hmap = "
            f"{hmap}); GKX reads which_hmap = 1 (X1 = R, X2 = Z, cylindrical)"
        )
    fields = {}
    for k, name in enumerate(("X1", "X2", "LA")):
        nbase, deg, cont, modes, sin_cos, _ = (int(v) for v in num[4 + k])
        if (cont, nbase) not in ((deg - 1, n_el + deg), (-1, (deg + 1) * n_el)):
            raise ValueError(f"{path.name}: {name} radial basis is not GVEC's")
        if sin_cos != (2 if name == "X1" else 1):
            raise ValueError(
                f"{path.name} is not stellarator symmetric; GKX reads states with X1 "
                "in cosines and X2, lambda in sines"
            )
        rows = num[7 + k].reshape(modes, nbase + 2)
        m, n = rows[:, 0].astype(int), rows[:, 1].astype(int)
        fields[name] = GvecField(
            deg, cont, m, n, np.full(modes, sin_cos == 1), rows[:, 2:].T
        )
    return GvecState(
        path,
        nfp,
        sp,
        fields["X1"],
        fields["X2"],
        fields["LA"],
        num[10].reshape(-1, 5),
        float(num[11][0]),
    )


def _radial(sp: np.ndarray, f: GvecField, rho: Any, nu: int = 0) -> np.ndarray:
    """Radial basis functions (or their nu-th rho derivative) at rho: (rho, basis)."""

    rho = np.asarray(rho, float)
    if f.cont == f.deg - 1:  # clamped B-splines on the breaks sp
        t = np.r_[[sp[0]] * f.deg, sp, [sp[-1]] * f.deg]
        spline = BSpline(t, np.eye(len(t) - f.deg - 1), f.deg)
        return (spline.derivative(nu) if nu else spline)(rho)
    # Discontinuous: Lagrange polynomials on Chebyshev-Lobatto nodes of each element.
    e = np.clip(np.searchsorted(sp, rho, side="right") - 1, 0, len(sp) - 2)
    h = np.diff(sp)[e]
    nodes = -np.cos(np.pi * np.arange(f.deg + 1) / max(f.deg, 1)) * (f.deg > 0)
    power = np.linalg.inv(np.vander(nodes, increasing=True))  # L_j = sum_k P[k, j] x^k
    poly = np.polynomial.polynomial
    local = poly.polyval(2 * (rho - sp[e]) / h - 1, poly.polyder(power, nu)).T
    out = np.zeros((rho.size, (f.deg + 1) * (len(sp) - 1)))
    cols = e[:, None] * (f.deg + 1) + np.arange(f.deg + 1)
    np.put_along_axis(out, cols, local * (2 / h[:, None]) ** nu, axis=1)
    return out


def _profile(st: GvecState, col: int, rho: Any, nu: int = 0) -> np.ndarray:
    """Profile column (1 Phi, 3 iota, 4 p) interpolated in the X1 radial basis."""

    ip = st.profiles
    coef = ip[:, col]
    if st.X1.cont >= 0:  # Greville interpolation; Lagrange DOFs are the values
        coef = np.linalg.solve(_radial(st.sp, st.X1, ip[:, 0]), coef)
    return _radial(st.sp, st.X1, np.atleast_1d(rho), nu) @ coef


def _field(st: GvecState, f: GvecField, rho, theta, zeta) -> tuple[Any, ...]:
    """f, d_rho f, d_theta f, d_zeta f on the tensor grid (rho, theta, zeta)."""

    a = f.m * theta[:, None, None] - f.n * zeta[None, :, None]
    base = np.where(f.sin, np.sin(a), np.cos(a))
    d_a = np.where(f.sin, np.cos(a), -np.sin(a))
    c = jnp.asarray(f.coef)
    v, v_r = (jnp.asarray(_radial(st.sp, f, rho, nu)) @ c for nu in (0, 1))

    def on(x, y):
        return jnp.einsum("rk,tzk->rtz", x, y)

    return on(v, base), on(v_r, base), on(v, d_a * f.m), on(v, -d_a * f.n)


def evaluate_gvec_state(st: GvecState, rho, theta, zeta) -> dict[str, Any]:
    """GVEC quantities, by GVEC's names, on the tensor grid (rho, theta, zeta) in
    GVEC's angles. JAX arrays, differentiable in the coefficients of ``st``."""

    rho, theta, zeta = (np.atleast_1d(np.asarray(x, float)) for x in (rho, theta, zeta))
    R, R_r, R_t, R_z = _field(st, st.X1, rho, theta, zeta)
    Z, Z_r, Z_t, Z_z = _field(st, st.X2, rho, theta, zeta)
    lam, _, lam_t, lam_z = _field(st, st.LA, rho, theta, zeta)
    iota = _profile(st, 3, rho)[:, None, None]
    dphi = _profile(st, 1, rho, 1)[:, None, None]
    jac = R * (R_r * Z_t - R_t * Z_r)
    b_t, b_z = (iota - lam_z) * dphi / jac, (1 + lam_t) * dphi / jac
    g_tt, g_tz = R_t**2 + Z_t**2, R_t * R_z + Z_t * Z_z
    g_zz = R_z**2 + Z_z**2 + R**2
    cov_t, cov_z = b_t * g_tt + b_z * g_tz, b_t * g_tz + b_z * g_zz
    return dict(
        X1=R,
        X2=Z,
        LA=lam,
        Jac=jac,
        g_tt=g_tt,
        g_tz=g_tz,
        g_zz=g_zz,
        B_contra_t=b_t,
        B_contra_z=b_z,
        B_theta=cov_t,
        B_zeta=cov_z,
        mod_B=jnp.sqrt(b_t * cov_t + b_z * cov_z),
    )


def gvec_to_wout(source: Any, out: str | Path, *, ns: int | None = None) -> Path:
    """Write a wout from a GVEC state: its file, its run directory, or an in-memory
    ``gvec.State`` (duck-typed: its ``statefile`` is read).

    VMEC's angles are u = theta and v = phi = -zeta, so iota, B_v and the edge flux
    change sign; VMEC's Phi is 2 pi times GVEC's. GVEC stops on a left-handed state; one
    with J < 0 everywhere is read with u = -theta (lambda and B_u change sign, iota and
    the flux keep GVEC's), the rule of DESC's VMECIO.save, so both give VMEC's J < 0.
    """

    from gkx.geometry.vmec_eik import WOUT_SURFACES, write_wout

    if not isinstance(source, (str, os.PathLike)):
        if getattr(source, "statefile", None) is None:
            raise ValueError("the GVEC state has no state file yet: call its save()")
        source = source.statefile
    st = read_gvec_state(os.fspath(source))
    th = np.linspace(0.0, 2 * np.pi, 16, endpoint=False)
    jac = np.asarray(evaluate_gvec_state(st, [0.25, 0.5, 1.0], th, th / st.nfp)["Jac"])
    if not (np.all(jac > 0) or np.all(jac < 0)):
        raise ValueError(f"{st.path.name}: the Jacobian changes sign")
    u = float(np.sign(jac.flat[0]))  # theta = u * u_vmec

    def sample(fields, s, th, ze):
        ev = evaluate_gvec_state(st, np.sqrt(s), u * np.asarray(th), -np.asarray(ze))
        ev = {k: np.asarray(v) for k, v in ev.items()}
        if not np.all(u * ev["Jac"] > 0):
            raise ValueError(f"{st.path.name}: the Jacobian changes sign")
        got = dict(R=ev["X1"], Z=ev["X2"], lam=u * ev["LA"], B=ev["mod_B"])
        got.update(Bu=u * ev["B_theta"], Bv=-ev["B_zeta"])
        return {k: got[k] for k in fields}

    def profile(col: int, sign: float = 1.0):
        return lambda s: sign * _profile(st, col, np.sqrt(s))

    fields = (st.X1, st.X2, st.LA)  # lambda may carry more modes than R and Z
    axis = (st.X1.m == 0) & (st.X1.n == 0)
    with geometry_precision():
        return write_wout(
            out,
            nfp=st.nfp,
            mpol=max(int(f.m.max()) for f in fields) + 1,
            ntor=max(int(np.abs(f.n).max()) for f in fields) // st.nfp,
            ns=WOUT_SURFACES if ns is None else ns,
            sample=sample,
            iota=profile(3, -u),
            pres=profile(4),
            phiedge=-u * 2.0 * np.pi * float(_profile(st, 1, 1.0)[0]),
            aminor=st.a_minor,
            raxis=float((_radial(st.sp, st.X1, [0.0]) @ st.X1.coef[:, axis])[0, 0]),
        )
