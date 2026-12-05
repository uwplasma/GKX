"""VMEC to ``*.eik.nc`` generation helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import importlib
import json
import os
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np
from scipy.interpolate import CubicSpline

from gkx.config import REFERENCE_ELECTRON_MASS
from gkx.geometry.backend_discovery import geometry_precision
from gkx.geometry.imported_vmec import (
    generate_vmec_eik_internal,
    internal_vmec_backend_available,
)
from gkx.compilation_cache import user_cache_directory
from gkx.geometry.flux_tube import NETCDF_LOCK
from gkx.config import RuntimeConfig

_REQUIRED_EIK_VARIABLES = ("theta", "bmag", "gradpar", "q", "shat", "zeta_plot")


@dataclass(frozen=True)
class VmecGeometryRequest:
    """VMEC geometry-generation contract."""

    vmec_file: str
    ntheta: int
    boundary: str
    y0: float
    x0: float | None
    jtwist: int | None
    beta: float
    alpha: float
    torflux: float
    npol: float
    npol_min: float | None
    isaxisym: bool
    which_crossing: int | None
    include_shear_variation: bool
    include_pressure_variation: bool
    betaprim: float | None
    z: tuple[float, ...]
    mass: tuple[float, ...]
    dens: tuple[float, ...]
    temp: tuple[float, ...]
    tprim: tuple[float, ...]
    fprim: tuple[float, ...]
    vnewk: tuple[float, ...]
    species_type: tuple[str, ...]


def _infer_vmec_npol(cfg: RuntimeConfig) -> float:
    if cfg.geometry.npol is not None:
        return float(cfg.geometry.npol)
    if cfg.grid.nperiod is not None:
        return float(2 * int(cfg.grid.nperiod) - 1)
    return 1.0


def _resolve_runtime_vmec_file(vmec_file: str) -> Path:
    """Resolve a runtime VMEC path with env/user expansion."""

    expanded = Path(os.path.expandvars(vmec_file)).expanduser()
    if expanded.is_absolute():
        return expanded.resolve()

    cwd_candidate = expanded.resolve()
    return cwd_candidate


def build_vmec_geometry_request(cfg: RuntimeConfig) -> VmecGeometryRequest:
    """Build a VMEC generation request from a runtime config."""

    if str(cfg.geometry.model).strip().lower() != "vmec":
        raise ValueError("geometry.model must be 'vmec' for VMEC geometry generation")

    if cfg.geometry.vmec_file is None:
        raise ValueError("geometry.vmec_file must be set for VMEC geometry generation")
    if cfg.geometry.torflux is None:
        raise ValueError("geometry.torflux must be set for VMEC geometry generation")

    beta = float(cfg.physics.beta)
    species = tuple(cfg.species)
    if not species:
        raise ValueError("RuntimeConfig.species must contain at least one species")

    y0 = (
        float(cfg.grid.y0)
        if cfg.grid.y0 is not None
        else float(cfg.grid.Ly) / (2.0 * math.pi)
    )
    # Match imported VMEC defaults: unless the user exposes an explicit VMEC x0 control,
    # leave x0 unset so the geometry helper chooses the flux-tube cut.
    x0 = None
    ntheta = int(cfg.grid.ntheta) if cfg.grid.ntheta is not None else int(cfg.grid.Nz)
    if ntheta < 2:
        raise ValueError("VMEC geometry generation requires ntheta >= 2")

    z = [float(sp.charge) for sp in species]
    mass = [float(sp.mass) for sp in species]
    dens = [float(sp.density) for sp in species]
    temp = [float(sp.temperature) for sp in species]
    tprim = [float(sp.tprim) for sp in species]
    fprim = [float(sp.fprim) for sp in species]
    vnewk = [float(sp.nu) for sp in species]
    species_type = ["electron" if float(sp.charge) < 0.0 else "ion" for sp in species]

    if cfg.physics.adiabatic_electrons and not any(val < 0.0 for val in z):
        z.append(-1.0)
        mass.append(REFERENCE_ELECTRON_MASS)
        dens.append(1.0)
        temp.append(1.0 / max(float(cfg.physics.tau_e), 1.0e-30))
        tprim.append(0.0)
        fprim.append(0.0)
        vnewk.append(0.0)
        species_type.append("electron")

    return VmecGeometryRequest(
        vmec_file=str(_resolve_runtime_vmec_file(cfg.geometry.vmec_file)),
        ntheta=ntheta,
        boundary=str(cfg.grid.boundary),
        y0=y0,
        x0=x0,
        jtwist=cfg.grid.jtwist,
        beta=beta,
        alpha=float(cfg.geometry.alpha),
        torflux=float(cfg.geometry.torflux),
        npol=_infer_vmec_npol(cfg),
        npol_min=None
        if cfg.geometry.npol_min is None
        else float(cfg.geometry.npol_min),
        isaxisym=bool(cfg.geometry.isaxisym),
        which_crossing=cfg.geometry.which_crossing,
        include_shear_variation=bool(cfg.geometry.include_shear_variation),
        include_pressure_variation=bool(cfg.geometry.include_pressure_variation),
        betaprim=None
        if cfg.geometry.betaprim is None
        else float(cfg.geometry.betaprim),
        z=tuple(z),
        mass=tuple(mass),
        dens=tuple(dens),
        temp=tuple(temp),
        tprim=tuple(tprim),
        fprim=tuple(fprim),
        vnewk=tuple(vnewk),
        species_type=tuple(species_type),
    )


def default_vmec_eik_output_path(
    request: VmecGeometryRequest,
) -> Path:
    """Return a stable cache path for a VMEC-generated ``*.eik.nc`` file."""

    vmec_path = Path(request.vmec_file).expanduser().resolve()
    stat = vmec_path.stat()
    payload = {
        **asdict(request),
        "vmec_file": str(vmec_path),
        "vmec_size": stat.st_size,
        "vmec_mtime_ns": stat.st_mtime_ns,
    }
    digest = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    stem = vmec_path.stem.removeprefix("wout_")
    return user_cache_directory("vmec_eik") / f"{stem}_{digest}.eik.nc"


def _resolve_output_path(path: str | Path) -> Path:
    return Path(os.path.expandvars(str(path))).expanduser().resolve()


def _is_reusable_vmec_eik_cache(path: Path) -> bool:
    if not (path.exists() and path.is_file() and path.stat().st_size > 0):
        return False
    try:
        import netCDF4 as nc

        with nc.Dataset(path, "r") as ds:
            return all(name in ds.variables for name in _REQUIRED_EIK_VARIABLES)
    except Exception:
        return False


def generate_runtime_vmec_eik(
    cfg: RuntimeConfig,
    *,
    output_path: str | Path | None = None,
    force: bool = False,
) -> Path:
    """Generate or reuse an internal-backend ``*.eik.nc`` file from a runtime config."""

    with NETCDF_LOCK:  # the wout read, cache check and eik write all go through HDF5
        return _generate_runtime_vmec_eik(cfg, output_path, force)


def _generate_runtime_vmec_eik(
    cfg: RuntimeConfig, output_path: str | Path | None, force: bool
) -> Path:
    model = str(cfg.geometry.model).strip().lower()
    if model in {"desc", "gvec"}:
        wout = _convert_equilibrium(
            model, cfg.geometry.vmec_file, user_cache_directory("vmec_eik")
        )
        cfg = replace(
            cfg, geometry=replace(cfg.geometry, model="vmec", vmec_file=str(wout))
        )
    request = build_vmec_geometry_request(cfg)
    resolved_output = output_path
    default_cache_output = False
    if resolved_output is None and cfg.geometry.geometry_file is not None:
        resolved_output = cfg.geometry.geometry_file
    # An explicit geometry_file selects the generated VMEC geometry output.
    backend = str(cfg.geometry.geometry_backend).strip().lower()
    if not backend:
        backend = "auto"

    if backend not in {"auto", "internal"}:
        raise ValueError(
            f"Unknown geometry backend {cfg.geometry.geometry_backend!r}. "
            "Expected one of: 'auto', 'internal'."
        )

    if resolved_output is None:
        resolved_output = default_vmec_eik_output_path(request)
        default_cache_output = True
    resolved_path = _resolve_output_path(resolved_output)

    if (
        default_cache_output
        and not force
        and _is_reusable_vmec_eik_cache(resolved_path)
    ):
        return resolved_path

    with geometry_precision():
        if not internal_vmec_backend_available():
            raise RuntimeError(
                "Internal VMEC geometry backend dependencies are missing. Install "
                "JAX plus booz_xform_jax, or provide a booz_xform-compatible shim."
            )
        return generate_vmec_eik_internal(output_path=resolved_path, request=request)


# Default EIK request template. This is a geometry default rather than report
# machinery, so it stays in the package even though the parity report builders
# that consumed it were removed from scripts/.
_VMEC_EIK_DEFAULT_REQUEST: dict[str, object] = {
    "y0": 10.0,
    "x0": None,
    "jtwist": None,
    "beta": 0.0,
    "npol": 1.0,
    "npol_min": None,
    "isaxisym": False,
    "which_crossing": None,
    "betaprim": None,
    "z": (1.0, -1.0),
    "mass": (1.0, 2.7e-4),
    "dens": (1.0, 1.0),
    "temp": (1.0, 1.0),
    "tprim": (3.0, 0.0),
    "fprim": (1.0, 0.0),
    "vnewk": (0.0, 0.0),
    "species_type": ("ion", "electron"),
}


# ---- DESC and GVEC equilibria as VMEC wout files ----
# A DESC or GVEC equilibrium is sampled on flux surfaces in VMEC's angles, Fourier
# analysed and written as a stellarator-symmetric wout, so every coefficient downstream
# comes from the VMEC code path. DESC is read natively; gvec is imported when selected.


def _modes(mpol: int, ntor: int, nfp: int) -> tuple[np.ndarray, np.ndarray]:
    mn = [(m, n) for m in range(mpol) for n in range(0 if m == 0 else -ntor, ntor + 1)]
    return np.array([m for m, _ in mn], float), np.array(
        [n * nfp for _, n in mn], float
    )


def write_wout(
    path: str | Path,
    *,
    nfp: int,
    mpol: int,
    ntor: int,
    ns: int,
    sample: Callable[..., dict[str, np.ndarray]],
    iota: Callable[[np.ndarray], np.ndarray],
    pres: Callable[[np.ndarray], np.ndarray],
    phiedge: float,
    aminor: float,
    raxis: float,
) -> Path:
    """Write a stellarator-symmetric wout from a surface sampler.

    ``sample(fields, s, theta, zeta)`` returns the requested fields among R, Z,
    lam (theta* - theta), B, Bu, Bv (covariant components) on the tensor grid
    (s, theta, zeta) for the VMEC angles theta and zeta (zeta in [0, 2 pi / nfp)).
    """

    import netCDF4 as nc

    mpol, ntor = int(mpol), int(ntor)
    mn_b, nn_b = 2 * mpol, 2 * ntor
    xm, xn = _modes(mpol, ntor, nfp)
    xmq, xnq = _modes(mn_b, nn_b, nfp)
    nth, nze = 2 * mn_b + 2, 2 * nn_b + 2
    th = np.linspace(0.0, 2.0 * np.pi, nth, endpoint=False)
    ze = np.linspace(0.0, 2.0 * np.pi / nfp, nze, endpoint=False)
    s_full = np.linspace(0.0, 1.0, ns)
    s_half = 0.5 * (s_full[:-1] + s_full[1:])
    T, Z_ = np.meshgrid(th, ze, indexing="ij")

    def angle(m: np.ndarray, n: np.ndarray) -> np.ndarray:
        return m[None, :] * T.ravel()[:, None] - n[None, :] * Z_.ravel()[:, None]

    pc = np.linalg.pinv(np.cos(angle(xm, xn)))
    ps = np.linalg.pinv(np.sin(angle(xm, xn)))
    pcq = np.linalg.pinv(np.cos(angle(xmq, xnq)))

    full = sample(("R", "Z"), s_full[1:], th, ze)
    half = sample(("lam", "B", "Bu", "Bv"), s_half, th, ze)

    def coef(a: np.ndarray, p: np.ndarray) -> np.ndarray:
        return np.asarray(a).reshape(a.shape[0], -1) @ p.T

    rmnc, zmns = coef(full["R"], pc), coef(full["Z"], ps)
    rmnc = np.vstack([np.zeros(len(xm)), rmnc])
    zmns = np.vstack([np.zeros(len(xm)), zmns])
    lmns = np.vstack([np.zeros(len(xm)), coef(half["lam"], ps)])
    bmnc = np.vstack([np.zeros(len(xmq)), coef(half["B"], pcq)])
    bu = np.vstack([np.zeros(len(xmq)), coef(half["Bu"], pcq)])
    bv = np.vstack([np.zeros(len(xmq)), coef(half["Bv"], pcq)])
    # Axis: extrapolate the m=0 harmonics linearly in rho = sqrt(s) from two surfaces.
    r1, r2 = np.sqrt(s_full[1]), np.sqrt(s_full[2])
    for a in (rmnc, zmns):
        a[0] = a[1] - (a[2] - a[1]) * r1 / (r2 - r1)
        a[0, xm > 0] = 0.0

    out = Path(path)
    with nc.Dataset(out, "w") as d:
        d.createDimension("radius", ns)
        d.createDimension("mn_mode", len(xm))
        d.createDimension("mn_mode_nyq", len(xmq))
        d.createDimension("n_tor", ntor + 1)

        def put(name: str, value, dims: tuple[str, ...] = (), dt: str = "f8") -> None:
            d.createVariable(name, dt, dims)[:] = value

        for k, v in dict(
            nfp=nfp,
            ns=ns,
            mpol=mpol,
            ntor=ntor,
            mnmax=len(xm),
            mnmax_nyq=len(xmq),
            lasym__logical__=0,
        ).items():
            put(k, v, dt="i4")
        put("xm", xm, ("mn_mode",))
        put("xn", xn, ("mn_mode",))
        put("xm_nyq", xmq, ("mn_mode_nyq",))
        put("xn_nyq", xnq, ("mn_mode_nyq",))
        for name, a in (("rmnc", rmnc), ("zmns", zmns), ("lmns", lmns)):
            put(name, a, ("radius", "mn_mode"))
        for name, a in (("bmnc", bmnc), ("bsubumnc", bu), ("bsubvmnc", bv)):
            put(name, a, ("radius", "mn_mode_nyq"))
        for name, a in (
            ("iotas", np.r_[0.0, iota(s_half)]),
            ("pres", np.r_[0.0, pres(s_half)]),
            ("phi", phiedge * s_full),
            ("phipf", np.full(ns, phiedge / (2 * np.pi))),
            ("chi", np.zeros(ns)),
        ):
            put(name, a, ("radius",))
        put("Aminor_p", aminor)
        put(
            "raxis_cc",
            raxis * np.ones(ntor + 1) * (np.arange(ntor + 1) == 0),
            ("n_tor",),
        )
    return out


def _cached(
    path: Path, kind: str, convert: Callable[[Path], Path], cache: Path
) -> Path:
    # "2": DESC files are read natively since this tag; older cached wouts are stale
    digest = hashlib.sha256(kind.encode() + b"2" + path.read_bytes()).hexdigest()[:12]
    out = cache / f"{path.stem}_{kind}_{digest}.wout.nc"
    if not out.exists():
        cache.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(".tmp.nc")
        convert(tmp)
        os.replace(tmp, out)
    return out


# ---- DESC equilibria, read natively (netCDF4 opens DESC's HDF5 output) ----
# DESC (Dudt and Kolemen, Phys. Plasmas 27, 102513 (2020); Panici et al., J. Plasma
# Phys. 89, 955890303 (2023)) stores R, Z and lambda as Fourier-Zernike series in
# (rho, theta, zeta): modes (l, m, n) multiply R_l^|m|(rho) cos|m|theta (sin for m < 0)
# and cos|n| NFP zeta (sin for n < 0), with zeta = phi and theta* = theta + lambda.
# A saved object is an HDF5 group per attribute, ``__class__`` naming its class; an
# in-memory object carries the same attributes, so one accessor reads both.
MU0 = 4.0e-7 * np.pi
# Flux surfaces of a converted wout, for every reader: the QA flux tube is converged at
# 64 (32 and 128 agree to 2e-3); 16 is up to 10x worse near the axis (gds2 at s = 0.1).
WOUT_SURFACES = 64
_DESC_PROFILES = "iota current pressure electron_density electron_temperature \
ion_temperature ion_density atomic_number".split()  # unpacked in this order


def _desc_get(node, name: str):
    if isinstance(node, nc.Dataset):  # a netCDF4 Group is a Dataset
        if name in node.groups:
            return node.groups[name]
        if name not in node.variables:
            return None
        value = node.variables[name][...]
        if isinstance(value, str):
            return None if value == "None" else value
        return np.asarray(value)
    return getattr(node, name, None)


def _desc_kind(node) -> str:
    if isinstance(node, nc.Dataset):  # files before DESC 0.4.13 carry no __class__
        cls = node.variables.get("__class__")
        return "" if cls is None else str(cls[...]).rsplit(".", 1)[-1]
    return type(node).__name__


def _desc_profile(node):
    """Radial profile f(rho) of a DESC profile object; None when the slot is empty."""

    if node is None:
        return None
    kind, p = _desc_kind(node), np.asarray(_desc_get(node, "_params"), float)
    if kind == "PowerSeriesProfile":
        powers = np.asarray(_desc_get(_desc_get(node, "_basis"), "_modes"))[:, 0]
        return lambda r: np.asarray(r)[..., None] ** powers @ p
    if kind == "SplineProfile" and str(_desc_get(node, "_method")) == "cubic2":
        # interpax "cubic2" is the not-a-knot C2 spline, extrapolated: scipy's default
        return CubicSpline(np.asarray(_desc_get(node, "_knots"), float), p)
    if kind == "TwoPowerProfile":
        return lambda r: p[0] * (1 - np.asarray(r) ** p[1]) ** p[2]
    if kind == "SplineProfile":
        raise ValueError(
            f"DESC SplineProfile(method={str(_desc_get(node, '_method'))!r}) is not "
            "supported; refit it with method='cubic2'"
        )
    raise ValueError(
        f"DESC {kind} profiles are not supported; refit the profile as a "
        "PowerSeriesProfile, SplineProfile(method='cubic2') or TwoPowerProfile"
    )


def read_desc(source, index: int = -1) -> SimpleNamespace:
    """Coefficients and profiles of a DESC ``Equilibrium``.

    ``source`` is a DESC output file (``.h5``, written by DESC 0.4.13 to 0.17.4) or an
    in-memory ``Equilibrium``/``EquilibriaFamily``; ``index`` picks the family member.
    The coefficients are float64 NumPy arrays whatever the JAX precision.
    """

    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        if path.is_dir():
            raise IsADirectoryError(f"{path} is a directory, not a DESC .h5 file")
        try:
            root = nc.Dataset(path, "r")
        except OSError as err:
            if not path.exists():
                raise FileNotFoundError(f"DESC file {path} does not exist") from err
            raise ValueError(f"{path} is not a DESC output (an HDF5 .h5 file)") from err
        with root:
            return read_desc(root, index)
    node = source
    if _desc_kind(node) == "EquilibriaFamily":
        family = _desc_get(node, "_equilibria")
        if isinstance(family, nc.Dataset):
            family = [family.groups[k] for k in sorted(family.groups, key=int)]
        node = list(family)[index]
    kind = _desc_kind(node) or "no __class__"
    if kind != "Equilibrium":
        raise ValueError(
            f"not a DESC Equilibrium or EquilibriaFamily ({kind}); files from DESC "
            "0.4.13 on are read"
        )
    get = [_desc_profile(_desc_get(node, "_" + k)) for k in _DESC_PROFILES]
    iota, current, pressure, ne, te, ti, ni, zeff = get
    if pressure is None and ne and te and ti and (ni or zeff):
        ni = ni or (lambda r: ne(r) / zeff(r))  # DESC's "p", T in eV

        def pressure(r):
            return 1.602176634e-19 * (ne(r) * te(r) + ni(r) * ti(r))

    if (iota is None and current is None) or pressure is None:
        raise ValueError(
            "the DESC equilibrium needs an iota or current profile and a pressure "
            "or kinetic (ne, Te, Ti, Zeff) profile"
        )

    def series(x: str):
        modes = _desc_get(_desc_get(node, f"_{x}_basis"), "_modes")
        return np.asarray(modes, int), np.asarray(
            _desc_get(node, f"_{x}_lmn"), np.float64
        )

    return SimpleNamespace(
        nfp=int(_desc_get(node, "_NFP")),
        psi=float(_desc_get(node, "_Psi")),
        sym=bool(_desc_get(node, "_sym")),
        M=int(_desc_get(node, "_M")),
        N=int(_desc_get(node, "_N")),
        series={x: series(x) for x in "RZL"},
        iota=iota,
        current=current,
        pressure=pressure,
    )


def _zernike_radial(ell, m, rho):
    """``(-1)^k rho^a P_k^(a, 0)(1 - 2 rho^2)``, a = abs(m), k = (l - a)/2, 1 at rho = 1
    (DESC ``zernike_radial``); Jacobi three-term recurrence, stable to L ~ 50."""

    a, k = np.abs(m), (ell - np.abs(m)) // 2
    x = 1.0 - 2.0 * rho[:, None] ** 2
    p0, p1 = jnp.ones_like(x), (a + 1) + (a + 2) * (x - 1) / 2
    out = jnp.where(k == 0, p0, p1)
    for j in range(2, int(k.max(initial=0)) + 1):
        t = 2 * j + a
        p0, p1 = (
            p1,
            (
                (t - 1) * (t * (t - 2) * x + a**2) * p1
                - 2 * (j + a - 1) * (j - 1) * t * p0
            )
            / (2 * j * (j + a) * (t - 2)),
        )
        out = jnp.where(k == j, p1, out)
    return (-1.0) ** k * rho[:, None] ** a * out


def _fourier(angle, m, d: int = 0):
    """d-th derivative of cos(m x) (m >= 0) or sin(-m x) (m < 0)."""

    shift = (m >= 0) * np.pi / 2 + d * np.pi / 2
    return np.abs(m) ** d * np.sin(np.abs(m) * np.asarray(angle)[:, None] + shift)


def _desc_series(series, rho, th, ze, nfp: int) -> dict[str, jnp.ndarray]:
    """A Fourier-Zernike series and its rho, theta, zeta derivatives on a tensor grid."""

    modes, coef = series
    ell, m, n = modes.T
    c, c_r = jax.jvp(
        lambda r: coef * _zernike_radial(ell, m, r), (rho,), (jnp.ones_like(rho),)
    )
    ft, fz = _fourier(th, m), _fourier(ze, n * nfp)

    def ev(cc, a, b):
        return jnp.einsum("sk,tk,zk->stz", cc, a, b)

    return dict(
        x=ev(c, ft, fz),
        r=ev(c_r, ft, fz),
        t=ev(c, _fourier(th, m, 1), fz),
        z=ev(c, ft, _fourier(ze, n * nfp, 1)),
    )


def desc_iota(eq: SimpleNamespace, rho) -> jnp.ndarray:
    """iota(rho), or from the enclosed toroidal current I(rho) [A]: the surface average
    of B_theta is mu0 I / 2 pi, linear in iota (DESC's ``iota``, PR #556)."""

    rho = jnp.asarray(rho, float)
    if eq.iota is not None:
        return jnp.asarray(eq.iota(np.asarray(rho)))
    th = np.linspace(
        0.0, 2.0 * np.pi, 4 * eq.M + 32, endpoint=False
    )  # 1/sqrt(g) is not band-limited
    ze = np.linspace(0.0, 2.0 * np.pi / eq.nfp, 4 * eq.N + 2, endpoint=False)
    f = desc_fields(eq, rho, th, ze, iota=jnp.zeros_like(rho))  # B_theta at iota = 0
    current = MU0 * jnp.asarray(eq.current(np.asarray(rho))) / (2.0 * np.pi)
    return (
        (current - f["B_t"].mean((1, 2)))
        / (f["g_tt"] / f["jac"]).mean((1, 2))
        / (eq.psi * rho / np.pi)
    )


def desc_fields(eq: SimpleNamespace, rho, th, ze, iota=None) -> dict[str, jnp.ndarray]:
    """R, Z, lambda, sqrt(g), g_theta_theta, B_theta, B_zeta, ``|B|`` on (rho, theta, zeta).

    B = psi'(rho) [(iota - lambda_zeta) e_theta + (1 + lambda_theta) e_zeta] / sqrt(g),
    psi = Psi rho^2 / 2 pi, sqrt(g) = R (R_theta Z_rho - R_rho Z_theta). jax.numpy
    throughout, so ``jax.grad`` reaches the R, Z, lambda coefficients of ``eq``. The
    result has the session's JAX float type: float64 under ``jax_enable_x64`` (or
    ``geometry_precision()``), float32 otherwise; ``desc_to_wout`` is always float64.
    """

    rho = jnp.asarray(rho, float)
    R, Z, L = (_desc_series(eq.series[x], rho, th, ze, eq.nfp) for x in "RZL")
    jac = R["x"] * (R["t"] * Z["r"] - R["r"] * Z["t"])
    g_tt = R["t"] ** 2 + Z["t"] ** 2
    g_tz = R["t"] * R["z"] + Z["t"] * Z["z"]
    g_zz = R["z"] ** 2 + R["x"] ** 2 + Z["z"] ** 2
    iota = desc_iota(eq, rho) if iota is None else iota
    psi_r = (eq.psi * rho / np.pi)[:, None, None]
    b_t = psi_r * (iota[:, None, None] - L["z"]) / jac
    b_z = psi_r * (1.0 + L["t"]) / jac
    B_t, B_z = b_t * g_tt + b_z * g_tz, b_t * g_tz + b_z * g_zz
    B = jnp.sqrt(b_t * B_t + b_z * B_z)
    return dict(
        R=R["x"], Z=Z["x"], lam=L["x"], jac=jac, g_tt=g_tt, B_t=B_t, B_z=B_z, B=B
    )


def desc_to_wout(
    source, out: str | Path, *, ns: int = WOUT_SURFACES, index: int = -1
) -> Path:
    """Write a VMEC wout from a DESC file or in-memory ``Equilibrium`` (no DESC needed).

    Follows DESC's ``VMECIO.save``: VMEC's u = -theta for a right-handed DESC
    equilibrium (VMEC's Jacobian is negative), which flips the sign of lambda, B_u and
    iota; v = zeta = phi; phi(s) = Psi s. A left-handed one keeps u = theta and, its
    toroidal field being reversed, gets phi(s) = -Psi s.
    """

    with geometry_precision(), NETCDF_LOCK:  # float64; HDF5 is not thread-safe
        eq = read_desc(source, index)
        if not eq.sym:
            raise ValueError(
                "DESC geometry requires a stellarator-symmetric equilibrium: the VMEC "
                "flux-tube path reads the symmetric (cos R, sin Z) series only"
            )
        th = np.linspace(0.0, 2.0 * np.pi, 4 * eq.M + 4, endpoint=False)
        ze = np.linspace(0.0, 2.0 * np.pi / eq.nfp, 4 * eq.N + 2, endpoint=False)
        R, Z = (_desc_series(eq.series[x], jnp.ones(1), th, ze, eq.nfp) for x in "RZ")
        area = (
            2.0 * np.pi * float(jnp.mean(R["x"] * Z["t"]))
        )  # mean cross-section, rho = 1
        # sqrt(g) < 0 when theta turns counter-clockwise in (R, Z) (area > 0), as VMEC's u
        u = float(np.sign(area))  # theta = u * u_vmec

        iotas: dict[bytes, np.ndarray] = {}

        def iota_of(s):  # one desc_iota pass per surface set, shared by B and iotas
            key = np.asarray(s, float).tobytes()
            if key not in iotas:
                iotas[key] = np.asarray(desc_iota(eq, np.sqrt(s)))
            return iotas[key]

        def sample(fields, s, th_vmec, ze_vmec):
            iota = iota_of(s) if "B" in fields else np.zeros(np.size(s))
            f = desc_fields(eq, np.sqrt(s), u * np.asarray(th_vmec), ze_vmec, iota)
            f.update(lam=u * f["lam"], Bu=u * f["B_t"], Bv=f["B_z"])
            return {k: np.asarray(f[k]) for k in fields}

        axis = _desc_series(eq.series["R"], jnp.zeros(1), th, ze, eq.nfp)["x"]
        return write_wout(
            out,
            nfp=eq.nfp,
            mpol=eq.M + 1,
            ntor=eq.N,
            ns=ns,
            sample=sample,
            iota=lambda s: u * iota_of(s),
            pres=lambda s: eq.pressure(np.sqrt(s)),
            phiedge=-u * eq.psi,  # B_phi turns with the handedness at fixed Psi
            aminor=float(np.sqrt(abs(area) / np.pi)),
            raxis=float(jnp.mean(axis)),
        )


def gvec_to_wout(state_file: str | Path, out: str | Path, *, ns: int = 16) -> Path:
    """Write a wout from a GVEC state (``*State*.dat``) next to its ``parameter.ini``.

    GVEC runs with zeta = -phi, so the VMEC angle v is -zeta and the iota,
    covariant B_v and edge flux change sign.
    """

    import gvec

    state_file = Path(state_file)
    params = state_file.with_name("parameter.ini")
    if not params.exists():
        found = sorted(state_file.parent.glob("*.ini"))
        if len(found) != 1:
            raise ValueError(
                f"GVEC state {state_file.name} needs its parameter file: name it "
                f"parameter.ini (found {[p.name for p in found] or 'no .ini'})"
            )
        params = found[0]
    st = gvec.load_state(params, state_file)
    if [st.parameters.get(f"{k}_sin_cos") for k in ("X1", "X2", "LA")] != [
        "_cos_",
        "_sin_",
        "_sin_",
    ]:
        raise ValueError("GVEC geometry requires a stellarator-symmetric state")
    mpol, ntor = st.get_mn_max("X1")
    mpol += 1

    def sample(fields, s, th, ze):
        need = {"R": "X1", "Z": "X2", "lam": "LA", "B": "mod_B"}
        names = [need[f] for f in fields if f in need]
        if "Bu" in fields:
            names += ["B", "e_theta", "e_zeta"]
        ev = st.evaluate(*names, rho=np.sqrt(s), theta=th, zeta=-ze)
        out = {f: ev[need[f]].values for f in fields if f in need}
        if "Bu" in fields:
            out["Bu"] = (ev.B * ev.e_theta).sum("xyz").values
            out["Bv"] = -(ev.B * ev.e_zeta).sum("xyz").values
        return out

    def flux(name, sign=1.0):
        return lambda s: (
            sign * st.evaluate(name, rho=np.sqrt(s), theta=None, zeta=None)[name].values
        )

    th = np.linspace(0.0, 2.0 * np.pi, 400, endpoint=False)
    edge = st.evaluate(
        "X1",
        "X2",
        "dX1_dt",
        "dX2_dt",
        "Phi_edge",
        rho=np.array([1.0]),
        theta=th,
        zeta=np.zeros(1),
    )
    area = (
        abs(
            np.mean(
                edge.X1.values * edge.dX2_dt.values
                - edge.X2.values * edge.dX1_dt.values
            )
        )
        * np.pi
    )
    axis = st.evaluate("X1", rho=np.zeros(1), theta=np.zeros(1), zeta=np.zeros(1))
    return write_wout(
        out,
        nfp=st.nfp,
        mpol=mpol,
        ntor=ntor,
        ns=ns,
        sample=sample,
        iota=flux("iota", -1.0),
        pres=flux("p"),
        phiedge=-2.0 * np.pi * float(edge.Phi_edge),
        aminor=float(np.sqrt(area / np.pi)),
        raxis=float(axis.X1.values.item()),
    )


def _convert_equilibrium(
    model: str, path: str | Path | None, cache: Path, **kw
) -> Path:
    """Return a cached wout for a ``desc`` or ``gvec`` equilibrium file."""

    if path is None:
        raise ValueError(
            f"geometry.model = '{model}' requires an equilibrium file path"
        )
    src = Path(os.path.expandvars(str(path))).expanduser()

    kw.setdefault("ns", WOUT_SURFACES)

    def convert(out: Path) -> Path:
        with geometry_precision():  # float64 here; importing gvec also flips x64 on
            if model == "desc":  # read natively, DESC need not be installed
                return desc_to_wout(src, out, **kw)
            # ---- GVEC hook: a native GVEC reader replaces this import and call ----
            try:
                importlib.import_module(model)
            except ImportError as err:
                if err.name != model:  # raised inside the installed reader
                    raise
                raise ImportError(
                    f"Reading {src.name} needs the {model.upper()} reader: "
                    f'pip install "gkx[{model}]"'
                ) from err
            return gvec_to_wout(src, out, **kw)

    return _cached(src, model, convert, cache / "wout")
