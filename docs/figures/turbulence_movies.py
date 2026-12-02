"""Draw the README turbulence movies: tokamak, stellarator and mirror.

    python docs/figures/turbulence_movies.py

Each movie follows one nonlinear run from the linear phase to saturation. Left: the
non-zonal potential at the centre of the radial box, painted on the flux surface in
real space. Right: phi(x, y) at the outboard midplane (the mirror midplane). Below:
the ion heat flux against time. The colour scale of each frame is set by that frame.

Runs (laptop CPU, one at a time):
- tokamak, ``benchmarks/cases/cyclone_nonlinear_miller.toml`` (Cyclone, Miller,
  192x64x24, (Nl, Nm) = (4, 8)) to t = 400, about 30 minutes;
- stellarator, ``examples/04_nonlinear_stellarator/case_full.toml`` (QHS VMEC
  equilibrium, s = 0.64, 96x96x48, (4, 8)) to t = 300, about 25 minutes; needs the
  wout of example 04;
- mirror, ``examples/15_mirror/case_nonlinear.toml`` (mirror ratio 4, a/L_T = 6,
  48x48x16, (4, 8), an illustrative resolution) to t = 400, about 7 minutes.

Surfaces in 3D. The binormal box is repeated COPIES times around the surface for
display. Tokamak: the Miller surface R(theta), Z(theta) of the deck, revolved and cut
open; along the field line d zeta / d theta is proportional to 1 / (R^2 B), the
axisymmetric form at constant b.grad(theta) (I = R B_phi constant on the surface),
normalised to 2 pi q per poloidal turn, and alpha = zeta - zeta_line(theta) labels
the lines. Stellarator: the VMEC surface,
with alpha = theta* - iota zeta (iota signed, as in the wout); the straight-field-line
angle theta* of each simulated point is read off the VMEC line nearest to the
geometry's own R, Z. Mirror: the tube r(z) = rhoc sqrt(B(0) / B(z)) around the
straight axis, radius drawn MIRROR_RADIUS times larger, y wrapped once around the
azimuth.

Each run advances in legs. After a leg the potential is kept, the state is written as
a restart file and the next leg starts from it, as in example 12. The kept fields go
to ``outputs/turbulence_movies/*.npz``; delete them to rerun. The frames are written
as lossy animated WebP (``img2webp``) to ``docs/_static``.
"""

import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy.signal import resample

import gkx
from gkx.artifacts.figure_style import GKX_COLORS, figure_style
from gkx.artifacts.io import write_netcdf_restart_state
from gkx.artifacts.run_summary import potential_real_space
from gkx.diagnostics.saturation import assess_saturation
from gkx.geometry import MirrorGeometry
from gkx.geometry.core import apply_geometry_grid_defaults
from gkx.runtime import build_runtime_geometry

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("outputs/turbulence_movies")
STATIC = ROOT / "docs/_static"
TOKAMAK = ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml"
STELLARATOR = ROOT / "examples/04_nonlinear_stellarator/case_full.toml"
MIRROR = ROOT / "examples/15_mirror/case_nonlinear.toml"
TOKAMAK_TIMES = [*range(10, 100, 10), *range(100, 401, 20)]  # frame times, a/v_ti
STELLARATOR_TIMES = [*range(10, 100, 10), *range(100, 301, 20)]
MIRROR_TIMES = [*range(10, 61, 5), *range(80, 401, 40)]
COPIES = {"tokamak": 1, "stellarator": 2, "mirror": 1}  # binormal boxes per turn
MIRROR_RADIUS = 4.0  # display exaggeration of the mirror tube radius
WIDTH, TOP, TRACE = 760, 270, 110  # frame width, top-row and trace heights in px
SLOW = 100.0  # after this time every other leg is drawn
WEBP_QUALITY = 40
FRAME_MS = 450
STYLE = {
    "font.size": 8.5,
    "axes.titlesize": 9,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 100,
    "savefig.bbox": "standard",
}


def run_in_legs(case, times, cache):
    """Advance ``case`` to each time in ``times``; keep phi, Q(t) and the time."""

    if cache.exists():
        return dict(np.load(cache))
    ny = case.grid.Ny
    t_done, restart, t_trace, q_trace, phis = 0.0, None, [], [], []
    for t_end in times:
        leg = case.replace(
            time=replace(
                case.time,
                t_max=t_end - t_done,
                run_to="t_max",
                diagnostics_interval=1.0,
            )
        )
        if restart is not None:
            leg = leg.replace(init=replace(leg.init, init_file=str(restart.resolve())))
        result = gkx.solve(leg, return_state=True, show_progress=False)
        diag = result.diagnostics
        t_trace.append(t_done + np.asarray(diag.t))
        q_trace.append(
            np.asarray(diag.heat_flux_t).reshape(len(diag.t), -1).sum(axis=1)
        )
        phis.append(potential_real_space(np.asarray(result.fields.phi), ny_full=ny))
        restart = write_netcdf_restart_state(
            cache.with_suffix(".restart"), result.state, ny_full=ny
        )
        t_done = float(t_end)
        print(f"{cache.stem}: t = {t_done:g}, Q = {q_trace[-1][-1]:.3g}", flush=True)
    data = dict(
        times=np.asarray(times, float),
        t=np.concatenate(t_trace),
        q=np.concatenate(q_trace),
        phi=np.stack(phis).astype(np.float32),
    )
    np.savez_compressed(cache, **data)
    return data


def surface_points(wout, s, theta_star, zeta):
    """VMEC (R, Z) at flux label s, straight-field-line angle theta* and toroidal angle zeta."""

    ns = int(wout["ns"][:])
    full, half = np.linspace(0, 1, ns), (np.arange(ns) - 0.5) / (ns - 1)
    rmnc, zmns = (
        np.array([np.interp(s, full, c) for c in wout[k][:].T])
        for k in ("rmnc", "zmns")
    )
    lmns = np.array([np.interp(s, half[1:], c[1:]) for c in wout["lmns"][:].T])
    xm, xn = wout["xm"][:], wout["xn"][:]
    theta = np.array(theta_star, float)
    for _ in range(30):  # Newton for theta + lambda(theta, zeta) = theta*
        arg = theta[..., None] * xm - zeta[..., None] * xn
        theta -= (theta + np.sin(arg) @ lmns - theta_star) / (
            1 + np.cos(arg) @ (lmns * xm)
        )
    arg = theta[..., None] * xm - zeta[..., None] * xn
    return np.cos(arg) @ rmnc, np.sin(arg) @ zmns


def sample(slab, yf, zf, periodic_z):
    """Bilinear phi(y, z) at fractional indices; y periodic, z periodic or clipped."""

    ny, nz = slab.shape
    y0, z0 = np.floor(yf).astype(int), np.floor(zf).astype(int)
    wy, wz = yf - y0, zf - z0
    if not periodic_z:
        z0 = np.clip(z0, 0, nz - 2)
        wz = np.clip(zf - z0, 0.0, 1.0)
    y1, z1 = (y0 + 1) % ny, (z0 + 1) % nz
    y0, z0 = y0 % ny, z0 % nz
    return (1 - wy) * ((1 - wz) * slab[y0, z0] + wz * slab[y0, z1]) + wy * (
        (1 - wz) * slab[y1, z0] + wz * slab[y1, z1]
    )


def quads_of(P):
    """Quadrilaterals, shape (n, 4, 3), of a (n_a, n_b, 3) grid of points."""

    q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=2)
    return q.reshape(-1, 4, 3)


def render_surface(quads, values, shade, view, size, labels=()):
    """Draw quads coloured by ``values`` (NaN: grey context) in 3D, cropped to the ink."""

    colors = plt.get_cmap("RdBu_r")(0.5 + 0.5 * np.clip(values, -1, 1))
    colors[np.isnan(values)] = (0.86, 0.86, 0.86, 1.0)
    colors[:, :3] *= shade[:, None]
    fig = plt.figure(figsize=size, dpi=100)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.add_collection3d(Poly3DCollection(quads, facecolors=colors, linewidths=0))
    for xyz, text in labels:
        ax.text(*xyz, text, ha="center", fontsize=8, color="0.25")
    pts = quads.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=1.0)
    ax.set_axis_off()
    ax.view_init(*view)
    ax.set_proj_type("ortho")
    image = fig_image(fig)
    ink = np.asarray(image.convert("L")) < 250
    rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
    return image.crop((cols[0] - 3, rows[0] - 3, cols[-1] + 4, rows[-1] + 4))


def shading(quads, view):
    """Lambert-like brightness of each quad for a light along the view direction."""

    elev, azim = np.radians(view)
    eye = np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)]
    )
    normal = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    return 0.8 + 0.2 * np.abs(normal @ eye) / np.linalg.norm(normal, axis=1)


def fig_image(fig):
    """Rasterise and close a figure."""

    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def cut_panel(cut, extent, title, size):
    """phi(x, y) in the perpendicular plane, scaled by this frame."""

    fig, ax = plt.subplots(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    vmax = np.percentile(abs(cut), 99.5)
    ax.imshow(
        cut.T,
        origin="lower",
        cmap="RdBu_r",
        extent=(0, extent[0], 0, extent[1]),
        vmin=-vmax,
        vmax=vmax,
        interpolation="bilinear",
    )
    ax.set(xlabel=r"$x/\rho_i$", ylabel=r"$y/\rho_i$", title=title)
    ax.grid(False)
    fig.tight_layout(pad=0.4)
    return fig_image(fig)


def trace_panel(t, q, t_now, verdict, title):
    """Q(t) on a log axis: the whole run faint, the part up to ``t_now`` solid."""

    fig, ax = plt.subplots(figsize=(WIDTH / 100, TRACE / 100), dpi=100)
    ax.semilogy(t, q, color="0.82", lw=1.0)
    now = t <= t_now
    ax.semilogy(t[now], q[now], color=GKX_COLORS["blue"], lw=1.4)
    ax.plot(t[now][-1], q[now][-1], "o", color=GKX_COLORS["vermillion"], ms=5)
    if verdict.get("mean") is not None:
        ax.axvspan(
            verdict["window_tmin"], verdict["window_tmax"], color="0.93", zorder=0
        )
    ax.set(xlim=(0, t[-1]), ylim=(max(q.max() * 1e-6, q[q > 0].min()), q.max() * 2))
    ax.set_xlabel(r"$t\,v_{ti}/a$", labelpad=1)
    ax.set_ylabel(r"$Q_i/Q_{gB}$")
    ax.set_title(f"{title}    t = {t_now:.0f}", fontsize=8.5, loc="left")
    fig.tight_layout(pad=0.3)
    return fig_image(fig)


def movie(name, title, case, data, quads, yz, periodic_z, view, cut_title, **extra):
    """Compose and write one movie: 3D surface | phi(x, y), over the Q(t) trace.

    ``quads`` are coloured by phi at the fractional (y, z) indices ``yz``; the
    optional ``context`` quads are drawn grey and ``labels`` are (xyz, text) pairs.
    """

    grid = apply_geometry_grid_defaults(build_runtime_geometry(case), case.grid)
    extent = (grid.Lx, 2 * np.pi * grid.y0)
    verdict = assess_saturation(data["t"], data["q"], t_min=0.0)
    print(
        f"{name}: {verdict['status']}, Q = {verdict.get('mean')} +- {verdict.get('sem')}"
    )
    quads = np.concatenate([quads, extra.get("context", np.empty((0, 4, 3)))])
    shade = shading(quads, view)
    frames = []
    with tempfile.TemporaryDirectory() as tmp, figure_style(**STYLE):
        times = data["times"]
        shown = [i for i, t in enumerate(times) if t < SLOW or (len(times) - i) % 2]
        for i, t_now in zip(shown, times[shown]):
            phi = data["phi"][i]  # (x, y, z)
            slab = phi[phi.shape[0] // 2]  # (y, z) at the box centre in x
            slab = slab - slab.mean(axis=0)  # the fluctuation: drop the zonal part
            values = sample(slab, *yz, periodic_z) / np.percentile(abs(slab), 95)
            values = np.append(values, np.full(len(quads) - values.size, np.nan))
            surface = render_surface(
                quads, values, shade, view, (7.0, 4.2), extra.get("labels", ())
            )
            fit = min(TOP / surface.height, 0.62 * WIDTH / surface.width)
            surface = surface.resize(
                (round(surface.width * fit), round(surface.height * fit)),
                Image.LANCZOS,
            )
            cut = cut_panel(
                phi[:, :, phi.shape[2] // 2],
                extent,
                cut_title,
                (WIDTH - surface.width, TOP),
            )
            trace = trace_panel(data["t"], data["q"], t_now, verdict, title)
            frame = Image.new("RGB", (WIDTH, TOP + TRACE), "white")
            frame.paste(surface, (0, (TOP - surface.height) // 2))
            frame.paste(cut, (surface.width, 0))
            frame.paste(trace, (0, TOP))
            frames.append(Path(tmp) / f"{i:03d}.png")
            frame.save(frames[-1])
        out = STATIC / f"{name}_turbulence.webp"
        args = ["img2webp", "-loop", "0", "-lossy", "-q", str(WEBP_QUALITY), "-m", "6"]
        for i, frame in enumerate(frames):
            hold = 4 if i == len(frames) - 1 else 1
            args += ["-d", str(FRAME_MS * hold), str(frame)]
        subprocess.run([*args, "-o", str(out)], check=True, capture_output=True)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB)")


OUTPUT.mkdir(parents=True, exist_ok=True)
plt.switch_backend("Agg")

# ---- Tokamak: the Miller surface, cut open, around the field line ----
case = gkx.load(TOKAMAK)
data = run_in_legs(case, TOKAMAK_TIMES, OUTPUT / "tokamak.npz")
geometry = build_runtime_geometry(case)
nz = data["phi"].shape[-1]
theta = np.linspace(-np.pi, np.pi, 4 * nz, endpoint=False)  # the z grid, refined
R, Z, B = (
    resample(np.asarray(p, float), theta.size)
    for p in (
        geometry.cylindrical_R_profile,
        geometry.cylindrical_Z_profile,
        geometry.bmag_profile,
    )
)
weight = 1.0 / (R**2 * B)  # d zeta / d theta up to a constant
zeta_line = np.cumsum(weight) / weight.sum() * 2 * np.pi * geometry.q
zeta_line = np.append(zeta_line, zeta_line[0] + 2 * np.pi * geometry.q)
zeta_line -= zeta_line[theta.size // 2]  # zero at the outboard midplane
theta_c, zeta_c = np.meshgrid(
    np.append(theta, np.pi), np.linspace(0.2 * np.pi, 1.95 * np.pi, 240), indexing="ij"
)
Rc, Zc = np.append(R, R[0])[:, None], np.append(Z, Z[0])[:, None]
P = np.stack(np.broadcast_arrays(Rc * np.cos(zeta_c), Rc * np.sin(zeta_c), Zc), -1)
quads = quads_of(P)
alpha = zeta_c - zeta_line[:, None]
alpha, theta_c = (0.5 * (a[:-1, :-1] + a[1:, 1:]) for a in (alpha, theta_c))
period = 2 * np.pi / COPIES["tokamak"]
yz = (
    (np.mod(alpha, period) / period * case.grid.Ny).ravel(),
    ((theta_c + np.pi) / (2 * np.pi) * nz).ravel(),
)
movie(
    "tokamak",
    "Cyclone ITG, Miller geometry, adiabatic electrons",
    case,
    data,
    quads,
    yz,
    False,
    (28.0, -60.0),
    r"$\phi$, outboard midplane",
)

# ---- Stellarator: the VMEC surface around the simulated field line ----
case = gkx.load(STELLARATOR)
data = run_in_legs(case, STELLARATOR_TIMES, OUTPUT / "stellarator.npz")
geometry = build_runtime_geometry(case)
wout = netCDF4.Dataset(case.geometry.vmec_file)
s = case.geometry.torflux
iota = float(np.interp(s, np.linspace(0, 1, int(wout["ns"][:])), wout["iotaf"][:]))
# theta* of each simulated point: the nearest point of the VMEC line alpha = 0.
nz = data["phi"].shape[-1]
guess = np.asarray(geometry.theta, float)[: nz + 1] * geometry.theta_scale
line = np.linspace(guess[0] - 0.5, guess[-1] + 0.5, 8001)
Rl, Zl = surface_points(wout, s, line, line / iota)
theta_star = np.array(
    [
        line[np.argmin(np.hypot(Rl - r, Zl - z) + 1e3 * (abs(line - g) > 0.3))]
        for r, z, g in zip(
            np.asarray(geometry.cylindrical_R_profile)[: nz + 1],
            np.asarray(geometry.cylindrical_Z_profile)[: nz + 1],
            guess,
        )
    ]
)
zeta = theta_star / iota
alpha, zeta = np.meshgrid(
    np.linspace(-np.pi, np.pi, COPIES["stellarator"] * case.grid.Ny + 1),
    zeta,
    indexing="ij",
)
R, Z = surface_points(wout, s, alpha + iota * zeta, zeta)
quads = quads_of(np.stack([R * np.cos(zeta), R * np.sin(zeta), Z], -1))
rest = np.linspace(zeta.max(), zeta.min() + 2 * np.pi, 160)
alpha_r, rest = np.meshgrid(np.linspace(-np.pi, np.pi, 97), rest, indexing="ij")
R, Z = surface_points(wout, s, alpha_r + iota * rest, rest)
context = quads_of(np.stack([R * np.cos(rest), R * np.sin(rest), Z], -1))
ia, iz = np.meshgrid(np.arange(alpha.shape[0] - 1), np.arange(nz), indexing="ij")
yz = ((ia % case.grid.Ny + 0.5).ravel(), iz.ravel().astype(float))
movie(
    "stellarator",
    "QHS stellarator ITG, VMEC geometry, adiabatic electrons",
    case,
    data,
    quads,
    yz,
    False,
    (50.0, -20.0),
    r"$\phi$, outboard midplane",
    context=context,
)

# ---- Mirror: the flux tube r(z) around the straight axis ----
case = gkx.load(MIRROR)
data = run_in_legs(case, MIRROR_TIMES, OUTPUT / "mirror.npz")
nz = data["phi"].shape[-1]
z = np.linspace(-np.pi, np.pi, 8 * nz + 1)
bmag = np.asarray(MirrorGeometry.from_config(case.geometry).bmag(z))
radius = MIRROR_RADIUS * case.geometry.rhoc * np.sqrt(bmag.min() / bmag)
angle, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 97), z, indexing="ij")
P = np.stack(
    [radius * np.cos(angle), radius * np.sin(angle), case.geometry.z0 * zz], -1
)
quads = quads_of(P[:, :, [2, 0, 1]])  # the axis along x on screen
yz = (
    (0.5 * (angle[:-1, :-1] + angle[1:, 1:]) / (2 * np.pi) * case.grid.Ny).ravel(),
    ((0.5 * (zz[:-1, :-1] + zz[1:, 1:]) + np.pi) / (2 * np.pi) * nz).ravel(),
)
movie(
    "mirror",
    r"Mirror ratio 4, $a/L_T$ = 6, $\nu$ = 0.05, adiabatic electrons (illustrative)",
    case,
    data,
    quads,
    yz,
    True,
    (20.0, -70.0),
    r"$\phi$, midplane",
    labels=[
        ((z * case.geometry.z0, 0.0, 1.2 * radius.max()), text)
        for z, text in ((-2.9, "throat"), (0.0, "midplane"), (2.9, "throat"))
    ],
)
