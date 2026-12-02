"""Draw the README turbulence movies from two GKX runs.

    python docs/figures/turbulence_movies.py

Tokamak: ``benchmarks/cases/cyclone_nonlinear_miller.toml`` (Cyclone, Miller,
adiabatic electrons, 192x64x24, (Nl, Nm) = (4, 8)) to t = 400, drawn as phi(x, y)
at the outboard midplane beside the ion heat flux. Stellarator:
``examples/04_nonlinear_stellarator/case_full.toml`` (HSX-like QHS VMEC
equilibrium, s = 0.64, 96x96x48) to t = 300, drawn as the non-zonal phi at the
box centre in x, painted on the flux surface along the simulated line: zeta
follows the line and the field-line label alpha = theta* - iota zeta spans the
surface, with the binormal box repeated COPIES times. Needs the wout of example
04 and ``img2webp``. About 30 + 25 minutes on a laptop CPU, 5 GB of memory.

Each run advances in legs. After a leg the potential is kept, the state is
written as a restart file and the next leg starts from it, as in example 12.
The kept fields go to ``outputs/turbulence_movies/*.npz``; delete them to rerun.
The frames are written as lossy animated WebP to ``docs/_static``.
"""

import subprocess
import tempfile
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import netCDF4
import numpy as np

import gkx
from gkx.artifacts.figure_style import GKX_COLORS, figure_style
from gkx.artifacts.io import write_netcdf_restart_state
from gkx.artifacts.run_summary import potential_real_space
from gkx.diagnostics.saturation import assess_saturation
from gkx.runtime import build_runtime_geometry
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("outputs/turbulence_movies")
STATIC = ROOT / "docs/_static"
TOKAMAK = ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml"
STELLARATOR = ROOT / "examples/04_nonlinear_stellarator/case_full.toml"
TOKAMAK_TIMES = [*range(10, 100, 10), *range(100, 401, 20)]  # frame times, a/v_ti
STELLARATOR_TIMES = [*range(10, 100, 10), *range(100, 301, 20)]
COPIES = 2  # copies of the binormal box drawn around the surface
WEBP_QUALITY = 55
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


def write_webp(frames, out):
    """Encode PNG frames as a looping lossy WebP; hold the last frame longer."""

    args = ["img2webp", "-loop", "0", "-lossy", "-q", str(WEBP_QUALITY), "-m", "6"]
    for i, frame in enumerate(frames):
        args += ["-d", str(FRAME_MS * (4 if i == len(frames) - 1 else 1)), str(frame)]
    subprocess.run([*args, "-o", str(out)], check=True, capture_output=True)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} kB)")


def flux_panel(ax, t, q, t_now, verdict):
    """Q(t) on a log axis: the whole run faint, the part up to ``t_now`` solid."""

    ax.semilogy(t, q, color="0.82", lw=1.0)
    now = t <= t_now
    ax.semilogy(t[now], q[now], color=GKX_COLORS["blue"], lw=1.4)
    ax.plot(t[now][-1], q[now][-1], "o", color=GKX_COLORS["vermillion"], ms=5)
    if verdict.get("mean") is not None:
        ax.axvspan(
            verdict["window_tmin"], verdict["window_tmax"], color="0.93", zorder=0
        )
        ax.text(
            verdict["window_tmin"] + 4,
            q.max() * 1.3,
            "averaging window",
            fontsize=8,
            color="0.35",
            va="top",
        )
    ax.set(xlim=(0, t[-1]), ylim=(max(q.max() * 1e-7, q[q > 0].min()), q.max() * 2))
    ax.set_xlabel(r"$t\,v_{ti}/a$")
    ax.set_ylabel(r"ion heat flux $Q_i/Q_{gB}$")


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


OUTPUT.mkdir(parents=True, exist_ok=True)
plt.switch_backend("Agg")

# ---- Tokamak: phi(x, y) at the outboard midplane and Q(t) ----
case = gkx.load(TOKAMAK)
tok = run_in_legs(case, TOKAMAK_TIMES, OUTPUT / "tokamak.npz")
verdict = assess_saturation(tok["t"], tok["q"], t_min=0.0)
print(
    f"tokamak saturation: {verdict['status']}, Q = {verdict.get('mean')} +- {verdict.get('sem')}"
)
lx, ly = case.grid.Lx, 2 * np.pi * case.grid.y0
with tempfile.TemporaryDirectory() as tmp, figure_style(**STYLE):
    frames = []
    for i, t_now in enumerate(tok["times"]):
        cut = tok["phi"][i][:, :, tok["phi"].shape[-1] // 2]
        fig, (a, b) = plt.subplots(
            1,
            2,
            figsize=(7.2, 3.0),
            gridspec_kw=dict(width_ratios=(1.0, 1.25)),
            dpi=100,
        )
        a.imshow(
            cut.T,
            origin="lower",
            cmap="RdBu_r",
            extent=(0, lx, 0, ly),
            aspect="equal",
            vmin=-np.percentile(abs(cut), 99.5),
            vmax=np.percentile(abs(cut), 99.5),
            interpolation="bilinear",
        )
        a.set(xlabel=r"$x/\rho_i$", ylabel=r"$y/\rho_i$")
        a.grid(False)
        a.set_title(r"$\phi$ at the outboard midplane", fontsize=8.5)
        flux_panel(b, tok["t"], tok["q"], t_now, verdict)
        b.set_title(f"Cyclone ITG    t = {t_now:.0f}", fontsize=8.5)
        fig.tight_layout()
        frames.append(Path(tmp) / f"{i:03d}.png")
        fig.savefig(frames[-1])
        plt.close(fig)
    write_webp(frames, STATIC / "tokamak_turbulence.webp")

# ---- Stellarator: phi on the flux surface around the simulated field line ----
case = gkx.load(STELLARATOR)
stel = run_in_legs(case, STELLARATOR_TIMES, OUTPUT / "stellarator.npz")
verdict = assess_saturation(stel["t"], stel["q"], t_min=0.0)
print(
    f"stellarator saturation: {verdict['status']}, Q = {verdict.get('mean')} +- {verdict.get('sem')}"
)
# Surface points (alpha, zeta): zeta follows the simulated line, alpha = theta* - iota zeta.
wout = netCDF4.Dataset(case.geometry.vmec_file)
s = case.geometry.torflux
iota = float(np.interp(s, np.linspace(0, 1, int(wout["ns"][:])), wout["iotaf"][:]))
# The geometry stores the toroidal angle with the sign opposite to VMEC's zeta.
zeta = -np.asarray(build_runtime_geometry(case).toroidal_angle_profile, float)
alpha, zeta = np.meshgrid(
    np.linspace(-np.pi, np.pi, COPIES * case.grid.Ny + 1), zeta, indexing="ij"
)
R, Z = surface_points(wout, s, alpha + iota * zeta, zeta)
P = np.stack([R * np.cos(zeta), R * np.sin(zeta), Z], -1)
quads = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=2).reshape(
    -1, 4, 3
)
normal = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
elev, azim = 50.0, -20.0
view = np.array(
    [
        np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
        np.cos(np.radians(elev)) * np.sin(np.radians(azim)),
        np.sin(np.radians(elev)),
    ]
)
shade = 0.75 + 0.25 * np.abs(normal @ view) / np.linalg.norm(normal, axis=1)
lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
with tempfile.TemporaryDirectory() as tmp, figure_style(**STYLE):
    frames, crop = [], None
    for i, t_now in enumerate(stel["times"]):
        slab = stel["phi"][i][stel["phi"].shape[1] // 2]  # (y, z) at mid-x
        slab = slab - slab.mean(axis=0)  # the fluctuation: drop the zonal part
        nz = quads.shape[0] // (COPIES * case.grid.Ny)
        slab = np.clip(slab[:, :nz] / np.percentile(abs(slab), 98), -1, 1)
        colors = plt.get_cmap("RdBu_r")(0.5 + 0.5 * np.tile(slab, (COPIES, 1)).ravel())
        colors[:, :3] *= shade[:, None]
        fig = plt.figure(figsize=(9.0, 6.0), dpi=100)
        ax = fig.add_subplot(projection="3d")
        ax.add_collection3d(Poly3DCollection(quads, facecolors=colors, linewidths=0))
        ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
        ax.set_box_aspect(hi - lo, zoom=1.0)
        ax.set_axis_off()
        ax.view_init(elev=elev, azim=azim)
        fig.savefig(Path(tmp) / "tube.png")
        plt.close(fig)
        fig, b = plt.subplots(figsize=(6.4, 1.4), dpi=100)
        flux_panel(b, stel["t"], stel["q"], t_now, verdict)
        b.set_ylabel(r"$Q_i/Q_{gB}$")
        b.set_title(
            f"QHS stellarator, $\\phi$ on the flux surface    t = {t_now:.0f}",
            fontsize=8.5,
        )
        fig.tight_layout()
        fig.savefig(Path(tmp) / "flux.png")
        plt.close(fig)
        tube, flux = (
            Image.open(Path(tmp) / "tube.png"),
            Image.open(Path(tmp) / "flux.png"),
        )
        if crop is None:  # one crop for every frame, from the first
            ink = np.asarray(tube.convert("L")) < 250
            rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
            crop = (cols[0] - 4, rows[0] - 4, cols[-1] + 4, rows[-1] + 4)
        tube = tube.crop(crop)
        tube = tube.resize(
            (flux.width, round(tube.height * flux.width / tube.width)), Image.LANCZOS
        )
        frame = Image.new("RGB", (tube.width, flux.height + tube.height), "white")
        frame.paste(tube.convert("RGB"), (0, 0))
        frame.paste(flux.convert("RGB"), (0, tube.height))
        frames.append(Path(tmp) / f"{i:03d}.png")
        frame.save(frames[-1])
    write_webp(frames, STATIC / "stellarator_turbulence.webp")
