"""Draw the README movies: models side by side for a tokamak, stellarators and a mirror.

    python docs/figures/turbulence_movies.py

One movie per configuration family, one column per run, every column on the same
flux-tube box and clock, the heat flux of each run below. Turbulence panels show
the potential divided by its own rms, smoothed over three frames: on the flux
surface in real space (the non-zonal part at the centre of the radial box), or
phi(x, y) at the outboard midplane (the mirror midplane).

- Tokamak: Cyclone ITG with Boltzmann electrons
  (``benchmarks/cases/cyclone_nonlinear_miller.toml``, 192x64x24, (Nl, Nm) =
  (4, 8)) and its ETG image, the same deck with the kinetic species' charge
  reversed and Boltzmann ions. By the ETG-ITG isomorphism
  (``tests/validation/benchmarks/test_etg_isomorphism.py``) the image is Cyclone
  ETG in units of rho_e and v_te with the same linear equations. The one
  difference is the zonal response: Boltzmann electrons respond to phi - <phi>,
  Boltzmann ions to the full phi, which screens the zonal flow. The heat flux is
  drawn on a symmetric-log axis, linear below 1, so a quiet spell with Q near
  zero stays visible. ``turbulence_loop.webp`` shows the saturated ITG run alone:
  phi at the outboard midplane and along the field line at the radial centre.
- Stellarators: the deck of ``examples/04_nonlinear_stellarator/case_full.toml``
  (s = 0.64, a/L_T = 3, a/L_n = 1, 96x96x48, (4, 8), one poloidal turn) on three
  VMEC equilibria of ``examples/vmec``: quasi-axisymmetric, quasi-helically
  symmetric and quasi-isodynamic.
- Mirror: ``examples/15_mirror/case_nonlinear.toml`` (periodic cell, mirror ratio
  4, 48x48x16, (4, 8), an illustrative resolution) beside the linear open line of
  ``examples/18_open_mirror/sheath.toml``: a k_perp = 0 density pulse at the
  midplane with absorbing and with sheath walls, on its own logarithmic clock.

Each nonlinear run advances in legs of one time unit. After a leg two slices of
phi are kept, the state is written as a restart file and the next leg starts
from it, as in example 12. ``MOVIES`` at the top selects the movies to draw. Kept data go to ``outputs/turbulence_movies/*.npz``;
delete them to rerun. On a laptop CPU at 8 threads the ITG run takes 52 minutes and
the ETG run 62, the open line about 8 minutes. The frames are written as lossy animated WebP
(``img2webp``) to ``docs/_static``.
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
from scipy.ndimage import uniform_filter1d

import gkx
from gkx.artifacts.figure_style import figure_style
from gkx.artifacts.io import write_netcdf_restart_state
from gkx.artifacts.run_summary import potential_real_space
from gkx.diagnostics.analysis import sokal_autocorrelation_time
from gkx.geometry import MirrorGeometry
from gkx.geometry.core import apply_geometry_grid_defaults
from gkx.runtime import build_runtime_geometry

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path("outputs/turbulence_movies")
STATIC = ROOT / "docs/_static"
MOVIES = ("tokamak", "stellarator", "mirror")  # drop a name to skip its runs
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
WIDTH, TRACE, HEAD = 760, 128, 30  # frame width, trace and header heights, px
FRAME_MS, WEBP_QUALITY = 100, 12
STYLE = {
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "savefig.dpi": 100,
    "savefig.bbox": "standard",
}


def run_in_legs(case, t_end, cache):
    """Advance ``case`` in legs of one time unit to ``t_end``; keep two phi slices and Q(t)."""

    if cache.exists():
        return dict(np.load(cache))
    ny = case.grid.Ny
    restart, t_trace, q_trace, slabs, cuts = None, [], [], [], []
    for t_done in range(int(t_end)):
        leg = case.replace(
            time=replace(case.time, t_max=1.0, run_to="t_max", diagnostics_interval=0.5)
        )
        if restart is not None:
            leg = leg.replace(init=replace(leg.init, init_file=str(restart.resolve())))
        result = gkx.solve(leg, return_state=True, show_progress=False)
        diag = result.diagnostics
        t_trace.append(t_done + np.asarray(diag.t))
        q_trace.append(
            np.asarray(diag.heat_flux_t).reshape(len(diag.t), -1).sum(axis=1)
        )
        phi = potential_real_space(np.asarray(result.fields.phi), ny_full=ny)
        slabs.append(phi[phi.shape[0] // 2])  # (y, z) at the box centre in x
        cuts.append(phi[:, :, phi.shape[2] // 2])  # (x, y) at the midplane
        restart = write_netcdf_restart_state(
            cache.with_suffix(".restart"), result.state, ny_full=ny
        )
        print(f"{cache.stem}: t = {t_done + 1}, Q = {q_trace[-1][-1]:.3g}", flush=True)
    data = dict(
        times=np.arange(1.0, t_end + 1.0),
        t=np.concatenate(t_trace),
        q=np.concatenate(q_trace),
        slab=np.stack(slabs).astype(np.float32),
        cut=np.stack(cuts).astype(np.float32),
    )
    np.savez_compressed(cache, **data)
    return data


def rms_units(series):
    """``series`` over its per-frame rms, the rms smoothed in log over three frames."""

    rms = np.sqrt(np.mean(series.reshape(len(series), -1) ** 2, axis=1))
    rms = np.exp(uniform_filter1d(np.log(rms), 3, mode="nearest"))
    return series / rms.reshape(-1, *[1] * (series.ndim - 1))


def fig_image(fig):
    """Rasterise and close a figure."""

    fig.canvas.draw()
    image = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)
    return image


def quads_of(P):
    """Quadrilaterals, shape (n, 4, 3), of a (n_a, n_b, 3) grid of points."""

    q = np.stack([P[:-1, :-1], P[1:, :-1], P[1:, 1:], P[:-1, 1:]], axis=2)
    return q.reshape(-1, 4, 3)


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


def surface_panel(column, i, size):
    """The non-zonal phi at the box centre on the 3D surface, fitted to ``size``.

    ``column["quads"]`` are coloured by phi at the fractional (y, z) indices
    ``column["yz"]``; quads past those are grey context. The ink box of the first
    frame crops every frame.
    """

    quads, view = column["quads"], column["view"]
    values = sample(column["slab"][i], *column["yz"], column["periodic_z"])
    values = np.append(values, np.full(len(quads) - values.size, np.nan))
    colors = plt.get_cmap("RdBu_r")(0.5 + 0.2 * np.clip(values, -2.5, 2.5))
    colors[np.isnan(values)] = (0.86, 0.86, 0.86, 1.0)
    elev, azim = np.radians(view)
    eye = [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)]
    normal = np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    colors[:, :3] *= (
        0.8 + 0.2 * abs(normal @ eye) / (np.linalg.norm(normal, axis=1) + 1e-12)
    )[:, None]
    fig = plt.figure(figsize=(7.0, 4.2), dpi=100)
    ax = fig.add_axes((0, 0, 1, 1), projection="3d")
    ax.add_collection3d(
        Poly3DCollection(quads, facecolors=colors, linewidths=0, antialiased=False)
    )
    lo, hi = quads.reshape(-1, 3).min(0), quads.reshape(-1, 3).max(0)
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), zlim=(lo[2], hi[2]))
    ax.set_box_aspect(hi - lo, zoom=1.0)
    ax.set_axis_off()
    ax.view_init(*view)
    ax.set_proj_type("ortho")
    image = fig_image(fig)
    if "crop" not in column:
        ink = np.asarray(image.convert("L")) < 250
        rows, cols = np.flatnonzero(ink.any(1)), np.flatnonzero(ink.any(0))
        column["crop"] = (cols[0] - 2, rows[0] - 2, cols[-1] + 3, rows[-1] + 3)
    image = image.crop(column["crop"])
    fit = min(size[0] / image.width, size[1] / image.height)
    image = image.resize(
        (round(image.width * fit), round(image.height * fit)), Image.LANCZOS
    )
    panel = Image.new("RGB", size, "white")
    panel.paste(image, ((size[0] - image.width) // 2, (size[1] - image.height) // 2))
    return panel


def cut_panel(column, i, size):
    """phi(x, y) at the midplane, zonal part included."""

    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax = fig.add_axes((42 / size[0], 36 / size[1], 1 - 50 / size[0], 1 - 42 / size[1]))
    ax.imshow(
        column["cut"][i].T,
        origin="lower",
        cmap="RdBu_r",
        extent=(0, column["extent"][0], 0, column["extent"][1]),
        vmin=-2.5,
        vmax=2.5,
        interpolation="bilinear",
        aspect="equal",
    )
    rho = column.get("rho", r"\rho_i")
    ax.set_xlabel(rf"$x/{rho}$", labelpad=1)
    ax.set_ylabel(rf"$y/{rho}$", labelpad=0)
    ax.grid(False)
    return fig_image(fig)


def flux_axes(ax, columns, t_now, t_end, ylabel, symlog=False):
    """Q(t) of the turbulence columns, solid up to ``t_now``.

    The axis is logarithmic, or with ``symlog`` linear below Q = 1 so that a
    flux through zero stays on the axis.
    """

    top = max(c["data"]["q"].max() for c in columns)
    if symlog:
        ax.set_yscale("symlog", linthresh=1.0, linscale=0.5)
        ax.set_yticks([1.0, 10.0, 100.0, 1000.0])
    else:
        ax.set_yscale("log")
    for column in columns:
        t, q = column["data"]["t"], column["data"]["q"]
        ax.plot(t, q, color=column["color"], lw=0.8, alpha=0.25)
        now = t <= t_now
        mean, error = column["mean"]
        label = column.get("label", f"{column['short']}: {mean:.3g} $\\pm$ {error:.2g}")
        ax.plot(t[now], q[now], color=column["color"], lw=1.3, label=label)
        ax.axvspan(*column["window"], color="0.95", zorder=0)
        ax.plot(t[now][-1], q[now][-1], "o", color=column["color"], ms=3.5)
    ax.set(xlim=(0, t_end), ylim=(-1.0, top * 3) if symlog else (top * 1e-5, top * 3))
    ax.set_xlabel(r"$t\,v_t/a$", labelpad=1)
    ax.set_ylabel(ylabel, labelpad=1)
    ax.legend(loc="lower right", frameon=False, ncol=len(columns), handlelength=1.2)
    ax.text(0.01, 0.86, f"t = {t_now:.0f}", transform=ax.transAxes, fontsize=8)


def trace_figure(span=0.62):
    """The trace strip: one axes of width ``span`` and the colour bar of phi."""

    fig = plt.figure(figsize=(WIDTH / 100, TRACE / 100), dpi=100)
    bar = fig.add_axes((0.8, 0.6, 0.17, 0.12))
    bar.imshow(
        np.linspace(-2.5, 2.5, 64)[None],
        cmap="RdBu_r",
        aspect="auto",
        extent=(-2.5, 2.5, 0, 1),
    )
    bar.set(yticks=[], xticks=[-2, 0, 2])
    bar.set_xlabel(r"$\phi/\phi_\mathrm{rms}$, each panel", labelpad=1)
    return fig, fig.add_axes((0.075, 0.33, span, 0.6))


def header(column, size):
    """The run of a column: a coloured title over a grey note."""

    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    title = dict(fontsize=8.5, color=column["color"], weight="bold")
    fig.text(0.5, 0.7, column["title"], ha="center", va="center", **title)
    fig.text(0.5, 0.22, column["note"], ha="center", va="center", fontsize=7, c="0.3")
    return fig_image(fig)


def movie(name, columns, heights, trace, frames, quality=WEBP_QUALITY):
    """Write ``docs/_static/<name>.webp``: per column a header over its panels.

    ``columns[k]["panels"]`` are drawers ``(column, i, size) -> image``, one per
    entry of ``heights``; ``trace(i)`` draws the strip below; ``frames`` are the
    data indices shown.
    """

    wide = WIDTH // len(columns)
    paths = []
    with tempfile.TemporaryDirectory() as tmp, figure_style(**STYLE):
        heads = [header(c, (wide, HEAD)) for c in columns]
        for n, i in enumerate(frames):
            frame = Image.new("RGB", (WIDTH, HEAD + sum(heights) + TRACE), "white")
            for k, column in enumerate(columns):
                frame.paste(heads[k], (k * wide, 0))
                top = HEAD
                for draw, height in zip(
                    column["panels"], column.get("heights", heights)
                ):
                    frame.paste(draw(column, i, (wide, height)), (k * wide, top))
                    top += height
            frame.paste(trace(i), (0, HEAD + sum(heights)))
            paths += ["-d", str(FRAME_MS * (20 if n == len(frames) - 1 else 1))]
            paths.append(str(Path(tmp) / f"{n:03d}.png"))
            frame.save(paths[-1])
        out = STATIC / f"{name}.webp"
        options = f"-loop 0 -kmax 1000 -lossy -q {quality} -m 6".split()
        subprocess.run(["img2webp", *options, *paths, "-o", str(out)], check=True)
    print(f"wrote {out}: {len(frames)} frames, {out.stat().st_size / 1024:.0f} kB")


def turbulence(columns, panels, t0):
    """Fill the colours, normalised slices, ``panels`` and mean Q over t >= t0.

    The error of the mean is sigma sqrt(2 tau / T), tau the Sokal integrated
    autocorrelation time of Q over the window of length T.
    """

    for column, color in zip(columns, COLORS):
        slab = column["data"]["slab"]
        t, q = column["data"]["t"], column["data"]["q"]
        q, dt = q[t >= t0], np.median(np.diff(t))
        tau = max(sokal_autocorrelation_time(q, dt)[0], dt)
        column.update(
            color=color,
            panels=panels,
            slab=rms_units(slab - slab.mean(axis=1, keepdims=True)),
            cut=rms_units(column["data"]["cut"]),
            window=(t0, t[-1]),
            mean=(q.mean(), q.std() * np.sqrt(2 * tau / (t[-1] - t0))),
        )
        print(
            f"{column['short']}: Q = {q.mean():.3g} +- {column['mean'][1]:.2g}"
            f" over t = {t0:g}-{t[-1]:.0f}, tau = {tau:.1f}"
        )
    return columns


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


def vmec_surface(case, copies=2):
    """The VMEC surface along the simulated line, the rest of the turn grey.

    The line is drawn over at most one toroidal turn, |zeta| <= pi, with zeta
    the cylindrical toroidal angle the geometry stores along it. alpha = theta* -
    iota zeta (iota signed, as in the wout); the binormal box is repeated
    ``copies`` times around the surface.
    """

    geometry = build_runtime_geometry(case)
    wout = netCDF4.Dataset(case.geometry.vmec_file)
    s = case.geometry.torflux
    iota = float(np.interp(s, np.linspace(0, 1, int(wout["ns"][:])), wout["iotaf"][:]))
    line = np.asarray(geometry.toroidal_angle_profile, float)
    zf = np.linspace(0, line.size - 1, 4 * line.size - 3)  # the z index, refined
    zf = zf[abs(np.interp(zf, np.arange(line.size), line)) <= np.pi]
    alpha, zeta = np.meshgrid(
        np.linspace(-np.pi, np.pi, copies * case.grid.Ny + 1),
        np.interp(zf, np.arange(line.size), line),
        indexing="ij",
    )
    R, Z = surface_points(wout, s, alpha + iota * zeta, zeta)
    quads = quads_of(np.stack([R * np.cos(zeta), R * np.sin(zeta), Z], -1))
    lo, hi = sorted((zeta.min(), zeta.max()))
    rest = np.linspace(hi, lo + 2 * np.pi, 120)
    alpha_r, rest = np.meshgrid(np.linspace(-np.pi, np.pi, 73), rest, indexing="ij")
    R, Z = surface_points(wout, s, alpha_r + iota * rest, rest)
    context = quads_of(np.stack([R * np.cos(rest), R * np.sin(rest), Z], -1))
    ia, jz = np.meshgrid(
        np.arange(alpha.shape[0] - 1), 0.5 * (zf[:-1] + zf[1:]), indexing="ij"
    )
    yz = ((ia % case.grid.Ny + 0.5).ravel(), jz.ravel())
    return dict(quads=np.concatenate([quads, context]), yz=yz, periodic_z=False)


def line_panel(column, i, size):
    """phi(theta, y) along the field line at the centre of the radial box."""

    fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
    ax = fig.add_axes((42 / size[0], 36 / size[1], 1 - 50 / size[0], 1 - 42 / size[1]))
    ax.imshow(
        column["slab"][i],
        origin="lower",
        cmap="RdBu_r",
        extent=(-np.pi, np.pi, 0, column["extent"][1]),
        vmin=-2.5,
        vmax=2.5,
        interpolation="bilinear",
        aspect="auto",
    )
    ax.set_xlabel(r"$\theta$, along $\mathbf{B}$", labelpad=1)
    ax.set_ylabel(r"$y/\rho_i$", labelpad=0)
    ax.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "0", r"$\pi$"])
    ax.grid(False)
    return fig_image(fig)


def box(case):
    """(Lx, Ly) of the perpendicular box, in units of the reference Larmor radius."""

    grid = apply_geometry_grid_defaults(build_runtime_geometry(case), case.grid)
    return grid.Lx, 2 * np.pi * grid.y0


OUTPUT.mkdir(parents=True, exist_ok=True)
plt.switch_backend("Agg")

# ---- Tokamak: Cyclone ITG and its ETG image on the same Miller flux tube ----
if "tokamak" in MOVIES:
    itg = gkx.load(ROOT / "benchmarks/cases/cyclone_nonlinear_miller.toml")
    etg = itg.replace(
        species=[replace(itg.species[0], name="electron", charge=-1.0)],
        physics=replace(itg.physics, adiabatic_electrons=False, adiabatic_ions=True),
    )
    Lx, Ly = box(itg)
    note = "192x64x24, (Nl, Nm) = (4, 8)"
    columns = turbulence(
        [
            dict(
                title="ITG, Boltzmann electrons",
                short="ITG",
                note=note + r"; $\rho_i$, $v_{ti}$",
                data=run_in_legs(itg, 250, OUTPUT / "itg.npz"),
            ),
            dict(
                title="ETG, Boltzmann ions",
                short="ETG",
                note=note + r"; $\rho_e$, $v_{te}$",
                rho=r"\rho_e",
                label="ETG: not saturated",
                data=run_in_legs(etg, 250, OUTPUT / "etg.npz"),
            ),
        ],
        [cut_panel],
        100.0,
    )
    rows = itg.grid.Ny // 3  # a third of the binormal box, all of the radial one
    for column in columns:
        column.update(
            cut=column["cut"][:, :, :rows], extent=(Lx, Ly * rows / itg.grid.Ny)
        )

    def tokamak_trace(i):
        fig, ax = trace_figure()
        flux_axes(
            ax, columns, columns[0]["data"]["times"][i], 250, r"$Q/Q_{gB}$", symlog=True
        )
        return fig_image(fig)

    movie("tokamak_turbulence", columns, (160,), tokamak_trace, range(44, 250, 4))

    # The saturated ITG run alone: phi at the outboard midplane and along the line.
    itg_run = columns[0]
    loop = [
        dict(itg_run, title="Outboard midplane", short="ITG", panels=[cut_panel]),
        dict(
            itg_run,
            title="Along the field line, radial centre",
            short="ITG",
            panels=[line_panel],
            extent=(Lx, Ly),
        ),
    ]

    def loop_trace(i):
        fig, ax = trace_figure()
        flux_axes(ax, loop[:1], itg_run["data"]["times"][i], 250, r"$Q_i/Q_{gB}$", True)
        return fig_image(fig)

    movie("turbulence_loop", loop, (160,), loop_trace, range(99, 250, 4))

# ---- Stellarators: one deck on three quasi-symmetric or omnigenous equilibria ----
if "stellarator" in MOVIES:
    base = gkx.load(ROOT / "examples/04_nonlinear_stellarator/case_full.toml")
    columns = []
    for title, short, wout in (
        ("Quasi-axisymmetric", "QA", "wout_LandremanPaul2021_QA_lowres.nc"),
        ("Quasi-helically symmetric", "QH", "wout_NuhrenbergZille_1988_QHS.nc"),
        ("Quasi-isodynamic", "QI", "wout_nfp3_QI_fixed_resolution_final.nc"),
    ):
        case = base.replace(
            geometry=replace(
                base.geometry, vmec_file=str(ROOT / "examples/vmec" / wout)
            )
        )
        columns.append(
            dict(
                vmec_surface(case),
                view=(30.0, -60.0),
                title=title,
                short=short,
                note="96x96x48, (Nl, Nm) = (4, 8)",
                data=run_in_legs(case, 200, OUTPUT / f"{short.lower()}.npz"),
            )
        )
    columns = turbulence(columns, [surface_panel], 100.0)

    def stellarator_trace(i):
        fig, ax = trace_figure()
        flux_axes(ax, columns, columns[0]["data"]["times"][i], 200, r"$Q_i/Q_{gB}$")
        return fig_image(fig)

    movie(
        "stellarator_turbulence",
        columns,
        (230,),
        stellarator_trace,
        range(44, 200, 4),
    )

# ---- Mirror: the periodic cell in turbulence, the open line in its linear response ----
if "mirror" in MOVIES:
    case = gkx.load(ROOT / "examples/15_mirror/case_nonlinear.toml")
    nz = case.grid.ntheta
    z = np.linspace(-np.pi, np.pi, 8 * nz + 1)
    mirror = MirrorGeometry.from_config(case.geometry)
    radius = (
        4.0
        * case.geometry.rhoc
        * np.sqrt(mirror.bmag(0.0) / np.asarray(mirror.bmag(z)))
    )
    angle, zz = np.meshgrid(np.linspace(0, 2 * np.pi, 97), z, indexing="ij")
    P = np.stack(
        [case.geometry.z0 * zz, radius * np.cos(angle), radius * np.sin(angle)], -1
    )
    middle = (0.5 * (a[:-1, :-1] + a[1:, 1:]) for a in (angle, zz))
    periodic = turbulence(
        [
            dict(
                quads=quads_of(P),  # the tube radius drawn four times larger
                yz=(
                    next(middle).ravel() / (2 * np.pi) * case.grid.Ny,
                    (next(middle).ravel() + np.pi) / (2 * np.pi) * nz,
                ),
                periodic_z=True,
                view=(20.0, -70.0),
                extent=box(case),
                title="Periodic cell, nonlinear",
                short="periodic",
                note="48x48x16, (Nl, Nm) = (4, 8), illustrative",
                data=run_in_legs(case, 400, OUTPUT / "mirror.npz"),
            )
        ],
        [surface_panel, cut_panel],
        200.0,
    )[0]

    # The open line: a density pulse at the midplane, k_perp = 0, kinetic ions and
    # electrons (m_i/m_e = 100), each wall run from t = 0 to every time of the clock.
    deck = gkx.load(ROOT / "examples/18_open_mirror/sheath.toml")
    clock = np.geomspace(0.01, 20.0, 66)  # in a/v_ti; each frame its own run to t
    reference_time = 0.008  # early-time reference used by example 18
    pulse_cache = OUTPUT / "open_mirror_reference.npz"
    if not pulse_cache.exists():
        pulse = {}
        for wall in ("absorbing", "sheath"):
            walls = deck.replace(grid=replace(deck.grid, open_wall=wall))
            n = []
            for t in [reference_time, *clock]:
                timing = replace(walls.time, t_max=float(t), sample_stride=1)
                # The k_perp = 0 pulse has zero physical potential.
                run = gkx.solve(
                    walls.replace(time=timing),
                    fit_signal="density",
                    return_state=True,
                    show_progress=False,
                )
                if not np.isclose(run.t[-1], t, rtol=1e-12, atol=1e-14):
                    raise ValueError(
                        f"open-line sample ends at {run.t[-1]:g}, expected {t:g}"
                    )
                n.append(
                    np.asarray(run.state)[:, 0, 0, 0, 0].real
                    / np.asarray(mirror.bmag(run.z))
                )
                print(f"open line, {wall}: t = {t:.3g}", flush=True)
            # (time, species, z), particles per unit z; row 0 is the reference
            pulse[wall] = np.array(n)
        np.savez_compressed(pulse_cache, z=np.asarray(run.z), **pulse)
    pulse = dict(np.load(pulse_cache))
    reference = {w: pulse[w][0] for w in ("absorbing", "sheath")}
    pulse = {"z": pulse["z"], **{w: pulse[w][1:] for w in reference}}
    kept = {w: pulse[w].sum(-1) / reference[w].sum(-1) for w in reference}
    # Ions are the same with either wall; the sheath reflects slow electrons.
    CURVES = (  # (label, wall, species, colour, style)
        ("ions", "sheath", 0, COLORS[2], "-"),
        ("electrons, absorbing", "absorbing", 1, COLORS[3], "--"),
        ("electrons, sheath", "sheath", 1, COLORS[3], "-"),
    )

    def pulse_panel(column, i, size):
        """Ions and electrons per unit length along the open line, both walls."""

        fig = plt.figure(figsize=(size[0] / 100, size[1] / 100), dpi=100)
        ax = fig.add_axes(
            (56 / size[0], 34 / size[1], 1 - 64 / size[0], 1 - 44 / size[1])
        )
        for label, wall, s, color, style in CURVES:
            n = pulse[wall][i, s] / reference[wall][s].max()
            kept_now = kept[wall][i, s]
            ax.plot(
                pulse["z"],
                n,
                style,
                color=color,
                lw=1.4,
                label=f"{label}: {kept_now:.2f}",
            )
        for x in (-np.pi, np.pi):
            ax.axvline(x, color="0.6", lw=0.8, ls=":")
            align = "left" if x < 0 else "right"
            ax.text(x, -0.15, " throat ", ha=align, fontsize=7, color="0.4")
        ax.set(xlim=(pulse["z"][0], pulse["z"][-1]), ylim=(-0.2, 1.1))
        ax.set_xlabel(r"$z/z_0$, walls at both ends", labelpad=1)
        ax.set_ylabel(r"$(n/B)\,/\,(n/B)_\mathrm{ref}$", labelpad=1)
        ax.legend(
            loc="upper right",
            frameon=False,
            handlelength=1.6,
            title="kept fraction",
            title_fontsize=7,
        )
        ax.text(0.02, 0.92, f"t = {clock[i]:.3g}", transform=ax.transAxes, fontsize=8)
        return fig_image(fig)

    open_line = dict(
        title="Open line, linear pulse",
        note=rf"$k_\perp = 0$, $m_i/m_e = 100$, (4, 32); reference $t = {reference_time:g}$",
        color="0.2",
        panels=[pulse_panel],
        heights=(310,),
    )

    def mirror_trace(i):
        fig, ax = trace_figure(0.3)
        flux_axes(ax, [periodic], 6.0 * (i + 1), 400, r"$Q_i/Q_{gB}$")
        ax = fig.add_axes((0.46, 0.33, 0.28, 0.6))
        for label, wall, s, color, style in CURVES:
            ax.semilogx(clock, kept[wall][:, s], style, color=color, lw=1.0, alpha=0.3)
            ax.semilogx(
                clock[: i + 1], kept[wall][: i + 1, s], style, color=color, lw=1.4
            )
        ax.set(xlim=(clock[0], clock[-1]), ylim=(0.5, 1.03))
        ax.set_xlabel(r"$t\,v_{ti}/a$, open line", labelpad=1)
        ax.set_ylabel(r"$N/N_\mathrm{ref}$", labelpad=1)
        return fig_image(fig)

    # Frame i shows the periodic cell at t = 6 (i + 1) and the open line at clock[i].
    periodic["slab"], periodic["cut"] = periodic["slab"][5::6], periodic["cut"][5::6]
    movie(
        "mirror_turbulence",
        [periodic, open_line],
        (150, 160),
        mirror_trace,
        range(66),
        quality=10,
    )
