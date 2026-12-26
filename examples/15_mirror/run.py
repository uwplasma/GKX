"""Linear ion-temperature-gradient interchange in a magnetic mirror.

The geometry is the paraxial axisymmetric mirror of ``case.toml``
(``geometry.model = "mirror"``): a straight axis, on-axis field
``B = B0 [1 + (R - 1) sin^2(z / 2 z0)]`` and the flux tube ``r = r0 sqrt(B0 / B)``
around it. Field lines bulge outward at the midplane (unfavourable curvature)
and bend toward the axis near the throats (favourable). The parallel boundary is
periodic, so the cell is one of a closed chain of identical mirrors.

Fast path: ``gkx.scan`` and ``gkx.solve`` on the deck. Research path: the growth
rate against the interchange estimate
``gamma = k_y sqrt(2 (a/L_T) <cv>)``, with ``<cv>`` the curvature drift averaged
over the flux-tube volume (``dl / B``), and two controls at the deck's ``k_y``: a
uniform field (``mirror_ratio = 1``, the shear-free slab) and the temperature
gradient reversed.

Prints gamma, omega and the estimate per ``k_y`` and the two controls. Writes
``summary.json``, the movie ``mirror.webp`` (the README's) and its last frame
``mirror.png`` to ``outputs/15_mirror``; ``mirror.webp`` is
``docs/_static/mirror_interchange.webp``. About a minute and a half on a laptop CPU,
compilation included.

``case_nonlinear.toml`` runs the same cell to saturated turbulence
(``gkx examples/15_mirror/case_nonlinear.toml``, about 7 minutes on a laptop CPU).
"""

import json
from dataclasses import replace
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.signal import resample

import gkx
from gkx.artifacts.figure_style import GKX_COLORS, REFERENCE_STYLE, figure_style
from gkx.geometry import MirrorGeometry

print(f"GKX {gkx.__version__} on {jax.devices()}")

CASE = Path(__file__).with_name("case.toml")
OUTPUT = Path("outputs/15_mirror")
KY = [0.05, 0.1, 0.15, 0.2]  # k_y rho_i

# ---- Fast path ----
case = gkx.load(CASE)
scan = gkx.scan(case, KY, show_progress=True)
peak = gkx.solve(case, solver="time", show_progress=True)  # time run: keeps phi(z)

# ---- Research path: interchange estimate and controls ----
geometry = MirrorGeometry.from_config(case.geometry)
z = np.linspace(-np.pi, np.pi, 512, endpoint=False)
bmag = np.asarray(geometry.bmag(z))
cv = np.asarray(geometry.drift_coeffs(z)[0])
mean_cv = float(np.sum(cv / bmag) / np.sum(1.0 / bmag))
tprim = case.species[0].tprim
estimate = np.sqrt(2.0 * tprim * mean_cv) * np.asarray(scan.ky)
for ky, gamma, omega, est in zip(scan.ky, scan.gamma, scan.omega, estimate):
    print(
        f"ky = {ky:.2f}: gamma = {gamma:+.5f}, omega = {omega:+.5f}, estimate {est:.5f}",
    )
uniform = case.replace(geometry=replace(case.geometry, mirror_ratio=1.0))
reversed_gradient = case.replace(species=[replace(case.species[0], tprim=-tprim)])
controls = {
    "uniform field": gkx.solve(uniform).gamma,
    "reversed gradient": gkx.solve(reversed_gradient).gamma,
}
for label, gamma in controls.items():
    print(f"{label:>17}: gamma = {gamma:+.5f} at ky = {case.run.ky}")

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "mirror_ratio": case.geometry.mirror_ratio,
    "mean_cv": mean_cv,
    "ky": np.asarray(scan.ky).tolist(),
    "gamma": np.asarray(scan.gamma).tolist(),
    "omega": np.asarray(scan.omega).tolist(),
    "interchange_estimate": estimate.tolist(),
    "controls": controls,
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

# Movie: phi(t, z) of the time run at the deck's k_y, Fourier-interpolated along
# the periodic cell and drawn in the (z, y) plane; the last frame is mirror.png.
phi = np.asarray(peak.field_history)
if phi.ndim == 4:  # (t, ky, kx, z)
    phi = phi[:, peak.selection.ky_index, peak.selection.kx_index]
t = np.asarray(peak.t)
fine = resample(phi, 128, axis=-1)  # 128 points on z/z0 in [-pi, pi)
amplitude = np.abs(phi).max(axis=-1)
y = np.linspace(0.0, 2 * np.pi / case.run.ky, 64)
radius = np.sqrt(bmag.min() / bmag)
r_grid = np.linspace(-1.05, 1.05, 81)
tube = np.ma.masked_where(np.abs(r_grid[:, None]) > radius, np.tile(bmag, (81, 1)))

STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8}
STYLE |= {"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}
with figure_style(**STYLE):
    fig, (ax_b, ax_p, ax_a) = plt.subplots(
        1, 3, figsize=(7.6, 2.5), dpi=100, layout="constrained"
    )
    fig.suptitle(
        f"Mirror ratio {case.geometry.mirror_ratio:g}, $k_y\\rho_i$ = {case.run.ky:g}, "
        f"$a/L_T$ = {tprim:g}, adiabatic electrons (examples/15_mirror/case.toml)",
        fontsize=8,
    )
    mesh = ax_b.pcolormesh(z, r_grid, tube, cmap="Blues", shading="auto")
    ax_b.plot(z, radius, "k", z, -radius, "k", lw=0.8)
    ax_b.plot(z[cv > 0], 0 * z[cv > 0], color=GKX_COLORS["vermillion"], lw=3)
    ax_b.text(0.0, 0.12, "unfavourable\ncurvature", ha="center", fontsize=7)
    fig.colorbar(mesh, ax=ax_b, label=r"$|B|/B_0$")
    for x, label, align in ((-3.0, "throat", "left"), (0.0, "midplane", "center")):
        ax_b.text(x, 1.12, label, ha=align, va="bottom", fontsize=7)
    ax_b.text(3.0, 1.12, "throat", ha="right", va="bottom", fontsize=7)
    ax_b.set(xlabel=r"$z/z_0$", ylabel=r"$r/r_0$", ylim=(-1.1, 1.35), title="Flux tube")
    ax_b.grid(False)
    image = ax_p.imshow(
        np.zeros((y.size, 128)),
        extent=(-np.pi, np.pi, 0.0, y[-1]),
        origin="lower",
        aspect="auto",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
    )
    ax_p.set(xlabel=r"$z/z_0$", ylabel=r"$y/\rho_i$")
    ax_p.grid(False)
    fig.colorbar(image, ax=ax_p, label=r"Re $\phi$/max$|\phi|$", ticks=[-1, 0, 1])
    ax_a.semilogy(t, amplitude, color="0.8")
    (trace,) = ax_a.semilogy([], [], color=GKX_COLORS["blue"], label="GKX")
    rate = float(estimate[list(np.asarray(scan.ky)).index(case.run.ky)])
    ax_a.semilogy(
        t,
        amplitude[-1] * np.exp(rate * (t - t[-1])),
        **REFERENCE_STYLE,
        label="estimate",
    )
    ax_a.set(xlabel=r"$t\,v_{ti}/a$", ylabel=r"max $|\phi|$")
    ax_a.set_title(f"$\\gamma a/v_{{ti}}$ = {peak.gamma:.3f}\nestimate {rate:.3f}")
    ax_a.legend(frameon=False, loc="lower right")
    frames = []
    start = int(np.searchsorted(t, 30.0))  # the mode has formed by t = 30
    for i in np.linspace(start, t.size - 1, 24).astype(int):
        wave = np.real(fine[i][None, :] * np.exp(1j * case.run.ky * y[:, None]))
        image.set_data(wave / np.abs(fine[i]).max())
        trace.set_data(t[: i + 1], amplitude[: i + 1])
        ax_p.set_title(f"$t$ = {t[i]:.0f} $a/v_{{ti}}$")
        fig.canvas.draw()
        frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]))
    fig.savefig(OUTPUT / "mirror.png", dpi=120)
frames[0].save(
    OUTPUT / "mirror.webp",
    save_all=True,
    append_images=frames[1:],
    duration=160,
    loop=0,
    quality=50,
    method=6,
)
print(f"wrote {OUTPUT}/summary.json, mirror.png and mirror.webp")
