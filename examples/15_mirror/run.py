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
``mirror.png`` to ``outputs/15_mirror``. About 20 s on a laptop CPU.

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
from gkx.geometry import MirrorGeometry

print(f"GKX {gkx.__version__} on {jax.devices()}, route auto ([parallel])", flush=True)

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
        flush=True,
    )
uniform = case.replace(geometry=replace(case.geometry, mirror_ratio=1.0))
reversed_gradient = case.replace(species=[replace(case.species[0], tprim=-tprim)])
controls = {
    "uniform field": gkx.solve(uniform).gamma,
    "reversed gradient": gkx.solve(reversed_gradient).gamma,
}
for label, gamma in controls.items():
    print(f"{label:>17}: gamma = {gamma:+.5f} at ky = {case.run.ky}", flush=True)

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

fig, (ax_b, ax_p, ax_a) = plt.subplots(
    1, 3, figsize=(9.6, 3.0), dpi=90, layout="constrained"
)
fig.suptitle(
    f"Mirror ratio {case.geometry.mirror_ratio:g}, $k_y\\rho_i$ = {case.run.ky:g}, "
    f"$a/L_T$ = {tprim:g}, adiabatic electrons",
    fontsize=11,
)
mesh = ax_b.pcolormesh(z, r_grid, tube, cmap="viridis", shading="auto")
ax_b.plot(z, radius, "k", z, -radius, "k", lw=0.8)
ax_b.plot(z[cv > 0], 0 * z[cv > 0], color="tab:red", lw=3)
ax_b.text(0.0, 0.12, "unfavourable\ncurvature", ha="center", fontsize=8, color="w")
fig.colorbar(mesh, ax=ax_b, label=r"$|B|/B_0$")
for x, label, align in ((-3.0, "throat", "left"), (0.0, "midplane", "center")):
    ax_b.text(x, 1.12, label, ha=align, va="bottom", fontsize=9)
ax_b.text(3.0, 1.12, "throat", ha="right", va="bottom", fontsize=9)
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
ax_a.semilogy(t, amplitude, color="0.8")
(trace,) = ax_a.semilogy([], [], "k")
ax_a.set(xlabel=r"$t\,v_{ti}/a$", ylabel=r"max$|\phi|$")
ax_a.set_title(f"$\\gamma$ = {peak.gamma:.3f} $v_{{ti}}/a$")
frames = []
for i in np.linspace(0, t.size - 1, 24).astype(int):
    wave = np.real(fine[i][None, :] * np.exp(1j * case.run.ky * y[:, None]))
    image.set_data(wave / np.abs(fine[i]).max())
    trace.set_data(t[: i + 1], amplitude[: i + 1])
    ax_p.set_title(f"Re $\\phi$ / max, t = {t[i]:.0f} $a/v_{{ti}}$")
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
print(f"wrote {OUTPUT}/summary.json, mirror.png and mirror.webp", flush=True)
