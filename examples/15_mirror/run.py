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
``summary.json`` and ``mirror.png`` to ``outputs/15_mirror``; the README figure is
this ``mirror.png``. About 20 s on a laptop CPU.
"""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gkx
from gkx.geometry import MirrorGeometry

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
        f"ky = {ky:.2f}: gamma = {gamma:+.5f}, omega = {omega:+.5f}, estimate {est:.5f}"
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

gkx.set_plot_style()
fig, (ax_b, ax_g, ax_m) = plt.subplots(1, 3, figsize=(11.0, 3.2))
ax_b.fill_between(z, 0, 1, where=cv > 0, color="tab:red", alpha=0.15, lw=0)
ax_b.plot(z, bmag / bmag.max(), "k", label=r"$B/B_{max}$")
ax_b.plot(z, np.sqrt(bmag.min() / bmag), "tab:blue", label=r"tube radius $r/r_0$")
ax_b.fill_between([], [], color="tab:red", alpha=0.15, label="unfavourable curvature")
ax_b.set(xlabel=r"$z/z_0$", ylim=(-0.5, 1.05))
ax_b.set_title(f"Mirror cell, R = {case.geometry.mirror_ratio:g}")
ax_b.legend(frameon=False, fontsize="small", loc="lower left")
ax_g.plot(scan.ky, scan.gamma, "o-", label=r"$\gamma$ (GKX)")
ax_g.plot(scan.ky, estimate, "k--", label=r"$k_y\sqrt{2\langle c_v\rangle a/L_T}$")
ax_g.set(xlabel=r"$k_y\rho_i$", ylabel=r"$\gamma\,a/v_{ti}$", title="Growth rate")
ax_g.legend(frameon=False, fontsize="small")
mode = np.asarray(peak.eigenfunction)
mode = mode / mode[np.argmax(np.abs(mode))]
ax_m.plot(peak.z, np.abs(mode), "k")
ax_m.set(
    xlabel=r"$z/z_0$", ylabel=r"$|\phi|$", title=f"Mode, $k_y\\rho_i$ = {case.run.ky:g}"
)
fig.tight_layout()
fig.savefig(OUTPUT / "mirror.png", dpi=120)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/mirror.png")
