"""Ions leaving an open field line between two absorbing walls.

``case.toml`` is a shear-free slab with ``grid.boundary = "open"``: an ion density
perturbation uniform along a line of length ``L = 2 pi a``, Boltzmann electrons,
no gradients. Each Hermite moment set is streamed at its Gauss-Hermite parallel
velocities, and nothing of the outgoing velocities comes back.

Fast path: the deck at ``T_i/T_e = 100``, where the potential barely acts on the
ions, so they stream freely and the ion number follows
``N(t)/N0 = erf(s) - (1 - exp(-s^2)) / (s sqrt(pi))``, ``s = L / (sqrt(2) v_ti t)``.
``Nm`` moments give that integral as the ``Nm``-point Gauss-Hermite rule; the run
matches the rule to about 2e-3 and the rule is within 1.3e-2 of the formula at
``Nm = 32`` (the error falls as ``1 / Nm``). Research path: ``T_i/T_e = 1``. The
Boltzmann-electron potential now pushes the ions out, and the line empties faster.
The steps in the density profile are the ``Nm`` discrete parallel velocities.

Prints the largest departures from the rule and the formula. Writes
``summary.json`` and ``open_field_line.png`` to ``outputs/16_open_field_line``.
About 10 s on a laptop CPU.
"""

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import erf

import gkx

CASE = Path(__file__).with_name("case.toml")
OUTPUT = Path("outputs/16_open_field_line")
TAU_E = 1.0  # T_i / T_e of the research path


def ion_number(case):
    """t and N(t)/N0 from phi, which is proportional to the ion density here."""
    run = gkx.solve(case, show_progress=True)
    phi = np.asarray(run.field_history)[:, 0, 0, :].real
    return np.asarray(run.t), phi.sum(axis=-1), run


# ---- Fast path: free streaming against the exact outflow ----
case = gkx.load(CASE)
length = 2.0 * np.pi
x, w = hermegauss(case.run.Nm)
w = w / w.sum()


def rule(t):
    """Nm-point Gauss-Hermite rule of the free-streaming N(t)/N0."""
    return np.sum(w * np.maximum(0.0, 1.0 - np.abs(x) * t[:, None] / length), axis=1)


t, number, run = ion_number(case)
# The first stored sample is one stride in; scale it onto the rule there.
free = number / number[0] * rule(t[:1])
s = length / (np.sqrt(2.0) * t)
formula = erf(s) - (1.0 - np.exp(-s * s)) / (s * np.sqrt(np.pi))
print(f"max |N - rule| = {np.abs(free - rule(t)).max():.1e}")
print(f"max |rule - formula| = {np.abs(rule(t) - formula).max():.1e}")

# ---- Research path: an ambipolar potential, T_i/T_e = 1 ----
warm = case.replace(physics=replace(case.physics, tau_e=TAU_E))
t_warm, number_warm, _ = ion_number(warm)
pushed = number_warm / number_warm[0] * rule(t_warm[:1])
print(
    f"N/N0 at t = {t[-1]:g}: {free[-1]:.3f} free, {pushed[-1]:.3f} at T_i/T_e = {TAU_E:g}"
)

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "t": t.tolist(),
    "N_free": free.tolist(),
    "N_rule": rule(t).tolist(),
    "N_formula": formula.tolist(),
    "N_tau_e": pushed.tolist(),
    "tau_e": TAU_E,
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

gkx.set_plot_style()
fig, (ax_n, ax_z) = plt.subplots(1, 2, figsize=(9.0, 3.4))
ax_n.plot(t, formula, "k-", lw=2.5, alpha=0.35, label="free streaming (exact)")
ax_n.plot(t, free, "tab:blue", label=r"GKX, $T_i/T_e = 100$")
ax_n.plot(t_warm, pushed, "tab:red", label=rf"GKX, $T_i/T_e = {TAU_E:g}$")
ax_n.set(xlabel=r"$t\,v_{ti}/a$", ylabel=r"$N(t)/N_0$", title="Ions left on the line")
ax_n.legend(frameon=False, fontsize="small")
phi = np.asarray(run.field_history)[:, 0, 0, :].real
for k in (0, len(t) // 4, len(t) // 2, len(t) - 1):
    ax_z.plot(run.z, phi[k] / phi[0].max(), label=f"t = {t[k]:.1f}")
ax_z.set(xlabel=r"$z/a$", ylabel=r"$n(z)/n_0$", title=r"Density, $T_i/T_e = 100$")
ax_z.legend(frameon=False, fontsize="small")
fig.tight_layout()
fig.savefig(OUTPUT / "open_field_line.png", dpi=110)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/open_field_line.png")
