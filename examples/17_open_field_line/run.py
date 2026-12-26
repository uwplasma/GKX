"""Ions leaving an open field line between two walls; a conducting-wall mode.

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

Sheath path: ``sheath.toml``, kinetic electrons (``m_i/m_e = 100``) with an
electron temperature gradient and no curvature, ``grid.open_wall = "sheath"``.
A ``k_par = 0`` start grows as the conducting-wall mode (Berk, Ryutov &
Tsidulko 1991) at about 2.8 ``v_ti/a``; with ``open_wall = "absorbing"`` the
walls take every electron and it decays (rightmost eigenvalue -0.11; the fit
printed here is not settled). The electrons collide (``nu = 3``):
without collisions the rate did not converge over ``Nm = 16`` to 96.

Prints the largest departures from the rule and the formula and the two
growth rates. Writes
``summary.json`` and ``open_field_line.png`` to ``outputs/17_open_field_line``.
About 20 s on a laptop CPU.
"""

import json
from dataclasses import replace
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.special import erf

import gkx

TAU_E = 1.0  # T_i / T_e of the research path
CASE = Path(__file__).with_name("case.toml")
SHEATH = Path(__file__).with_name("sheath.toml")
OUTPUT = Path("outputs/17_open_field_line")

print(f"GKX {gkx.__version__} on {jax.devices()}")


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
    f"N/N0 at t = {t[-1]:g}: {free[-1]:.3f} free, {pushed[-1]:.3f} at T_i/T_e = {TAU_E:g}",
)

# ---- Sheath path: the conducting-wall mode needs the sheath ----
deck = gkx.load(SHEATH)
walls = {}
for wall in ("sheath", "absorbing"):
    walls[wall] = gkx.solve(deck.replace(grid=replace(deck.grid, open_wall=wall)))
    note = "" if walls[wall].fit_settled else " (fit not settled)"
    print(f"{wall} walls: gamma = {walls[wall].gamma:.3f} v_ti/a{note}")

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "t": t.tolist(),
    "N_free": free.tolist(),
    "N_rule": rule(t).tolist(),
    "N_formula": formula.tolist(),
    "N_tau_e": pushed.tolist(),
    "tau_e": TAU_E,
    "gamma_sheath": walls["sheath"].gamma,
    "gamma_absorbing": walls["absorbing"].gamma,
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

fig, (ax_n, ax_z, ax_w) = plt.subplots(1, 3, figsize=(13.0, 3.4))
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
for wall, result in walls.items():
    amplitude = np.abs(np.asarray(result.field_history)[:, 0, 0, :]).mean(axis=-1)
    ax_w.semilogy(result.t, amplitude / amplitude[0], label=f"{wall} walls")
ax_w.set(
    xlabel=r"$t\,v_{ti}/a$", ylabel=r"$|\phi|/|\phi_0|$", title="Conducting-wall mode"
)
ax_w.legend(frameon=False, fontsize="small")
fig.tight_layout()
fig.savefig(OUTPUT / "open_field_line.png", dpi=110)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/open_field_line.png")
