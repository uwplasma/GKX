"""Ions and electrons leaving an open mirror cell; trapped ones stay.

``absorbing.toml``: a paraxial mirror ``B = B0 [1 + (R - 1) sin^2(z / 2)]`` with
``grid.boundary = "open"`` and absorbing walls beyond the throats, a density
pulse at the midplane, ``k_perp = 0``. Without collisions a particle launched at
``z`` with ``v_par^2 < v_perp^2 (B_max / B(z) - 1)`` bounces between the throats
for ever, so the line keeps the trapped fraction of the launch,
``sqrt(1 - B(z) / B_max)`` averaged over the pulse (``sqrt(1 - 1/R)`` for a
point launch), and loses the passing particles in a few transits. The mirror
force acts through the Hermite-Laguerre coupling, so a truncated basis traps only
approximately: at ``(Nl, Nm) = (4, 32)`` the line keeps 0.857 at ``t = 20``
against 0.861, and keeps losing about 0.2% per unit time (0.83 at ``t = 40``).
Collisions scatter trapped ions into the loss cone; the loss rate grows with
``nu``, sub-linearly at these rates (the gas-dynamic limit, loss time
``~ R L / v_ti``, needs a mean free path well below ``R L``, not reached here).

``sheath.toml``: the same cell with kinetic electrons and
``grid.open_wall = "sheath"``. Ions are unchanged; electrons are also kept when
the sheath reflects them at the wall, ``v_par,wall^2 / 2 < Lambda`` in units of
``T_e / m_e``. The expected retained fraction is computed from the orbits below.
``run.wall_flux`` records the flux into each wall at every sample.

Writes ``summary.json``, ``open_mirror.png`` and ``open_mirror.webp`` to
``outputs/18_open_mirror``; ``open_mirror.webp`` is ``docs/_static/open_mirror.webp``.
About 75 s on a laptop CPU, compilation included.
"""

import json
from dataclasses import replace
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.special import roots_laguerre

import gkx
from gkx.artifacts.figure_style import GKX_COLORS, figure_style
from gkx.operators.linear.open_boundary import floating_lambda

print(f"GKX {gkx.__version__} on {jax.devices()}")

HERE = Path(__file__).parent
OUTPUT = Path("outputs/18_open_mirror")
RATIOS = [2.0, 4.0, 8.0]  # mirror ratios of the absorbing-wall scan
NU = [0.05, 0.1]  # ion collision frequencies, in v_ti / a


def solve(case, **changes):
    """Final state of the run; ``changes`` are [time] fields."""
    print(f"solve {changes} ...")
    run = gkx.solve(case.replace(time=replace(case.time, **changes)), return_state=True)
    return run.state[:, 0, 0, 0, 0].real, run.z


def number(g, z, ratio):
    """Particles per species on the line: the flux-tube volume goes as 1/B."""
    return np.sum(g / (1.0 + (ratio - 1.0) * np.sin(z / 2.0) ** 2), axis=-1)


def retained(n0, z, ratio, lam=None):
    """Orbit fraction of the launch ``n0(z) F_M`` that never reaches a wall.

    Trapped: ``v_par^2 < 2 s (R/b - 1)``, ``s = v_perp^2 / 2``. With a sheath,
    also the passing ones with ``v_par^2 + 2 s (1 - b_wall / b) < 2 Lambda``.
    """
    b = 1.0 + (ratio - 1.0) * np.sin(z / 2.0) ** 2
    b_wall = 1.0 + (ratio - 1.0) * np.sin(1.25 * np.pi / 2.0) ** 2
    v = np.linspace(-8.0, 8.0, 1601)[:, None]
    s, ws = roots_laguerre(120)
    kept = []
    for bz in b:
        keep = v**2 < 2.0 * s * (ratio / bz - 1.0)
        if lam is not None:
            keep |= v**2 + 2.0 * s * (1.0 - b_wall / bz) < 2.0 * lam
        kept.append(
            np.sum(np.exp(-0.5 * v**2) * ws * keep) / np.sum(np.exp(-0.5 * v**2) * ws)
        )
    return float(np.sum(n0 / b * np.asarray(kept)) / np.sum(n0 / b))


# ---- Absorbing walls: the trapped fraction against the mirror ratio ----
case = gkx.load(HERE / "absorbing.toml")
g0, z = solve(case, t_max=10 * case.time.dt, sample_stride=1)  # the launch
kept, expected = [], []
for ratio in RATIOS:
    mirror = case.replace(geometry=replace(case.geometry, mirror_ratio=ratio))
    g, _ = solve(mirror)
    kept.append(float(number(g, z, ratio)[0] / number(g0, z, ratio)[0]))
    expected.append(retained(g0[0], z, ratio))
    print(
        f"R = {ratio:g}: N/N0 = {kept[-1]:.3f}, trapped fraction {expected[-1]:.3f}",
    )

# ---- Collisions empty the trapped population ----
lost = []
long = {}
for nu in [0.0] + NU:
    ions = [replace(s, nu=nu) for s in case.species]
    g, _ = solve(case.replace(species=ions), t_max=40.0)
    long[nu] = float(number(g, z, 4.0)[0] / number(g0, z, 4.0)[0])
for nu in NU:
    lost.append(np.log(long[0.0] / long[nu]) / 40.0)
    print(
        f"nu = {nu:g}: N(40)/N0 = {long[nu]:.3f}, extra loss rate {lost[-1]:.4f}",
    )

# ---- Sheath walls: reflected electrons stay too ----
deck = gkx.load(HERE / "sheath.toml")
lam = floating_lambda(1.0 / deck.species[1].mass, 1.0)
e0, _ = solve(deck, t_max=0.008, sample_stride=1)  # the launch
electrons = {}
for wall in ("sheath", "absorbing"):
    walls = deck.replace(grid=replace(deck.grid, open_wall=wall))
    print(f"solve {wall} walls ...")
    run = gkx.solve(walls, return_state=True)
    g = run.state[:, 0, 0, 0, 0].real
    electrons[wall] = float(number(g, z, 4.0)[1] / number(e0, z, 4.0)[1])
    # Recorded every sample: (t, quantity, wall, species, ky, kx), wall 0 at z_max.
    flux = run.wall_flux[-1, 0, :, :, 0, 0].real / number(e0, z, 4.0)
    print(
        f"{wall} walls: electrons N/N0 = {electrons[wall]:.3f}; particle flux to the"
        f" z_max wall per N0 (ions, electrons) = {flux[0, 0]:.4f}, {flux[0, 1]:.4f}",
    )
orbit = {"sheath": retained(e0[1], z, 4.0, lam), "absorbing": retained(e0[1], z, 4.0)}
print(
    f"orbits: {orbit['sheath']:.3f} with the sheath, {orbit['absorbing']:.3f} without",
)

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "mirror_ratio": RATIOS,
    "kept": kept,
    "trapped": expected,
    "nu": NU,
    "collisional_loss_rate": lost,
    "electrons": electrons,
    "electrons_orbits": orbit,
    "Lambda": lam,
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

STYLE = {"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8}
STYLE |= {"xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7}
with figure_style(**STYLE):
    fig, (ax_r, ax_e) = plt.subplots(1, 2, figsize=(7.6, 2.7), dpi=100)
    grid = np.linspace(1.0, 9.0, 200)
    ax_r.plot(
        grid, np.sqrt(1.0 - 1.0 / grid), color="0.7", lw=2.0, label=r"$\sqrt{1-1/R}$"
    )
    ax_r.plot(
        RATIOS,
        expected,
        marker="s",
        ls="none",
        ms=6,
        mfc="none",
        mec="k",
        mew=1.2,
        label="trapped fraction, this launch",
    )
    ax_r.plot(
        RATIOS, kept, "o", color=GKX_COLORS["blue"], label=r"GKX, $t = 20\,a/v_{ti}$"
    )
    ax_r.set(
        xlabel="mirror ratio $R$",
        ylabel="ions kept, $N/N_0$",
        title="Ions, absorbing walls",
        ylim=(0.0, 1.0),
    )
    ax_r.legend(frameon=False, loc="lower right")
    names = ["absorbing", "sheath"]
    ax_e.bar(
        [0, 1],
        [electrons[w] for w in names],
        color=[GKX_COLORS["orange"], GKX_COLORS["green"]],
        width=0.5,
        label=r"GKX, $t = a/v_{ti}$",
    )
    ax_e.hlines(
        [orbit[w] for w in names],
        [-0.25, 0.75],
        [0.25, 1.25],
        colors="k",
        lw=2,
        label="orbit estimate",
    )
    ax_e.set(
        xticks=[0, 1],
        xticklabels=[f"{w} walls" for w in names],
        ylim=(0.0, 1.2),
        yticks=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
        ylabel="electrons kept, $N_e/N_{e0}$",
        title=r"Electrons, $R = 4$, $m_i/m_e = 100$",
    )
    ax_e.legend(frameon=False, loc="upper center", ncol=2)
    fig.tight_layout()
    fig.savefig(OUTPUT / "open_mirror.png", dpi=100)
Image.open(OUTPUT / "open_mirror.png").convert("RGB").save(
    OUTPUT / "open_mirror.webp", quality=80, method=6
)
print(f"wrote {OUTPUT}/summary.json, open_mirror.png and open_mirror.webp")
