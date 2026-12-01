"""Linear ITG spectrum on a closed stellarator-mirror hybrid from VMEX.

VMEX builds a racetrack with two straight mirror legs and two returns, solves
the zero-current fixed-boundary equilibrium, and hands GKX one closed field line
through ``gkx.geometry.from_vmex_mirror``. GKX assembles the linear operator at
each binormal wavenumber and prints the eigenvalue with the largest growth rate.
The same operator with no density or temperature gradient is the drive-free
floor: its largest growth rate is what the truncated velocity basis does with no
instability present, and the driven rates are read against it.

The line closes after one circuit (zero current), so the domain is one periodic
circuit with ``s_hat = 0``. This is a closed hybrid: there are no ends, loss cone
or sheath.

Prints the growth rate and frequency per ``k_y``. Writes ``summary.json`` and
``closed_mirror.png`` to ``outputs/15_closed_mirror``. About a minute on a laptop CPU.
Requires ``pip install vmex``.
"""

import json
import time
from dataclasses import replace
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from vmex.mirror import (  # noqa: E402
    MirrorConfig,
    MirrorResolution,
    build_stellarator_mirror_hybrid,
    solve_fixed_boundary,
)

import gkx  # noqa: E402
import gkx.geometry  # noqa: E402
from gkx.objectives.core import (  # noqa: E402
    _default_gradient_linear_params,
    solver_linear_operator_matrix_from_geometry,
)

OUTPUT = Path("outputs/15_closed_mirror")
NS, MPOL, NXI = 5, 4, 4  # VMEX radial surfaces, poloidal modes, axial grid
STRAIGHT_LENGTH = 4.0  # length of each straight mirror leg (m)
RETURN_RADIUS = 2.0  # radius of the two returns (m)
SEMI_MAJOR, SEMI_MINOR = 0.4, 0.3  # elliptical boundary section (m)
AXIAL_FLUX_DERIVATIVE = 0.02  # Psi'(s), sets the field strength
NTHETA = 32  # points along the closed line
NL, NM = 2, 4  # Laguerre and Hermite moments
LY = 12.0  # binormal box length in rho_ref; k_y = 2 pi k / LY
KY_INDICES = (1, 2, 3, 4, 5, 6)  # binormal wavenumbers of the spectrum
A_OVER_LT, A_OVER_LN = 2.49, 0.8  # ion temperature and density gradients, a/L

start = time.perf_counter()
resolution = MirrorResolution(ns=NS, mpol=MPOL, nxi=NXI)
setup = build_stellarator_mirror_hybrid(
    resolution,
    coefficient_count=16,
    straight_length=STRAIGHT_LENGTH,
    return_radius=RETURN_RADIUS,
    semi_major=SEMI_MAJOR,
    semi_minor=SEMI_MINOR,
    section_turns=0,
    axial_flux_derivative=AXIAL_FLUX_DERIVATIVE,
    quadrature_order=3,
)
equilibrium = solve_fixed_boundary(
    setup.initial_state,
    setup.boundary,
    setup.discretization,
    MirrorConfig(resolution=resolution, ftol=1e-11, max_iterations=1000),
    axial_flux_derivative=AXIAL_FLUX_DERIVATIVE,
    current_derivative=0.0,
    solve_lambda=True,
    axis=setup.axis,
    require_convergence=True,
)
geometry = gkx.geometry.from_vmex_mirror(
    equilibrium.evaluated.state,
    setup.discretization,
    setup.axis,
    axial_flux_derivative=AXIAL_FLUX_DERIVATIVE,
    ntheta=NTHETA,
)
bmag = np.asarray(geometry.bmag_profile)
mirror_ratio = float(bmag.max() / bmag.min())
print(f"equilibrium solved, field-line mirror ratio {mirror_ratio:.4f}")

driven = replace(
    _default_gradient_linear_params(geometry), tprim=A_OVER_LT, fprim=A_OVER_LN
)
undriven = replace(driven, tprim=0.0, fprim=0.0)


def dominant(k, params):
    """Eigenvalue with the largest real part at k_y index ``k``."""
    matrix = solver_linear_operator_matrix_from_geometry(
        geometry,
        selected_ky_index=k,
        n_laguerre=NL,
        n_hermite=NM,
        ny=2 * max(KY_INDICES) + 2,
        ly=LY,
        params_linear=params,
    )
    eigenvalues = np.linalg.eigvals(np.asarray(matrix))
    return eigenvalues[np.argmax(eigenvalues.real)]


ky = 2 * np.pi * np.asarray(KY_INDICES) / LY
modes = np.array([dominant(k, driven) for k in KY_INDICES])
floor = np.array([dominant(k, undriven).real for k in KY_INDICES])
gamma, omega = modes.real, -modes.imag
print("  ky    gamma   omega   drive-free floor  (v_ti/a)")
for row in zip(ky, gamma, omega, floor):
    print("  {:.3f} {:7.4f} {:7.4f} {:9.4f}".format(*row))
print(f"{time.perf_counter() - start:.0f} s")

OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "mirror_ratio": mirror_ratio,
    "ky": ky.tolist(),
    "gamma": gamma.tolist(),
    "omega": omega.tolist(),
    "drive_free_floor": floor.tolist(),
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
gkx.set_plot_style()
fig, (ax_b, ax_g) = plt.subplots(1, 2, figsize=(8.0, 3.2))
ax_b.plot(np.asarray(geometry.theta), bmag)
ax_b.set(xlabel=r"$z$", ylabel=r"$|B|/B_{ref}$", title="Closed field line")
ax_g.plot(ky, gamma, "o-", label=r"$\gamma$")
ax_g.plot(ky, omega, "s-", label=r"$\omega$")
ax_g.plot(ky, floor, "k:", label="drive-free floor")
ax_g.set(xlabel=r"$k_y\rho_i$", ylabel=r"$v_{ti}/a$", title="Linear ITG")
ax_g.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUTPUT / "closed_mirror.png", dpi=110)
print(f"wrote {OUTPUT}/summary.json and closed_mirror.png")
