"""Linear ITG on a closed field line of a stellarator-mirror hybrid from VMEX.

VMEX builds a racetrack with two straight mirror legs and two returns, solves the
zero-current fixed-boundary equilibrium, and hands GKX one closed field line
through ``gkx.geometry.from_vmex_mirror``. ``gkx.geometry.write_geometry_netcdf``
stores the line where ``case.toml`` reads it (``geometry.geometry_file``), so the
deck runs the same line: ``gkx examples/16_mirror_hybrid/case.toml`` from the
repository root, after this script.

The deck's Krylov eigensolver runs over a few ``k_y``. With no density or
temperature gradient the full spectrum of the same operator has no growing mode:
its largest real part is -1.4e-5, -2.9e-4, -1.2e-3 and -2.1e-3 v_ti/a at these
``k_y``, below 1% of gamma (``tests/integration/examples/test_examples.py``).

The line closes after one circuit, so the domain is one periodic circuit with
``s_hat = 0``: no ends, loss cone or sheath. Its curvature drift is favourable all
along the line; the drive is the temperature gradient through parallel streaming.

Prints gamma and omega per ``k_y``. Writes ``hybrid_line.nc``, ``summary.json``
and ``mirror_hybrid.png`` to ``outputs/16_mirror_hybrid``. Under a minute on a
laptop CPU. Requires ``pip install vmex``.
"""

import json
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
from gkx.geometry import from_vmex_mirror, write_geometry_netcdf  # noqa: E402

print(f"GKX {gkx.__version__} on {jax.devices()}, route auto ([parallel])", flush=True)

CASE = Path(__file__).with_name("case.toml")
OUTPUT = Path("outputs/16_mirror_hybrid")
KY = [0.262, 0.524, 0.785, 1.047]  # k_y rho_i
NS, MPOL, NXI = 5, 4, 4  # VMEX radial surfaces, poloidal modes, axial grid
STRAIGHT_LENGTH, RETURN_RADIUS = 4.0, 2.0  # mirror legs and returns (m)
SEMI_MAJOR, SEMI_MINOR = 0.4, 0.3  # elliptical boundary section (m)
AXIAL_FLUX_DERIVATIVE = 0.02  # Psi'(s), sets the field strength
NTHETA = 32  # points along the closed line; 64 moves gamma by at most 1e-4

# ---- Equilibrium and field line ----
resolution = MirrorResolution(ns=NS, mpol=MPOL, nxi=NXI)
setup = build_stellarator_mirror_hybrid(
    resolution,
    coefficient_count=16,
    straight_length=STRAIGHT_LENGTH,
    return_radius=RETURN_RADIUS,
    semi_major=SEMI_MAJOR,
    semi_minor=SEMI_MINOR,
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
line = from_vmex_mirror(
    equilibrium.evaluated.state,
    setup.discretization,
    setup.axis,
    axial_flux_derivative=AXIAL_FLUX_DERIVATIVE,
    ntheta=NTHETA,
    arc_oversample=8,
)
OUTPUT.mkdir(parents=True, exist_ok=True)
path = write_geometry_netcdf(line, OUTPUT / "hybrid_line.nc")
bmag = np.asarray(line.bmag_profile)
print(
    f"equilibrium solved; field-line mirror ratio {bmag.max() / bmag.min():.4f}",
    flush=True,
)

# ---- k_y scan ----
case = gkx.load(CASE)
case = case.replace(geometry=replace(case.geometry, geometry_file=str(path.resolve())))
scan = gkx.scan(case, KY, show_progress=True)
print("  ky     gamma   omega  (v_ti/a)", flush=True)
for row in zip(scan.ky, scan.gamma, scan.omega):
    print("  {:.3f} {:7.4f} {:7.4f}".format(*row), flush=True)

# ---- Outputs ----
summary = {
    "mirror_ratio": float(bmag.max() / bmag.min()),
    "ky": np.asarray(scan.ky).tolist(),
    "gamma": np.asarray(scan.gamma).tolist(),
    "omega": np.asarray(scan.omega).tolist(),
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
fig, (ax_b, ax_g) = plt.subplots(1, 2, figsize=(8.6, 3.2))
z = np.asarray(line.theta)
ax_b.plot(z, bmag / bmag.min(), "k", label=r"$|B|/B_{min}$")
ax_c = ax_b.twinx()
ax_c.plot(z, np.asarray(line.cv_profile), "tab:blue", label="curvature drift")
ax_c.axhline(0.0, color="tab:blue", lw=0.6)
ax_c.set_ylabel(r"$c_v$ (< 0: favourable)", color="tab:blue")
ax_b.set(xlabel=r"$z$ (one circuit)", ylabel=r"$|B|/B_{min}$")
ax_b.set_title(f"Closed line, mirror ratio {bmag.max() / bmag.min():.3f}")
ax_g.plot(scan.ky, scan.gamma, "o-", label=r"$\gamma$")
ax_g.plot(scan.ky, scan.omega, "s-", label=r"$\omega$")
ax_g.set(xlabel=r"$k_y\rho_i$", ylabel=r"$v_{ti}/a$")
ion = case.species[0]
ax_g.set_title(f"ITG, $a/L_T$ = {ion.tprim:g}, $a/L_n$ = {ion.fprim:g}")
ax_g.legend(frameon=False, fontsize="small")
fig.tight_layout()
fig.savefig(OUTPUT / "mirror_hybrid.png", dpi=120)
print(f"wrote {OUTPUT}/hybrid_line.nc, summary.json and mirror_hybrid.png", flush=True)
