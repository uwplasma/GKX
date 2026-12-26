"""Lower the linear ITG growth rate of a QA stellarator by moving its boundary.

VMEX solves the equilibrium, VMEX hands GKX the flux-tube geometry at s = 0.5,
and GKX computes the dominant linear eigenvalue on a few binormal wavenumbers.
The objective is the sum of those growth rates; aspect ratio and mean iota are
held at their seed values by least-squares penalty rows. VMEX assembles the
exact Jacobian of every row in forward mode (implicit equilibrium response,
implicit eigenvalue derivative), and SciPy's ``least_squares`` takes a few steps
in the lowest boundary harmonics.

The gradients are those of ``../02_linear_stellarator/case.toml``. The growth rate is a linear proxy for turbulent transport, not transport.

Prints a finite-difference check of one Jacobian column, the objective before
and after, and the growth rates of both shapes on a finer grid. Writes
``summary.json`` and ``vmex_optimization.png`` to
``outputs/10_vmex_optimization``. About 30 s on a laptop CPU, compilation
included. Requires ``pip install vmex``.
"""

import json
import time
from dataclasses import replace
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
import vmex as vj
from scipy.optimize import least_squares
from vmex import optimize as opt
from vmex.core.turbulence import turbulent_growth_rate

import gkx


SEED = Path(__file__).parents[1] / "vmec" / "input.LandremanPaul2021_QA_lowres"
OUTPUT = Path("outputs/10_vmex_optimization")
MPOL = 4  # equilibrium poloidal and toroidal mode count
NS = 11  # radial surfaces of the equilibrium
MAX_MODE = 1  # boundary harmonics with |m|, |n| <= MAX_MODE are varied
S, ALPHA = 0.5, 0.0  # flux tube: normalized toroidal flux and field-line label
# Binormal wavenumbers ky = 2 pi k / LY whose growth rates are summed:
KY_INDICES = (1, 2)
LY = 12.0  # binormal box length in rho_ref
A_OVER_LT, A_OVER_LN = 3.0, 1.0  # ion temperature and density gradients, a/L
NL, NM, NTHETA = 2, 4, 16  # Laguerre, Hermite and parallel resolution
FINER = (4, 10, 32)  # the same three for a check of the seed and final shapes
CONSTRAINT_WEIGHT = 1.0e2  # penalty weight of aspect ratio and mean iota (relative)
MAX_NFEV = 12  # residual evaluations spent by least_squares
STEP = 0.01  # x_scale of each boundary coefficient, in metres
FD_INDEX = 0  # boundary coefficient of the finite-difference check
FD_STEP = 1.0e-5  # its central-difference step

print(f"GKX {gkx.__version__} on {jax.devices()}")


def growth_rate(state, runtime, grid=(NL, NM, NTHETA)):
    """Sum of the dominant linear growth rates over KY_INDICES (v_ti / a)."""
    return sum(
        turbulent_growth_rate(
            state,
            runtime,
            s=S,
            alpha=ALPHA,
            ntheta=grid[2],
            selected_ky_index=k,
            n_laguerre=grid[0],
            n_hermite=grid[1],
            ly=LY,
            a_over_lt=A_OVER_LT,
            a_over_ln=A_OVER_LN,
        )
        for k in KY_INDICES
    )


start = time.perf_counter()
inp = vj.VmecInput.from_file(SEED).change_resolution(
    mpol=MPOL, ntor=MPOL, ntheta=2 * MPOL + 6, nzeta=2 * MPOL + 4
)
inp = replace(
    inp,
    ns_array=np.array([NS]),
    ftol_array=np.array([1e-11]),
    niter_array=np.array([3000]),
)
seed = opt.solve_equilibrium(inp)
aspect0 = float(opt.aspect_ratio(seed.state, seed.runtime))
iota0 = float(opt.mean_iota(seed.state, seed.runtime))
gamma0 = float(growth_rate(seed.state, seed.runtime))
problem = opt.VmecProblem.from_tuples(
    inp,
    [
        (growth_rate, 0.0, 1.0 / gamma0**2),
        (opt.aspect_ratio, aspect0, CONSTRAINT_WEIGHT / aspect0**2),
        (opt.mean_iota, iota0, CONSTRAINT_WEIGHT / iota0**2),
    ],
    max_mode=MAX_MODE,
    restart_from=seed,
)
print(f"varied coefficients: {problem.dof_names}")

# ---- Finite-difference check of one Jacobian column ----
x0 = np.asarray(problem.x0)
jac = np.asarray(problem.residual_jac(x0))[:, FD_INDEX]
dx = np.zeros_like(x0)
dx[FD_INDEX] = FD_STEP
fd = (np.asarray(problem.residual(x0 + dx)) - np.asarray(problem.residual(x0 - dx))) / (
    2 * FD_STEP
)
fd_error = np.linalg.norm(jac - fd) / np.linalg.norm(fd)
print(
    f"d residual / d {problem.dof_names[FD_INDEX]}: autodiff {jac}, central FD {fd}",
)
print(f"relative error {fd_error:.2e}")

# ---- Optimize ----
cost, last = [], {}


def residual(x):
    """Residual rows of the problem, kept for the record of the objective."""
    last["rows"] = np.asarray(problem.residual(x))
    return last["rows"]


def jacobian(x):
    """Record the objective: SciPy calls this at the seed and after each accepted step."""
    cost.append(float(last["rows"] @ last["rows"]))
    return problem.residual_jac(x)


result = least_squares(
    residual,
    x0,
    jac=jacobian,
    x_scale=STEP,
    max_nfev=MAX_NFEV,
)
final = problem.equilibrium_from_x(result.x)
gamma1 = float(growth_rate(final.state, final.runtime))
aspect1 = float(opt.aspect_ratio(final.state, final.runtime))
iota1 = float(opt.mean_iota(final.state, final.runtime))
print(
    f"growth rate sum {gamma0:.4f} -> {gamma1:.4f} ({100 * (gamma1 / gamma0 - 1):+.1f}%)",
)
finer = [float(growth_rate(e.state, e.runtime, FINER)) for e in (seed, final)]
print(
    f"same shapes at (Nl, Nm, ntheta) = {FINER}: {finer[0]:.4f} -> {finer[1]:.4f} "
    f"({100 * (finer[1] / finer[0] - 1):+.1f}%)",
)
print(
    f"aspect ratio {aspect0:.3f} -> {aspect1:.3f}, mean iota {iota0:.4f} -> {iota1:.4f}",
)
print(
    f"{result.nfev} residual and {result.njev} Jacobian evaluations, "
    f"{time.perf_counter() - start:.0f} s",
)

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "fd_relative_error": float(fd_error),
    "growth_rate_sum": [gamma0, gamma1],
    "growth_rate_sum_finer": finer,
    "aspect_ratio": [aspect0, aspect1],
    "mean_iota": [iota0, iota1],
    "objective": cost,
    "residual_evaluations": int(result.nfev),
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
fig, (ax_cost, ax_shape) = plt.subplots(1, 2, figsize=(8.0, 3.2))
ax_cost.semilogy(cost, "o-")
ax_cost.set(xlabel="iteration", ylabel=r"$\sum r_i^2$", title="Objective")
theta = np.linspace(0, 2 * np.pi, 200)
for label, x in (("seed", x0), ("optimized", result.x)):
    boundary = problem.input_from_x(x)
    m = np.arange(boundary.rbc.shape[1])
    r = boundary.rbc.sum(axis=0) @ np.cos(np.outer(m, theta))
    z = boundary.zbs.sum(axis=0) @ np.sin(np.outer(m, theta))
    ax_shape.plot(r, z, label=label)
ax_shape.set(
    xlabel="R (m)", ylabel="Z (m)", title=r"Boundary at $\phi=0$", aspect="equal"
)
ax_shape.legend(frameon=False, loc="center")
fig.tight_layout()
fig.savefig(OUTPUT / "vmex_optimization.png", dpi=110)
print(f"wrote {OUTPUT}/summary.json and vmex_optimization.png")
