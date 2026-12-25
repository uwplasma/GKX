"""Layer-0 diagnostic contract types shared by solvers and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12

__all__ = [
    "ArrayLike",
    "CFL_SCALE_LABELS",
    "FREE_ENERGY_BUDGET_LABELS",
    "CHAIN_RESIDUAL_GATE",
    "CHAIN_RESIDUAL_GATE_FLOAT32",
    "ResolvedDiagnostics",
    "SimulationDiagnostics",
    "step_status_payload",
]

# Gates on the chain IMEX factor's structural residual, above which a run that
# was accepted reports "uncertified". float64: 1e-6, the build gate. float32: the
# build accepts up to 5e-2; round-off alone leaves 3e-4 to 5.5e-3 on the shipped
# decks and a structural error 2.6e-2 or more, so 1e-2 separates the two.
CHAIN_RESIDUAL_GATE = 1.0e-6
CHAIN_RESIDUAL_GATE_FLOAT32 = 1.0e-2

ArrayLike = jnp.ndarray | np.ndarray

# Ordering of ``SimulationDiagnostics.cfl_scales``. A fixed-length float vector
# rather than a nested dataclass so every existing diagnostic pathway -- device
# transfer, npz spill, concatenation -- keeps treating it as one more array and
# needs no special case.
CFL_SCALE_LABELS: tuple[str, ...] = (
    "omega_magnetic_drift_radial",
    "omega_magnetic_drift_binormal",
    "omega_parallel_streaming",
    "dt_cfl_numerator",
    "dt_min",
    "dt_max",
)


# Columns of ``SimulationDiagnostics.free_energy_budget``
# (gkx.operators.nonlinear.rhs.free_energy_budget): the free energy, its rate over
# the last step, the rate of each right-hand-side term, and the residual.
FREE_ENERGY_BUDGET_LABELS: tuple[str, ...] = (
    "W",
    "dWdt",
    "drive",
    "streaming",
    "mirror",
    "curvature",
    "gradb",
    "collisions",
    "hypercollisions",
    "hyperdiffusion",
    "end_damping",
    "nonlinear",
    "residual",
)


@dataclass(frozen=True)
class ResolvedDiagnostics:
    """Optional resolved nonlinear diagnostics stored per sample."""

    Phi2_kxt: ArrayLike | None = None
    Phi2_kyt: ArrayLike | None = None
    Phi2_kxkyt: ArrayLike | None = None
    Phi2_zt: ArrayLike | None = None
    Phi2_zonal_t: ArrayLike | None = None
    Phi2_zonal_kxt: ArrayLike | None = None
    Phi2_zonal_zt: ArrayLike | None = None
    Phi_zonal_mode_kxt: ArrayLike | None = None
    Phi_zonal_line_kxt: ArrayLike | None = None
    Wg_kxst: ArrayLike | None = None
    Wg_kyst: ArrayLike | None = None
    Wg_kxkyst: ArrayLike | None = None
    Wg_zst: ArrayLike | None = None
    Wg_lmst: ArrayLike | None = None
    Wphi_kxst: ArrayLike | None = None
    Wphi_kyst: ArrayLike | None = None
    Wphi_kxkyst: ArrayLike | None = None
    Wphi_zst: ArrayLike | None = None
    Wapar_kxst: ArrayLike | None = None
    Wapar_kyst: ArrayLike | None = None
    Wapar_kxkyst: ArrayLike | None = None
    Wapar_zst: ArrayLike | None = None
    HeatFlux_kxst: ArrayLike | None = None
    HeatFlux_kyst: ArrayLike | None = None
    HeatFlux_kxkyst: ArrayLike | None = None
    HeatFlux_zst: ArrayLike | None = None
    HeatFluxES_kxst: ArrayLike | None = None
    HeatFluxES_kyst: ArrayLike | None = None
    HeatFluxES_kxkyst: ArrayLike | None = None
    HeatFluxES_zst: ArrayLike | None = None
    HeatFluxApar_kxst: ArrayLike | None = None
    HeatFluxApar_kyst: ArrayLike | None = None
    HeatFluxApar_kxkyst: ArrayLike | None = None
    HeatFluxApar_zst: ArrayLike | None = None
    HeatFluxBpar_kxst: ArrayLike | None = None
    HeatFluxBpar_kyst: ArrayLike | None = None
    HeatFluxBpar_kxkyst: ArrayLike | None = None
    HeatFluxBpar_zst: ArrayLike | None = None
    ParticleFlux_kxst: ArrayLike | None = None
    ParticleFlux_kyst: ArrayLike | None = None
    ParticleFlux_kxkyst: ArrayLike | None = None
    ParticleFlux_zst: ArrayLike | None = None
    ParticleFluxES_kxst: ArrayLike | None = None
    ParticleFluxES_kyst: ArrayLike | None = None
    ParticleFluxES_kxkyst: ArrayLike | None = None
    ParticleFluxES_zst: ArrayLike | None = None
    ParticleFluxApar_kxst: ArrayLike | None = None
    ParticleFluxApar_kyst: ArrayLike | None = None
    ParticleFluxApar_kxkyst: ArrayLike | None = None
    ParticleFluxApar_zst: ArrayLike | None = None
    ParticleFluxBpar_kxst: ArrayLike | None = None
    ParticleFluxBpar_kyst: ArrayLike | None = None
    ParticleFluxBpar_kxkyst: ArrayLike | None = None
    ParticleFluxBpar_zst: ArrayLike | None = None
    TurbulentHeating_kxst: ArrayLike | None = None
    TurbulentHeating_kyst: ArrayLike | None = None
    TurbulentHeating_kxkyst: ArrayLike | None = None
    TurbulentHeating_zst: ArrayLike | None = None


@dataclass(frozen=True)
class SimulationDiagnostics:
    """Streaming diagnostics at each sample time."""

    t: ArrayLike
    dt_t: ArrayLike
    dt_mean: ArrayLike
    gamma_t: ArrayLike
    omega_t: ArrayLike
    Wg_t: ArrayLike
    Wphi_t: ArrayLike
    Wapar_t: ArrayLike
    heat_flux_t: ArrayLike
    particle_flux_t: ArrayLike
    energy_t: ArrayLike
    heat_flux_species_t: ArrayLike | None = None
    particle_flux_species_t: ArrayLike | None = None
    turbulent_heating_t: ArrayLike | None = None
    turbulent_heating_species_t: ArrayLike | None = None
    phi_mode_t: ArrayLike | None = None
    # Run-constant CFL scales laid out as CFL_SCALE_LABELS, or None when the
    # integrator did not run an adaptive CFL step. dt_t alone cannot say *why* a
    # surface got slow; with these six numbers the recorded dt trajectory
    # inverts back to the CFL frequency and its per-term split.
    cfl_scales: ArrayLike | None = None
    # (t, len(FREE_ENERGY_BUDGET_LABELS)), or None when the run did not record it.
    free_energy_budget: ArrayLike | None = None
    # The same by |ky|, (t, ky, len(FREE_ENERGY_BUDGET_LABELS)); sums to the above.
    free_energy_budget_ky: ArrayLike | None = None
    resolved: ResolvedDiagnostics | None = None
    # Steps rk4-pi rejected (state kept, dt_t = 0) and the chain IMEX factor's
    # residual measured at build; None when the run did not measure them.
    rejected_steps: ArrayLike | int | None = None
    chain_residual: ArrayLike | float | None = None


def step_status_payload(diag: SimulationDiagnostics | None) -> dict[str, Any]:
    """Rejected-step count, chain-factor residual and the status they imply.

    ``rejected_steps`` is an integer for every run: 0 when the stepper cannot reject
    (fixed step), the count of ``dt_t == 0`` samples when no chunk loop counted them.
    ``chain_factor_residual`` is null when no chain factor was built; a non-finite
    residual is written as null too (JSON has no NaN) and the status is "uncertified".
    """

    if diag is None:
        return {}
    raw = None if diag.chain_residual is None else np.asarray(diag.chain_residual)
    res = None if raw is None else float(raw)
    single = raw is not None and raw.dtype == np.float32
    gate = CHAIN_RESIDUAL_GATE_FLOAT32 if single else CHAIN_RESIDUAL_GATE
    if diag.rejected_steps is not None:
        rej = int(np.asarray(diag.rejected_steps))
    else:
        rej = int(np.sum(np.asarray(diag.dt_t) == 0.0)) if diag.dt_t is not None else 0
    bad = res is not None and not res <= gate
    return {
        "rejected_steps": rej,
        "chain_factor_residual": res if res is None or np.isfinite(res) else None,
        "status": "uncertified" if bad else "ok",
    }
