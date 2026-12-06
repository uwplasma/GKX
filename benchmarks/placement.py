"""Cold and warm nonlinear step time of one box on one device route.

Flat parameters, overridable from the environment (``PLACE_ROUTE=mesh4``).
Run it once per device route: ``serial`` runs on the default JAX device (pick
the platform with ``JAX_PLATFORMS=cpu`` or ``cuda``), ``meshN`` shards N
devices. Prints one JSON line per case, flushed as it finishes.

    JAX_ENABLE_X64=true GKX_X64=1 python benchmarks/placement.py
"""

import json
import os
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import jax

if int(os.environ.get("SLURM_NTASKS", "1")) > 1:  # one process per GPU under srun
    jax.distributed.initialize(
        local_device_ids=[int(os.environ.get("SLURM_LOCALID", "0"))]
    )

import gkx
from gkx.config import RuntimeParallelConfig

ROUTE = os.environ.get("PLACE_ROUTE", "serial")  # "serial" or "mesh<N>"
REGIMES = os.environ.get("PLACE_REGIMES", "es-ad,es-kin,em-ad,em-kin").split(",")
SIZES = os.environ.get("PLACE_SIZES", "low,med,high").split(",")
STEPS = int(os.environ.get("PLACE_STEPS", "10"))  # fixed rk4 steps per solve
DT = {"ad": 1.0e-3, "kin": 1.0e-5}  # small enough that the timing steps stay finite
GRIDS = {  # (Nx = Ny, ntheta, Nl, Nm) with the same moment counts on every species
    "low": (16, 16, 2, 4),
    "med": (32, 24, 4, 8),
    "high": (64, 32, 8, 16),
    "huge": (128, 32, 8, 32),  # does not fit one 40 GB GPU in x64
}
ROOT = Path(__file__).resolve().parents[1] / "examples"


def build(regime, size):
    nxy, ntheta, nl, nm = GRIDS[size]
    kin_e, em = regime.endswith("kin"), regime.startswith("em")
    case = gkx.load(ROOT / "05_kinetic_electrons" / "case.toml")
    ions = replace(case.species[0], Nl=nl, Nm=nm)
    species = [ions, replace(case.species[1], Nl=nl, Nm=nm)] if kin_e else [ions]
    physics = replace(
        case.physics,
        adiabatic_electrons=not kin_e,
        electromagnetic=em,
        electrostatic=not em,
        use_apar=em,
        beta=1.0e-4 if em else 0.0,
    )
    terms = replace(case.terms, apar=1.0 if em else 0.0)
    nsteps, dt = STEPS, DT[regime.split("-")[1]]
    parallel = RuntimeParallelConfig()
    if ROUTE.startswith("mesh"):
        parallel = RuntimeParallelConfig(
            auto=True, num_devices=int(ROUTE[4:]), strict_identity=False
        )
    return case.replace(
        species=species,
        physics=physics,
        terms=terms,
        grid=replace(case.grid, Nx=nxy, Ny=nxy, ntheta=ntheta),
        run=replace(case.run, Nl=nl, Nm=nm),
        time=replace(
            case.time,
            t_max=nsteps * dt,
            dt=dt,
            method="rk4",
            fixed_dt=True,
            sample_stride=nsteps,
            diagnostics_stride=nsteps,
        ),
        parallel=parallel,
    )


def device_peak_gib():
    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    peaks = [s.get("peak_bytes_in_use") for s in stats if s]
    if peaks:
        return round(max(peaks) / 2**30, 3)
    scale = 2**30 if sys.platform == "darwin" else 2**20  # ru_maxrss: bytes, KiB
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 3)


for regime in REGIMES:
    for size in SIZES:
        row = {
            "route": ROUTE,
            "platform": jax.default_backend(),
            "devices": len(jax.devices()),
            "cpu_threads": os.cpu_count(),
            "regime": regime,
            "size": size,
            "grid": GRIDS[size],
            "steps": STEPS,
        }
        if jax.process_index() == 0:
            print(f"start {regime} {size}", flush=True)
        try:
            case = build(regime, size)
            times = []
            for _ in range(2):  # cold (compiles), then warm
                t0 = time.perf_counter()
                result = gkx.solve(case)
                jax.block_until_ready(result.diagnostics.Wg_t)
                times.append(time.perf_counter() - t0)
            row.update(
                cold_s=round(times[0], 3),
                warm_s=round(times[1], 3),
                warm_ms_per_step=round(1e3 * times[1] / STEPS, 2),
                finite=bool(jax.numpy.isfinite(result.diagnostics.Wg_t[-1])),
                peak_gib=device_peak_gib(),
            )
        except Exception as exc:  # an out-of-memory or unsupported cell is data
            row.update(error=f"{type(exc).__name__}: {str(exc)[:160]}")
        if jax.process_index() == 0:
            print(json.dumps(row), flush=True)
