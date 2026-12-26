"""Independent k_y scan dispatched to parallel workers.

Fast path: ``case.toml`` has a ``[parallel]`` block with ``strategy = "batch"``
and two thread workers, so ``gkx.scan`` runs each ``k_y`` as an ordinary
single-``k_y`` linear solve in its own worker and gathers the results in input
order. Research path: the same scan with ``strategy = "serial"``, to check that
the parallel rates are identical to the serial ones. Device path, when JAX sees
more than one device (several GPUs): each thread pins its ``k_y`` to one device
with ``jax.default_device``, so the solves run on different GPUs at once.

The deck's ``(Nl, Nm) = (2, 4)`` keeps the scan short; its growth rates are 55 to
115% above those at ``(12, 32)``, a grid that is not settled either.

Prints gamma and omega per ``k_y``, the worker summary and the identity check.
Writes ``summary.json`` and ``parallel_scan.png`` to ``outputs/11_parallel_scan``.
About ten seconds on a laptop CPU.
"""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np

import gkx

print(f"GKX {gkx.__version__} on {jax.devices()}")

CASE = Path(__file__).with_name("case.toml")
OUTPUT = Path("outputs/11_parallel_scan")
KY = [0.1, 0.2, 0.3, 0.4]  # k_y rho_i points, one worker task each

# ---- Fast path ----
case = gkx.load(CASE)
parallel = gkx.scan(case, KY, show_progress=True)
info = parallel.parallel or {}
for ky, gamma, omega in zip(parallel.ky, parallel.gamma, parallel.omega):
    print(f"ky = {ky:.2f}: gamma = {gamma:+.5f}, omega = {omega:+.5f}")
print(
    f"strategy = {info.get('strategy')}, executor = {info.get('executor')}, "
    f"workers = {info.get('effective_workers')}",
)

print("coarse velocity grid: these growth rates are not converged, see case.toml")

# ---- Research path: the serial scan as a reference ----
serial = gkx.scan(case.replace(parallel=replace(case.parallel, strategy="serial")), KY)
identical = bool(
    np.array_equal(parallel.gamma, serial.gamma)
    and np.array_equal(parallel.omega, serial.omega)
)
print(f"parallel scan identical to serial scan: {identical}")

# ---- Device path: one k_y per device, threads pinned with jax.default_device ----
devices = jax.devices()
if len(devices) > 1:
    one = case.replace(parallel=replace(case.parallel, strategy="serial"))

    def on_device(i, ky):
        with jax.default_device(devices[i % len(devices)]):
            return gkx.scan(one, [ky])

    with ThreadPoolExecutor(len(devices)) as pool:
        per_device = list(pool.map(on_device, range(len(KY)), KY))
    gamma = np.concatenate([np.asarray(r.gamma) for r in per_device])
    spread = float(np.max(np.abs(gamma - np.asarray(serial.gamma))))
    print(
        f"one k_y per device on {len(devices)} devices: max |gamma - serial| = {spread:.1e}",
    )

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
summary = {
    "ky": np.asarray(parallel.ky).tolist(),
    "gamma": np.asarray(parallel.gamma).tolist(),
    "omega": np.asarray(parallel.omega).tolist(),
    "parallel": info,
    "identical_to_serial": identical,
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
fig, _ = gkx.plot(parallel)
fig.savefig(OUTPUT / "parallel_scan.png", dpi=150)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/parallel_scan.png")
