"""Electromagnetic ITG in Cyclone geometry with A_parallel.

Fast path: ``case.toml`` (kinetic ions, adiabatic electrons, A_parallel on,
beta = 0.015) solved with ``gkx.solve`` at the deck's ``k_y rho_i = 0.3``.

Research path: the kinetic ballooning mode (KBM). ``case_full.toml`` is GX's linear
KBM benchmark: circular Miller Cyclone surface, kinetic electrons (mass ratio
0.00027), A_parallel at beta = 0.015, solved with the Krylov eigensolver at
``KBM_RESOLUTION`` = (Nl, Nm) and compared with GX's output for the same input
(``src/gkx/data/kbm_reference.csv``). The tutorial (2, 8) takes about 20 s on a laptop
CPU and gives gamma = 0.332, 6% above GX's 0.3137 at k_y = 0.3. The deck's own
(16, 48), GX's resolution, gives gamma = 0.3128 and omega = 1.0775 against GX's 0.3137
and 1.0759 (about half an hour on a 16 GB GPU); set the constant to None to use it.

Prints gamma and omega of each run and the KBM comparison. Writes ``summary.json``,
the run files and ``electromagnetic.png`` (potential trace and eigenfunction) to
``outputs/06_electromagnetic``. A few seconds for the fast path on a laptop CPU.
"""

import json
from pathlib import Path

import jax
import numpy as np

import gkx

print(f"GKX {gkx.__version__} on {jax.devices()}, route auto ([parallel])", flush=True)

CASE = Path(__file__).with_name("case.toml")
CASE_KBM = Path(__file__).with_name("case_full.toml")
KBM_RESOLUTION = (2, 8)  # (Nl, Nm); None keeps the deck's (16, 48)
OUTPUT = Path("outputs/06_electromagnetic")

# ---- Fast path ----
case = gkx.load(CASE)
print(f"beta = {case.physics.beta}, A_parallel = {case.physics.use_apar}", flush=True)
result = gkx.solve(case, show_progress=True)
print(
    f"ky = {result.ky:.2f}: gamma = {result.gamma:+.4f}, omega = {result.omega:+.4f}",
    flush=True,
)

# ---- Research path: kinetic ballooning mode ----
kbm_case = gkx.load(CASE_KBM)
nl_nm = (
    {} if KBM_RESOLUTION is None else dict(Nl=KBM_RESOLUTION[0], Nm=KBM_RESOLUTION[1])
)
kbm = gkx.solve(kbm_case, show_progress=True, **nl_nm)
data = np.genfromtxt(
    Path(gkx.__file__).parent / "data" / "kbm_reference.csv", delimiter=",", names=True
)
ref = data[int(np.argmin(np.abs(data["ky"] - kbm.ky)))]
print(
    f"KBM ky = {kbm.ky:.2f}: gamma = {kbm.gamma:+.4f}, omega = {kbm.omega:+.4f}",
    flush=True,
)
print(
    f"GX reference: gamma = {ref['gamma']:+.4f}, omega = {ref['omega']:+.4f}",
    flush=True,
)

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
result.save(OUTPUT / "run")
summary = {
    "case": CASE.name,
    "beta": case.physics.beta,
    **result.summary(),
    "kbm": {
        "case": CASE_KBM.name,
        "gamma": kbm.gamma,
        "omega": kbm.omega,
        "gamma_gx": float(ref["gamma"]),
        "omega_gx": float(ref["omega"]),
    },
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
fig, _ = gkx.plot(result)
fig.savefig(OUTPUT / "electromagnetic.png", dpi=150)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/electromagnetic.png", flush=True)
