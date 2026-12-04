"""Linear ITG growth rates in a quasi-helically symmetric stellarator.

Fast path: ``case.toml`` is an HSX-like equilibrium (Nuhrenberg and Zille 1988)
whose flux tube at s = 0.64 is cut from a VMEC wout. If the wout is missing it
is solved once with vmex (``pip install vmex``, several minutes on a CPU) and
written to ``examples/vmec/``. ``gkx.scan`` gives the rates; the eigenfunction
comes from a time run at the fastest-growing ``k_y``, long enough for the mode
to emerge from the initial transient. There is no research path here: the
tutorial resolution makes the rates qualitative, and ``case_full.toml`` is the
96x96x48 quasilinear-audit deck.

The same script then runs one Landreman-Paul QA equilibrium three ways: a VMEC
wout (solved with vmex), ``case_desc.toml`` and ``case_gvec.toml``, and prints the
three growth rates side by side; DESC and GVEC are skipped when ``gkx[desc]`` or
``gkx[gvec]`` is not installed. Writes ``summary.json``, the scan files and
``linear_stellarator.png`` to ``outputs/02_linear_stellarator``. About 30 s on a
laptop CPU once the wouts exist.
"""

import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import gkx
from gkx.artifacts.plotting import set_plot_style

CASE = Path(__file__).with_name("case.toml")
VMEC_INPUT = Path(__file__).parents[1] / "vmec" / "input.NuhrenbergZille_1988_QHS"
QA_INPUT = VMEC_INPUT.with_name("input.LandremanPaul2021_QA_lowres")  # DESC/GVEC twin
OUTPUT = Path("outputs/02_linear_stellarator")
KY = [0.2, 0.4, 0.6, 0.8]  # k_y rho_i
PEAK_T_MAX = 240.0  # time run for the eigenfunction at the fastest-growing k_y

# ---- Fast path ----
case = gkx.load(CASE)
wout = Path(case.geometry.vmec_file)
qa_wout = QA_INPUT.with_name("wout_" + QA_INPUT.name.removeprefix("input.") + ".nc")
for source, target in ((VMEC_INPUT, wout), (QA_INPUT, qa_wout)):
    # vmex exits with status 2 on a loose tolerance but still writes the wout
    if not target.exists():
        print(f"solving {source.name} with vmex to create {target.name}")
        subprocess.run(
            [sys.executable, "-m", "vmex", source.name],
            cwd=source.parent,
            env={**os.environ, "JAX_PLATFORMS": "cpu"},
        )
    if not target.exists():
        raise SystemExit(f"{target.name} is missing: pip install vmex, then rerun")

scan = gkx.scan(case, KY, show_progress=True)
peak_ky = float(scan.ky[int(np.argmax(scan.gamma))])
peak = gkx.solve(
    case.replace(time=replace(case.time, t_max=PEAK_T_MAX)),
    ky_target=peak_ky,
    solver="time",
    show_progress=True,
)
for ky, gamma, omega in zip(scan.ky, scan.gamma, scan.omega):
    print(f"ky = {ky:.2f}: gamma = {gamma:+.5f}, omega = {omega:+.5f}")

# ---- One QA equilibrium from VMEC, DESC and GVEC files ----
desc = gkx.load(CASE.with_name("case_desc.toml"))
vmec = replace(desc.geometry, model="vmec", vmec_file=str(qa_wout))
three = {"VMEC": desc.replace(geometry=vmec)}
if importlib.util.find_spec("desc"):  # pip install 'gkx[desc]'
    three["DESC"] = desc
if importlib.util.find_spec("gvec"):  # pip install 'gkx[gvec]'
    three["GVEC"] = gkx.load(CASE.with_name("case_gvec.toml"))
qa = {name: np.asarray(gkx.scan(c, KY).gamma) for name, c in three.items()}
print("QA gamma  ky: " + "  ".join(f"{k:8.2f}" for k in KY))
for name, gamma in qa.items():
    print(f"{name:>13}: " + "  ".join(f"{g:8.5f}" for g in gamma))

# ---- Outputs ----
OUTPUT.mkdir(parents=True, exist_ok=True)
scan.save(OUTPUT / "scan")
summary = {
    "case": CASE.name,
    "wout": wout.name,
    "ky": np.asarray(scan.ky).tolist(),
    "gamma": np.asarray(scan.gamma).tolist(),
    "omega": np.asarray(scan.omega).tolist(),
    "peak": peak.summary(),
    "qa_gamma": {name: gamma.tolist() for name, gamma in qa.items()},
}
(OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

set_plot_style()
fig, (ax_gamma, ax_mode, ax_qa) = plt.subplots(1, 3, figsize=(13.5, 3.6))
ax_gamma.plot(scan.ky, scan.gamma, "o-", label=r"$\gamma$")
ax_gamma.plot(scan.ky, scan.omega, "s--", label=r"$\omega$")
ax_gamma.set(
    xlabel=r"$k_y\rho_i$", ylabel=r"rate $\times\,a/v_{ti}$", title="HSX-like QHS, ITG"
)
ax_gamma.legend(frameon=False)
mode = np.abs(np.asarray(peak.eigenfunction))
ax_mode.plot(peak.z, mode / mode.max())
ax_mode.set(
    xlabel="field-line coordinate",
    ylabel=r"$|\phi|/|\phi|_{\max}$",
    title=f"Eigenfunction, $k_y\\rho_i$={peak_ky:.1f}",
)
for (name, gamma), marker in zip(qa.items(), "os^"):
    ax_qa.plot(KY, gamma, marker + "-", label=name, fillstyle="none")
ax_qa.set(
    xlabel=r"$k_y\rho_i$",
    ylabel=r"$\gamma\,a/v_{ti}$",
    title="Landreman-Paul QA, three files",
)
ax_qa.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUTPUT / "linear_stellarator.png", dpi=150)
print(f"wrote {OUTPUT}/summary.json and {OUTPUT}/linear_stellarator.png")
