# GKX

[![Release](https://img.shields.io/github/v/release/uwplasma/GKX?display_name=tag)](https://github.com/uwplasma/GKX/releases)
[![PyPI](https://img.shields.io/pypi/v/gkx.svg)](https://pypi.org/project/gkx/)
[![CI](https://github.com/uwplasma/GKX/actions/workflows/ci.yml/badge.svg)](https://github.com/uwplasma/GKX/actions/workflows/ci.yml)
[![Coverage](https://codecov.io/gh/uwplasma/GKX/graph/badge.svg)](https://codecov.io/gh/uwplasma/GKX)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue.svg)](pyproject.toml)
[![Docs](https://readthedocs.org/projects/gkx/badge/?version=latest)](https://gkx.readthedocs.io)

GKX is a gyrokinetic code for turbulence and stability in tokamaks,
stellarators and magnetic mirrors. It is written for physicists and device
designers who need growth rates, turbulent heat fluxes and their derivatives
with respect to the equilibrium. GKX solves the flux-tube gyrokinetic equations
in a Hermite-Laguerre velocity basis with JAX, on CPUs and GPUs, from a TOML
deck or from Python. Linear growth rates and fixed-step nonlinear heat-flux
windows are differentiable, equilibrium included, and the tests compare those
gradients with finite differences on CPU. The adaptive-step nonlinear run and
its saturation stop are not differentiated.

<img src="docs/_static/tokamak_turbulence.webp" width="760" alt="Animated: Cyclone ITG with Boltzmann electrons beside its ETG image with Boltzmann ions, from linear growth to saturation; the potential at the outboard midplane of each, above the heat flux of each against time">

## Install

```bash
pip install gkx
```

Python 3.10 or newer. The wheel installs CPU JAX; for GPUs add an accelerator
JAX wheel ([JAX install guide](https://docs.jax.dev/en/latest/installation.html)).
Every input except DESC, GVEC and in-memory VMEX states works out of the box;
those need one more package each ([Geometry](#geometry)).

## Quickstart

```bash
gkx                                           # linear Cyclone ITG: prints gamma and omega
git clone https://github.com/uwplasma/GKX && cd GKX    # the example decks
gkx examples/03_nonlinear_tokamak/case.toml --out tools_out/cyclone.out.nc  # nonlinear, to t = 10
```

```python
import gkx

case = gkx.load("examples/01_linear_tokamak/case.toml")
result = gkx.solve(case, ky_target=0.3, Nl=case.run.Nl, Nm=case.run.Nm)
print(result.gamma, result.omega)
```

A nonlinear run stops when heat flux, field energy and free energy are
stationary, or reports that it did not; with `--out` it writes figures, a restartable
NetCDF bundle and the resolved deck. [Inputs](docs/inputs.rst) lists every deck key;
[guidance](docs/guidance.rst) the defaults and the settings for kinetic electrons
and electromagnetic runs. `gkx doctor case.toml` reports the machine, the
packages and the devices for a support request
([parallelization](docs/parallelization.rst)).

## What GKX does

### Tokamak turbulence: ITG and ETG

The movie above is the Cyclone base case [Dimits et al. 2000] at the resolution
of the GX paper, run twice: ion-temperature-gradient (ITG) turbulence with
Boltzmann electrons, and its electron-scale image (ETG) with Boltzmann ions. Both
grow the same linear mode [Jenko et al. 2000]. Zonal flows break the ITG mode
into eddies; ETG keeps radial streamers and does not saturate in this box. The
ITG heat flux with the paper's collisions is Q_i = 6.98 +- 0.02 gyro-Bohm units,
against 7.2 from GX and 7.2 +- 0.8 in the GX paper [Mandell et al. 2024]; with
converged velocity and k_y resolution it is 8.2 +- 0.2 ([validation](docs/validation.rst)).

### Stellarator turbulence: QA, QH and QI

<img src="docs/_static/stellarator_turbulence.webp" width="760" alt="Animated: ITG on quasi-axisymmetric, quasi-helically symmetric and quasi-isodynamic stellarators from linear growth to saturation; the potential on each flux surface along the simulated line, above the ion heat flux of each">

One deck, [example 04](examples/04_nonlinear_stellarator/case_full.toml), on
quasi-axisymmetric, quasi-helically symmetric and quasi-isodynamic equilibria
from [examples/vmec](examples/vmec). All three saturate by t = 50, at Q_i = 8.0,
7.5 and 6.2 gyro-Bohm units. These are short runs on one poloidal turn;
[guidance](docs/guidance.rst) has the converged settings.

### Mirrors

<img src="docs/_static/mirror_turbulence.webp" width="760" alt="Animated: left, ITG turbulence in a periodic mirror cell, the potential on the flux tube and at the midplane; right, a density pulse in an open mirror cell losing passing ions and electrons to absorbing and to sheath walls; below, the heat flux and the fraction of particles kept">

`geometry.model = "mirror"` builds an axisymmetric mirror cell from its mirror
ratio, length and radius ([geometry](docs/geometry.rst)). The cell is periodic by
default, one of a closed chain of mirrors: its linear mode grows at the
interchange rate to 4% ([example 15](examples/15_mirror)), and the left of the
movie is its turbulence, at an illustrative resolution.

`grid.boundary = "open"` ends the line at two walls. Absorbing walls take every
particle that reaches them; `grid.open_wall = "sheath"` adds the linearised
conducting sheath, which reflects slow electrons
([numerics](docs/numerics.rst)). On the right of the movie a density pulse
loses its passing particles and keeps the trapped ones: 0.87 of the ions against
0.86 from the orbits, and 0.95 of the electrons with the sheath against 0.96
([example 18](examples/18_open_mirror)). The background stays a Maxwellian, so
this is the linear response of an open flux tube, not a confinement calculation.

`gkx.geometry.from_vmex_mirror` takes a closed field line of a VMEX
stellarator-mirror hybrid, where ITG at a/L_T = 6 grows at 0.10-0.21 v_ti/a for
k_y rho_i = 0.26-1.05 ([example 16](examples/16_mirror_hybrid/run.py)).

### Linear stability against GX, GS2 and stella

<img src="docs/_static/four_code_linear.png" width="860" alt="Growth rate, real frequency and growth-rate deviation from GKX for GKX, GX, GS2 and stella: Cyclone with adiabatic and kinetic electrons, a finite-beta scan, and W7-X">

The adiabatic Cyclone growth rate at k_y rho_i = 0.3 is 0.1255 in GKX and GX,
0.1254 in GS2 and 0.1252 in stella; at matched line length GS2 and stella are
within 5% with kinetic electrons and GS2 within 7% at finite beta ([validation](docs/validation.rst)).

### Zonal flows

<img src="docs/_static/zonal_flows.webp" width="760" alt="Flux-surface-averaged potential of a zonal flow against time: the geodesic acoustic mode oscillation and the Rosenbluth-Hinton residual, collisionless and with collisions">

A zonal flow rings at the geodesic acoustic mode and settles to the
Rosenbluth-Hinton residual [Rosenbluth and Hinton 1998]: 0.096 at
(Nl, Nm) = (6, 16) (`python examples/14_zonal_flows/run.py`) and 0.093 at (12, 36)
([validation](docs/validation.rst)), against 0.0916 from theory.

### Collisions

<img src="docs/_static/collision_validation.png" width="860" alt="Collisional trapped-electron mode growth rate against velocity resolution with GS2 and stella; zonal-flow damping of the GKX operators against theory">

GKX has five collision operators, linearized Landau by default ([operators](docs/operators.rst)).
On a collisional trapped-electron mode Landau gives 0.2587 +- 0.0006 against
0.2666 (GS2) and 0.2575 (stella), and every operator damps a zonal flow to
0.0051-0.006 against 0.0051 from theory ([validation](docs/validation.rst)).

### Flow shear

<img src="docs/_static/flow_shear.png" width="760" alt="Cyclone ion heat flux against constant shearing rate for GKX and GX at nx = 192 and 64, and against the peak shear of a four-period zonal flow for two seeds">

`[physics] exb_shear` and `zonal_flow` impose a sheared ExB flow. At
gamma_E = 0.2 v_t/a the Cyclone heat flux falls to 7% of its unsheared value,
against 6% in GX ([numerics](docs/numerics.rst)).

### Derivatives and optimization

<img src="docs/_static/nonlinear_autodiff_validation.png" width="760" alt="Nonlinear adjoint memory against checkpointing, and the window-averaged heat-flux derivative from the adjoint and from finite differences">

Nonlinear heat-flux derivatives use a checkpointed discrete adjoint over a finite
post-saturation window, compared in the figure with centered finite differences on
Cyclone. Compare these derivatives with finite differences across perturbation
sizes and window lengths; assess a design change with independent long simulations
([nonlinear autodiff](docs/nonlinear_autodiff.rst)). With [VMEX](https://github.com/uwplasma/vmex) the
[optimization example](examples/10_vmex_optimization/run.py) lowers a linear
growth rate at fixed aspect ratio and mean iota in about 30 s on a laptop
([stellarator optimization](docs/stellarator_optimization.rst)).

### Performance

<img src="docs/_static/four_code_speed.png" width="860" alt="Wall time of one linear k_y at 1% growth-rate accuracy and of the nonlinear Cyclone run to t = 400: GKX and GX on one A100 GPU, GS2 and stella on AMD EPYC cores; heat flux of each run">

On one NVIDIA A100 of a NERSC Perlmutter GPU node, GKX takes 2.1 s for one
linear k_y of Cyclone at 1% accuracy (11 s with compilation) and 35 s for the
nonlinear Cyclone run to t = 400 (54 s with compilation); GX takes 15 s and
136 s on the same GPU. Hardware and the timing basis are in
[validation](docs/validation.rst), multi-device runs in
[parallelization](docs/parallelization.rst).

On a cluster, launch one process per GPU as one step and `gkx` joins it:
`srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none gkx case.toml`. The first
task writes the outputs. The tasks share the kinetic-electron IMEX chain solve
(a production-size step 1.7 times faster on 4 A100s than on one, 2.0 times on
16), and the species-Hermite mesh of `[parallel]` splits explicit runs.
`gkx scan --workers N` runs k_y points side by side.
Limits, memory per GPU and measurements are in
[parallelization](docs/parallelization.rst).

`[parallel] auto = true` chooses the device route for one nonlinear run (auto
placement applies to nonlinear runs only): serial while the state fits one
device, a multi-device mesh when it does not. The run prints the route it chose
before it compiles; `num_devices = 1` forces serial and `num_devices = N` forces
an N-device mesh ([placement](docs/parallelization.rst)). Without `auto`, and for
linear and scan runs, the run is serial on the default device and prints that
route.

## Geometry

| Input | Selected by | Install |
|---|---|---|
| s-alpha (default), Miller, slab, mirror cell | `model = "s-alpha"`, `"miller"`, `"slab"`, `"mirror"` | `pip install gkx` |
| VMEC or VMEX wout (`.nc`) | `[geometry] equilibrium_file` | `pip install gkx` |
| GX-style geometry file (`*.eik.nc`) | `model = "eik"`, `geometry_file` | `pip install gkx` |
| DESC equilibrium (`.h5`), or in memory | `equilibrium_file`; `gkx.geometry.desc_to_wout(eq, path)` | `pip install gkx` |
| GVEC state (`*_State_*.dat`), or its run directory with `model = "gvec"` | `equilibrium_file` | `pip install gkx` |
| VMEX state in memory, differentiable; VMEX stellarator-mirror line | `gkx.geometry.from_vmex`, `from_vmex_mirror` | `pip install vmex` |

DESC and GVEC files are converted once to a cached wout, so that path is not
differentiable ([geometry](docs/geometry.rst)).

## Examples

One directory per step of the [tutorial](docs/tutorials.rst). Each `run.py` is a
flat script with a small deck that runs on a laptop; `case_full.toml`, where
present, is the literature-resolution deck ([examples/](examples)).

| Example | Level | Case |
|---|---|---|
| [01](examples/01_linear_tokamak) | linear | Cyclone ITG growth rates, s-alpha and Miller |
| [02](examples/02_linear_stellarator) | linear | QHS stellarator; one QA from VMEC, DESC and GVEC |
| [03](examples/03_nonlinear_tokamak) | nonlinear | Cyclone ITG to saturation |
| [04](examples/04_nonlinear_stellarator) | nonlinear | QHS stellarator ITG turbulence |
| [05](examples/05_kinetic_electrons) | kinetic electrons | tokamak and QA stellarator |
| [06](examples/06_electromagnetic) | electromagnetic | kinetic ballooning mode against GX |
| [07](examples/07_collisions) | collisions | every collision operator on one ITG case |
| [08](examples/08_quasilinear) | quasilinear | spectrum and eigenpair derivatives |
| [09](examples/09_autodiff) | derivatives | growth-rate Jacobian, an inverse problem |
| [10](examples/10_vmex_optimization) | optimisation | VMEX boundary, linear growth rate |
| [11](examples/11_parallel_scan) | parallel | `k_y` scan on worker threads |
| [12](examples/12_restart_and_analysis) | nonlinear | restart, classify and average a run |
| [13](examples/13_advanced_time_stepping) | numerics | pinned steppers, `gkx.prepare` |
| [14](examples/14_zonal_flows) | linear | Rosenbluth-Hinton residual and GAM |
| [15](examples/15_mirror) | mirror, periodic cell | interchange growth; nonlinear saturation |
| [16](examples/16_mirror_hybrid) | mirror hybrid | ITG on a closed line of a VMEX stellarator-mirror |
| [17](examples/17_open_field_line) | open line | outflow to absorbing walls; a conducting-wall mode with the sheath |
| [18](examples/18_open_mirror) | mirror, open ends | trapped fraction kept; electrons the sheath reflects |

## Documentation, development and citation

Documentation: [gkx.readthedocs.io](https://gkx.readthedocs.io).

```bash
git clone https://github.com/uwplasma/GKX
cd GKX
pip install -e ".[dev]"
pytest -n 4
```

CI requires 95% combined line and branch coverage plus the physics, convergence, comparison,
differentiability and performance gates ([CONTRIBUTING.md](CONTRIBUTING.md)).
MIT license; see [LICENSE](LICENSE). To cite GKX:

```bibtex
@software{gkx,
  author = {Jorge, Rogerio},
  title  = {{GKX}: gyrokinetic turbulence and sensitivities in {JAX}},
  url    = {https://github.com/uwplasma/GKX},
  year   = {2026}
}
```

References: A. M. Dimits et al., Phys. Plasmas 7, 969 (2000);
F. Jenko, W. Dorland, M. Kotschenreuther and B. N. Rogers, Phys. Plasmas 7, 1904 (2000);
N. R. Mandell et al., J. Plasma Phys. (2024), arXiv:2209.06731;
M. N. Rosenbluth and F. L. Hinton, Phys. Rev. Lett. 80, 724 (1998).
