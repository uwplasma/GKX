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
Every input works out of the box except a VMEX state in memory, which needs
`pip install vmex` ([Geometry](#geometry)).

## Quickstart

```bash
gkx                                           # linear Cyclone ITG: prints gamma and omega
git clone https://github.com/uwplasma/GKX && cd GKX    # the example decks
gkx examples/03_nonlinear_tokamak/case.toml --out runs/cyclone.out.nc  # nonlinear, to t = 10; creates runs/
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

## Highlights

- Flux tubes from VMEC, DESC and GVEC files do not depend on `ntheta`: the field line is sampled on 1024 points per turn, and the profiles match a line four times finer to 5e-7 of their range ([geometry](docs/geometry.rst)).
- Flux tubes built in memory from a VMEX state sum the Boozer series at equal-arc points, so their profiles are smooth in the equilibrium ([geometry](docs/geometry.rst)).
- `[output] free_energy_budget = true` records where turbulence gets and loses its free energy: in Cyclone, collisions take 40% of the drive, hypercollisions 47%, the end layers of the field line 11% and hyperdiffusion 2% ([outputs](docs/outputs.rst)).
- The gyrokinetic Coulomb collision operator for one species runs at any `(Nl, Nm)` and any k_perp; its entries match independent evaluations to 1e-9 for k_perp v_th/Omega up to 4 ([operators](docs/operators.rst)).
- `transport_weights = "propagator"` gives optimization objectives that stay smooth where the leading mode changes ([quasilinear](docs/quasilinear.rst)).

## What GKX does

### Tokamak turbulence: ITG and ETG

The movie above is the Cyclone base case [Dimits et al. 2000] at the resolution
of the GX paper, run twice: ion-temperature-gradient (ITG) turbulence with
Boltzmann electrons, and its electron-scale image (ETG) with Boltzmann ions. Both
grow the same linear mode [Jenko et al. 2000]. Zonal flows break the ITG mode
into eddies; ETG keeps radial streamers and does not saturate in this box. The
movie's ITG run (`benchmarks/cases/cyclone_nonlinear_miller.toml`, 192x64x24,
(Nl, Nm) = (4, 8)) gives Q_i = 6.89 +- 0.27 gyro-Bohm units over t = 100-250,
the error being the standard error of that time mean. Eight seeds of the same
deck to t = 1000 give Q_i = 6.98 +- 0.02, the standard error over seeds,
against 7.2 from GX and 7.2 +- 0.8 in the GX paper [Mandell et al. 2024]; with
converged velocity and k_y resolution it is 8.2 +- 0.2 ([validation](docs/validation.rst)).

<img src="docs/_static/turbulence_loop.webp" width="720" alt="Animated: saturated Cyclone ITG turbulence, the potential at the outboard midplane and along the field line, above the ion heat flux against time">

The saturated part of the same ITG run, at the outboard midplane and along the
field line (`python docs/figures/turbulence_movies.py`; the
[full-rate movie](https://github.com/uwplasma/GKX/releases/download/v1.7.0/gkx-cyclone-itg-turbulence.mp4) is from release 1.7.0 and shows a different run).

### Stellarator turbulence: QA, QH and QI

<img src="docs/_static/stellarator_turbulence.webp" width="760" alt="Animated: ITG on quasi-axisymmetric, quasi-helically symmetric and quasi-isodynamic stellarators from linear growth to saturation; the potential on each flux surface along the simulated line, above the ion heat flux of each">

One deck, [example 04](examples/04_nonlinear_stellarator/case_full.toml), on
quasi-axisymmetric, quasi-helically symmetric and quasi-isodynamic equilibria
from [examples/vmec](examples/vmec). Over t = 100–200 the QA movie run gives
Q_i = 7.77 +- 0.12 gyro-Bohm units (time-mean standard error). Five seeds per
equilibrium give 7.13 +- 0.37 for QH and 5.00 +- 0.33 for QI (mean and standard
deviation across seeds). The movies show one seed per equilibrium. These runs
span one poloidal turn. [Guidance](docs/guidance.rst) has the converged settings.

### Mirrors

<img src="docs/_static/mirror_turbulence.webp" width="760" alt="Animated: left, ITG turbulence in a periodic mirror cell, the potential on the flux tube and at the midplane; right, a density pulse in an open mirror cell losing passing ions and electrons to absorbing and to sheath walls; below, the heat flux and the fraction of particles kept">

`geometry.model = "mirror"` builds an axisymmetric mirror cell from its mirror
ratio, length and radius ([geometry](docs/geometry.rst)). The cell is periodic by
default, one of a closed chain of mirrors: its linear mode grows close to a local
interchange estimate ([example 15](examples/15_mirror)), and the left of the
movie is its turbulence, at an illustrative resolution
(`examples/15_mirror/case_nonlinear.toml`). Over t = 200–400 three seeds give
Q_i = 16.4 +- 3.7 (mean and standard deviation across seeds).

<img src="docs/_static/mirror_interchange.webp" width="860" alt="Animated: a mirror flux tube of ratio 4 coloured by field strength with the throats, midplane and unfavourable-curvature region marked; the potential of the k_y rho_i = 0.1 mode in the (z, y) plane localising at the midplane; its amplitude growing exponentially in time">

At mirror ratio 4 and a/L_T = 6 the mode grows from a uniform start into one
peaked where the curvature is unfavourable, at the rate the interchange estimate
k_y sqrt(2 (a/L_T) <c_v>) gives: 0.058 against 0.056 at k_y rho_i = 0.1, the
dashed line in the movie. The estimate is local; from it the rate differs by -2.6%
to +4.7% for k_y rho_i = 0.05-0.2 at (N_l, N_m) = (6, 16), and by -1.8% to +5.9% at
(12, 32) (`python examples/15_mirror/run.py`).

`grid.boundary = "open"` ends the line at two walls. Absorbing walls take every
particle that reaches them; `grid.open_wall = "sheath"` adds the linearised
conducting sheath, which reflects slow electrons
([numerics](docs/numerics.rst)). On the right of the mirror movie at the top of
this section a density pulse
(`examples/18_open_mirror/sheath.toml`, run to t = 20 a/v_ti) loses its passing
particles and keeps the trapped ones. Relative to t = 0.008, at t = 20 the line
keeps 0.87 of the ions, against 0.86 from the orbits, and 0.84 of the electrons
with the sheath and 0.72 without. The electrons keep leaking after their first
transits because the truncated velocity basis traps only approximately.
At t = 1 a/v_ti, ten electron transits, [example 18](examples/18_open_mirror)
keeps 0.95 with the sheath
against 0.96 from the orbits. The background stays a Maxwellian, so
this is the linear response of an open flux tube, not a confinement calculation.

<img src="docs/_static/open_mirror.webp" width="760" alt="Fraction of ions kept in an open mirror cell against the mirror ratio, next to the trapped fraction; electrons kept at mirror ratio 4 with absorbing and with sheath walls, against the orbit estimate">

Left, the ions kept at t = 20 a/v_ti against the trapped fraction of the launch;
right, the electrons kept at mirror ratio 4 and t = 1 a/v_ti, with the orbit
estimate as black lines; with absorbing walls GKX keeps 0.88 against 0.86
(`python examples/18_open_mirror/run.py`).

`gkx.geometry.from_vmex_mirror` takes a closed field line of a VMEX
stellarator-mirror hybrid, where ITG at a/L_T = 6 grows at 0.11-0.22 v_ti/a for
k_y rho_i = 0.26-1.05 ([example 16](examples/16_mirror_hybrid/run.py)).

<img src="docs/_static/mirror_hybrid.webp" width="860" alt="Field strength and curvature drift along a closed line of a VMEX stellarator-mirror hybrid; ITG growth rate and frequency against k_y">

The line is a zero-current racetrack: mirror ratio 1.038 and favourable
curvature everywhere. The growth rate is within 0.1% of the run with twice the
Laguerre and 1.5 times the Hermite moments; with no gradients the same operator
has no growing mode. `gkx.geometry.write_geometry_netcdf` stores the line for a
deck's `geometry_file`; the example needs `vmex`.

### Linear stability against GX, GS2 and stella

<img src="docs/_static/four_code_linear.png" width="860" alt="Growth rate, real frequency and growth-rate deviation from GKX for GKX, GX, GS2 and stella: Cyclone with adiabatic and kinetic electrons, a finite-beta scan, and W7-X">

The adiabatic Cyclone growth rate at k_y rho_i = 0.3 is 0.1255 in GKX and GX,
0.1254 in GS2 and 0.1252 in stella; at matched line length GS2 and stella are
within 5% with kinetic electrons and GS2 within 7% at finite beta ([validation](docs/validation.rst)).

<img src="docs/_static/four_code_traces.png" width="860" alt="Nonlinear Cyclone heat flux against time for GKX, GX, GS2 and stella">

The four codes solve the same Cyclone and W7-X flux-tube problems in GX units;
above, the nonlinear Cyclone heat flux of each against time.
`python docs/figures/four_code_comparison.py` redraws the comparison figures from
`docs/figures/four_code_comparison.json`. The GKX runs use the decks in
`benchmarks/cases`; the GX, GS2 and stella runs need those codes installed.

### Zonal flows

<img src="docs/_static/zonal_flows.webp" width="760" alt="Flux-surface-averaged potential of a zonal flow against time: the geodesic acoustic mode oscillation and the Rosenbluth-Hinton residual, collisionless and with collisions">

A zonal flow rings at the geodesic acoustic mode and settles to the
Rosenbluth-Hinton residual [Rosenbluth and Hinton 1998]: 0.096 at
(Nl, Nm) = (6, 16) (`python examples/14_zonal_flows/run.py`) and 0.093 at (12, 36)
([validation](docs/validation.rst)), against 0.0916 from theory.

### Collisions

<img src="docs/_static/collision_validation.png" width="860" alt="Collisional trapped-electron mode growth rate against velocity resolution with GS2 and stella; zonal-flow damping of the GKX operators against theory">

GKX has five collision operators, linearized Landau by default ([operators](docs/operators.rst)).
On a collisional trapped-electron mode Landau gives 0.2646 +- 0.0006 against
0.2666 (GS2) and 0.2575 (stella), and every operator damps a zonal flow to
0.0051-0.006 against 0.0051 from theory ([validation](docs/validation.rst)).

Explicit Runge–Kutta steppers apply collisions in every stage by default
([accuracy and cost guidance](docs/guidance.rst#collisions)).

`collision_operator` in `[time]` selects the model; `nu` sets the collision
frequency for all of them.

- `landau` (default): the linearized Landau operator, exact in the drift-kinetic limit. Use it unless a comparison calls for another model.
- `sugama`: Landau test part with momentum- and energy-restoring field part, self-adjoint between unlike species and temperatures. Use it to compare with codes that use this model.
- `improved_sugama`: `sugama` with the exact Landau heat-flux and friction terms; it tracks `landau` at high collisionality.
- `lenard_bernstein`: conserving Lenard-Bernstein/Dougherty relaxation, the cheapest model. It captures collisional damping qualitatively, not the Landau operator.
- `coulomb_finite_kperp`: gyrokinetic Coulomb operator with finite k_perp, one or more species.

<img src="docs/_static/collision_operators.png" width="860" alt="Collisional trapped-electron mode growth rate against collisionality for the GKX landau, sugama, improved_sugama and lenard_bernstein operators, GS2 and stella, and its reduction relative to the collisionless rate">

The collisional trapped-electron mode at k_y rho_i = 0.3 on
`benchmarks/cases/tem_collisional.toml` against collisionality. At
(Nl, Nm) = (4, 16) the four operators lie within 4% of one another; GKX is not
converged there; `sugama` and `improved_sugama` overlap. Redraw with `python docs/figures/collision_operators.py`.

### Flow shear

<img src="docs/_static/flow_shear.png" width="760" alt="Cyclone ion heat flux against constant shearing rate for GKX and GX at nx = 192 and 64, and against the peak shear of a four-period zonal flow for two seeds">

`[physics] exb_shear` and `zonal_flow` impose a sheared ExB flow. At
gamma_E = 0.2 v_t/a the Cyclone heat flux falls to 7% of its unsheared value,
against 6% in GX ([numerics](docs/numerics.rst)).

```toml
[physics]
exb_shear = 0.1          # constant shearing rate gamma_E in v_t/a; 0.0 is off
zonal_flow = [0.0, 0.0, 0.0, 0.4]   # cosine amplitudes of phi_ext, n = 1, 2, ...; [] is off
# zonal_flow = "profile.txt"        # or two columns, x in rho_ref and phi_ext
```

`exb_shear` is a constant shearing rate, typically 0.05 to 0.3, with v_t =
sqrt(T/m). It is sqrt(2) times a GS2 or stella value in sqrt(2T/m)/a and equals
GX `g_exb`. A wave follows kx*(t) = kx - ky gamma_E t. Use it for a slowly varying
equilibrium E_r, such as a neoclassical one, where one shearing rate describes the
box. `zonal_flow` imposes a static potential phi_ext(x) with V_y = dphi_ext/dx
and local shearing rate d2(phi_ext)/dx2, in the units of phi. Use it when the flow
reverses within the box. A file must span the built Lx ([inputs](docs/inputs.rst)).

In the figure, each point restarts Cyclone with adiabatic electrons from a
saturated unsheared state and averages the last half of 250 time units. On the
right a sinusoidal flow of four periods across the box reduces the flux from
7.4-7.7 to 3.8 at peak shear 0.2, the two seeds agreeing to 5%
(`docs/figures/flow_shear.py`).

Restart a sheared run from a saturated unsheared one (`[output] restart`): from
noise it may not ignite. It also needs a wide kx range, Nx >= 128 for Cyclone.
Both keys need `nonlinear = true`; `exb_shear` runs on one device and
`zonal_flow` refuses `[parallel]` sharding. There is no
parallel-velocity-gradient drive, and an imposed flow is static.

### Derivatives and optimization

<img src="docs/_static/nonlinear_autodiff_validation.png" width="760" alt="Nonlinear adjoint memory against checkpointing, and the window-averaged heat-flux derivative from the adjoint and from finite differences">

Eigenvalue derivatives use `dλ/dp = wᴴ(dA/dp)v / (wᴴv)` with residual, overlap
and conditioning checks.
Nonlinear heat-flux derivatives use a checkpointed discrete adjoint over a finite
post-saturation window, compared in the figure with centered finite differences on
Cyclone. Compare these derivatives with finite differences across perturbation
sizes and window lengths; assess a design change with independent long simulations
([nonlinear autodiff](docs/nonlinear_autodiff.rst)). With [VMEX](https://github.com/uwplasma/vmex) the
[optimization example](examples/10_vmex_optimization/run.py) differentiates a
linear growth rate through the equilibrium and hands it to an optimizer, in under
a minute on a laptop ([stellarator optimization](docs/stellarator_optimization.rst)).
Quasilinear flux requires calibration and held-out nonlinear validation before
it supports an absolute transport prediction ([quasilinear](docs/quasilinear.rst)).

### Performance

<img src="docs/_static/four_code_speed.png" width="860" alt="Wall time of one linear k_y at 1% growth-rate accuracy and of the nonlinear Cyclone run to t = 400: GKX and GX on one A100 GPU, GS2 and stella on AMD EPYC cores; heat flux of each run">

On one NVIDIA A100 of a NERSC Perlmutter GPU node, GKX takes 2.1 s for one
linear k_y of Cyclone at 1% accuracy (11 s with compilation) and 35 s for the
nonlinear Cyclone run to t = 400 (54 s with compilation); GX takes 15 s and
136 s on the same GPU. Hardware and the timing basis are in
[validation](docs/validation.rst), multi-device runs in
[parallelization](docs/parallelization.rst).

On a cluster, launch one process per GPU as one step and `gkx` joins it:
`srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none gkx case.toml`, with a `gkx`
newer than 2.10.0 installed in the environment the step runs in (the container
form is in the docs). The first task writes the outputs. The tasks share the kinetic-electron
IMEX chain solve: a whole step of the 48 x 48 x 48 Cyclone box runs 1.7 times
faster on 4 A100s (40 GB) than on one, and 2.0 times faster on 16. The
species-Hermite mesh of `[parallel]` divides the memory per GPU by the GPU
count and speeds up explicit runs even when the state fits one GPU: for the
192 x 64 x 24 Cyclone box in float64 on A100-80GB GPUs (December 2026), 2 GPUs
are 1.45 times faster than one and 4 GPUs are 2.25 times faster at Nm = 16; at
Nm = 64, 4 GPUs are 3.0 times faster and 8 GPUs on two nodes are 3.9 times
faster. On a workstation CPU, logical devices slow the mesh down; on a 64-core
EPYC 7763 node (float32, Nm = 16), 8 processes of 8 cores ran 1.7 times faster
than one process. `gkx scan --workers N` runs k_y points side by side on one
machine; on a CPU use worker processes: eight k_y ran 3.5 times faster in 8
processes on an M3 Max, and 0.94 times in 8 threads. Limits, memory per GPU and
measurements are in
[parallelization](docs/parallelization.rst).

`[parallel] auto = true` chooses the device route for one nonlinear run (auto
placement applies to nonlinear runs only): serial while the state fits one
device, a multi-device mesh when it does not. The run prints the route it chose
before it compiles; `num_devices = 1` forces serial and `num_devices = N` forces
an N-device mesh ([placement](docs/parallelization.rst)). Without `auto`, and for
linear and scan runs, the run is serial on the default device and prints that
route.

Reuse prepared cases when the topology is fixed. Warm the exact callable before
timing, wait for device completion and report compilation separately from
execution. Check numerical agreement before comparing kernels or device
layouts, and include diagnostics and I/O in end-to-end measurements
([performance](docs/performance.rst)).

### Validation and comparisons

| Problem | Quantities to compare |
| --- | --- |
| Slab waves and Landau damping | growth or damping rate, real frequency, dispersion and recurrence |
| Cyclone, Miller, ETG and KBM | eigenpair residual, branch identity, growth rate, frequency and eigenfunction |
| W7-X and HSX flux tubes | geometry profiles, fields, linear modes and transport diagnostics |
| Nonlinear turbulence | stationary heat-flux windows, energies, resolved spectra and replicated-seed uncertainty |

Run the decks in [benchmarks/cases](benchmarks/cases) and the workflows in
[examples](examples), then compare the same model, geometry, normalization,
resolution, timestep policy, collisions and diagnostic definitions. The
[validation guide](docs/validation.rst) explains convergence and uncertainty
checks; [conventions](docs/conventions.rst) gives cross-code conversions.
Agreement at one finite resolution supports that configuration and observable.

For GX comparisons, GKX weights `Wphi` by each species’ `n Z²/T` and splits
conjugate radial transport pairs equally between `kx` and `-kx`. GX omits that
weight and assigns each pair to one bin. Compare pair sums or total fluxes.
See [output conventions](docs/outputs.rst) for the quasilinear normalization.

`benchmarks/cases/cyclone_nonlinear_t400.toml` (64x64x24, (Nl, Nm) = (4, 8)) is a
speed benchmark, not a converged calculation: its saturated heat flux is
Q = 7.3 at Nx = 64 and 5.2 at Nx = 192.

References include the [GX code paper](https://doi.org/10.1017/S0022377822000617)
and the [W7-X stella-GENE benchmark](https://doi.org/10.1017/S0022377822000393).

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

## Defaults

| Choice | Default |
|---|---|
| Velocity space | Hermite-Laguerre `(Nl, Nm)`; kinetic electrons get per-species counts |
| Collisions | linearized Landau |
| Nonlinear stepper | `auto`: `lawson-rk4-pi` or `rk4-pi`; `imex-ark3` for kinetic electrons at beta <= 3e-4 |
| Linear solver | `auto`: time integration, then the certified eigensolver (banded shift-invert, else Arnoldi); `krylov` runs the eigensolver directly |
| End damping | one rate on every route, 30 thermal transits across the end layer |
| `ky` layout | `half`, the non-negative rows |
| Precision | `float32`; `JAX_ENABLE_X64=true` for `float64` |

[Guidance](docs/guidance.rst) says what to set for kinetic electrons and
electromagnetic runs, and how to check it.

## Things to know

- Setup: `pip install gkx`; set `JAX_ENABLE_X64=true` for float64 ([quickstart](docs/quickstart.rst)).
- Linear solver: `solver = "time"` for time traces, `"krylov"` for eigenpairs, `"auto"` for growth rates ([choosing](docs/choosing.rst)).
- Parallel runs: `gkx scan --workers N` for scans, `[parallel]` for multi-GPU runs ([parallelization](docs/parallelization.rst)).
- Collisions: `[time] collision_operator` picks the model, `landau` by default; each species sets `nu` ([operators](docs/operators.rst)).
- Differentiable objectives: confirm a result at `n_laguerre = 4`, `n_hermite = 10` and `npol = 3` ([quasilinear](docs/quasilinear.rst)).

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
To cite GKX:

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

## License

MIT; see [LICENSE](LICENSE).
