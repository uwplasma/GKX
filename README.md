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

<img src="docs/_static/tokamak_turbulence.webp" width="860" alt="Animated: the electrostatic potential at the outboard midplane of the Cyclone base case, from linear streamers through zonal-flow formation to saturated turbulence, beside the ion heat flux against time on a log scale">

## Install

```bash
pip install gkx
```

Python 3.10 or newer. The wheel installs CPU JAX; for GPUs add an accelerator
JAX wheel ([JAX install guide](https://docs.jax.dev/en/latest/installation.html)).
`pip install "gkx[desc]"` and `"gkx[gvec]"` add the DESC and GVEC readers;
[VMEX](https://github.com/uwplasma/vmex) (`pip install vmex`) solves the VMEC
equilibria the stellarator examples use.

## Quickstart

```bash
gkx                                           # linear Cyclone ITG: prints gamma and omega
gkx examples/01_linear_tokamak/case.toml      # any TOML deck
gkx examples/03_nonlinear_tokamak/case.toml   # a short nonlinear run, to t = 10
```

```python
import gkx

case = gkx.load("examples/01_linear_tokamak/case.toml")
result = gkx.solve(case, ky_target=0.3, Nl=case.run.Nl, Nm=case.run.Nm)
print(result.gamma, result.omega)
```

A nonlinear run stops when heat flux, field energy and free energy are
stationary, or reports that it did not. It writes figures, a restartable NetCDF
bundle and the resolved deck that reproduces it. Every deck key, with type and
default, is listed in [inputs](docs/inputs.rst); [guidance](docs/guidance.rst)
lists the defaults and what to set for kinetic electrons and electromagnetic runs.

## What GKX does

### Tokamak turbulence, from linear growth to saturation

The movie above is the Cyclone base case [Dimits et al. 2000] with adiabatic
electrons at the resolution of the GX paper: 192x64x24 grid points and
(Nl, Nm) = (4, 8). Ion-temperature-gradient modes grow as radially elongated
streamers, break up as zonal flows form, and the heat flux overshoots and
settles. Over t = 80-400 the heat flux is Q_i = 6.9 +- 0.2 gyro-Bohm units,
against 6.6 +- 0.3 from GX on the same deck and 7.2 +- 0.8 in the GX paper
[Mandell et al. 2024]; with the default end damping it is 6.8 +- 0.2 over two
seeds. The run shown, one seed with the default end damping, gives 7.2 over
the same interval. The colour scale of each frame is set by that frame.
`python docs/figures/turbulence_movies.py` runs the deck
(`benchmarks/cases/cyclone_nonlinear_miller.toml`) to t = 400 and draws the movie.

### Stellarator turbulence in three dimensions

<img src="docs/_static/stellarator_turbulence.webp" width="640" alt="Animated: the electrostatic potential on the flux surface s = 0.64 of a quasi-helically symmetric stellarator, along the simulated field line, from the linear phase to saturated turbulence, above the ion heat flux against time">

ITG turbulence on the s = 0.64 surface of a quasi-helically symmetric
stellarator, read from a VMEC `wout` file, with the deck of
[example 04](examples/04_nonlinear_stellarator/case_full.toml): 96x96x48 points
and (Nl, Nm) = (4, 8). The non-zonal potential is painted on the flux surface
along the simulated field line, the binormal box repeated twice around the
surface for display. The linear mode sits at the outboard midplane, where the
curvature is unfavourable; the saturated state fills the line. On this deck the
heat flux is Q_i = 7.2 +- 0.1 at t = 300 ([guidance](docs/guidance.rst)); the run
shown is still settling, at 7.7 over t = 200-300. VMEC, VMEX, DESC and GVEC
equilibria enter through the same flux-tube interface.

### Linear stability: kinetic electrons and electromagnetic modes

<img src="docs/_static/four_code_linear.png" width="860" alt="Growth rate, real frequency and growth-rate deviation from GKX for GKX, GX, GS2 and stella: Cyclone with adiabatic and kinetic electrons, a finite-beta scan, and W7-X">

GKX, GX, GS2 and stella on the same flux tubes, each at its own converged
resolution. The adiabatic Cyclone growth rate at k_y rho_i = 0.3 is 0.1255
(GKX, GX), 0.1254 (GS2) and 0.1252 (stella). With kinetic electrons GS2 and
stella stay within 6% of GKX; through the beta scan to the kinetic ballooning
mode GS2 is within 1% up to beta = 0.01 and 5-6% lower on the ballooning branch.
The values are in `docs/figures/four_code_comparison.json`; settings and
caveats in [validation](docs/validation.rst).

### Zonal flows

<img src="docs/_static/zonal_flows.webp" width="760" alt="Flux-surface-averaged potential of a zonal flow against time: the geodesic acoustic mode oscillation and the Rosenbluth-Hinton residual, collisionless and with collisions">

The Rosenbluth-Hinton test [Rosenbluth and Hinton 1998]: a zonal potential
rings at the geodesic acoustic mode and settles to a residual. The GAM-averaged
residual converges from above as the velocity space is resolved, 0.117, 0.100,
0.095 and 0.093 at (Nl, Nm) = (4, 8) to (12, 36), against 0.0916 from the
formula; with collisions every operator relaxes it to about 0.006
([validation](docs/validation.rst)). The figure is
`python examples/14_zonal_flows/run.py` at (6, 16), t <= 150.

### Collisions

<img src="docs/_static/collision_validation.png" width="860" alt="Left: GKX landau collisional trapped-electron mode growth rate against velocity-space size, with GS2 and stella. Right: zonal-flow damping of the four GKX operators against the Xiao-Catto-Molvig formula">

`collision_operator` selects the linearized Landau operator (default),
`sugama`, `improved_sugama`, the conserving `lenard_bernstein` (Dougherty)
model or the tabulated finite-k_perp `coulomb_finite_kperp`
([operators](docs/operators.rst)). On a collisional trapped-electron mode the
`landau` growth rate converges to 0.2587 +- 0.0006, 3% below GS2 (0.2666) and
0.5% above stella's Fokker-Planck test part (0.2575); the reduction from the
collisionless rate is 0.73 +- 0.02 against GS2's 0.736. A zonal flow relaxes to
0.006 of its initial value for every operator, against 0.0051 from the
Hinton-Rosenbluth formula ([validation](docs/validation.rst)).

### Flow shear

<img src="docs/_static/flow_shear.png" width="760" alt="Cyclone ion heat flux against constant shearing rate for GKX and GX at nx = 192 and 64, and against the peak shear of a four-period zonal flow for two seeds">

`[physics] exb_shear` imposes a constant ExB shearing rate and `zonal_flow` a
static zonal potential. On Cyclone at nx = 192 the heat flux falls to 7% of its
unsheared value at gamma_E = 0.2 v_t/a, against 6% in GX; a four-period zonal
flow of peak shear 0.2 halves it. Details are in [numerics](docs/numerics.rst).

### Mirrors

`geometry.model = "mirror"` builds a paraxial, axisymmetric mirror cell around a
straight axis from `mirror_ratio`, `z0` (cell length over 2 pi) and `rhoc` (tube
radius). The cell is periodic along the field, one of a closed chain of identical
mirrors; end losses are not modelled ([geometry](docs/geometry.rst)).

<img src="docs/_static/mirror_interchange.webp" width="860" alt="Animated: a mirror flux tube of ratio 4 coloured by field strength with the throats, midplane and unfavourable-curvature region marked; the potential of the k_y rho_i = 0.1 mode in the (z, y) plane localising at the midplane; its amplitude growing exponentially in time">

At mirror ratio 4 and a/L_T = 6 the mode grows from a uniform start into one
peaked where the curvature is unfavourable, at the rate the interchange estimate
k_y sqrt(2 (a/L_T) <c_v>) gives to 4% for k_y rho_i = 0.05-0.2
(`python examples/15_mirror/run.py`).

`gkx.geometry.from_vmex_mirror` takes one closed field line of a VMEX
stellarator-mirror hybrid, and `gkx.geometry.write_geometry_netcdf` stores it
for a deck's `geometry_file` ([example 16](examples/16_mirror_hybrid/run.py),
needs `vmex`).

<img src="docs/_static/mirror_hybrid.webp" width="860" alt="Field strength and curvature drift along a closed line of a VMEX stellarator-mirror hybrid; ITG growth rate and frequency against k_y">

On the zero-current racetrack (mirror ratio 1.038 along the line, favourable
curvature everywhere) the ITG growth rate at a/L_T = 6 is 0.10-0.21 v_ti/a for
k_y rho_i = 0.26-1.05, within 0.1% of twice the Laguerre and 1.5 times the
Hermite moments; with no gradients the same operator has no growing mode.

### Derivatives and optimization

<img src="docs/_static/nonlinear_autodiff_validation.png" width="760" alt="Left: memory of step and block checkpointing of the nonlinear adjoint on CPU and GPU. Right: derivative of the window-averaged heat flux from the discrete adjoint and from centered finite differences against window length">

Eigenvalue derivatives use `dλ/dp = wᴴ(dA/dp)v / (wᴴv)` with residual, overlap
and conditioning checks. Nonlinear heat-flux derivatives use a checkpointed
discrete adjoint over a finite post-saturation window; the figure compares
them with centered finite differences on Cyclone up to the window length where
the trajectory sensitivity diverges. Compare these derivatives with finite
differences across perturbation sizes and window lengths; assess a design
change with independent long simulations
([nonlinear autodiff](docs/nonlinear_autodiff.rst)).

[VMEX](https://github.com/uwplasma/vmex) composes its equilibrium derivative
with GKX objectives in stellarator shape optimization; the
[optimization example](examples/10_vmex_optimization/run.py) lowers a linear
growth rate at fixed aspect ratio and mean iota in about 30 s on a laptop.
Quasilinear flux requires calibration and held-out nonlinear validation before
it supports an absolute transport prediction ([quasilinear](docs/quasilinear.rst),
[stellarator optimization](docs/stellarator_optimization.rst)).

### Performance

<img src="docs/_static/four_code_speed.png" width="860" alt="Wall time of one linear k_y at 1% growth-rate accuracy and of the nonlinear Cyclone run to t = 400 for GKX, GX, GS2 and stella, with hardware and heat flux">

On one RTX A4000, shared with other jobs, GKX takes 4.2 s for one linear k_y
of Cyclone at 1% accuracy (10 s with compilation) and 523 s for the nonlinear
Cyclone run to t = 400; GX takes 47 s and 1610 s on the same GPU. GS2 and stella
ran on 4 and 8 cores of a Xeon W-2295. Hardware, versions and the timing basis
are in [validation](docs/validation.rst); parallel scans and multi-device runs
in [performance](docs/performance.rst) and [parallelization](docs/parallelization.rst).

## Geometry

GKX reads a VMEC, VMEX, DESC or GVEC equilibrium or a GX-style `*.eik.nc`
geometry file, or builds an analytic Miller, s-alpha, slab or mirror geometry
([geometry](docs/geometry.rst)).

## Examples

[examples/](examples) holds one directory per step of the
[tutorial](docs/tutorials.rst), from a linear tokamak growth rate to
nonlinear stellarator turbulence, kinetic electrons, electromagnetic modes,
collisions, quasilinear spectra, autodiff, VMEX optimization, restarts, zonal
flows and mirrors. Each `run.py` is a flat script with a small deck that runs on
a laptop; `case_full.toml` is the literature-resolution deck.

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
Cite GKX with [CITATION.cff](CITATION.cff). MIT license; see [LICENSE](LICENSE).

References: A. M. Dimits et al., Phys. Plasmas 7, 969 (2000);
N. R. Mandell et al., J. Plasma Phys. (2024), arXiv:2209.06731;
M. N. Rosenbluth and F. L. Hinton, Phys. Rev. Lett. 80, 724 (1998).
