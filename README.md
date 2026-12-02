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
stationary, or reports that it did not, and writes figures, a restartable NetCDF
bundle and the resolved deck. [Inputs](docs/inputs.rst) lists every deck key;
[guidance](docs/guidance.rst) the defaults and the settings for kinetic electrons
and electromagnetic runs.

## What GKX does

### Tokamak turbulence: ITG and ETG

The movie above runs the Cyclone base case [Dimits et al. 2000] at the resolution
of the GX paper, 192x64x24 and (Nl, Nm) = (4, 8), twice: ion-temperature-gradient
(ITG) turbulence with Boltzmann electrons, and its electron image (ETG), the same
deck with the kinetic species' charge reversed and Boltzmann ions (lengths in
rho_e, times in a/v_te). The linear equations are the same [Jenko et al. 2000];
only the zonal response differs, since Boltzmann electrons follow phi minus its
flux-surface average and Boltzmann ions all of phi. Each panel is phi(x, y) at the
outboard midplane over a third of the binormal box, one frame every 3 time units.
Both grow the same radially elongated mode. In ITG zonal flows break it into
eddies; this run is bursty, with a quiet spell dominated by the zonal flow at
t = 145-175 (an uninterrupted run of the deck shows the same spell) and a burst
after it, so its mean over t = 100-250, 8.6 +- 4.4, is not converged. ETG keeps
radial streamers and its flux rises to about 470 in its own gyro-Bohm units by
t = 230; it is not saturated in this box. With the end damping pinned at 0.1 the
deck gives Q_i = 6.9 +- 0.2 over t = 80-400, against 6.6 +- 0.3 from GX and
7.2 +- 0.8 in the GX paper [Mandell et al. 2024]. `python docs/figures/turbulence_movies.py` draws the
three movies.

### Stellarator turbulence: QA, QH and QI

<img src="docs/_static/stellarator_turbulence.webp" width="760" alt="Animated: ITG on quasi-axisymmetric, quasi-helically symmetric and quasi-isodynamic stellarators from linear growth to saturation; the potential on each flux surface along the simulated line, above the ion heat flux of each">

One deck, [example 04](examples/04_nonlinear_stellarator/case_full.toml) (ITG with
Boltzmann electrons, a/L_T = 3, a/L_n = 1, s = 0.64, 96x96x48, (Nl, Nm) = (4, 8),
one poloidal turn), on three equilibria of [examples/vmec](examples/vmec):
quasi-axisymmetric (Landreman-Paul), quasi-helically symmetric
(Nuhrenberg-Zille) and quasi-isodynamic (nfp = 3). The non-zonal potential is
painted on each surface along the simulated line, at most one toroidal turn, the
binormal box repeated twice around it; the rest of the surface is grey. All three
grow from noise and saturate by t = 50. Over t = 100-200, Q_i = 8.0 +- 0.4 (QA),
7.5 +- 0.2 (QH) and 6.2 +- 0.1 (QI) gyro-Bohm units; run to t = 300, the QH and
QI decks give 7.17 +- 0.10 and 5.33 +- 0.20 ([guidance](docs/guidance.rst)). One
poloidal turn is a speed choice and growth rates need three, so these runs are
illustrative.

### Mirrors

<img src="docs/_static/mirror_turbulence.webp" width="760" alt="Animated: left, ITG turbulence in a periodic mirror cell, the potential on the flux tube and at the midplane; right, a density pulse in an open mirror cell losing passing ions and electrons to absorbing and to sheath walls; below, the heat flux and the fraction of particles kept">

`geometry.model = "mirror"` builds a paraxial, axisymmetric mirror cell around a
straight axis from `mirror_ratio`, `z0` (cell length over 2 pi) and `rhoc` (tube
radius). By default the cell is periodic along the field, one of a closed chain of
identical mirrors ([geometry](docs/geometry.rst)). At mirror
ratio 4 and a/L_T = 6 the linear mode peaks where the curvature is unfavourable
and grows at the rate the interchange estimate k_y sqrt(2 (a/L_T) <c_v>) gives to
4% for k_y rho_i = 0.05-0.2 (`python examples/15_mirror/run.py`).

The left of the movie runs that cell nonlinearly
([`case_nonlinear.toml`](examples/15_mirror/case_nonlinear.toml), 48x48x16,
(Nl, Nm) = (4, 8), ion collisions at nu = 0.05), the tube radius drawn four times
larger. Over t = 200-400 the run shown gives Q_i = 12.8 +- 1.5 and
another realisation of the deck 16.5 +- 1.5; a doubled radial box gives 15 +- 1
and a halved time step 14 +- 3, but at (Nl, Nm) = (6, 12) the flux is about half
(10 against 19 over t = 150-300), so the run is illustrative, not converged.

`grid.boundary = "open"` ends the line at two walls instead
([numerics](docs/numerics.rst)). Absorbing walls take every particle that reaches
them; `grid.open_wall = "sheath"` adds the linearised conducting sheath, which
reflects electrons slower than the sheath drop. The background stays a Maxwellian,
so this is the linear response of an open flux tube, not a confinement
calculation: there is no ambipolar potential or loss-cone equilibrium. The right
of the movie is that response
([`sheath.toml`](examples/18_open_mirror/sheath.toml), mirror ratio 4, kinetic
ions and electrons at m_i/m_e = 100, (Nl, Nm) = (4, 32)): a density pulse at the
midplane, k_perp = 0, on a logarithmic clock of its own. Passing
particles leave within a few transits and trapped ones stay: 0.87 of the ions at
t = 20, against a trapped fraction of 0.86 from the orbits (0.68 and 0.92 at
mirror ratio 2 and 8, against 0.70 and 0.93). The sheath also keeps the electrons
it reflects, 0.95 at t = 1 against 0.96 from the orbits, where absorbing walls
keep 0.88. The truncated Hermite basis traps only approximately and the electrons
bounce ten times faster than the ions, so they keep leaking: 0.81 with the sheath
and 0.70 without at t = 20 (`python examples/18_open_mirror/run.py`).
Nonlinear runs on an open line are not shown: with Boltzmann electrons, which on
an open line respond to all of phi, the heat flux in a 32x32 box rose past
1000 gyro-Bohm units by t = 200 instead of saturating.

`gkx.geometry.from_vmex_mirror` takes a closed field line of a VMEX
stellarator-mirror hybrid ([example 16](examples/16_mirror_hybrid/run.py)).

<img src="docs/_static/mirror_hybrid.webp" width="860" alt="Field strength and curvature drift along a closed line of a VMEX stellarator-mirror hybrid; ITG growth rate and frequency against k_y">

On its zero-current racetrack the ITG growth rate at a/L_T = 6 is
0.10-0.21 v_ti/a for k_y rho_i = 0.26-1.05, converged to 0.1% in velocity space;
with no gradients there is no growing mode.

### Linear stability: kinetic electrons and electromagnetic modes

<img src="docs/_static/four_code_linear.png" width="860" alt="Growth rate, real frequency and growth-rate deviation from GKX for GKX, GX, GS2 and stella: Cyclone with adiabatic and kinetic electrons, a finite-beta scan, and W7-X">

GKX, GX, GS2 and stella on the same flux tubes, each converged. The adiabatic
Cyclone growth rate at k_y rho_i = 0.3 is 0.1255 (GKX, GX), 0.1254 (GS2) and
0.1252 (stella). With kinetic electrons GS2 and stella stay within 6% of GKX;
through the beta scan GS2 is within 1% up to beta = 0.01 and 5-6% lower on the
kinetic ballooning branch.
Settings and caveats are in [validation](docs/validation.rst).

### Zonal flows

<img src="docs/_static/zonal_flows.webp" width="760" alt="Flux-surface-averaged potential of a zonal flow against time: the geodesic acoustic mode oscillation and the Rosenbluth-Hinton residual, collisionless and with collisions">

The Rosenbluth-Hinton test [Rosenbluth and Hinton 1998]: a zonal potential
rings at the geodesic acoustic mode and settles to a residual that converges
from above, 0.117, 0.100, 0.095 and 0.093 at (Nl, Nm) = (4, 8) to (12, 36),
against 0.0916 from the formula ([validation](docs/validation.rst)). The figure
is `python examples/14_zonal_flows/run.py` at (6, 16).

### Collisions

<img src="docs/_static/collision_validation.png" width="860" alt="Collisional trapped-electron mode growth rate against velocity resolution with GS2 and stella; zonal-flow damping of the GKX operators against theory">

`collision_operator` selects linearized Landau (default), `sugama`,
`improved_sugama`, `lenard_bernstein` (Dougherty) or the finite-k_perp
`coulomb_finite_kperp` ([operators](docs/operators.rst)). On a collisional trapped-electron mode the
`landau` growth rate converges to 0.2587 +- 0.0006, against 0.2666 from GS2 and
0.2575 from stella. A zonal flow relaxes to 0.006 of its initial value for every
operator, against 0.0051 from the Hinton-Rosenbluth formula
([validation](docs/validation.rst)).

### Flow shear

<img src="docs/_static/flow_shear.png" width="760" alt="Cyclone ion heat flux against constant shearing rate for GKX and GX at nx = 192 and 64, and against the peak shear of a four-period zonal flow for two seeds">

`[physics] exb_shear` imposes a constant ExB shearing rate and `zonal_flow` a
static zonal potential. On Cyclone at nx = 192 the heat flux falls to 7% of its
unsheared value at gamma_E = 0.2 v_t/a, against 6% in GX; a four-period zonal
flow of peak shear 0.2 halves it. Details are in [numerics](docs/numerics.rst).

### Derivatives and optimization

<img src="docs/_static/nonlinear_autodiff_validation.png" width="760" alt="Nonlinear adjoint memory against checkpointing, and the window-averaged heat-flux derivative from the adjoint and from finite differences">

Eigenvalue derivatives use `dλ/dp = wᴴ(dA/dp)v / (wᴴv)` with residual, overlap
and conditioning checks. Nonlinear heat-flux derivatives use a checkpointed
discrete adjoint over a finite post-saturation window, compared in the figure
with centered finite differences on Cyclone. Compare these derivatives with finite
differences across perturbation sizes and window lengths; assess a design
change with independent long simulations
([nonlinear autodiff](docs/nonlinear_autodiff.rst)).

With [VMEX](https://github.com/uwplasma/vmex), the
[optimization example](examples/10_vmex_optimization/run.py) lowers a linear
growth rate at fixed aspect ratio and mean iota in about 30 s on a laptop
([stellarator optimization](docs/stellarator_optimization.rst)). Quasilinear flux
needs calibration against nonlinear runs before it predicts absolute transport
([quasilinear](docs/quasilinear.rst)).

### Performance

<img src="docs/_static/four_code_speed.png" width="860" alt="Wall time of one linear k_y at 1% growth-rate accuracy and of the nonlinear Cyclone run to t = 400 for GKX, GX, GS2 and stella, with hardware and heat flux">

On one RTX A4000, shared with other jobs, GKX takes 4.2 s for one linear k_y
of Cyclone at 1% accuracy (10 s with compilation) and 523 s for the nonlinear
Cyclone run to t = 400; GX takes 47 s and 1610 s on the same GPU. Hardware and
the timing basis are in [validation](docs/validation.rst), multi-device runs in
[parallelization](docs/parallelization.rst).

## Geometry

GKX reads a VMEC, VMEX, DESC or GVEC equilibrium or a GX-style `*.eik.nc`
geometry file, or builds an analytic Miller, s-alpha, slab or mirror geometry
([geometry](docs/geometry.rst)).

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
| [11](examples/11_parallel_scan) | parallel | `k_y` scan across devices |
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
Cite GKX with [CITATION.cff](CITATION.cff). MIT license; see [LICENSE](LICENSE).

References: A. M. Dimits et al., Phys. Plasmas 7, 969 (2000);
F. Jenko, W. Dorland, M. Kotschenreuther and B. N. Rogers, Phys. Plasmas 7, 1904 (2000);
N. R. Mandell et al., J. Plasma Phys. (2024), arXiv:2209.06731;
M. N. Rosenbluth and F. L. Hinton, Phys. Rev. Lett. 80, 724 (1998).
