# VMEX boundary optimization of a linear growth rate

[run.py](run.py) solves the low-resolution QA equilibrium of Landreman and Paul
(2022) with VMEX, takes the GKX flux tube at s = 0.5, and minimizes the sum of
the dominant linear ITG growth rates at two binormal wavenumbers
(a/L_T = 3, a/L_n = 1) over the eight boundary coefficients with |m|, |n| <= 1.
Aspect ratio and mean iota are held at their seed values by penalty rows. VMEX
assembles the exact Jacobian in forward mode, through the implicit equilibrium
response and GKX's implicit eigenvalue derivative; SciPy's `least_squares`
takes the steps.

```bash
pip install vmex
python examples/10_vmex_optimization/run.py
```

On an Apple M3 Max CPU it takes about 30 s end to end with the JAX compilation cache off. The autodiff
Jacobian column of `RBC(1,0)` matches central differences to 2e-8. In 12
residual and 7 Jacobian evaluations the growth-rate sum goes from 0.735 to
0.194 v_ti/a (-74%), with aspect ratio 6.00 -> 6.00 and mean iota 0.420 -> 0.421.
The same two shapes at (Nl, Nm) = (4, 10) with 32 parallel points give 0.601 ->
0.229 (-62%), with 48 points -68%: the reduction is about 60 to 70%.
It writes `summary.json` and `vmex_optimization.png` to
`outputs/10_vmex_optimization`.

Resolution: equilibrium `MPOL = NTOR = 4`, 11 radial surfaces; gyrokinetics
2 Laguerre x 4 Hermite moments, 16 parallel points, one flux tube. These
numbers show the derivative path works; they are not converged growth rates.
A linear growth rate is a proxy, not turbulent transport. VMEX's
`examples/optimization/QA_optimization_turbulence_*.py` run larger linear,
quasilinear and nonlinear (GPU) versions with quasisymmetry in the objective.
