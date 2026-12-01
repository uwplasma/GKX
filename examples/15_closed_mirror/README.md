# Closed mirror

[run.py](run.py) solves a zero-current VMEX racetrack (two 4 m straight mirror
legs, 2 m returns, 0.4 m x 0.3 m elliptical boundary), takes one closed field
line through `gkx.geometry.from_vmex_mirror`, and computes the dominant linear
ITG eigenvalue (a/L_T = 2.49, a/L_n = 0.8, adiabatic electrons) at six `k_y`,
with the drive-free floor of the same operator beside it.

```bash
pip install vmex
python examples/15_closed_mirror/run.py
```

On an Apple M3 Max CPU it takes about 20 s after imports (about 1 min end to
end), half of it the equilibrium solve. The solved line has mirror ratio 1.038.
The growth rate is 0.065, 0.039 and 0.022 v_ti/a at k_y rho_i = 0.52, 1.05,
1.57, and the mode is damped from k_y rho_i = 2.1; the drive-free floor is
-0.001 to -0.004. It writes `summary.json` and `closed_mirror.png` to
`outputs/15_closed_mirror`.

Resolution: 2 Laguerre x 4 Hermite moments, 32 points along the line. These
numbers show the route works; they are not converged growth rates. The line is
one closed periodic circuit with `s_hat = 0`: no ends, loss cone or sheath.
`docs/geometry.rst` lists what the geometry assumes and what is checked.
