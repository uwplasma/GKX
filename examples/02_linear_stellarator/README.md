# Linear stellarator ITG

`run.py` scans the linear ITG growth rate of an HSX-like quasi-helically symmetric
equilibrium (`case.toml`, VMEC wout made with vmex) and then runs one Landreman-Paul
QA equilibrium from three files: a VMEC wout, a DESC output (`case_desc.toml`) and a
GVEC state (`case_gvec.toml`). DESC and GVEC are converted to a wout once and cached;
that path is not differentiable. GKX reads the DESC file and the GVEC state itself;
nothing besides `pip install gkx` is needed.

```
python run.py
gkx run case_desc.toml
gkx run case_gvec.toml
```

Growth rate and frequency (a/v_ti) of the QA deck, Nl = 2, Nm = 4, 96 points on a
3-turn line:

| ky rho_i | gamma VMEC | DESC    | GVEC    | omega VMEC | DESC    | GVEC    |
|----------|------------|---------|---------|------------|---------|---------|
| 0.2      | 0.06894    | 0.06857 | 0.06869 | 0.01201    | 0.01189 | 0.01185 |
| 0.4      | 0.16762    | 0.16712 | 0.16712 | 0.08502    | 0.08512 | 0.08463 |
| 0.6      | 0.24040    | 0.23912 | 0.24006 | 0.18473    | 0.18373 | 0.18432 |
| 0.8      | 0.28836    | 0.28697 | 0.28809 | 0.31211    | 0.31033 | 0.31184 |

DESC is within 0.6% and GVEC within 0.5% of VMEC in gamma; in omega GVEC is within
1.4% and DESC within 1.0% (both at ky 0.2, where omega is smallest). The VMEC column comes
from the `mpol = ntor = 8` input in `examples/vmec`; against the `mpol = ntor = 5`
wout that the DESC and GVEC files were fitted to, gamma agrees to 0.35% or better
for DESC and 0.13% for GVEC, omega to 1.3% for DESC and 0.23% for GVEC. On a laptop
CPU (Apple M3 Max) `run.py` takes about 30 s once the wouts exist (vmex needs about
2 min for the HSX-like wout); `gkx run case_desc.toml` takes 15 s with a fresh
conversion and 7 s from the cache, `gkx run case_gvec.toml` 5 s.
