# Linear stellarator ITG

`run.py` scans the linear ITG growth rate of an HSX-like quasi-helically symmetric
equilibrium (`case.toml`, VMEC wout made with vmex) and then runs one Landreman-Paul
QA equilibrium from three files: a VMEC wout, a DESC output (`case_desc.toml`) and a
GVEC state (`case_gvec.toml`). DESC and GVEC are converted to a wout once and cached;
that path is not differentiable. They need `pip install "gkx[desc]"` and
`pip install "gkx[gvec]"`; without them the script runs the VMEC rows only.

```
python run.py
gkx run case_desc.toml
gkx run case_gvec.toml
```

Growth rate (a/v_ti) of the QA deck, Nl = 2, Nm = 4, 96 points on a 3-turn line:

| ky rho_i | VMEC    | DESC    | GVEC    |
|----------|---------|---------|---------|
| 0.2      | 0.06818 | 0.06787 | 0.06789 |
| 0.4      | 0.16762 | 0.16712 | 0.16710 |
| 0.6      | 0.24040 | 0.23912 | 0.24010 |
| 0.8      | 0.28836 | 0.28697 | 0.28823 |

DESC is within 0.6% and GVEC within 0.5% of VMEC. The VMEC column comes from the
`mpol = ntor = 8` input in `examples/vmec`; against the `mpol = ntor = 5` wout that
the DESC and GVEC files were fitted to, both agree to 0.35% or better. On a laptop
CPU (Apple M3 Max) `run.py` takes about 30 s once the wouts exist (vmex needs about
2 min for the HSX-like wout); `gkx run case_desc.toml` takes 15 s with a fresh
conversion and 7 s from the cache, `gkx run case_gvec.toml` 5 s.
