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

Growth rate (a/v_ti) of the QA deck, Nl = 2, Nm = 4:

| ky rho_i | VMEC    | DESC    | GVEC    |
|----------|---------|---------|---------|
| 0.2      | 0.06784 | 0.06795 | 0.06766 |
| 0.4      | 0.16660 | 0.16746 | 0.16654 |
| 0.6      | 0.24354 | 0.24267 | 0.24386 |
| 0.8      | 0.31277 | 0.31148 | 0.31318 |

DESC is within 0.6% and GVEC within 0.3% of VMEC. On a laptop CPU (Apple M3 Max)
`run.py` takes about 25 s once the wouts exist (vmex needs about 2 min
for the HSX-like wout); `gkx run case_desc.toml` takes 15 s with a fresh
conversion and 7 s from the cache, `gkx run case_gvec.toml` 8 s.
