# Contributing to GKX

GKX is a research code: its output is numbers people put in papers. That shapes
how changes are reviewed here. A patch is judged less on whether the tests go
green than on whether it makes the code's claims more checkable.

## Set up an environment that will not lie to you

Use a fresh virtual environment. `pyproject.toml` sets the JAX floor,
**jax >= 0.6.2** on every Python (the last jax release with Python 3.10 wheels).

```bash
python -m venv env
env/bin/pip install -e ".[dev]"
```

`tests/unit/core/test_core_numerics.py` checks the installed jax against that
floor and says what to do.

Run tests the way the nightly job does:

```bash
MPLBACKEND=Agg JAX_ENABLE_X64=true GKX_X64=1 pytest
```

Both variables matter. `JAX_ENABLE_X64` selects float64; `GKX_X64` is GKX's own
switch. Some gates are precision-specific and run in subprocesses so one
backend crash cannot take the suite with it.

CI runs on CPU in float64, with a small float32 smoke. float32 is the default
precision and GPUs round and fuse differently, so before a release run the
fast suite once more in float32 on a GPU (and on the CPU you have):

```bash
MPLBACKEND=Agg JAX_ENABLE_X64=false GKX_X64=0 pytest --maxfail=0
```

A bound that depends on precision comes from `by_precision(float64, float32)`
in `tests/support/helpers.py`; the float64 value is never loosened for float32.

## Know what the test runner is actually doing

Configuration lives in `[tool.pytest.ini_options]` in `pyproject.toml`:

```
addopts = -q --maxfail=1 --disable-warnings -m "not slow"
```

Two consequences that have each cost real time:

- **`--maxfail=1` stops at the first failure.** A run that reports one failure
  has not measured the others. Pass `--maxfail=0` when you want a blast radius.
- **`slow` tests run only nightly.** The pull-request lanes pass
  `-m "not slow"`; the `slow-tests` job runs `-m slow` in four groups on the
  nightly schedule, and `nightly-required` fails when a group fails or is
  cancelled at its time limit. A gate marked `slow` gives no signal on a pull
  request, so make a gate fast enough for the pull-request lanes when it can be.
  The same schedule runs the `-m gpu` parity test on the self-hosted GPU runner;
  once a week `weekly-platforms` runs a not-slow subset on macOS arm64 and on
  Python 3.13 with the newest JAX.

## What a change needs

One correctness change or one bounded measurement per pull request. The body
should say:

- scope and non-goals;
- the equation or API contract that changed;
- the tests, and **what failure they were verified against** - a test that has
  never failed has not been shown to test anything. Break the thing on purpose,
  record that the test catches it and that nothing else does;
- measured accuracy, runtime, memory and size deltas;
- adopt, reject or unresolved, and the next question.

### Numbers need a source

A number in the README or docs names the deck or data it comes from and the
reference it is compared against. Prefer the highest-ranked reference
available: analytic, published, reference-code golden, open dataset, then
self-run. A self-run comparison is never described as published. If a
reference is known to be flawed, say so next to the number: a defective
reference makes a comparison uninformative, it does not make our side right.

### Budgets move deliberately

`tools/package_architecture_manifest.toml` caps file counts and line counts. The
checkers fail when a count regresses. Raising a baseline is allowed and normal,
but the manifest asks for a written reason next to the new number explaining why
this file or these lines had to exist and why no existing home would do. Read
the neighbouring comments for the standard.

### Claim wording is pinned

Some sentences in `README.md` and the docs are asserted verbatim by
`tests/release/test_release_gates.py` - the quasilinear scope, the deferred
lanes, the promotion criteria. Do not paraphrase them to read better. If a claim
should change, change the evidence first, then the sentence, then the gate.

## Before you push

```bash
ruff check . && ruff format --check .
python -m sphinx -W -b html docs docs/_build/html
pytest tests/release
for c in size architecture readiness validation-coverage; do python scripts/check.py "$c" || echo "FAILED $c"; done
```

## Running things

Never benchmark a shared checkout. Use `git worktree` so a concurrent session
cannot move the source under a running measurement, pin the commit, verify the
tree is clean, and record host, environment and command in the log.

Watch machine load before starting a sweep; the physics suites are CPU-hungry
and will happily oversubscribe a laptop.

## Reporting a problem

Open an issue with the deck or script, the exact command, the environment
(`python -VV`, `jax.__version__`, `jaxlib.__version__`, platform), and what you
expected versus what you got. If it is a numerical disagreement, say what the
reference is and where it came from; that is usually the whole question.

## Provenance and authorship

Commits are authored by the contributor. Do not add co-author trailers, and
do not remove upstream credit from vendored or adapted code. Pin companion
versions (VMEX, ESSOS, SOLVAX, JAX) when a result depends on them.

## Where the work is decided

The roadmap (`plan.md`) and the append-only research log (`plan/`) live in a
private maintainers' repository; `plan/...` paths cited in docs and comments
refer to it. Log one entry per step there, including the ones that failed.
