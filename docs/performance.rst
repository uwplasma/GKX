Performance
===========

GKX compiles JAX array kernels and reuses operator caches across time steps.
Compilation cost depends on array shapes, method and static operator choices.
Changing those choices can trigger recompilation. Keep compilation and steady
execution time separate when comparing configurations.

Compilation cache
-----------------

``import gkx`` turns on JAX's persistent compilation cache in
``$XDG_CACHE_HOME/gkx/jax`` (``~/.cache/gkx/jax``), so a repeated case skips
compilation. On a nonlinear run the first chunk took 7:03 without the cache and
1:32 with it for kinetic electrons, and 18 s against 6 s for adiabatic electrons.
Set ``GKX_JAX_CACHE=0`` to turn it off and ``GKX_JAX_CACHE_DIR`` to move it; a
directory you set through ``JAX_COMPILATION_CACHE_DIR`` or ``jax.config`` is kept.

Measuring execution
-------------------

Use the same input, precision, hardware allocation and output cadence for
both measurements. Warm the exact callable before timing and wait for device
completion: JAX dispatch is asynchronous. Report the number of warmups and
repetitions together with the spread of the measured times.

``gkx.prepare`` returns a reusable simulation. Its ``warmup`` method executes
the prepared nonlinear closure to trigger compilation; it therefore costs a
simulation run. ``estimate_memory`` reports an estimate for the case topology,
not a measured peak allocation. See :doc:`api` for the prepared interface.

The runtime caches geometry, species coefficients, spectral masks and basis
indices so RHS evaluations can reuse them. Reuse a prepared case when topology
is fixed. Batch independent parameter points only when the resulting live
states fit device memory; increasing the worker count can increase peak memory.

Measured cost
-------------

One NERSC Perlmutter GPU node (one 64-core AMD EPYC 7763 and four NVIDIA
A100-SXM4-80GB), JAX 0.12.1, compilation cache off, December 2026. The first
call in a process includes compilation; the warm call repeats it.

.. list-table::
   :header-rows: 1
   :widths: 30 18 10 10 10 12

   * - Case
     - Device, precision
     - First call
     - Warm call
     - Per step
     - Peak device memory
   * - Linear Cyclone, one ``k_y``, ``(Nl, Nm) = (12, 32)``, ``Nz = 144``,
       ``rk4``, 12,868 steps
     - A100, float32
     - 11 s
     - 2.1 s
     - 0.16 ms
     - below 0.3 GB
   * - same
     - A100, float64
     - 7.7 s (own process, after the float32 one on the same node)
     - 2.5 s
     - 0.19 ms
     - below 0.3 GB
   * - Nonlinear Cyclone, ``192 x 64 x 24``, ``(4, 8)``, to ``t = 400``,
       about 5,040 steps
     - A100, float32
     - 54 s
     - 35 s
     - 7.0 ms
     - 1.7 GB
   * - same
     - A100, float64
     - 84 s
     - 63 s
     - 12.5 ms
     - 3.4 GB

The decks are those of :doc:`validation` (comparison with GX, GS2 and stella).
A warm nonlinear call also carries about 1.7 s of setup before the first step
(geometry, initial condition, host handoffs), which dominates short runs.

On the node's EPYC 7763 (JAX CPU backend, float32, one process on all 128
hardware threads, unpinned) GKX is not yet competitive: the linear case takes 37 s warm and the nonlinear case 20 min
(first call, about 0.24 s per step), 18 and 35 times the A100 cost per step.
CPU speed and its scaling with cores are open work.

During steady nonlinear stepping the A100 runs kernels 97% of the wall time.
Of the kernel time, fused elementwise kernels take 57%, cuFFT 31%, reductions
7% and device copies 4% (``jax.profiler`` trace of a warm call to ``t = 20``).
Peak memory grows linearly with the Hermite count: 1.6, 6.2, 11.5 and 23.0 GB
for ``Nm = 8, 32, 64, 128`` at this grid (fixed-step ``rk4``), about 0.18 GB
per Hermite moment, so one 80 GB A100 holds about ``Nm = 400``.

Chunk size and retained diagnostics
-----------------------------------

``[time] chunk_steps`` controls the number of steps between nonlinear runtime
handoffs. Larger chunks amortize host synchronization but delay monitoring and
status updates and can retain more diagnostic data at once. Adaptive chain
IMEX also retunes its factor between chunks, so check numerical tolerances
when changing its chunk length.

``[time] diagnostics_interval`` changes the retained history in physical time.
Adaptive host-side thinning can reduce returned and saved data without
reducing diagnostic kernel evaluations. Measure the actual compute and memory
costs; a smaller output file does not establish faster integration.

CPU and GPU runs
----------------

CPU thread pools, process workers and device batching compete for host
resources. Measure worker counts on the target machine. For GPU runs, record
the accelerator model, software versions, precision and whether other jobs
share the device. Transfer and output costs belong in the timing when
they are part of the intended workflow.

Profiler and benchmark drivers write generated summaries, traces and plots to
an output directory selected by the caller. Keep those outputs outside version
control. A reproducible result needs its input deck, command, numerical
acceptance criteria and software versions as well as elapsed time.

Advanced routes
---------------

Kernel selection depends on backend, grid and operator support. A faster
operator evaluation must agree with the reference path for the stated
precision before it supports a performance claim. A small-kernel timing does
not determine full-run speed, where compilation, field solves, FFTs,
diagnostics and I/O also contribute.

Independent scans and the species--Hermite nonlinear mesh have different
communication costs. Neither a successful placement nor an identity test
establishes speedup. See :doc:`parallelization` for configuration, mesh
constraints and serial comparison checks. Matrix-free eigensolvers reduce
storage requirements but still require residual and branch certification;
see :doc:`differentiable_eigensolver` and :doc:`solvers`.
