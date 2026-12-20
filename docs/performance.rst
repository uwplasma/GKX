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
A multi-task ``srun`` or ``mpirun`` step runs without it unless
``GKX_JAX_CACHE=1`` (:doc:`parallelization`).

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

On the node's EPYC 7763 (JAX CPU backend, float32) the linear case takes
12.9 s warm (18.9 s first call) on the eight cores of one L3 domain
(``--cpu-threads 8``, `CPU runs`_ below), against 37 s on all 128 hardware
threads unpinned: 6 times the A100 cost. The nonlinear case takes about 20 min
(21.4 min on the 64 cores, one thread per core; 20.3 min on 128 threads; first
call, about 0.24 s per step), 35 times the A100 cost per step. CPU scaling with
cores is open work.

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

CPU runs
--------

XLA:CPU starts one thread pool per process, as wide as the process's CPU
affinity mask at the first JAX computation. More threads do not make a run
faster: one ``k_y`` of the linear Cyclone deck carries about 0.5 MB of state,
and its kernels are too small to share across cache domains; the nonlinear
step is bound by memory traffic and by FFT data movement, so a smaller pool in
one cache domain is often faster. On Linux:

* ``gkx run`` never places itself. ``--cpu-threads N`` (opt-in) keeps the JAX
  CPU backend on N CPUs of the process's mask, largest last-level-cache domain
  first (8 cores on an AMD EPYC 7763; the whole socket where one L3 serves every
  core); ``--cpu-threads 0`` keeps every CPU. Where it cannot act (macOS, or
  after JAX started) it says so on stderr.
* ``gkx scan`` of a cold serial scan runs one worker process per cache domain,
  each pinned to its own, when the process owns its host: its mask is every CPU,
  a Slurm job has the whole node (``SLURM_CPUS_ON_NODE``) and has not bound it,
  it is a single launched rank (the largest of ``SLURM_NTASKS``,
  ``OMPI_COMM_WORLD_SIZE``, ``PMI_SIZE``, ``MV2_COMM_WORLD_SIZE``) and no CPU
  quota is set on its cgroup or a parent (v2 ``cpu.max``, v1
  ``cpu.cfs_quota_us``). Otherwise (a login node, a shared allocation,
  ``taskset``, any ``srun`` binding including Perlmutter's default, a container
  quota) it runs one process and prints how to opt in. ``--workers N`` splits
  the mask it is given into N pinned shares (CPUs are shared when N exceeds
  them); ``--parallel-executor`` and ``[parallel] strategy = "batch"`` with
  ``backend = "process"`` work as before. Process workers re-import the calling
  script, which therefore needs an ``if __name__ == "__main__":`` guard.
* The growth rates of a multi-process scan agree with a one-process scan to the
  float32 reduction order (5.8e-8 relative), not bitwise, so scans compared
  across hosts can differ in the last digits.
* GKX keeps no state across processes: two concurrent ``gkx run --cpu-threads
  8`` take the same CPUs; place them with ``taskset`` or ``srun``. A refused
  affinity call (some containers) keeps the mask and the run continues.
* Placement needs JAX's CPU backend: with an accelerator plugin installed (e.g.
  ``jax[cuda]`` on a CPU node) set ``JAX_PLATFORMS=cpu``. From Python,
  ``gkx.parallel.limit_cpu_threads`` acts before the first JAX computation.

End to end, from process start to exit with import, geometry and compilation,
on one exclusive Perlmutter GPU node's EPYC 7763 (``JAX_PLATFORMS=cpu``):

.. list-table::
   :header-rows: 1

   * - Command
     - ``srun`` (Perlmutter's default binding)
     - ``srun --cpu-bind=none``
   * - ``gkx run``, linear deck below, one ``k_y``
     - 49.4 s
     - 44.8 s
   * - ``gkx run --cpu-threads 8``
     - 20.3 s
     - 20.1 s
   * - ``gkx scan``, eight ``k_y``
     - 320.8 s (one process; earlier job, same code path)
     - 34.5 s (eight pinned workers)
   * - ``gkx scan --workers 8``
     - 28.8 s
     - 38.1 s

Outside the CLI, start a process with ``taskset -c 0-7`` (or ``srun
--cpu-bind``) to the same effect; the mask must be in place before JAX starts.
macOS has no affinity call, so its scan workers are unpinned processes; with
``--parallel-executor thread`` they share one XLA:CPU pool instead, which
barely helps. Eight ``k_y`` of the kinetic-electron Cyclone deck (``(Nl, Nm) =
(4, 8)``, ``explicit_time``, float64), from process start to exit, against one
process:

.. list-table::
   :header-rows: 1

   * - Workers
     - Apple M3 Max, threads
     - processes
     - Xeon W-2295, 3 cores, threads
     - processes
   * - 2
     - 1.11x
     - 1.75x
     - 1.57x
     - 2.36x
   * - 3 or 4
     - 1.14x (4)
     - 2.44x (4)
     - 1.46x (3)
     - 3.27x (3)
   * - 6 or 8
     - 0.94x (8)
     - 3.53x (8)
     - 1.14x (6)
     - 2.98x (6)

The serial scans took 95 s and 464 s; every worker count gave the serial
growth rates digit for digit. A spawned worker imports JAX in 0.2--0.3 s on the
M3 Max (4 s on a loaded Xeon) and compiles its own solve, so processes stop
paying when each worker gets one short solve: six Krylov points of about 4 s
ran 2.1x faster on six threads and 1.7x on six processes (M3 Max), and two on
the two-core Xeon ran 1.9x slower in two pinned processes than in one; use
``--parallel-executor thread`` there. Pinned processes run a smaller pool, so
their Krylov growth rates can differ from serial in the eleventh digit.

Measured on one AMD EPYC 7763 (64 cores, 128 hardware threads, four NUMA
domains, eight 32 MB L3 domains) of a NERSC Perlmutter GPU node with
``JAX_PLATFORMS=cpu``, JAX 0.12.1, compilation cache off, December 2026; the
thread count is the affinity mask (``taskset``, cores first), and the pool size
was read back from the process's ``tf_XLAEigen`` threads.

.. list-table:: Linear Cyclone, one ``k_y``, ``(Nl, Nm) = (12, 32)``, ``Nz = 144``, ``rk4``; warm call, float32
   :header-rows: 1

   * - threads
     - 1
     - 4
     - 8
     - 16
     - 32
     - 64
     - 128
   * - 2,145 steps (s)
     - 7.1
     - 3.0
     - 2.8
     - 4.5
     - 5.5
     - 6.3
     - 6.9

At ``t = 60`` (12,868 steps) the run takes 12.9 s (18.9 s with compilation) on
the eight cores of one L3 domain, 23 s on two domains and 33 s (37 s) on all 64
cores; on 128 hardware threads it took 37 s (43 s). In float64 the 2,145 steps
take 12.4, 4.8 and 9.8 s on 1, 8 and 64 threads.

An eight-``k_y`` scan to ``t = 60`` (``k_y = 0.1`` to ``0.45``, every point a
cold solve with compilation) took 273 s in one process on 64 cores, 122 s in
one process on one domain, 135 s on eight unpinned worker processes and 36.5 s
on eight worker processes pinned one per domain; eleven ``k_y`` on eleven
pinned workers took 46.7 s. A pinned worker runs its ``k_y`` in about 19 s
warm against 12.9 s alone on the node: the eight share memory bandwidth and
clock. Growth rates agree with the one-process scan to 6e-8 relative
(float32 reduction order).

.. list-table:: Nonlinear Cyclone, ``192 x 64 x 24``, ``(Nl, Nm) = (4, 8)``, fixed-step ``rk4``, diagnostics off; ms per step from the difference of 20- and 60-step calls
   :header-rows: 1

   * - threads
     - 1
     - 4
     - 8
     - 16
     - 32
     - 64
     - 128
   * - float32
     - 723
     - 419
     - 372
     - 351
     - 249
     - 184
     - 204
   * - speedup (efficiency)
     - 1
     - 1.7 (43%)
     - 1.9 (24%)
     - 2.1 (13%)
     - 2.9 (9%)
     - 3.9 (6%)
     - 3.5 (3%)

In float64 a step takes 726 ms on 8 threads and 302 ms on 64. Second hardware
threads cost time: alternating runs on one node gave 184, 197 and 183 ms on the
64 cores and 204, 212 and 230 ms on all 128 threads. The deck's adaptive,
diagnosed run to ``t = 400`` (5,037 steps, ``Q_i = 6.82 +- 0.20``) took 21.4
minutes with compilation on the 64 cores of another node of the same type.

Where the time goes (``perf`` on the 64-thread run): about half in XLA's fused
elementwise kernels and almost all the rest in the DUCC FFT library that
XLA:CPU calls, mostly in its copies into and out of SIMD buffers. XLA assigns
a memory-bound fusion at most ``ceil(sqrt(threads))`` parallel tasks (eight
of 64 threads; read from ``outer_dimension_partitions`` in the compiled
module), so an elementwise update of the 39 MB state reaches 51 GB/s on 64
threads. The same update, FFT along ``z`` and 2-D perpendicular FFT split over
eight logical CPU devices run 1.5, 2.4 and 2.1 times faster, so a per-kernel
task count that grows with the thread count would lift the step by up to about
two. GKX's species--Hermite mesh on logical CPU devices does not collect that
gain: with its field all-reduce and Hermite halo per stage the step took 348 ms
on two devices and 449 ms on four.

For GPU runs, record the accelerator model, software versions, precision and
whether other jobs share the device. Transfer and output costs belong in the
timing when they are part of the intended workflow.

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
