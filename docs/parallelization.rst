Parallel execution
==================

GKX supports independent solver batches and an opt-in species--Hermite mesh
for a single nonlinear solve. Parallel execution defaults to serial. Device
placement, numerical identity and speedup are separate properties: measure
execution time only after checking the observables against a serial run.

Independent scans and ensembles
-------------------------------

Use ``gkx.ky_scan_batches`` and ``gkx.batch_map`` for JAX-array workloads,
and ``gkx.independent_map`` for Python tasks. Independent tasks retain serial
result ordering. A runtime linear scan can request workers through TOML:

.. code-block:: toml

   [parallel]
   strategy = "batch"
   axis = "ky"
   num_devices = 2
   backend = "auto"

``backend`` also accepts ``"thread"`` and ``"process"``. This policy runs
separate solver calls; it does not partition one distribution array. Choose
worker counts that fit both device memory and host resources.

Nonlinear species--Hermite mesh
-------------------------------

Request the nonlinear mesh explicitly:

.. code-block:: toml

   [parallel]
   strategy = "shard_map"
   axis = "species_hermite"
   num_devices = 2
   strict_identity = true

Alternatively, ``[parallel] auto = true`` selects the species--Hermite mesh
from visible devices. The default ``auto`` is false. Conflicting explicit
strategy or axis settings raise a configuration error.

The mesh factors devices across species first, then Hermite moments. The
Hermite block count must divide the Hermite extent exactly, and each block
must accommodate the width-two halo. Auto mode selects the largest compatible
subset within the device budget; an explicit incompatible device count raises.
The perpendicular plane, Laguerre moments and field-line coordinate remain replicated. Consequently, the FFTs
operate on local complete axes. Field moments use collective reductions;
Hermite neighbours use halo exchanges when that axis is split.

``gkx.parallel.integrators.integrate_nonlinear_species_hermite`` provides
the named-collective integration path. Named collectives support ``rk2``,
``rk3``, ``rk4``, ``sspx3`` and adaptive ``rk4-pi`` with production diagnostics, adaptive chunks, progress and saturation
checks. Fixed-step diagnostics-off runs use a final-state scan when supported.
Diagnosed preparation uses the same backend with ``strict_identity = false``.
Its fixed-step array interface supports matched model differentiation under the
prepared topology constraints described in :doc:`api`.

Active physical collisions, sources, fixed-mode
restrictions, checkpointing, additional state sharding, unequal per-species
moment counts and reflectionless closures use the ordinary solver with
whole-state placement. Stiff kinetic-electron runs (``imex-ars3`` /
``imex-ark3``) cache ``B^-1 U`` in ``ChainImplicitLinear`` to avoid a second
block-Thomas solve per stage; their twist-shift chains are split only across
the tasks of a multi-process run (below), never across the GPUs of one
process. Status
messages identify placement; unsupported strategies or axes still raise.
Adaptive chain IMEX and generic ``imex`` preparation are refused. Changing a
method or collision model changes the numerical problem and requires its own
validation.

``strict_identity`` defaults to true. It compares the parallel result with a
serial execution, including the final state and energy and transport traces.
Its runtime tolerances are ``atol = 5e-6`` and ``rtol = 1e-4``. This additional
execution has a cost; keep it enabled while qualifying a new workload.

Limits and verification
-----------------------

The ``ky`` nonlinear axis is a routing diagnostic. It does not establish
distributed perpendicular FFT execution. A whole-state ``z`` split is
unsupported because the production streaming operator uses a spectral FFT
along that coordinate. Diagnostic split/reassemble and linear-slice helpers
do not establish nonlinear transport accuracy or multi-device speedup.

For each new mesh, compare the same initial state, timestep policy, precision,
collision model and output sampling against serial execution. Check final
states, fields, conserved quantities and transport windows. Logical CPU
devices are useful for communication and differentiation checks, but share
physical CPU resources and cannot establish hardware scaling.

Multiple processes
------------------

One process per GPU, launched as one ``srun`` or ``mpirun`` step, is how a
run uses several nodes. ``gkx`` joins the step by itself: when the step has
more than one task (``SLURM_STEP_NUM_TASKS`` or ``OMPI_COMM_WORLD_SIZE`` above
1) it calls ``jax.distributed.initialize()`` before any JAX computation, the
first task prints and writes the outputs, and the others stay silent. A plain
``gkx`` in a batch script is one task whatever ``SLURM_NTASKS`` says, and runs
on one process. ``GKX_DISTRIBUTED=0`` opts out. A Python script calls
``jax.distributed.initialize()`` itself, first, and enters the solve on every
task.

The JAX image has no GKX: install it once into the user base, on a login node.
The multi-task start-up and ``python -m gkx`` need the next GKX release (2.10.0
on PyPI has neither); until it is out, install from the repository:
``shifter --image=nvcr.io/nvidia/jax:26.10-py3 python -m pip install --user
"gkx @ git+https://github.com/uwplasma/GKX"``. Give each job its own compile
cache: tasks that share the default ``~/.cache/gkx/jax`` with each other and
with other jobs read entries another task is still writing, warn about
truncated entries and compile again.

.. code-block:: bash

   #SBATCH -N 2 --ntasks-per-node=4 --gpus-per-node=4 -C gpu
   #SBATCH --image=nvcr.io/nvidia/jax:26.10-py3 --module=gpu,nccl-cu13-plugin
   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   export GKX_JAX_CACHE_DIR=$SCRATCH/gkx-cache/$SLURM_JOB_ID
   srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none shifter python -m gkx case.toml --out run

Each task takes the GPU whose index is its ``SLURM_LOCALID``, so
``--gpu-bind=none`` is required. On Perlmutter the ``nccl-cu13-plugin`` Shifter
module carries the collectives over Slingshot. CPU tasks use Gloo.

What the tasks share today is the kinetic-electron IMEX chain solve
(``imex-ark3``, ``imex-ars3``): the twist-shift chains are independent, each
task solves its share, and every task holds the factors. The explicit right-hand
side still runs whole on every task, unless ``[parallel]`` selects the
species--Hermite mesh above. Measured on Perlmutter (A100, complex64, example
05 geometry, uniform (4, 16) moments), time of one chain solve:

.. list-table::
   :header-rows: 1

   * - Box, chains
     - main, 1 GPU
     - 1 GPU
     - 8 tasks, 2 nodes
     - stored factors
   * - 16 x 16 x 48, 144
     - 7.98 ms
     - 5.50 ms
     - 2.33 ms
     - 1.00 to 1.67 GB
   * - 16 x 32 x 48, 272
     - 12.41 ms
     - 8.87 ms
     - 2.85 ms
     - 1.88 to 3.16 GB

The one-GPU gain comes from storing :math:`B^{-1}U`, which replaces the second
block solve of each stage by a product and costs the extra memory in the last
column. One process with several GPUs keeps the chains on one of them: moving
the factors on every call made that 6 to 7 times slower than one GPU. At
tutorial size a whole run is bound by compilation, and the eight-task run of
example 05 took as long as the one-GPU run; its energies agree with it to
:math:`5\times10^{-6}`.

Whole steps at production size (Perlmutter, A100 40 GB, complex64, warm
compilation cache; 8-GPU Cyclone row on 80 GB nodes). Kinetic electrons:
Cyclone 48 x 48 x 48, (4, 16), ``imex-ark3`` at fixed dt 0.02. Hermite mesh:
adiabatic Cyclone 192 x 64 x 24, (8, 32), ``rk4`` at dt 0.008, ``[parallel]``
species--Hermite mesh. Time per step:

.. list-table::
   :header-rows: 1

   * - GPUs (tasks, nodes)
     - kinetic electrons
     - Hermite mesh
   * - 1
     - 53.8 ms
     - 61.0 ms
   * - 4 (4, 1)
     - 31.9 ms
     - 27.4 ms
   * - 8 (8, 2)
     - 29.3 ms
     - 23.6 ms
   * - 16 (16, 4)
     - 26.7 ms
     - 22.4 ms

That is 1.7 and 2.2 times faster on four GPUs than on one, and 2.0 and 2.7
times on sixteen. About 62% of the kinetic-electron step is the chain solve, so
the step cannot run more than 2.6 times faster however many tasks share it;
the rest (the explicit right-hand side) runs whole on every task. What the
Hermite mesh gains depends on the work per GPU, not on the moment count alone:
collisionless HSX at (8, 16) steps 1.8 times faster on four GPUs (four moments
per GPU: 27.4 ms against 50.0 ms), while Cyclone at (4, 32) on four GPUs steps
12% slower than on one (27.4 ms against 24.4 ms). Decks with collisions do not
take the mesh's named route and run on whole-state placement, which was slower
in the one case measured (HSX (8, 16) with collisions: 85 ms against 54 ms). One process with four GPUs
and the mesh runs as fast as four tasks (27.3 ms). Peak memory per GPU does not
fall with the mesh: it is set before the first step by the streaming CFL
estimate on the whole state (11.1 GB here; the steps hold 1.5 GB per GPU on
eight). Between nodes the tasks need NCCL over Slingshot (Perlmutter's
``nccl-cu13-plugin`` module): a pip-installed JAX without it took 19.3 ms per
chain solve on eight tasks against 8.6 ms.

On a workstation one process does not spread the chain solve over the cores
(M3 Max, 14 cores: 139 ms with the default thread pool, 138 ms on one thread,
16 x 16 x 48 box); two tasks of one step on the same machine took 108 ms.
``gkx scan --workers N`` runs independent :math:`k_y` points in N threads or
processes. ``XLA_FLAGS="--xla_force_host_platform_device_count=N"`` exposes N
logical CPU devices; they share one thread pool, so they test a mesh and do not
speed a run up.

The selected mesh must contain devices from every initialized process. Auto
selection balances the participating device count across processes before
factoring the species--Hermite mesh. The ``ky`` placement diagnostic accepts
only one process.

A runtime call with ``return_state = true`` gathers the full global state onto
every host, so each host needs memory for that complete array. Strict identity
checks compare addressable shards and exchange error scalars rather than
gathering the state solely for validation. Plan state-return and host-memory
costs separately from the distributed device allocation.

Benchmark warm runs after compilation, wait for device completion and report
the workload, backend, device count, precision and numerical tolerances with
the timing. Reproduce results with the checked-in tests and benchmark drivers;
keep generated measurements outside version control. See :doc:`performance`
for timing practice and :doc:`nonlinear_autodiff` for derivative limits.
