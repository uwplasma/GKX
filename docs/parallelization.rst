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

Active physical collisions when the Hermite axis is split (species-only meshes
with ``nm_chunks == 1`` support local collisions), sources, fixed-mode
restrictions, checkpointing, additional state sharding, unequal per-species
moment counts and reflectionless closures use the ordinary solver with
whole-state placement. For stiff kinetic-electron runs (``imex-ars3`` /
``imex-ark3``), ``ChainImplicitLinear`` automatically shards decoupled
twist-shift chains across all visible devices via ``jax.shard_map`` while
caching ``B^-1 U`` to avoid a second block-Thomas solve per stage. Status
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

.. code-block:: bash

   #SBATCH -N 2 --ntasks-per-node=4 --gpus-per-node=4 -C gpu
   #SBATCH --image=nvcr.io/nvidia/jax:26.10-py3 --module=gpu,nccl-cu13-plugin
   export XLA_PYTHON_CLIENT_PREALLOCATE=false
   srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none shifter gkx case.toml --out run

With every GPU of the node visible (``--gpu-bind=none``) each task takes the
GPU whose index is its ``SLURM_LOCALID``; with one visible GPU per task
(``--gpus-per-task=1``) it takes that one and sets ``NCCL_P2P_DISABLE=1`` and
``NCCL_SHM_DISABLE=1`` unless they are set, because NCCL cannot reach the
hidden GPUs of the node directly (chain solve 2.94 ms against 2.68 ms with
``--gpu-bind=none``, 4 tasks, one node). On Perlmutter the ``nccl-cu13-plugin`` Shifter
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
:math:`5\times10^{-6}`. Use several tasks when the chain solve dominates the
step.

On a workstation, XLA already uses the cores through its thread pool, and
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
