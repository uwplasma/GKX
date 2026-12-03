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

The ``gkx`` CLI automatically calls ``jax.distributed.initialize()`` when
``SLURM_NTASKS > 1`` or ``JAX_COORDINATOR_ADDRESS`` is set, and restricts
command artifact writes to process 0 so multi-node jobs do not race on shared
filesystems. For Python scripts, call ``solvax.initialize_distributed()`` (or
``jax.distributed.initialize()``) before any JAX computation and enter the
solve on every rank. On multi-node GPU clusters with Slurm (for example,
NERSC Perlmutter with 4 GPUs per node and the Slingshot NCCL plugin):

.. code-block:: bash

   export JAX_ENABLE_X64=1 GKX_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
   srun -N 2 -n 8 --gpus-per-node=4 --gpu-bind=none \
     shifter --module=gpu,nccl-cu13-plugin --image=nvcr.io/nvidia/jax:26.10-py3 \
     gkx run case.toml

Key parameters and environment settings for HPC and multi-device runs:

.. list-table::
   :header-rows: 1

   * - Parameter / Setting
     - Default
     - Use for HPC and parallelization
   * - ``[time] method``
     - explicit RK / Lawson
     - Use ``"imex-ars3"`` (or ``"imex-ark3"``) for stiff kinetic electrons; ``ChainImplicitLinear`` caches ``B^-1 U`` and shards twist-shift chains across all visible devices
   * - ``[[species]] Nl``, ``Nm``
     - uniform across species
     - Set smaller ion moment counts than electron moment counts so IMEX block factorizations shrink to each species' active moments
   * - ``[grid] Ny``
     - deck-specific
     - Controls twist-shift chain count; keep ``n_chains >= n_devices`` so all GPUs receive chains (leaving ``jax_default_device`` unpinned)
   * - ``[time] compact_modes``
     - ``true``
     - Keeps only active spectral modes in the step and IMEX chains
   * - ``[parallel] state_sharding``, ``strict_identity``
     - off / ``true``
     - Species--Hermite mesh for supported multi-device runs; disable ``strict_identity`` after qualifying a new mesh
   * - ``return_state``
     - ``false``
     - Keep ``false`` on multi-node runs to avoid gathering the full global state onto every host
   * - ``GKX_X64=1``, ``JAX_ENABLE_X64=1``
     - float32 default
     - Set both for float64 precision across all ranks
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - JAX preallocates
     - Prevents OOM when sharing GPUs or running multi-rank Slurm jobs
   * - ``GKX_DISTRIBUTED=0``
     - auto on ``SLURM_NTASKS > 1`` or ``JAX_COORDINATOR_ADDRESS``
     - Opts out of automatic ``jax.distributed`` bootstrap in ``gkx`` CLI
   * - ``XLA_FLAGS="--xla_force_host_platform_device_count=N"``
     - 1 host CPU device
     - Exposes ``N`` logical host devices on multi-core CPU workstations
   * - ``--module=gpu,nccl-cu13-plugin``
     - off in base Shifter
     - Required on Perlmutter so multi-node NCCL collectives use Slingshot-11 RDMA instead of TCP

For multi-core CPU workstations without GPUs, XLA uses host threads
automatically; to test or run multi-device sharding across CPU cores, expose
logical host devices with ``XLA_FLAGS="--xla_force_host_platform_device_count=4"``.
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
