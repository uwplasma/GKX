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

Active physical collisions, sources, fixed-mode restrictions, checkpointing,
additional state sharding, unequal per-species moment counts and reflectionless
closures use the ordinary solver with whole-state placement. IMEX policies also
use that fallback. Status messages identify this placement; it does not establish
distributed RHS work. Unsupported strategies or axes still raise.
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

Initialize JAX distributed execution externally and enter the solve on every
rank. The selected mesh must contain devices from every initialized process.
Auto selection balances the participating device count across processes before
factoring the species--Hermite mesh. The ``ky`` placement diagnostic accepts
only one process.

Each process keeps on its devices only its shards of the state and of
state-sized temporaries. The initial condition, and a restart, is built in host
memory and every process copies its own Hermite blocks to its devices. The
streaming-frequency estimate that bounds the explicit step (an Arnoldi
iteration with 31 state-sized vectors, run for linked boxes with an end
absorber and for kinetic electrons) runs on the mesh. ``return_state = true``
copies the state to every host one shard at a time. Each host therefore holds
one complete state per process in host memory, while device memory per GPU
falls with the number of GPUs. The linear-operator tables, the fields and the
perpendicular transforms stay whole on every GPU. Strict identity compares
addressable shards and exchanges error scalars, but its serial reference run
holds the whole state on one device, so it applies only to problems that fit
one GPU.

Peak device memory per GPU and cost per step on NERSC Perlmutter (A100-SXM4-80GB,
one process per GPU, four per node; JAX 0.12.1, complex64; Cyclone Miller deck,
``Nz = 24``, ``Nl = 4``, fixed-step ``rk4``, diagnostics off; the cost per step
is the difference of two horizons of a warm call):

.. list-table::
   :header-rows: 1

   * - Problem
     - 1 GPU
     - 4 GPUs
     - 8 GPUs, 2 nodes
     - 12 GPUs, 3 nodes
     - 16 GPUs, 4 nodes
   * - 192 x 64, ``Nm = 192``
     - 34.5 GB, 161 ms
     - 8.7 GB, 45 ms
     - 4.5 GB, 29 ms
     - 12CELL
     - 2.3 GB, 20 ms
   * - 384 x 128, ``Nm = 240`` (about 170 GB)
     - does not fit
     - 41.8 GB, 232 ms
     - 21.2 GB, 136 ms
     - 14.4 GB, 101 ms
     - 10.9 GB, 80 ms
   * - 768 x 256, ``Nm = 240`` (about 690 GB)
     - does not fit
     - does not fit
     - does not fit
     - 56.9 GB, 449 ms
     - 43.1 GB, 355 ms

Memory per GPU falls as one over the number of GPUs to within 4%; most of it
is the 31-vector Arnoldi basis of the streaming-frequency estimate, about three
times what the step itself needs, so on eight GPUs the largest case runs its
steps but not that estimate. The step stops shortening when a GPU holds a few
Hermite moments: the field solve and the perpendicular transforms are repeated
on every GPU, and every stage exchanges fields and halos, across the network
between nodes.

Benchmark warm runs after compilation, wait for device completion and report
the workload, backend, device count, precision and numerical tolerances with
the timing. Reproduce results with the checked-in tests and benchmark drivers;
keep generated measurements outside version control. See :doc:`performance`
for timing practice and :doc:`nonlinear_autodiff` for derivative limits.
