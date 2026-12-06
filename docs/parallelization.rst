Parallel execution
==================

GKX supports independent solver batches and an opt-in species--Hermite mesh
for a single nonlinear solve. Parallel execution defaults to serial. Device
placement, numerical identity and speedup are separate properties: measure
execution time only after checking the observables against a serial run.

Independent scans and ensembles
-------------------------------

Use ``ky_scan_batches`` and ``batch_map`` from ``gkx.parallel`` for JAX-array
workloads, and ``independent_map`` for Python tasks. Independent tasks retain serial
result ordering. A runtime linear scan can request workers through TOML:

.. code-block:: toml

   [parallel]
   strategy = "batch"
   axis = "ky"
   num_devices = 2
   backend = "auto"

``backend`` also accepts ``"thread"`` and ``"process"``. This policy runs
separate solver calls; it does not partition one distribution array. Thread
workers share the calling process and its default device; process workers are
spawned interpreters that each take their own default device, the same GPU.
Spawned workers re-import the calling script, so guard its entry point with
``if __name__ == "__main__":``. For one GPU per run, start one process per GPU
(for example one ``srun`` task per GPU). Choose worker counts that fit both
device memory and host resources.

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

``gkx doctor case.toml`` prints the machine, the packages, the devices, the
relevant environment, the deck's ``[parallel]`` settings and a seconds-long
solve-and-gradient check on every device; its output is what a support
request needs.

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
With ``method = "auto"`` a mesh run always takes ``rk4-pi``: the exact-drift
``lawson-rk4-pi`` transforms the whole Hermite axis at once. A serial ``auto``
run that picks ``lawson-rk4-pi`` therefore takes other, larger steps (on the
Cyclone box at 192 x 64, ``Nm = 32``: a first step of 0.073 against 0.014);
compare routes with an explicit method. With the same method the mesh
reproduces the serial steps: the CFL-limited ``rk4`` to the last bit over
``t = 12`` on a 64 x 32 box, ``rk4-pi`` to rounding at first, but its error
controller amplifies the reordered sum of its error norm (the one reduction it
adds), by about ten per output sample here, so ``strict_identity`` holds for ``rk4-pi`` only over short
horizons.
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
iteration with 31 state-sized vectors) runs on the mesh when it runs: for a
light kinetic species, and for an end absorber strong enough to set the step.
When a device cannot hold its basis, every process skips it alike; a
fixed-step run then reports its CFL margin from the analytic bound with a
warning. ``return_state = true``
copies the state to every host one shard at a time. Each host therefore holds
one complete state per process in host memory, while device memory per GPU
falls with the number of GPUs. The linear-operator tables, the fields and the
perpendicular transforms stay whole on every GPU. Strict identity compares
addressable shards and exchanges error scalars, but its serial reference run
holds the whole state on one device, so it applies only to problems that fit
one GPU.

Benchmark warm runs after compilation, wait for device completion and report
the workload, backend, device count, precision and numerical tolerances with
the timing. Reproduce results with the checked-in tests and benchmark drivers;
keep generated measurements outside version control. See :doc:`performance`
for timing practice and :doc:`nonlinear_autodiff` for derivative limits.

Measured on NERSC Perlmutter
----------------------------

GPU nodes with one 64-core AMD EPYC 7763 and four NVIDIA A100-SXM4-80GB, joined
by HPE Slingshot 11; JAX 0.12.1 with NCCL; one process per GPU started by
``srun`` and ``jax.distributed.initialize``, December 2026. Nonlinear Cyclone
Miller deck, ``Nz = 24``, ``Nl = 4``, complex64, fixed-step ``rk4``,
diagnostics off, persistent compilation cache off. Each point is one warm call
at each of two horizons; their difference gives the cost per step and the
remainder the cost per call. Memory is the peak device memory of each GPU (all
processes agree to 0.1%).

.. list-table:: Peak memory per GPU; cost per step in ms (speedup); cost per call in s
   :header-rows: 1
   :widths: 20 12 12 12 14 14 14

   * - Problem
     - 1 GPU
     - 2 GPUs
     - 4 GPUs
     - 8 GPUs, 2 nodes
     - 12 GPUs, 3 nodes
     - 16 GPUs, 4 nodes
   * - 192 x 64, ``Nm = 48``
     - 8.9 GB; 45; 1.5
     - 4.5 GB; 25 (1.8); 2.4
     - 2.3 GB; 15 (3.0); 2.2
     - 1.2 GB; 13 (3.5); 2.3
     - 0.8 GB; 12 (3.7); 2.3
     - 0.6 GB; 12 (3.9); 2.3
   * - 192 x 64, ``Nm = 192``
     - 34.5 GB; 161; 4.6
     - 17.2 GB; 84 (1.9); 3.8
     - 8.7 GB; 45 (3.6); 3.0
     - 4.5 GB; 29 (5.6); 2.8
     - 3.2 GB; 23 (7.0); 2.7
     - 2.3 GB; 20 (8.2); 2.6
   * - 384 x 128, ``Nm = 240`` (about 170 GB in all)
     - does not fit
     - does not fit
     - 41.8 GB; 232; 8.1
     - 21.2 GB; 136; 6.3
     - 14.4 GB; 100; 5.7
     - 10.9 GB; 80; 5.4
   * - 768 x 256, ``Nm = 240`` (about 690 GB in all)
     - does not fit
     - does not fit
     - does not fit
     - steps only (see below)
     - 56.9 GB; 441; 17.7
     - 43.1 GB; 355; 16.3

Memory per GPU falls as one over the number of GPUs: the product of GPUs and
memory per GPU stays within 10% of the serial peak at ``Nm = 192`` and within 4%
across 4 to 16 GPUs for the larger boxes. These runs use the deck's end
absorber with the streaming-frequency estimate running; most of their memory is
its 31-vector basis, about three times what the step itself needs. On eight
GPUs the 768 x 256 box runs its steps (56.5 GB per GPU) but not that estimate,
so a fixed-step run takes the analytic CFL margin and an adaptive run does not
fit. Where the estimate does not run, the peak is the step's, about a third of
these values. The cost per call is below the serial one: the step is compiled
once per process and kept, and the estimate takes 1.4 to 2.1 s on two to four
GPUs at ``Nm = 192`` against 4.4 s serially.

The step stops shortening when a GPU holds a few Hermite moments (three to six
at ``Nm = 48`` beyond one node): the field solve and the perpendicular
transforms, which do not depend on ``Nm``, run on every GPU, and every stage
exchanges fields and halos, across the network between nodes. A larger
perpendicular box per moment scales further: at 384 x 128 the parallel
efficiency relative to four GPUs is 85% on 8, 77% on 12 and 73% on 16; at
768 x 256 it is 93% from 12 to 16 GPUs. At the production ``(4, 8)`` the halo
send/receive and field all-reduce kernels take 32% of the GPU kernel time on
two GPUs (Nsight Systems).

State sharding along ``k_y`` or ``k_x`` (``[time] state_sharding``, one
process) makes the ``(4, 8)`` run at most 13% faster on two and four GPUs and
leaves the memory per device unchanged (2.2 to 2.6 GB). On one process with two
GPUs the species--Hermite mesh passes ``strict_identity``.

Independent linear runs, one per GPU (Cyclone ``(12, 32)``, one ``k_y`` each,
no communication), take 20 s of wall time for 4, 8, 12 and 16 runs on one to
four nodes, including start-up and compilation: the ensemble scales with the
number of GPUs.
