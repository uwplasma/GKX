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

When ``auto`` is unset, a nonlinear run in one process with several GPUs
takes the largest species--Hermite mesh that keeps 64 or more of the
``Ns * Nl * Nm`` velocity moments on every GPU, if its stepper and terms
have the named route below; otherwise it stays
on one device. The run log says which, in a line that starts with
``parallel auto:``. On four A100s (Cyclone 192 x 64 x 24, 2048 steps) the rule
takes 2 GPUs at ``(Nl, Nm) = (4, 32)`` (21.4 against 24.3 ms per step), 4 GPUs at
``(8, 32)`` (27.7 against 61.3) and ``(8, 64)`` (47.6 against 120.4), and 2 GPUs
on collisionless HSX at ``(8, 16)`` (44.0 against 50.1), and keeps one GPU at
``(4, 16)``. ``auto = true`` takes the largest compatible mesh whatever the
moment count; conflicting explicit strategy or axis settings then raise a
configuration error.

.. csv-table:: Defaults and how to change them
   :header: "What", "Default", "Change it with"
   :widths: 22, 40, 38

   "Nonlinear run, one process, several GPUs","Species--Hermite mesh at 64 or more Ns*Nl*Nm moments per GPU, else one GPU","``[parallel] auto = false`` or ``true``; ``gkx case.toml --set parallel.auto=false``; ``GKX_PARALLEL_AUTO=0`` or ``1``"
   "Linear ``k_y`` scan","One device, ``k_y`` after ``k_y``","``[parallel] strategy = ""batch""``; ``gkx scan --workers N``"
   "Compilation cache","On, in ``$XDG_CACHE_HOME/gkx/jax``","``GKX_JAX_CACHE=0``; ``GKX_JAX_CACHE_DIR``"

The deck key wins over the environment variable.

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

Measured on NERSC Perlmutter
----------------------------

GPU nodes with one 64-core AMD EPYC 7763 and four NVIDIA A100-SXM4-80GB, joined
by HPE Slingshot 11; JAX 0.12.1 with NCCL; one process per GPU started by
``srun`` and ``jax.distributed.initialize``, December 2026. Nonlinear Cyclone
grid ``192 x 64 x 24``, ``Nl = 4``, fixed-step ``rk4``, diagnostics off,
persistent compilation cache off. Each point is one warm call at each of two
horizons; their difference gives the cost per step and the remainder the cost
per call. At ``Nm = 48`` the two horizons differ by about 4 s, so a 0.5 s
spread in the cost per call moves the cost per step by about 15%.

.. list-table:: Cost per step in ms (speedup) and per call in s
   :header-rows: 1
   :widths: 14 12 14 14 14 14 14

   * - Hermite count
     - 1 GPU
     - 2 GPUs
     - 4 GPUs
     - 8 GPUs, 2 nodes
     - 12 GPUs, 3 nodes
     - 16 GPUs, 4 nodes
   * - ``Nm = 48``, per step
     - 45
     - 25 (1.8)
     - 15 (3.0)
     - 14 (3.3)
     - 13 (3.4)
     - 11 (4.2)
   * - ``Nm = 48``, per call
     - 1.5
     - 8.6
     - 8.9
     - 8.5
     - 9.0
     - 10.1
   * - ``Nm = 192``, per step
     - 161
     - 84 (1.9)
     - 46 (3.5)
     - 30 (5.4)
     - 26 (6.3)
     - 18 (8.9)
   * - ``Nm = 192``, per call
     - 4.6
     - 12.4
     - 13.2
     - 15.2
     - 17.1
     - 19.4

The species--Hermite mesh shortens the step: at ``Nm = 192`` two GPUs give 1.9
times and four 3.5 times the serial step rate, and 16 GPUs on four nodes 8.9
times (56% parallel efficiency). At ``Nm = 48`` the step levels off near 11 to
14 ms beyond one node, where each GPU holds three to six Hermite moments: the
per-stage halo and field exchanges cross the network, and the field solve and
its transforms, which do not depend on ``Nm``, run on every GPU. Each call also
carries a fixed cost that the serial route does not, which outweighs the step
savings below a few hundred steps. Most of it is compilation repeated on every
call: with the persistent compilation cache on (the default, see
:doc:`performance`) the 100-step call on two GPUs at ``Nm = 48`` takes 6.0 s
instead of 11.0 s. Process 0, the only one whose peak was recorded, still
reaches the serial peak device memory (8.9 GB at ``Nm = 48``, 34.5 GB at
``Nm = 192``), so the mesh does not extend
the problem size past what one GPU holds (about ``Nm = 400`` at this grid on
80 GB). At the production ``(4, 8)`` the halo send/receive and field all-reduce
kernels take 32% of the GPU kernel time on two GPUs (Nsight Systems), and a
400-step call takes 10 s against 4.3 s on one GPU.

State sharding along ``k_y`` or ``k_x`` (``[time] state_sharding``, one
process) makes the ``(4, 8)`` run at most 13% faster on two and four GPUs and
leaves the memory per device unchanged (2.2 to 2.6 GB). On one process with two
GPUs the species--Hermite mesh passes ``strict_identity``.

Independent linear runs, one per GPU (Cyclone ``(12, 32)``, one ``k_y`` each,
no communication), take 20 s of wall time for 4, 8, 12 and 16 runs on one to
four nodes, including start-up and compilation: the ensemble scales with the
number of GPUs.
