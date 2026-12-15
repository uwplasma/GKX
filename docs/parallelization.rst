Parallel execution
==================

GKX supports independent solver batches and a species--Hermite mesh for a
single nonlinear solve. An untuned nonlinear CLI run uses one device when it fits. Device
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

One linear solve
----------------

A linear solve runs on one device. The one split it keeps is one species per
device, ``strategy = "velocity"``, ``axis = "species"`` with ``solver =
"time"``: it gains only when the dissipative terms are off, and each call
recompiles. The Hermite and species--Hermite linear routes and ``strategy =
"state"`` were removed in favour of independent ``k_y``: none was faster than
a serial solve. Measured on two cores (four hardware threads) of a Xeon
W-2295, float64, logical CPU devices, kinetic-electron Cyclone, one ``k_y``,
December 2026; with end damping off the final states agree with serial to
1e-15:

.. list-table::
   :header-rows: 1

   * - Route
     - ``(Nl, Nm)``
     - ms per step, serial
     - ms per step, split
     - Extra per call
   * - species, 2 devices, no collisions, hypercollisions or end damping
     - (4, 8) / (16, 128)
     - 1.9--2.1 / 60--72
     - 0.85--1.15 / 48
     - 1.9--2.2 s
   * - species, 2 devices, the deck's terms
     - (4, 8) / (16, 128)
     - 1.9--2.0 / 68
     - 1.1--1.9 / 76
     - 2.5--3.5 s
   * - Hermite (removed), 2 or 4 devices, one RHS, single species
     - (2, 8) / (8, 64)
     - 0.18 / 41
     - 7.3--8.0 / 59--61
     - fails inside ``jit``
   * - species--Hermite (removed), 4 devices, ``rk2``
     - (4, 8) / (16, 128)
     - 0.82 / 26
     - 0.76 / 50
     - 1.5 s

Nonlinear species--Hermite mesh
-------------------------------

Request the nonlinear mesh explicitly:

.. code-block:: toml

   [parallel]
   strategy = "shard_map"
   axis = "species_hermite"
   num_devices = 2
   strict_identity = true

Alternatively, ``[parallel] auto = true`` picks the route: serial on the
default device, or the species--Hermite mesh when the state does not fit one
device (:ref:`placement`). Untuned nonlinear CLI runs also use this memory rule
for eligible single-process GPU workloads. An explicit ``[parallel]`` setting
takes precedence. Set ``strategy = "serial"`` to keep one device. Conflicting
explicit strategy or axis settings raise a configuration error.

``gkx doctor case.toml`` prints the machine, the packages, the devices, the
relevant environment, the deck's ``[parallel]`` settings and a seconds-long
solve-and-gradient check on every device; its output is what a support
request needs.

.. _placement:

Automatic placement
-------------------

With progress enabled, the nonlinear CLI reports selected and visible
devices, the effective CPU affinity where available, and the memory decision
when a device limit is known. Set ``--cpu-threads N`` to narrow the CPU mask
on supported hosts. Choose the platform with ``JAX_PLATFORMS`` and pass
``--no-progress`` to hide placement and progress messages.

The memory estimate uses complex128 under x64 and complex64 otherwise. The
working set is estimated at 14 times the state size. One device is used when
the estimate fits within 90% of its allocator limit. A compatible
species--Hermite mesh is selected when the estimate exceeds that budget and the
supported workload fits every selected device's budget. If no compatible
mesh fits, an untuned CLI launch stops before allocating the initial state.
Reduce the resolution, expose more suitable GPUs, or explicitly request
serial placement to override the memory check. The oversized mesh skips the
serial identity replay because the workload exceeds the single-device memory
budget. You can still request an explicit identity check with a mesh when the
serial reference fits.

With ``[parallel] auto = true``, ``num_devices = 1`` forces serial and
``num_devices = N`` forces an N-device mesh. The Python API and multi-process
CLI runs require an explicit request for memory-based placement.
``benchmarks/placement.py`` reproduces the table on any machine.

Warm time per step in milliseconds of one nonlinear Cyclone box (rk4, fixed
step, float64, ``(Nx, Ny)`` = 16, 32, 64 with ``(Nl, Nm)`` = (2, 4), (4, 8),
(8, 16), the same moment counts on every species, kinetic electrons at the ion
count). The A100 and EPYC columns come from one Perlmutter GPU node (A100
memory size not recorded; the EPYC 7763 run uses 32 cores); the M3 Max shared its cores with other work.

.. csv-table::
   :header: "Regime", "Size", "A100", "EPYC 32 cores", "M3 Max"
   :widths: 24, 8, 12, 16, 12

   "electrostatic, adiabatic e","low",43,43,19
   "","medium",56,193,71
   "","high",212,4214,1289
   "electrostatic, kinetic e","low",50,55,43
   "","medium",74,387,173
   "","high",409,"",5046
   "electromagnetic, adiabatic e","low",74,95,47
   "","medium",87,253,114
   "","high",263,"",1673
   "electromagnetic, kinetic e","low",81,86,53
   "","medium",142,468,283
   "","high",478,9479,4242

The A100 beats 32 EPYC cores from the medium box on (3.5 to 4.5 times) and
ties at the low one, where launch latency sets the time. A consumer card
is different: on a 36-core x86 host (loaded by other jobs) the RTX A4000, whose
float64 rate is 1/64 of its float32 rate, takes 1.25 s per step for the
adiabatic electrostatic high box against 5.4 s on the cores, but 211 and
449 ms at the low and medium boxes against 74 and 265 ms. Auto does not move a
run between a GPU and the CPU; set ``JAX_PLATFORMS=cpu`` to run on the cores. The cold first solve takes
6 to 27 s on the A100 and 3 to 102 s on the EPYC cores. A species--Hermite mesh does not
beat one A100 while the state fits it (Perlmutter A100, memory size not
recorded):

.. csv-table::
   :header: "Box", "1 GPU", "2 GPUs", "4 GPUs", "8 GPUs, 2 nodes"
   :widths: 30, 14, 14, 14, 18

   "ES adiabatic, medium: ms/step",55,97,96,""
   "ES adiabatic, high: ms/step",208,264,237,436
   "ES adiabatic, high: peak GiB per GPU",5.2,3.5,1.9,1.4
   "EM kinetic, high: ms/step",469,481,452,779
   "EM kinetic, high: peak GiB per GPU",10.5,5.9,4.6,2.9

The mesh buys memory: the peak per GPU falls with the device count, and a box
of 204 million state elements (``Nx = Ny = 128``, ``(Nl, Nm) = (8, 32)``), which
needs about 41 GiB on one 40 GB device, runs on 8 GPUs at 7.3 GiB each and
1.55 s per step. Four GPUs of a node beat two; eight GPUs over two nodes lose
to one. The rule therefore stays serial while the working set fits, and
otherwise takes the widest mesh in one process or the narrowest that fits
across processes.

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
along that coordinate. Diagnostic split/reassemble helpers do not establish
nonlinear transport accuracy or multi-device speedup.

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
The multi-task start-up and ``python -m gkx`` need a GKX newer than 2.10.0,
which the repository provides:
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

With every GPU of the node visible (``--gpu-bind=none``) each task takes the
GPU whose index is its ``SLURM_LOCALID``; with one visible GPU per task
(``--gpus-per-task=1``) it takes that one and sets ``NCCL_P2P_DISABLE=1`` and
``NCCL_SHM_DISABLE=1`` unless they are set, because NCCL cannot reach the
hidden GPUs of the node directly (chain solve 2.94 ms against 2.68 ms with
``--gpu-bind=none``, 4 tasks, one node). On Perlmutter the ``nccl-cu13-plugin`` Shifter
module carries the collectives over Slingshot. CPU tasks use Gloo.

The tasks share the kinetic-electron IMEX chain solve
(``imex-ark3``, ``imex-ars3``): the twist-shift chains are independent, each
task solves its share and keeps only the factors of its own chains. Every task
still factors all the chains first, so the peak memory per GPU is that of a
one-GPU run, while the factors held afterwards fall with the number of GPUs.
The explicit right-hand
side still runs whole on every task, unless ``[parallel]`` selects the
species--Hermite mesh above. Measured on Perlmutter (A100, memory size not recorded, complex64, example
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
column. One process with several GPUs keeps the chains on one of them, because
moving the factors on every call would cost 6 to 7 times the one-GPU solve. At
tutorial size a whole run is bound by compilation, and the eight-task run of
example 05 takes as long as the one-GPU run; its energies agree with it to
:math:`5\times10^{-6}`.

Kinetic-electron steps at production size, measured 3 to 5 December 2026 on
Perlmutter A100 40 GB nodes (``nvcr.io/nvidia/jax:26.10-py3`` with
``nccl-cu13-plugin``, complex64, warm compilation cache): Cyclone 48 x 48 x 48,
(4, 16), ``imex-ark3`` at fixed dt 0.02, 128 steps, one task per GPU, time per
step from the progress lines. Time per step:

.. list-table::
   :header-rows: 1

   * - GPUs (tasks, nodes)
     - time per step
   * - 1
     - 53.8 ms
   * - 4 (4, 1)
     - 31.9 ms
   * - 8 (8, 2)
     - 29.3 ms
   * - 16 (16, 4)
     - 26.7 ms

That is 1.7 times faster on four GPUs than on one and 2.0 times on sixteen.
About 62% of the step is the chain solve at 16 tasks, so the step cannot run
more than about 2.6 times faster however many tasks share it; the rest (the
explicit right-hand side) runs whole on every task. The species--Hermite mesh
of explicit runs is measured under "Measured on NERSC Perlmutter" below. Decks with collisions do not
take the mesh's named route and run on whole-state placement. Between nodes the
tasks need NCCL over Slingshot (Perlmutter's ``nccl-cu13-plugin`` module): a
pip-installed JAX without it takes 19.3 ms per chain solve on eight tasks
against 8.6 ms with it (A100 80 GB nodes; the node type of the 19.3 ms run is
not recorded).

On a workstation one process does not spread the chain solve over the cores
(M3 Max, 14 cores: 139 ms with the default thread pool, 138 ms on one thread,
16 x 16 x 48 box); two tasks of one step on the same machine take 108 ms.
``gkx scan --workers N`` runs independent :math:`k_y` points in N threads or
processes. ``XLA_FLAGS="--xla_force_host_platform_device_count=N"`` exposes N
logical CPU devices; they share one thread pool, so they test a mesh and do not
speed a run up.

The selected mesh must contain devices from every initialized process. Auto
selection balances the participating device count across processes before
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
