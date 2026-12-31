Choosing the solver, stepper, parallel route and collisions
===========================================================

A short guide to the choices that are easy to get wrong. Each row links to the
page that explains and measures it. :doc:`guidance` has the resolution and
step settings.

Linear solver
-------------

``[run] solver`` (or ``gkx.solve(..., solver=...)``) picks how a linear growth
rate is computed.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - ``solver``
     - What it does
     - Use it when
   * - ``"auto"`` (default)
     - Time integration and a fit. If the fitted ``(gamma, omega)`` is not a
       valid growth rate, or an implicit step fails, it runs the eigensolver
       instead.
     - You want a growth rate and do not need the time trace.
   * - ``"time"``
     - Time integration and a fit, always. The result keeps ``t``, ``z`` and
       ``field_history``.
     - The observable is a time history: zonal-flow residuals, GAM, open-line
       outflow, any decaying response.
   * - ``"krylov"``
     - The certified eigensolver: the Hermite-banded shift-invert when its
       blocks fit in memory, else ``adaptive`` Arnoldi (:doc:`solvers`).
     - Small decks, certification, damped or subdominant modes, a chosen
       branch.
   * - ``"explicit_time"``
     - The CFL-controlled explicit single-mode integrator.
     - Controlled comparisons of explicit time integration.

When ``"auto"`` falls back to the eigensolver, its result is an eigenpair:
``t``, ``z`` and ``field_history`` are ``None``. A run that needs the time
history must set ``solver = "time"``. The zonal-flow decks
(``examples/14_zonal_flows``, ``benchmarks/cases/collisional_zonal_response.toml``)
and the open-line decks of examples 17 and 18 set it for this reason. If the
eigensolver finds no growing mode either, ``"auto"`` reports ``NaN`` with a
warning; ``require_positive = false`` keeps the damped eigenvalue.

The eigensolver looks for the fastest-growing mode by default. To ask for the
mode nearest a complex eigenvalue
:math:`\lambda = \gamma - i\omega`, pass a shift. An explicit shift is kept
as given and the eigenpair nearest it is returned; it is not moved toward a
faster mode and dominance is not checked. ``shift=None`` restores the
automatic shift.

.. code-block:: python

   import gkx
   from gkx.solvers.linear.krylov import KrylovConfig

   deck = "examples/01_linear_tokamak/case.toml"
   ky, Nl, Nm = 0.3, 4, 8

   case = gkx.load(deck)
   for solver in ("time", "krylov", "auto"):
       r = gkx.solve(case, ky_target=ky, Nl=Nl, Nm=Nm, solver=solver)
       print(solver, round(r.gamma, 4), round(r.omega, 4), "history:", r.t is not None)

   lam = complex(r.gamma, -r.omega)
   k = KrylovConfig(shift=lam + 0.01)
   r2 = gkx.solve(case, ky_target=ky, Nl=Nl, Nm=Nm, solver="krylov", krylov_cfg=k)
   print("shift", round(r2.gamma, 4), round(r2.omega, 4), r2.eigen_status.route)

Run from the repository root with ``JAX_ENABLE_X64=true``, it prints
``gamma = 0.1014`` for all four solves, ``history: True`` for ``"time"`` and
``"auto"`` and ``history: False`` for ``"krylov"`` (about a minute on a laptop
CPU). ``(4, 8)`` is far from converged for this deck; it only keeps the example
short.

Time stepper and step control
-----------------------------

Leave ``[time] method`` and ``dt`` unset to get the measured defaults: ``rk4``
with CFL control for linear runs, ``auto`` (``lawson-rk4-pi`` or ``rk4-pi``)
for nonlinear runs, and ``imex-ark3`` for nonlinear kinetic electrons at
:math:`\beta \le 3\times10^{-4}`. The run prints the stepper it chose. A ``dt``
in the deck selects ``rk2`` at that fixed step. :ref:`Advanced pins <advanced-steppers>` and
:ref:`where the Lawson steppers pay <lawson-limits>` say when to pin another one.

For explicit steppers the step is bounded by the largest linear frequency.
The analytic bound misses the electromagnetic electron mode of a linked
kinetic-electron box, so at start-up the run also estimates the largest
eigenvalue of parallel streaming plus the field solve with a 30-step Arnoldi
iteration, and takes it when it is larger. The estimate runs only when a
kinetic species is light (thermal speed more than four times that of another
species), or when the end absorber is strong enough to set the step. It keeps
31 state-sized Krylov vectors, which is most of its memory. On a linked
half-``ky`` grid whose chains cover the kept 2/3 block, the vectors hold only
that block, about 0.45 of the state. The vectors stay on the device when they
and eight working states fit in its free memory, otherwise in host memory.
The measured value is written to ``diagnostics.cfl_scales``
(:doc:`examples`, :doc:`parallelization`).

Parallel route
--------------

.. list-table::
   :header-rows: 1
   :widths: 30 35 35

   * - Workload
     - Setting
     - Notes
   * - Many ``k_y`` points or cases
     - ``gkx scan --workers N``, or ``[parallel] strategy = "batch"``,
       ``axis = "ky"``; ``backend = "auto"``, ``"thread"`` or ``"process"``
     - Independent solves, results in serial order. On a CPU use processes.
   * - Many ``k_y`` points, time route only
     - ``strategy = "combined_ky"`` (``gkx scan --batch-ky``)
     - One state, one compiled pass; not for quasilinear scans.
   * - One linear solve
     - serial, or ``strategy = "velocity"``, ``axis = "species"`` with
       ``solver = "time"`` and ``fit_signal = "phi"``
     - One species per device.
   * - One nonlinear run on several devices
     - ``strategy = "shard_map"``, ``axis = "species_hermite"``, or
       ``auto = true``
     - Species x Hermite mesh; explicit ``rk2``, ``rk3``, ``rk4``,
       ``rk4-pi``, ``sspx3``. Active collisions, sources and the other limits of
       :doc:`parallelization` run on whole-state placement.
   * - Several nodes
     - one process per GPU in one ``srun`` or ``mpirun`` step
     - ``gkx`` joins the step itself (:doc:`parallelization`).

``strategy = "state"``, ``strategy = "velocity"`` with any axis other than
``species``, and the backend values of the linear Hermite routes are refused
when the deck is loaded. The message names the replacement:

.. code-block:: text

   ValueError: [parallel] strategy='state', axis='ky' was removed; use axis='species',
   `gkx scan --workers N`, or (nonlinear) strategy='shard_map'

An imposed ``exb_shear`` runs on one device and ``zonal_flow`` refuses
``[parallel]`` sharding.

Collisions
----------

``[time] collision_operator`` selects the model; each ``[[species]]`` sets its
collision frequency ``nu`` (0 is collisionless). The ``[collisions]`` table holds
the hypercollision, hyperdiffusion and Lenard-Bernstein coefficients, not the
model.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - ``collision_operator``
     - Conserves; limits
     - Solver paths
   * - ``landau`` (default)
     - density, momentum, energy (pairwise); any species and ``(Nl, Nm)``
     - every serial path, linear and nonlinear
   * - ``sugama``, ``improved_sugama``
     - the same; ``sugama`` is self-adjoint between unlike species and
       temperatures
     - every serial path, linear and nonlinear
   * - ``lenard_bernstein``
     - density, momentum, energy per species; cheapest, not a Landau operator
     - every serial path, linear and nonlinear
   * - ``coulomb_finite_kperp``
     - density, momentum, energy at :math:`k_\perp = 0`; any species set and
       ``(Nl, Nm)``
     - the fixed-step cached integrator, linear and nonlinear (nonlinear with
       diagnostics off, an explicit method and no flow shear); the other
       paths raise
   * - ``none``
     - no collision term; hypercollisions stay
     - every path

``nu`` follows one convention for every model in the table, and the
literature uses three different ones: fix it before comparing with a published
value (:doc:`operators`). A nonlinear multi-device run with active collisions runs on
whole-state placement.

Velocity resolution and tube length of the differentiable objectives
--------------------------------------------------------------------

``VMEXTransportObjectiveConfig`` and the solver objectives of
``gkx.objectives`` default to ``n_laguerre = 2``, ``n_hermite = 3`` and
``npol = 1`` (one poloidal turn with periodic ends). Its default
``kind="nonlinear_window_heat_flux"`` is an algebraic reduced
linear-to-nonlinear proxy built from linear solver outputs, not a nonlinear
trajectory window (:doc:`nonlinear_autodiff`). These defaults are a
screening resolution, chosen for speed. One turn overestimates the Cyclone
growth rate by 11% at :math:`k_y = 0.3` and 107% at 0.1, and at
``n_hermite = 3`` the default hypercollisions act on no moment. Check an
optimised result at ``(4, 10)`` and ``npol >= 3`` on sheared surfaces
(:doc:`quasilinear`, "Tube length and velocity resolution of the VMEX
objective").

Environment and command line
----------------------------

``import gkx`` turns on a persistent compilation cache and, on two or three
CPUs, switches off XLA's multithreaded Eigen pool; :doc:`quickstart` lists the
environment variables. ``--set section.key=value`` overrides deck entries for
one command (:doc:`inputs`).
