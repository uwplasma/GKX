Resolution, Step and Solver Guidance
====================================

What to set, in what order, and how to check it. Values are starting points
for Cyclone-like cases; the check at the end of each section is the test.
Measurements are in :doc:`numerics`, :doc:`solvers` and :doc:`examples`.

Defaults at a glance
--------------------

What you get when you change nothing, and when to change it.

.. list-table::
   :header-rows: 1
   :widths: 24 28 48

   * - Choice
     - Default
     - Change it when
   * - Time stepper
     - no ``dt`` (deck): nonlinear ``auto``, which is ``lawson-rk4-pi`` where the drift is at least 56% of the linear CFL bound and the step cap is at least 2.6 times the ``rk4-pi`` bound step, ``rk4-pi`` elsewhere (:ref:`where it pays <lawson-limits>`); nonlinear kinetic electrons at :math:`\beta \le 3\times10^{-4}` ``imex-ark3`` (adaptive, falls back to ``rk4-pi`` with a warning if its factor check refuses); linear and bare ``TimeConfig()`` ``rk4`` + CFL. A ``dt`` gives ``rk2`` at that step
     - a published step (``rk3`` at fixed ``dt``); a stepper you want regardless of the rule (:ref:`advanced pins <advanced-steppers>`); the speedups are in the table below
   * - Linear growth rates
     - ``solver`` ``auto``: the time route, the eigensolver only if the fit fails
     - ``krylov`` (banded shift-invert, else ``adaptive``, certified) for small decks and certification; it costs more than the time route from (4, 8) up (below)
   * - ``ky`` layout
     - ``half`` (``1 + Ny//2`` rows)
     - ``full`` only to read a two-sided array from an older run
   * - Velocity space
     - linear (12, 24), nonlinear (4, 8); with kinetic electrons per species: linear ions (12, 32), electrons (6, 48), nonlinear ions (4, 8), electrons (4, 48)
     - a deck or call that names ``Nl``/``Nm``; TEM, KBM: see the sections below
   * - Collisions
     - linearized Landau; hypercollisions on the last Hermite moments
     - ``nu = 0`` collisionless runs keep the hypercollisions
   * - End damping
     - one rate, ``damp_ends_rate``, on every route; unset in the common deck (30 thermal transits per layer)
     - never with the step size; kinetic electrons need the default rule (:ref:`common-deck`, :doc:`numerics`)
   * - Precision
     - ``float32``
     - ``float64`` for eigensolves, conditioning and residual checks
   * - Threads and devices
     - XLA's pool; Eigen pool off below four CPUs; one device; on a Linux host the process owns, ``gkx scan`` runs one pinned worker per L3 domain; ``gkx run --cpu-threads N`` is opt-in (:doc:`performance`)
     - nothing on CPU; GPUs: ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` when shared

Default stepper: measured cost
------------------------------

Deck with no ``dt`` and no ``method``, measured with ``rk4-pi`` (the rule that
selects ``lawson-rk4-pi`` where it pays came later, :ref:`where it pays <lawson-limits>`), against
``rk4`` + CFL, one A4000, float32,
wall time including setup, heat flux over the saturated window (transient
dropped; error is :math:`\sigma/\sqrt{n_\mathrm{eff}}` with the Sokal
correlation time, at least 20 correlation times).

.. list-table::
   :header-rows: 1

   * - Run
     - Default
     - Wall, default / ``rk4`` + CFL
     - :math:`Q` default / ``rk4`` + CFL
   * - Cyclone, adiabatic, 64x64, (4, 8), t = 1000
     - ``rk4-pi``
     - 103 s / 135 s (1.3x)
     - 8.51 +- 0.14 / 8.87 +- 0.15
   * - QHS, adiabatic, 48x48, (4, 8), t = 600
     - ``rk4-pi``
     - 111 s / 107 s (none)
     - 9.82 +- 0.10 / 9.91 +- 0.09
   * - Cyclone, kinetic electrons, :math:`\beta` 1e-4, 32x32, (4, 16), t = 400
     - ``imex-ark3``
     - 450 s / 1434 s (3.2x)
     - 1129 +- 14 / 1068 +- 18 (``rk4-pi`` 1162 +- 11 in 1123 s)
   * - Kinetic electrons, :math:`\beta` 1e-3, t = 60
     - ``rk4-pi``; ``imex-ark3`` measured 188 s against 129 s (0.7x)
     - (imex) 188 s / 129 s
     - (imex) 905 +- 50 / 919 +- 72
   * - Kinetic electrons, :math:`\beta` 0.015, t = 60
     - ``rk4-pi``
     - 182 s / 310 s (1.7x)
     - 18900 +- 800 / 19500 +- 1000

Setup (compile and factor build, 30 to 130 s) is a fixed part of each wall time,
so longer runs gain more. The eigensolver (``solver = "krylov"``) is the
certified route but costs more than the time route at every production size
measured, Cyclone ``ky`` 0.3: (4, 8) and (12, 24) on one A4000, 23 s against
10 s and 44 s against 10 s; example 01 at (16, 48) on one A100, 28-37 s against
3.3 s, on a laptop CPU 137-160 s against 28-40 s, same eigenvalue within 0.08%.
So the time route (``solver = "auto"``, the default) is the choice for runs and
scans; take the eigensolver for small decks (examples 02 and 15 at (2, 4)), to
certify a rate, or for a mode the time route cannot isolate. With kinetic
electrons the time route without a ``dt`` does not yet integrate (non-finite),
so use the eigensolver or give a ``dt``.

Choose the time stepper
-----------------------

GKX advances :math:`\partial_t g = L g + N(g)`. Write :math:`L = S + R`, where
:math:`S` holds the stiff terms (parallel streaming with its dissipation, and
the field response) and :math:`R` the drifts, mirror, drive and collisions.
:math:`N` is the :math:`E\times B` bracket.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Scheme
     - Use it for
     - Limit
   * - ``rk4`` + CFL (linear default without ``dt``)
     - any deck; the controller sets the step from the stiffest explicit term
     - step follows electron streaming when electrons are kinetic
   * - ``auto`` (nonlinear default without ``dt``)
     - ``lawson-rk4-pi`` or ``rk4-pi`` from the drift share of the linear CFL bound and the step cap, chosen at the start of the run
     - the choice is printed; pin a stepper to override it
   * - ``rk4-pi``
     - RK4 with an embedded error estimate and an I controller
     - 1 to 2x fewer steps than ``rk4`` + CFL at the same flux
   * - ``lawson-rk3``, ``lawson-rk4``, ``lawson-rk4-pi``
     - the curvature and grad-B drift advanced exactly (:ref:`lawson-steppers`): tokamak decks and large ``Nl * Nm``, where the drift sets the CFL step
     - 1.5 to 2.5 times fewer steps than ``rk4-pi`` and 0.5 to 0.9 of its wall time on Cyclone, Miller, EM and (8, 16); no gain, or a loss, on HSX, W7-X QI or with kinetic electrons
   * - ``imex-ark3`` (adaptive, nonlinear kinetic electrons at low beta)
     - chunk-level adaptive step, no electron-streaming limit
     - refuses decks whose factor check fails (some stellarators); no gain at :math:`\beta \gtrsim 10^{-3}`
   * - ``rk2``/``rk3`` at fixed ``dt``
     - reproducing a published step, parity runs
     - warns when ``dt`` exceeds the CFL estimate
   * - ``imex``, ``imex2``
     - linear runs with stiff collisions or hypercollisions
     - diagonal damping only; streaming stays explicit
   * - ``implicit`` (linear)
     - collisional, stellarator, mirror and ion-scale tokamak decks far past the explicit step. With the ``auto`` preconditioner (``pr3-cm`` at large steps), on an A100 at production size and the same end time, it is 3.4x faster than ``rk4`` on the collisional deck (dt 1.0), 7.6x on the stellarator deck (dt 0.5), 2.1x on the mirror (dt 1.0), 1.5x on Cyclone (dt 0.8) and 1.35x with kinetic electrons (dt 0.1). These large-step speed-ups carry the backward-Euler error left after the map (-5.6% in omega for the stellarator at dt 0.5, +4.4% in gamma for kinetic electrons at dt 0.1); within 1% in both gamma and omega the speed-ups are 3.4x (collisional, dt 1.0), 4.1x (stellarator, dt 0.1, omega -1.0%), 1.6x (mirror, dt 0.2) and 1.4x (Cyclone, dt 0.5), while kinetic electrons need dt 0.025, where implicit is 0.78x of ``rk4``
     - it loses on the TEM benchmark (0.94x of ``rk4`` at dt 0.01) and on the electromagnetic KBM production deck (``pr3-cm`` converges at dt 0.05-0.2 but takes about twice the time of ``rk4``); CPU wall times were not measured for this version. Earlier, with the diagonal or line preconditioner at the probed step, ``implicit`` took 2--5 times the wall time of ``rk4`` at the CFL step (A100 and CPU). Backward Euler; the reported rate is the inverted map, exact per eigenmode (within 0.012% of rk4 on Cyclone to 40x the explicit step; 0.13% / 0.28% / 0.69% in gamma on kinetic electrons at 20x / 40x / 100x, against an rk4 fit over 6 <= t <= 12 that is itself 2.6% from the eigenvalue because the trace is not yet one eigenmode there; over 12 <= t <= 24 the gap is about 0.01%). Without ``dt`` it doubles the CFL step while three steps converge in at most 100 GMRES iterations, then halves it while the mapped rate, fitted over the second half of ``t_max``, moves by more than 0.15% between ``dt`` and ``dt / 2`` (twice that change estimates its first-order error; the bound is ``IMPLICIT_RATE_TOL`` = 0.3%), so a better preconditioner does not buy a less accurate default step. On an A100 under ``auto`` the probed steps are 64x the CFL step on Cyclone production and on the mirror, 16x on the TEM benchmark, 8x with kinetic electrons at production size and 2x on the stellarator; with one compilation per rate trial, those runs took 3-17 times as long as ``rk4`` without ``dt``. The rate trials now reuse one compiled loop. An explicit ``dt`` is always kept. If GMRES fails at that step, an explicitly requested time solve stops. With ``solver = "auto"``, the run falls back to Krylov
   * - ``imex-ars3``
     - nonlinear kinetic electrons at 32x32 and up
     - fixed ``dt``, chosen by hand; factor memory and build time; linear runs too, opt-in: 1.2-1.7x faster than ``rk4``/``sspx3`` on a GPU for kinetic electrons up to ``Nm`` = 16 and KBM decks at a hand-set ``dt``, slower elsewhere (:ref:`measured <linear-streaming-implicit>`)
   * - ``solver = "krylov"``/``"adaptive"``
     - linear growth rates: no time step at all
     - one mode per solve

.. _advanced-steppers:

The defaults need none of the options below; each pins a choice.
``method = "rk4-pi"`` or ``"lawson-rk4-pi"`` fixes the stepper whatever the rule
chooses (the Lawson methods also accept ``cfl_fac``, and ``lawson-rk3`` and
``lawson-rk4`` exist for comparison with ``rk3`` and ``rk4``); a ``dt`` with
``fixed_dt = true`` fixes the step, which a restart that must reproduce an
uninterrupted run needs (``examples/12_restart_and_analysis``); ``imex-ars3``
takes a fixed ``dt`` chosen by hand; the sharded routes take ``rk4-pi``.
``examples/13_advanced_time_stepping`` runs the pins side by side and
``examples/05_kinetic_electrons`` compares the implicit and explicit steppers
with kinetic electrons.

The adaptive ``imex-ark3`` step keeps the embedded
ARK3(2) error of each step below ``rtol`` = 1e-3 of the state norm. Against
``rk4-pi`` (Cyclone, kinetic electrons, :math:`m_e/m_i` = 1/1836, 32x32x16,
(4, 16), t = 120, A4000, heat-flux window mean over t = 30-120 with the Sokal
standard error of each run, three random seeds):

.. list-table::
   :header-rows: 1

   * - ``rtol``
     - Steps
     - Wall
     - :math:`Q_i` against ``rk4-pi``
     - :math:`Q_e` against ``rk4-pi``
   * - ``rk4-pi``
     - 37200
     - 334-342 s
     - 503, 507, 506
     - 709, 724, 749
   * - 1e-2 (before)
     - 960-1090
     - 165-201 s
     - +34, +32, +30 (+6%)
     - +47, +39, +17 (+5%)
   * - 1e-3
     - 2020-2140
     - 204-222 s
     - +3, -3, +10 (+0.7%)
     - +12, +8, -33 (-0.6%)
   * - 1e-4 (one seed)
     - 4830
     - 349 s
     - -20 (-4%)
     - +11 (+2%)

Each window mean carries a standard error of 5-25, so one seed does not resolve
the 1e-2 offset; all three seeds have it, and the 1e-3 offsets scatter about zero.
Wall times include the 100-200 s of setup. The first turbulent burst is a
trajectory comparison, which only holds until the peak: ``rk4`` runs at
CFL 0.9, 0.45 and 0.225 (16x16x16, 1/100) agree to 0.1% through the onset and
peak, then differ by 10-30% by t = 26-30 (chaotic divergence), so errors of 40%
after the peak are not a property of the step. Up to the peak, against ``rk4`` CFL 0.45
(window 12-22) or ``rk4-pi`` (32x32x16, window 10-20), the error of
:math:`Q(t)` is:

.. list-table::
   :header-rows: 1

   * - Case
     - 1e-2
     - 1e-3
     - 1e-4
     - 3e-5
   * - 16x16x16, 1/100: error, steps to t = 30
     - 6.7%, 384
     - 4.7%, 544
     - 3.9%, 1088
     - 0.2%, 1760
   * - 16x16x16, 1/1836: error, steps to t = 25
     - 4.2%, 256
     - 8.4%, 288
     - 0.4%, 608
     - n/a
   * - 16x16x16, 1/3670: error, steps to t = 25
     - 3.0%, 288
     - 4.0%, 320
     - 1.0%, 672
     - n/a
   * - 32x32x16, 1/1836: error, steps to t = 22
     - 5.2%, 224
     - 5.2%, 256
     - 2.6%, 416
     - 0.4%, 704

The onset time (:math:`Q` = 1e2 to 2e4) is within 0.05 of the reference
(t = 12-20) at every tolerance, and a QA stellarator (16x16x32, t = 60) agrees
over its first burst to 0.3% at 1e-2 and 0.1% at 1e-4. The peak error plateaus
for 1e-2 to 1e-3 and drops only at 1e-4 and below, where the saturated phase
takes 5x the steps of 1e-2, so 1e-3 is the default: it is the loosest
tolerance whose seed-mean saturated flux agrees with ``rk4-pi``. The bracket
constant (``dt`` bound ``17 / w_nl``) does not change the first-burst error: 2.5,
4 and 8.5 at 1e-2 give 5.3%, 5.2% and 5.2% (320, 256, 224 steps; 224 at 17), and
8.5 and 34 at 1e-4 repeat the result of 17 (2.6%, 416 steps). A bound of 4 costs
2.6x the steps in the saturated phase (one seed) for about the flux offset of
1e-3, so it stays 17. The error is not float32: the same 16x16x16, 1/100 runs in
``float64`` give 14.7% against 14.5% at 1e-2 (window 12-23). With a fixed step
``imex-ars3`` at 0.05 is 0.2% off at t = 20 and at 0.02 it is within 0.1% to
t = 21 (0.6% at 22), while 0.1 and 0.15 go non-finite at the burst, so a fixed
step needs the margin the adaptive controller gives.

IMEX helps because with kinetic electrons the explicit step is set by
electron streaming, :math:`\Delta t \lesssim 1/(v_{te}k_{z,\max})`, about
:math:`\sqrt{m_i/m_e}\approx 60` times shorter than the ion scale. In
``imex-ars3`` the operator :math:`S` is inverted exactly per twist-shift chain
(block Thomas plus a Woodbury correction for the fields), so
:math:`\Delta t` is set by :math:`R` and :math:`N`. On Cyclone with kinetic
electrons at 64x64x24 this gave 10x shorter time to solution than RK3 at the
same heat flux. At a 16x16 tutorial grid or a small QA deck it does not pay:
the factor build dominates.

The IMEX ``dt`` is not found by a controller. 0.05 is
stable at 32x32x16 and non-finite at 64x64x24, where 0.035 and 0.025 work.
Rerun at half the step and compare the heat flux. Set
``XLA_PYTHON_CLIENT_PREALLOCATE=false`` on a GPU.

In the IMEX step, explicit ARK3 is stable to
:math:`\rho(C)\,\mathrm{d}t \approx 2.5`, with :math:`\rho(C)` the spectral
radius of the Landau matrix: :math:`\nu_e` times 2.9, 8.7, 16 and 24 at
:math:`(N_l, N_m)` = (2, 4), (4, 8), (4, 16) and (8, 16). With
``collision_scheme = "implicit"`` (the default) GKX measures :math:`\rho(C)` at
startup and, only if :math:`\rho(C)\,\mathrm{d}t > 2`, takes collisions out of
the RHS and advances them by a backward-Euler sub-step after each step (dense
per point, field-particle part by a Woodbury correction, density, momentum and
energy conserved to rounding). Otherwise nothing changes: the run is the
explicit one. At ``dt`` 0.05 the switch is :math:`\nu_e \approx 4.6` at (4, 8),
:math:`\nu_i \approx 0.08` for :math:`m_e/m_i = 2.7\times10^{-4}`. Below it
the sub-step costs 10% per step on small grids and buys nothing; above it
explicit goes non-finite at fixed ``dt``, and an adaptive run is held to
:math:`\mathrm{d}t \lesssim 2.5/\rho(C)`. The sub-step is first order (Lie): its
splitting error is outside the embedded estimate, so with ``fixed_dt = false``
:math:`\mathrm{d}t` is also capped at :math:`5/\rho(C)`. Measured on
8x10x16 flux tubes, :math:`\beta` 1e-4 unless stated, (4, 8), ARK3, 15 time
units; error is the heat flux at the end against adaptive ``rk4`` (CFL 0.3), the
electrostatic row against explicit at ``dt`` 0.0125:

.. list-table::
   :header-rows: 1
   :widths: 30 8 8 8 14 14 18

   * - Deck
     - :math:`\nu_e`
     - ``dt``
     - :math:`\rho(C)\mathrm{d}t`
     - :math:`Q` error, explicit
     - :math:`Q` error, implicit
     - wall, explicit / implicit
   * - Cyclone, linked
     - 0.6
     - 0.2
     - 1.0
     - 0.0%
     - 0.2%
     - 41 / 46 s
   * - Cyclone, linked
     - 3
     - 0.05
     - 1.3
     - 0.0%
     - 0.7%
     - 74 / 75 s
   * - Cyclone, linked
     - 3
     - 0.2
     - 5.3
     - non-finite
     - 1.7%
     - -- / 45 s
   * - Cyclone, linked
     - 12
     - 0.05
     - 5.3
     - non-finite
     - 2.4%
     - -- / 76 s
   * - Cyclone, linked
     - 12
     - 0.2
     - 21
     - non-finite
     - 4.9%
     - -- / 56 s
   * - Cyclone, :math:`\beta` 1e-2
     - 12
     - 0.05, 0.2
     - 5.3, 21
     - non-finite
     - 2.1%, 5.1%
     - -- / 65, 38 s
   * - Cyclone, electrostatic
     - 12
     - 0.05, 0.2
     - 5.3, 21
     - non-finite
     - 1.7%, 2.9%
     - -- / 68, 47 s
   * - Cyclone, periodic
     - 12
     - 0.05, 0.2
     - 5.3, 21
     - non-finite
     - 0.1%, 0.4%
     - -- / 70, 55 s
   * - QA stellarator
     - 12
     - 0.05, 0.2
     - 5.3, 21
     - non-finite
     - 3.2%, 8.7%
     - -- / 88, 62 s
   * - W7-X
     - 0.6
     - 0.2
     - 1.0
     - 1.3%
     - 3.0%
     - 60 / 67 s
   * - W7-X
     - 12
     - 0.0125, 0.025
     - 1.3, 2.7
     - 0.1%, --
     - 2.7%, 5.7%
     - 257 / 276, 144 s
   * - W7-X
     - 12
     - 0.05, 0.2
     - 5.3, 21
     - non-finite
     - 10%, 26%
     - -- / 97, 61 s

The growth rate of the Cyclone decks is within 0.35% at every row. The error
grows with :math:`\rho(C)\,\mathrm{d}t`, as :math:`\sqrt{\mathrm{d}t}` on the
growing Cyclone, QA and periodic modes and about linearly on the transient W7-X
flux, so a flux that matters at a few percent at high :math:`\nu_e` wants
``dt`` near the explicit bound or ``collision_scheme = "explicit"``. Adaptive
nonlinear Cyclone, :math:`\beta` 1e-4, 16x16x16, (4, 8), t = 24 on two cores:
:math:`\nu_e` = 0.6 explicit 411 s and implicit 366 s, first-burst flux within
0.3% (the default is the explicit run); :math:`\nu_e` = 12 explicit 979 s at
``dt`` 0.025, default (implicit, ``dt`` 0.05 at the cap) 490 s and 2.2% in the
first burst. Adiabatic-electron decks are not affected: the chain IMEX factor
check refuses them with or without the sub-step.

Resolution
----------

- Velocity space. Linear runs default to :math:`(N_l, N_m) = (12, 24)`,
  nonlinear runs to (4, 8). Vary :math:`N_m` first. Kinetic electrons and TEM
  need more: TEM growth rates still change at (16, 48). On
  ``benchmarks/cases/tem_collisional.toml`` at :math:`\nu = 0` (rk4, float64,
  :math:`N_l = 6`, ``nperiod = 2``) :math:`\gamma` is 0.311, 0.335, 0.345, 0.353,
  0.357 for :math:`N_m` = 24, 48, 64, 96, 128, with the extrapolation near 0.36;
  :math:`N_l` 6 to 8 and :math:`N_z` per turn 24 to 48 move it by less than 1%,
  and ``nperiod`` 2 to 5 by 2%, so the deck's (4, 16) value 0.280 is a speed
  choice and not a converged rate.
- Per species. A kinetic-electron deck that names no resolution gives the
  ions and the electrons their own counts; see `Velocity space per species`_.
  A resolution named in ``[run]`` or on the call applies to both species as
  given. Electrons need about 48 Hermite moments: with ``lenard_bernstein``
  collisions the collisional TEM rate is 0.190 at (4, 8) and 0.245 at (4, 16),
  and the converged ``landau`` rate is 0.2646. Leave
  ``Nl`` and ``Nm`` unset, or give the electrons their own ``[[species]]
  Nl``/``Nm``.
- Perpendicular. Nonlinear production runs use 64-96 points in
  :math:`x` and :math:`y`; ``gkx estimate wout.nc`` prints the grid the geometry
  asks for, with the reason.
- Parallel. Analytic geometry: ``ntheta`` = 24-64 per :math:`2\pi` segment, and
  ``nperiod >= 2`` for any linear run with linked boundaries. VMEC: ``ntheta``
  is the total along the line, so use at least ``max(48, 16 nfp / abs(iota))`` points
  per poloidal turn: ``ntheta >= npol max(48, 16 nfp / abs(iota))``.
- Field-line length. Three turns is a reasonable default for low-shear
  stellarators. Use ``npol >= 3`` for VMEC and ``nperiod >= 2`` for
  analytic geometry. Shorter lines give a wrong growth rate at every end-damping
  rate (errors of 30-80% in the common-deck study), and a stellarator rate still
  moves at ``npol = 4``: repeat at a longer line and compare. GKX warns when a
  case is validated with a shorter line.
- Check. The heat flux or growth rate changes less than your tolerance
  when :math:`N_m` doubles.

Velocity space per species
--------------------------

Ions and electrons converge at different moment counts, and one count for both
pays the larger for each. ``[[species]] Nl`` and ``Nm`` (:ref:`inputs
<per-species-moments>`) give each species its own, and the right-hand side runs
each at that size, so the cost is the sum over species of
:math:`N_l N_m` rather than :math:`N_s \max N_l \max N_m`.

What each species needs (Cyclone s-alpha, :math:`m_e/m_i = 2.7\times10^{-4}`,
:math:`\beta = 10^{-4}`, :math:`N_z = 32`, certified Krylov eigenvalue at
:math:`k_y\rho_i = 0.3`; the other species held at (12, 48); reference uniform
(12, 64), :math:`\gamma = 0.1394`):

.. list-table::
   :header-rows: 1
   :widths: 30 14 14 14 14 14

   * - Electron :math:`N_l` (:math:`N_m = 48`)
     - 1
     - 2
     - 4
     - 6
     - 12
   * - :math:`\gamma` against reference
     - -26%
     - -13%
     - -1.1%
     - +0.2%
     - +0.3%
   * - Electron :math:`N_m` (:math:`N_l = 4`)
     - 16
     - 24
     - 32
     - 48
     -
   * - :math:`\gamma` against reference
     - +5.1%
     - +4.6%
     - +1.9%
     - -1.1%
     -
   * - Ion :math:`N_m` (:math:`N_l = 12`)
     - 8
     - 12
     - 16
     - 24
     - 32
   * - :math:`\gamma` against reference
     - +11%
     - -3.4%
     - -4.7%
     - +1.8%
     - +1.7%
   * - Ion :math:`N_l` (:math:`N_m = 48`)
     - 4
     - 6
     - 8
     - 10
     - 12
   * - :math:`\gamma` against reference
     - -22%
     - +7%
     - -2%
     - -5%
     - +0.3%

Trapped-electron physics needs a few Laguerre moments and many Hermite ones;
the ions need Laguerre moments for the finite Larmor radius and fewer Hermite
ones. This branch keeps a scatter of a few percent for ion :math:`N_l` between
6 and 10 even at (12, 48): ITG and trapped-electron branches sit close at
:math:`k_y\rho_i = 0.3`, so judge a choice by the table below, not by one
entry.

Fallback and check. Ions (12, 32), electrons (6, 48) against the uniform
(12, 64) reference (uniform (12, 48) is within 0.3% on the ITG point):

.. list-table::
   :header-rows: 1

   * - Deck
     - Reference :math:`\gamma`
     - Per species
     - Difference
   * - Cyclone ITG, :math:`k_y\rho_i = 0.3`
     - 0.13940
     - 0.14161
     - +1.6%
   * - Cyclone ITG, :math:`k_y\rho_i = 0.2`
     - 0.0807 (12, 48)
     - 0.0798
     - -1.1%
   * - TEM, :math:`a/L_{n}` 2, :math:`a/L_{Te}` 4, :math:`k_y\rho_i = 0.4`
     - 0.4492 (12, 48)
     - 0.4495
     - +0.1%
   * - ETG-range, :math:`k_y\rho_i = 30`
     - 19.381
     - 19.514
     - +0.7%
   * - Landreman-Paul QA stellarator, :math:`k_y\rho_i = 0.3`
     - 0.22193
     - 0.22217
     - +0.1%

The reference moves by 5% between (8, 32) and (12, 48) on the TEM deck, so use
no smaller counts there. The cost is :math:`12\cdot32 + 6\cdot48 = 672`
moments per grid point against 1152 for uniform (12, 48) and 1536 for
(12, 64). Smaller counts (ions (8, 24), electrons (4, 32)) are within 1% on the
ITG and stellarator decks and 12% low on the TEM deck.

Nonlinear: ions (4, 8) and electrons (4, 48) are the fallback. The ions keep the
count of the ion-only fallback; the electrons keep the Hermite count of the
linear fallback. Three scans support it, each against ions (8, 32) and
electrons (6, 48). A Cyclone tokamak does not resolve the electron Hermite
count between 8 and 24; a stellarator and a finite-:math:`\beta` tokamak
do, and need 48. The first scan is Cyclone with kinetic electrons,
:math:`m_e/m_i = 1/1836`, electrostatic, 32x32x16, the default ``imex-ark3``,
:math:`Q_i` and :math:`Q_e` averaged over t = 30-120 (the flux is stationary
from t = 30), with one or two random seeds as the Seeds column says. Each
entry is the mean over the seeds with the Sokal standard error of each run
(the larger of that and the seed spread when there are two seeds); the
difference is against the reference, and its error includes the reference's.
Two seeds of (4, 16) / (4, 16) differ by 3.7% in :math:`Q_i` and 0.4% in
:math:`Q_e`, which is the resolution of the scan.

.. list-table::
   :header-rows: 1
   :widths: 24 10 8 12 14 12 14

   * - Ions / electrons, :math:`(N_l, N_m)`
     - Moments per point
     - Seeds
     - :math:`Q_i`
     - Against reference
     - :math:`Q_e`
     - Against reference
   * - (8, 32) / (6, 48)
     - 544
     - 1
     - 695 +- 14
     - +0.0 +- 2.9%
     - 1258 +- 20
     - +0.0 +- 2.2%
   * - (4, 16) / (4, 16)
     - 128
     - 2
     - 716 +- 13
     - +3.1 +- 2.7%
     - 1268 +- 15
     - +0.9 +- 2.0%
   * - (4, 8) / (4, 16)
     - 96
     - 2
     - 715 +- 12
     - +3.0 +- 2.7%
     - 1277 +- 14
     - +1.5 +- 1.9%
   * - (4, 8) / (4, 8)
     - 64
     - 2
     - 730 +- 17
     - +5.1 +- 3.2%
     - 1284 +- 24
     - +2.1 +- 2.5%
   * - (4, 8) / (2, 8)
     - 48
     - 1
     - 707 +- 13
     - +1.8 +- 2.8%
     - 1267 +- 16
     - +0.8 +- 2.0%
   * - (4, 16) / (2, 16)
     - 96
     - 1
     - 723 +- 14
     - +4.1 +- 2.9%
     - 1298 +- 14
     - +3.2 +- 1.9%
   * - (4, 16) / (6, 16)
     - 160
     - 1
     - 677 +- 10
     - -2.5 +- 2.5%
     - 1271 +- 12
     - +1.1 +- 1.9%
   * - (4, 16) / (4, 8)
     - 96
     - 2
     - 696 +- 36
     - +0.2 +- 5.5%
     - 1245 +- 13
     - -1.0 +- 1.9%
   * - (4, 16) / (2, 8)
     - 80
     - 2
     - 706 +- 15
     - +1.6 +- 3.0%
     - 1252 +- 13
     - -0.5 +- 1.9%
   * - (4, 16) / (4, 24)
     - 160
     - 1
     - 684 +- 26
     - -1.5 +- 4.3%
     - 1294 +- 17
     - +2.9 +- 2.1%
   * - (4, 16) / (6, 24)
     - 208
     - 1
     - 668 +- 34
     - -3.9 +- 5.4%
     - 1257 +- 25
     - -0.1 +- 2.5%
   * - (4, 16) / (2, 24)
     - 112
     - 1
     - 716 +- 16
     - +3.1 +- 3.1%
     - 1284 +- 16
     - +2.1 +- 2.0%
   * - (4, 16) / (6, 8)
     - 112
     - 1
     - 726 +- 9
     - +4.6 +- 2.5%
     - 1264 +- 16
     - +0.5 +- 2.0%
   * - (6, 16) / (4, 16)
     - 160
     - 1
     - 724 +- 15
     - +4.2 +- 3.0%
     - 1295 +- 19
     - +3.0 +- 2.2%
   * - (6, 8) / (4, 16)
     - 112
     - 1
     - 720 +- 18
     - +3.7 +- 3.3%
     - 1282 +- 15
     - +2.0 +- 2.0%

Every pair is within 5.1% (:math:`Q_i`) and 3.2% (:math:`Q_e`) of the reference,
and neither the electron :math:`N_l` (2 to 6), the electron :math:`N_m` (8 to
24) nor the ion :math:`N_l` and :math:`N_m` shows a trend larger than that
scatter. Ions (4, 8) with electrons (4, 16), 96 moments per point, agree with
the reference to 3.0% and 1.5%, as uniform (4, 16) does (3.1% and 0.9%).
Uniform (4, 8) has the largest offset in :math:`Q_i` (+5.1%). Ions (4, 8) with
electrons (2, 8), 48 moments per point, are also inside the scatter; the
linear electron growth rates need more than two Laguerre moments and sixteen
Hermite ones (above).

The electromagnetic deck of ``examples/05_kinetic_electrons`` (:math:`\beta`
1e-4 with :math:`A_\parallel`, :math:`m_e/m_i = 2.7\times10^{-4}`, 32x32x16,
same window) against uniform (4, 16):

.. list-table::
   :header-rows: 1
   :widths: 24 10 8 12 14 12 14

   * - Ions / electrons, :math:`(N_l, N_m)`
     - Moments per point
     - Seeds
     - :math:`Q_i`
     - Against uniform (4, 16)
     - :math:`Q_e`
     - Against uniform (4, 16)
   * - (4, 16) / (4, 16)
     - 128
     - 2
     - 467 +- 10
     - +0.0 +- 2.9%
     - 669 +- 13
     - +0.0 +- 2.8%
   * - (4, 8) / (4, 16)
     - 96
     - 2
     - 465 +- 15
     - -0.6 +- 3.7%
     - 657 +- 32
     - -1.7 +- 5.2%
   * - (4, 8) / (4, 8)
     - 64
     - 1
     - 505 +- 12
     - +8.0 +- 3.4%
     - 699 +- 19
     - +4.5 +- 3.4%

Ions (4, 8) with electrons (4, 16) are within 1.7% of the uniform (4, 16) in
both fluxes, inside the error of 3-5%; uniform (4, 8) is +8.0% and +4.5% in
one seed. At :math:`\beta = 10^{-4}` the field-line tilt by :math:`A_\parallel`
is negligible, and so is the electron Hermite count between 8 and 24. On the
tutorial deck (16x16x16, default damping, t = 250-600, two seeds) electrons
(4, 48) give :math:`Q_i` = 21.8 +- 1.7 and :math:`Q_e` = 3.55 +- 0.33 against
18.5 +- 1.5 and 2.93 +- 0.27 for (4, 16): +18 +- 12% and +21 +- 15%, within two
standard errors. The two decks that follow show where the count matters.

Stellarator. The Landreman-Paul quasi-axisymmetric deck of
``examples/05_kinetic_electrons`` (VMEC flux tube at s = 0.64, 16x16x32,
:math:`\beta = 10^{-4}`, :math:`a/L_T = 4.5` for both species, the default
``imex-ark3`` and end damping, the deck's short field line ``npol`` = 1 for every
count) over t = 60-300, three seeds. The flux of this small box does not stay
stationary: at the deck's own :math:`a/L_T = 3` it decays after t = 600, and at
4.5 one of two seeds falls to a low-transport state near t = 500. The comparison
therefore uses the first saturated window. The electron Hermite count sets the flux: 16
gives 30% less, 32 gives 12% less, and 48 agrees with the reference. The ion
:math:`N_l` and :math:`N_m` and the electron :math:`N_l` change nothing beyond
the error.

.. list-table::
   :header-rows: 1
   :widths: 24 10 8 12 14 12 14

   * - Ions / electrons, :math:`(N_l, N_m)`
     - Moments per point
     - Seeds
     - :math:`Q_i`
     - Against reference
     - :math:`Q_e`
     - Against reference
   * - (8, 32) / (6, 48)
     - 544
     - 3
     - 296.4 +- 13.5
     - reference
     - 194.1 +- 10.3
     - reference
   * - (6, 16) / (6, 32)
     - 288
     - 3
     - 290.4 +- 9.7
     - -2.0 +- 5.5%
     - 191.5 +- 7.9
     - -1.3 +- 6.6%
   * - (4, 8) / (4, 48)
     - 224
     - 3
     - 306.1 +- 12.1
     - +3.2 +- 6.2%
     - 199.4 +- 8.4
     - +2.7 +- 7.0%
   * - (4, 8) / (4, 32)
     - 160
     - 3
     - 262.1 +- 16.2
     - -11.6 +- 6.8%
     - 166.5 +- 11.0
     - -14.2 +- 7.3%
   * - (4, 16) / (4, 16)
     - 128
     - 3
     - 215.7 +- 22.1
     - -27.3 +- 8.2%
     - 138.1 +- 13.8
     - -28.8 +- 8.0%
   * - (4, 8) / (6, 16)
     - 128
     - 3
     - 218.4 +- 16.9
     - -26.3 +- 6.6%
     - 139.0 +- 12.4
     - -28.4 +- 7.4%
   * - (6, 8) / (4, 16)
     - 112
     - 3
     - 201.4 +- 11.8
     - -32.1 +- 5.0%
     - 128.7 +- 7.5
     - -33.7 +- 5.3%
   * - (4, 8) / (4, 16)
     - 96
     - 3
     - 206.3 +- 17.0
     - -30.4 +- 6.6%
     - 132.7 +- 10.9
     - -31.6 +- 6.7%

Finite beta. The Cyclone deck at :math:`\beta = 10^{-2}` with
:math:`A_\parallel` (16x16x16, t = 250-600, two seeds). The electron heat flux
needs the Hermite moments more than anywhere above: 16 gives 75% less, 32
gives 44% less (47% with electron :math:`N_l` 6 and ion :math:`N_m` 16), and 48
agrees with the reference within its error.

.. list-table::
   :header-rows: 1
   :widths: 24 10 8 12 14 12 14

   * - Ions / electrons, :math:`(N_l, N_m)`
     - Moments per point
     - Seeds
     - :math:`Q_i`
     - Against reference
     - :math:`Q_e`
     - Against reference
   * - (8, 32) / (6, 48)
     - 544
     - 2
     - 18.8 +- 2.4
     - reference
     - 12.5 +- 3.5
     - reference
   * - (6, 16) / (6, 32)
     - 288
     - 2
     - 15.6 +- 2.3
     - -17.3 +- 16.2%
     - 6.7 +- 1.1
     - -46.9 +- 17.1%
   * - (4, 8) / (4, 48)
     - 224
     - 2
     - 16.9 +- 1.2
     - -10.4 +- 13.2%
     - 11.3 +- 2.6
     - -9.6 +- 32.6%
   * - (4, 8) / (4, 32)
     - 160
     - 2
     - 19.7 +- 0.8
     - +4.4 +- 14.0%
     - 7.0 +- 0.8
     - -43.8 +- 17.0%
   * - (4, 16) / (4, 16)
     - 128
     - 2
     - 11.3 +- 1.0
     - -39.8 +- 9.4%
     - 2.8 +- 0.2
     - -77.8 +- 6.4%
   * - (4, 8) / (4, 16)
     - 96
     - 2
     - 12.5 +- 1.7
     - -33.5 +- 12.4%
     - 3.1 +- 0.2
     - -75.4 +- 7.1%

Electrons (4, 48) are the smallest count tested that matches the reference in
all three decks, and the ions (4, 8) are indifferent in all of them. The scans
do not cover a larger :math:`k_y` range, a collisional deck, a TEM-dominated or
KBM deck or a longer field line, where the electron :math:`N_m` named in the
deck should be checked as for any resolution.

Cost of per-species counts. One A4000, float32, 64x64x24, explicit ``rk3`` at
a fixed step (time per step from a long and a short run), peak device memory:

.. list-table::
   :header-rows: 1

   * - Counts
     - ms per step
     - Peak memory
   * - uniform (4, 16)
     - 34.9
     - 0.89 GB
   * - ions (4, 8), electrons (4, 16)
     - 31.3 (1.12x)
     - 0.67 GB
   * - uniform (8, 32)
     - 161.3
     - 3.29 GB
   * - ions (8, 24), electrons (4, 32)
     - 110.3 (1.46x)
     - 2.32 GB
   * - ions (8, 16), electrons (4, 32)
     - 84.4 (1.91x)
     - 2.26 GB

One right-hand side at (12, 48): 147.6 ms and 5.5 GB uniform, 86.5 ms and
3.1 GB with ions (12, 32) and electrons (6, 48). Small states are launch-bound
(two groups launch twice the kernels), so the gain grows with the state. The
state arrays keep the ``[run]`` extents, which sets the floor on memory. At
64x64x24 and (4, 16) that floor is 52 MB (two species, complex64) of the 0.67 GB
peak: the peak is the right-hand-side temporaries, which the groups already
shrink, and storing each species at its own counts would save 13 MB more, so
the state stays dense.

Cost of the fallback. Ions (4, 8) with electrons (4, 48) carry 224 moments
per grid point, against 96 for electrons (4, 16) and 544 for the reference, and
take a smaller step because the resolved electron physics stiffens the
remainder (mean ``dt`` 0.24 against 0.31 on the stellarator, 0.078 against 0.142
at :math:`\beta = 10^{-2}`). Wall time of one run after the first seed, when the
implicit factor is already compiled, on one A4000 shared with other jobs
(repetitions vary by 2 to 3 times, so read the ratios to within that): the
stellarator over t = 320 takes 216 s with electrons (4, 16), 617 s with the
fallback and 712 s with the reference; the finite-beta tokamak over t = 600
takes 276, 1608 and 2814 s. The fallback costs 3 and 6 times the cheaper
counts and 0.9 and 0.6 times the reference, for fluxes that agree with it. The
first run of a deck also builds the implicit factor, whose electron blocks grow
with :math:`N_m^2`: 1296 s against 350 s on the stellarator and 3867 s against
425 s at finite beta, on a host with a load average near 40.

Implicit (IMEX) factor. ``imex-ars3``/``imex-ark3`` build the block-Thomas
factor, its field coupling and the collision sub-step per species group, at the
counts each species keeps (zero rows above them stay the identity), so memory and
solve time follow the counts. One A4000, float32, state at the ``[run]`` counts,
electrons (4, 32), factor build plus one solve and one collision sub-step:

.. list-table::
   :header-rows: 1

   * - Grid, ions
     - Factor, padded / per group
     - Peak memory
     - Solve, ms
     - Build, s
   * - 32x32x16, uniform (4, 32)
     - 0.93 / 0.93 GB
     - 1.29 / 1.29 GB
     - 24.5 / 24.0
     - 63 / 62
   * - 32x32x16, ions (4, 16)
     - 0.93 / 0.85 GB
     - 1.30 / 1.22 GB
     - 25.5 / 21.0
     - 65 / 63
   * - 32x32x16, ions (8, 16)
     - 3.22 / 0.96 GB
     - 5.56 / 1.61 GB
     - 48.2 / 22.2
     - 75 / 68
   * - 64x64x24, ions (4, 16)
     - 8.99 / 8.16 GB
     - 10.65 / 9.98 GB
     - 137 / 117
     - 183 / 136
   * - 64x64x24, ions (8, 16)
     - out of memory (16 GB)
     - 12.33 GB
     - 283
     - 166

The electron mirror blocks (Laguerre-coupled) dominate the factor, so the gain is
large when the state's ``Nl`` is set by the ions. Uniform counts give the same
factor to round-off (solve 2e-14 relative, collision sub-step bitwise). On a
loaded 10-core CPU the 32x32x16 ions (8, 16) build took 254 s against 3819 s
padded (16 against 9 GB resident). The state and restart
arrays keep the ``[run]`` extents (zeros above a species' count). Hermite-sharded
routes, a custom collision operator and the per-term diagnostics refuse unequal
counts with ``NotImplementedError``.

Kinetic electrons
-----------------

- Leave ``fixed_dt = false`` with an explicit scheme; read the bound in
  ``diagnostics.cfl_scales``.
- Use a small finite :math:`\beta` with :math:`A_\parallel`
  (:math:`\beta = 10^{-4}`). At :math:`\beta = 0` the electrostatic
  :math:`\omega_H` mode cuts the step a further 6 times.
- Check that the chosen :math:`\beta` is electrostatic-equivalent for the
  case. On the Cyclone deck with kinetic electrons (96x32x24, (4, 8),
  ``rk4-pi``, one A100, float32) :math:`\beta = 10^{-4}` took 2.9 times larger
  steps than :math:`\beta = 0` (median 1.29e-3 against 4.4e-4) and 2.7 times
  less wall time; over t = 80-140 its fluxes matched two electrostatic seeds
  within their errors (:math:`Q_i` 13.7 +- 1.4 against 12.0 +- 0.8 and
  11.1 +- 1.4; :math:`Q_e` 4.0 +- 0.4 against 3.5 +- 0.2 and 3.1 +- 0.4).
  :math:`\beta = 10^{-3}` took 6 times larger steps but raised :math:`Q_e`
  and :math:`\Gamma` by 40-75%: not equivalent. Past t = 140 both electrostatic
  runs had bursts (:math:`Q_i` up to 300) that neither finite :math:`\beta`
  run showed, so the comparison window ends there. Those bursts come from a
  linear instability of the :math:`k_y = 0` electron :math:`\omega_H` wave
  driven by the real-row hypercollision z-Nyquist sink on the current moment
  (:math:`m = 1`); in a :math:`\beta = 0` run, watch for the :math:`k_y = 0`
  row's electron free energy growing until the flux spikes and the time step
  collapses (with :math:`A_\parallel` at :math:`\beta = 10^{-4}` the wave
  becomes a shear Alfven wave and stays stable). Linear growth rates move by
  at most 0.6% at :math:`10^{-4}` and 3-7% at :math:`10^{-3}`. To check
  another case, compare windowed :math:`Q_i`, :math:`Q_e` and :math:`\Gamma`
  (batch-mean errors) between :math:`\beta` and :math:`\beta/3`, or against
  :math:`\beta = 0` over a short saturated window, and keep the largest
  :math:`\beta` whose fluxes agree within the errors.
- For growth rates use ``solver = "krylov"`` or ``"adaptive"``.
- Time: allow :math:`10/\gamma` for the linear phase, saturation by
  :math:`t\approx 60`-100, then 100-200 for the average, or
  ``run_to = "saturation"``.
- Check. Rerun with ``damp_ends_rate`` 3x up and down and with
  ``nperiod + 1`` (below).

Electromagnetic and KBM
-----------------------

- :math:`\beta` in the deck sets :math:`A_\parallel`; check the mode against
  the next :math:`N_m`.
- The linear KBM branch moves with the end-damping rate and with ``nperiod``.
  At :math:`\beta` = 0.015 it is not converged at ``nperiod = 2``: use 3 or
  more (:ref:`common-deck`).
- The Miller KBM needs more points along the line than the reference deck's
  ``ntheta = 32``. At :math:`\beta=0.015`, :math:`k_y=0.3`, ``nperiod = 3``,
  ``(16, 48)``, :math:`\gamma` is 0.3181, 0.3035 and 0.2981 at ``ntheta`` 32,
  48 and 64, falling as :math:`1/n_\theta^2`; use 64 or more and rerun at 1.5x.
  ``Nm`` 96 moves it by 0.5%. The comparison with GS2 is the ``A_parallel``
  scan of the Cyclone linear growth rates in :doc:`validation`, at the 5 turns
  GS2 ran (GS2 within 1% up to ``beta_ref = 0.005`` and 6-7% lower from 0.01
  to 0.02).
- A time run that stops without a stationary growth window falls back to a
  log-linear window of at least 30% of the samples and warns. Read the slope of
  the late trace before trusting a rate from such a run; an electron-only start
  (``init_electrons_only``) shows a faster transient for the first 10 to 20 time units.
- The end layer damps :math:`g`, so it adds its own rate to the explicit
  spectrum and no more; the adaptive explicit steppers measure streaming plus
  the layer and stay inside it (:ref:`end-damping`).
- Eigenvalues: ``auto`` (banded, else ``adaptive``) certifies KBM; a
  ``sparse_shift_invert`` solve with a poor shift can certify a non-dominant branch.

End damping
-----------

One rate, ``[time] damp_ends_rate``, applies on every route and no time step
enters it. The default is 30 e-folds per thermal transit of the fastest kinetic
species across the end layer, and every run prints it. Below about 1 e-fold
the kinetic-electron and KBM rates are not converged. Rerun at 3x above and
below the printed rate and at ``nperiod + 1``; a converged rate moves by less
than its tolerance in all three (:ref:`end-damping`).

.. _common-deck:

Common deck
-----------

``examples/common_input.toml`` names only the keys that differ from the defaults.
The decks of ``examples/`` start from it. In ``examples/``, ``benchmarks/`` and
the parity fixtures, a comment on or above each pinned end-damping rate and
each departure from the stepper of its kind says why. Two choices were measured
for the common deck: the end-damping rate and the linear time stepping.

End-damping rate. The common deck leaves ``damp_ends_rate`` unset, so the
rate is 30 e-folds per thermal transit of the fastest kinetic species across
the layer; the decks that pinned 0.1 leave it unset. Heat fluxes are
:math:`Q_i/Q_{GB}` averaged over ``t = 100`` to the end (from ``t = 30`` for the
KBM row) with the Sokal error of one run, except the Cyclone Miller default,
the mean of six seeds with the standard error over seeds (:doc:`validation`),
and its 0.1 column, three seeds. Float32, one RTX A4000 shared with other jobs,
except the Miller default and the kinetic-electron row (one A100).

.. list-table:: Nonlinear heat flux, ``damp_ends_rate = 0.1`` against the default rule
   :header-rows: 1
   :widths: 30 20 16 22 12

   * - Case (grid, ``(Nl, Nm)``)
     - 0.1
     - Default rule
     - Default over 0.1
     - Note
   * - Cyclone s-alpha, 64x64x24, (4, 8), ``t = 400``
     - 9.17 +- 0.22
     - 7.33 +- 0.45 (:math:`\nu` = 9.8)
     - -20%
     - unconverged in ``Nx``
   * - Cyclone Miller, 192x64x24, (4, 8), ``t = 400``
     - 6.76 +- 0.34 (3 seeds)
     - 6.96 +- 0.12 (6 seeds)
     - +3%
     - ``nu = 0``; seed-to-seed std 0.3
   * - HSX-like QHS, 96x96x48, (4, 8), ``t = 200``
     - 7.71 +- 0.30
     - 7.08 +- 0.50
     - -8%
     - ``npol`` 1
   * - W7-X-like QI, 96x96x48, (4, 8), ``t = 200``
     - 5.66 +- 0.09
     - 6.03 +- 0.37
     - +7%
     - ``npol`` 1
   * - Cyclone Miller, seed 1, rate scan
     - rate 1: 6.89; 3: 6.76; 9.8: 7.16; 30: 6.82; 100: 7.02
     -
     -
     - ``nu = 0``; mean step 0.079 up to 9.8, 0.060 at 30, 0.023 at 100
   * - Kinetic electrons, 16x16x16, ES, ``t = 20``
     - 7.9e3, runs away
     - 1.9e-6, mean step 6.9e-4 (79 s)
     -
     - explicit ``rk4-pi``
   * - KBM :math:`\beta` = 0.015, 16x16x32, ``t = 60``
     - 1.5e3 +- 1.0e3, runs away
     - 1.5e-12, mean step 8.5e-4 (7 min)
     -
     - explicit ``rk4-pi``

.. list-table:: Linear :math:`\gamma` against the converged line, ``k_y`` = 0.2 to 0.6
   :header-rows: 1
   :widths: 30 14 18 18 20

   * - Case (``(Nl, Nm)`` = (4, 8); (4, 16) with electrons)
     - Line
     - Default rule
     - 0.1
     - Off
   * - s-alpha and Miller, adiabatic electrons
     - ``nperiod`` 1
     - -3 to +3%
     - +2 to +30%
     - +2 to +37%
   * -
     - 2
     - <= 0.2%
     - <= 0.2%
     - <= 0.3%
   * -
     - 3
     - < 0.01%
     - < 0.01%
     - 0 (reference)
   * - HSX-like QHS, ``k_y`` = 0.4
     - ``npol`` 1, 2
     - -31%, -3.8%
     - -4.7%, -2.6%
     - -3%, +10%
   * -
     - 3
     - +5.0%
     - +4.4%
     - 0 (reference)
   * - W7-X-like QI, ``k_y`` = 0.4
     - ``npol`` 1, 2
     - -23%, -36%
     - -51%, -9.1%
     - -31%, +33%
   * -
     - 3
     - -1.4%
     - -0.8%
     - 0 (reference)
   * - Kinetic electrons, :math:`\beta` = 1e-5, ``(12, 48)``
     - ``nperiod`` 2
     - -0.5 to +1.2%
     - spurious: +21 to +87% (ES, (4, 16))
     - spurious: +73 to +492%
   * - Kinetic electrons, :math:`\beta` = 1e-4, ``k_y`` = 0.4
     - ``nperiod`` 2
     - +0.7%
     - +45%
     -
   * - KBM :math:`\beta` = 0.015, ``k_y`` = 0.2
     - ``nperiod`` 1, 2
     - +24%, -11%
     - spurious: +185%, -48%
     - not run

Errors are against ``nperiod = 3`` (``npol = 3``) with the rate off, or with the
default rule where the rate off is spurious (kinetic electrons). Adiabatic and
stellarator rows: certified eigensolver, float64; kinetic-electron rows: the
initial-value route on an RTX A4000. Doubling ``ntheta`` from 32 to 64 moves
:math:`\gamma` by less than 0.01% in the adiabatic cases; the KBM needs more
(Electromagnetic and KBM, above).
For kinetic electrons the default rule is on a plateau (Cyclone Miller,
:math:`(N_l, N_m) = (12, 48)`, ``ntheta`` 32, ``nperiod`` 2, time route): at
:math:`k_y` = 0.3, :math:`\gamma` is 0.2353 to 0.2356 for a rate between 100
and 1000 (default 199), 6% high at 10 and wrong at 1; ``nperiod`` 2, 3, 4 give
0.2356, 0.2356, 0.2361. The KBM at :math:`\beta` = 0.015 needs a longer line:
:math:`\gamma` = 0.249, 0.317, 0.320, 0.323 at ``nperiod`` 2 to 5; use
``nperiod`` 3 or more for it.

Decision.

* One value for the common deck: the default rule, with no pin. Where the
  heat flux is converged in the radial box it agrees with 0.1 within two
  standard errors (+3% on Miller, -8% and +7% on the ``npol = 1`` QHS and QI
  boxes; linear: 0.01% at ``nperiod`` 3 on the tokamaks, 1.4% and 5% on QI
  and QHS at ``npol`` 3), and with adiabatic electrons it costs 3% of the
  step at most (mean step 0.0793 against 0.0820 on Miller, 0.117 against 0.121
  on QHS).
* The rate has to be the default rule, not 0.1, wherever kinetic electrons are
  present. Without a layer the electron streaming reflects at the line ends and
  the linear problem returns spurious unstable modes; the nonlinear runs
  reach :math:`Q` of 10^3 to 10^4. A rate of 1 or below does not hold the
  electrons either; 10 is 6% high.
* Short lines are not rescued by any rate. At ``nperiod = 1`` (``npol`` below 3
  for the stellarators) :math:`\gamma` changes by tens of percent with the
  rate, and the answer without a layer is also unconverged. Use ``nperiod`` of
  at least 2 for linear tokamak runs and ``npol`` of at least 3 for
  stellarators. The stellarator :math:`\gamma` still moves with the line at
  ``npol`` 4 (+39% QHS, -25% QI) at every rate, so check the next value
  (:ref:`end-damping`).
* Cost. The layer damps :math:`g` (:ref:`end-damping`), so an explicit step
  sees the rate itself and no field gain. On the example 05 tutorial deck
  (default rate 199) explicit ``rk4-pi`` to ``t = 0.3`` takes a mean step of
  1.6e-3 in 187 steps (36 s on an A100 with compilation), the electron-streaming
  step. The default ``imex-ark3`` of kinetic electrons advances the layer
  implicitly and runs at the cap, 0.1.
* Pins that remain, each with a comment: the GX-matching rates of
  ``tools/comparison/fixtures/parity``; the fixed-step KBM replays of
  ``benchmarks/cases/kbm_nonlinear*.toml`` (recorded at 0.1, CFL margin gated
  in ``tests/release``); and rate 0 where the case has no field-line ends or no layer (zonal and
  periodic decks, the electron-scale ETG and the provisional TEM deck).

Linear time stepping. Resolution as listed, default precision, laptop CPU,
warm wall time per solve against the certified eigenpair (``solver = "krylov"``).

.. list-table:: Fixed ``rk2`` and ``rk4`` + CFL against the eigensolver
   :header-rows: 1
   :widths: 30 17 17 17 19

   * - Deck
     - ``rk2``, fixed ``dt``
     - ``rk4`` + CFL
     - Eigensolver (banded, adaptive)
     - Note
   * - 01 s-alpha ITG, (16, 48), ``t = 96``
     - unstable at Nm = 48
     - fixed ``rk4``, ``dt`` 0.008: 0.08% in gamma, 0.02% in omega, 87 s (the deck)
     - 107 s cold (180 s on a second, loaded run; the machine was at load 35)
     - ky = 0.3, float64; ``rk4`` + CFL not re-measured
   * - 06 EM, :math:`\beta` = 0.015, (4, 8), ``t = 80``
     - 0.08% max, 0.58 s
     - 0.08% max, 1.13 s
     - 3.4 s, 0.77 s
     -
   * - 01 ``case_full``, (8, 16), ``t = 150``
     - 0.03%, 9.6 s
     - 0.03%, 19.8 s
     - 23.9 s, 14.3 s
     -
   * - 07 Coulomb operator, ``t = 20`` against 60
     - 2% high at 20
     - same
     - no eigensolver for this operator
     - ``t`` 60: 0.003% of ``t`` 200
   * - 08 quasilinear, 11 scan, ``t = 20``
     - 20 to 38% low
     - same
     - 1.2 s, 0.20 s
     - horizon, not stepper
   * - 02 stellarator, ``t = 20``
     - 27 to 380% off
     - same
     - 0.95 s, 0.14 s
     - horizon, not stepper

Decision. The tutorials with ``solver = "time"`` (06, 07) keep fixed
``rk2`` (01 uses fixed ``rk4`` at its Nm = 48, where ``rk2`` is unstable): the same :math:`\gamma` as ``rk4`` + CFL to 0.05% (:math:`\omega` to
0.1%) at 0.5 to 0.6 times the wall time, and the run warns when ``dt`` exceeds
the CFL-stable step. ``solver = "auto"`` runs the deck's own time route first
(plus under 0.05 s on the tutorials), so its :math:`\gamma` is that route's; it
reaches the eigensolver only when the fit is rejected. A deck with no ``dt``
keeps ``rk4`` + CFL, because the controller needs no tuning. The growth rate is limited by the horizon, not by the stepper: the time
route needs :math:`\gamma t_{max} \gtrsim 7`, so the tutorials whose
:math:`t_{max}` = 20 cannot reach it (08, 11) or have too weak a mode (02)
use ``solver = "krylov"``, and 07, which has no eigensolver for its operator,
runs to ``t = 60``. Research and parity decks keep the stepper of the reference
they reproduce.

Cases built in Python. A nonlinear case built from ``RuntimeConfig`` with no
``dt`` runs ``rk4`` + CFL: the TOML loader, which sees the physics, is the only
place that selects ``auto`` or ``imex-ark3``. The two are not merged because
``TimeConfig`` is shared with the linear routes, which accept only the plain
schemes. Set ``method = "auto"`` on the case (``replace(case.time, method="auto")``)
to get the deck behavior; the run prints the stepper it chose.

.. _turbulence-defaults:

Turbulence defaults
-------------------

The nonlinear stopping gate requires a stationary heat-flux window and a
relative batch-means standard error of at most 5% (``saturation_rel_sem = 0.05``). The default minimum run
time is 300, adjusted for shorter horizons. The common deck uses 96x96x48,
(6, 12), which gave a small moment-truncation bias on the measured QA tube.
Mesh, flux-tube length and moment convergence must be checked for the chosen
case. Use ``run_to = "t_max"`` to follow possible late transitions.
Setup: Landreman-Paul QA (``torflux`` 0.64, ``y0`` 14,
:math:`\nu` = 0.01; the stop-rule check below also runs the Cyclone deck without
collisions), one A4000, float32, November 2026. The moment-resolution reference
is (8, 16) at the deck's grid. Means are over the
MSER-cut window with the batch-means standard error.

.. list-table:: Heat flux against resolution
   :header-rows: 1
   :widths: 34 20 14 16

   * - Case, grid, (Nl, Nm)
     - :math:`Q_i/Q_{GB}`
     - Bias
     - A4000 s per :math:`a/v_t`
   * - QA, 96x96x48, (8, 16), ``t = 1000``
     - 5.44 +- 0.08
     - reference
     - 3.68
   * - QA, 96x96x48, (8, 12)
     - 5.40 +- 0.13
     - -1%
     - 2.66
   * - QA, 96x96x48, (6, 12)
     - 5.38 +- 0.15
     - -1%
     - 2.11
   * - QA, 96x96x48, (8, 8)
     - 5.65 +- 0.13
     - +4%
     - 1.78
   * - QA, 96x96x48, (4, 16)
     - 5.86 +- 0.14
     - +8%
     - 2.25
   * - QA, 96x96x48, (4, 8), ``t = 1200`` and a second run to 600
     - 6.10 +- 0.10, 6.11 +- 0.15
     - +12%
     - 1.0
   * - QA, 96x96x32, (4, 8)
     - 5.87 +- 0.09
     - -4% against (4, 8) at 48
     -
   * - QA, 64x96x48, (4, 8)
     - 6.99 +- 0.19
     - +15% against (4, 8) at 96x96x48
     - 1.48 (shared card)
   * - QA, 96x64x48, (4, 8)
     - 6.45 +- 0.12
     - +6% against (4, 8) at 96x96x48
     - 1.47 (shared card)
   * - QA, 64x64x32, (4, 8)
     - 7.16 +- 0.13
     - +17% against (4, 8) at 96x96x48
     - 0.24

The QA runs go to ``t = 600`` unless marked. The Cyclone deck's convergence,
with seed ensembles, is in :ref:`cyclone-convergence`.

**Decision.**

* Velocity resolution is the largest error on the stellarator: (4, 8) is 12%
  high and both counts matter, so the common deck takes (6, 12), the cheapest
  pair within 5% of (8, 16).
* On Cyclone (:ref:`cyclone-convergence`) ``Nl = 4`` is 9% low and
  ``Ny = 64`` another 5-10%; ``Nl >= 6`` with ``Ny >= 96`` is converged within
  4%. Keep ``p_hyper_m = Nm/2`` when raising ``Nm``: a fixed exponent lowers
  :math:`Q` at higher ``Nm``. One seed's 400-wide window varies by 0.2-0.4
  between seeds, so compare resolutions over several seeds.
* The configuration grid stays at 96x96x48. Dropping ``Nz`` to 32 moves
  :math:`Q` by 4%, ``Ny`` to 64 by 6%, ``Nx`` to 64 by 15% and 64x64x32 by
  17%, so no cheaper grid fits inside the 5%.
* The stop rule ends the run at a 5% standard error, not before ``t = 300``.
  On QA at (6, 12) it stops at ``t = 481`` with 5.36 +- 0.16. The Cyclone
  trace has a correlation time of 7 to 27. Without collisions its zonal
  potential keeps growing and the flux drifts down late (100-wide means fall to
  3.7 by ``t = 1500``, and the rule reports ``drifting``); with the deck's
  ``nu_ii = 0.01`` the 300-wide means stay within 0.03 of each other to
  ``t = 1000``.
* The stop rule needs about one sample per :math:`a/v_t`. With samples every
  5 :math:`a/v_t` the QA (6, 12) trace was still ``intermittent`` at 600, so
  the common deck samples every 10 steps.
* Cost of the QA default: about 18 minutes on one A4000 (481 :math:`a/v_t` at
  2.11 s plus 65 s of compilation). On 8 CPU threads (Xeon W-2295, load 20 to
  30) a step takes 13.7 s, about 19 hours for the same run; use a GPU.

Not measured on the QA tube: the hyperdiffusion coefficient, the CFL factor,
the box size and float64 (Cyclone: :ref:`cyclone-convergence`).

Collisions
----------

The default operator is the linearized Landau operator (:doc:`operators`). It
needs the velocity resolution of the case; a factor is built once (0.5 s at
(4, 8), tens of seconds at (16, 48)) and cached. Set ``nu`` per species;
``lenard_bernstein`` is cheaper and not accurate at high :math:`\nu`
(21% low on a Cyclone scan at :math:`\nu_i = 0.1`).

Explicit Runge--Kutta runs keep collisions in the stages by default.
``[time] collision_split = true`` trades temporal accuracy for fewer collision
evaluations by applying one first-order collision update per step. The
collision-only implementation of that update was 9.8x and 6.0x faster than
the previous full-RHS implementation on two warm, electrostatic Dougherty
CPU cases (8 x 8 x 8 and 24 x 24 x 16, respectively, each with 4 Laguerre
and 8 Hermite moments). Those timings cover the update alone. Compare total
runtime and the observables you need at the same accuracy before choosing
the split. See :doc:`inputs` for the first-order convergence and stability
limits.

Eigensolver
-----------

``auto`` (default) runs the Hermite-banded direct shift-invert where its blocks
fit in memory and ``adaptive`` otherwise; ``adaptive`` is Arnoldi on the
time-advance map, as GS2 does with SLEPc. Both certify the pair against the full
operator. Use ``sparse_shift_invert`` with a ``shift`` for a chosen interior
branch (:doc:`solvers`).
