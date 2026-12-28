Numerics
========

This page describes how GKX discretizes and integrates the operator stated in
:doc:`operators`, the defaults a run takes when a deck leaves a choice open,
and the numerical checks behind them. Solver selection and eigenvalue
certification are covered in :doc:`solvers`.

Spectral discretization
-----------------------

Perpendicular coordinates are Fourier modes on a uniform grid in :math:`x` and
:math:`y`; the parallel coordinate is resolved in real space along the field
line, and differentiated spectrally. Velocity space uses a Hermite-Laguerre
basis. The state layout for one species is

``(N_l, N_m, N_y, N_x, N_z)``.

JAX execution model
-------------------

``jax.jit`` stages the integrators and ``jax.lax.scan`` drives the time loop.
Implicit time steps use ``solvax.gmres``
(right-preconditioned FGMRES); nonlinear IMEX reverse mode wraps it in
``solvax.linear_solve``, whose implicit-function VJP solves the transposed
system instead of differentiating the iterations. On CPU the Hermite line
solve factors its lines once with ``solvax.tridiagonal_factor``.
``solvax.chunked_jacfwd`` bounds memory for
geometry Jacobians; chunking changes batching, not the columns. Generic
algebra lives in SOLVAX (the floor is declared once, in ``pyproject.toml``);
state layout, linked-boundary assembly, preconditioner coefficients, branch
tracking, transport windows and physics gates stay in GKX. Module names are in
:doc:`design`.

Time integration algorithms
---------------------------

Linear integrators (:func:`gkx.solvers.linear.integrators.integrate_linear`)
share the cached operator data of
:func:`gkx.operators.linear.cache_builder.build_linear_cache`:

- Explicit ``rk2``, ``rk4``, ``sspx3``; CFL-controlled
  (``integrate_linear_explicit``), which recomputes the step from the linear
  max-frequency estimate (defaults ``rk4``, ``fixed_dt=False``, ``cfl=0.9``).
- Diagonal IMEX ``imex`` (first order) and ``imex2``: diagonal collision
  and hypercollision damping implicit, everything else explicit.
- Backward Euler + GMRES ``implicit``, with the physical preconditioner
  named in ``implicit_preconditioner``.

``imex2`` is the `ARS(2,2,2) split <https://doi.org/10.1016/S0168-9274(97)00056-1>`_.
For a diagonal non-negative damping :math:`D` and explicit remainder :math:`E`,
with :math:`\gamma=1-1/\sqrt{2}` and :math:`\delta=1-1/(2\gamma)`:

.. math::

   Y &= (I + \gamma hD)^{-1}\left(y_n + \gamma hE(y_n)\right), \\
   y_{n+1} &= (I + \gamma hD)^{-1}\left[y_n
      + h\delta E(y_n) + h(1-\delta)E(Y) - h(1-\gamma)DY\right].

It is second order and L-stable for pure damping; with :math:`D=0` its
stability polynomial is explicit midpoint's. Nonlinear runs use an explicit
scheme (``rk2``, ``rk3``, ``rk4``, ``sspx3``),
``imex`` (linear operator implicit by GMRES, bracket explicit) or the opt-in
``imex-ars3`` (:doc:`guidance`). The CFL prefactor ``cfl_fac`` is 1.73 for
``rk3``/``sspx3``, 2.82 for ``rk4``, 1.0 otherwise; nonlinear runs use 2.1 for
``rk3`` and 2.7 for ``rk4``, lower at large ``Nl * Nm`` (:doc:`inputs`). Reverse derivatives of the
IMEX route use the converged-system implicit derivative.

.. _linear-streaming-implicit:

Linear ``imex-ars3`` and ``imex-ark3`` are the nonlinear IMEX step with the
bracket off: parallel streaming with its dissipation (end layer,
hypercollisions), the field response and the mirror force of species over 4x
the slowest thermal speed are implicit, solved directly per twist-shift chain
(block Thomas in Hermite with a Woodbury field correction; no GMRES); drifts,
drive, the ion mirror and collisions are explicit, as in stella and the GX IMEX
scheme. On a GPU the chain inverses are stored dense when together they fit
in 1 GiB (``CHAIN_DENSE_BYTES``) and a quarter of the device's free memory,
so a solve is one batched product instead of :math:`2N_m` sequential block
steps. Without ``dt`` the step is the explicit bound
:math:`2.5\,\mathrm{cfl}/(\omega_d + \nu_{\max})` of the drifts, drive and
largest collision rate, not the deck's ``dt`` (often tuned for rk4), capped
so the fit window keeps its samples, and every step is sampled; a deck
``dt`` with ``fixed_dt = true`` is taken as it is. The factor
(:func:`~gkx.solvers.linear.integrators.chain_imex_factor`) is built from
concrete inputs and held there; each stage solve carries the tangent of the
traced stiff operator, :math:`\delta y = (I-\gamma\Delta t S)^{-1}(\delta R
+ \gamma\Delta t\,\delta S\,y)`, so ``jvp`` and ``grad`` through a jitted
run are exact at the parameters the factor was built at (pass it as
``integrate_linear(factor=...)`` inside a traced function; a factor of another
``dt`` or method is refused). Away from them the stage solves keep the old
stiff operator, a local loss of order (relative 4e-5 at a 1% change of the
k_par scale, dt 0.1): rebuild the factor, host-side, at each new point of an
optimizer or a ``vmap``. Reverse mode needs
jax 0.10 or newer (0.6.2 asserts transposing the block-Thomas scan inside the
time scan); forward mode works on every supported jax.

Measured on one NERSC Perlmutter A100 and its AMD EPYC 7763 host:

- Order three: observed orders 2.7, 2.9 and 3.0 (error ratios 6.5, 7.7, 7.9)
  below ``dt`` = 0.05 on a linked Cyclone line with the end layer (1.1 and
  2.0 above it, where the stiff streaming modes are damped rather than
  resolved). The ion-acoustic Landau
  root of a slab is recovered to 1% at 9x the rk4 streaming step, where rk4
  overflows, and growth rates agree with rk4 to 0.1-0.3% at the largest
  stable step.
- The stable step is set by the explicit drift, which grows with ``Nm`` (the
  curvature drift couples :math:`m` to :math:`m\pm 2` with weight
  :math:`\sim m`) while streaming grows as :math:`\sqrt{N_m}`. With kinetic
  electrons it is 64x the rk4 step at ``Nm`` = 4 and 16x at 16 and 48 (64x
  fails); the KBM and collisional decks run at 4x and fail at 16x; with
  adiabatic ions only (Cyclone, the mirror cell) 4x already fails.
- A step costs 2 to 31 rk4 steps on the A100 with the dense inverse (2.3 at
  ``Nm`` 4, 6.2 at 16, 1.6 on the KBM deck; 31 at ``Nm`` 48, whose 1.7 GB inverse
  is over the budget) and 3 to 90 with the
  block-Thomas sweeps (30 at ``Nm`` 16, 86 at 48, 71 and 91 on the production
  kinetic-electron and KBM lines, whose dense inverses exceed 1 GiB). On the
  EPYC the sweeps cost 10-20 right-hand sides per solve.

Wall time against the faster of ``rk4`` and ``sspx3`` at their CFL step
(float64, warm, including the fit): on the A100 with the dense inverse,
1.7x faster at kinetic-electron ``Nm`` 4, 1.3x at ``Nm`` 16 (16x step) and
1.2x on the KBM and collisional decks (4x step; the diagonal ``imex`` is
faster still on the latter); without it 0.2-0.6x. From ``Nm`` 48 and on the
production lines it is slower (0.2-0.3x), and on the adiabatic Cyclone and
mirror decks the explicit step is already the limit (0.2-1.0x). On the EPYC it is at
best even with ``sspx3``. So it is opt-in: ``auto`` and runs without a method
keep ``rk4``. GX reports 3.7-4.7x on linear Cyclone for the same split
(arXiv:2611.00675, Table 1); its streaming inverse is a z-FFT plus a
near-tridiagonal Hermite solve per line, applied in a few stationary
iterations at about the cost of one right-hand side, against the dense-in-z
chain blocks here.

.. _lawson-steppers:

Integrating-factor steppers
---------------------------

The curvature and grad-B drift is diagonal in :math:`(s, k_y, k_x, z)` and
couples only neighbouring Hermite and Laguerre moments. For species :math:`s`

.. math::

   \partial_t g = L_d g + N(g), \qquad L_d = -i\left[a(s,k_y,k_x,z)\,C\otimes I + b(s,k_y,k_x,z)\,I\otimes B\right],

where :math:`a = t_{z,s}\,\omega_d\,(k_y\,\mathrm{cv} + k_x\,\mathrm{cv}_0)` and
:math:`b` likewise from the grad-B coefficients carry both the binormal and the
radial drift (:math:`t_{z,s} = T_s/Z_s`), :math:`C`
is the Hermite curvature matrix (:math:`C_{mm} = 2m+1`,
:math:`C_{m,m+2} = \sqrt{(m+1)(m+2)}`) and :math:`B` the Laguerre grad-B matrix
(:math:`B_{ll} = 2l+1`, :math:`B_{l,l+1} = l+1`), and :math:`N` is the rest of the
right-hand side: streaming, mirror force, the field response of the drift,
diamagnetic drive, dissipation and the :math:`E\times B` bracket. Both matrices
are real symmetric after truncation, so :math:`C = V_c\,\mathrm{diag}(c)\,V_c^{T}`,
:math:`B = V_b\,\mathrm{diag}(\beta)\,V_b^{T}` hold exactly for the truncated
operator, and

.. math::

   e^{-ih\,(aC + bB)} = (V_b\otimes V_c)\;\mathrm{diag}\!\left[e^{-ih\,(a c_j + b \beta_k)}\right](V_b\otimes V_c)^{T}

is a diagonal phase between two orthogonal moment transforms, with no
truncation error beyond the truncation of the operator itself. ``lawson-rk3``
(Heun's third-order method), ``lawson-rk4`` and ``lawson-rk4-pi`` (RK4 with
the embedded midpoint error estimate) are the Lawson forms of ``rk3``,
``rk4`` and ``rk4-pi``: with :math:`E(\theta) = e^{\theta h L_d}` and
:math:`N_j = F(Y_j) - L_d Y_j`, stage :math:`i` is
:math:`Y_i = E^{c_i} y + h\sum_j a_{ij} E^{c_i - c_j} N_j` and the update is
:math:`E y + h\sum_j b_j E^{1-c_j} N_j`. The transforms are applied through the
production curvature and grad-B routines' matrices, so the exponential equals
``expm`` of the production operator to round-off (tested), and the phases are
rebuilt from the step each time, so an adaptive step costs one pair of
exponentials. Because the drift is advanced exactly, the CFL bound of these
methods leaves out the radial and binormal drift frequencies and keeps the
streaming rate and the :math:`E\times B` rate; the diamagnetic drive was
already outside the nonlinear bound.

Measured on one A4000 (float32) against the plain steppers. Cyclone, 64x64x24,
:math:`(N_l, N_m) = (4, 8)`, :math:`t = 400`, four seeds; :math:`Q` is the
saturated heat flux with the standard error over seeds.

.. list-table::
   :header-rows: 1

   * - Stepper
     - ``cfl_fac``
     - steps
     - :math:`Q`
   * - ``rk4`` (reference)
     - 0.9
     - 20410
     - 8.85 +- 0.17
   * - ``rk3``, ``rk4``, ``rk4-pi``
     - 2.1, 2.7, 2.82
     - 8745, 6810, 3487
     - 8.83 +- 0.10, 8.76 +- 0.18, 8.74 +- 0.12
   * - ``lawson-rk3``
     - 2.5
     - 4227
     - 9.07 +- 0.12
   * - ``lawson-rk4``
     - 2.5, 3.5
     - 4220, 3014
     - 8.97 +- 0.04, 8.84 +- 0.10
   * - ``lawson-rk4-pi``
     - 2.82
     - 2388
     - 8.86 +- 0.03

The linear growth rate and frequency of the selected mode agree with ``rk4``
at :math:`h = 0.02` to :math:`2\times10^{-5}` (Cyclone, :math:`k_y = 0.3`,
:math:`\gamma = 0.09656`, ``lawson-rk3`` and ``lawson-rk4`` up to :math:`h = 0.1`)
and to :math:`5\times10^{-4}` in :math:`\gamma`, :math:`1.3\times10^{-3}` in
:math:`\omega` (QHS, :math:`k_y = 0.4`, ``lawson-rk4`` at :math:`h = 0.1`).
The largest stable ``cfl_fac`` (bisection, finite, peak :math:`Q` below twice
the first stable run's, mean step within 30% of the CFL step) is 3.9 to 5.2 for
``lawson-rk3`` and 3.9 to 4.8 for ``lawson-rk4`` at :math:`N_lN_m = 32`
(Cyclone, EM :math:`\beta = 0.01`, Miller, HSX, W7-X QI), 2.75 and 3.9 with
kinetic electrons at 64 moments and 3.4 for both at 128. At that edge the mean
step is 1.7 to 3.5 times that of ``rk3``/``rk4`` on the tokamak decks, 1.2 to
1.5 times on the stellarator decks, and 1.0 with kinetic electrons, where the
electron streaming rate, which the exponential does not touch, sets the step.
The ``rk4-pi`` step is error-controlled and capped at twice the CFL step, so its
gain is smaller (step cap lifted): 1.5 times fewer steps on Cyclone, Miller and EM
:math:`\beta = 0.01` decks, 2.5 at :math:`(8, 16)`, 1.1 on HSX and W7-X QI,
1.0 with kinetic electrons. The two transforms and the phases cost 12% to 28%
(``lawson-rk3``, ``lawson-rk4``) per step at :math:`(4, 8)` and 8% to 12% at
:math:`(8, 16)` on a 64x64x24 box (quiet GPU, two passes, before the paired-FFT bracket).
On the current tree the cost per step of ``lawson-rk4-pi`` against ``rk4-pi``, read from
the full runs of the table below (setup subtracted, a GPU shared with another job
throughout), is 1.1 to 1.3 times (median 1.2, 12 of 14 decks; one deck read 1.9 and one 0.6).

.. _lawson-limits:

*Where it pays, and the automatic choice.* ``method = "auto"``, the default of a
nonlinear deck with no ``dt``, reads the linear frequency bound of the run (radial
and binormal drift, parallel streaming; diamagnetic drive left out) and the step cap
(``dt_max``, else ``dt``; 0.1 unless the deck says otherwise) and takes
``lawson-rk4-pi`` when both hold, ``rk4-pi`` otherwise:

- the drift share :math:`(\omega_x + \omega_y)/(\omega_x + \omega_y + \omega_\parallel)`
  is at least 0.56: the exponential removes that part of the explicit step limit;
- the step cap is at least 2.6 times the ``rk4-pi`` bound step
  (:math:`\mathrm{cfl\_fac}\cdot\mathrm{cfl}/\sum\omega`): below that, the error-controlled
  ``rk4-pi`` already runs at the cap or within a factor 1.3 of it, and the dearer
  ``lawson-rk4-pi`` step (the two transforms and the phases) buys no steps.

The sharded routes and decks with per-species moment counts take ``rk4-pi``. The cap
matters because the controller of ``rk4-pi`` raises its step above the bound until it
meets the cap: with the shipped cap 0.1, ``lawson-rk4-pi`` takes 2000 steps to
:math:`t = 200` on every deck below, and ``rk4-pi`` takes about as many unless its bound
step is well below the cap. Steps do not depend on the device; the wall column (lowest of the
runs, setup included) is from a GPU shared with another job, so it reads a few percent
to 20% either way.

.. list-table::
   :header-rows: 1

   * - Deck, 64x64x24 Cyclone unless noted
     - drift share
     - cap / bound
     - choice
     - steps :math:`t = 200`, ``rk4-pi`` / ``lawson-rk4-pi``
     - wall ``lawson`` / ``rk4-pi``
   * - (4, 6), (4, 8), EM :math:`\beta` 0.01
     - 0.56, 0.58, 0.58
     - 1.3, 1.6, 1.6
     - ``rk4-pi``
     - 1.01, 1.01, 1.01
     - 0.8 to 1.1, 1.17, 1.05
   * - HSX (QHS)
     - 0.49
     - 1.45
     - ``rk4-pi``
     - 1.01
     - 1.10
   * - (8, 8), (4, 12), (6, 12)
     - 0.62, 0.61, 0.63
     - 1.8, 2.2, 2.25
     - ``rk4-pi``
     - 1.17, 1.29, 1.49
     - 1.05, 1.32, 0.89
   * - Miller, W7-X QI
     - 0.71, 0.48
     - 2.4, 2.4
     - ``rk4-pi``
     - 1.23 to 1.26, 1.11
     - 1.00, 1.00
   * - HSX (QHS), (8, 16)
     - 0.58
     - 2.5
     - ``rk4-pi``
     - 1.24
     - 0.96
   * - Cyclone, (4, 16)
     - 0.64
     - 2.7
     - ``lawson-rk4-pi``
     - 1.73
     - 0.77
   * - Cyclone, (8, 16)
     - 0.66
     - 2.9
     - ``lawson-rk4-pi``
     - 2.20
     - 0.54
   * - Miller, (8, 16)
     - 0.78
     - 4.4
     - ``lawson-rk4-pi``
     - 3.31
     - 0.34
   * - ETG, :math:`(16, 8)`, ``dt_max`` 0.001
     - 0.80
     - 2.8
     - ``lawson-rk4-pi``
     - 6.7 against ``rk4`` (3328 / 500 steps, :math:`t = 0.5`)
     - 0.24
   * - kinetic electrons, :math:`\beta` 0.015
     - 0.01
     - -
     - ``rk4-pi``
     - 1.0
     - 1.06

The break-even is a step ratio equal to the cost ratio per step (1.1 to 1.35 over the
measurements, so about 1.25); the threshold of 2.6 sits where the ratio is at least 1.7
on the measured decks, and the ties between 2.4 and 2.5 stay on ``rk4-pi``. With the cap
lifted (``dt_max`` large, the setting of the 400-time-unit table above) the second
condition is met everywhere and the drift share alone decides, as in the first
measurements of this method: the crossover on the Cyclone ladder is between 0.556 and
0.577, and ``lawson-rk4-pi`` takes 1.46 times fewer steps than ``rk4-pi`` at
:math:`(4, 8)`, 1.5 on Miller and EM, 2.6 at :math:`(8, 16)`.

The saturated flux agrees within the seed scatter on the Cyclone-family decks
(Cyclone :math:`(4, 8)`, :math:`t = 200`, one seed: 9.24 +- 0.25 against 9.52 +- 0.23), with
kinetic electrons and on W7-X QI (6.74 +- 0.24 against 6.57 +- 0.28). The HSX flux was measured to saturation with the cap lifted: four seeds each, :math:`t = 400`, window from the first crossing of the second-half median (not before :math:`0.2\,t_\mathrm{end}`), Sokal correlation-time errors, 7.13 +- 0.19 for ``rk4-pi`` and 6.79 +- 0.05 for ``lawson-rk4-pi`` (seed-to-seed standard errors; the paired difference is -0.34 +- 0.15, 1.7 standard errors, of the opposite sign to the 4% excess of a shorter window). At saturation, with the cap lifted, ``lawson-rk4-pi`` takes 1.85 times more steps than ``rk4-pi`` on HSX: the error estimate, not the CFL bound, sets its step. The error estimate of
``lawson-rk4-pi`` is larger than the plain one at equal step, so where accuracy sets
the step it takes more steps than ``rk4-pi``. The methods need the Laguerre-coefficient
basis and one moment layout for all species, and run only on the explicit diagnostic
route, not on the sharded or sheared-coordinate ones.

.. _first-run-defaults:

What a first run gets
---------------------

Defaults for a deck that leaves a choice open, each backed by a
load-independent measurement (:ref:`q28-defaults`):

- Eigen route: ``auto``, banded direct shift-invert where it fits, else
  ``adaptive``, the residual-certified propagator eigensolve (:doc:`solvers`).
- Precision: ``complex64``. On ``01_linear_tokamak/case_full.toml`` float32
  gives :math:`\gamma = 0.09309106` against float64's :math:`0.09309117`
  (1.2e-6 relative); ``JAX_ENABLE_X64=true`` applies the float64 certification
  gate (1e-9 against 1.19e-4) at about 17% more memory.
- Step: a deck that sets ``[time] dt`` keeps ``rk2`` at that step; a deck
  without ``dt`` gets ``rk4`` with the CFL controller. Fixed-step linear paths
  warn when ``dt`` exceeds the CFL estimate and refuse a step over 1.5 times
  it. ``implicit`` (backward Euler) has no step limit; without ``dt`` it takes
  the largest step at which GMRES converges (:doc:`solvers`), and its fitted
  rate is mapped back to the eigenvalue of :math:`L` (below).
- Resolution: ``(Nl, Nm) = (12, 24)`` linear, ``(4, 8)`` nonlinear, a
  starting point and not a convergence statement.
- Nonlinear horizon: diagnosed runs stop at saturation, with ``t_max`` as
  the cap (:ref:`saturation-stop`).
- Unchanged: two-thirds dealiasing; ``collisions`` and ``hypercollisions``
  enabled as terms with per-species ``nu = 0``; the persistent compilation
  cache on, so a second run skips compilation; the CPU FFT thread pool stays
  on (single-threaded measured 8--10% slower).

Backward Euler multiplies an eigenmode of :math:`L` (eigenvalue
:math:`\lambda = \gamma - i\omega`) by :math:`z = 1/(1 - \Delta t\,\lambda)`
per step, and a time fit returns :math:`\lambda_\mathrm{fit}` with
:math:`z = e^{\Delta t\,\lambda_\mathrm{fit}}`. An ``implicit`` run therefore
reports

.. math::

   \lambda = \frac{1 - e^{-\Delta t\,\lambda_\mathrm{fit}}}{\Delta t},

exact for each eigenmode (derived here). On a trace that has not settled to
one mode the map is applied all the same and the run is flagged
``fit_settled = false``: measured against the Krylov eigenvalue (Cyclone,
``ntheta`` 8, :math:`(N_l, N_m) = (4, 8)`, :math:`t_\mathrm{max} = 48`,
:math:`\Delta t = 1/3`), the mapped rate is the closer one at
:math:`k_y = 0.1` (-1.7% against -5.5% raw) and :math:`k_y = 0.2` (-3.0%
against -8.3%). Its derivative
:math:`e^{-\Delta t\,\lambda_\mathrm{fit}}` carries the fit's standard errors
over to first order (the fit regresses log amplitude and phase separately, so
their errors are uncorrelated), and the fit itself stays in the outputs
(:doc:`outputs`). The fit knows the phase per sample only modulo :math:`2\pi`.
Where :math:`\mathrm{Re}(1 - \Delta t\,\lambda) > 0` (every damped mode, and
growth with :math:`\Delta t\,\gamma < 1`) a step advances the phase by less than
:math:`\pi/2`, so with :math:`s` steps per sample the branch is unique when the
fitted advance is at most :math:`\pi(2 - s/2)`: always for :math:`s \le 2` (at
:math:`s = 1` the map has period :math:`2\pi/\Delta t` in :math:`\omega` and needs
no branch), up to :math:`\pi/2` at :math:`s = 3`, never for :math:`s \ge 4`. A fit
outside that is refused, as is one whose exponential overflows. The runtime
samples an implicit run at least every second step (``t_max`` rounded up to
whole samples), so its fits never meet that refusal. ``imex``/``imex2`` are not backward Euler on
:math:`L` (only the diagonal damping is implicit, the rest explicit at the CFL
step) and their split operators do not commute, so no per-mode map exists; their
fit is reported as measured, as are the explicit and nonlinear IMEX methods'.
Backward Euler also ranks
modes by :math:`\ln|z|/\Delta t = \gamma + \Delta t\,(\gamma^2 - \omega^2)/2
+ O(\Delta t^2)`: a less oscillatory mode whose growth rate is within that shift
of the leading one can lead the trajectory instead, and the map then returns
that mode's eigenvalue exactly. A growing mode still grows in the trace only
while :math:`|1 - \Delta t\,\lambda| < 1`, i.e. :math:`\Delta t < 2\gamma/|\lambda|^2`
(2.3 for Cyclone at :math:`k_y = 0.3`).

A time-centred step (stella's :math:`u_t = 0`, Barnes, Parra & Landreman, J.
Comput. Phys. 391, 365 (2019), Sec. 5.3, Eqs. 41--43; GS2's ``fexpr = 0.5``) is
second order, with :math:`z = (1 + \Delta t\lambda/2)/(1 - \Delta t\lambda/2)`:
its uncorrected Cyclone rate is 0.2% low at 40 times the explicit step, where
backward Euler is 12% low. With the map, backward Euler is exact per mode at no
extra operator application, while the centred step keeps :math:`|z| = 1` on the
stiff streaming modes that backward Euler damps by :math:`1/|1 - \Delta
t\,\lambda|`. Backward Euler stays the scheme here, but the question is open:
the :math:`\theta`-scheme has the exact map
:math:`\lambda = (z - 1)/(\Delta t\,(1 - \theta + \theta z))` at the same cost, and
slightly off-centre (:math:`\theta = 0.51`) it damps the stiff streaming modes
over a fit window while shrinking the :math:`O(\Delta t)` ranking shift above by
about two orders.

.. _q28-defaults:

Default selection and convergence
---------------------------------

Defaults provide a starting resolution and timestep policy. They do not set a
physics error bound. Check Hermite and Laguerre truncations separately, compare
fit windows or residual-certified modes, and vary numerical regularization.
A non-monotone resolution ladder requires additional points before drawing a
convergence conclusion.

.. _saturation-stop:

Saturation stop policy
----------------------

A diagnosed nonlinear run with ``run_to = "saturation"`` (the default)
integrates in chunks and asks
:func:`gkx.diagnostics.saturation.assess_saturation` for a verdict on the
accumulated per-species heat-flux trace. It stops when the verdict is
``saturated`` and otherwise runs to ``t_max``, where the status is recorded as
``cap_reached:<status>``.

With checkpoints (``nstep_restart`` or ``nsave``) or after a restart, each leg
is assessed on its own samples, while the minimum run time and the shortest
window follow ``t_max`` of the whole run. The stop therefore depends on the
save interval: a leg shorter than the minimum run time or the shortest window
is never called saturated, nor is one limited to fewer than 256 steps. It does
not depend on whether progress is shown.

The assessment works in physical time, so it does not depend on the step size,
the diagnostic cadence or the mass ratio. The trace is resampled onto a uniform
grid (at most :math:`0.5\,a/v_t` wide) by integrating the piecewise-linear
signal, and looked at every :math:`\max(25,\,5\%\ \text{of the elapsed time})`
:math:`a/v_t`, not every chunk. The start-up transient is not located by a
threshold crossing. It is cut by MSER [White97]_: the truncation point, over at
most the first 35% of the trace, that minimises the variance of the remaining
block means per retained block. This removes the post-linear overshoot as well
as the growth phase. On the retained window:

#. :math:`\tau` is the integrated autocorrelation time with Sokal's automatic
   window :math:`M \ge 5\tau` [Sokal97]_.
#. The standard error comes from batch means [Flegal08]_ with blocks of at
   least :math:`4\tau` and at least ten blocks, so the block means are close to
   independent. A window with fewer than ten blocks has no error estimate.
#. Drift is the ordinary-least-squares slope of the block means. It is flagged
   when the change across the window exceeds ``saturation_drift_rel`` (10%) of
   the scale and the slope is more than two standard errors from zero.
#. Every species and the total must pass. The scale is
   :math:`\max(|\text{mean}|,\ 0.2\sum_s|\text{mean}_s|)`, so a total that
   cancels between ion and electron channels is judged against the channels.
#. The same verdict must already have held when the last 20% of the window was
   absent, with means that agree within two combined standard errors.

``Wphi`` and ``Wg`` are not stop gates: with a physical-time window the
flux drift test covers what they would guard, and they sat at their own
transients in the cases that never converged.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``status``
     - Meaning
   * - ``too_short``
     - less than ``saturation_t_min`` has run, or the window after the cut is
       shorter than 250 :math:`a/v_t`
   * - ``growing``
     - the quarter means of the whole trace keep rising, the last by more than
       50% and the one before by more than 20% (linear phase or slow saturation)
   * - ``quiescent``
     - the last quarter has decayed below 1% of the peak (linearly stable); the
       mean is not reported
   * - ``drifting``
     - the window mean is moving, per item 3
   * - ``intermittent``
     - the window holds fewer than ten blocks of at least :math:`4\tau` (so it is
       longer than :math:`40\tau`), or the relative SEM exceeds
       ``saturation_rel_sem`` (5%)
   * - ``unconfirmed``
     - passes now but failed the 80%-prefix check of item 5
   * - ``saturated``
     - all gates pass; ``mean`` and ``sem`` are the window mean and its batch-means
       standard error
   * - ``cap_reached:<status>``
     - ``t_max`` was reached without ``saturated``

A saturation verdict requires at least ``saturation_t_min`` of run time, which
by default is :math:`\min(300, 0.95\,t_{max})` :math:`a/v_t`. The shortest
averaging window is 250, shortened to :math:`t_{max}/4` for shorter runs.
A relative batch-means SEM no greater than 5% is one of the stop gates.

In the QA study of :ref:`turbulence-defaults`, changing the earliest verdict
time from 800 to 300 moved the stop from 801 to 481. The stopped mean differed
by 0.9% from the mean through time 1000. In 100 synthetic lognormal QA-like
traces (11% relative spread, correlation time 7.5), 97% of stopped means were
within 5% of the true mean at 300, and 99% at 800. At 15% spread and correlation
time 15, the corresponding fractions were 84% and 86%. One archived case,
B11, was declared saturated at 576 in the previous floor sensitivity study
and later increased its heat flux by about 40%.

Published studies use longer windows. The GX stellarator flux database of
Landreman et al. [Landreman25]_ discards :math:`t<150` and runs to 800
:math:`a/v_t`, CGYRO production runs use at least 500 :math:`a/c_s`, and GENE
averaging windows are of order 1000. The Oberparleiter et al. stopping rule
[Oberparleiter16]_ motivates using an error estimate to choose a stop time.

These are finite-sample safeguards, not a sequential-confidence guarantee. On
stationary synthetic traces the quoted SEM covers the true mean about 85% of
the time at two standard errors (nominal 95%), because the transient cut and the
verdict are chosen from the same data. The status is written as ``status`` under
``saturation`` in the summary JSON and printed by the executable, next to
``saturated``, ``mean``, ``sem``, ``rel_sem``, ``tau_ac`` and the window
``window_tmin``/``window_tmax``. A prepared simulation (``gkx.prepare``)
compiles a fixed length, so it refuses ``run_to = "saturation"`` unless given
``steps=N``.

Distributed state sharding
--------------------------

``TimeConfig.state_sharding = "auto"`` (or ``"ky"``/``"kx"``) partitions the
packed nonlinear state over several JAX devices; with one device it is ignored.
``"z"`` is rejected (the FFT-axis decomposition has not passed its identity
gate) and the sharded path refuses a non-default ``collision_operator``. Active
multi-device CPU sharding is skipped on macOS because XLA CPU FFT layouts can
abort. A speedup claim needs its own identity, transport-window and profiler
gates.

Nonlinear FFT bracket
---------------------

The :math:`E\times B` term is pseudospectral. By default
(``compressed_real_fft = true``) gradients come from the ``N_y/2+1``
non-negative-:math:`k_y` spectrum, matching the reference layout and minimizing
memory traffic. Electromagnetic runs stack ``J0*phi``, ``J0*apar`` and the
``bpar`` correction into one FFT batch.

*Limitation (#336).* The ``"grid"`` Laguerre bracket advects with the node-space
:math:`J_0\phi` and keeps the first ``Nl`` coefficients, while quasineutrality
uses the analytic :math:`J_\ell`. The retained energy is then conserved only to
about :math:`7\times10^{-8}` of the bilinear scale at ``Nl = Nm = 4``. Treat
it as a resolution diagnostic, converged in ``Nl`` (Mandell, Dorland &
Landreman 2018, section 4.1).

The ``ky`` layout contract
--------------------------

:mod:`gkx.core_ky_layout` owns every conversion between two layouts of the
``ky`` axis. ``full`` is the two-sided ``fftfreq`` order with ``Nky = Ny``, the
opt-out. ``half`` is the non-negative ``rfftfreq`` rows,
``Nyc = 1 + Ny // 2``; GKX evolves it by default, as GX, stella and GS2 do, and uses it for
restarts, NetCDF output, spectra and snapshots. A real field obeys
:math:`F(-k_y, -k_x, z) = F^{*}(k_y, k_x, z)`. Three rules:

- ``Nyc`` does not determine ``Ny``: widening takes ``ny_full`` explicitly.
- Row 0, and row ``Ny/2`` for even ``Ny``, are self-conjugate:
  :math:`F(k_x) = F^{*}(-k_x)` within the row. Storing ``ky >= 0`` does not
  enforce it; operators that write those rows call
  ``symmetrize_self_conjugate_rows``.
- Reductions of quantities even in :math:`k_y` use
  ``ky_row_weights`` (2 on paired rows, 1 on self-conjugate rows), never a
  blanket factor of two, which over-counts the Nyquist row. A flux on that row
  vanishes for a real field, and two-thirds dealiasing zeroes it anyway.

``[grid] ky_layout = "half"`` is the default; ``"full"`` is the opt-out. On
Cyclone at ``24x24x24`` to ``64x64x24`` the two layouts agree to 2e-16 (x64) and
2e-7 (float32) in the nonlinear diagnostics, with even and odd ``Nyc``, with
``state_sharding = "ky"`` on four forced CPU devices, and bitwise in the
heat-flux window value and gradient; ``"half"`` runs the window gradient in 0.68
(CPU) to 0.72 (GPU) of the two-sided time (:doc:`performance`).

Equilibrium-flow shearing coordinates
-------------------------------------

``[physics] exb_shear`` is the equilibrium :math:`E\times B` shearing rate
:math:`\gamma_E` in :math:`v_{ti}/a`, with the GX ``g_exb`` convention: a wave
follows :math:`k_x^*(t) = k_x(0) - k_y\gamma_E t`. The default 0
leaves the run on the unsheared integrators and costs nothing.
:func:`gkx.operators.nonlinear.projection.advance_shearing_coordinates`
does the update. When the displacement crosses half a radial cell the state
moves to the nearest :math:`k_x`, the sub-cell residual is kept in the
wavenumber and the phase :math:`\exp(i\,\delta k_x x)` (the corrected remap of
[McMillan19]_), and modes leaving the two-thirds band are zeroed. The residual
:math:`k_x^*` enters the field solve, the gyroaverages, the drifts and the
nonlinear bracket at every Runge--Kutta stage, so the discrete remap is the only
approximation. The remap is piecewise constant with a stopped tangent;
wavenumbers and phases stay differentiable between remaps, so the heat flux has
a gradient with respect to ``exb_shear``. Non-twist tubes are refused. There is no
parallel-velocity-gradient drive [Schekochihin12]_ [Ball19]_ (GX carries none
either). Shear is expected to decorrelate turbulence once the shearing rate exceeds
the instability rate [Biglari90]_ [Waltz95]_.

A sheared deck needs ``physics.nonlinear = true``. Set ``terms.nonlinear = 0`` for
the linear time-dependent (Floquet) problem. The run uses rk2, rk3 or imex (any
other ``[time] method`` runs rk3), goes to ``t_max`` rather than to saturation,
and records time and heat flux only; it runs on one device and refuses
``collision_split``. A restart (``[output] restart``) loads the saved state and
restarts the shearing time at 0, as GX does. The same integrators are available
as ``integrate_nonlinear_sheared`` and ``integrate_nonlinear_sheared_transport``.
Treatment effects are judged with ``matched_nonlinear_transport_report``, not by
comparing two chaotic traces.

Two practical limits. Shear moves every mode toward larger :math:`|k_x|`, so a
sheared run needs a wider :math:`k_x` extent than the unsheared one (Cyclone at
``gamma_E = 0.05``: ``Nx = 64`` stays dead from noise, ``Nx >= 128`` ignites). And
once ``gamma_E`` exceeds roughly a third of the linear growth rate, a run from
noise may not ignite within ``t_max``: the Floquet modes are linearly stable and
the turbulence is sustained only nonlinearly. Start from a saturated unsheared
state instead (restart a ``gamma_E = 0`` run).

.. figure:: _static/flow_shear.png
   :alt: Cyclone ion heat flux against constant shearing rate for GKX and GX at
         nx = 192 and 64, and against the peak shear of a four-period zonal flow
         for two seeds
   :width: 100%

   On Cyclone at ``nx = 192`` the heat flux falls to 7% of its unsheared value
   at :math:`\gamma_E = 0.2\,v_t/a`, against 6% in GX; a four-period imposed
   zonal flow (below) of peak shear 0.2 halves it
   (``docs/figures/flow_shear.py``).

Imposed zonal flow
------------------

``[physics] zonal_flow`` adds a static, flux-surface-constant potential
:math:`\phi_{ext}(x)` (:math:`k_y=0`) to :math:`\phi` in the nonlinear
:math:`E\times B` bracket and nowhere else: it advects :math:`g` but is not part of
the field solve, the linear terms or the diagnostics. It works on every
unsharded nonlinear route; the default (empty) adds nothing. A list gives cosine
amplitudes :math:`a_n` of :math:`\phi_{ext}=\sum_n a_n\cos(2\pi n x/L_x)`. A text
file path gives two columns, :math:`x` in :math:`\rho_{ref}` across the box and
:math:`\phi_{ext}`; it is interpolated linearly, treated as periodic over the
box the grid has (:math:`2\pi/\Delta k_x`, which the linked boundary may adjust)
and projected on the grid's :math:`k_x` harmonics. Make the profile periodic
before passing it. Its mean is dropped, since a uniform flow is a Doppler
shift. From Python, assign a list or an array (an ``(N, 2)`` array is a
profile) to ``physics.zonal_flow``, or set ``params.zonal_flow`` to the
coefficients of :func:`gkx.operators.nonlinear.rhs.zonal_flow_modes`.

Units are those of the bracket: :math:`\phi` is :math:`(e\phi/T_{ref})(a/\rho_{ref})`,
:math:`x` and :math:`y` are in :math:`\rho_{ref}`, time in :math:`a/v_t`. A mode
:math:`g\propto e^{ik_y y}` is advected as :math:`\partial_t g=-i k_y V_y(x) g`
with :math:`V_y=\partial_x\phi_{ext}` (gyroaveraged by :math:`J_0` at each flow
harmonic; times ``kxfac`` for non-Cyclone normalisations), and the equivalent local
shearing rate is :math:`\gamma_E(x)=\partial_x V_y=\partial_x^2\phi_{ext}`, with
the sign of ``exb_shear``: a packet at :math:`x_0` acquires
:math:`k_x^*=-k_y\gamma_E(x_0)t`. This is a prescribed profile, so it does not
evolve under the turbulent Reynolds stress; keep :math:`L_x` an integer number of
flow wavelengths and read the result as the response to a frozen flow.

Choosing the input, and where the flow comes from
-------------------------------------------------

A uniform radial electric field is a Doppler shift :math:`k_y V_E` in a flux
tube and changes no flux, so only the shear acts. Use ``exb_shear`` when the flow
varies slowly across the box: the shearing rate then has one value, and a box of
a few hundred :math:`\rho_{ref}` sees a linear :math:`V_E(x)`. Use
``zonal_flow`` when the flow changes over a width comparable to the box (a few
periods across it, or sign changes), where one shearing rate is a poor model.
Neither includes the parallel-velocity-gradient drive, ``zonal_flow`` is frozen
rather than evolved with the turbulence, and a sheared run records the heat flux
only.

For a neoclassical field from DKX, take :math:`E_r(r)` on a smoothed radial fit
(ambipolar roots can switch branch, so check the sensitivity to the fit) and
form :math:`\gamma_E` from its radial derivative in the units above. Whether the
Hahm-Burrell term :math:`(1-\hat s)E_r/r` belongs in the shearing rate in GKX's
flux-tube coordinates is not settled here, and no value is claimed for it.

.. _end-damping:

Parallel boundary and end damping
---------------------------------

A linked (twist-and-shift) chain is a finite piece of the infinite ballooning
line. Its spectral :math:`z` derivative is periodic over the chain, so what
streams out of one end would re-enter at the other. GKX absorbs it in a layer
at each end of every non-zonal chain:

.. math::

   \partial_t g \;\mathrel{+}= -\nu_{end}\, d(z)\, g, \qquad
   d = 1 - \frac{2x^2}{1 + x^4},\quad x = \frac{\text{distance from the chain end}}{L_w},

with :math:`L_w` = ``damp_ends_widthfrac`` (0.125) of the chain. The damped
quantity is the evolved :math:`g`, as in GX v2 (GX pull request 77); the fields
follow from :math:`g`, so :math:`h` decays with it.

Contract. :math:`\nu_{end}` is a rate in :math:`v_{ti}/a` units and the
same on every route: time integration (any step, fixed or adaptive), Krylov,
eigen, shift-invert and nonlinear. No timestep enters. ``[time]
damp_ends_rate`` sets it. The default is

.. math::

   \nu_{end} = C\,\frac{\max_s v_{ts}\,|\hat b\cdot\nabla z|}{w\,L_z},\qquad C = 30,

that is, 30 e-folds per thermal transit of the fastest kinetic species across a
layer of one segment (:math:`L_z` is the stored :math:`z` extent). On a chain of
:math:`n` links the layer is :math:`n` times longer and holds :math:`30n`
e-folds per transit; a rate divided by :math:`n` per chain moved the nonlinear
Cyclone heat flux by less than its seed scatter, and the single-link chains,
which set the explicit step, are the same either way. Each run
prints the rate it uses (``end damping: rate ...``). A deck that sets only the
legacy ``damp_ends_amp`` is refused.

Why a rate. GX applies ``damp_ends_amp/dt`` (before February 2023,
:math:`5 v_{max}/L`). Read as a rate, :math:`A/\Delta t` makes a timestep-free
eigenvalue depend on a step it does not have. GS2 [KRT95]_ and stella [BPL19]_
need no absorber (upwinded implicit streaming sets :math:`h = 0` for incoming
particles); GENE truncates the :math:`k_x` connection and uses parallel
hyperdiffusion [PDJ10]_. A Hermite basis does not separate :math:`v_\parallel`
directions, so GKX keeps GX's layer and fixes only its units.
A GX nonlinear run applies :math:`A/\Delta t` at its own step, so matching it
means setting ``damp_ends_rate`` to :math:`A/\Delta t_{GX}`. Match the same
absorbing-layer policy before comparing transport.

Why :math:`g`. Damping :math:`h = (I + PQ)\,g` instead, with :math:`Q` the
field solve and :math:`P` the :math:`(Z/T)J_l\phi` term, has the eigenvalues
:math:`-\nu_{end}d\,(1 + QP)` at each damped point (derived here). Electrostatically

.. math::

   1 + QP = \frac{\tau_e + \sum_s Z_s^2 n_s/T_s}
                  {\tau_e + \sum_s Z_s^2 n_s/T_s\,(1 - \Gamma_{0s})},

at most 2 with adiabatic electrons (:math:`\tau_e = 1`) but about
:math:`2/b_i` with kinetic ones, where only the ion polarization is left in
the denominator; the :math:`A_\parallel` direction is instead weakened by
:math:`k_\perp^2/(k_\perp^2 + \tfrac{\beta}{2}\sum_s Z_s^2 n_s\Gamma_{0s}/m_s)`.
On the kinetic-electron Cyclone deck of example 05 (uniform :math:`(4, 48)`,
:math:`\nu_{end} = 199`) an :math:`h` layer has the radius :math:`7.4\times10^4`,
372 times :math:`\nu_{end}` and 47 times the streaming radius 1589, and
on a 4x4x8 cut of it the :math:`A_\parallel` direction is damped at only
0.16 of :math:`\nu_{end}` (0.002 at :math:`\beta = 0.01`). The :math:`g` layer has the eigenvalues
:math:`-\nu_{end}d` exactly, with no field gain. The explicit nonlinear
steppers bound the step by the Arnoldi radius of streaming plus the layer when
twice the rate reaches the analytic streaming bound (1576 on that deck when
forced); below that a layer slower than streaming only lowers the radius.

Vary the end-damping rate and parallel domain together when checking a linked
boundary. Report the rate, width and timestep policy in cross-code comparisons.
An absorbing layer is a numerical regularization and its influence must be
separated from collisional and collisionless damping.

.. [KRT95] M. Kotschenreuther, G. Rewoldt, W. M. Tang, Comput. Phys. Commun. 88, 128 (1995).
.. [BPL19] M. Barnes, F. I. Parra, M. Landreman, J. Comput. Phys. 391, 365 (2019).
.. [PDJ10] M. J. Pueschel, T. Dannert, F. Jenko, Comput. Phys. Commun. 181, 1428 (2010).

.. _open-boundary:

Open field-line ends
--------------------

``boundary = "open"`` ends a zero-shear field line at two absorbing walls. A
Fourier :math:`z` cannot represent an end, and an absorbing layer is not one: its
loss time is set by the layer, not by the transit. GKX instead streams along
characteristics. With :math:`H` the non-adiabatic moments (:math:`G` plus the
gyroaveraged field terms on :math:`m = 0, 1`), streaming is
:math:`\partial_t G = -k_\parallel v_t A\,\partial_z H` with :math:`A` the
truncated Hermite ladder, :math:`A_{m,m+1} = \sqrt{m+1}`. :math:`A` is the
Jacobi matrix of the Hermite polynomials, so :math:`A = V\,\mathrm{diag}(x_k)\,V^T`
with :math:`x_k` the :math:`N_m` Gauss-Hermite nodes [GW69]_, and
:math:`W = V^T H` is :math:`h` at the discrete velocities :math:`x_k`, each moving
at :math:`k_\parallel v_t x_k`. Each :math:`W_k` gets the third-order
upwind-biased difference; ghost cells on its inflow side hold :math:`h = 0`,
on its outflow side a quadratic extrapolation (second-order one-sided upwind at
the last point). Incoming :math:`h = 0` is GS2's default end condition
(``nonad_zero``): particles enter in Boltzmann equilibrium with the wall
potential, :math:`g = -Ze J_0\phi F_0/T`, and nothing enters where
:math:`\phi = 0`; stella zeroes the incoming :math:`g` instead [BPL19]_. The :math:`N_z` points are cell centres; the walls are
half a cell outside, :math:`L = N_z\,\Delta z`. Laguerre index and species are
spectators. No end damping is applied.

What it is. For free streaming the result is exact outflow up to the
discretization: a uniform Maxwellian keeps
:math:`N(t)/N_0 = \mathrm{erf}(a) - (1 - e^{-a^2})/(a\sqrt\pi)`,
:math:`a = L/(\sqrt 2\,k_\parallel v_t t)`, which :math:`N_m` moments reproduce
as the :math:`N_m`-point Gauss-Hermite rule (error :math:`\propto 1/N_m`, from the
kink of :math:`|v|`); a smooth pulse crossing the wall converges at third
order in :math:`\Delta z`, a jump at the wall at first order; nothing returns.
The free energy :math:`\sum|G|^2/2 + \sum Q|\phi|^2/2` of the continuous
problem can only decrease, by the wall flux
:math:`-\tfrac12 k_\parallel v_t \sum_k x_k |W_k|^2` over the outgoing nodes.
The discrete operator has every eigenvalue in the left half-plane but is not a
contraction in the plain grid norm (numerical abscissa :math:`0.04/\Delta z`,
on the last outflow points); the tests see the free energy fall at every step.
The CFL controller takes the peak of the stencil's symbol,
:math:`1.5/\Delta z`, in place of the spectral :math:`\pi/\Delta z`.

What it is not. The absorbing wall keeps :math:`h` of the incoming velocities
zero; the background is a Maxwellian (:math:`\delta f`).
That is the linear response of an open flux tube in the collisional,
gas-dynamic regime: no Pastukhov potential, no loss-cone modes. The condition is
not transparent to collective waves: against the same run on a three-times
longer line, an ion-acoustic pulse with Boltzmann electrons
(:math:`T_i/T_e = 0.1`) returns 0.26 to 0.34 of its amplitude, converged in
:math:`N_z` and :math:`N_m`. Zeroing the incoming :math:`g` instead returns the
same to 0.01, so this is the wall, not the discretization: a :math:`\delta f`
Maxwellian at rest with Boltzmann electrons has no presheath flow and no Bohm
condition, and the wall is not a sheath. Boltzmann electrons on an open line
are described below.
Refused on ``open``: nonzero shear and non-twisting tubes, :math:`|k_z|`
hypercollisions and the reflectionless Hermite closure, implicit and IMEX
streaming and their preconditioners, sharded and parallel routes; a deck is
also refused electromagnetic fields. Conducting-sheath walls follow the
logical-sheath idea [PPBC93]_ as used in gyrokinetic open-field-line codes
[SHSH17]_, gyromoment sheath conditions [FMR24]_ and moment-basis kinetic
boundary conditions [ODHU15]_.

Conducting sheath. ``grid.open_wall = "sheath"`` replaces the absorbing wall by
the linearised logical sheath [PPBC93]_ [SHSH17]_ (Sec. 3, grounded wall): an
electron leaving with :math:`m_e v_\parallel^2/2 < e(\phi_{sh}-\phi_w)` is
reflected, a faster one and every ion are absorbed, and :math:`\phi_{sh}` is
the potential of the field solve at the wall. Linearised about the floating
drop :math:`\Lambda = e\phi_{sh}/T_e
= \tfrac12\ln[m_i/(2\pi m_e(1+T_i/T_e))]` (Bohm ion flux equal to the
one-sided Maxwellian electron flux [Shi17t]_ eqs. E.21-E.22, [GRCF22]_ eqs.
61-62; ``grid.sheath_lambda`` overrides it), with cutoff
:math:`x_c=\sqrt{2\Lambda}` in units of :math:`v_{te}`, the incoming electron
:math:`g` (derived here) is

.. math::

   g_{in}(x) = \theta(|x|)\, g_{out}(-x)
   + F_0(x_c)\,\frac{e\,\delta\phi_{sh}}{T_e\,x_c}\,\delta(|x| - x_c),

reflection below the cutoff plus the shift of the cutoff by
:math:`\delta\phi_{sh}`; ions come in with :math:`g = 0`. The condition is on
:math:`g=\delta f`, the linearisation of the full-:math:`f` rule: written on
:math:`h` it would count the sheath conductance twice. At the nodes it is a
reflection matrix plus a source. :math:`\theta_k` is 1 below the cutoff, 0
above, and fractional on the node it falls in, chosen so the nodes absorb
exactly the continuous flux :math:`e^{-\Lambda}/\sqrt{2\pi}` of an outgoing
Maxwellian (the flux-weighted partial cell of [SHSH17]_ eq. 3.1); the source is
shared linearly between the two nodes around :math:`x_c`, so its density and
flux are exact (:func:`gkx.operators.linear.open_boundary.sheath_nodes`). How
much of the source is reflected at the other wall then depends on where
:math:`x_c` falls between two nodes, which changes with :math:`N_m`. Without
electron collisions the rates and fluxes this source drives need not converge in
:math:`N_m`, and the run warns; linear and nonlinear runs use the same wall.
Collisions reduce the scatter in the cases tried here but do not guarantee
convergence: compare several :math:`N_m` and :math:`N_z`. The electron flux to a wall from a perturbed Maxwellian is then
:math:`\Gamma_0[\delta n/n + (\Lambda+\tfrac12)\delta T_e/T_e - e\delta\phi/T_e]`
([Shi17t]_ eq. E.23): exact in :math:`\delta n` and :math:`\delta\phi`, and in
:math:`\delta T_e` a Gauss-Hermite rule of a cut distribution (3% at
:math:`N_m=16`, 0.06% at 256). Reflection keeps the free energy; absorption
removes it; the :math:`\delta\phi_{sh}` terms inject it, at a rate of order
:math:`\Gamma_0|e\delta\phi_{sh}/T_e|^2` with :math:`\Gamma_0` the electron
loss flux.

Ions come in with :math:`g = 0`. A Bohm closure, ions leaving at
:math:`\delta\Gamma_i = c_s'\,\delta n_i` ([Shi17t]_ eq. E.24) so that the
electron :math:`\delta n_e` term of eq. E.23 cancels (eq. E.26), does not fit
this background: a Maxwellian at rest has no flow :math:`u_0 = c_s'`, so
:math:`u_0\,\delta n_i` has no counterpart in the bulk and could only be imposed
on the incoming nodes. As a reflection :math:`g_{in}(x) = r\,g_{out}(-x)` giving
an outgoing Maxwellian the flux :math:`c_s'` times the wall density it needs
:math:`r=-0.61` at :math:`T_i/T_e=0.1`, which drops the ion density at the wall
to 0.19 of the bulk, so :math:`\delta n_i \ne \delta n_e` there and the
cancellation fails; against the bulk density it needs :math:`r=-7.3`, which
injects free energy (:math:`|r|>1`) and drives a wall instability. Both were
run (derived and measured here, not committed): the first moves the
sheath-interchange rates below further from eq. E.39, the second grows at a
:math:`k`-independent rate. The Bohm flux belongs to a flowing, full-:math:`f`
background, as in the logical-sheath codes [PPBC93]_ [SHSH17]_.

Checks: electrons below the cutoff come back with their number and parallel
energy (to 1e-4), faster ones leave. Flute interchange closes its current
through the sheath and follows the sheath-interchange relation [Shi17t]_ eq.
E.39, :math:`\gamma^2k_\perp^2\rho_s^2 + \gamma\omega_t - \gamma_I^2k_\perp^2\rho_s^2 = 0`,
:math:`\omega_t = 2c_s'/L`, where its assumptions hold: Maxwellian electrons at
the sheath (eq. E.19) and ions too slow to carry current (text above eq. E.32).
On a line :math:`10\pi` long with :math:`m_i/m_e=1836` and electron collisions
:math:`\nu_e=100` it grows at 0.553 and 0.253 against 0.606 and 0.250 at
:math:`k_y\rho_s = 0.5, 0.25`, within 10% for :math:`N_m=8`-32 and
:math:`N_z=8`-16. Collisionless electrons on a :math:`2\pi` line
(:math:`m_i/m_e=100`, :math:`\omega_t = 1.06`, above the rate) grow 1.2-2 times
faster than eq. E.39: their cut distribution is not the Maxwellian of eq. E.23.
The conducting-wall mode [BRT91]_ (electron temperature gradient, no curvature)
grows only with the sheath; absorbing walls damp both. With electron collisions
:math:`\nu_e=3` (Dougherty) it grows at 2.91, 2.63, 2.78, 2.68, 2.75 at
:math:`N_m=16, 24, 32, 48, 64` (:math:`N_l=2`, :math:`N_z=16`) and at 2.85, 2.78,
2.75 at :math:`N_z=8, 16, 32` (:math:`N_m=32`). Without collisions its rate did
not converge over :math:`N_m=16`-96: it moves between 0.57 and 1.67 at
:math:`N_z=8`. Kinetic electrons make
explicit steps :math:`v_{te}/v_{ti}` shorter, and at low :math:`k_\perp\rho_s`
an open wall shorter still: it discharges the polarization charge of its last
cell at :math:`C\sum_s n_sZ_s^2v_{ts}/T_s \big/ (\Delta z\,k_\perp^2\sum_i n_im_i)`
(Arnoldi: :math:`C=1.05`-1.23 over :math:`m_i/m_e=25`-1836,
:math:`T_i/T_e=0.03`-3; derived here as the cell-scale analogue of the sheath term of eq. E.39),
which the CFL bound includes with :math:`C=1.3`, so open decks need no hand-set
step. Not a sheath-resolved or full-:math:`f` model: the linear response of
an open flux tube about a floating wall on a Maxwellian background, with its
loss balanced by an implicit source. No Pastukhov potential, no loss-cone
modes, no Boltzmann-electron sheath current.
:func:`gkx.operators.linear.open_boundary.wall_fluxes` gives the particle,
energy and free-energy flux through each wall (a function of the state, not yet a
run output).

Turbulence on an open mirror line. ``benchmarks/cases/open_mirror_nonlinear.toml``
is the ITG mirror cell of ``examples/15_mirror/case_nonlinear.toml`` ended at sheath
walls beyond the throats (:math:`z=\pm1.25\pi`, :math:`B_{wall}=3.56B_0`), with
kinetic electrons. The open ends slow the box-scale flute, the interchange of a
simple mirror, but do not stabilise it. Linear rates of the deck (:math:`v_{ti}/a`;
:math:`m_i/m_e=100`, :math:`k_x=0`, :math:`N_l=4`, :math:`N_z=24`, ``D_hyper = 0.05``
on the 32x32 box). They come from ``Nx = 1`` runs, shifted to the hyperdiffusion of that
box (at most 0.001), and are the rightmost eigenvalue of the linear operator, except the
row at 0.6, which holds settled time fits:

.. csv-table::
   :header: ":math:`k_y\rho_i`", "walls", ":math:`N_m=8` (deck)", "16", "24", "32", "40", "48"

   "0.2 (flute)", "sheath", "0.016", "0.060", "0.062", "0.069", "0.074", "0.071"
   "0.2 (flute)", "absorbing", "0.048", "0.078", "0.085", "", "", ""
   "0.4", "sheath", "0.117", "0.088", "0.056", "", "", ""
   "0.6 (ITG)", "sheath", "0.202", "0.180", "0.158", "0.157", "", "0.157"
   "0.8 (ITG)", "sheath", "0.226", "0.207", "0.191", "", "", ""

In the periodic cell (:math:`z=\pm\pi`, :math:`N_m=8`) the flute grows at 0.36. At
fixed :math:`N_z=24` the ITG rate at :math:`k_y\rho_i=0.6` varies by 0.6% over
:math:`N_m=24`-48, and at the deck's :math:`N_m=8` it is 29% above :math:`N_m=48`. The
flute is far too slow at :math:`N_m=8` and not converged within 5% over
:math:`N_m=32`-48. At fixed :math:`N_m=16` it rises from 0.0597 at :math:`N_z=24` to
0.0720 at 48. At :math:`m_i/m_e=25` and 400 it grows at 0.031 and 0.011
(:math:`N_m=8`). At :math:`m_i/m_e=25` it grows out of the turbulence after a plateau.
At :math:`m_i/m_e=100` the deck (32x32x24, :math:`(4, 8)`) is
statistically steady but not converged in parallel resolution. Means over
:math:`t = 300` to the end of each run, in gyro-Bohm units, with the standard error
from the autocorrelation time; :math:`Q` is :math:`Q_i + Q_e`:

=====================  ============  =============  ===========  ============  ==========
:math:`(N_m, N_z)`     seed          :math:`Q`      :math:`Q_i`  :math:`Q_e`   :math:`\Gamma_i`
=====================  ============  =============  ===========  ============  ==========
(8, 24)                22, 7, 1-3    11.2-11.6      10.6-11.0    0.62-0.65     0.36-0.38
(8, 24)                11            7.4 +- 0.2
(12, 24)               22            11.5 +- 0.9    10.1 +- 1.0  0.49          0.32
(12, 24)               7             12.5 +- 0.9    12.0 +- 0.9  0.57          0.37
(8, 32)                22            13.2 +- 0.2    11.8 +- 0.4  1.19          0.64
(8, 32)                7             16.1 +- 0.5    14.6 +- 0.4  1.55          0.81
=====================  ============  =============  ===========  ============  ==========

Each run reaches :math:`t = 400`-480 on one A100 (2.9 to 4.6 million steps). At
:math:`N_z=24` five of six seeds agree to 2% and the sixth stays in a low state
with less of the potential in the box-scale flute; that agreement measures the seed
spread at this resolution only. :math:`N_m=12` changes :math:`Q` by less than 10%,
but the :math:`k_y\rho_i=0.2` flute arrives in bursts. :math:`N_z=32` raises
:math:`Q` by 17% and 43% on two seeds, doubles :math:`Q_e` and :math:`\Gamma_i`,
and puts 5-10 times more of :math:`W_\phi` in the flute. That is the direction of its
linear rate, which 24 cells between the walls make too slow (0.016, 0.020, 0.023,
0.023 at :math:`N_z=24, 32, 48, 64`, :math:`N_m=8`), so the deck's flux is not a
reference value. A converged number needs :math:`N_z=48` (about 15 A100-hours per
seed to :math:`t = 400`), at least three seeds at each of :math:`N_z=32` and 48,
and the :math:`N_m` step at the converged :math:`N_z`, roughly 100-150 A100-hours.
The free-energy budget closes (step residual below :math:`10^{-3}` of the drive):
at :math:`N_z=24` the walls take 74-77% of the energy the gradient injects, ion
collisions 21-22% and the hyperdiffusion 2-3%; hypercollisions take none. No
published simulation of this configuration exists to compare with; the mirror
gyrokinetic and sheath-interchange simulations in the literature are global and
source-driven.

Boltzmann species on an open line. Parallel force balance fixes a Boltzmann
density only up to one constant per field line,
:math:`\delta n_e/n_0 = e(\phi - C)/T_e`. On a closed surface :math:`C` is the
flux-surface average. On an open line it is set by the electrons of that line.
Linearised (derived here; the sheath closure of the electron continuity
equation in [Shi17t]_ eqs. E.29-E.33): the sheath electron flux
:math:`\Gamma_e\propto n\,e^{-e\phi_{sh}/T_e}` at a grounded wall changes by
:math:`-\Gamma_0 eC/T_e`, so :math:`\epsilon = \langle\phi\rangle - C`, the
electron content of the line, obeys
:math:`d\epsilon/dt = \omega_t(\langle\phi\rangle - \epsilon)` with
:math:`\omega_t = 2c_s/L`, :math:`L = B_{wall}\int dl/B` and
:math:`\langle\cdot\rangle` the :math:`dl/B` average along the line. This drops
the perturbation of the ion flux to the wall (ions too slow to carry current, as
above [Shi17t]_ eq. E.32) and the :math:`E\times B` advection of the line content
between modes. It is one more variable per :math:`(k_x, k_y)`, and the algebraic
field solve has only its two limits, neither of which holds nonlinearly.
:math:`C = 0` (:math:`\omega\ll\omega_t`, what GKX applies) lets the electrons
short out the zonal flow, the response with which streamer-like structures "form
and grow indefinitely" [HBDCS93]_. :math:`C = \langle\phi\rangle`
(:math:`\omega\gg\omega_t`) keeps the zonal flow but drops the sheath current
that ties a line to its walls, which damps a flute at
:math:`(2c_s/L)/(k_y\rho_s)^2` ([AUK12]_ eq. 3), most at the box scale. The same
holds for Boltzmann ions. Nonlinear runs on an open line therefore refuse a
Boltzmann species, on every route; kinetic electrons with
``open_wall = "sheath"`` carry the sheath current themselves.
Measured on the ITG mirror cell of ``examples/15_mirror/case_nonlinear.toml``
ended at walls beyond the throats (:math:`z = \pm 1.25\pi`, 32x32x24,
:math:`(4, 8)`; heat flux in gyro-Bohm units). With Boltzmann electrons and
:math:`C = 0` the flux reaches 2600-5900 over :math:`t = 240`-400, carried by the
lowest :math:`k_y`, and 90-480 in a box twice as wide. With
:math:`C = \langle\phi\rangle` imposed in the field solve it is 86-94 with 95%
of :math:`\phi` in one :math:`k_\parallel = 0` flute at the lowest :math:`k_y`,
while another seed stays at 4-10 for 100 time units first. Kinetic electrons
(:math:`m_i/m_e = 25`) between absorbing walls let that flute grow from
:math:`t\approx 110`. With sheath walls the flux holds at 1.1-2.5 over
:math:`t = 120`-216 (two seeds), but the same flute then grows at about 0.024
:math:`v_{ti}/a` and the flux passes 1000 by :math:`t = 376`; at :math:`N_m = 12`
the plateau is 0.2-0.5. Here :math:`\omega_t = 0.16` and the sheath damping of
the :math:`k_y\rho_i = 0.2` flute is 4.0 :math:`v_{ti}/a`: the sheath delays the
interchange of this simple mirror and does not hold it at this resolution and
mass ratio of 25; the deck above, at :math:`m_i/m_e = 100`, is steady at
:math:`N_z=24` but not converged in :math:`N_z`.

Absorbing walls at low :math:`k_\perp`. With any number of kinetic species and
the electrostatic field solve, quasineutrality makes
:math:`dW/dt = \mathrm{Re}\sum_s T_s\int h_s^*\,\partial_t g_s/F_{0s}`, so the
streaming part of :math:`dW/dt` is minus the outgoing flux of
:math:`T|h|^2/2F_0` (derived here): incoming :math:`h = 0` injects nothing.
On the conducting-wall case without electron collisions (:math:`a/L_{Te} = 10`,
:math:`N_m = 16` unless given) between absorbing walls the rightmost eigenvalue of
the operator is :math:`-0.141` to :math:`-0.140\,v_{ti}/a`
from :math:`k_y\rho_s = 0.5` down to 0.02, with or without gradients, for
:math:`m_i/m_e = 25` to 400 and :math:`N_l = 1` to 4. It is the outflow of the
slowest ion node: it scales as :math:`1/L` and tends to zero as :math:`N_m`
grows (:math:`-0.18, -0.14, -0.11` at :math:`N_m = 8, 16, 32`), the continuous
outflow being algebraic. Zeroing the incoming :math:`g` instead injects
:math:`T|\chi|^2F_0|v_\parallel|/2` and in this case grows at 2.5, 9.4 and 41
at :math:`k_y\rho_s = 0.5, 0.16, 0.02`. The stiff eigenvalue is the wall
discharge, :math:`\approx -65\,v_{ti}/a\,(k_y\rho_s)^{-2}` below :math:`k_y\rho_s = 0.25` (:math:`N_z = 8`); it bounds
explicit steps. A time-trace fit of these damped runs can report a positive
rate (0.35 at :math:`k_y\rho_s = 0.16`, 0.51 at 0.079) from a rising stretch of
a beat between the damped modes; the run then warns that the fit is not settled.

With electron collisions :math:`\nu_e=3` (Dougherty, the sheath deck of example 17) the
rightmost eigenvalue between absorbing walls is :math:`-0.110\,v_{ti}/a` at
:math:`N_m=32`, and :math:`-0.141` to :math:`-0.095` over :math:`N_m=16`-48.

Open mirror. On the paraxial mirror with walls beyond the throats the line keeps
the trapped fraction of a midplane launch, :math:`\sqrt{1-B(z)/B_{max}}`
averaged over it: 0.857 at :math:`t=20` against 0.861 from the orbits
(:math:`R=4`, :math:`(N_l,N_m)=(4,32)`). The mirror force acts through the
Hermite-Laguerre coupling, so a truncated basis traps only approximately: the
kept fraction then falls by about 0.2% per unit time (0.795 at :math:`t=20` with
:math:`N_m=16`). With the sheath the electrons it reflects stay as well (0.948
against 0.962 from the orbits).

.. [GW69] G. H. Golub, J. H. Welsch, Math. Comp. 23, 221 (1969).
.. [PPBC93] S. E. Parker, R. J. Procassini, C. K. Birdsall, B. I. Cohen, J. Comput. Phys. 104, 41 (1993), doi:10.1006/jcph.1993.1005.
.. [SHSH17] E. L. Shi, G. W. Hammett, T. Stoltzfus-Dueck, A. Hakim, J. Plasma Phys. 83, 905830304 (2017), doi:10.1017/S002237781700037X; arXiv:1702.03052.
.. [FMR24] B. J. Frei, J. Mencke, P. Ricci, Phys. Plasmas 31, 012301 (2024), doi:10.1063/5.0167997; arXiv:2307.04562.
.. [Shi17t] E. L. Shi, PhD thesis, Princeton University (2017); arXiv:1708.07283.
.. [GRCF22] M. Giacomin, P. Ricci, A. Coroado et al., J. Comput. Phys. 463, 111294 (2022); arXiv:2112.03573.
.. [HBDCS93] G. W. Hammett, M. A. Beer, W. Dorland, S. C. Cowley, S. A. Smith, Plasma Phys. Control. Fusion 35, 973 (1993).
.. [AUK12] J. R. Angus, M. V. Umansky, S. I. Krasheninnikov, Phys. Rev. Lett. 108, 215002 (2012).
.. [BRT91] H. L. Berk, D. D. Ryutov, Yu. A. Tsidulko, Phys. Fluids B 3, 1346 (1991).
.. [ODHU15] J. T. Omotani, B. D. Dudson, E. Havlickova, M. Umansky, J. Nucl. Mater., doi:10.1016/j.jnucmat.2014.10.040 (2015); arXiv:1405.6236.

De-aliasing and hyperdiffusion
------------------------------

Nonlinear brackets use the standard ``2/3`` de-alias mask, stored on the
spectral grid and applied inside the bracket. Perpendicular hyperdiffusion
(``D_hyper``, ``p_hyper_kperp`` and the ``hyperdiffusion`` term weight; see
:doc:`operators`) is available as scale-selective damping and is off by
default. :math:`k_{\perp,\max}` is taken from the full grid's dealiased corner,
also when a linear run keeps only a subset of ``ky`` rows.


Linear solver options
---------------------

- Combined ``ky`` scans: ``gkx.runtime.run_runtime_scan(..., batch_ky=True)``
  (CLI ``--batch-ky``, or ``[parallel] strategy = "combined_ky"``) integrates
  every ``ky`` of a time-integration scan as one state in one compiled pass.
- Implicit preconditioners (``implicit_preconditioner``): ``"auto"``,
  ``"diag"``/``"physics"``/``"block"``, ``"damping"``, ``"pas"``,
  ``"pas-coarse"``, ``"hermite-line"``, ``"hermite-line-coarse"``,
  ``"pr3-cm"``, ``"identity"``. The diagonal inverts collisions and the
  *z*-local drift;
  ``"hermite-line"`` inverts streaming exactly but the rest of the diagonal
  (drift, collisions) only through its mean along the line, the whole chain on
  a linked boundary. ``"auto"`` is a heuristic: it takes the line when
  :math:`\max v_{th} |k_\parallel| \lambda_{N_m} > \max |D - \langle D \rangle|`,
  with :math:`D` the diagonal, :math:`\langle D\rangle` the mean the line uses
  and :math:`\lambda_{N_m}` the largest root of the Hermite polynomial
  :math:`He_{N_m}` (the spectral radius of the streaming ladder; 12.7 at
  :math:`N_m` = 48), and the diagonal otherwise. Both sides scale with ``dt``,
  so the choice does not depend on it, although the faster preconditioner can:
  on the stellarator deck at production resolution the diagonal is 4% faster
  on an A100 and 1.2-1.3x faster on CPU at dt 0.05, the line 4-5x faster at dt
  0.5. Kinetic electrons and the mirror cell get the line, ion-scale tokamak
  runs on a sheared ballooning line the diagonal, where the averaged drift
  stalls the line at large ``dt``. The maximum over species decides, so with
  kinetic electrons the ions take the line too; giving each species its own
  choice measured no faster. Nonlinear IMEX takes the diagonal for unset and
  ``"auto"``: on the kinetic-electron deck the line needed 2.5x the GMRES
  iterations at dt 0.001 and did not converge at dt 0.002, where the diagonal
  did. On CPU the line's Hermite systems are factored once per build and
  applied by sequential sweeps (1.2-1.8x faster than an unfactored sweep); on
  GPU one batched ``lax.linalg.tridiagonal_solve`` (cuSPARSE ``gtsv2``)
  replaces the sweep's :math:`2 N_m` sequential kernels: 26-91 µs for 1.5k-6k
  lines of :math:`N_m` = 32-128 on an A100, where a whole sequential apply
  took 300-1750 µs.
- ``"pr3-cm"`` in the implicit step is :math:`-\tfrac{1}{dt}` times the
  ``pr3-cm`` solve of :math:`A - \sigma` at :math:`\sigma = 1/dt` (below): the line and the
  exact *z*-local block, so it inverts streaming and the *z*-dependent drift
  together. On an A100 one of its GMRES iterations costs 2-12 times a
  diagonal-preconditioned one, and it cuts the iterations 1.1-16x against the
  better of the line and the diagonal, including the large steps where
  neither converges (Cyclone at dt 0.2-0.5, collisional and mirror decks).
  With :math:`A_\parallel` on, the line also carries the field coupling of
  streaming (a Woodbury correction over its field points, as in the GX IMEX
  scheme, arXiv:2611.00675 App. C); the electromagnetic KBM production deck
  (:math:`\beta` = 0.015, two species, :math:`(N_l, N_m, N_z)` = (16, 48, 96))
  then converges every step at dt 0.05-0.2 (at most 45-197 iterations), where
  the line and the diagonal fail, at about twice the wall time of ``rk4``.
- ``"auto"`` keeps the line/diagonal pick above and takes ``pr3-cm`` instead
  where that pick leaves out too much stiffness, dt-scaled: the streaming the
  diagonal omits above 1.5, or the drift spread the line averages away above
  4.3, on a grid with one :math:`k_x` (no zonal rows to couple *z*). This is a
  heuristic, set on examples 01, 02, 05, 06, 07, 15 and the TEM benchmark at
  production size (A100, float64). The line bound sits 10% above the TEM deck
  at dt 0.01 (3.9; the line is 4x faster) and 11% below example 05 at dt 0.05
  (4.8; the line leaves steps unconverged). The diagonal bound sits 12% below
  example 06 at dt 0.2 (1.71; ``pr3-cm`` 1.2x faster) and 35% above Cyclone at
  dt 0.05 (0.98). Three measured misses: Cyclone production at dt 0.05 (2.6;
  the diagonal is 1.14x faster), the stellarator production deck at dt 0.5
  (3.3; ``pr3-cm`` 1.3x faster) and the kinetic-electron production deck at
  dt 0.01 (8.5; the line 1.34x faster). With a traced ``dt`` (the probed step)
  the choice is a ``lax.cond`` and the ``pr3-cm`` factors are built inside it,
  so an untaken ``pr3-cm`` costs no setup; under ``vmap`` with a batched pick
  both branches run.
- Shifted-system preconditioners (``build_shift_invert_preconditioner``, the
  eigenpair tangent solve of the objectives): ``"damping"``; ``"hermite-line"``
  (FFT in :math:`z` plus a tridiagonal Hermite solve of the
  diagonal-plus-streaming symbol, :math:`O(n)`); ``"field-corrected"`` (the
  line plus the exact field response by a Woodbury capacitance solve).
- Acceptance: every eigenpair is checked against the matrix-free
  relative residual
  :math:`\lVert Av-\lambda v\rVert/\max(\lVert Av\rVert,|\lambda|\lVert v\rVert)`
  with ``shift_outer_residual_tol`` (``1e-6``); rejected pairs raise.
- Branch selection: ``KrylovConfig.mode_family`` (``"cyclone"``, ``"etg"``,
  ``"kbm"``) and ``shift_selection``. Retained-Ritz thick restarts, projected Jacobi--Davidson
  and reduced Schur complements were tried for interior KBM eigenpairs, all
  chose the wrong branch, and none is shipped.
- Reusable IMEX operators: ``build_nonlinear_imex_operator`` prebuilds the
  matrix-free operator for ``integrate_nonlinear_imex_cached``.

``pr3-cm`` (``solvers/linear/preconditioner.py``) splits the operator into two
halves, each invertible in closed form, and sweeps between them. The Hermite
line solve inverts streaming, hypercollisions and the *z*-mean of the drift.
The rest (exact :math:`\omega_d(z)`, mirror, drive, end damping, collisions,
local field response) is *z*-local: one :math:`(s, l, m)` block per
``(ky, kx, z)``. One Peaceman--Rachford double sweep costs one solve of each
and no operator application; ``pr3-cm`` is three sweeps from zero, with
:math:`\alpha = -\sqrt{s_1 d}`
(:math:`s_1` the line's symbol at the smallest non-zero :math:`|k_z|`,
:math:`d` the spectral radius of the blocks). Without collisions the
field-free block is tridiagonal in the species-folded Laguerre index and the
field part is :math:`RF`, rank one per active field, so the block is solved by
block-Thomas elimination (Schur inverses stored, so a solve is batched
products only) plus a Woodbury correction; collisions (whose conserving
terms couple every Laguerre index) or the nodal mu grid take the dense batched
inverse. The setup is one jitted function on the device (see "Setup cost"
below). An eager build checks the block model against the operator: a
structured model is held to 10 times the dense model's defect at the working
precision (the round-off floor), and an operator the dense blocks do not
reproduce is refused as not *z*-local (zonal rows under adiabatic electrons).
A traced build cannot measure the model; it refuses a state with several
:math:`k_y` and :math:`k_x` by shape. With the parameters traced (``jit``
over them), the collisional and magnetic structure is the one the cache
recorded when it was built.

Setup cost. The blocks come from ``3 Nm`` probes of the field-free *z*-local
operator (``Nl Nm`` for dense blocks), batched in one ``lax.map``; the field
part from one response and one transposed field solve; the factorization from
``s1 = sigma/2 - alpha``, the only shift-dependent piece. The factors carry
``stop_gradient``, so differentiating a preconditioned solve never
differentiates them. At production size (Cyclone, :math:`(N_l, N_m, N_z)` =
(16, 48, 96)) the setup is 0.4-2.8 s on an A100 including compilation and
20 ms once compiled (2-41 ms across the decks; a new ``dt`` reuses the
compiled setup), against 32-35 s for the former host build (15.6 s of it a
batched SVD that only checked the field part was rank one, 6.5 s of operator
probes, 4 s of power iteration) and 123 s for the two-species electromagnetic deck. The
block-Thomas substitution runs as ``lax.scan`` on CPU and unrolled on GPU,
where the scan is launch bound (3.4-4.1x slower on an A100; unrolled is 3.4x
slower on CPU).

Automatic solver and fit-signal selection
-----------------------------------------

``solver = "auto"`` (default) runs the time path and falls back to the Krylov
eigensolve when the fitted ``(gamma, omega)`` is non-finite or violates
``require_positive``. If the eigensolve then finds no growing mode either, the
point is reported as ``NaN`` with a warning that names the damped eigenvalue
(``require_positive = false`` keeps it). An implicit time step that fails
also hands over to the eigensolve. After a fallback the result is an
eigenpair: ``t``, ``z`` and ``field_history`` are ``None``, so a run whose
observable is the time history sets ``solver = "time"``
(:doc:`choosing`). ``fit_signal = "auto"`` fits both the ``phi`` and density
traces with the same windowing rules and keeps the higher score. Set
``solver = "time"``, ``"explicit_time"`` or ``"krylov"`` and ``fit_signal =
"phi"`` or ``"density"`` to override.

A time fit is a growth rate only once ``fit_settled`` is true. With kinetic
electrons the operator is far from normal (on Cyclone and TEM decks at
``(Nl, Nm) = (2, 12)`` its free-energy numerical abscissa is 7 to 216 times the
growth rate) and the trace overshoots before one mode leads. On
``cyclone_miller_kinetic_linear.toml`` at ``k_y = 0.3``, ``ntheta = 6``,
``(2, 12)``, the fitted rate is 8.7, 8.1, 1.48, 0.87, 1.02 and 1.002 times the
rightmost eigenvalue of the dense operator at ``t_max`` = 1, 2, 4, 8, 16 and 30
(1.0003 at the deck's 60); every fit up to ``t_max = 16`` is flagged unsettled.
Exact propagation gives the same numbers, so this is the transient of the
operator, not step error. A short run says little about the growth rate: extend
it until the flag is set, or use ``solver = "krylov"``. Only amplitudes that
are exactly zero take the :math:`10^{-30}` floor; a floor at that fraction of the
peak read 0.977 of the rate over 76 e-folds. A sample still underflows to zero
below the smallest float, about 740 e-folds under the peak in float64 and about
100 in float32, so a window must stay within that range.

Custom collision operators
--------------------------

Shipped models and the Python protocol are in :doc:`operators`. A custom
operator is any JAX-compatible object with ``apply(context)``, passed as
``collision_operator=`` to ``linear_rhs``, ``linear_rhs_cached``,
``integrate_linear`` or ``nonlinear_rhs_cached``. It runs on serial explicit and
IMEX linear integration and serial explicit nonlinear integration; implicit
linear solves, nonlinear IMEX, sheared IMEX and decomposed integration refuse
it. The finite-Larmor-radius coefficients are cancellation-sensitive, so they
are generated offline in multiple precision with their provenance and loaded as
compact arrays. Frei, Hoffmann & Ricci write the Bessel argument as
:math:`B=k_\perp\sqrt{2\tau}`; the runtime interpolates at :math:`B=\sqrt{2b}`.
The operator identities and source tables are checked by the collision tests.

Landau damping against the exact kinetic roots
----------------------------------------------

The slab ion-acoustic dispersion relation with adiabatic electrons at
:math:`k_\perp \to 0`,

.. math::

   1 + \frac{T_i}{T_e} + \zeta Z(\zeta) = 0,
   \qquad
   \zeta = \frac{\omega}{k_\parallel \sqrt{2T_i/m_i}},

with :math:`Z` the plasma dispersion function (``scipy.special.wofz``), has no
free parameters. ``test_landau_root_recovered_by_collisional_extrapolation``
evolves the production operator at :math:`N_m = 64` and requires the
:math:`\nu \to 0` extrapolation within 1% in :math:`\gamma` and 0.5% in
:math:`\omega` of the root, at :math:`T_e/T_i = 1` and 10.

.. figure:: _static/landau_damping_validation.png
   :width: 100%

   Produced by ``linear_rhs_cached``; panel (b) eigen-decomposes the same
   operator.

Four traps give plausible but wrong numbers (all gated in
``tests/validation/physics_gates/test_collision_physics.py``):

1. A collisionless truncated Hermite system cannot Landau damp: free streaming
   is anti-Hermitian, so the spectrum is real (:math:`\max|\mathrm{Re}\,\lambda|
   < 10^{-11}`) and any fitted rate is a transient that ends at recurrence.
2. The Landau root is a pole of the continued response, not an eigenvalue. Add
   collisions, measure the decay at several small :math:`\nu`, extrapolate.
3. A density perturbation with no flow is a standing wave; fit
   :math:`A e^{\gamma t}\cos(\omega t + \phi)`, not an unwrapped phase.
4. ``tau_e`` is :math:`T_i/T_e`; the reciprocal is invisible at :math:`T_e=T_i`.
   GKX normalizes to :math:`v_{ti}=\sqrt{T/m}`, not :math:`\sqrt{2T/m}`.

.. _hermite-closure:

Hermite closure and recurrence
------------------------------

Terminating the ladder with :math:`G_{M+1} = 0` is a reflecting boundary: free
energy returns to the low moments as recurrence at
:math:`t_{\mathrm{rec}} \simeq 2\sqrt{M}/(k_\parallel v_{th})`. Because that
grows only as :math:`\sqrt{M}`, the end of the ladder must absorb. GKX has two
treatments.

Hypercollisions (default, ``[physics] hypercollisions = true``) damp a band
of high moments with the :math:`|k_z|`-scaled branch
:math:`\propto \nu_{hyper,m}|k_z|(m/M)^{p_m}` (``nu_hyper_m``, ``p_hyper_m``;
:doc:`operators`).

Reflectionless closure (opt-in per species with ``[[species]]
hermite_closure = "reflectionless"``, ``LinearParams.closure``; in the Python
streaming kernel ``hermite_closure="reflectionless"``) applies the
outgoing-wave condition of
Kanekar et al., *J. Plasma Phys.* **81**, 305810104 (2015), Eq. (4.36):

.. math::

   G_{M+1} = -\,i\,\mathrm{sgn}(k_\parallel)\,R_{M+1}\,G_M,
   \qquad
   R_{M+1} = \frac{M}{\sqrt{2(M+1)}}
             \frac{\Gamma(M/2)}{\Gamma\!\left((M+1)/2\right)},

a single sink :math:`-R_{M+1}\sqrt{M+1}\,v_{th}|k_\parallel|\,G_M` on the last
moment. :math:`R_{M+1} \to 1 - 1/(4M)`, so the absorption becomes exact with
resolution; :math:`R_{M+1} > 0` makes it a positive-definite energy sink; and it
touches only :math:`m = M`. At :math:`M = 2` it reduces to the Hammett-Perkins
three-pole coefficient 0.921318. The test
``test_absorbing_closures_beat_truncation_on_both_metrics`` requires each
treatment to cut the revived :math:`|g_0|` below a tenth of truncation's and
to keep the pre-recurrence error below 0.1, since suppression alone rewards any
strong damping. It carries no free parameter but is not a drop-in replacement
for a tuned hypercollision.

For a species with ``hermite_closure = "reflectionless"`` the sink replaces that
species' :math:`|k_z|` hypercollision band; it reuses the linked parallel
transform of that branch (no extra FFT) and appears in the explicit, implicit
and Hermite-windowed routes. It acts only where ``[physics] hypercollisions``
is on. Other species, and the constant Laguerre branch and collision operator
of the closed species, are untouched; with the key omitted the right-hand side
is bitwise the one without the closure. The mixed species-Hermite electrostatic
route refuses it.

*Measured effect.* Dannert-Jenko trapped-electron mode on a Miller surface (the
paper's runs are s-alpha; :math:`q=1.4`,
:math:`\hat s=0.8`, :math:`T_e/T_i=3`, :math:`R/L_n=3`, :math:`R/L_{Te}=6`,
:math:`m_i/m_e=1836`, :math:`\beta_e=10^{-3}`, :math:`A_\parallel`,
:math:`N_l=8`, ``rk4``, float64). Linear growth rate, hypercollision / closure:

.. list-table::
   :header-rows: 1

   * - :math:`k_y\rho_s`
     - ``Nm`` 16
     - ``Nm`` 32
     - ``Nm`` 48
     - ``Nm`` 96
   * - 0.2
     - 0.349 / 0.388
     - 0.468 / 0.487
     - 0.531 / 0.537
     - 0.601 / 0.613
   * - 0.3
     - 0.624 / 0.661
     - 0.786 / 0.806
     - 0.855 / 0.865
     - 0.938 / 0.949
   * - 0.5
     - 0.991 / 1.028
     - 1.203 / 1.229
     - 1.282 / 1.298
     - 1.367 / 1.378

The closure raises :math:`\gamma` by 4 to 11 % at ``Nm`` 16 and by 1 to 2 % at
``Nm`` :math:`\ge` 48; at :math:`k_y\rho_s = 0.3`, ``Nm`` 192 gives 0.969 /
0.974. The frequency does not move (-0.922 / -0.923 at ``Nm`` 96).
Electron-temperature-gradient mode (:math:`k_y=10`, :math:`N_l=24`), the two
treatments: ``Nm`` 32 3.988 / -6.227 and 3.986 / -6.229, ``Nm`` 16 4.022 / -6.200
and 4.028 / -6.202, so no degradation where hypercollisions already converge. The explicit step bound is
unchanged: the Arnoldi radius of streaming, fields and the Hermite damping is
4887 / 10157 / 15009 (hypercollisions) and 5523 / 10717 / 15708 (closure) at
``Nm`` 16 / 48 / 96, equal to streaming alone within 1 %, and the wall time at
``Nm`` 48 is 181 s against 182 s.

*Nonlinear check.* The same trapped-electron case as a small nonlinear box
(:math:`8\times8\times32`, :math:`N_l=4`, random initial phases, ``rk4``,
electromagnetic, same seed for every row), once with each closure on the
electrons. The effective growth rate of :math:`W_\phi` before saturation is
0.95 to 0.97 at ``Nm`` 16 with hypercollisions, 1.02 to 1.03 with the closure
and 1.40 to 1.41 at ``Nm`` 48 (1.44 with the closure): the closure moves the
nonlinear growth by the same few percent as the linear rate, and both ``Nm`` 16
values are far below ``Nm`` 48.
After the first burst, :math:`t = 18` to 30, the mean electron heat flux is
135 :math:`\pm` 7 (hypercollisions) and 176 :math:`\pm` 6 (closure) at ``Nm`` 16,
and 248 :math:`\pm` 36 and 371 :math:`\pm` 103 at ``Nm`` 32 (GKX units;
:math:`\pm` is the spread of four time blocks; one seed, one box). The flux
rises with ``Nm`` and the closure moves it the same way, recovering about a
third of the ``Nm`` 16 to 32 step at ``Nm`` 16, but it is higher than the
hypercollision value at both ``Nm`` (+31 % and +50 %, the second within the
scatter) and is not shown to converge faster. All runs are stable and finite.
The saturated flux depends on the closure by more than the linear rate does, so
a switch changes pinned nonlinear baselines.

*When to use it.* It is a better truncation than the hypercollision band at the
same ``Nm``, but a modest one: it does not remove the Hermite resolution error.
Use it for kinetic electrons when ``Nm`` is limited by cost and the
trapped-electron or ETG growth rate matters to a few percent, and compare it
with the default at two ``Nm`` before trusting either. Keep the default for
ions, for any species at ``Nm`` :math:`\ge` 48 (the gain is 1 to 2 %, below
what a pinned baseline tolerates), and wherever a reference deck sets
hypercollisions on purpose. It is not on by default for kinetic electrons:
at ``Nm`` 16 the growth rate is still 25 to 37 % below its ``Nm`` 96 value with it
(28 to 42 % without), and ``Nm`` 192 still moves. The closure costs nothing
extra but cannot be tuned: a deck that needs more damping of the top moments
has to keep the hypercollision band.

.. _free-energy-budget:

Free-energy budget
------------------

The free energy of :math:`\delta f` gyrokinetics (Mandell, Dorland and
Landreman, *J. Plasma Phys.* **84**, 905840108 (2018), Eqs. 4.1--4.2; Bañón
Navarro et al., arXiv:1008.3974, Eqs. 5--8) is, in the moment variables,

.. math::

   W=\tfrac12\sum_s n_sT_s\,\big\langle\mathrm{Re}\,\bar H_s G_s\big\rangle ,
   \qquad
   \frac{dW}{dt}=\sum_s n_sT_s\,\big\langle\mathrm{Re}\,\bar H_s\,\partial_tG_s\big\rangle ,

with :math:`\langle\cdot\rangle` the sum over moments and the Hermitian
:math:`(k_y,k_x)` and field-line volume weights of ``Wg``. :math:`H-G` is the
field part of :math:`H` (:math:`\phi` on :math:`m=0`, :math:`A_\parallel` on
:math:`m=1`, :math:`B_\parallel` on :math:`m=0`); the map :math:`G\mapsto H-G`
through the field solve is self-adjoint in this inner product, which gives the
derivative above and makes :math:`W` = ``Wg`` plus the field energy the field
solve implies (with Boltzmann electrons this includes
:math:`\tfrac12\tau^{-1}|\phi-\langle\phi\rangle_\psi|^2`, which ``Wphi``
omits). Splitting :math:`\partial_t G` into the right-hand-side terms gives

.. math::

   \frac{dW}{dt} = D + S + M + C_\kappa + C_{\nabla B} + N
                 - \mathcal D_{\rm coll} - \mathcal D_{\rm hc} - \mathcal D_{\rm hd}
                 - \mathcal D_{\rm end},

where the drive :math:`D=\sum_s(a/L_{Ts}\,Q_s+a/L_{ns}T_s\Gamma_s)` in the
volume average, :math:`S, M, C_\kappa, C_{\nabla B}` (streaming, mirror,
curvature and :math:`\nabla B` drifts) vanish (the skew-symmetric streaming
derivative and the truncated, symmetric Hermite and Laguerre ladders; Mandell et
al. Eqs. 4.5--4.7 with closure by truncation), :math:`N` is the
:math:`E\times B` bracket, and the dissipations are non-negative. On an open
line :math:`S` is minus the free energy streamed out through the walls.

Discrete statement. Over a step :math:`G_n\to G_{n+1}` of length
:math:`\Delta t`, self-adjointness gives exactly

.. math::

   \frac{W_{n+1}-W_n}{\Delta t}
   = \mathrm{Re}\Big\langle H(\bar G),\frac{G_{n+1}-G_n}{\Delta t}\Big\rangle
   = \sum_k \mathrm{Re}\big\langle H(\bar G),\,\mathrm{RHS}_k(\bar G)\big\rangle
     + R,\qquad \bar G=\tfrac12(G_n+G_{n+1}),

and :math:`R` is the residual: how far the stepper is from the midpoint rule,
plus anything that changes the state outside the right-hand side (projection,
split collision steps). It is :math:`O(\Delta t^2)` for any stepper of second or
higher order (first order for forward Euler); a Simpson sum of the rates along
an RK4 trajectory closes :math:`W(T)-W(0)` at fourth order. Each
:math:`\mathrm{RHS}_k` is the term the solver itself evaluates
(``gkx.terms.assemble_rhs_terms_cached``); the budget has no operator of its
own. ``[output] free_energy_budget`` records it (:doc:`outputs`).

Every column is also recorded by :math:`|k_y|`, and the totals are its sum,
since :math:`H` does not couple different :math:`k_y`. The ``nonlinear``
column of a row is the **net** transfer into that :math:`k_y`, so it sums to
zero over :math:`k_y` as far as the bracket conserves :math:`W`, and its
:math:`k_y=0` row is the gain of all free energy at :math:`k_y=0`: the zonal
flow and the corrugations of density and temperature. It does not say which
:math:`k_y` the free energy came from.

What it shows (tests in ``tests/unit/operators``):

- Streaming, mirror and the drifts contribute round-off on periodic and linked
  lines, electrostatic or electromagnetic.
- The spectral Laguerre bracket conserves :math:`W` to round-off; the default
  Laguerre-grid bracket multiplies by :math:`J_0` on the quadrature nodes and
  conserves it only to that truncation (``budget_nonlinear``).
- An ion acoustic wave (:math:`\tau_e=1`, ``Nm`` 32) decays at the Landau rate
  of the plasma dispersion function to 1.2e-4, and the budget puts all of
  :math:`2\gamma W` in the hypercollisions: phase mixing carries the free
  energy up the Hermite ladder to the closure at the Landau rate.
- On an open line the streaming column equals the recorded wall outflow
  (``wall_fluxes``) to second order in ``dz``; the third-order upwind stencil
  dissipates the rest.

Cyclone. On the documented nonlinear deck
(``benchmarks/cases/cyclone_nonlinear_miller.toml``, 192x64x24, ``(Nl, Nm) =
(4, 8)``, Dougherty collisions :math:`\nu_{ii}=0.01`, float32, ``t = 100 .. 400``,
seeds 22 and 1, one A100) the drive is :math:`17.6` and :math:`18.1`
(:math:`a/L_T\,Q` with ``Q`` = 7.07 and 7.27). It leaves through collisions
(40 %), the hypercollisions (47 %), the end layers (11 %) and hyperdiffusion
(2 %): physical dissipation removes 40 % of the injected free energy and
numerical regularization 60 %. Without collisions (the same deck at
:math:`\nu=0`, ``Q`` = 6.92 and 6.83) the hypercollisions take 77 %, the end
layers 19 % and hyperdiffusion 3.4 %. The residual averages
:math:`4\times10^{-4}` of the drive (it was :math:`5\times10^{-3}` while the
explicit steppers applied collisions as a split step outside the right-hand
side) and the Laguerre-grid bracket :math:`-9\times10^{-5}`. The heat flux is
therefore as converged as its dependence on ``nu_hyper_m``, ``p_hyper_m`` and the
end-layer rate, which a resolution or collisionality scan has to show.

Operator assembly
-----------------

Equations are in :doc:`operators`. ``LinearTerms`` toggles convert to one
``TermConfig`` (``linear_terms_to_term_config``), and
``gkx.terms.assemble_rhs_cached`` sums the per-term kernels; the same RHS serves
the linear integrators, Krylov applications and nonlinear IMEX solves.
``LinearParams.rho_star`` scales the perpendicular wavenumbers in the drift and
drive terms without changing the FFT spacing.

Nodal magnetic-moment grid
--------------------------

``[run] mu_vperp_max`` (``LinearParams.mu_vperp_max``) replaces the Laguerre
expansion in :math:`\mu B` by values at the nodes of a quadrature rule in the
fixed variable :math:`\hat\mu=\mu B_0`; ``Nl`` is then the number of nodes.
Unset keeps the Laguerre path, bitwise unchanged. The construction follows the
v2 representation of GX (Hermite spectral, :math:`\hat\mu` nodal; GX ``docs/Numerics.rst``,
"V2: Hermite plus nodal magnetic moment") on the Hermite-Laguerre formulation of
Mandell, Dorland and Landreman, *J. Plasma Phys.* **84**, 905840108 (2018).

Quadrature
~~~~~~~~~~

Let :math:`\{\hat\mu_j,w_j\}_{j=1}^{n}` satisfy

.. math::

   \int_0^{X}p(\hat\mu)\,e^{-\hat\mu}\,d\hat\mu=\sum_j w_j\,p(\hat\mu_j)
   \quad(\deg p\le 2n-1),\qquad X=\tfrac12 v_{\perp,\max}^2 .

The :math:`\hat\mu_j` are the eigenvalues of the Jacobi matrix of the monic
polynomials orthogonal for :math:`e^{-\hat\mu}` on :math:`[0,X]`, and
:math:`w_j=m_0 v_{0j}^2` with :math:`m_0=1-e^{-X}` and :math:`v_{0j}` the first
component of the eigenvector (Golub and Welsch, *Math. Comp.* **23**, 221 (1969)).
The recurrence coefficients come from the Stieltjes (Lanczos) procedure on a
256-point Gauss-Legendre discretization of the weight. ``vperp_max = 4`` gives
:math:`X=8`: the neglected Maxwellian tail is :math:`e^{-8}=3\times10^{-4}`, and
the density moment of the rule is :math:`m_0=0.99966`. ``vperp_max = inf`` is
Gauss-Laguerre, with :math:`w_je^{\hat\mu_j}` computed directly because
:math:`w_j` underflows. A finite cutoff shortens the interval the nodes must
cover, which is the reason to prefer it at small :math:`n`; its cost is the
:math:`m_0` deficit and a 2-4% dependence of converged rates on
``vperp_max`` (tables below).

Representation
~~~~~~~~~~~~~~

With :math:`x_j(z)=\mu_jB(z)=\hat\mu_jB/B_0` and :math:`S_j=e^{-x_j/2}`,

.. math::

   g(v_\parallel,\hat\mu_j,z)=S_j(z)\sum_{m}\phi^m(v_\parallel)\,G_{jm}(z),
   \qquad F_M^\perp=e^{-x_j}=S_j^2 .

The perpendicular measure is :math:`B\,d\mu=(B/B_0)\,d\hat\mu`. For any
:math:`f` that is smooth in :math:`\hat\mu`,

.. math::

   \int d^2v_\perp\,F_M^\perp f=\int d\hat\mu\,\frac{B}{B_0}e^{-\hat\mu B/B_0}f
   \simeq\sum_j\frac{B}{B_0}\,w_je^{\hat\mu_j}\,S_j^2\,f_j .

Parallel advection
~~~~~~~~~~~~~~~~~~

At fixed :math:`\mu`, :math:`\mathcal L=v_\parallel\nabla_\parallel-\mu\nabla_\parallel B\,\partial_{v_\parallel}`
and :math:`\nabla_\parallel S_j=-\tfrac12x_jb\,S_j` with
:math:`b=\nabla_\parallel\ln B`. With :math:`v\phi^m=\sqrt{m+1}\phi^{m+1}+\sqrt m\phi^{m-1}`
and :math:`\partial_v\phi^m=-\sqrt{m+1}\phi^{m+1}`, projecting
:math:`\mathcal L(S_j\sum\phi^mH_m)` on :math:`\phi^m` and dividing by :math:`S_j` gives

.. math::

   (\mathcal L H)_m=\sqrt{m+1}\,\big(\nabla_\parallel-\tfrac{x}{2}b\big)H_{m+1}
   +\sqrt m\,\big(\nabla_\parallel+\tfrac{x}{2}b\big)H_{m-1}.

The factor :math:`S_j` splits the logarithmic derivative of the weight evenly
between the two couplings (a full Maxwellian would put all of it on one side),
so that the mirror term :math:`\tfrac x2b[\sqrt mH_{m-1}-\sqrt{m+1}H_{m+1}]` is
antisymmetric in :math:`m`. Writing
:math:`\sqrt{m+1}\,S^{-1}\nabla_\parallel(S\,\cdot)+\sqrt m\,S\nabla_\parallel(S^{-1}\cdot)`,
the operator is the weak (conservative) form of the phase-space flux at
fixed :math:`\mu`; no :math:`\hat\mu`-derivative appears because the nodes do
not move. :math:`H=G+\text{field terms}` is the Hamiltonian view of the
Laguerre code: :math:`H_0=G_0+Z\tau^{-1}S_jJ_0\varphi+\ldots`,
:math:`H_1=G_1-Z\tau^{-1}v_tS_jJ_0A_\parallel`.

Conservation
~~~~~~~~~~~~

Per node and without fields, :math:`\partial_t(S_jG_{j0})=-v_t\nabla_\parallel(S_jH_{j1})`,
so :math:`\int dz\,S_jG_{j0}` is conserved by streaming plus mirror; the energy
:math:`\int dz\,S_j[(\tfrac12+x_j)G_{j0}+G_{j2}/\sqrt2]` is conserved too, since
:math:`v_\parallel^2/2+\mu B` is invariant along the unperturbed orbit.
Momentum is not: the mirror force changes it by
:math:`-\mu\nabla_\parallel B\int g`. Magnetic drifts have a nonzero divergence
and do not conserve the node density. Both identities hold to spectral accuracy
for resolved states (tests ``test_weak_mirror_conserves_density_per_node``).

Scaled amplitude and fields
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The field sums are

.. math::

   n=\sum_j\frac{B}{B_0}w_je^{\hat\mu_j}\,S_jJ_{0j}\,G_{j0},\qquad
   \Gamma_0=\sum_j\frac{B}{B_0}w_je^{\hat\mu_j}\,S_j^2J_{0j}^2,

(the Maxwellian response carries :math:`S_j^2=e^{-x_j}`, the evolved moment one
:math:`S_j` because :math:`G` already carries the other), and likewise
:math:`j_\parallel=v_t\sum(\ldots)J_{0j}G_{j1}` and, for :math:`B_\parallel`,
:math:`J_0\to2x_jJ_1(\alpha_j)/\alpha_j`, with :math:`\alpha_j^2=2x_jk_\perp^2\rho^2`
at the local field. Quasineutrality
:math:`\sum_sn_sZ_s\,n_s[G]=q\,\varphi` with :math:`q=\tau_e+\sum_sn_sZ_s^2T_s^{-1}(1-\Gamma_{0s})`,
Ampere's law :math:`(k_\perp^2B^2+\beta\,c\sum_sn_sZ_s^2m_s^{-1}\Gamma_{0s})A_\parallel=\beta c'j_\parallel`
and the :math:`B_\parallel` solve are algebraic in these sums, so they are quadratures.

The state stored is :math:`\tilde G_{jm}=a_jG_{jm}` with
:math:`a_j=\sqrt{(B/B_0)\,w_je^{\hat\mu_j}}`. Since :math:`(B/B_0)w_je^{\hat\mu_j}S_jJ_{0j}G_j=(a_jS_jJ_{0j})(a_jG_j)`, every sum above is :math:`\sum_jJ_j\tilde G_j` with the single array
:math:`J_j=a_jS_jJ_0(\alpha_j)` (and :math:`J^B_j=2x_ja_jS_jJ_1(\alpha_j)/\alpha_j`):

.. math::

   n=\sum_jJ_j\tilde G_{j0},\quad\Gamma_0=\sum_jJ_j^2,\quad
   \tilde H_{j0}=\tilde G_{j0}+Z\tau^{-1}J_j\varphi,

which are exactly the Laguerre expressions with :math:`J_\ell\to J_j`. Field
solves, the Hamiltonian view and the streaming operand therefore need no change.
Since :math:`a_j\propto\sqrt B`, :math:`a\nabla_\parallel(\cdot/a)=\nabla_\parallel-\tfrac12b`,
and the advection becomes

.. math::

   (\mathcal L\tilde H)_m=\sqrt{m+1}\,\big(\nabla_\parallel-\tfrac{x+1}{2}b\big)\tilde H_{m+1}
   +\sqrt m\,\big(\nabla_\parallel+\tfrac{x-1}{2}b\big)\tilde H_{m-1}:

the only change is the node-local coefficients :math:`(x_j\pm1)/2`. The other
terms are diagonal in :math:`j`: grad-B multiplies by :math:`x_j`; the curvature
stencil is unchanged; the diamagnetic drive is
:math:`\omega_*J_j[L_n^{-1}+(x_j-1)L_T^{-1}]` at :math:`m=0`, :math:`\omega_*J_jL_T^{-1}/\sqrt2`
at :math:`m=2`, and the :math:`A_\parallel` drive carries :math:`x_j` in place of
:math:`x_j-1` (the Laguerre-index shift of the existing code is :math:`2\ell+1` there).

Free energy
~~~~~~~~~~~

Let :math:`\langle u,v\rangle=\int dz\,B_0B^{-1}\sum_{jm}\bar u_{jm}v_{jm}`. For
:math:`\tilde G=aG` this is :math:`\int dz\sum_jw_je^{\hat\mu_j}|G_{jm}|^2`, the
phase-space integral :math:`\int d^3x\,d^3v\,g^2/F_M` per flux-tube element
(:math:`d^3x\propto dz/B`, :math:`d^3v\propto B\,d\mu`). The coupling terms of
:math:`\mathcal L` between :math:`m` and :math:`m+1` give, for the real part,

.. math::

   \mathrm{Re}\!\int\!\frac{dz}{B}\sqrt{m+1}\Big[\bar G_m(\nabla-\tfrac{x+1}{2}b)G_{m+1}
   +\bar G_{m+1}(\nabla+\tfrac{x-1}{2}b)G_m\Big]
   =\int dz\,\mathrm{Re}(\bar G_mG_{m+1})\Big[-\big(\tfrac1B\big)'-\tfrac bB\Big]=0

because :math:`(1/B)'=-b/B`. The weight :math:`1/B` is the unique one for which
the coefficients :math:`(x\pm1)/2` cancel, and the :math:`x`-dependence cancels
identically. The drifts are real, diagonal in :math:`(j,z)` and symmetric in
:math:`m`, hence skew-adjoint; Hermite truncation (:math:`G_M=0`) removes no
cross term. So :math:`\mathcal L` is skew-adjoint and :math:`\mathrm{Re}\langle H,\mathcal LH\rangle=0`.
Writing :math:`H=G+F` with :math:`F` the field terms and using
:math:`\sum_jJ_j\partial_tG_{j0}=\partial_t(q\varphi)` for the electrostatic part
and :math:`\sum_jJ_j\partial_tG_{j1}=\kappa\,\partial_tA_\parallel/v_t` for
:math:`A_\parallel` (:math:`q=\tau_e+\sum n_sZ_s^2T_s^{-1}(1-\Gamma_0)`,
:math:`\kappa=(k_\perp^2B^2/\beta+c\sum n_sZ_s^2m_s^{-1}\Gamma_0)/c'`),

.. math::

   W=\tfrac12\langle G,G\rangle+\tfrac12\int\frac{dz}{B}\big(q|\varphi|^2-\kappa|A_\parallel|^2\big),
   \qquad \frac{dW}{dt}=0\quad(\text{collisionless, undriven}),

and with the diamagnetic drive :math:`dW/dt=\mathrm{Re}\langle H,\partial_tG|_{\rm drive}\rangle`.
With :math:`B_\parallel` the solve is the symmetric system

.. math::

   q\,\varphi+q_b\,b=n,\qquad q_b\,\varphi-\kappa_B\,b=P,\qquad
   P=\sum_jJ^B_j\tilde G_{j0},

with :math:`q_b=-\Gamma_{01}=-\sum_jJ_jJ^B_j` and
:math:`\kappa_B=B^2/\beta'+\Gamma_{11}`, :math:`\Gamma_{11}=\sum_j(J^B_j)^2`
(the code solves the row-scaled form; :math:`\beta'` is ``bpar_beta_scale * beta``).
The :math:`b`-part of :math:`F_0` pairs with :math:`P`, so
:math:`\mathrm{Re}\langle F,\partial_tG\rangle=\tfrac12\partial_t\int\frac{dz}{B}\,[q|\varphi|^2+2q_b\mathrm{Re}(\bar\varphi b)-\kappa_B|b|^2]` and
:math:`W` above holds with that field energy (species carry the weights :math:`n_sT_s`
in :math:`\langle\cdot,\cdot\rangle`). It is checked to round-off for ES,
:math:`A_\parallel` and :math:`B_\parallel` (single species), on the nodal and on the Laguerre
grid (``test_collisionless_free_energy_is_conserved_without_drive``); the form is
evaluated on band-limited :math:`z` modes, for which the discrete derivative obeys
the product rule against :math:`1/B`.

Relation to the Laguerre expansion
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For :math:`B=B_0` and the Gauss-Laguerre rule, :math:`\tilde G_j=\sum_\ell O_{j\ell}G_\ell`
with :math:`O_{j\ell}=\sqrt{w_j}\,(-1)^\ell L_\ell(\hat\mu_j)` orthogonal
(:math:`n` nodes integrate :math:`L_\ell L_{\ell'}e^{-\hat\mu}` exactly for
:math:`\ell,\ell'<n`). The multiplication :math:`x` is the Jacobi matrix in
:math:`\ell` and the diagonal :math:`\hat\mu_j` in :math:`j`, which are similar, and
:math:`J_\ell=O^{\!\top}J_j` at :math:`k_\perp\to0`, so all terms except the mirror
coincide with the Laguerre ones, and the mirror vanishes at :math:`b=0`. The full
operator, fields and drives agree to :math:`10^{-14}` at :math:`\varepsilon=0`,
:math:`k_\perp\to0` (``test_gauss_laguerre_nodes_reduce_to_the_laguerre_operator_at_zero_kperp``).
For :math:`B\ne B_0` the Laguerre path carries :math:`\mu B` as the coordinate and
has :math:`\ell\pm1` couplings in the mirror and the Bessel factors; the nodal path
has neither, and the two agree as :math:`n,N_\ell\to\infty`. A nodal state is
converted to Laguerre moments by :math:`P_\ell=\sum_j(-1)^\ell L_\ell(x_j)J_j\tilde G_j`
(``mu_grid_laguerre_modes``); the same modes seed ``init_field`` on all nodes.

Dougherty collisions
~~~~~~~~~~~~~~~~~~~~

``collision_operator = "lenard_bernstein"`` with ``nu > 0`` is available on the grid.
The Hermite part is diagonal (:math:`-\nu\nu_h m`) and the finite-Larmor shift
:math:`-\nu b` is unchanged. The perpendicular part is the Lenard-Bernstein
operator at fixed :math:`z`, with :math:`\beta=B/B_0` and
:math:`u=e^{\beta\hat\mu}g=e^{\beta\hat\mu/2}G`,

.. math::

   \partial_tu=\frac{2}{\beta}\,e^{\beta\hat\mu}\partial_{\hat\mu}\!\big[\hat\mu\,e^{-\beta\hat\mu}\partial_{\hat\mu}u\big],

whose eigenfunctions are :math:`u=L_\ell(\beta\hat\mu)` with rate :math:`-2\ell`
for every :math:`\beta`. It is discretized by summation by parts on the nodes,

.. math::

   M\,\partial_tu=-D^{\!\top}\mathrm{diag}(\kappa)\,D\,u,\quad
   M_j=w_je^{\hat\mu_j(1-\beta)},\ \ \kappa_j=\tfrac2\beta\hat\mu_jM_j,

with :math:`D` the Lagrange derivative matrix of the nodes. Then
:math:`\mathbf 1^{\!\top}M\partial_tu=0` (the quadrature density is conserved exactly),
:math:`u\equiv1` (the local Maxwellian) is a null vector, and
:math:`u^{\!\top}M\partial_tu\le0`, which is the discrete H-theorem for the perpendicular
operator (the scaled amplitude :math:`\tilde G` is Euclidean in this norm). For
Gauss-Laguerre nodes the spectrum is :math:`0,2,4,\ldots` to round-off at
:math:`\beta=1`; with the cutoff it is :math:`0,2.03,4.44,7.84,\ldots` for
:math:`n=8` and the largest rate (outer nodes) is 172 at :math:`n=8` and 1.1e3 at :math:`n=12`. Momentum and energy are restored as in the
Laguerre operator, with the Laguerre weight :math:`(\ell J_{\ell-1}+2\ell J_\ell+(\ell+1)J_{\ell+1})`
of :math:`(x-1)J` replaced by the node weight :math:`(x_j-1)J_j`: the momentum, energy
and perpendicular-flow terms
:math:`\nu J\bar u_\parallel`, :math:`\nu[2(x-1)J+\sqrt2J]\bar t` and
:math:`\nu bJ^B\bar u_\perp` with :math:`\bar t=\tfrac{\sqrt2}3\sum JH_2+\tfrac23\sum(x-1)JH_0`.
For Gauss-Laguerre nodes at :math:`B=B_0` the whole operator is the Laguerre
Dougherty operator under :math:`O` to :math:`10^{-10}`, and its invariants
(:math:`\sum JH_0`, :math:`\sum JH_1`, :math:`\sqrt2\sum JH_2+2\sum(x-1)JH_0`) are
conserved to round-off with :math:`\mathrm{Re}\langle H,CH\rangle<0`. For other
:math:`B` or with the cutoff the quadrature is not exact for the energy weight and the
invariants are conserved to 2e-5 (Gauss-Laguerre, :math:`\varepsilon=0.18`) and 2e-2
(cutoff) of the largest rate; the cutoff operator can have a growing collisional mode
of rate :math:`3\times10^{-4}\nu` at :math:`k_\perp\to0`. Projections onto the exact
nodal invariants conserve to round-off but are anti-dissipative at finite
:math:`k_\perp` (rate :math:`+0.1\nu`) and were not kept. At finite :math:`k_\perp` the
operator is dissipative and its gyroaveraged invariants are not conserved, as for Laguerre
(``test_nodal_dougherty_conserves_and_dissipates``; the Cyclone rate at :math:`\nu=0.2` is
0.0591 for 8 nodes and 0.0595 for ``Nl = 16``). ``collision_model = "landau"`` with ``nu > 0`` is refused.

Scope: linear runs, electrostatic and electromagnetic. ``nu_hyper``,
``nu_hyper_l``, ``nu_hyper_lm`` and ``hypercollisions_const`` are refused (they act
on the Laguerre index); the :math:`|k_z|` Hermite hypercollisions are unchanged.
Nonlinear and velocity-parallel runs are refused. ``init_field = "phi"`` seeds node 0 only.

References: GX ``docs/Numerics.rst`` (V2); Mandell, Dorland, Landreman 2018;
Golub and Welsch 1969; Gautschi, *Orthogonal Polynomials* (2004), Ch. 2-3 (Stieltjes
and Lanczos procedures); Kanekar et al., *J. Plasma Phys.* **81**, 305810104 (2015)
for the Hermite closure.

Verification against the Laguerre expansion
-------------------------------------------

Compare the nodal and Laguerre representations at increasing resolution using
matched quadrature, velocity extent, collisions and field normalization.
Check conservation and converged linear rates as well as nonlinear transport.
The two representations can agree before either is physically converged;
retain independent resolution and velocity-domain checks.
