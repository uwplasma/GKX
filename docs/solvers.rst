Solvers
=======

Time integration
----------------

Linear methods run inside a JAX ``scan``:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - ``method``
     - update
   * - ``rk2``, ``rk4``, ``sspx3``
     - explicit
   * - ``imex``
     - first-order diagonal IMEX: collision and hypercollision damping
       implicit, drift and streaming explicit
   * - ``imex2``
     - the same diagonal split as ARS(2,2,2), second order
   * - ``implicit``
     - backward Euler solved with SOLVAX GMRES.  Preconditioners: diagonal
       damping, or an FFT/Hermite-line inverse of the additive
       diagonal-plus-streaming symbol.  Linked chains keep the
       twist-and-shift layout.  GMRES starts from whichever of 0, the
       previous state and three relaxed fixed-point sweeps has the smallest
       residual.  No step limit.  A time fit reports the eigenvalue
       :math:`(1 - e^{-\Delta t\,\lambda_\mathrm{fit}})/\Delta t`, exact
       for each eigenmode (:doc:`numerics`).  Without ``dt`` the runtime
       doubles the CFL step while three steps from the initial state
       converge within half the GMRES budget of 200, and stops doubling past
       ``t_max * window_fraction / min_points`` (it never goes below the CFL
       step, so a short run can keep fewer samples, as an explicit one does); a
       ky scan probes once, at its largest ky, and runs every point at that
       step.  The probe sees only the first steps: a later step that does not
       converge refuses the run.
       Nonlinear ``imex`` (this solve on the linear operator, the bracket
       explicit) starts the same way from its previous state.
   * - ``imex-ars3``, ``imex-ark3``
     - third-order IMEX: streaming, the fields and the electron mirror
       implicit by a direct per-chain solve (dense on a GPU), drifts and
       drive explicit; the step is the drift bound, opt-in
       (:ref:`measured <linear-streaming-implicit>`)

``integrate_linear`` defaults to ``rk4``.  A runtime deck that sets ``dt`` gets
``rk2`` at that fixed step; a deck without ``dt`` gets ``rk4`` with the CFL
controller at ``cfl = 0.9`` (:class:`gkx.config.TimeConfig`).

Nonlinear runs add ``rk3``, ``sspx3`` and the opt-in ``imex-ars3``
(parallel streaming and the field response implicit per twist-shift chain,
fixed ``dt`` only).  Measured choice of default, one RTX A4000, steady
seconds per unit of simulated time, Cyclone kinetic electrons at
(Nl, Nm) = (4, 8):

.. list-table::
   :header-rows: 1

   * - grid
     - ``rk3`` fixed, CFL-bound dt
     - ``rk3`` + CFL
     - ``rk4`` + CFL
     - ``imex-ars3``
   * - 32x32x16
     - 3.6
     - 4.9
     - 2.4
     - 0.43 (dt 0.05)
   * - 64x64x24
     - 62
     - 40
     - 43
     - 2.8 (dt 0.035)

With adiabatic electrons at 64x64x24 (4, 8), ``rk4`` + CFL takes 0.35 s per
unit time against 0.77 for ``rk3`` + CFL; on the 16x16 tutorial grids every
explicit choice is launch-bound and within noise.  So the default of a bare
``TimeConfig()`` stays ``rk4`` + CFL; a nonlinear deck without ``dt`` gets
``auto``, or ``imex-ark3`` for kinetic electrons at
:math:`\beta \le 3\times10^{-4}` (:doc:`guidance`).  ``imex-ars3`` is 6-14
times faster per unit time at 32x32 and above at low beta (at
:math:`\beta \ge 10^{-3}` the adaptive ``imex-ark3`` measured 1.7 to 3.7
times slower than ``rk4-pi`` at 32x32x16), but is not selected automatically: its fixed step has no safe a
priori value (0.05 is stable at 32x32 and non-finite at t = 15 at 64x64;
0.1 fails at 32x32), its factor build doubles the cold start, and on the
tutorial grids it does not pay.  Choose it, with ``dt`` from the kinetic
electron deck notes, for long kinetic-electron runs at 32x32 and above.

``rk4-pi`` is RK4 with an error-controlled step (the nonlinear default with ``fixed_dt = false``; ``method = "auto"`` runs its integrating-factor form ``lawson-rk4-pi`` where the drift share of the CFL bound and the step cap make that faster, :ref:`where it pays <lawson-limits>`).
The embedded solution is the explicit midpoint rule built from the RK4 stages,
so the error estimate costs no extra right-hand side.  The step follows an I
controller on :math:`\|e\|/(10^{-2}\|G\|)` (safety 0.9, growth <= 1.3), is
capped at twice the CFL step and at ``dt_max`` (no cap when unset), and a step with an estimate
above three tolerances is redone once at the controller's smaller step.
Adiabatic-electron Cyclone at 64x64x24 (4, 8), one RTX A4000, saturated window
of ``t`` = 500: 0.34 s per unit time against 0.61 for ``rk4`` + CFL (1.8x), mean
step 1.97x larger, :math:`Q_i` = 11.90 +- 0.25 against 11.79 +- 0.25.  The
QHS stellarator (48x48) and the KBM deck take 1.96x and 1.77x larger steps
with the same flux.  With kinetic electrons the CFL step is already the
stability limit (1.03x): use ``imex-ars3`` there.

On CPU, XLA spreads FFTs and contractions over the visible cores (2.2x on 16
cores at 32x32x16).  With 2 or 3 schedulable CPUs, ``import gkx`` sets
``--xla_cpu_multi_thread_eigen=false`` unless ``XLA_FLAGS`` already names
that flag: on 2 and 3 CPUs XLA:CPU deadlocked on nonlinear runs (jax 0.11.2).

Shift-invert preconditioners
----------------------------

Shift-invert Arnoldi solves each shifted system with complex FGMRES (unitary
Givens rotations), starting from zero.  It reports the physical residual
``||b - A x||``; tolerance, restart length, iteration limit and preconditioner
are user settings, and a failed residual gate is never turned into a finite
success value.

``shift_preconditioner`` selects the right preconditioner:

* ``"auto"`` (default) is ``"pr3-cm"``, with the inner cycle raised to at
  least restart 150 and maxiter 600. See "Eigensolver policy" in
  :doc:`algorithms` for why;
* ``"hermite-line"`` and ``"field-corrected"`` can be named directly;
* ``"pr3-cm"`` is the structured Peaceman--Rachford splitting described in
  :doc:`numerics`; it is also an ``implicit_preconditioner`` for the implicit
  time step.

``pr3-cm``
~~~~~~~~~~

``pr3-cm`` splits the shifted operator into a streaming half, inverted by the
Hermite line solve, and a z-local half, a batch of ``(l, m)`` blocks, and runs
three double sweeps between them.  The setup is one jitted function on the
device: ``3 Nm`` probes of the field-free z-local operator (``Nl Nm`` for
dense blocks), the field response and the transposed field solve, and a
factorization that is the only step depending on the shift; the factors enter
the jitted solve as an operand.

``shift_precond_block_solve`` chooses how the z-local block is inverted:

``"auto"`` (default)
   block-Thomas elimination in the Laguerre index (species folded in), with
   the Schur inverses stored,
   plus a Woodbury correction of rank one per active field; the dense batched
   inverse when collisions are on or the perpendicular velocity is the nodal
   mu grid, whose operators couple every Laguerre index. The choice and its
   reason are in ``EigenSolveStatus.inner["preconditioner_setup"]``.
``"block-thomas"``
   the structured solve, or an error when it does not reproduce the operator.
``"dense"``
   the dense batched inverse.

An eager build checks the block model against the z-local operator on a random
vector: a structured model is held to 10 times the dense model's defect at the
working precision, a structure the rule misjudged falls back to the dense
blocks under ``"auto"``, and an operator the dense blocks do not reproduce
(zonal rows under adiabatic electrons) is refused. A traced build refuses a
state with several ``ky`` and ``kx`` by shape. Factors above
``PR3_MAX_FACTOR_BYTES`` (4 GiB) are refused.

Measured on the shipped Cyclone deck (``examples/01_linear_tokamak/case_full.toml``)
at ``Nz=96``:

* ``pr3-cm`` reaches the ``1e-4`` inner tolerance in 252 unrestarted
  iterations; ``hermite-line`` leaves 0.549 after 600;
* with ``pr3-cm`` the shift-invert pair certifies (residual ``3.25e-07`` at
  ``Nl=4, Nm=8``, ``1.67e-07`` at ``Nl=8, Nm=24``) and agrees with
  ``adaptive`` to eight significant figures in the growth rate;
* at the default ``shift_restart=20`` even ``pr3-cm`` stalls (GMRES(20) x 15
  leaves 0.177).  Raise ``shift_restart`` and ``shift_maxiter`` together with
  it.

Linked boundaries
~~~~~~~~~~~~~~~~~

On a linked boundary the eigen routes solve on the modes the linked chains
couple.  Only the linked parallel derivative, its kz hypercollisions and the
chain end damping couple ``(ky, kx)`` modes, so a kx row outside the dealiased
``Nakx`` set has no coupling to the chains and contributes only undamped drift
eigenvalues next to a physical shift.  Seeds and every Krylov, power-iteration
and inner GMRES vector are projected onto the chain modes, and
``sparse_shift_invert`` assembles only their columns (2560 of 4096 unknowns on
the Nx=8 linked Cyclone pilot).  Returned eigenvectors keep the full state
shape with exact zeros on the other rows, and certification applies the
unprojected operator, so unexpected coupling fails the residual gate.  Periodic
boundaries and full-cover linked grids (for example Nx=1 at one ky) are
unchanged; a seed with no chain component raises ``ValueError``.

Sparse shift-invert
~~~~~~~~~~~~~~~~~~~

``method="sparse_shift_invert"`` assembles the sparse operator 64 columns at a
time and factors the complete shifted operator through the optional SciPy
backend.  It needs ``shift`` from a coarse solve or continuation point and
certifies every candidate with the original JAX operator.  The SOLVAX bridge
reuses the same factors for the adjoint inverse in implicit eigenpair AD.  It is
eager and CPU-factorized.

State intake on linked boundaries
---------------------------------

On a linked boundary the runtime zeroes the rows the chains never reach in
every state it did not build itself: a user ``initial_state`` passed to
``run_runtime_linear``, and a restart or init file named by ``init.init_file``.
This matches GX, which masks after ``restart_read``.  The runtime's own initial
conditions seed only the dealiased ``1 + 2 * ((Nx - 1) // 3)`` kx rows, which
the chains cover, so nothing GKX builds is changed; periodic decks and
full-cover linked grids have no mask.

The mask is applied at intake only.  The chains are closed under the whole
right-hand side: a state that is zero outside them has a right-hand side that
is exactly zero there, in the linear operator and in the nonlinear bracket,
whose output the two-thirds mask restricts to the covered rows on a full grid.
No per-step operation is added.

Why the mask is needed: off-chain content is decoupled and undamped, so no
growth-rate fit or certified eigenpair reads it, but
:func:`~gkx.operators.moments.distribution_free_energy` and the resolved ky/kx
spectra sum over every row, and a linear ky-selected grid carries an all-true
dealias mask, so the sums would count it forever.  On a nonlinear grid the ExB
bracket takes the *unmasked* state into real space, so off-chain content also
aliases back onto the chain rows and changes the physics.

:func:`~gkx.operators.linear.cache_builder.linked_chain_cover_mask` returns the
covered ``(ky, kx)`` modes for a deck, and
:func:`~gkx.operators.linear.cache_builder.mask_off_chain_rows` applies them to
a state; both cost ``O(Nz + Nky * Nkx)`` and return ``None`` and the state
unchanged when every row is reachable.  A caller holding a built cache (every
nonlinear entry point does) reads the same cover with
:func:`~gkx.operators.linear.linked.linked_cover_mask_from_cache` and applies it
with :func:`~gkx.operators.linear.linked.mask_supplied_state`.

Supplied states below the runtime
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The same rule holds at the library entry points that accept a caller-built
state: ``PreparedSimulation.solve(initial_state=...)`` on the object
``gkx.prepare`` returns,
``integrate_nonlinear_explicit_diagnostics_state``, the differentiable
objective :func:`~gkx.solvers.nonlinear.transport_window.nonlinear_heat_flux_window`,
and the raw drivers
:func:`~gkx.solvers.nonlinear.diagnostics.integrate_nonlinear` and
:func:`~gkx.solvers.nonlinear.diagnostics.integrate_nonlinear_cached`.
Each projects the state onto the linked chain cover; none rejects it.  At
the raw drivers the projection runs once, in ``integrate_nonlinear_cached``
(``integrate_nonlinear`` builds a cache and delegates), before the scan is
built: one ``where`` whose instruction count does not grow with ``steps``.

Projection, not rejection: these entry points are traced, so an error
condition would have to read values a tracer does not have, and on a concrete
array it would force a host synchronization on every call.  The runtime above
them already projects, so rejecting here would make two doors into the same
solver disagree.

What the projection does and does not change:

* it is a ``where`` against a mask fixed by the deck's topology, never a branch
  on the state's values, so it holds under ``jit`` and reverse-mode AD;
* the cotangent of a supplied state is exactly zero on the off-chain rows
  and bitwise unchanged on the chain rows;
* ``nonlinear_heat_flux_window`` keeps its gradient contract (the saturated
  state is detached; only ``geom`` and ``params`` carry derivatives); the
  projection changes the trajectory the window starts on, not what is
  differentiated;
* periodic decks and full-cover linked grids get ``None`` and the same state
  object back.

On a full nonlinear grid the chain cover equals the two-thirds dealias
mask, so free energy and spectra already exclude off-chain rows; what the
projection protects is the bracket.  On a linked Cyclone grid at Nx8/Ny8/Nz16
with a saturated-amplitude broadband state, one right-hand side's chain rows
move ``2.37e-02`` relative when off-chain content is present.  The effect is
quadratic in amplitude (``2.37e-04`` at ``max|G| = 1e-2``), so a linear-seed
state shows almost nothing and a saturated restart shows all of it.

Eigenpair certification
-----------------------

``KrylovConfig()`` and ``dominant_eigenpair`` default to ``method="auto"``:
the Hermite-banded direct shift-invert (``banded``) when its block arrays fit in
memory, the residual-certified ``adaptive`` eigensolve when they do not or when
the banded pair is rejected.  ``power_iters`` defaults to 40 in both.  No method
returns a pair above its original-operator residual gate
:math:`\lVert Av-\lambda v\rVert/\max(\lVert Av\rVert,|\lambda|\lVert v\rVert)`:

* ``adaptive``, ``banded``, ``shift_invert`` and ``sparse_shift_invert`` raise when their
  gates reject the pair;
* ``power``, ``propagator`` and ``arnoldi`` return a Rayleigh or Ritz pair
  without a convergence test of their own.  The pair is checked against
  ``certifiable_residual_tolerance(shift_outer_residual_tol, dtype)``, the same
  gate as shift-invert, and a failing pair raises ``RuntimeError`` with the
  residual and tolerance;
* ``certify=False`` (on ``KrylovConfig`` or ``dominant_eigenpair``) is the
  explicit opt-out for these three raw routes only.  The pair is returned and
  the status callback reports it as uncertified, with its residual.  It does
  not relax the other gates;
* a zero or non-finite eigenvector has infinite residual, so a breakdown that
  returns ``(0, 0)`` cannot pass any gate;
* the ``banded`` and ``sparse_shift_invert`` gates also admit the rounding floor of
  :math:`Av`, ten times :math:`\epsilon\lVert A\rVert/|\lambda|` (with
  :math:`\lVert A\rVert` measured on a random vector), capped at
  :math:`\sqrt{\epsilon}`. In ``float32`` the s-alpha Dannert--Jenko TEM pair at
  ``(4, 12)`` has residual 1.55e-4, 0.9 of that floor; the fixed
  :math:`1000\epsilon` gate (1.2e-4) refused it, and spurious pairs sit 25 to 80
  times above the floor.

A small residual says the pair is an eigenpair, not that it is the fastest one.
Without a shift, ``banded`` starts from a dense truncation of the operator and
converges the Ritz values nearest it, so it also checks dominance. The Cayley
step :math:`x \mapsto x + 2h(A-(\ell+h)I)^{-1}x`, with :math:`\ell` the pair's
growth rate and :math:`h` the drift frequency :math:`k_y\max(a/L_T, a/L_n)`,
multiplies an eigenvalue :math:`\lambda` by
:math:`|\lambda-\ell+h|/|\lambda-\ell-h|`, which exceeds one exactly when
:math:`\mathrm{Re}\,\lambda > \ell`, whatever the frequency. It is the Cayley
transform :math:`(A-\sigma I)^{-1}(A+\nu I)` of SLEPc's spectral transformations
with :math:`\sigma=\ell+h`, :math:`\nu=h-\ell`; Meerbergen, Spence and Roose
(BIT 34, 409 (1994)) use it to detect rightmost eigenvalues and note that it can
miss those with large imaginary parts. A state that grows by more than 1% per
step over the last quarter of 100 steps refuses the pair and its Rayleigh quotient
is the next shift; if that shift leads back to the same pair, the growth was the
polynomial growth of a defective or clustered pair and the pair is accepted. A
non-finite state, or three refusals, end the route and ``auto`` uses
``adaptive``. A mode a gap :math:`\delta` right of the pair gains
:math:`2\delta h/(h^2+\omega^2)` per step, so the check finds gaps above about
three times :math:`(h^2+\omega^2)/(200h)`; closer to the threshold, whether the
mode emerges in 100 steps depends on its share of the start. On the s-alpha
Dannert--Jenko TEM deck at ``(Nl, Nm) = (8, 24)`` the truncation sits on a damped
oscillator at :math:`-0.002+12.96i` and the nearest converged pair is the damped
:math:`-0.043+0.158i`; one Cayley check finds the TEM at :math:`0.611+1.202i`.
An explicit ``shift`` asks for the mode near it and is not checked.

The check cannot see every faster mode. With a real pole, a mode :math:`\delta`
right of the pair at frequency :math:`\omega` gains at most
:math:`\operatorname{asinh}(\delta/|\omega|)` per step over all :math:`h`
(at :math:`h=\sqrt{\delta^2+\omega^2}`), under 1% whenever
:math:`|\omega|>100\,\delta`, however long the probe. On a damped-only Cyclone
deck (``examples/01_linear_tokamak``, ``a/L_T = 0.3``, ``(8, 16)``, 3072
unknowns) whose rightmost eigenvalue is :math:`-0.00390+2.473i`, a dense
estimate truncated to 1024 unknowns gives the pair :math:`-0.00589+0.771i`:
six modes lie right of it and none can gain more than 0.00105 per step.
Truncated to 256 unknowns it gives :math:`-0.0104-1.540i`; two modes gain up to
0.028 per step at :math:`h=0.24`, but the 100-step probe measured 0.00097
per step: from a random start they dominate only after about 130 steps. Both pairs
have residuals below :math:`10^{-12}`. ``EigenSolveStatus.dominance_verified``
(``eigen_dominance_verified`` in a run's summary) says what was shown. It is
true only when the dense estimate was the whole operator (at most 3072 unknowns)
and the pair is identified with its rightmost eigenvalue: within
:math:`e = r|\lambda|/(1-r) + \epsilon_{32}\lVert A\rVert_F` of it (:math:`r` the
pair's relative residual, at most :math:`\sqrt{\epsilon_{32}}`, and the second
term the rounding of the complex64 blocks), with no other dense eigenvalue within
:math:`10e` and the next one more than :math:`10e` to its left. It is false (not
established, never disproved) otherwise, for ``auto`` or ``banded`` past a
truncated estimate and for ``adaptive``, and ``None`` for an explicit shift and the
raw routes. :math:`e` holds no eigenvalue condition number, so for an
ill-conditioned rightmost eigenvalue the flag is not guaranteed in either
direction. On the damped deck above even the whole-operator estimate leaves it
false: the rightmost leads the next by :math:`2.2\times10^{-4}` and
:math:`10e = 6.7\times10^{-4}`. Production grids exceed 3072 unknowns, so their
pairs are reported unverified: still eigenpairs, and on every growing case
compared with a dense operator the rightmost one, but a damped-only spectrum can
hide a slower-decaying mode at another frequency. A Krylov run whose eigenvalue is
damped and not verified warns that it is an eigenvalue near the shift, not
established as the least damped; quote it as such.

The raw ``"propagator"`` (``KrylovConfig.method``) and ``"power"``
(``dominant_eigenpair(method=...)``) routes return unchecked pairs; on the
linked Cyclone deck the propagator route lands on the wrong branch with
relative residual 0.98--1.00. Code that relies on the raw routes must name the
method, and pass ``certify=False`` if it knowingly accepts an unconverged pair.

Why the default is not ``pr3-cm`` shift-invert
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Matrix-free shift-invert with ``pr3-cm`` certifies on the shipped Cyclone deck but is not
cheaper.  Against a same-session ``adaptive`` control, every arm certified
against the original operator, in matvec-equivalents to a certified pair:

.. list-table::
   :header-rows: 1

   * - ``(Nz, Nl, Nm)``
     - ``adaptive``
     - best certified ``pr3-cm``
     - ratio
   * - ``(96, 4, 8)``
     - 33,916
     - about 57,000 (dense block solve)
     - 1.7x more
   * - ``(96, 8, 24)``
     - 96,700
     - about 220,000 (block-Thomas)
     - 2.3x more

Shift-invert costs more at every preconditioner apply cost observed over
eighteen interleaved timing rounds.  The gap is the preconditioner apply: the
inner-iteration counts alone, 13,996 and 24,188, are *below* the control's
operator applications, so the route is apply-bound, not iteration-bound.  An
inexact-Krylov tolerance schedule is not implemented; it needs a
per-Arnoldi-step original-operator residual, which the restarted loop does not
compute.

Solver status on results
------------------------

Runtime results carry the status of the solve that produced them:

* ``RuntimeLinearResult.eigen_status`` (``EigenSolveStatus``) is set on Krylov
  runs.  ``residual`` is the original-operator relative residual of the
  returned pair, ``tolerance`` the gate its route applied, ``certified``
  whether it passed and ``route`` the method that produced the pair; a
  shift-invert fallback names its fallback method.  ``inner`` summarizes the
  inner FGMRES solves of the shift-invert build that produced the pair
  (converged, unconverged and total solves, maximum relative residual,
  iterations, tolerance and preconditioner) and is ``None`` for other routes.
  ``dominant_eigenpair(..., return_status=True)`` returns it as a third
  element.  Every gate raises, so ``certified`` is ``False`` only for a raw
  route called with ``certify=False``.  ``resolution_below_minimum`` is
  ``True`` when the run had ``Nl < 2``, ``Nm < 4`` (per species where a species
  names its own counts) or fewer than 8 points on the field line; the run then
  also raised one ``gkx.case_paths.ResolutionWarning`` (a ``RuntimeWarning``
  subclass).  The pair is still certified: the residual says the eigenpair
  solves the discretized operator, not that the grid resolves the physics.  A
  mu-grid run (``mu_vperp_max``) skips the ``Nl`` minimum, because its Laguerre
  axis holds nodes.
* ``implicit_solve`` (``ImplicitSolveSummary``) on ``RuntimeLinearResult`` for
  ``method="implicit"`` and on ``RuntimeNonlinearResult`` for IMEX runs
  summarizes every GMRES solve of the run: the largest SOLVAX true relative
  residual ``||b - A x|| / ||b||``, the most iterations one solve used, the
  number of solves and the number that did not converge.
* ``summary()`` flattens both into scalar ``eigen_*`` and ``implicit_*`` keys,
  which are ``None`` where no such solve ran.  ``*.summary.json`` (written by a
  prefix run, by the ``--out`` JSON form and as the sidecar of a NetCDF bundle)
  records the same keys.  Both read
  :func:`~gkx.solvers.linear.implicit.implicit_solve_payload` and
  ``gkx.solvers.linear.krylov.eigen_status_payload``, so they cannot drift
  apart.
* ``summary()`` of a nonlinear run with diagnostics adds ``rejected_steps``,
  ``chain_factor_residual`` and ``status`` (``step_status_payload``).
  ``rejected_steps`` is an integer: the ``rk4-pi`` steps rejected during this
  call (state kept, ``dt_t = 0``), counted before output striding, added over
  the chunks of the run and 0 for a stepper that cannot reject. A resumed run
  counts only its own leg.  ``chain_factor_residual`` is the largest residual
  measured when the IMEX chain factor was built, ``None`` where no factor was
  built or the residual is not finite.  ``status`` is ``"uncertified"`` when
  that residual is not finite or above its gate, ``"ok"`` otherwise.  The gate
  is ``CHAIN_RESIDUAL_GATE`` (1e-6) in float64 and
  ``CHAIN_RESIDUAL_GATE_FLOAT32`` (1e-2) in float32: a float32 run accepts the
  factor up to 5e-2, its round-off alone leaves 3e-4 to 5.5e-3 on the shipped
  decks, and a structural error leaves 2.6e-2 or more.  The three also appear as attributes of the NetCDF
  ``Diagnostics`` group and in ``*.summary.json``.

The time scans carry ``ImplicitSolveStats``, four scalars, through
``lax.scan`` and ``fori_loop``; no host callback runs inside a traced scan.
The IMEX diagnostics and sheared IMEX scans fold one ``ImplicitSolveStats``
leaf per implicit solve (three per step under ``sspx3``); the explicit sheared
methods keep their carry unchanged.

Non-convergence raises at the host boundary.  A traced step cannot
raise, so ``run_runtime_linear`` and ``run_runtime_nonlinear`` check the
carried stats after the scan returns and raise ``RuntimeError`` with the
unconverged count, the maximum relative residual and the maximum iterations.
Neither returns a trajectory with an unconverged implicit step.  The library
integrators stay traceable and do not raise: ``integrate_linear``,
``integrate_linear_diagnostics``, ``integrate_linear_from_config``,
``integrate_nonlinear``, ``integrate_nonlinear_from_config``,
``integrate_nonlinear_imex_cached``, ``integrate_nonlinear_imex_diagnostics``,
``integrate_nonlinear_explicit_diagnostics``, ``integrate_nonlinear_sheared``
and ``integrate_nonlinear_sheared_transport`` accept
``return_solve_stats=True`` and append the stats (``None`` for methods without
an implicit solve).  ``integrate_nonlinear_sheared_transport`` returns them as
the trace's ``solve_stats`` field.  A caller that wants the runtime's refusal
applies :func:`~gkx.solvers.linear.implicit.require_converged_implicit_solves`
to the stats.

Cost.  Callers that do not request the stats compile the same graph, because
XLA removes the unused carry.  Requesting them reads SOLVAX's recomputed true
residual, one operator application per implicit solve, plus about twenty
instructions of scalar folds.  On a 4x4x8, Nl=2, Nm=4 implicit linear scan the
optimized HLO grows from 3834 to 4443 instructions (FFT 16 to 20).  No jit
static argument or compile key is added.

One nonlinear diagnostics graph
-------------------------------

``gkx.prepare`` keeps a compiled scan and runs it through ``simulation.solve()``;
``integrate_nonlinear_explicit_diagnostics_state`` is the function entry point,
and the one ``run_runtime_nonlinear`` reaches on its fixed-window, chunked and
sharded routes.  Both compile the same jitted graph and return bitwise
identical arrays for the same inputs, in ``float32`` and under
``JAX_ENABLE_X64``.  Compare them with exact equality;
``tests/unit/nonlinear/test_nonlinear.py`` does, over every output array, for
RK3 and RK4 and for fixed and adaptive steps.  Value and reverse-mode gradient
match bit for bit.

The one remaining difference is the state dtype.  A prepared object freezes the
dtype of the ``G0`` it was built with and casts every later state to it; the
function entry point takes the dtype it is handed.  Scaling ``G0`` by a
``float64`` scalar under ``JAX_ENABLE_X64`` and feeding it to only one of them
runs the two at different precisions.

Cost.  Nothing to opt into, and no step costs more.  On the shipped Cyclone
deck at 32x32x24, Nl=2, Nm=4, against a scan compiled outside ``jit``: RK3
``copy`` ops fall from 226 to 85 and the bytes written by copies and
concatenates rise 0.47%; the graph carries its cache, parameter and policy
arrays as module literals (6,553,260 bytes).  One jit replaces about sixty
small modules, so eight successive chunked calls at 16x16x24 peak at 826 MB
resident instead of 1,200 MB.

One adjoint window graph
------------------------

:func:`~gkx.solvers.nonlinear.transport_window.nonlinear_heat_flux_window`, the
route a transport optimization takes, runs its differentiated scan as one
``jax.jit`` graph that is compiled once and reused for matching shapes, dtypes,
topology and static options (GKX 2.3.0; earlier releases recompiled on every
call).  Host-side work stays outside the graph: the linked cache build (its
``jtwist`` is an integer read off the shear), the quadrature weights, the
chain-cover projection of the supplied state, and the Hermitian projector's
``ky`` layout, which crosses the boundary as a hashable signature.  Every array
is an argument, not a captured constant, so the same executable serves the
next geometry an optimizer proposes.

Shipped Cyclone deck at 16x16x12, Nl=2, Nm=4, six-step RK3 window
differentiated with ``jax.value_and_grad``, XLA:CPU, jax 0.10.2, two runs of
three timed calls:

.. list-table::
   :header-rows: 1
   :widths: 22 24 54

   * - ``ky`` layout
     - compilations per call
     - wall per call
   * - two-sided
     - 13 -> 0
     - 4.92-5.36 s -> 0.139-0.141 s (37x)
   * - half-spectrum
     - 13 -> 0
     - 7.04-7.36 s -> 0.112-0.116 s (63x)

The first call also falls, 11.0 s to 7.3 s and 12.4 s to 6.8 s.

Identity.  Value and both adjoint components are bitwise unchanged against
the per-call route in 20 of 26 gate configurations (every one using the default
``checkpoint=True`` except RK2 under x64), across RK2/RK3/RK4, two-sided and
half ``ky``, a window tail, the uncompressed FFT path, exact Laguerre
quadrature and an electromagnetic KBM deck, in ``float32`` and x64.  The other
six move by 1 to 11 ``float32`` ulps or 1 to 3 double ulps, inside the window's
measured ``float32``-vs-``float64`` roundoff of 48 ulps.  They follow from
taking the grid and quadrature weights as operands.  The window mean is taken
outside the graph: inside it XLA fuses the divide into the scan's
accumulation, and four configurations that are bitwise with the divide outside
move by one ulp.

The discrete adjoint, checkpoint schedule, gradient contract and the warning at
the divergence knee are described in :doc:`nonlinear_autodiff`.

Differentiable eigenmodes
-------------------------

``adaptive_propagator_eigenpair`` is the opt-in matrix-free path for linear and
quasilinear objectives.  It:

* estimates a stable RK4 step from broadband spectral probes;
* extracts several leading-growth candidates from a long-horizon propagator;
* certifies every pair against the original continuous operator;
* tracks a requested branch with right or biorthogonal overlap; and
* uses an implicit reverse rule for eigenvalue and eigenvector observables.

It avoids the ``O(n^2)`` dense matrix, but the explicit filter is slow at high
Hermite resolution.  Details are in :doc:`differentiable_eigensolver`.

Optional damping
----------------

The linear operator supports:

* Lenard--Bernstein diagonal damping with rate ``nu``;
* velocity-space hyper-collisions controlled by ``nu_hyper_l``,
  ``nu_hyper_m``, ``nu_hyper_m_const``, ``nu_hyper_lm`` and their exponents.
  The Laguerre channels reach the distribution only through the
  constant-coefficient branch, so they need ``hypercollisions_const``; see
  :ref:`velocity-regularization`; and
* smooth field-aligned end damping at the rate ``[time] damp_ends_rate``
  over ``damp_ends_widthfrac`` of the chain (:ref:`end-damping`).

Each can be disabled or refined independently in resolution studies.

Performance caching
-------------------

``LinearCache`` stores geometry-dependent gyroaverages, drift coefficients,
linked-chain maps, and masks outside the time loop.  ``build_linear_cache``
constructs it; the runtime integration entry points build and reuse it
automatically.

Growth-rate extraction
----------------------

For

.. math::

   \phi(t) \approx \exp[(\gamma - i\omega)t],

GKX fits :math:`\log|\phi|` and unwrapped phase against time.
``fit_growth_rate_auto`` scans for the most exponential window and is used by
the Cyclone harness when ``auto_window=True``.
