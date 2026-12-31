Validation
==========

Validation separates operator identities, numerical convergence and physical
comparison. Passing one layer does not establish the others. Run checks on
the source revision, precision and backend used for the intended calculation.

Operator and integration checks
-------------------------------

The test suite covers spectral derivatives, basis and quadrature identities,
field solves, collision invariants and dissipation, explicit and implicit
time integration, restart continuity and diagnostic normalization. Tests for
optimized or parallel routes compare them with the serial reference operator.

Run focused tests from the repository root, for example:

.. code-block:: bash

   python -m pytest tests/validation/physics_gates/test_collision_physics.py
   python -m pytest tests/unit/objectives/test_autodiff_solver_objectives.py

These commands execute bounded checks. They do not rerun a complete physical
convergence campaign. See :doc:`testing` for the test groups and coverage policy.

Linear physical comparisons
----------------------------

Landau damping, wave dispersion, instability growth and zonal response each
need a declared analytical or independent numerical reference. State the
normalization, collision model and observable used by the reference. In a
finite Hermite expansion, phase mixing can recur; distinguish a transient
initial-value fit from an eigenmode of the regularized finite operator.

For initial-value fits, vary the analysis window and diagnostic cadence and
check competing modes. For eigenmodes, inspect the full-operator residual,
branch identity and conditioning. Increase velocity and spatial resolution,
and vary timestep, domain and numerical regularization independently.
Residual certification is an algebraic check on the chosen discretization.

Kinetic Alfven wave
-------------------

Run the single wave check from the repository root. Set ``GKX_RUN_MANUAL=1``
to include the full scan and the known GX damping discrepancy (about 17 %).

.. code-block:: bash

   JAX_ENABLE_X64=1 GKX_X64=1 python -m pytest -q -s -m slow tests/validation/physics_gates/test_kinetic_alfven_wave.py

``benchmarks/cases/kaw_linear.toml`` is a slab kinetic Alfven wave
(:math:`\hat\beta=\beta/(2m_e/m_i)=10`, :math:`m_e/m_i=5.447\times10^{-4}`,
:math:`T_i=T_e`, :math:`k_\parallel=1`). The reference is the root of the linear
gyrokinetic dispersion relation of a uniform two-species plasma, the determinant
of Howes et al., ApJ 651, 590 (2006), Eq. (C15), solved with the Fried-Conte
function; Eqs. (41) and (C16) are :math:`A` times that determinant. The paper
uses :math:`v_{th}=\sqrt{2T/m}`, so its :math:`k_\perp\rho_i` is
:math:`\sqrt2\,k_y` of the deck, and :math:`\omega=\bar\omega\,k_\parallel v_A`
with :math:`v_A=\sqrt{2/\beta}` in GKX units. The standing wave of a real initial
density perturbation is fitted as :math:`A e^{\gamma t}\cos(\omega t+\varphi)` over
:math:`[t_{\max}/4,t_{\max}]`. Each row is one run of
``tests/validation/physics_gates/test_kinetic_alfven_wave.py`` (float64,
:math:`(N_l,N_m,N_z)=(16,64,16)`, :math:`t_{\max}=1.25`):

.. list-table::
   :header-rows: 1

   * - :math:`k_y\rho_i` (GKX)
     - root :math:`\omega,\ \gamma`
     - GKX :math:`\omega,\ \gamma`
     - difference in :math:`\omega`, :math:`\gamma`
   * - 0.01
     - 13.5479, -2.694e-4
     - 13.5480, -2.773e-4
     - +3e-6, +2.9 %
   * - 0.1
     - 13.6590, -0.02691
     - 13.6636, -0.02763
     - +3.4e-4, +2.6 %
   * - 0.3
     - 14.5257, -0.2404
     - 14.5675, -0.2413
     - +2.9e-3, +0.4 %
   * - 1.0
     - 22.0798, -2.4982
     - 21.9620, -2.1295
     - -5.3e-3, -14.8 %

The damping is not converged in :math:`N_m`. At :math:`k_y\rho_i=0.01` the fitted :math:`\gamma` is
:math:`-2.81\times10^{-4}`, :math:`-2.77\times10^{-4}` and :math:`-2.32\times10^{-4}` at
:math:`N_m=32,64,128`, against the root :math:`-2.69\times10^{-4}`; with the hypercollisions off it
drifts to :math:`+1.3\times10^{-4}` over the late windows. At :math:`k_y\rho_i=1` it is
:math:`+1.4\%`, :math:`-15\%` and :math:`+7` to :math:`+18\%` from the root, and the signal also
carries the slow-wave roots :math:`(1.65,-1.36)` of the same relation, so the one-mode fit moves
by several per cent with the window. That row is recorded as an expected failure in the test. Doubling
:math:`N_l` or :math:`N_z`, or halving the time step, changes nothing visible in the fit (checked at
:math:`k_y\rho_i=1`). The frequency is within 1 % of the root at every row at the deck resolution; at
:math:`k_y\rho_i=1` it moves to :math:`+1.5\%` at :math:`N_m=32` and :math:`+1.6` to :math:`+6.9\%` at
:math:`N_m=128`.

The long-wavelength form :math:`\omega^2=k_\parallel^2v_A^2[1+k_\perp^2(\tfrac34\rho_i^2
+\rho_s^2)]` (:math:`\rho_i=\sqrt{T_i/m_i}/\Omega_i`, :math:`\rho_s=\sqrt{T_e/m_i}/\Omega_i`)
agrees with the root to 0.05 % in :math:`\omega` at :math:`k_y\rho_i=0.1`. Its remainder is
:math:`-\tfrac32\beta_i\kappa` with :math:`\kappa=k_\perp^2(\tfrac34\rho_i^2+\rho_s^2)`, plus
:math:`O(\kappa^2)`, plus :math:`O(m_e/m_i)`.

Zonal-flow response
-------------------

``benchmarks/cases/collisional_zonal_response.toml`` is the Rosenbluth-Hinton
protocol [RH98]_: a linear run at :math:`k_y=0`, :math:`k_x\rho_i=0.05`, with
adiabatic electrons, :math:`q=1.4`, :math:`\hat s=0.5`, :math:`\epsilon=0.1`
and an initial ion density perturbation uniform along the line. The observable
is the flux-surface average :math:`\langle\phi\rangle(t)/\langle\phi\rangle(0)`,
the Jacobian-weighted sum over :math:`z` of ``RuntimeLinearResult.field_history``
built by :func:`gkx.diagnostics.modes.zonal_response`, which also supplies the
:math:`t=0` value. The fit ``signal`` of the result is the midplane value of
one point of the line and is not this quantity.

Collisionless residual. The formula :math:`1/(1+1.6\,q^2/\sqrt\epsilon)` gives
0.0916. The GAM-averaged residual over :math:`t\in[100,300]`, which averages
whole GAM periods (:math:`\omega_{\rm GAM}=1.007\,v_t/a`, undamped at this
:math:`q`), converges from above as the velocity space is resolved:

.. list-table::
   :header-rows: 1

   * - :math:`(N_l,N_m)`
     - (4, 8)
     - (6, 16)
     - (8, 24)
     - (12, 36)
     - formula
   * - residual
     - 0.117
     - 0.100
     - 0.095
     - 0.093
     - 0.0916

This table uses ``benchmarks/cases/collisional_zonal_response.toml``
(:math:`N_z=32`, :math:`\Delta t=0.005`, averaged over :math:`t\in[100,300]`,
giving 0.100 at :math:`(6,16)`); the shorter tutorial deck
``examples/14_zonal_flows/run.py`` (:math:`N_z=16`, :math:`\Delta t=0.01`,
averaged over :math:`t\in[50,150]`) prints 0.0964 at :math:`(6,16)`.

At :math:`(8,24)` the residual at :math:`\epsilon=0.05, 0.1, 0.2` is 0.0757,
0.0953, 0.1234 against 0.0666, 0.0916, 0.1248, and at :math:`k_x\rho_i=0.025`
and 0.05 it is 0.0947 and 0.0953. The formula is the :math:`\epsilon\to0`
limit at :math:`k_x\rho_\theta\ll1`; the comparison at other :math:`\epsilon`
is at fixed velocity resolution, which is coarser for the narrower trapped region.

Oracle of each test. The s-alpha tests (:math:`q=1`, :math:`\epsilon=0.18`,
:math:`k\rho_\theta=0.28`; :math:`q=1.4`, :math:`k\rho_\theta=0.39`) assert the
residual of Xiao and Catto, Phys. Plasmas 13, 102311 (2006), Eqs. (13)-(16),
which keeps the finite-:math:`\epsilon` and finite-:math:`k\rho_\theta` terms
and is 0.1871 and 0.1068; the slow one runs :math:`N_m=32, 64, 128` at :math:`N_l=8`, 66 :math:`R_0/v_t`
and asserts the last step under 1% before the 3%. The Miller test asserts the GAM frequency
against the Sugama-Watanabe root (1.0218 :math:`v_t/a`) at 3% and keeps the
Rosenbluth-Hinton residual at 12% as a smoke bound: at :math:`k\rho_\theta=0.7`
the formula gives 0.0879, and the finite-:math:`\epsilon` (-9.9%) and
finite-:math:`k\rho_\theta` (+6.5%) terms nearly cancel.

Collisional damping. All four operators of :doc:`operators` act on the same
initial state and relax :math:`\langle\phi\rangle` to a common level of about
0.006 of its initial value, sixteen times below the collisionless residual and
independent of :math:`\nu` and of the operator. An exponential-plus-constant
fit over :math:`t\ge50` gives the decay rate: 0.0059, 0.0064 and 0.0134 at
:math:`\nu=0.005` for ``landau``, ``sugama`` (``improved_sugama`` equal) and
``lenard_bernstein``, and 0.0202, 0.0222 and 0.0332 at :math:`\nu=0.02`. The
block operators decay at about :math:`\nu` to :math:`1.3\,\nu`; the
Lenard-Bernstein operator, whose rate does not depend on the energy, faster.
GAM-averaged :math:`\langle\phi\rangle/\langle\phi\rangle(0)` at
:math:`(N_l,N_m)=(6,16)`, :math:`\epsilon=0.1`:

.. list-table::
   :header-rows: 1

   * - operator
     - :math:`\nu`
     - [50, 100]
     - [100, 150]
     - [150, 200]
     - [200, 300]
     - [300, 400]
   * - landau
     - 0.005
     - 0.0613
     - 0.0462
     - 0.0346
     - 0.0251
     - 0.0169
   * - sugama
     - 0.005
     - 0.0589
     - 0.0432
     - 0.0315
     - 0.0222
     - 0.0146
   * - improved_sugama
     - 0.005
     - 0.0589
     - 0.0432
     - 0.0315
     - 0.0222
     - 0.0147
   * - lenard_bernstein
     - 0.005
     - 0.0376
     - 0.0222
     - 0.0145
     - 0.0095
     - 0.0071
   * - landau
     - 0.02
     - 0.0221
     - 0.0116
     - 0.0082
     - 0.0067
     - 0.0061
   * - sugama
     - 0.02
     - 0.0201
     - 0.0104
     - 0.0075
     - 0.0064
     - 0.0059
   * - lenard_bernstein
     - 0.02
     - 0.0116
     - 0.0076
     - 0.0066
     - 0.0061
     - 0.0057
   * - landau
     - 0.05
     - 0.0104
     - 0.0071
     - 0.0064
     - 0.0062
     - 0.0060
   * - lenard_bernstein
     - 0.05
     - 0.0097
     - 0.0074
     - 0.0065
     - 0.0058
     - 0.0052

The level at :math:`\nu=0.02` is 0.0100, 0.0067, 0.0064 at :math:`(N_l,N_m)=(4,8),
(6,16), (8,24)`.

Comparison with Hinton-Rosenbluth and Xiao-Catto-Molvig. Not validated.
The decay rate does not agree: at converged velocity resolution GKX is 2--3
times slower than the formula, and which :math:`\nu_{ii}` the formula uses (a
factor of two) is open. Only the long-time level (at :math:`k\rho_p\ll1`) and its independence of
:math:`\nu` and of the operator are consistent with it. The primary papers
[HR99]_ and [XCM07]_ could not be retrieved: the publisher, repository and
mirror pages refused automated access. The formulas are read from two open
papers that quote them, [XCD07]_ Eqs. (24)-(26) and [Frei21]_ Sec. 5.2
Eqs. (5.1)-(5.2); their PDF text is partly garbled and the two agree. With :math:`\beta=\epsilon^2/q^2`,
:math:`\Theta=1.635\epsilon^{3/2}+\epsilon^2/2+0.36\epsilon^{5/2}` and
:math:`\Gamma=0.585\epsilon^{1/2}+0.529\epsilon`,

.. math::

   \frac{\langle\phi\rangle(t)}{\langle\phi\rangle(0)}
   = \frac{\beta}{1+\beta}\Big[1+\frac{1-\Theta}{\Theta+\beta}
   \exp\!\Big(-\frac{(1+\beta)\Gamma}{\Theta+\beta}\,\nu_{ii}t\Big)\Big],

which starts from the collisionless residual :math:`1/(1+q^2\Theta/\epsilon^2)`
(0.0811 for :math:`q=1.4`, :math:`\epsilon=0.1`; the GKX residual is 0.093 to
0.095) and relaxes to :math:`\beta/(1+\beta)=0.0051` independent of
:math:`\nu_{ii}`, at the rate :math:`3.80\,\nu_{ii}`. GKX's level, 0.0051 to
0.006 at :math:`t=300`--400, and its independence of :math:`\nu` and of the
operator agree with that.

The excess of the level over 0.0051 is the finite :math:`k\rho_p` that both
papers exclude. At :math:`\nu=0.05`, :math:`(8,24)`, landau, the mean over whole
GAM periods of :math:`t\in[150,200]` is 0.00682, 0.00551 and 0.00506 at
:math:`k_x\rho_i=0.05, 0.025, 0.01` (:math:`k\rho_p=0.70, 0.35, 0.14`), that is
+34%, +8.5% and -0.4% of 0.00508: the excess falls as :math:`(k\rho_p)^2`.
The Miller circle's own :math:`\langle B_p^2/B^2\rangle` is
:math:`a^2/(1+a^2)` with :math:`a=(\epsilon/q)/\sqrt{1-\epsilon^2}`, because
:math:`B_p/B_t` is constant on the surface; it gives 0.00513, 1% above
:math:`(\epsilon/q)^2/(1+(\epsilon/q)^2)`, so the geometry accounts for 1% of
the 24%. ``test_collisional_zonal_level_matches_hinton_rosenbluth`` asserts the
:math:`k_x\rho_i=0.01` value.

The decay rate is separated the same way, one factor at a time, on the
:math:`\nu=0.005` deck unless stated. The tail rate is the exponent of
:math:`\langle\phi\rangle` after three passes of a one-GAM-period moving average,
fitted for :math:`t\ge40` with the level fixed at 0.0051, in units of :math:`\nu`
(float64, :math:`(N_\ell,N_m)=(8,24)` unless stated; the first row of the
formula is 3.80):

.. list-table::
   :header-rows: 1

   * - Varied
     - Values (tail rate / :math:`\nu`)
   * - Definition of :math:`\nu`
     - none: the Landau operator with this :math:`\nu` has the like-species
       momentum relaxation rate :math:`1/\tau_i` of Braginskii, and the
       Xiao-Catto-Molvig operator built with the same :math:`\nu` (Lorentz
       scattering with :math:`\nu_D=\nu[\mathrm{erf}-G]/x^3` plus the
       momentum-restoring term, no energy diffusion) gives 1.43, against 1.47
       for ``landau``
   * - :math:`k_x\rho_i` = 0.05, 0.025, 0.01
     - 1.47, 1.52, 1.53 (finite :math:`k\rho_p` does not change the rate)
   * - operator: landau, sugama, lenard_bernstein
     - 1.47, 1.62, 2.81: the rate follows the operator's momentum
       relaxation rate (the Lenard-Bernstein one is 1.88 times larger)
   * - :math:`(N_\ell,N_m)` at :math:`\nu=0.005`, XCM operator
     - 1.43 at (8, 24), 1.83 at (16, 48); ``landau``: 1.47 at (8, 24), 1.76 at (12, 36)
   * - :math:`(N_\ell,N_m)` at :math:`\nu=0.002`, XCM operator
     - 1.92 at (12, 36), 2.31 at (16, 48), 2.32 at (24, 64)
   * - :math:`\nu` at (12, 36), XCM operator
     - 1.34 (0.01), 1.92 (0.002), 2.02 (0.001); ``landau``: 1.76 (0.005)

So the factor 2 is not the definition of :math:`\nu`, the operator or the
finite :math:`k\rho_p`. Most of it is velocity resolution at low collisionality
(1.4 at (8, 24) to 2.3 at (16, 48) and (24, 64) at :math:`\nu=0.002`). What
remains is a factor 1.6 between 2.3 and 3.80, and 1.6 in the integrated decay time
(the area of :math:`\langle\phi\rangle-0.0051` over time, about 17 against 10 for
both Eq. (94) and Hinton-Rosenbluth Eq. (33) at :math:`\nu=0.002`, the first 30
time units estimated). The tail of
Hinton-Rosenbluth Eq. (29) decays at 2.63 :math:`\nu` (Braginskii
:math:`\tau_{ii}` in units of this :math:`\nu`), which is between the measured
2.3 and the formula's 3.80; the single exponential of Eq. (94) is a resummation
of an expansion for :math:`p\tau_{ii}\gg1` continued to
:math:`p\tau_{ii}\sim\epsilon`, and the paper derives it by transit averaging,
which is a banana-regime result, whereas :math:`\nu_*=0.17` at
:math:`\nu=0.002` with the :math:`\nu_{ii}` of the formula (0.09 with the Braginskii one). Runs below :math:`\nu=0.002` or above :math:`(24,64)` need
a stable time integrator: with ``rk2``, :math:`dt=0.005` and no hypercollisions the
deck develops an exponentially growing mode of rate about 0.08 at
:math:`t\approx650` for :math:`(12,36)` and at :math:`t\approx200` for
:math:`(24,64)`, and ``rk4`` shows one at :math:`t\approx950` for the
:math:`\nu=0.001` XCM-operator run; the collisionless ``rk4`` run to
:math:`t=1400` is clean. The rate depends on what :math:`\nu_{ii}` is.
The extracted text of the source defines :math:`1/\tau_{ii}` as
:math:`4\pi e^4 n\ln\Lambda/(m^{1/2}(2T)^{3/2})`, which is GKX's ``nu``
(:math:`C=4.443`, the first convention in the warning of :doc:`operators`;
fixed at operator level by ``test_test_particle_flow_rate_is_the_deflection_plus_slowing_frequency``). [Frei21]_ use
:math:`C=4\sqrt\pi/3=2.363` (Braginskii), 0.532 times that, and agree with GENE
and with the formula. The first convention gives a decay twice as fast as GKX
at every resolution (mean :math:`|\ln(\mathrm{GKX}/\mathrm{formula})|` 0.61 at
:math:`(24,64)`, :math:`\nu=0.005`); the second converges to it with velocity
resolution:

.. list-table::
   :header-rows: 1

   * - :math:`\nu=0.005`, :math:`(N_l,N_m)`
     - (6, 16)
     - (12, 36)
     - (16, 48)
     - (24, 64)
   * - mean :math:`|\ln(\mathrm{GKX}/\mathrm{formula})|`, :math:`C=2.363`, :math:`40\le t\le350`
     - 0.65
     - 0.19
     - 0.13
     - 0.09
   * - :math:`\langle\phi\rangle/\langle\phi\rangle(0)` at :math:`t=50, 100, 200, 300`
     -
     -
     - 0.051, 0.028, 0.018, 0.010
     - 0.042, 0.029, 0.015, 0.010

and the formula (:math:`C=2.363`) gives 0.051, 0.033, 0.015, 0.0087 at the same
times (three-GAM-period moving average of the GKX trace). At :math:`\nu=0.002`,
:math:`(8,24)`, the same mean deviation is 0.23. The neoclassical collisionality
:math:`\nu_*=qR\nu_{ii}/(\epsilon^{3/2}\sqrt{2T/m})` is 0.23, 0.9 and 2.3 at
:math:`\nu=0.005, 0.02, 0.05` (Braginskii :math:`\nu_{ii}`). At :math:`\nu=0.02`
the deviation is 0.51 at :math:`(12,36)` and 0.48 at :math:`(24,64)`: converged in
velocity space and 2--3 times slower than the formula (0.0359 at :math:`t=40`
against 0.0202, 0.0108 at :math:`t=100` against 0.0064). At :math:`\nu=0.05`,
:math:`(12,36)`, the trace is 0.0445 at :math:`t=20` against 0.0151, and 0.0086
at :math:`t=60` against 0.0053; there the decay time is close to the GAM period
and the formula, a single pole started at the residual, has no GAM transient to
compare with. [Frei21]_ report agreement with the formula and with GENE at
:math:`\nu_*=3.1`, which GKX does not reproduce at this setup. The agreement is
therefore not established: the closeness of 10% at the finest resolution for
:math:`\nu_*\lesssim0.3` holds only if :math:`\nu_{ii}` of the formula is read as
the Braginskii one, which only the primary paper settles, and it fails at
larger :math:`\nu_*`.
The decay is not a single exponential; a fit of the moving average (level fixed
at 0.0051) gives 1.14, 1.63, 1.75, 1.88 :math:`\nu` at the four resolutions,
against :math:`3.80\times0.532=2.02\,\nu` for the formula.

``lenard_bernstein`` takes its damping from ``nu_hermite`` and ``nu_laguerre``,
which this deck sets to zero for the block operators. Without them its
conservation terms alone have eigenvalues of :math:`+\nu` and :math:`+2\nu` and
:math:`\langle\phi\rangle` grows exponentially (228-fold over 300 time units at
:math:`\nu=0.02`); the case is refused when a run combines that operator,
nonzero ``nu`` and no positive damping, that is when ``nu_hermite`` and
``nu_laguerre`` are both zero or either is negative, NaN or infinite. Set
``nu_hermite = 1`` and ``nu_laguerre = 2``.

The slow tests ``test_collisions_relax_the_zonal_flow_to_the_same_residual`` and
``test_collisional_tem_growth_rate_by_operator`` are regression pins of GKX's own
values (the 0.0063 level and the :math:`\nu_e=0.05` rates at :math:`(4,16)`), not
comparisons with another code or a published number. On a longer parallel domain
the TEM rates at :math:`(4,16)` converge to 0.2553, 0.2537 and 0.2543
(``landau``, ``sugama``, ``lenard_bernstein``, each :math:`\pm0.0005` over
``nperiod`` 6 and 8, and for ``lenard_bernstein`` also over ``ntheta`` and the
end-layer weight, 0.25 and 1, and ``nperiod`` 5 to 8, ``ntheta`` 32 and 48,
with ``t_max = 80``); the deck's ``nperiod = 2`` values are 3.7--4.2% below these
limits. The 1% test tolerance is above the 0.8% that the end-layer weight moves
the deck's rate and below that distance, so it is a regression bound, not an
accuracy claim.

Collisional trapped-electron mode
---------------------------------

``benchmarks/cases/tem_collisional.toml`` is a kinetic-electron mode on the
Cyclone Miller surface (:math:`q=1.4`, :math:`\hat s=0.8`, :math:`r/a=0.5`,
:math:`R/a=2.77778`) with :math:`T_e=T_i`, :math:`m_i/m_e=3670`,
:math:`a/L_{Te}=2.49`, :math:`a/L_n=2` and no ion temperature gradient. Its
fastest mode has :math:`\omega<0` (electron direction). Species ``nu`` is the
self-collision frequency in GKX units, :math:`\nu_i=\nu_e\sqrt{m_e/m_i}`; the
scan variable is :math:`\nu\equiv\nu_e`.

The three codes use different linear collision models:

- GS2 (8.2.1, ``collision_model = "default"``): Lorentz pitch-angle scattering
  plus energy diffusion with the energy-dependent Coulomb frequencies, number,
  momentum and energy restoring terms, and electron-ion scattering through
  ``zeff = 1``. ``vnewk`` is in units of :math:`\sqrt{2T/m}/a`, so
  ``vnewk`` :math:`=\nu/\sqrt2` for the electrons and the same factor for the ions.
- stella (master, ``collision_model = "dougherty"``): energy-independent
  Dougherty operator in :math:`(v_\parallel,\mu)` with momentum and energy
  conservation, self-species only. ``vnew_ref`` is the ion ``vnewk``;
  electrons get :math:`\mathtt{vnew\_ref}/\sqrt{m_e}`.
- GKX: ``landau`` and ``sugama`` models and ``lenard_bernstein`` of
  :doc:`operators`. ``lenard_bernstein`` is the model of the stella operator;
  ``landau`` of the GS2 one, which is a Lorentz plus diffusion approximation of it.

The GS2 and stella numbers on this page come from external runs. Their input files and raw outputs are not in the repository, so
those columns cannot be regenerated from it; only the GKX values are
reproducible here.

Units follow the Cyclone four-code convention: :math:`k_y^{\rm GKX}=k_y^{\rm GS2}/\sqrt2`,
:math:`\gamma^{\rm GKX}=\sqrt2\,\gamma^{\rm GS2}`, :math:`\nu=\sqrt2\,\mathtt{vnewk}`.

Collisionless growth rate at :math:`k_y\rho_i=0.3` (the first column is the
collisionless value at the resolution that column's values are reported at).
GS2 is converged in its grids (``ntheta = 64``, ``nperiod = 4``, ``negrid = 24``,
``ngauss = 12`` agrees with the production grid to 0.03%); stella and GKX are not:

.. list-table::
   :header-rows: 1

   * - code, resolution
     - :math:`\gamma`
   * - GS2
     - 0.3625
   * - stella, ``nzed`` 32 / 48 / 64 (``nperiod`` 2 / 3 / 4), ``nvgrid`` 16 / 24 / 32, ``nmu`` 8 / 12 / 16
     - 0.2997 / 0.3290 / 0.3405
   * - GKX :math:`(N_l,N_m)=(4,16),(6,16),(8,24),(12,32),(16,48),(24,64)`
     - 0.2795, 0.2927, 0.3112, 0.3256, 0.3389, 0.3448

Growth rate with collisions, :math:`k_y\rho_i=0.3`, in parentheses the ratio to
the collisionless rate of the same code and resolution:

.. list-table::
   :header-rows: 1

   * - :math:`\nu`
     - GS2
     - stella
     - GKX landau (4,16)
     - (6,16)
     - (8,24)
     - (12,32)
     - GKX lenard_bernstein (4,16)
   * - 0.01
     - 0.3217 (0.888)
     - 0.2879 (0.961)
     - 0.2712 (0.970)
     -
     - 0.2965 (0.953)
     -
     - 0.2733 (0.978)
   * - 0.05
     - 0.2666 (0.736)
     - 0.2498 (0.833)
     - 0.2448 (0.876)
     - 0.2481 (0.848)
     - 0.2552 (0.820)
     - 0.2604 (0.800)
     - 0.2450 (0.877)
   * - 0.1
     - 0.2304 (0.636)
     - 0.2132 (0.711)
     - 0.2187 (0.782)
     - 0.2161 (0.738)
     -
     -
     - 0.2112 (0.756)

At :math:`(4,16)` the Sugama and improved Sugama models give 0.2708, 0.2431 and
0.2156 at :math:`\nu=0.01, 0.05, 0.1` (improved Sugama identical to four
digits), the Landau operator 0.2712, 0.2448, 0.2187. At :math:`k_y\rho_i=0.5`
(collisionless 0.5208 GS2, 0.4605 stella, 0.4317 GKX at :math:`(4,16)`) the ratios at
:math:`\nu=0.01, 0.05, 0.1` are 0.927, 0.811, 0.730 (GS2), 0.975, 0.888, 0.803 (stella) and 0.976, 0.899, 0.829
(GKX landau, :math:`(4,16)`; lenard_bernstein 0.980, 0.910, 0.831).

Convergence of the GKX ``landau`` rates, :math:`k_y\rho_i=0.3`. These runs
integrate in time (``rk4``, :math:`\Delta t` 0.0005 to 0.0004,
:math:`t_{\max}=40`), because beyond :math:`(12,32)` the shift-invert Krylov solve
does not fit in memory (it reached 52 GB resident at :math:`(16,48)`); at
:math:`(4,16)` the Krylov rates are 0.2792 and 0.2444 at :math:`\nu=0` and 0.05,
within :math:`2\times10^{-3}` relative of the integrated ones.

.. list-table::
   :header-rows: 1

   * - :math:`(N_l,N_m)`
     - (4, 16)
     - (6, 16)
     - (8, 24)
     - (12, 32)
     - (16, 48)
     - (24, 64)
   * - :math:`\gamma(\nu=0)`
     - 0.2795
     - 0.2927
     - 0.3112
     - 0.3256
     - 0.3389
     - 0.3448
   * - :math:`\gamma(\nu=0.05)`
     - 0.2448
     - 0.2481
     - 0.2552
     - 0.2604
     - 0.2635
     - 0.2643
   * - ratio
     - 0.876
     - 0.848
     - 0.820
     - 0.800
     - 0.778
     - 0.767
   * - :math:`\gamma(\nu=0.1)`
     - 0.2187
     - 0.2161
     -
     -
     - 0.2258
     -
   * - :math:`\gamma(\nu=0.01)`
     - 0.2712
     -
     - 0.2965
     -
     - 0.3145
     -

The collisional rate converges: its increments are 0.0052, 0.0031, 0.0008 over
the last three doublings of :math:`N_lN_m` (the last two follow a power law
:math:`N^{-2.0}`), which puts the limit at :math:`0.2646\pm0.0006` for
:math:`\nu=0.05`, 0.8% below GS2's 0.2666. At the other collision frequencies the
high-order points are 0.2258 at
:math:`\nu=0.1` (GS2 0.2304) and 0.3145 at :math:`\nu=0.01` (GS2 0.3217), the latter
still rising by 0.018 from :math:`(8,24)`: the weaker the collisions, the less
they regularise, and :math:`\nu=0.01` is not converged. The collisionless rate does not converge on the same scale: its increments
over the last three doublings of :math:`N_lN_m` are 0.0144, 0.0133, 0.0059.
It converges in the Hermite index: at :math:`N_m=32`, :math:`N_l=12` and 16 give
0.3256 and 0.3249 (-0.2%). A power law :math:`\gamma_\infty-AN_m^{-p}` through
any three of the last four points has :math:`p\approx1.3` and
:math:`\gamma_\infty=0.357` to 0.359; a geometric continuation of the last
increments gives 0.350, and 0.37 if taken per doubling of
:math:`N_m`. The estimate is :math:`0.358\pm0.010`, which contains GS2's 0.3625
(1.3% above it) but does not fix it. The limit of the ratio is
:math:`0.2646/0.358=0.74\pm0.02`, against GS2's 0.736. The drift of
the ratio with resolution (0.876 to 0.767) is therefore the collisionless rate
converging, not the collisional reduction changing: collisions regularise the
velocity-space structure that the collisionless mode develops, and the
collisional rate is the better-conditioned observable.

Two checks on the cause. The low-energy pitch-angle frequency
:math:`\nu_D(x)=\nu\,[\mathrm{erf}(x)-G(x)]/x^3`, which diverges as :math:`x\to0`,
was capped below :math:`x_0` in all four species pairs. It changes the rate at
:math:`\nu=0.05` by -0.1%, -0.4%, -0.3% for :math:`x_0=0.3, 0.6, 1.0` at
:math:`(4,16)` and by -0.2%, -0.2% for :math:`x_0=0.3, 0.6` at :math:`(12,32)`:
the hypothesis that the singular low-energy frequency limits the convergence is
not supported. The closure matters at the percent level: the collisionless rate
at :math:`(12,32)` is 0.3209, 0.3256, 0.3250 for :math:`k_z`-scaled
hypercollision coefficients 0.5, 1, 2, and without hypercollisions 0.2739 and
0.2478 at :math:`(4,16)` and :math:`(6,16)` (Krylov), where the reflected
Hermite ladder is not damped.

stella's Fokker-Planck model (``collision_model = "fokker-planck"``, test
particle part, and with the field part at ``lmax = jmax = 1``) was run on the
collisional deck at :math:`\nu=0.05` on the 32/16/8 grid, collisionless 0.2997:
0.2437 (0.813) for the test-particle part, 0.2469 (0.824) with the field part,
against 0.2498 (0.833) for its Dougherty operator. On the 48/24/12 grid
(collisionless 0.3290) the test-particle part gives 0.2575 (0.783), 2.7% below
the converged GKX ``landau`` value 0.2646 and 3% below GS2. Its field part with
``exact_conservation_tp`` aborts at start-up on two ranks in this build (``free(): invalid
pointer``); the field part alone runs.

.. figure:: _static/collision_operators.png
   :alt: Collisional trapped-electron mode growth rate against collisionality for the GKX landau, sugama, improved_sugama and lenard_bernstein operators, GS2 and stella
   :width: 100%

   Growth rate at :math:`k_y\rho_i=0.3` against :math:`\nu` for the four GKX
   operators at :math:`(N_l,N_m)=(4,16)`, GS2 and stella
   (``python docs/figures/collision_operators.py``).

What the comparison supports. Collisions lower the growth rate in all three
codes by the same order, and with the Landau-like models the absolute
collisional rate agrees across codes to 3% (GKX 0.2646, stella's Fokker-Planck
test part 0.2575 at its second grid, GS2 0.2666); the collisionless rates differ by 5% at
the best resolution run (GKX 0.345, estimated limit 0.358 +- 0.010; stella 0.341 at its
finest and still rising; GS2 0.3625). The reduction depends on the model: GKX ``lenard_bernstein`` and
stella's Dougherty operator are the same model and agree to 2% at :math:`(4,16)`
and :math:`\nu=0.05`, and GS2 with ``zeff = 0`` gives 0.2999 (0.828) there; the
electron-ion scattering of GS2's ``zeff = 1`` and of the Landau operator makes
the reduction larger.

Adiabatic-electron Cyclone ITG (:math:`k_y\rho_i=0.3`, ion collisions only) is
the single-species check of the frequency conversion and of the Dougherty
operator. The growth rate over its collisionless value at :math:`\nu=0.1, 0.2,
0.5` is 0.873, 0.731, 0.453 for GKX ``lenard_bernstein`` (Krylov,
:math:`(8,24)`, equal to :math:`(4,8)` to 0.01) and 0.867, 0.660, 0.175 for
stella; the gap persists at :math:`k_y\rho_i=0.15` (stella 0.103, GKX 0.263 at
:math:`\nu=0.5`). GS2's default model raises the ITG growth rate at small
:math:`\nu` as GKX ``landau`` does: 1.049 and 1.037 at :math:`\nu=0.1, 0.2`
against 1.052 and 1.066 at :math:`(6,16)`.

The gap is not the frequency convention, the velocity resolution or the
damping; it sits in the finite-:math:`k_\perp` restoring terms. Both operators
relax with eigenvalue :math:`-\nu(2\ell+m)`. The description of stella's term
that follows is a reading of its source, not a run: ``vnew_ref`` multiplies
:math:`\partial_{v_\parallel}(\tfrac12\partial_{v_\parallel}+v_\parallel)` and
:math:`2\partial_{\hat\mu}(\hat\mu\partial_{\hat\mu}+\hat\mu)` in two
successive implicit steps, each adding the gyrodiffusion
:math:`\tfrac14\nu k_\perp^2\rho^2` (with :math:`\rho` based on
:math:`\sqrt{2T/m}`), and GKX adds :math:`\nu b` once, the same total. Each restoring term was switched off in both codes at
:math:`\nu=0.5`, GKX at :math:`(4,8)` by removing it from the operator, stella
(rungs ``nzed``/``nvgrid``/``nmu`` = 48/24/12 and 64/32/16) with
``momentum_conservation`` and ``energy_conservation``; the growth rate
:math:`\gamma` in GKX units is

.. list-table::
   :header-rows: 1

   * - restoring terms kept
     - GKX
     - stella 48/24/12
     - stella 64/32/16
   * - none, :math:`k_y\rho_i=0.3`
     - -0.0862
     - -0.0858
     - -0.0864
   * - temperature only
     - 0.0144
     - 0.0220
     - 0.0180
   * - flow only (parallel and perpendicular)
     - -0.0109
     - -0.0667
     -
   * - all
     - 0.0583
     - 0.0247
     - 0.0219
   * - none, :math:`k_y\rho_i=0.15`
     - -0.0491
     - -0.0494
     -
   * - temperature only
     - 0.0387
     - 0.0395
     -
   * - flow only
     - -0.0597
     - -0.0830
     -
   * - all
     - 0.0153
     - 0.0059
     -

Without restoring terms the two codes agree to 0.5%, so the collision
frequency, the :math:`2\ell+m` damping and the :math:`b` term are the same.
The temperature term agrees at :math:`k_y\rho_i=0.15` (2%) and approaches GKX
as stella's grid is refined at 0.3 (0.0220 to 0.0180 against 0.0144); stella's
own result for the full operator moves 11% between its two rungs. The
perpendicular-flow term is where they differ: removing it from GKX gives 0.0059
at :math:`k_y\rho_i=0.15`, stella's 0.0059, but -0.0229 against stella's 0.0247
at 0.3, so stella's term is neither absent nor the same.

GKX's operator is the exact gyroaveraged Dougherty model. With
:math:`\delta f=h\,e^{-i\mathbf k\cdot\boldsymbol\rho}` the base operator
gives :math:`-\nu(2\ell+m+b)` and the flow and temperature of :math:`\delta f`
at fixed position give restoring functions :math:`v_\parallel J_0`,
:math:`v_\perp J_1` and :math:`(v^2-3/2)J_0`, each multiplying the same moment
of :math:`h`. The leading eigenvalues of that operator, built by quadrature
independently of the Hermite-Laguerre transcription, equal GKX's to
:math:`10^{-8}` at :math:`b=0, 0.5, 2` (a gated test), and the slowest decay is
:math:`-0.0051` at :math:`b=0.1`, the first-order conservation of perpendicular
momentum. stella's perpendicular-flow restoring term weights
:math:`(\hat v_\perp^2-\tfrac12)J_1(k_\perp\rho\,v_\perp)` and multiplies
:math:`k_\perp^2\rho^2 v_\perp^2J_1`
(``collisions_dougherty.f90``, ``get_uperp`` and ``advance_mudiff_implicit``),
which is second order in :math:`b` where the exact term is first order; with
that form the same quadrature gives a slowest eigenvalue of -0.0718 at
:math:`b=0.1`, close to the -0.0856 without the term. This is a reading of the
source with the constants of the commented alternative in ``get_uperp`` left
open, not a run of a modified stella. No change to GKX follows.

Cross-code protocol
-------------------

Match geometry profiles and coordinates, normalization, species, kinetic or
adiabatic responses, electromagnetic terms, grid and boundary conditions,
initialization, precision, timestep policy, collisions and regularization.
Check raw fields and diagnostics before fitting rates. Compare complex-field
phase conventions as well as amplitudes; a frequency sign or reference-speed
conversion can otherwise look like a physical discrepancy.

Use the formulas in :doc:`conventions` and :doc:`normalization`. GKX, GX, GS2
and stella have different discretizations and collision-model options. A
matched finite-resolution result supports that specific case; it does not
establish a collisionless limit, a converged nonlinear transport prediction,
or agreement across all kinetic-electron and electromagnetic regimes.
Report unresolved discrepancies with the configuration and convergence tests
needed to distinguish their causes.

Physical reference cases include electron-temperature-gradient turbulence
[Dorland00]_ [Jenko00]_, stellarator calculations [Sanchez21]_
[Papadopoulos23]_, quasilinear stellarator turbulence [Pueschel16]_ and stellarator
transport and zonal-flow studies [Hegna18]_ [McKinney19]_ [Tiwari25]_. Match
the published model and analysis protocol before interpreting agreement.

Comparison with GX, GS2 and stella
----------------------------------

The README's linear and speed figures and the heat-flux traces below plot GKX,
GX, GS2 and stella on the same flux-tube problems.
``docs/figures/four_code_comparison.json`` holds every plotted value, and
``python docs/figures/four_code_comparison.py`` redraws the figures from it.
The raw runs are not scripted in the repository. The GKX decks are in
``benchmarks/cases`` and ``examples``; the GX, GS2 and stella columns need
those codes installed and the settings listed here.

Problems and units. Circular Miller Cyclone (``a/L_T = 2.49``,
``a/L_n = 0.8``, ``q = 1.4``, ``s_hat = 0.8``) with adiabatic or kinetic
electrons (``T_e = T_i``, ``m_i/m_e = 3670``), and the W7-X standard VMEC
configuration (torflux 0.64, adiabatic electrons), all in GX units. GS2 and
stella use ``sqrt(2T/m)`` as the reference speed; their ``gamma``, ``omega``,
``k_y``, time and heat flux are converted with ``gamma_GX = sqrt(2) gamma_GS2``,
``k_y,GX = k_y,GS2/sqrt(2)``, ``t_GX = t_GS2/sqrt(2)`` and
``Q_GX = 2 sqrt(2) Q_GS2``.

Linear growth rates. Each code runs at its own converged resolution: the
cheapest whose growth rate stays within 1% of the code's highest-resolution
value over ``k_y rho_i = 0.2`` to ``0.5``.

* GKX and GX: ``(Nl, Nm) = (12, 32)``, ``Nz = 144``.
* GS2: 48 ``theta`` per ``2 pi`` x 3, 16 energies, 41 pitch angles.
* stella: ``nzed = 48`` x 3, ``nvgrid = 24``, ``nmu = 12``.

The adiabatic Cyclone growth rate at ``k_y rho_i = 0.3`` is 0.1255 (GKX, GX),
0.1254 (GS2) and 0.1252 (stella). GKX and GX share the Hermite-Laguerre model
and agree to 0.1% for ``k_y rho_i >= 0.2``. GS2 and stella lie 1% below them at
``k_y rho_i = 0.4`` and 3.5% at 0.6. On W7-X, stella is 2-4% below
for ``k_y rho_i >= 1``; for ``k_y rho_i <= 0.6`` near-degenerate modes make the
fitted branch depend on the code.

Kinetic electrons and the ``A_parallel`` scan are compared at matched line
length: GKX, GS2 and stella run 5 poloidal turns (GKX ``nperiod = 3``, Nz 160;
the kinetic ballooning mode is not converged at 3 turns, :doc:`guidance`); the
GX column is its 3-turn run, which damps :math:`h` at the line ends. Against
GKX, GS2 is 0.3-3% and stella 2.6-5.3% lower from ``k_y rho_i = 0.2`` to 0.6.
In the ``A_parallel`` scan at ``k_y rho_i = 0.3`` GS2 is within 1% at
``beta_ref = 0.005`` and 6-7% lower from 0.01 to 0.02 (0.294 against 0.317 at
0.015; at GS2's 48 points per turn and ``(16, 48)`` GKX gives 0.304); GX is
within 1% except at 0.01 (-6%). The GKX columns are the initial-value route at
``(12, 48)``, 32 points per turn (rk4, dt 8e-4 to t = 40), on an RTX A4000.

Cost. The linear time is one ``k_y`` to ``t v_ti/a = 60`` (GS2 and stella:
the same physical time), taken from the initial-value route for GKX and GX. The
certified eigensolver takes 43 s at ``(12, 32)`` on an RTX A4000
(:doc:`guidance`). All times are from NERSC Perlmutter GPU nodes (one 64-core
AMD EPYC 7763 and four NVIDIA A100-SXM4-80GB), one job per node, December
2026: GKX and GX on one A100 in single precision, GS2 and stella on MPI ranks of
the EPYC (4 ranks for the linear times, 64 for the nonlinear step rates).
Versions: GKX with JAX 0.12.1, GX built with its Perlmutter makefile, GS2 8.2.1,
stella master ``8fa139e8``.

.. list-table::
   :header-rows: 1
   :widths: 9 17 12 17 20 15 10

   * - Code
     - Hardware
     - DOF per ``k_y``
     - Linear time per ``k_y``
     - Nonlinear time to ``t = 400``
     - Nonlinear ``Q_i``
     - ``gamma``, ``k_y rho_i = 0.3``
   * - GKX
     - one A100
     - 55,296
     - 2.1 s (11 s with compilation)
     - 35 s (54 s with compilation)
     - 6.98 +- 0.02 (eight seeds)
     - 0.1255
   * - GX
     - one A100
     - 55,296
     - 15 s
     - 136 s
     - 7.2 (two seeds)
     - 0.1255
   * - GS2
     - EPYC 7763: 4 cores linear, 64 nonlinear
     - 190,240
     - 17 s
     - about 8.7 h (557 core-h), from the step rate
     - not reached
     - 0.1254
   * - stella
     - EPYC 7763: 4 cores linear, 64 nonlinear
     - 83,520
     - 27 s
     - about 2.2 h (138 core-h), from the step rate
     - 6.1 +- 0.8 over ``t = 104 .. 140``, not converged
     - 0.1252

On 64 ranks GS2 takes 15 s and stella 36 s for the linear run: setup and
communication outweigh the extra cores at this size.

.. figure:: _static/four_code_speed.png
   :alt: Wall time of one linear k_y and of the nonlinear Cyclone run to t = 400 for GKX, GX, GS2 and stella
   :width: 100%

   Wall time of the cost table. GKX and GX: one NVIDIA A100 GPU. GS2 and
   stella: MPI ranks of one AMD EPYC 7763 CPU, 4 cores for the linear run and
   64 for the nonlinear step rate. Their solid bars are the measured 400-step
   runs; the hatched parts are extrapolated from that step rate.

Nonlinear Cyclone. The deck of the GX paper,
``benchmarks/cases/cyclone_nonlinear_miller.toml``, uses
``(Nx, Ny, Nz) = (192, 64, 24)``, ``y0 = 28.2``, adiabatic electrons and the
paper's ion collisions, ``nu_ii = 0.01`` with the Dougherty operator
(``collision_operator = "lenard_bernstein"``), with 127 x 22 Fourier modes.

* GKX and GX use ``(Nl, Nm) = (4, 8)``, 2.1 M degrees of freedom, in single
  precision.
* GS2 uses 21 pitch angles x 8 energies x 25 ``theta`` (23.5 M; its growth rate
  is 1.2% below the converged value at ``k_y rho_i = 0.3``).
* stella uses 24 ``v_par`` x 6 ``mu`` x 25 ``z`` (10.1 M; 3% below).
* GS2 and stella have no end damping or hypercollisions, and they ran without
  collisions. All four codes use hyperdiffusion with ``D = 0.05``.
* GS2 halves its time step to 0.01 (code units) at the first peak under its
  default CFL control; stella keeps 0.02.

GKX reaches ``t v_ti/a = 400`` in 35 s with the default end damping and GX in
136 s. On this deck GKX gives ``Q_i = 6.98 +- 0.02`` (seeds 1-7 and 22, each
averaged over ``t = 100 .. 1000``, standard error over seeds) and GX 7.21 and 7.18 (two seeds, same window and estimator;
a third GX run gives 7.0 +- 0.2 over ``t = 80 .. 400``); the GX paper gives
7.2 +- 0.8. Without collisions both codes give 6.8 (GKX 6.79 +- 0.07, eight
seeds; GX 6.82 and 6.78, two seeds). The heat-flux traces below are single runs
with ``nu_ii = 0.01`` (GKX seed 22); the GKX flux on the speed figure is the
eight-seed mean. GKX takes about 5,040 steps of
7.0 ms (mean step 0.079), GX about 15,500 of 8.3 ms (step 0.026). On 64 ranks
GS2 and stella take 0.61 and 0.27 s per step, measured as the difference between
runs of 100 and 400 steps; at the step counts of their earlier runs (51,200 and
28,300 to ``t = 400``) they need about 8.7 h and 2.2 h (557 and 138 core-hours).
These full-length times are extrapolations, not measurements. The earlier runs,
on 8 ranks of an 18-core Xeon W-2295 shared with other jobs (2.3 and 2.0 s per
step), reached ``t = 100`` (GS2) and ``140`` (stella) in 5.9 h and reproduce the
first peak and the relaxation that follows. The stella mean over
``t = 104 .. 140`` is 6.1 +- 0.8 (GKX 7.2, GX 6.7 over the same interval) but
spans five autocorrelation times, and GS2 has not left the relaxation. The heat
flux uses the same estimator for every code. ``(4, 8)`` at ``Ny = 64`` is not
the converged heat flux; see :ref:`cyclone-convergence`.

.. figure:: _static/four_code_traces.png
   :alt: Nonlinear Cyclone heat flux against time for GKX, GX, GS2 and stella
   :width: 100%

   Nonlinear Cyclone ion heat flux against time for the four codes.

Speed benchmark deck. ``benchmarks/cases/cyclone_nonlinear_t400.toml``
(64x64x24, ``(Nl, Nm) = (4, 8)``) measures speed; it is not a converged
calculation. The saturated heat flux is ``Q = 7.3`` at ``Nx = 64`` and 5.2 at
``Nx = 192`` (9.1 and 5.0 with the end damping pinned at 0.1), and ``(4, 8)``
overestimates the linear growth rate by 9 to 86% at ``k_y = 0.3`` to 0.5.

Published nonlinear benchmarks: ETG and W7-X
--------------------------------------------

Both decks are in ``benchmarks/cases``. Heat fluxes are the mean over the
published averaging window with Sokal's autocorrelation error per run, and over
three random seeds the mean with its standard error (the estimator of the
Cyclone study). NERSC Perlmutter (A100 GPU nodes, AMD EPYC 7763), one run per
GPU, single precision, the explicit adaptive step; GX at its revision
``3865a537`` on the same nodes.

ETG, [Nevins06]_. ``benchmarks/cases/etg_nonlinear.toml`` is the operating point
of their Sec. II: ``R/L_T = 6.9``, ``R/L_n = 2.2``, ``T_e = T_i``, ``q = 1.4``,
``s_hat = 0.1``, ``r/R = 0.18``, circular s-alpha, collisionless, electrostatic,
kinetic electrons and Boltzmann ions on every mode, ``k_y = 0`` included
(``terms/fields.py`` subtracts the flux-surface average only for Boltzmann
electrons, as GX does). The electron is the reference species and ``L_T`` the
reference length: lengths are in ``rho_e`` with ``v_te = sqrt(T_e/m_e)`` (the speed
of their gyro-Bohm unit), time is in ``L_T/v_te``, and the heat flux ``Q_e`` is
``chi_e`` in their unit ``(rho_e/L_T) rho_e v_te``. In ion units
(``m_e/m_i = 2.7e-4``, ``a = R/2.78``) the same physics gives
``chi_e = Q_e sqrt(m_i/m_e) (L_T/a)^2``; both forms give the same growth rate to
1e-6 at ``k_y rho_e = 0.3``, and the largest growth rate, at ``(Nl, Nm) = (12, 32)``
over three ``2 pi`` segments, is ``0.0371 v_te/L_T`` at ``k_y rho_e = 0.35``
against their 0.037. Box ``64 x 101.86 rho_e`` (``jtwist = 1``, the GYRO box),
``Nx = 96``, ``Ny = 64`` (``k_y,max rho_e = 2.06``, ``k_x,max rho_e = 1.91``),
``Nz = 32``, to ``t = 3000 L_T/v_te``, mean over ``t > 1000`` as in their Table I:

.. list-table::
   :header-rows: 1

   * - run
     - ``chi_e``
     - zonal share of ``|phi|^2``
     - wall time per run
   * - GKX ``(4, 8)`` without the sink (before #650)
     - 0.42 +- 0.06
     - 0.56
     - 2.4 min (A100, explicit stepper)
   * - GKX ``(8, 16)`` without the sink
     - 0.20 +- 0.03
     - 0.72
     - 12 min
   * - GKX ``(4, 8)``, with the real-row Nyquist sink of #650
     - 4.72 +- 0.45
     - 0.04
     - 2.4 min
   * - GKX ``(6, 12)``, with the sink
     - 3.99 +- 0.12
     - 0.05
     - 5.7 min
   * - GKX ``(8, 16)``, with the sink
     - 5.67 +- 0.44
     - 0.07
     - 14 min
   * - GKX ``(12, 24)``, with the sink
     - 4.68 +- 0.32
     - 0.07
     - 36 min
   * - GKX ``(4, 8)``, real-row Nyquist wave removed (probe)
     - 4.61 +- 0.07 (five seeds)
     - 0.04
     - 3.8 min
   * - GKX ``(6, 12)``, probe
     - 4.16 +- 0.13
     - 0.03
     - 5.9 min
   * - GKX ``(8, 16)``, probe
     - 5.38 +- 0.09
     - 0.07
     - 14 min
   * - GKX ``(4, 8)``, ``Nz = 64``, probe
     - 4.57 +- 0.01
     - 0.04
     - 14 min (RTX A4000)
   * - GKX ``(4, 8)``, ``Ny = 96`` (``k_y,max rho_e = 3.1``), probe
     - 5.18 +- 0.13
     - 0.03
     - 4 min
   * - GX ``(4, 8)``
     - 4.85 +- 0.11
     - 0.07
     - 6 min
   * - Nevins et al., ``k_y,max rho_e > 1.4``
     - 5.45 +- 0.19
     -
     -

Without a sink for the real-row Nyquist wave (GKX before #650) GKX does not
reproduce this benchmark: ``chi_e`` is about 3.7-4.0 for ``t = 300-1000``, then the
zonal share of ``|phi|^2`` rises to 0.6-0.9 and the flux collapses nine- to
twentyfold (0.42 at ``(4, 8)``, 0.20 at ``(8, 16)``). Neither the time step, the stepper, the
hyperdiffusion, the end damping (on ``h`` or ``g``, at GX's rate or off), the
binormal box nor ``(Nl, Nm)`` up to ``(8, 16)`` removes the collapse; weak
collisions, constant-coefficient hypercollisions and ``Nz = 64`` only delay it.
GX on the same deck and numerics does not collapse; started from GX's saturated
state GKX collapses within 600 ``L_T/v_te``, and started from GKX's collapsed state
GX recovers within 250. On one GX state the two codes' right-hand sides agree
term by term (nonlinear term to 5e-4, field solve to 2e-5) except for the
parallel derivative of the ``z``-Nyquist wave. In a collapsed GKX state 47% of the
zonal free energy sits in the Nyquist wave of the real ``k_y = 0`` row, which only
the :math:`|k_z|` sink of #650 damps at ``m < 3`` (:doc:`operators`); in GX's state,
none. Removing that wave from the state at every step (the probe rows, a patch kept
outside the repository) or streaming it as GX does (4.61 +- 0.07 at ``(4, 8)``) removes the
collapse, and then ``(8, 16)`` agrees with the published value (5.38 +- 0.09
against 5.45 +- 0.19) while raising ``k_y,max rho_e`` from 2.1 to 3.1 raises
``chi_e`` by 10%, as their Table I does. Over ``t = 100-1000`` the probe leaves the collisionless
Cyclone deck unchanged (``Q_i`` 6.83 +- 0.04 against 6.67 +- 0.13, two seeds each);
the collapse #650 finds on that deck comes after ``t ~ 1500``. The ``(6, 12)``,
``Nz = 64`` and ``Ny = 96`` probe rows used an
earlier variant that zeroed the wave's share of the right-hand side instead (4.73
+- 0.13 at ``(4, 8)``). The velocity-space ladder of the probe is not monotonic, so
it is not shown to be converged, and the ``(8, 16)`` value depends on how the wave
is removed: 5.12 +- 0.14 with the right-hand-side variant, 5.38 with the state
projection, 5.67 +- 0.44 with the sink of #650. The sink ladder, ``(4, 8)`` to
``(12, 24)``, is not monotonic either, and ``(12, 24)`` lies two standard errors below
the published value.

W7-X, [GonzalezJerez22]_ test 5: nonlinear ITG with Boltzmann electrons in the
bean tube (``alpha = 0``, ``s = 0.64``) of the W7-X high-mirror equilibrium with
``<beta> ~ 3%`` (their Appendix A), ``a/L_T = 3``, ``a/L_n = 1``, collisionless.
``examples/vmec/input.W7X_high_mirror`` is their input; vmex reproduces from it the
``wout_w7x.nc`` GX ships for this benchmark (``iota(0.64) = 0.9104``,
``a = 0.4944 m``, ``R = 5.4854 m``, ``beta = 0.0300``, to 1e-11).
``benchmarks/cases/w7x_test5_nonlinear.toml`` is their stella setup (tables 2 and
3) in GKX units (``rho_paper = sqrt(2) rho``, ``t_paper = sqrt(2) t``,
``Q_paper = Q/(2 sqrt 2)``): ``Nz = 128`` over one poloidal turn, ``Ny = 192``
(``Nky = 64``, ``Ly = 62.8 rho_paper``), ``Nx = 76`` (``Nkx = 51``) and ``jtwist = 3``
(``kx_min rho_paper = 0.0665``, theirs 0.067; ``Lx = 94.5 rho_paper``), to
``t_paper = 1900``. ``Q_i/Q_gB`` in their unit over their window
``t_paper = 1500-1900``:

.. list-table::
   :header-rows: 1

   * - run
     - ``Q_i/Q_gB``
     - zonal share of ``|phi|^2``
     - wall time per run
   * - GKX ``(4, 8)``, without the sink (before #650)
     - 2.59 +- 0.11
     - 0.26
     - 18 min
   * - GKX ``(4, 8)``, with the sink of #650
     - 2.44 +- 0.04
     - 0.28
     - 18 min
   * - GKX ``(6, 12)``
     - 1.94 +- 0.01
     - 0.63
     - 46 min
   * - GKX ``(8, 16)``, probe, two seeds
     - 1.80 +- 0.03
     - 0.78
     - 83 min, 80 GB A100
   * - GKX ``(4, 8)``, ``Nz = 64``
     - 2.70 +- 0.07
     - 0.18
     - 7 min
   * - GKX ``(4, 8)``, ``fix aspect`` box (``Lx = 62.9 rho_paper``)
     - 2.48 +- 0.06
     - 0.08
     - 18 min
   * - stella / GENE
     - 2.26 / 2.47
     -
     -

At ``(4, 8)`` GKX lies 5% above GENE and 15% above stella; at ``(6, 12)`` and
``(8, 16)`` it falls to 1.94 and 1.80, 14-20% below stella and 21-27% below GENE,
while the zonal share of ``|phi|^2`` rises from 0.26 to 0.63 and 0.78. Their codes
resolve velocity on 60 x 24 grids; GKX's Hermite-Laguerre ladder still moves from ``(6, 12)`` to ``(8, 16)``, so this benchmark is not
reproduced: GKX is about 20% below the two codes and not converged.
Halving ``Nz`` raises the flux by 4%, the narrower ``fix aspect`` box lowers it by
4%; a single earlier run in that box (3.4 over the window, 2.9 over
``t_paper = 500-1900``) sat in a burst. The probe of the ETG section does not move
this case (``(4, 8)`` 2.57 +- 0.09, ``(6, 12)`` 1.95 +- 0.01 with it; the real-row
Nyquist wave holds 0.5% of the zonal free energy here), so its ``(8, 16)`` row
stands for the code; the ``(6, 12)`` and ``(8, 16)`` rows were not rerun with the sink
of #650. The deck matches their ``kx_min``; their table's ``lx = 99.9 rho_paper`` is
not ``2 pi/0.067 = 93.8``.

.. _cyclone-convergence:

Cyclone heat flux: estimator, collisions and convergence
--------------------------------------------------------

All numbers in this section come from one estimator. ``Q_i(t)`` is
interpolated to a uniform grid (``dt = 0.5 a/v_ti``) and averaged over
``t = 100 .. t_max``; the first overshoot has relaxed by ``t = 100`` (starting at
80 or 150 moves the eight-seed mean by at most 0.07). The error of one run is
``sigma sqrt(2 tau / T)`` with ``tau`` the integrated autocorrelation time in
Sokal's self-consistent window [Sokal97]_ (``tau = 7 .. 27 a/v_ti`` on the deck;
ten batch means give a median 0.93 of it over all 264 runs). A table entry is the mean over seeds with the
standard error over seeds, ``sd / sqrt(n)``. Runs: NERSC Perlmutter, one A100
per run, float32, the deck above with the change in the first column, four seeds
(1-4) to ``t = 600`` unless marked. These runs damp :math:`h` at the line ends;
on the shipped deck's eight seeds the end layer as it is (on :math:`g`) gives
6.98 +- 0.02 against 7.04 +- 0.07 (paired difference -0.05 +- 0.07), inside
every error quoted below, so the convergence statements carry over.

Collisions. Eight seeds each, ``t = 100 .. 1000``:

.. list-table::
   :header-rows: 1
   :widths: 22 16 14 26 22

   * - Deck
     - ``Q_i``
     - seed sd
     - zonal ``|phi|^2``, ``t`` = 100-400 / 400-700 / 700-1000
     - ``Q_i`` in the same windows
   * - ``nu_ii = 0.01`` (shipped)
     - 7.04 +- 0.07
     - 0.19
     - 28 / 37 / 37
     - 7.05 / 7.02 / 7.04
   * - ``nu = 0``
     - 6.79 +- 0.07
     - 0.19
     - 39 / 54 / 82
     - 6.88 / 6.90 / 6.58

Without collisions the zonal potential grows through the run, concentrated at
the box scale (``|k_x|`` index 1-2 holds 67% of it in the first window and 86%
in the last), and the late flux falls; with ``nu_ii = 0.01`` both are stationary
after ``t = 400`` (to ``t = 3000``, below). No run of either deck has a quiet spell (20-unit running mean
of ``Q_i`` below 1.7) in about 7,000 units of each. ``nu_ii`` = 0.003 and 0.03 give
7.00 +- 0.11 and 7.50 +- 0.09; the linearized Landau operator at the same
``nu`` gives 6.86 +- 0.07. The collision frequency is GX's: the linear growth
rate at ``k_y = 0.3``, ``(12, 32)``, matches GX to 1e-4 at ``nu`` = 0.01, 0.1 and
0.3 (GKX 0.12580, 0.11213, 0.07878; GX 0.12576, 0.11212, 0.07879), and
``test_cyclone_deck_nu_is_the_gx_vnewk_of_the_dougherty_operator`` checks the
operator against GX's ``-nu (b + 2l + m)``.

Long runs. Runs to ``t = 3000`` (four seeds unless marked; ``Q_i`` with the seed
standard error, then the fraction of ``|phi|^2`` in the zonal row ``k_y = 0``):

.. list-table::
   :header-rows: 1
   :widths: 30 17 17 17 17

   * - Deck
     - ``t`` = 100-400
     - 400-1000
     - 1000-2000
     - 2000-3000
   * - ``nu_ii = 0.01``, Dougherty (shipped)
     - 6.92 +- 0.11; 0.57
     - 7.05 +- 0.13; 0.62
     - 7.15 +- 0.12; 0.62
     - 7.06 +- 0.05; 0.64
   * - same, ``(6, 8)``, ``Ny = 96`` (two seeds)
     - 8.39 +- 0.62; 0.61
     - 8.19 +- 0.02; 0.69
     - 8.18 +- 0.00; 0.64
     - 8.41 +- 0.29; 0.62
   * - same, ``Lx`` x1.6 (two seeds)
     - 7.27 +- 0.12; 0.58
     - 7.15 +- 0.05; 0.64
     - 6.98 +- 0.10; 0.64
     - 7.10 +- 0.07; 0.62
   * - ``nu_ii`` = 0.03 / 0.1 (two seeds each)
     - 7.27 / 7.08
     - 7.84 / 7.38
     - 7.39 / 7.69
     - 7.64 / 7.38
   * - ``nu = 0.01``, Landau operator, no ``z``-Nyquist sink
     - 6.89 +- 0.13; 0.45
     - 6.90 +- 0.17; 0.56
     - 6.66 +- 0.03; 0.60
     - 4.76 +- 0.16; 0.81
   * - ``nu = 0``, no ``z``-Nyquist sink
     - 6.97 +- 0.11; 0.64
     - 6.76 +- 0.14; 0.75
     - 5.08 +- 0.19; 0.86
     - 2.02 +- 0.07; 0.97
   * - GX, ``nu_ii = 0.01`` (one seed)
     - 7.16 +- 0.18; 0.55
     - 7.18 +- 0.18; 0.56
     - 7.07 +- 0.25; 0.66
     - 6.97 +- 0.19; 0.57
   * - GX, ``nu = 0`` (two seeds)
     - 6.63, 6.96; 0.48, 0.69
     - 6.86, 6.74; 0.59, 0.78
     - 6.59, 6.59; 0.85, 0.89
     - 6.81, 6.88; 0.64, 0.77

With the Dougherty operator at ``nu_ii = 0.01``, the deck's collisionality, the
flux and the zonal fraction are stationary to ``t = 3000`` in GKX and in GX, at
the deck's resolution and at the converged one, and in a box 1.6 times longer in
``x``. The two rows marked "no ``z``-Nyquist sink" ran without the
:math:`|k_z|` sink of the real-row ``z``-Nyquist wave (:doc:`operators`): from
``t`` of about 1000 the zonal fraction rises to 0.81-0.97, mostly at the box
scale, and the flux falls to 2.0 without collisions and to 4.8 with the Landau
operator. Without the sink, changing the end damping (rate 3.8 instead of 9.8),
tripling the hypercollisions, the ``rk3`` stepper, doubling ``D_hyper`` or the
full mode grid (``compact_modes = false``) does not stop the fall (1.7-2.9 over
``t = 2000 .. 3000``). A collapsed collisionless run at the matched resolution
below holds 23% of its zonal :math:`|G|^2` in the ``z``-Nyquist mode, and two
collapsed Landau runs 37% and 46%. The Landau operator's ``nu`` is in the
Sugama normalisation (:doc:`operators`), not GX's, so the same number is a
weaker collisionality for the zonal flow.

Matched to GX at ``(8, 16)``. The same Cyclone case at GX's resolution and
numerics (``Nx = 192``, ``Ny = 64``, one poloidal period of 24 points,
``(Nl, Nm) = (8, 16)``, ``p_hyper_m = 4``, ``D_hyper = 0.05``), run to
``t = 3000`` with the sink, two seeds per row, against GX (one seed). GX uses
``rk3`` and GKX its adaptive ``rk4-pi``; the two codes draw their initial
noise differently, so a common seed number is not a common initial state.
``Q_i`` with the ten-block standard error of one run, then the fraction of
:math:`|\phi|^2` in the zonal row:

.. list-table::
   :header-rows: 1
   :widths: 28 18 18 18 18

   * - Run
     - ``t`` = 200-1000
     - 1000-2000
     - 2000-3000
     - 200-3000
   * - GKX, ``nu = 0``, seed 22
     - 6.77 +- 0.24; 0.85
     - 7.07 +- 0.20; 0.84
     - 6.87 +- 0.17; 0.88
     - 6.91
   * - GKX, ``nu = 0``, seed 1
     - 6.54 +- 0.13; 0.84
     - 7.00 +- 0.14; 0.92
     - 6.47 +- 0.08; 0.96
     - 6.68
   * - GX, ``nu = 0``, seed 22
     - 7.14 +- 0.13; 0.80
     - 7.00 +- 0.15; 0.90
     - 6.66 +- 0.14; 0.95
     - 6.92
   * - GKX, ``nu_ii = 0.01`` Dougherty, seed 22
     - 7.82 +- 0.19; 0.66
     - 7.24 +- 0.12; 0.64
     - 7.43 +- 0.13; 0.57
     - 7.47
   * - GKX, ``nu_ii = 0.01`` Dougherty, seed 1
     - 7.06 +- 0.09; 0.62
     - 7.53 +- 0.19; 0.65
     - 7.50 +- 0.14; 0.61
     - 7.38
   * - GX, ``nu_ii = 0.01`` Dougherty, seed 22
     - 7.40 +- 0.22; 0.56
     - 7.40 +- 0.24; 0.67
     - 7.69 +- 0.17; 0.67
     - 7.50

The last column is the mean over ``t = 200 .. 3000``. Over the whole window the
two GKX seeds give 6.68 and 6.91 without collisions (GX 6.92) and 7.38 and 7.47
with Dougherty collisions (GX 7.50). Over ``t = 2000 .. 3000`` their means are
6.67 against GX's 6.66 without collisions and 7.46 against 7.69 (2.9% lower)
with them. The seed spread of GKX (0.23 and 0.09 over the whole window) is as
large as the difference to GX, and one GX run per row does not give GX's own
spread. Neither GKX run collapses. The zonal share differs more than the flux:
0.88 in GKX against 0.95 in GX on seed 22 without collisions over
``t = 2000 .. 3000`` (0.96 on GKX seed 1), and 0.57-0.61 against 0.67 with
collisions. The zonal share of the free energy ``Wg + Wphi`` stays at 0.07-0.11
in both codes. At the end of the runs the ``z``-Nyquist mode holds 2e-5 of the
zonal :math:`|G|^2` in GKX and 1.4e-4 in GX. These runs do not test convergence
in parallel extent, perpendicular grid or velocity space.

The time scale fits collisional zonal-flow damping. The Hinton-Rosenbluth decay
rate written above, with ``epsilon = 0.18`` and ``q = 1.4``, is
``2.15 nu_ii`` (evaluated here); for ``nu_ii`` read as the Braginskii frequency (0.532 times the
deck's ``nu``) this is an e-folding time of about 90 ``a/v_ti``, and GKX's own
zonal decay is 2-3 times slower than the formula at this collisionality (above),
so 90-270. Collisions at ``nu_ii = 0.01`` therefore remove zonal energy within a
few hundred ``a/v_ti``, well inside the 1000-2000 over which the zonal fraction
grows without them. Near the Dimits threshold the zonal state of collisionless
flux-tube runs is known to evolve on long times: Dimits et al. [Dimits00]_ see
the flux at ``R/L_T`` = 5.3 and 6.0 quench after a transient, and Ivanov,
Schekochihin and Dorland (J. Plasma Phys. 2022, arXiv:2203.02769; abstract read)
describe long-lived zonal staircases in that regime. The long collisionless decline in the
rows above comes with the undamped ``z``-Nyquist wave; with the sink, GKX and GX
agree to ``t = 3000`` in the matched runs.

The shipped deck's heat flux, 6.98 +- 0.02 over ``t = 100 .. 1000``, is
therefore the steady value of that deck; it is not a transient-phase mean.

Resolution and numerical parameters. Hypercollisions keep GX's exponent
``p_hyper_m = Nm/2`` [GX]_:

.. list-table::
   :header-rows: 1
   :widths: 32 50

   * - Parameter
     - ``Q_i`` (deck value in bold)
   * - ``(Nl, Nm)`` at ``Ny = 64``
     - **(4, 8) 7.04 +- 0.07**; (4, 12) 6.81 +- 0.11; (4, 16) 6.63 +- 0.12;
       (6, 8) 7.66 +- 0.11; (8, 8) 7.65 +- 0.09; (6, 12) 7.80 +- 0.12;
       (8, 16) 7.70 +- 0.08; (12, 24) 7.36 +- 0.14
   * - ``(Nl, Nm)`` at ``Ny = 96``
     - (4, 8) 7.36 +- 0.16; (6, 8) 8.47 +- 0.12 (8 seeds);
       (6, 12) 8.26 +- 0.14 (8 seeds); (8, 16) 8.01 +- 0.23
   * - ``Ny`` (``(4, 8)``; ``k_y`` max 0.53 to 2.2)
     - 48: 6.15 +- 0.20; **64: 7.04**; 96: 7.36 +- 0.16; 128: 7.75 +- 0.27;
       192: 7.65 +- 0.09
   * - ``Ny`` at ``(6, 12)``
     - 64: 7.80 +- 0.12; 96: 8.26 +- 0.14; 128: 8.02 +- 0.08
   * - ``Nx`` (``Lx`` fixed)
     - 128: 6.95 +- 0.18; **192**; 256: 6.88 +- 0.11
   * - ``Nz`` (one segment); segments
     - 16: 7.27 +- 0.16; **24**; 32: 6.79 +- 0.13; 48: 6.76 +- 0.08;
       three segments (``nperiod = 2``, ``Nz = 72``): 6.83 +- 0.07
   * - Box, constant spacing
     - ``Lx`` x0.6 (``jtwist = 3``) 7.01 +- 0.26; x1.6 (``jtwist = 8``)
       7.19 +- 0.06; ``Ly`` and ``Lx`` x0.67 (``y0 = 18.8``) 6.31 +- 0.15;
       x1.5 (``y0 = 42.3``) 7.29 +- 0.13
   * - ``D_hyper``; exponent ``p_hyper_kperp``
     - 0.025: 7.24 +- 0.08; **0.05**; 0.1: 7.04 +- 0.08; 0.2: 6.86 +- 0.09;
       exponent 1: 6.95 +- 0.12; **2**; 4: 6.97 +- 0.13; at ``(6, 12)``,
       ``Ny = 96``, ``D = 0.1``: 8.11 +- 0.20
   * - Hypercollisions ``nu_hyper_m``; ``p_hyper_m``
     - x0.3: 6.94 +- 0.06; **1**; x3: 6.47 +- 0.15; ``p_hyper_m = 4`` instead
       of ``Nm/2``: (6, 12) 7.60 +- 0.20, (8, 16) 7.35 +- 0.21
   * - Hermite closure
     - **hypercollision**; ``reflectionless``: 7.03 +- 0.08
   * - End damping rate
     - x0.1: 6.89 +- 0.21; **default rule (9.8)**; x3: 7.26 +- 0.12
   * - Time step, method, precision
     - ``cfl = 0.45``: 7.04 +- 0.08; ``imex-ark3``: 6.95 +- 0.13 (ten times
       the wall time); float64: 6.96 +- 0.19

What sets the number:

* Velocity space and binormal resolution. Four Laguerre moments are too few:
  every ``Nl >= 6`` gives 7.4-7.8 at ``Ny = 64``, 9% above ``(4, 8)``, as in the
  GX paper's Table 1 [GX]_ (7.2 at ``(4, 8)``, 7.7 at ``(6, 12)``, 7.8 at
  ``(16, 32)``). Raising ``Ny`` from 64 to 96 (``k_y rho_i`` up to 1.1) adds
  another 5-10%; from 96 to 192 the mean moves by at most 0.3, within twice its
  error. The plateau is
  ``Nl >= 6``, ``Ny >= 96``: ``Q_i = 8.2 +- 0.2``, the mean and standard
  deviation of its four rows (8.47, 8.26, 8.02, 8.01), which is larger than
  their seed errors and is therefore the uncertainty.
  The cheapest point inside it is ``(6, 8)``, ``Ny = 96``: 1.6 times the cost of
  the deck (120 s against 73 s to ``t = 600`` on an A100).
* Not limiting at this deck: ``Nx``, ``Lx``, the hyperdiffusion coefficient and
  exponent, the closure, the time step and method, and the precision move ``Q_i``
  by less than 3% (most by less than their error). ``Nz = 24`` is 0.25 above
  ``Nz >= 32`` and three segments (4%); a box 0.67 times smaller in both
  directions lowers it by 10%.
* The earlier ladder 6.8 / 6.1 / 7.1 at (4, 8) / (6, 12) / (8, 16) (one
  collisionless seed each, :doc:`guidance`) is not a resolution trend. Those
  runs kept the deck's ``p_hyper_m = 4`` at every ``Nm``, which lowers ``Q_i`` by 0.2-0.4
  (table) and by more without collisions (``(6, 12)``, ``p_hyper_m = 4``,
  ``nu = 0``: 6.70 +- 0.05); a single realisation varies by 0.2-0.4 (seed sd);
  and the collisionless flux drifts down late in a long window. With
  ``p_hyper_m = Nm/2`` and collisions the ladder is 7.04 / 7.80 / 7.70.

Restarts. An adaptive leg ends on the first step at or past ``t_max``, so legs
continue the uninterrupted run bit for bit (two seeds in 10 and 100 legs to
``t = 400`` on an A100; ``test_legs_ended_at_t_max_continue_the_uninterrupted_run``).
A leg whose last step is shortened onto ``t_max`` starts a different
trajectory: the state differs at 1e-3 after the first restart and ``Q_i`` by more
than 10% from ``t`` = 60-230 on, but the statistics do not change. Eight seeds
run that way uninterrupted, in 10 legs and in 100 legs give 7.05 +- 0.12,
7.07 +- 0.11 and 7.07 +- 0.09 over ``t = 100 .. 400``.

Temperature gradient and the Dimits shift. Shipped deck with ``a/L_T``
changed (``R/L_T = 2.778 a/L_T``):

.. list-table::
   :header-rows: 1
   :widths: 12 22 22 20 24

   * - ``R/L_T``
     - ``Q_i``, ``nu_ii = 0.01``
     - ``Q_i``, ``nu = 0``
     - max linear ``gamma``
     - Dimits et al. fit
   * - 3.0
     - --
     - --
     - -0.011 (stable)
     - --
   * - 4.0
     - 0.87 +- 0.13 (``t`` to 800)
     - --
     - 0.029
     - 0 (below 6.0)
   * - 5.0
     - 2.51 +- 0.08 (to 800)
     - 2.35 +- 0.07
     - 0.069
     - 0
   * - 6.0
     - 4.41 +- 0.04 (to 800)
     - 4.61 +- 0.07
     - 0.109
     - 0
   * - 6.92 (deck)
     - 7.04 +- 0.07
     - 6.79 +- 0.07
     - 0.126
     - 4.07
   * - 8.0
     - 10.46 +- 0.18
     - --
     - --
     - 8.87
   * - 10.0
     - 18.42 +- 0.27
     - --
     - --
     - 17.74

The linear growth rate (maximum over ``k_y = 0.1 .. 0.5``, ``(12, 32)``,
``Nz = 144``) crosses zero at ``R/L_T = 3.3``. The fit of Dimits et al.
[Dimits00]_, Eq. (1), ``chi_i L_n / (rho_i^2 v_ti) = 15.4 (1 - 6.0 L_T / R)``
with ``v_ti = sqrt(T_i/m_i)``, becomes
``Q_i / Q_GB = 15.4 (1 - 6.0 L_T/R) (a/L_n)(a/L_T)`` in these units (derived
here from ``Q = n chi dT/dr``): 4.07 at the deck's gradient. It was fitted to
collisionless s-alpha runs with a nonlinear threshold of 6.0 and a linear one
of 4.0. The circular Miller tube carries more flux at the same gradient; at
``R/L_T`` = 8 and 10 it differs from the fit by 18% and 4%.

On the s-alpha deck (``benchmarks/cases/cyclone_nonlinear_t400.toml`` with
``Nx = 192``, collisionless, ``(4, 8)``, one to three seeds, runs to
``t = 600 .. 3000``), the flux is within 13% of Eq. (1) for ``R/L_T >= 7``, and
``(8, 16)`` equals ``(4, 8)`` at 7.0. Its linear threshold is 3.1 at ``(4, 8)``
and 3.5 at ``(12, 32)``.

The nonlinear threshold depends on how long the runs are. Below
``R/L_T = 6`` the s-alpha flux decays over thousands of ``a/v_ti`` (at 5.5 from
2.2 to 1.4 by ``t = 3000``, at 5.0 from 1.4 to 0.6 by ``t = 2000``, at 4.5 from
0.8 to 0.13), the transient-then-quench behaviour Dimits et al. describe. With
"second-half mean below 0.25 in a run to ``t = 2000``" the threshold lies
between 4.5 and 5.0 at ``(4, 8)``; whether 5.0-5.5 quench needs runs much longer
than 3000, and ``(8, 16)`` lowers the flux below 6 by up to three times. The
Miller runs above go to ``t = 800`` below ``R/L_T = 7``, so their 2.5 at 5.0 and
0.87 at 4.0 are values at that horizon, not stationary fluxes; a straight line
through the Miller points at 5-8 vanishes at 4.2, which is a horizon-limited
estimate of the same kind. The shift of the nonlinear threshold above the
linear one is therefore at least 0.9 (Miller, ``t = 800``) and 1.0-1.9 (s-alpha,
``t = 2000``) in ``R/L_T``; it reaches the 2.0 of Dimits et al. only if the
fluxes at 5-5.5 quench in longer runs.

GX on the deck with ``nu_ii = 0.01`` gives 7.21 and 7.18 and without collisions
6.82 and 6.78 (two seeds each, ``t = 100 .. 1000``, same estimator, Perlmutter
A100): equal to GKX within the seed spread at both collisionalities.

Published reference values
--------------------------

These comparisons need no other code to be run: the reference numbers are
published or shipped with the other code.

GX reference outputs. GX ships the outputs of its linear benchmarks
(``benchmarks/linear/*/*_correct.out.nc``, MIT licence); its growth rate is the
mean of ``omega_kxkyt`` over the second half of the run. On the circular Miller
Cyclone case ``itg_miller_adiabatic_electrons`` (GX commit ``8c7cbc59``;
``(Nl, Nm) = (16, 48)``, ``ntheta = 32``, ``nperiod = 2``) the GKX eigenvalue
matches GX to 5e-4 in ``gamma`` and ``omega`` for ``k_y rho_i = 0.2`` to 0.7
(``gamma = 0.12586`` at 0.3 in both codes); at 0.1 the GX run has not settled
(0.7%). On ``kbm_miller`` at ``k_y rho_i = 0.3``, ``beta = 0.015``, GKX at
``(12, 48)`` per species gives ``gamma = 0.3129``, ``omega = 1.0784`` against
0.3137 and 1.0759. GKX's Miller coefficients match the file's geometry group to
2.1e-4 of each profile's maximum
(``test_miller_geometry_matches_the_gx_reference_output``). Certified Krylov
eigensolver, double precision, one NVIDIA RTX A4000.

W7-X stella-GENE benchmark, test 1 of [GonzalezJerez22]_: bean tube,
``a/L_T = 3``, ``a/L_n = 1``, adiabatic electrons, on the paper's high-mirror
equilibrium (its Appendix A VMEC input; GX ships the wout as
``benchmarks/linear/ITG_w7x/wout_w7x.nc``) at torflux 0.64. stella ships the
published curves (``AUTOMATIC_TESTS/quick_benchmarks/DOI_10_1017_S0022377822000393.h5``,
MIT). GKX at ``(Nl, Nm) = (12, 32)``, ``ntheta = 256`` over six poloidal turns,
in GX units (``gamma_GX = sqrt(2) gamma``, ``k_y,GX = k_y/sqrt(2)``):

.. list-table::
   :header-rows: 1

   * - ``k_y rho_i``
     - GKX ``gamma``
     - stella
     - GENE
   * - 0.7
     - 0.1211
     - 0.1183
     - 0.1213
   * - 1.3
     - 0.2317
     - 0.2319
     - 0.2317
   * - 1.6
     - 0.2456
     - 0.2478
     - 0.2476
   * - 2.1
     - 0.2156
     - 0.2203
     - 0.2200
   * - 2.9
     - 0.1911
     - 0.1880
     - 0.1880

GKX is within 2.1% of both codes for ``k_y rho_i = 0.5`` to 2.9; ``(16, 48)``
moves ``gamma`` by at most 0.11%. At ``k_y rho_i = 0.3`` the certified
eigensolver rejects the near-degenerate pair. The paper's nonlinear test 5
(``Q_i/Q_gB = 2.26`` stella, 2.47 GENE, mean over ``t = 1500`` to 1900) is not
reproduced yet: one GKX run at ``(Nl, Nm) = (4, 8)`` with the paper's
``Nkx = 51``, ``Nky = 64`` but a narrower radial box (62.9 against 99.9
``rho_i``) gives 3.4 +- 0.2 over that window (float32, one RTX A4000, 65 min);
it is converged neither in velocity space nor in box size.

Nonlinear transport
-------------------

Specify the saturation criterion, averaging interval and sampling cadence.
Check stationarity independently for every trace, account for autocorrelation
when estimating uncertainty, and repeat seeds. Save energy and resolved
field/flux spectra so spatial and velocity-space convergence can be assessed.
Compare smaller timesteps and longer windows as well as higher resolutions.
See :doc:`stellarator_optimization` for the paired-seed uncertainty estimator.

Derivative and performance checks
---------------------------------

Compare derivatives with finite differences across perturbation sizes and
window lengths. A finite-window adjoint supports a local trajectory
sensitivity; assess a design change with independent long simulations.
See :doc:`nonlinear_autodiff` and :doc:`differentiable_eigensolver`.

Measure performance only after checking numerical agreement. Separate
compilation from warm execution, wait for device completion and report the
hardware, software versions, allocation, workload and tolerances. See
:doc:`performance` and :doc:`parallelization`.

Reproducing results
-------------------

Keep input decks, analysis commands and source revisions with a shared result.
Write generated simulation, benchmark and test outputs outside version control.
Source physics tables and comparison input decks remain required inputs.
A published figure or summary cannot substitute for executable setup and
analysis instructions. The supported feature scope is in :doc:`release_scope`.
