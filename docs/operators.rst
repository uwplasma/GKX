Operators And Terms
===================

This page states the operator GKX integrates, term by term, and ties each term
to its runtime controls and source files. For TOML syntax and every supported
key, see :doc:`inputs`.

State And Coupled Variable
--------------------------

For each species :math:`s`, GKX evolves Laguerre-Hermite moments
:math:`G^{(s)}_{\ell m}(k_x,k_y,z,t)`. The field-coupled variable used by the
linear operator is

.. math::

   H_{\ell m}^{(s)}
   =
   G_{\ell m}^{(s)}
   + \frac{Z_s}{T_s} J_\ell \phi \,\delta_{m0}
   - \frac{Z_s v_{th,s}}{T_s} J_\ell A_\parallel \,\delta_{m1}
   + J_\ell^B B_\parallel \,\delta_{m0},

with :math:`J_\ell^B = J_\ell + J_{\ell-1}`.

On the explicit-time reference-compatible path, streaming acts on the
field-coupled streamed variable built from the same field terms before the
Hermite ladder is taken.

Source mapping:

- ``src/gkx/operators/linear/params.py`` (``LinearParams``)
- ``src/gkx/terms/fields.py``
- ``src/gkx/terms/assembly.py``

Implemented Linear Operator
---------------------------

The assembled RHS is

.. math::

   \partial_t G
   =
   \mathcal{R}_{stream}
   + \mathcal{R}_{mirror}
   + \mathcal{R}_{curv}
   + \mathcal{R}_{gradB}
   + \mathcal{R}_{dia}
   + \mathcal{R}_{coll}
   + \mathcal{R}_{hyper}
   + \mathcal{R}_{k_\perp\text{-hyper}}
   + \mathcal{R}_{end}.

Every term has a multiplicative weight of the same name in ``TermConfig`` and
``RuntimeTermsConfig``. All default to 1 except ``hyperdiffusion`` and
``nonlinear``, which default to 0.

Gyroaverage And Bessel Factors
------------------------------

The Laguerre gyroaverage coefficients are

.. math::

   J_\ell(b) = \frac{1}{\ell!}\left(-\frac{b}{2}\right)^\ell e^{-b/2},
   \qquad
   b = k_\perp^2 \rho_s^2.

Nonlinear electromagnetic terms also use :math:`J_0(\alpha)` and
:math:`J_1(\alpha)` on the quadrature grid.

Source mapping:

- ``src/gkx/core_velocity.py``
- ``src/gkx/terms/nonlinear.py``

Streaming
---------

The Hermite ladder streaming term is

.. math::

   \mathcal{R}_{stream}
   =
   -w_{stream}\,k_\parallel v_{th,s}
   \left(\sqrt{m+1}\,X_{\ell,m+1} + \sqrt{m}\,X_{\ell,m-1}\right),

where :math:`X` is either :math:`H` or the benchmark-compatible streamed
variable, depending on the solver path.

On the grid, :math:`k_\parallel` is applied in skew-symmetric form,

.. math::

   \nabla_\parallel X \;\to\; \nabla_\parallel z\,
   \mathcal{J}^{-1/2}\,\partial_z\!\left(\mathcal{J}^{1/2} X\right)
   = \nabla_\parallel X - \tfrac{1}{2}\,b'(z)\,X,
   \qquad \mathcal{J}\propto 1/B,

and the mirror term below carries the compensating :math:`+\tfrac12 b'(z)`
streaming ladder (its same-:math:`\ell` coefficients read
:math:`\ell+\tfrac12`), so the continuous equations are those of Mandell et
al., J. Plasma Phys. 90, 905900402 (2024). The spectral derivative has no
discrete product rule, so the plain form leaves a grid-scale, non-conservative
remainder of the streaming--mirror cancellation (undriven eigenvalues off the
imaginary axis for :math:`N_\ell\ge2`). The split form is the mean of the
advective form and the conservative form :math:`B\nabla_\parallel(X/B)` of the
free-energy proof of Mandell et al., J. Plasma Phys. 84, 905840108 (2018),
eq. (4.6); each term is then anti-symmetric in the
:math:`\mathcal{J}`-weighted free-energy norm, as in the skew-symmetric
discretizations of Morinishi et al., J. Comput. Phys. 143, 90 (1998) and the
square-root form of Morinishi, J. Comput. Phys. 229, 276 (2010). The
continuous operator is unchanged when ``kpar_scale`` is the geometry's
``gradpar``. The streaming kernel is :math:`B^{1/2}`, not a constant, so
:math:`b'` is formed with the same discrete derivative,
:math:`b' = -2\,\nabla_\parallel z\,B^{1/2} D(B^{-1/2})` (the geometry's
:math:`\nabla_\parallel\ln B` in the continuum): a :math:`z`-constant function
of energy is then stationary to round-off, the discrete geometric conservation
law of Thomas & Lombard, AIAA J. 17, 1030 (1979). Where :math:`|B|` is not
smooth and periodic over the line (a VMEC line), this :math:`b'` and the
stored one differ by the derivative's Gibbs error at the line ends.
Switching off only one of ``streaming`` and ``mirror`` at variable
:math:`|B|` also removes half of the :math:`\tfrac12 b'` ladder.

Controls:

- ``LinearParams.kpar_scale``
- ``RuntimeTermsConfig.streaming``
- boundary/link metadata from the geometry/grid

The parallel FFT uses the signed frequencies of
`NumPy's DFT convention <https://numpy.org/doc/stable/reference/routines.fft.html>`_.
For a chain of :math:`N` points separated by :math:`\Delta z`,

.. math::

   D_z e^{2\pi i m j/N}
   = \frac{2\pi i m}{N\Delta z}e^{2\pi i m j/N},
   \qquad k_{N/2}=-\frac{\pi}{\Delta z}\quad(N\text{ even}).

Opposite Nyquist signs give the same sampled wave :math:`(-1)^j` but opposite
first derivatives. Match this convention before comparing another code's RHS;
filtering a mode is not a substitute for spatial convergence. GX's linked chains
take :math:`k_{N/2}=+\pi/\Delta z`; on a turbulent ETG state that sign makes up
the difference between the two codes' linear right-hand sides on ``ky > 0`` rows
(12% of the increment, 1.9% left once the signs match).

The ``ky = 0`` row is real in :math:`(x, z)`, so the derivative of its sampled
Nyquist wave is zero and streaming does not reach that wave. Without a sink for it
(GKX before #650, which adds one to the :math:`|k_z|` hypercollisions; see
Hypercollisions) turbulence on the ETG benchmark of [Nevins06]_ piles free energy
into it until half of the zonal free energy sits there and the heat flux falls by an
order of magnitude (:doc:`validation`). Removing the wave from the right-hand side
or the state was rejected: the first no longer conserves the free energy, the second
is not the identity the half-spectrum scans assume.

Linked chains must use the total chain length and preserve their gather/scatter ordering.
``test_fft_highest_modes_and_ad_contract`` checks analytic derivatives, JVPs
and real-parameter pullbacks on odd/even periodic and reordered linked chains.
The linked-map tests independently check signed frequencies and exact topology.
These are discrete-operator contracts, not turbulent-transport benchmarks.

Mirror
------

The mirror term uses :math:`b'(z)` and couples both Laguerre and Hermite
indices:

.. math::

   \mathcal{R}_{mirror}
   =
   -w_{mirror}\,v_{th,s}\,b'(z)\,
   \Big[
   -\sqrt{m+1}(\ell+\tfrac12)H_{\ell,m+1}
   -\sqrt{m+1}\ell H_{\ell-1,m+1}
   +\sqrt{m}(\ell+\tfrac12)H_{\ell,m-1}
   +\sqrt{m}(\ell+1)H_{\ell+1,m-1}
   \Big].

Curvature And Grad-B
--------------------

The drift terms are

.. math::

   \mathcal{R}_{curv}
   =
   - i\,w_{curv}\,\tau_z\,\omega_d\,c_v(z)
   \Big[
   \sqrt{(m+1)(m+2)}H_{\ell,m+2}
   + (2m+1)H_{\ell m}
   + \sqrt{m(m-1)}H_{\ell,m-2}
   \Big],

.. math::

   \mathcal{R}_{gradB}
   =
   - i\,w_{gradB}\,\tau_z\,\omega_d\,g_b(z)
   \Big[
   (\ell+1)H_{\ell+1,m}
   + (2\ell+1)H_{\ell m}
   + \ell H_{\ell-1,m}
   \Big].

Controls:

- ``LinearParams.omega_d_scale``
- ``RuntimeTermsConfig.curvature``
- ``RuntimeTermsConfig.gradb``

Diamagnetic Drive
-----------------

The diamagnetic drive acts through density and temperature-gradient couplings
in the low Hermite moments. It drives:

- ``m=0`` through density and perpendicular-energy combinations,
- ``m=2`` through temperature-gradient coupling,
- ``m=1`` and ``m=3`` for electromagnetic ``A_parallel`` terms when enabled.

Controls:

- ``LinearParams.omega_star_scale``
- ``LinearParams.fprim``
- ``LinearParams.tprim``
- ``RuntimeTermsConfig.diamagnetic``

Collisions
----------

GKX ships these collision models. The ``collision_operator`` key in the
``[time]`` section of a TOML input selects one, and
:func:`gkx.operators.linear.collision_tables.collision_operator_from_config`
resolves the same name from Python:

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - ``collision_operator``
     - Model
     - Reference
   * - ``landau`` (default)
     - Linearized Landau (Fokker-Planck), drift-kinetic limit, any ``(Nl, Nm)``
     - built in, described below
   * - ``sugama``
     - Sugama model: Landau test part, momentum- and energy-restoring field
       part, exact for unlike species and temperatures, any ``(Nl, Nm)``
     - Sugama et al. (2009); Frei, Ernst & Ricci (2022)
   * - ``improved_sugama``
     - ``sugama`` with the exact Landau matrix elements in the ``l = 1``
       heat-flux plane, any ``(Nl, Nm)``
     - Sugama et al. (2019); Frei, Ernst & Ricci (2022)
   * - ``lenard_bernstein``
     - Conserving diagonal Lenard-Bernstein/Dougherty relaxation
     - built in, described below
   * - ``none``
     - No collision operator: every species ``nu`` is ignored (hypercollisions
       stay as configured)
     - --
   * - ``coulomb_finite_kperp``
     - Gyrokinetic Coulomb retaining finite :math:`k_\perp`, any species set and ``(Nl, Nm)``
     - Frei, Ball, Hoffmann, Jorge, Ricci & Stenger (2021), Eqs. (3.47)--(3.50)

``landau``, ``sugama``, ``improved_sugama`` and ``lenard_bernstein``
are applied inside the linear RHS from the cache, so every solver path
(fixed-step, CFL-controlled, Krylov, IMEX, nonlinear) uses them at any
``(Nl, Nm)``. A nonlinear multi-device run with active collisions runs on
whole-state placement, because the conserving terms need moments that a split
Hermite axis does not hold (:doc:`parallelization`). Python callers that pass ``LinearParams`` and a ``TimeConfig``
to an ``integrate_*_from_config`` function get the model the
``collision_operator`` names. ``lenard_bernstein`` keeps the built-in diagonal
term described in this section; ``none`` applies no collision term on any path.

``coulomb_finite_kperp`` *replaces* that term with a dense Hermite-Laguerre
matrix at every :math:`(k_y, k_x, z)`; the solver switches the diagonal
contribution off exactly when it is active, so collisions are never counted
twice. The operator is built for the run's ``(Nl, Nm)``, any resolution, and
:math:`b = k_\perp^2\rho^2` up to :math:`10^9` (see "Gyrokinetic Coulomb operator" below). It runs on the fixed-step cached
integrator, for a nonlinear deck with ``[time] diagnostics = false``; the
sharded, Krylov eigenvalue, CFL-controlled ``explicit_time``, flow-shear and
nonlinear diagnostic paths raise rather than silently substituting the
diagonal term. It supports one or more species, with the pair frequencies
:math:`\nu_{ab}` as ``landau``.

How to choose
^^^^^^^^^^^^^

.. list-table::
   :header-rows: 1
   :widths: 20 20 20 20 20

   * -
     - ``lenard_bernstein``
     - ``landau``
     - ``sugama``
     - ``improved_sugama``
   * - Conserves density, momentum, energy
     - yes, per species (restoring terms)
     - yes, pairwise
     - yes, pairwise
     - yes, pairwise
   * - H-theorem, equal temperatures
     - yes
     - yes
     - yes
     - yes
   * - H-theorem, :math:`T_a\neq T_b`
     - not applicable
     - not self-adjoint
     - exact (entropy weights :math:`n_aT_a`)
     - violated at :math:`O(10^{-3})` for 4:1 masses
   * - Spitzer-Harm conductivity, :math:`Z=1`
     - not a Landau operator
     - 0.2% low
     - 12% low
     - 2% high
   * - RHS cost, :math:`(N_l,N_m)=(8,24)`
     - 0.7 ms
     - 1.4 ms
     - 1.4 ms
     - 1.4 ms
   * - Build cost once per run, :math:`(16,48)`
     - none
     - 19 s
     - 5 s
     - 19 s

The costs are one jitted linear RHS on a ``Nx=1, Ny=16, Nz=32`` grid on a laptop
CPU in float64; at :math:`(16,48)` the three block operators and the diagonal
term are all within 5--8 ms, and the build is a per-pair quadrature done once
per species pair on the host.

Use ``landau`` unless there is a reason not to: it is the exact linearized
operator in the drift-kinetic limit and the default. Use ``sugama`` to compare
against codes or papers that employ the Sugama model, or for its exact
self-adjointness between unlike species at different temperatures.
``improved_sugama`` is the Sugama model corrected where it is least accurate,
the heat flux and thermal friction (``l = 1``); it tracks ``landau`` at high
collisionality. ``lenard_bernstein`` is the cheapest choice and relaxes every
Hermite-Laguerre moment at a fixed rate, which changes the physics of
collisional damping and of the passing-trapped boundary layer; it does not
approximate the Landau operator quantitatively. All four share the collision
frequency convention below, so ``nu`` means the same thing for each.

Linearized Landau operator (default)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The default is the linearized Landau operator about Maxwellians,
:math:`C_{ab}[f_a,f_b]=C(f_a,F_b)+C(F_a,f_b)`, in its drift-kinetic
(:math:`k_\perp\to0`) limit, applied to the non-adiabatic response ``H``.
With :math:`x=v/v_{ta}`, :math:`v_{ta}=\sqrt{2T_a/m_a}`, the test part is the
Rosenbluth diffusion

.. math::

   C(f_a,F_b) = \nu_{ab}\,\nabla\cdot\Big[\tfrac12 \mathsf D_b\cdot\nabla f_a
   - \tfrac{m_a}{m_b}\,f_a\nabla H_b\Big],\qquad
   \nu_D^{ab}(x)=\nu_{ab}\,\frac{\operatorname{erf}(x_b)-G(x_b)}{x^3},

with :math:`G` the Chandrasekhar function and :math:`H_b`,
:math:`\mathsf D_b=\nabla\nabla G_b` the Rosenbluth potentials of
:math:`F_b`. The field part is

.. math::

   C(F_a,f_b)=\nu_{ab}F_a\Big[4\pi\tfrac{m_a}{m_b}f_b-\alpha H_b
   +\big(\tfrac{m_a}{m_b}-1\big)\alpha\,v\,\partial_v H_b
   +\tfrac12\alpha^2 v_iv_j\partial_i\partial_j G_b\Big],\qquad
   \alpha=m_a/T_a,

with :math:`H_b`, :math:`G_b` the potentials of the perturbation :math:`f_b`
(Helander & Sigmar 2002, ch. 3). The operator is rotationally invariant, so in
the Legendre-Sonine basis :math:`x^lL_k^{(l+1/2)}(x^2)P_l(\xi)` it is block
diagonal in :math:`l` and each block is a pair of radial integrals. GKX
evaluates them by composite Gauss quadrature once per run, with the integrals
inside the potentials in closed form (incomplete gamma functions and Laguerre
polynomials), for the run's
``(Nl, Nm)`` and species mass and temperature ratios, and maps them to the
Hermite-Laguerre box with an exact orthogonal transform
(:func:`gkx.operators.linear.collision_tables.linearized_landau_pair_matrices`). The
result is a dense matrix per species pair; one RHS applies it as a moment-space
matrix product.

What is verified (``tests/validation/physics_gates/test_collision_physics.py``):

- density, parallel momentum and energy are exact null vectors (``1e-13``), the
  like-species matrix is symmetric negative semidefinite with exactly three
  zero eigenvalues (H-theorem);
- it equals the multiprecision Coulomb tables of Frei et al. (2021, 2022) to
  ``1e-12`` at ``(Nl, Nm) = (2, 4)`` and ``(3, 6)``, once their collision
  frequency (twice GKX's) is accounted for;
- its test part equals the Sugama test part at equal temperatures for
  :math:`m_a/m_b = 1,\ 1/1836,\ 1836`;
- electron-ion momentum and energy exchange cancel exactly, also at
  :math:`T_e/T_i=3`;
- the Spitzer-Harm ratio :math:`\gamma_E(Z)` is within 0.5% of Spitzer & Harm
  (1953) for :math:`Z=1,2,4,16`;
- the application is differentiable in ``nu`` (and in density and charge).

Frequency convention. ``nu`` is each species' self-collision frequency in GKX
units, :math:`\nu=\sqrt2\,\mathtt{vnewk}^{\rm GS2}`, and
:math:`\nu_{ab}=\nu_a n_bZ_b^2/(n_aZ_a^2)`. Inter-species conservation is
exact when the species rates are mutually consistent,
:math:`\nu_a\propto n_aZ_a^4/(m_a^{1/2}T_a^{3/2})`. At unequal temperatures the
operator still conserves but is not self-adjoint; the thermal equilibration
:math:`C(F_a,F_b)` is dropped, as in all delta-f codes.

Default and cost. ``landau`` is the default both in the runtime and in
:class:`~gkx.operators.linear.params.LinearParams` (``collision_model``); the
matrices are built only when some ``nu`` is nonzero. The runtime applies the
factors :math:`T B T^{\mathsf T}` directly: :math:`T` is block diagonal in the
degree :math:`p+2j` and :math:`B` in :math:`l`, which at
:math:`(N_l,N_m)=(16,48)` is 4.1x fewer flops than the dense product. Operator cost depends on moment counts, species and backend. Compare full
RHS execution with matched precision and collision frequencies.

Not included: finite-:math:`k_\perp` (gyroaveraging) terms, which
``coulomb_finite_kperp`` carries. The matrix depends on mass and temperature ratios through a
host-side build, so it is not differentiated with respect to them.

Sugama and improved Sugama operators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The Sugama model (Sugama, Watanabe & Nunami 2009) keeps the Rosenbluth
pitch-angle and energy diffusion of the Landau test part, :math:`C^S`, and
replaces the field-particle part by two rank-one terms that restore momentum
and energy. GKX builds it in the same Legendre-Sonine blocks as the Landau
operator, so it runs at any ``(Nl, Nm)``, on every solver path, and for any
number of species. With :math:`\tau=T_a/T_b`, :math:`\sigma=m_a/m_b`,
:math:`\chi^2=\tau/\sigma` and :math:`\theta_{ab}=(\tau+\chi^2)/(1+\chi^2)`, the
test part of the ordered pair is

.. math::

   C^T_{ab} = \Lambda_{ab}\,C^S_{ab}\,\Lambda_{ab},\qquad
   \Lambda_{ab} = 1 + \big(\sqrt{\theta_{ab}} - 1\big)P,

where :math:`P` projects on the momentum function :math:`x\xi` and the energy
function :math:`x^2-3/2`. The field part is

.. math::

   C^F_{ab} = -\sum_{i\in\{\rm mom,\,en\}} w_i\,
   \frac{(C^T_{ab}e_i)(C^T_{ba}e_i)^{\mathsf T}}{e_i^{\mathsf T}C^T_{ab}e_i},
   \qquad w_{\rm mom} = \tau,\quad w_{\rm en}=\sqrt{\sigma\tau},

with the weights fixed by exact conservation of the pair sum. The product
:math:`\Lambda C^S\Lambda` reproduces the three correction terms
:math:`X^1+X^2+X^3` of the paper, and the construction reproduces every
Appendix-C coefficient of Frei, Ernst & Ricci (2022), original and improved,
test and field, to a relative ``1e-11``, for equal and unequal masses and
temperatures.

``improved_sugama`` replaces the test and field matrices in the two-dimensional
``l = 1`` plane spanned by the momentum and heat-flux functions :math:`x\xi` and
:math:`x(x^2-5/2)\xi` with the exact Landau ones, so the friction and the
parallel heat conduction that set the classical transport coefficients in the
collisional regime are exact. The rule is read off Appendix C of Frei, Ernst &
Ricci (2022), where the lowest-order improved model of Sugama et al. (2019)
is tabulated: it reproduces all those coefficients, which cover the
``l = 1`` functions of degree 1 and 3 (the test also covers unequal masses and
temperatures). At higher resolution GKX applies the same rule; Appendix C says
nothing about the remaining ``l = 1`` functions, and the Spitzer-Harm
conductivity below is the independent check.

What is verified (``tests/validation/physics_gates/test_collision_physics.py``):

- density, parallel momentum and energy are exact null vectors (``1e-13``) of
  the like-species pair sum, which is symmetric negative semidefinite with
  exactly three zero eigenvalues, for ``landau``, ``sugama`` and
  ``improved_sugama`` at :math:`(N_l,N_m)=(2,4),(4,8),(6,12)`;
- for any mix of masses and temperatures, ``sugama`` is self-adjoint with
  entropy weights :math:`n_aT_a` and negative semidefinite, with one null
  vector per species plus momentum and energy; the pairwise exchange of
  momentum and energy is exact for all three models, including hot electrons
  on cold ions;
- the electron-ion momentum relaxation rate in the Lorentz limit is
  :math:`-4/(3\sqrt\pi)\,\nu_{ei}` for all three models;
- the Spitzer-Harm conductivity ratio :math:`\gamma_E(Z)` is within 0.5% for
  ``landau``, within 12.5% (low) for ``sugama`` and within 4% (high) for
  ``improved_sugama``, which is closer than ``sugama`` for every :math:`Z`;
- ``sugama`` and ``improved_sugama`` give the same growth rate by the Krylov
  eigenvalue solver and by time integration.

Two limits are inherited from the Landau operator and apply to
``improved_sugama`` at :math:`T_a\neq T_b`: the thermal equilibration
:math:`C(F_a,F_b)` is dropped, as in all delta-f codes, and the exact Landau
elements break the self-adjointness that ``sugama`` keeps. Conservation stays
exact; the H-theorem is violated by a small amount, a largest symmetrized
eigenvalue of :math:`+6\times10^{-6}` of the operator scale for electrons and
ions at :math:`T_e/T_i=3`, and :math:`+2\times10^{-3}` for a 4:1 mass ratio at
:math:`T_a/T_b=0.7`. Use ``sugama`` when exact entropy balance between species
at different temperatures matters more than the heat-flux coefficients.
Finite :math:`k_\perp` is not included: use ``coulomb_finite_kperp`` when
collisional FLR terms are needed.

Collision frequency
^^^^^^^^^^^^^^^^^^^

The tabulated matrices carry only the dimensionless pair scaling
:math:`\nu_{ab} = n_b / (\sqrt{m_a}\,T_a^{3/2})`. The common collisionality
prefactor comes from the species ``nu``, so every model sits on the same
collisionality axis as the built-in Lenard-Bernstein term; at :math:`b = 0`,
``coulomb_finite_kperp`` is ``landau`` at the same ``nu``.

.. warning::

   Three mutually incompatible normalizations of the collision frequency appear
   in this literature. Writing
   :math:`\nu = C\,n q^4 \ln\Lambda / (m^{1/2} T^{3/2})`, Sugama (2009, 2019)
   uses :math:`C = 4.4429`, Frei et al. (2021) and Frei, Ernst & Ricci (2022)
   use :math:`C = 2.3633`, and Frei, Hoffmann & Ricci (2022) use
   :math:`C = 0.7523`. Any comparison against a published figure must fix the
   convention first; it is the most common source of apparent agreement.
   GKX's ``nu`` is the first one, :math:`4\pi n e^4\ln\Lambda/(m^{1/2}(2T)^{3/2})`
   of Xiao, Catto & Molvig (2007): at operator level the like-species test part
   damps the parallel flow at :math:`2\sqrt2\,\nu/(3\sqrt\pi)` and the
   Lorentz electron-ion limit gives :math:`4\nu/(3\sqrt\pi)`, Braginskii's
   :math:`1/\tau_e` (``test_test_particle_flow_rate_is_the_deflection_plus_slowing_frequency``,
   ``test_lorentz_electron_ion_momentum_relaxation_is_analytic``). The tables of
   Frei, Ernst & Ricci (2022) carry exactly twice GKX's matrix elements
   (``test_published_tables_carry_twice_the_flow_rate_of_gkx``).

Baseline Lenard-Bernstein model
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The built-in collisional model is a Lenard-Bernstein-style diagonal damping
plus conservation-restoring low-order moment corrections. The base damping is

.. math::

   \mathcal{R}_{coll}^{base}
   =
   - w_{coll}\,\nu_s\,\Lambda_{\ell m}\,H_{\ell m},

where ``lb_lam`` is the cached Hermite/Laguerre collision eigenvalue,
:math:`\Lambda_{\ell m} = \nu_\ell\,\ell + \nu_m\,m` with
``nu_laguerre`` (default 2) and ``nu_hermite`` (default 1). The code then
reconstructs the low moments

.. math::

   \bar{u}_\perp = \sqrt{b}\sum_\ell J_\ell^B H_{\ell,0},
   \qquad
   \bar{u}_\parallel = \sum_\ell J_\ell H_{\ell,1},

and a temperature-like correction :math:`\bar{T}` from ``m=0`` and ``m=2``, and
adds them back only into the ``m=0,1,2`` channels.

The damping coefficients ``nu_hermite`` and ``nu_laguerre`` belong to this
model alone; the block operators ignore them. With both at zero and a nonzero
``nu`` the conservation terms stay and the damping they balance is gone, which
leaves eigenvalues of about :math:`+\nu` and :math:`+2\nu` in the energy and
momentum channels, so the runtime refuses that combination.

The finite-:math:`k_\perp` terms are the exact gyroaveraged Dougherty operator:
``test_lenard_bernstein_spectrum_is_the_gyroaveraged_dougherty_operator``
builds it by quadrature from the particle-space flow and temperature of
:math:`\delta f=h\,e^{-i\mathbf k\cdot\boldsymbol\rho}` (restoring functions
:math:`v_\parallel J_0`, :math:`v_\perp J_1`, :math:`(v^2-3/2)J_0`) and the
runtime operator has the same leading eigenvalues to :math:`10^{-8}` at
:math:`b=0,\,0.5,\,2`.

This is a conserving Lenard--Bernstein/Dougherty-like model, not a complete
linearized gyrokinetic Landau operator. Its low-order field-particle correction
matters: the operator cannot be represented by a diagonal damping array alone.

At :math:`k_\perp\rho=0` the model conserves each species' density, parallel
momentum and temperature-like moments; a five-step gate checks this from
populated high moments, in serial and decomposed integration. At finite
:math:`k_\perp\rho` the guiding-centre moments are not locally conserved.
Collisions are local in real space, so the gyrocentre change is nonlocal. This
is the physics of the published model, not a residual to tune away. A direct
finite-:math:`b` gate checks every term of equations (3.38)--(3.42) of Frei et
al. (2021), including parallel/perpendicular flow and temperature restoration.

GX electrostatic electron-ion option
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``[collisions] electron_ion = true`` adds the `GX revision 3865a537
<https://bitbucket.org/gyrokinetics/gx/src/3865a53778862e1686f414bf6f416339e24887c9/src/device_funcs.cu>`_
:math:`\beta=0` electron-ion increment to the existing Dougherty self operator.
Self-collision ``nu`` is preserved and :math:`\nu_{ei}=Z_i\nu_{ee}` is separate.
Both rates contribute to diagonal damping and temperature restoration; flow
restoration retains the self rate. GX sets its reconstructed ion
flow to zero at :math:`\beta=0`, so this option damps electron momentum even
when the kinetic ion flow is nonzero. It has no reciprocal ion response and is
not a general conserving multispecies collision model or a finite-beta model.

The added electron contribution is

.. math::

   C_{ei,\ell m} = -\nu_{ei}(b+2\ell+m)H_{\ell m}
   +2\nu_{ei}c_\ell\bar T\,\delta_{m0}
   +\sqrt2\nu_{ei}J_\ell\bar T\,\delta_{m2},

where :math:`c_\ell=\ell J_{\ell-1}+2\ell J_\ell+(\ell+1)J_{\ell+1}` and
:math:`\bar T=(\sqrt2/3)\sum J_\ell G_{\ell2}+(2/3)\sum c_\ell H_{\ell0}`.
The e-i increment retains GX's analytic upper :math:`J_{N_l}`; the disabled
self operator is unchanged, so the full finite-truncation operator is not
identical to GX. At :math:`b=0`, the increment conserves electron
density and thermal energy, while relaxing electron flow toward fixed ions.
Its algebra and short-step checks do not establish collisional transport parity.

Supported inputs are one kinetic ion and one kinetic electron with quasineutral
densities, standard Dougherty coefficients, :math:`N_l\ge2`, :math:`N_m\ge3`,
and uniform unsharded Laguerre moments in serial execution. Electromagnetic,
nodal, custom-operator and decomposed routes are refused. The opt-in default
remains ``false``.

Structural verification of the moment operators
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Every shipped operator is asserted against the published closed forms as well as
against internal consistency. The Appendix-C matrices of Frei, Ernst & Ricci
(2022) (six Coulomb, six original-Sugama and six improved-Sugama coefficients)
are written out in ``tests/support/reference_physics.py``; the Landau, Sugama and
improved-Sugama operators reproduce, for example

.. math::

   C^{(1,1)}_{(1,1)} = -\frac{28}{15}\sqrt{\frac{2}{\pi}},
   \qquad
   C^{(3,0)}_{(1,1)} = -\frac{8}{5}\sqrt{\frac{1}{3\pi}} .

GKX stores the opposite Laguerre sign convention to the paper, so a published
entry maps onto the stored one through :math:`(-1)^{j+j'}`. That flips exactly
the couplings between different Laguerre parities and leaves same-parity
entries alone, so the comparison checks the convention as well as the values.

``tests/validation/physics_gates/test_collision_physics.py`` gates the
properties a linearized collision operator must satisfy.

The invariants are the left null vectors of the moment matrix, since the
production of a moment functional :math:`v` is :math:`v^{T} C N`. With the
Hermite-major index :math:`p(J+1)+j` they are :math:`e_0` (density), :math:`e_2`
(parallel momentum), and :math:`e_1 + e_4/\sqrt{2}` (energy), the last read off
the exact null space rather than assumed.

Gyrokinetic Coulomb operator
^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``coulomb_finite_kperp`` is the gyroaveraged linearized Landau operator for
one or more species (equations (3.47)--(3.50) of Frei et al. 2021), acting on
the nonadiabatic response ``H``. With :math:`x_s = v/v_{\mathrm{th},s}`,
:math:`q_s = \operatorname{sign}(q_s) B_s \hat e_1` and
:math:`B_s = k_\perp v_{\mathrm{th},s}/|\Omega_s| = \sqrt{2b_s}`, its
test and field matrices of the ordered pair :math:`(a, b)` are

.. math::

   C^T_{ab,ij}(b_a) = \big\langle e^{-i q_a\cdot x_a}\psi_i,\;
   C_{ab}\big[F_{Ma} e^{i q_a\cdot x_a}\psi_j,\; F_{Mb}\big]\big\rangle ,
   \qquad
   C^F_{ab,ij}(b_a, b_b) = \big\langle e^{-i q_a\cdot x_a}\psi_i,\;
   C_{ab}\big[F_{Ma},\; F_{Mb} e^{i q_b\cdot x_b}\psi_j\big]\big\rangle .

The adiabatic parts :math:`-(Z_s e\phi/T_s)F_{Ms}` of the two species add
:math:`-(Z_a/T_a + Z_b/T_b)\,e\phi\,C_{ab}[F_{Ma}, F_{Mb}]`. This is zero for
:math:`T_a = T_b`. For :math:`T_a \ne T_b` it is a neglected term, as it is in
``landau``: it is the perturbed counterpart of the equilibrium heat exchange
:math:`C_{ab}[F_{Ma}, F_{Mb}]`, which the gyrokinetic ordering takes to be as slow as
transport. Leaving it out rests on that ordering, not on its size, which can be of
order one for unlike ions. As a measure, take the response of species :math:`a` to a
perpendicular temperature perturbation
:math:`(Z_a e\phi/T_a)(x_\perp^2 - 1)F_{Ma}` at :math:`k_\perp = 0`, with the test and field
parts of :math:`C_{aa}` and the test part of :math:`C_{ab}`, and compare Euclidean norms
over the ``(2, 4)`` moments. At :math:`T_a/T_b = 0.5` and at 2 the neglected term divided by that
response is :math:`3\times10^{-4}` for electrons on deuterium, 0.10 and 0.014 for
deuterium on electrons (at :math:`T_e/T_D = 0.5` and 2), 0.7 to 1.7 for an equal D-T
mixture and 0.2 to 0.6 between deuterium and W40+ at :math:`n_W/n_D = 10^{-4}`. For
charges of opposite sign it also vanishes where :math:`|Z_a|/T_a = |Z_b|/T_b`.

For like species, :math:`C(b)` is
real, symmetric and negative semidefinite at every :math:`b`
(self-adjointness and the reflection :math:`x_1\to -x_1`). For multiple species
at equal temperatures (:math:`T_a = T_b`), the coupled operator weighted by
:math:`n_a T_a` is symmetric and negative semidefinite (H-theorem); when
:math:`T_a \ne T_b`, the pair operator remains real and conserving at :math:`b = 0`
but is no longer self-adjoint.

- Test part. Conjugating the divergence form of the unlike-species test-particle
  operator by :math:`e^{-iq_a\cdot x_a}` adds terms linear in :math:`q_a`,
  which vanish under the gyroangle average, and one quadratic term, so exactly
  :math:`C^T_{ab}(b_a) = C^T_{ab}(0) + b_a K_{ab}` with
  :math:`K_{ab,ij} = -\langle\psi_i\psi_j[D_{\perp,ab}(1+\xi^2) + D_{\parallel,ab}(1-\xi^2)]\rangle`
  evaluated at :math:`y = x_a / s_{ab}` with :math:`s_{ab} = v_{\mathrm{th},b}/v_{\mathrm{th},a}`.
  This is the classical gyro-diffusion damping; it depends on :math:`b_a`
  linearly and needs no spatial matrix storage per pair.
- Field part. The Landau tensor is the Hessian of :math:`|g|`,
  :math:`g = v - v'`, and
  :math:`|g| = \pi^{-1/2}\int_0^\infty dt\,t^{-2}(1 - e^{-t^2g^2})`. After two
  integrations by parts the matrix is
  :math:`\int dt\,t^{-2}\langle D_i\,e^{-t^2g^2} R_j\rangle`, with :math:`D_i` and
  :math:`R_j` the velocity divergences of the two flux factors. At fixed
  :math:`t` this is a Gaussian integral that factorizes over the Cartesian
  components, because :math:`L_l(x^2+y^2)` is a finite sum of products of Hermite
  polynomials, and each factor follows from a two-term recurrence. With
  :math:`b_b/b_a = (\rho_b/\rho_a)^2` fixed by the species,

  .. math::

     C^F_{ab}(b_a) = \sum_s\sum_{j=0}^{2N_l}
     W_j(s)\,\frac{(\varepsilon_s b_a)^j}{j!}\,e^{-\varepsilon_s b_a} ,

  a 160-point trapezoidal rule in :math:`s`, with :math:`\sinh s\propto t`. Velocity
  space is integrated exactly, so there is no expansion degree to choose. For equal
  :math:`Z/m` (like species, or deuterium and He4) the integrand has a layer that
  narrows as :math:`b^{-1/2}` in :math:`1/t`; in :math:`t` it moves out to order
  :math:`b^{1/2}`, with a width of that order. In :math:`s` it only moves, so the same
  points resolve it at every :math:`b` tested, up to :math:`10^9`. A concrete ``b`` beyond
  that gives a warning. The sign of
  :math:`q_a q_b` enters through :math:`q_a\cdot q_b`, so that
  :math:`O(k_\perp^2)` :math:`E\times B` friction cancels for opposite charges.

:math:`W_j` and :math:`\varepsilon_s` are built once on the host; the
dependence on :math:`b` is JAX, so the operator is differentiable in
:math:`k_\perp^2`, exactly at :math:`b = 0` too, and in the collision frequencies.
For two or more species ``mass``, ``temperature`` and ``charge`` are concrete host
inputs (not differentiated). A concrete ``b`` that is negative, not finite, or whose
species entries do not share one :math:`k_\perp` to round-off is refused. Only a concrete
``b`` can be refused or give a warning; inside ``jax.jit`` its values cannot be checked.
Cast masses, temperatures and :math:`k_\perp` to the wanted precision before forming
``b``: a float32 product cast to float64 afterwards is in general refused. All pairs are then built from the
``b`` of the first species. The time integrators evaluate the field matrices once
per run (``bind``), one per grid point. If they would take more than 1 GiB, the points
removed by the 2/3 mask, where :math:`b = 0`, share one: 30,273 instead of 67,584
matrices per species pair on a :math:`64\times64\times32` grid. The limit is a choice;
sharing saves memory, not time. With a traced ``b`` every point has its own matrix.

Against a direct quadrature of the Landau weak form that uses no expansion, the
field matrices of e-D, D-T, D-He4, D-C6+, D-W40+ and e-W40+ agree to
:math:`1.1\times10^{-12}` per unit pair frequency (entries up to 1.5) for
:math:`T_a/T_b = 0.5, 1, 2` and :math:`b` from 0 to 1500 at ``(2, 4)``, and to
:math:`3\times10^{-13}` up to :math:`b = 100` at ``(3, 4)`` and ``(4, 6)``. Beyond
that range the density entry of equal-:math:`Z/m` pairs agrees with a separate
one-dimensional quadrature to :math:`10^{-12}` up to :math:`b = 10^9`, and all entries are
unchanged to :math:`10^{-12}` with half the step. This last test is
self-convergence, not an independent reference. Evaluated in float32, the entries differ from
those in float64 by less than :math:`10^{-6}`.

The physics gates check every entry against two independent references at
:math:`B = 0.5, 1.5, 4` for one species: a brute-force 3D quadrature of the gyroaveraged weak
form for the test part (converged to :math:`2\times10^{-13}`) and a
spherical-harmonic projection with library Bessel functions for the field part,
to :math:`10^{-9}`. Unlike pairs are checked against a Fourier-space evaluation of the
field part (the Landau kernel :math:`|v - v'|` as :math:`1/k^4`), value and
:math:`k_\perp^2` derivative, W40+ on deuterium at :math:`b = 60` included. The
:math:`O(b)` slopes give the classical particle flux of any pair and, for a
:math:`Z = 1` plasma, Braginskii's perpendicular friction, thermal force and heat
conduction. The gates also check that the test part is exactly linear in
:math:`b`, symmetry and negative semidefiniteness at
:math:`b \in [0, 18]` for three resolutions, and the drift-kinetic limit and
its invariants at :math:`b = 0`. At finite :math:`b` the density, momentum and
energy moments are not conserved by :math:`C(b)` alone: expanding
:math:`e^{-iq\cdot x}` and using :math:`C_0[1] = C_0[v] = C_0[v^2] = 0` gives,
to leading order, the density row :math:`-b\,(C_0 x_\perp^2/2)^T`, the
density diagonal :math:`b^2\lambda_2/3` (no like-species particle flux at
:math:`O(b)`), the parallel-momentum diagonal :math:`b\lambda_2`
(perpendicular viscosity) and the energy diagonal :math:`5bQ/2` for
:math:`x^2 - 3/2` (heat conduction), with :math:`\lambda_2` and :math:`Q` the
Rayleigh quotients of :math:`C_0` on :math:`l = 2` and on
:math:`x_\parallel(x^2 - 5/2)`. The gates check these to :math:`3b` relative at
:math:`b = 10^{-3}` and :math:`10^{-2}`, and the slopes of ``jax.jvp`` and
``jax.grad`` at :math:`b = 0` to :math:`10^{-10}`.

Cost
^^^^

Setup on 336 points in float64, first and second call on a laptop CPU, with the
largest :math:`b = 32`: 0.15 and 0.002 s for one species, 0.34 and 0.007 s for
electrons and deuterium, 0.20 and 0.014 s for D-T-W40+ at ``(2, 4)``; 0.24 and
0.018 s, and 0.22 and 0.036 s, for the two multi-species cases at ``(4, 8)``. The work
per point is the same at every :math:`b`, and the process peaks at 0.32 GiB, against
0.12 GiB before the build. The host factors of one pair take about 2 s at ``(16, 31)``.

The run then stores the field matrices, :math:`n_s^2 n^2` values per point for
:math:`n = N_l N_m` moments; the test part is applied from :math:`(n_s, n_s, n, n)`
matrices. For one species this is 0.03 GB at 8 moments on a 32x64x32 grid, 0.17 GB
at 18, 8.6 GB at 128 and 137 GB at 512; for two species it is :math:`4\times` as
much (0.64 GB in float32 at ``(4, 8)`` on 96x17x24). The right-hand side multiplies
the real matrices with the real and imaginary parts of ``H`` in one loop over the
grid, with no copy of the matrices: 1.3 ms for electrons and deuterium at ``(2, 4)``
on 10752 points.

Python collision protocol
^^^^^^^^^^^^^^^^^^^^^^^^^

A collision model receives a post-field ``CollisionContext`` (``distribution``,
``hamiltonian``, ``fields``, ``cache``, ``parameters``; see
``src/gkx/operators/collision.py``), so finite-Larmor models can distinguish the
evolved distribution :math:`G` from the Hamiltonian response :math:`H`. It
implements

- ``apply(context)``, the complete unit-weight RHS, including low-rank or dense
  field-particle terms; and optionally
- ``SplitCollisionOperator.split_step(context, dt)``, an exact or implicit
  finite-time update. The runtime does not route this method.

Pass the model to ``linear_rhs_cached`` or ``nonlinear_rhs_cached`` with
``collision_operator=``. The callback must return a JAX array with the state
shape. GKX removes the built-in collision contribution before adding
``terms.collisions * operator.apply(...)``; hypercollisions stay independent:

.. code-block:: python

   class CollisionModel:
       def apply(self, context):
           return collision_rhs(
               context.distribution,
               context.hamiltonian,
               context.cache,
               context.parameters,
           )

   rhs, fields = nonlinear_rhs_cached(
       state, cache, parameters, terms,
       collision_operator=CollisionModel(),
   )

The callback runs after the field solve and is traced by JAX, so its array
operations stay differentiable. ``context.fields`` carries ``phi``, ``apar``,
and ``bpar``; ``context.hamiltonian`` follows the same enabled-field policy as
the gyrokinetic RHS.

The explicit steppers evaluate the conserving collision term in every
Runge--Kutta stage. The largest collision eigenvalue :math:`\lambda` (power
iteration at start-up; :math:`\lambda \approx 19\nu` for a (4, 48) electron
species) caps an adaptive step at :math:`1/\lambda`. ``[time] collision_split =
true`` applies the collision term and the diagonal hypercollisions once per step
after the stages instead (one forward-Euler step, first order in time) and
refuses a fixed step above :math:`1/\lambda`. The chain IMEX steps (``imex-ars3``, ``imex-ark3``)
advance the Landau operator by a local backward-Euler sub-step instead
(``collision_scheme = "implicit"``) when the explicit collision bound would
bind, which removes :math:`\nu_e` from the step-size bound (:doc:`guidance`).

Diagnostics in ``src/gkx/operators/linear/dissipation.py``:

- ``collision_invariant_rates`` returns the discrete long-wavelength density,
  parallel-momentum, and thermal-energy rates of a state-shaped contribution.
- ``collision_quadratic_rate`` evaluates
  :math:`\operatorname{Re}\langle H,C[H]\rangle` with optional species/spatial
  weights.
- ``multispecies_collision_invariant_rates`` returns each species' particle
  rate and the weighted sums

  .. math::

     \dot P_\parallel = \sum_s n_s\sqrt{m_s T_s}\,\dot N_s^{10},
     \qquad
     \dot E = \sum_s n_s T_s
     \left(\sqrt{2}\,\dot N_s^{20}+2\dot N_s^{01}\right),

  which must all vanish for a species-coupled model.

Research operators (Python only)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The following are exported from ``gkx.operators.linear`` (or the module named)
for verification and model development. None of them has a TOML selector.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - API
     - What it is
   * - ``apply_collision_moment_matrix``,
       ``interpolate_collision_moment_matrix``,
       ``apply_multispecies_collision_moment_matrix``
     - JAX application of dense moment matrices, including per-species and
       ordered target/source pair tables interpolated in :math:`k_\perp` on
       device.
   * - ``FiniteWavelengthCoulombOperator``
     - The gyrokinetic Coulomb operator of ``coulomb_finite_kperp`` for one or
       more species at any ``(Nl, Nm)``; ``finite_wavelength_coulomb_matrices``
       (one species) and ``finite_wavelength_coulomb_species_matrices``
       (multi-species) return its matrices at given :math:`b`.
   * - ``TabulatedMultispeciesCollisionOperator``,
       ``EqualSpeciesFiniteWavelengthSugamaOperator``
     - Finite-wavelength operators that interpolate user-supplied tables at
       :math:`B_a=\sqrt{2b_a}`. The equal-species form refuses multispecies
       input.
   * - ``parallel_electric_field_source``,
       ``solve_driven_collision_response``
     - The driven parallel-current problem :math:`C N_e + s_E = 0` of Frei,
       Ernst & Ricci (2022), Eq. (81), solved with ``jax.numpy.linalg.solve``.
   * - ``bessel_laguerre_kernels``,
       ``associated_bessel_laguerre_coefficients`` (``gkx.core_velocity``)
     - :math:`K_n(B) = e^{-B^2/4}(B^2/4)^n/n!` and the equation-(2.12)
       prefactor of Frei et al. (2021).
   * - ``conservative_full_f_dougherty_cross_moments``
       (``gkx.operators.nonlinear.collisions``)
     - The pairwise primitive moments of the improved multispecies Dougherty
       model (Francisquez et al., Eqs. (2.11)--(2.12)). This is a full-:math:`f`
       reference; it must not be inserted into the linearized field-particle
       restoration.

The multiprecision drift-kinetic coefficient algebra (equations
(3.53)--(3.56)) lives in the test support as an independent reference for the
Landau operator.

References: `Frei et al. (2021) <https://arxiv.org/abs/2104.11480>`_,
`Frei, Ernst & Ricci (2022) <https://arxiv.org/abs/2202.06293>`_,
`Abel et al. (2008) <https://arxiv.org/abs/0808.1300>`_ (the conservation,
null-space, adjointness and H-theorem requirements),
Sugama, Watanabe & Nunami, Phys. Plasmas 16, 112503 (2009) (the Sugama model),
Sugama, Matsuoka, Satake, Nunami & Watanabe, Phys. Plasmas 26, 102108 (2019)
(the improved model),
`Jorge, Ricci & Loureiro (2017) <https://arxiv.org/abs/1709.01411>`_ and
`Jorge, Frei & Ricci (2019) <https://arxiv.org/abs/1906.03252>`_ (the basis
transforms), and the
`improved multispecies Dougherty derivation <https://doi.org/10.1017/S0022377822000289>`_.

Collision verification
^^^^^^^^^^^^^^^^^^^^^^

Check invariant null modes, self-adjointness, dissipativity, direct velocity
projection and convergence in resolution for the selected operator.
The drift-kinetic and finite-wavelength models have different domains of
validity; finite-:math:`b` transport needs a converged finite-wavelength model.
See :doc:`validation` for the test workflow and the source references above for
the model definitions.

Hypercollisions
---------------

GKX implements an isotropic branch, a constant-coefficient
Hermite/Laguerre branch, and a :math:`|k_z|`-scaled Hermite branch:

.. math::

   \mathcal{R}_{hyper}^{const}
   =
   -w_{hyper}
   \Big[
      v_{th,s}\big(\tilde{\nu}_\ell r_\ell + \tilde{\nu}_m r_m\big)
      + \nu_{\ell m} r_{\ell m}
   \Big]G,

.. math::

   \mathcal{R}_{hyper}^{iso}
   =
   -w_{hyper}\,\nu_{hyper}\,r_{hyper}\,G,

.. math::

   \mathcal{R}_{hyper}^{|k_z|}
   \propto
   -w_{hyper}\,\nu_{k_z}\,|k_z|\,m^{p_m}\,G.

The :math:`|k_z|` branch acts on :math:`m > 2` (``mask_kz``): at ``Nm <= 3`` it
damps no moment and only the z-Nyquist sink of the ``k_y = 0`` row below remains;
building the linear cache then raises ``gkx.case_paths.MaskedHypercollisionWarning``.

The real ``k_y = 0`` row carries one more piece of the :math:`|k_z|` branch. Its
sampled z-Nyquist wave :math:`(-1)^j` has zero parallel derivative (the row is real,
so the derivative of that wave is zero), streaming never carries it to the moments
:math:`m > 2` the branch damps, and nothing else removes it at :math:`m \le 2`
without collisions. There the branch acts on every moment but the current
(global :math:`m = 1`, every Laguerre :math:`l`) at the top moment's rate,
:math:`-w_{hyper}\nu_{k_z}|k_N|\,P_N G` with :math:`P_N` the projection on that
wave, so it adds no rate the explicit step does not already resolve (acting on
:math:`h` would multiply the rate by the field response, as for the end layer). It
removes :math:`w_{hyper}\nu_{k_z}|k_N|\,\mathrm{Re}\langle P_N h, P_N G\rangle` of
free energy, positive whenever the wave dominates the row
(``test_real_row_z_nyquist_wave_decays_at_the_top_hypercollision_rate``).
On :math:`m = 1` the sink is not dissipative: with kinetic electrons and no
:math:`A_\parallel` it turns the electron :math:`\omega_H` wave of the row's smallest
:math:`k_x` unstable at a rate proportional to the sink, 0.96 :math:`v_{ti}/a` on the
Miller Cyclone deck at ``Nz = 24``, ``(Nl, Nm) = (4, 8)``, at :math:`\omega \approx
5200\,v_{ti}/a`. Turbulence seeds it, and after :math:`t \sim 140` the row's electron
current near the ends of the line holds most of the free energy, the heat
flux bursts and the step collapses
(``test_the_real_row_nyquist_sink_leaves_the_electron_omega_h_wave_stable``). With
:math:`A_\parallel` at :math:`\beta = 10^{-4}` the wave becomes a shear Alfven wave
and the row is stable with the sink on all moments (``Nz = 24``, ``(4, 8)``). On the s-alpha geometry the :math:`|k_z|` branch on
:math:`m \ge 3` still drives the same wave at low ``Nm`` (0.36 at ``Nm = 4``, 0.10 at
``Nm = 8``, no sink), so electrostatic kinetic-electron runs should still check the row.
Sparing only :math:`l = 0` gives the same largest growth rate wherever the row is
unstable on that deck (to five digits, :math:`k_x \rho_i \le 0.14`, ``Nl`` up to 4),
because there :math:`J_{l \ge 1} \approx 0` cuts the higher Laguerre currents off
from :math:`\phi`; at larger :math:`k_\perp` they couple through :math:`J_l` and the
mirror force like the :math:`l = 0` current, so the exemption keeps every :math:`l`.
The serial and Hermite-sharded right-hand sides (through
``_hypercollision_kz_source``) and the implicit line inverse (through
``hypercollision_kz_coefficient``) take it from one mask on the global Hermite
index (``nyquist_sink_spared``).
Without it turbulence piles free energy into the wave until the zonal flow it carries
quenches the flux: half the zonal free energy on the ETG deck of Nevins et al.
(2006, Phys. Plasmas 13, 122306) by ``t ~ 1000 L_T/v_te``, and a third of it on
collisionless Cyclone by ``t ~ 3000 a/v_ti``, where the ion heat flux falls from 6.9
to 1.9.
GX streams the wave with :math:`k_{N/2} = +\pi/\Delta z` on every row; GS2 and
stella difference along the field line with a little upwinding (``bakdif``,
``zed_upwind``), which damps the grid-scale wave.

The sink acts on ``k_y = 0`` only; the ``Ny/2`` row is a reported ``k_y > 0`` row and
keeps the :math:`m^{p}` law. It is part of the :math:`|k_z|` branch: with that branch
off, ``nu_hyper_m = 0``, only the constant branch on, or a species on the
reflectionless closure (whose last-moment sink replaces the band and this sink with
it), a collisionless species' wave is undamped, and nonlinear runs warn at setup. An
odd ``Nz`` has no such wave. At 4 points per turn the wave also carries resolved
geodesic content: with the :math:`|k_z|` branch on, the Rosenbluth-Hinton residual of
example 14 drops by 24% at ``Nz = 4`` per turn, 1% at 8, and not at all at 16. Zonal
decks with hypercollisions on therefore need ``Nz >= 16`` per turn.

Controls, and the branch each one reaches:

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - ``RuntimeCollisionConfig`` knob
     - Branch
     - Notes
   * - ``nu_hyper`` / ``p_hyper``
     - isotropic
     - always applied; defaults ``0.0`` / ``4.0``
   * - ``nu_hyper_l`` / ``p_hyper_l``
     - constant only
     - the Laguerre channel. The :math:`|k_z|` kernel has no :math:`\ell`
       index, so this knob needs ``hypercollisions_const = 1``
   * - ``nu_hyper_lm`` / ``p_hyper_lm``
     - constant only
     - mixed channel, same restriction
   * - ``nu_hyper_m`` / ``p_hyper_m``
     - both
     - the Hermite channel; the constant branch reuses it unless
       ``nu_hyper_m_const`` is set
   * - ``nu_hyper_m_const``
     - constant only
     - per-branch Hermite rate. ``None`` (default) reuses ``nu_hyper_m``;
       ``0.0`` gives a pure Laguerre sink beside an unchanged
       :math:`|k_z|` Hermite branch, so Hermite is not damped twice
   * - ``hypercollisions_const`` / ``hypercollisions_kz``
     - branch switches
     - see the defaults below

The defaults differ between a TOML run and a hand-built ``LinearParams``:

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - Setting
     - TOML runtime (``RuntimeCollisionConfig``)
     - Python ``LinearParams``
   * - ``hypercollisions_const`` / ``hypercollisions_kz``
     - ``0.0`` / ``1.0`` (the :math:`|k_z|` branch, as in the reference code)
     - ``1.0`` / ``0.0`` (the constant branch)
   * - ``nu_hyper_m``
     - ``1.0``
     - ``1.0``
   * - ``p_hyper_m``
     - ``None``, resolved to :math:`\min(20, \max(\lfloor N_m/2\rfloor, 1))`
     - ``20.0``

- ``RuntimePhysicsConfig.hypercollisions`` and
  ``RuntimeTermsConfig.hypercollisions`` gate the whole operator.

.. _velocity-regularization:

Declared velocity-space regularization
--------------------------------------

Because ``nu_hyper_l`` is branch-bound, a deck that set it under the runtime
defaults would have run with no Laguerre sink. That is an error:
:class:`~gkx.config.RuntimeCollisionConfig` refuses a nonzero ``nu_hyper_l`` or
``nu_hyper_lm`` while ``hypercollisions_const = 0.0``, and names the two ways
to fix it. Cross-section case validation also refuses those channels when
``RuntimePhysicsConfig.hypercollisions`` or
``RuntimeTermsConfig.hypercollisions`` disables the whole operator. A declared
regularization either acts or the run stops; it is never silently discarded.

This matters beyond configuration hygiene. For the Cyclone s-:math:`\alpha`
adiabatic-electron ITG mode at :math:`k_y \rho_i = 0.55`, certified eigenpairs
show that the collisionless growth rate is not converged in Laguerre
resolution: the eigenvector carries a cutoff pile-up that relocates to
0.79--0.85 of every new ``Nl`` instead of resolving, and the only ladder that
converges is the one with enough velocity-space dissipation to remove it. A
collisionless growth rate at such a point is a truncation value, not a
converged number.

Contract. Every collisionless linear row published from GKX declares the
velocity-space regularization it used, and reports the
:math:`\nu \to 0` (or :math:`\nu_{hyper} \to 0`) extrapolation rather than a
single regularized number. ``none`` is a legal declaration and the common one
for reference-code parity rows, whose decks must reproduce the reference
exactly; it commits the row to being reported as resolution-limited, not as a
converged growth rate. Report that declaration with the input configuration and convergence study
for each shared result.

Hyperdiffusion And End Damping
------------------------------

The perpendicular hyperdiffusion term is

.. math::

   \mathcal{R}_{k_\perp\text{-hyper}}
   =
   -w_{hyperdiff}\,D_{hyper}
   \left(\frac{k_\perp^2}{k_{\perp,\max}^2}\right)^{p_{hyper,k_\perp}} G,

masked by the dealias region. :math:`k_{\perp,\max}^2` is the dealiased corner
of the full grid: when a linear run selects a subset of ``ky`` rows, the parent
grid's :math:`|k_y|` at row ``(Ny - 1) // 3`` is carried as
``SpectralGrid.ky_cut`` and used in place of the missing row. ``D_hyper`` defaults to 0 and the
``hyperdiffusion`` term weight to 0, so it is off unless a deck enables it. Keep it off in
linear runs. With unit weight, a Fourier mode that the dealiasing mask retains and the
parallel boundary does not couple to others loses
:math:`D_{hyper}[(k_x^2+k_y^2)/(k_{x,cut}^2+k_{y,cut}^2)]^{p_{hyper,k_\perp}}` from its
growth rate. On a grid with ``Nx = 1``, ``Ny = 4`` and ``y0 = 1/ky`` the mode is its own
cutoff and loses all of ``D_hyper``.

The field-line end damping is :math:`\mathcal{R}_{end} = -w_{end}\,\nu_{end}\,d(z)\,H`,
where :math:`d(z)` is a smooth profile over the last ``damp_ends_widthfrac``
(default 0.125) of the chain at each end, and zero on a periodic boundary.
The zonal row carries no end damping. :math:`\nu_{end}` is one timestep-free
rate on every route; its default and how to check sensitivity are in
:ref:`end-damping`.

Controls:

- ``RuntimeTermsConfig.hyperdiffusion``
- ``RuntimeCollisionConfig.D_hyper``
- ``RuntimeCollisionConfig.p_hyper_kperp``
- ``[time] damp_ends_rate``
- ``RuntimeCollisionConfig.damp_ends_widthfrac``

Nonlinear :math:`E \\times B` And Flutter
-----------------------------------------

The nonlinear bracket is evaluated pseudospectrally:

.. math::

   \{f,g\} = \partial_x f\,\partial_y g - \partial_y f\,\partial_x g.

The electrostatic nonlinear term is

.. math::

   \mathcal{R}_{NL,E\times B} = -w_{nl}\,\{g,\langle \chi \rangle\},

and the electromagnetic flutter contribution couples adjacent Hermite moments:

.. math::

   \mathcal{R}_{NL,flutter}
   =
   -v_{th,s}
   \left(
   \sqrt{m}\,\{\langle A_\parallel \rangle,g\}_{m-1}
   +
   \sqrt{m+1}\,\{\langle A_\parallel \rangle,g\}_{m+1}
   \right).

Controls:

- ``TimeConfig.compressed_real_fft`` (default ``true``)
- ``TimeConfig.laguerre_nonlinear_mode`` (default ``"grid"``)
- ``TimeConfig.nonlinear_dealias`` (default ``true``, the 2/3 rule)
- ``RuntimeTermsConfig.nonlinear``

Source Mapping
--------------

- linear term kernels:
  ``src/gkx/terms/linear_terms.py`` and ``src/gkx/operators/linear/``
- collision models:
  ``src/gkx/operators/linear/collisions.py``,
  ``src/gkx/operators/linear/collision_tables.py``,
  ``src/gkx/operators/linear/collision_tables.py``
- nonlinear term kernels:
  ``src/gkx/terms/nonlinear.py`` and ``src/gkx/operators/nonlinear/``
- assembly:
  ``src/gkx/terms/assembly.py``
- low-level parameter container:
  ``src/gkx/operators/linear/params.py``
- runtime parameter surface:
  ``src/gkx/config.py``

Parameter Surface
-----------------

The primary parameter groups are:

- ``RuntimePhysicsConfig``
- ``RuntimeCollisionConfig``
- ``RuntimeNormalizationConfig``
- ``RuntimeTermsConfig``
- ``LinearParams``

For TOML syntax and all supported keys, see :doc:`inputs`.
