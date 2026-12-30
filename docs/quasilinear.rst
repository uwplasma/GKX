Quasilinear Transport
=====================

GKX computes quasilinear transport diagnostics from a linear eigenstate or a
late-time linear state. The linear diagnostic and the saturation model are kept
separate:

* linear weights are amplitude-normalized heat and particle fluxes computed
  with the same diagnostic kernels as runtime simulations;
* saturation rules are named, serialized model assumptions that convert a
  linear mode into a trend-level saturated estimate;
* calibrated absolute flux requires nonlinear training and holdout
  validation and cannot be inferred from an uncalibrated rule.

Scope
-----

Quasilinear outputs are linear diagnostics and model-dependent optimization
proxies. Absolute flux requires nonlinear calibration and independent holdout
validation in the intended regime. Assess uncertainty coverage and ranking
on held-out geometries before using a reduced model for optimization.

Literature anchors
------------------

The separation of linear weights from a saturation rule follows nonlinear tests
of quasilinear transport [Waltz09]_, the QuaLiKiz derivation [Stephens21]_,
profile-evolution use [Citrin17]_ and the review [Staebler24]_. Parker et al.
[Parker23]_ compare saturation rules as model assumptions rather than
consequences of the linear solve. SAT3 [Dudding22]_ and SAT3-NN [Sar26]_ use
spectrum-aware, database-calibrated saturation instead of one mixing-length
constant. For stellarator optimization GKX uses quasilinear fluxes as research
diagnostics and optimization proxies, following [Jorge24]_.

Configuration and outputs
-------------------------

Only the electrostatic channel is implemented; ``channels`` other than
``"es"`` raise an error
(``gkx.diagnostics.quasilinear_transport.normalize_quasilinear_channels``).

.. code-block:: toml

   [quasilinear]
   enabled = true
   mode = "weights"                 # or "saturated"
   saturation_rule = "none"
   amplitude_normalization = "phi_rms"
   kperp_average = "phi_weighted"
   csat = 1.0
   gamma_floor = 0.0
   include_stable_modes = false
   channels = ["es"]

The diagnostic writes:

* ``*.quasilinear.summary.json``: growth rate, frequency, normalization,
  ``kperp_eff2``, species weights and saturation metadata;
* ``*.quasilinear_species.csv``: species-resolved heat and particle flux
  weights and, when requested, saturated estimates;
* ``*.quasilinear_spectrum.csv``: one row per ``ky`` for ``gkx scan`` runs.

In the spectrum file ``ky`` is the requested scan coordinate (used for ordering
and plotting) and ``mode_ky`` is the signed grid mode the linear solve selected.
Keeping both stops negative-branch aliases from reordering linked-boundary or
imported-geometry spectra.

Running it
----------

.. code-block:: bash

   gkx run \
     --config examples/08_quasilinear/case_full.toml \
     --out tools_out/cyclone_quasilinear

or enable the diagnostic for another linear TOML from the command line:

.. code-block:: bash

   gkx run \
     --config examples/01_linear_tokamak/case_full.toml \
     --quasilinear \
     --ql-mode saturated \
     --ql-saturation-rule mixing_length \
     --ql-normalization phi_rms \
     --ql-csat 1.0 \
     --out tools_out/cyclone_quasilinear

For a ``ky`` spectrum use ``gkx scan``. ``--workers`` runs the per-``ky``
solves in parallel and keeps the serial ordering of the spectrum:

.. code-block:: bash

   gkx scan \
     --config examples/08_quasilinear/case_full.toml \
     --ky-values 0.1,0.2,0.3,0.4 \
     --quasilinear \
     --workers 2 \
     --out tools_out/cyclone_quasilinear_scan

Compare serial and worker runs with the same points and verify ordered
identity of both linear weights and saturated estimates.

The Miller companion spectrum uses ``ky`` values resolved by the nonlinear
run's ``Ny = 64`` grid:

.. code-block:: bash

   gkx scan \
     --config benchmarks/cases/cyclone_miller_quasilinear.toml \
     --ky-values 0.1,0.2,0.3,0.4,0.5 \
     --quasilinear \
     --out tools_out/miller_spectrum_scan

Model
-----

Linear eigenproblem
^^^^^^^^^^^^^^^^^^^

For a fixed flux tube and perpendicular mode the linear runtime solves the
matrix-free system

.. math::

   \frac{\partial G}{\partial t} = \mathcal{L}(\mathbf{p}) G,
   \qquad
   \mathcal{L} v_j = \lambda_j v_j,
   \qquad
   \lambda_j = \gamma_j - i\omega_j,

where ``G`` is the Hermite-Laguerre gyrocenter moment state, ``v_j`` a right
eigenvector, ``gamma`` the growth rate and ``omega`` the mode frequency
reported by the executable. The operator is assembled in
:mod:`gkx.terms.assembly` from the term modules under :mod:`gkx.terms`.

Field solve and linear weights
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fields are reconstructed from ``G`` with
``gkx.terms.assembly.compute_fields_cached``. The quasilinear diagnostic uses
``phi`` and sets ``A_parallel = B_parallel = 0``. The electrostatic heat-flux
weight contracts the radial :math:`E\times B` velocity with the
Hermite-Laguerre pressure moment:

.. math::

   v_{E,x,k} = i k_y \phi_k,
   \qquad
   \overline{p}_{s,k} =
   \sum_\ell \left(J_{\ell s}^{(\mathrm{fac})} G_{\ell,0,s,k}
   + \frac{1}{\sqrt{2}} J_{\ell s} G_{\ell,2,s,k}\right),
   \qquad
   Q_{s,k}^{(\mathrm{ES})} =
   \Re\left[v_{E,x,k}^* \overline{p}_{s,k}\right] W_k .

``J_{ls}`` are the Laguerre gyroaverage coefficients of species ``s`` and
``W_k`` includes the positive-``ky`` Hermitian factor, the dealias mask, the
flux-surface Jacobian and ``grad rho`` weight, species density and temperature
factors, and the diagnostic flux scale. The particle-flux weight uses the
density moment,

.. math::

   \overline{n}_{s,k} = \sum_\ell J_{\ell s} G_{\ell,0,s,k},
   \qquad
   \Gamma_{s,k}^{(\mathrm{ES})} =
   \Re\left[v_{E,x,k}^* \overline{n}_{s,k}\right] W_{\Gamma,k},

and is zero for one-ion adiabatic-electron cases. The kernels are
:func:`gkx.diagnostics.heat_flux_species`,
:func:`gkx.diagnostics.particle_flux_species` and
``_heat_flux_channel_contrib_species`` in :mod:`gkx.operators.moments`.

Amplitude normalization and effective scale
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. math::

   k_{\perp,\mathrm{eff}}^2 =
   \frac{\langle k_\perp^2 |\phi|^2 \rangle}{\langle |\phi|^2 \rangle},
   \qquad
   \widehat{Q}_{s} =
   \frac{\sum_k Q_{s,k}^{(\mathrm{ES})}}{\mathcal{N}_\phi},
   \qquad
   \widehat{\Gamma}_{s} =
   \frac{\sum_k \Gamma_{s,k}^{(\mathrm{ES})}}{\mathcal{N}_\phi}.

The averages use the runtime spectral and flux-tube volume weights, so the
weights are invariant under eigenfunction phase rotation and amplitude
rescaling. The default normalization is

.. math::

   \mathcal{N}_\phi =
   \sum_{k_x,k_y,z} w_{k_x,k_y,z} |\phi_{k_x,k_y}(z)|^2,

with the weights of
:func:`gkx.diagnostics.quasilinear_transport.spectral_phi_weights`, whose
``(k_y, k_x)`` factor is :func:`gkx.core_ky_layout.hermitian_mode_weights`
(see :doc:`numerics`).

``amplitude_normalization`` accepts:

* ``phi_rms``: weighted ``|phi|^2`` average (default);
* ``phi_midplane``: maximum midplane ``|phi|^2``;
* ``field_energy``: electrostatic field energy.

Saturation rules
^^^^^^^^^^^^^^^^

``saturation_rule`` sets the squared amplitude :math:`A_k^2`; the saturated
fluxes are :math:`Q_{s,k}^{(\mathrm{sat})} = A_k^2 \widehat{Q}_{s,k}` and
:math:`\Gamma_{s,k}^{(\mathrm{sat})} = A_k^2 \widehat{\Gamma}_{s,k}`.

.. list-table::
   :header-rows: 1
   :widths: 30 34 36

   * - Rule
     - :math:`A_k^2`
     - Use
   * - ``none``
     - not computed
     - linear weights only
   * - ``mixing_length``
     - :math:`C_{\rm sat}\max(\gamma_k-\gamma_{\rm floor},0)/k_{\perp,{\rm eff},k}^2`
     - baseline rule
   * - ``lapillonne_2011``
     - same as ``mixing_length``
     - named alias kept for input compatibility
   * - ``linear_weight``
     - :math:`C_{\rm sat}`
     - tests whether the weight spectrum alone transfers across geometries
   * - ``absolute_growth_mixing_length``
     - :math:`C_{\rm sat}|\gamma_k|/k_{\perp,{\rm eff},k}^2`
     - stress test that gives stable branches nonzero intensity

``include_stable_modes = true`` drops the ``max(., 0)`` clamp. A rule returns
zero when ``kperp_eff2`` is non-positive or non-finite. These rules are
baselines for software validation and sensitivity studies; none is a
predictive absolute-flux model.

The eigenvector mixing-length proxy is :math:`Q = \widehat{Q}\,A_k^2` with the
amplitude from :func:`gkx.diagnostics.quasilinear_transport.mixing_length_amplitude2_jax`.
The solver objective vector uses the signed growth rate. To use its eigenvector
heat-flux weight and effective perpendicular wavenumber in the VMEX objective,
set ``VMEXTransportObjectiveConfig(kind="eigenvector_quasilinear_flux")``.
Its optional ``growth_softplus_beta``, the sharpness :math:`\beta`, smooths
the drive through marginality as the :math:`C^2` smooth positive part
:math:`x_+\tanh^2(\beta x_+)` (:math:`x_+ = \max(x, 0)`): identically zero
(with zero gradient) for stable modes :math:`x \le 0`, non-negative and
monotone non-decreasing everywhere with :math:`0 \le f(x) \le \max(x, 0)`
(slope peaking near ``1.321`` at :math:`\beta x \approx 1.35` before relaxing
to ``1``), and :math:`0.999x` at :math:`x=4/\beta`.

``quasilinear_flux`` and the default ``nonlinear_window_heat_flux`` also take
the eigenvector's heat-flux weight and ``kperp_eff2``. Despite the name,
``kind="nonlinear_window_heat_flux"`` is an algebraic reduced linear-to-nonlinear
proxy computed from the linear solver table as
:math:`C_{\rm sat}\,W_Q\,2\gamma_+/\max(1 + 2.2\,k_{\perp,{\rm eff}}^2 + 0.15\,\gamma_+,\text{floor})`,
not a nonlinear gyrokinetic trajectory window (see :doc:`nonlinear_autodiff` for
checkpointed differentiation of a nonlinear time window). Both use the same smooth
positive part :math:`x_+\tanh^2(\beta x_+)` of gamma and of the heat-flux
weight: zero for :math:`x \le 0` and :math:`x` once :math:`\beta x \gg 1`.
Gamma is in :math:`v_t/a`; the default
:math:`\beta = 4/\gamma_{\rm ref}` with :math:`\gamma_{\rm ref} = 0.01`
(``growth_softplus_beta`` overrides it). The softplus used before had a
:math:`\log 2/\beta` offset at zero, so a marginal mode counted as one growing
at :math:`0.04\,v_t/a`.
The rows of every tube and ``ky`` come from one vmapped call of
:func:`gkx.objectives.solver_objective_table_from_geometries`.
``transport_weights="propagator"`` selects no eigenpair and no start vector.
With :math:`M(t) = e^{tA}` it propagates every basis vector: gamma is
:math:`(\log\|M(2T)\|_F - \log\|M(T)\|_F)/T`, and omega, ``kperp_eff2``
and the flux weights are ratios of traces over the columns :math:`X` of
:math:`M(2T)`, e.g. :math:`W_Q = \mathrm{tr}(X^H H_Q X)/\mathrm{tr}(X^H H_\phi
X)`. These are unchanged by a change of basis that is unitary in the norm the
propagator is measured in (below), and smooth where modes swap, are
degenerate or meet at an exceptional point. Each mode enters with
weight :math:`e^{4\gamma_k T}`, so the leading mode's values are recovered
once :math:`4\,\Delta\gamma\,T` exceeds :math:`\log n` plus the accepted
error (``n`` modes; the growth rate needs :math:`2\,\Delta\gamma\,T`), and a
nearly degenerate cluster gives a smooth growth-weighted mixture. For a
non-normal operator such as the gyrokinetic one, cross terms between modes
decay only as :math:`e^{-2\Delta\gamma\,T}`, the rate of gamma. The default
``propagator_horizon`` :math:`T = 512` gives :math:`\gamma_{\rm ref} T \approx 5`
e-folds per window; much shorter horizons are swamped by the many
weakly damped modes. One :math:`T` serves every sample (one per ``(surface,
alpha, ky)`` sample is also accepted). :math:`e^{T(A-\mu)/2^{16}}`, with
:math:`\mu` the mean real part of the spectrum, is squared with rescaling,
so the value stays finite while :math:`T(\max\mathrm{Re}\,\lambda-\mu) <
709\cdot 2^{16}` and :math:`T\|A-\mu\|_1 < 5.37\cdot 2^{33}`, about
:math:`4.6\times10^7` and :math:`4.6\times10^{10}`. The flux counts gamma by its
e-folds over the window, :math:`N_e = \gamma T`:
:math:`\log(1+e^{aN_e})/(aT)\,\sigma(a(N_e-N_0))`, half weight at
:math:`N_e = N_0` (``propagator_efold_threshold``, default 2: an
:math:`e^2` amplification), width :math:`1/a` (``propagator_efold_sharpness``,
default 2). A resolved mode keeps its growth rate and slope 1; a neutral
sample adds almost nothing, and a marginal one at :math:`T = 512` keeps a
smooth contribution that switches on near :math:`\gamma = N_0/T \approx 0.004`;
its weights tend smoothly to the average over the weakly damped modes.
``propagator_metric`` sets the norm. ``"euclidean"`` (the default) weights
every stored Hermite-Laguerre moment equally. ``"free_energy"`` uses the
discrete free energy :math:`W = \tfrac12 g^H P g` of
``gkx.operators.nonlinear.rhs.free_energy_budget``: :math:`P` is the diagonal
:math:`n_sT_s` times the Hermitian-mode and field-line volume weights, plus the
polarization and adiabatic-electron field energy of the quasineutrality solve
on the :math:`m = 0` moments, with the zonal :math:`\langle\phi\rangle`
correction at :math:`k_y = 0` (electrostatic only). With :math:`P = R^HR` the
trace route runs on :math:`B = RAR^{-1}` and maps the block back with
:math:`R^{-1}`, so every start direction carries the same free energy; a
change of variables that preserves :math:`W` leaves the result unchanged. The
two norms agree once the leading mode dominates both windows and differ while
it does not. On the Cyclone s-alpha tube, collisionless and undriven at
:math:`k_y = 0.3` and 0.7 (:math:`2\times3`, 16 points), :math:`\|PA +
A^HP\|/\|PA\| = 3\times10^{-16}`: the free-energy growth is below
:math:`3\times10^{-12}` at every :math:`T` from 1 to 512, the Euclidean one
reaches :math:`1.5\times10^{-3}` at :math:`T = 1`. With the Cyclone drive at
:math:`k_y = 0.52` the two differ by 10 % in gamma and 6 % in :math:`W_Q` at
:math:`T = 8` and agree to :math:`10^{-9}` at :math:`T = 512`. On the 84
Landreman-Paul QA samples the default objective changes by -8.0 % at
:math:`T = 64`, -0.36 % at 128 and +0.08 % at 512 at :math:`2\times3`
(boundary-gradient cosine 0.99997 at 512), and by -5.5 % at 64 and
:math:`-1.4\times10^{-6}` at 512 at :math:`4\times6` (cosine
:math:`1 - 3\times10^{-11}`). At :math:`k_y = 0` the metric weights the
flux-surface-averaged potential by :math:`1/b`: its condition number is 119 at
:math:`k_x\rho = 0.1`, against 2.2 at :math:`k_y = 0.52`. Use it for short
horizons, near-marginal or undriven tubes and :math:`k_y = 0`. Its cost is one
field solve per :math:`(k_x, z)` point, a Cholesky factor and three triangular
solves per sample: about 7 % more time for one value at :math:`4\times6`, and
10 % more peak memory for the 84-sample boundary gradient at :math:`2\times3`.
``transport_weights="geometric_heuristic"`` selects the fixed formula
of field-line metric and drift moments, with the signed growth rate (the
nonlinear-window proxy takes its smooth positive part). Use nonlinear flux
measurements to calibrate the proxy before interpreting its absolute scale.

Tube length and velocity resolution of the VMEX objective
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each tube of ``VMEXTransportObjectiveConfig`` spans ``npol`` poloidal turns
(default 1, ``ntheta`` points per turn) with periodic ends and ``nx = 1``. On
one periodic turn a mode extended along the field line reconnects to itself.
On the Cyclone base case (``s_hat = 0.8``; the geometry of
``benchmarks/cases/cyclone_miller_linear.toml`` through the objective's
operator) the one-turn growth rate differs from that of the deck's three-turn
linked tube with end damping by:

.. list-table::
   :header-rows: 1

   * - :math:`k_y\rho_i`
     - 0.1
     - 0.2
     - 0.3
     - 0.4
     - 0.5
     - 0.6
   * - one turn, :math:`(N_l, N_m) = (8, 16)`
     - +84 %
     - +30 %
     - +12 %
     - +4 %
     - -1 %
     - -4 %
   * - three turns, (8, 16)
     - +13 %
     - +0.2 %
     - +0.3 %
     - +0.4 %
     - +0.7 %
     - +0.8 %
   * - five turns, (8, 16)
     - +0.5 %
     - +0.1 %
     - +0.3 %
     - +0.4 %
     - +0.7 %
     - +0.8 %

At :math:`(N_l, N_m) = (12, 48)` one turn is +107 % at :math:`k_y = 0.1`,
+11 % at 0.3 and -7 % at 0.6 against the GX benchmark values; three turns
give :math:`\gamma = 0.12545` at 0.3 (GX 0.12546) and five turns are within
1.6 % at 0.1. Use ``npol >= 3`` on sheared surfaces and ``npol = 5`` when
:math:`k_y \lesssim 0.1` carries weight.

On the Landreman-Paul QA seed (``s_hat`` about 0.01; 84 samples at
:math:`a/L_T = 2.49`, :math:`(N_l, N_m) = (4, 10)`) the default heat-flux
objective changes by -3.5 % with three turns and -2.4 % with five, and no
:math:`k_y` share by more than 0.011. Above :math:`a/L_T \approx 4` the growth
rate of one tested sample (``s = 0.3``, :math:`k_y = 0.4`) depends on the
number of turns up to at least seven, so high-drive results there are not
converged in the tube length. Linked ends with end damping do not replace the
longer tube: on this seed they damp the extended low-shear mode, every sample
is stable at :math:`a/L_T = 2.49`, and the tested sample is stable at every
:math:`a/L_T` from 1 to 8 on one to five turns.

``n_laguerre = 2, n_hermite = 3`` (the default) is a screening resolution. On
the same seed the ratio of the objective at two optimised boundaries to its
seed value is 0.886 and 0.763 at :math:`2\times3`, against 0.839 and 0.683 at
:math:`4\times10`; :math:`4\times10` agrees with :math:`6\times12` and
:math:`8\times16` to 2-3 % in this ratio on subsets of the samples. At
:math:`2\times3`, :math:`k_y = 0.05` carries 12 % of the objective against
3 % at :math:`4\times10`, and the boundary gradient has cosine 0.23 with the
:math:`4\times6` gradient. Check optimisation results at :math:`4\times10`.
At ``n_hermite = 3`` the default closure, ``hypercollisions_kz``, acts on no
moment: it is masked to :math:`m > 2` (``mask_kz`` in
``gkx/operators/linear/cache_arrays.py``), so the default operator equals the
one with hypercollisions off, entry for entry, and has no velocity-space
dissipation. It acts from ``n_hermite = 4``: on the Cyclone tube at
:math:`k_y = 0.3` (16 points) it moves the leading growth rate from 0.129 to
0.145 at :math:`2\times4` and from 0.125 to 0.128 at :math:`4\times6`. A linear
cache built at ``n_hermite <= 3`` with this term requested raises one
``gkx.case_paths.MaskedHypercollisionWarning`` (a ``RuntimeWarning``;
``-W "ignore::gkx.case_paths.MaskedHypercollisionWarning"`` silences it).

The operator size is :math:`N_l N_m\,\mathrm{ntheta}\,\mathrm{npol}`; dense
memory grows as its square. ``surface_chunk_size`` bounds the batch of tubes.

``gkx.diagnostics.quasilinear_transport.quasilinear_feature_objective`` exposes
the same rules on feature vectors ``[gamma, kperp_eff2, flux_weight]``; the unit
tests check its Jacobians against central finite differences.

Implementation map
------------------

.. list-table::
   :header-rows: 1

   * - Layer
     - Source
     - Responsibility
   * - Quasilinear weights
     - :mod:`gkx.diagnostics.quasilinear_transport`
     - ``k_perp`` scale, heat and particle weights, saturated outputs
   * - Diagnostic kernels
     - :mod:`gkx.diagnostics`, :mod:`gkx.operators.fluxes`
     - heat, particle and field-energy contractions shared by linear and
       nonlinear paths
   * - Runtime plumbing
     - :mod:`gkx.runtime`, :mod:`gkx.workflows.runtime.artifacts`
     - single-run and scan execution, command-line overrides, JSON/CSV writing
   * - Input keys
     - :mod:`gkx.config` (``RuntimeQuasilinearConfig``),
       :mod:`gkx.workflows.runtime.toml`
     - ``[quasilinear]`` parsing and round-trip serialization
   * - Calibration reports
     - :mod:`scripts.checks._gates.quasilinear_calibration`
     - train/holdout/audit record fields, spectrum integration, nonlinear-window
       ingestion, scale fitting and scoring
   * - Differentiability gates
     - :mod:`gkx.objectives.autodiff_validation`
     - finite-difference checks, dense operator fixtures and implicit
       isolated-eigenpair sensitivities

Algorithm
---------

One linear mode:

.. code-block:: text

   build grid, geometry, species and linear cache
   solve the eigenproblem or fit the late-time linear state
   reconstruct phi; compute kperp_eff2 from |phi|^2 weights
   contract heat and particle fluxes with the runtime diagnostic kernels
   divide by the amplitude normalization; optionally apply a saturation rule
   write summary JSON and species CSV

A ``ky`` scan repeats this per requested ``ky``, selects the closest grid mode,
stores ``ky`` and ``mode_ky``, and writes ``*.scan.csv`` and
``*.quasilinear_spectrum.csv``.

Calibration against nonlinear windows:

.. code-block:: text

   load a nonlinear diagnostic CSV or NetCDF over a declared time window
   compute late-window convergence metadata after transient removal
   require finite mean, running-mean drift, block-bootstrap SEM and provenance
   integrate the linear quasilinear spectrum
   create train, holdout or audit points
   optionally fit one multiplicative scale on train points only
   score holdouts against the mean-relative-error and window gates

Differentiability
-----------------

Production linear solves are matrix-free. Dense matrices are built only in
small validation fixtures by
:func:`gkx.objectives.autodiff_validation.explicit_complex_operator_matrix`.
Eigenvalue sensitivities use JAX derivatives of the matrix entries and the
isolated-branch relation

.. math::

   \frac{\partial \lambda}{\partial p_i}
   =
   w^\dagger \frac{\partial \mathcal{L}}{\partial p_i} v,
   \qquad
   w^\dagger v = 1,

where ``v`` and ``w`` are right and left eigenvectors. Eigenfunction-dependent
observables use the implicit perturbation system

.. math::

   \begin{bmatrix}
   \mathcal{L} - \lambda I & -v \\
   w^\dagger & 0
   \end{bmatrix}
   \begin{bmatrix}
   \partial_i v \\
   \partial_i \lambda
   \end{bmatrix}
   =
   \begin{bmatrix}
   -(\partial_i \mathcal{L})v \\
   0
   \end{bmatrix},

with gauge ``w^\dagger \partial_i v = 0``, which makes the derivative unique for
phase-invariant observables. ``jnp.linalg.eig`` does not differentiate
non-Hermitian eigenvectors unless the caller opts in through
``lax_linalg.eig(..., enable_eigvec_derivs=True)`` (``jax >= 0.10.1``); the
implicit left/right path is the validation route for quasilinear observables.

The research path of ``examples/08_quasilinear/run.py`` applies it to
a small Cyclone linear-RHS fixture. The differentiated observable is
:math:`[\gamma, \omega, k_{\perp,\mathrm{eff}}^2, \widehat{Q}_i,
Q_i^{(\mathrm{ML})}]`, where :math:`Q_i^{(\mathrm{ML})}` is the uncalibrated
mixing-length heat-flux proxy, with respect to ``[a/L_n, a/L_Ti]``. Compare with central finite differences that follow the nearest isolated
branch, and inspect the eigenvalue gap before interpreting the derivative.

.. code-block:: bash

   python examples/08_quasilinear/run.py

Tests
-----

The fast suite covers:

* TOML and command-line plumbing for ``[quasilinear]``;
* phase and amplitude invariance of the linear weights;
* rejection of electromagnetic channels;
* summary and species artifact serialization, and ordered worker scans;
* AD-versus-finite-difference checks of ``quasilinear_feature_objective`` and
  of isolated-eigenvalue and implicit eigenpair sensitivities on small dense
  GKX linear-RHS fixtures.

Calibration reports
-------------------

Calibration artifacts use :mod:`scripts.checks._gates.quasilinear_calibration`, so
train, holdout and audit points share one set of fields. A report is promoted to
``calibrated_absolute_flux`` only when it has at least one training point, at
least one holdout, passed finite late-window convergence metadata for every
holdout, and a passed holdout mean-relative-error gate. Otherwise it is demoted
to ``calibration_dataset`` or ``training_or_audit_only``.

The one-constant fit is

.. math::

   Q^{\rm QL}_{i}
   = C_{\rm sat} \sum_{k_y} A^2(k_y)\,\widehat Q_i(k_y)\,\Delta k_y,
   \qquad
   C_{\rm sat}
   = \frac{\sum_{j \in {\rm train}} q_j^{\rm raw} Q_j^{\rm NL}}
          {\sum_{j \in {\rm train}} (q_j^{\rm raw})^2},

where :math:`q_j^{\rm raw}` is the unscaled spectrum sum and
:math:`Q_j^{\rm NL}` the nonlinear window mean. The gate is

.. math::

   \left\langle
   \frac{|Q^{\rm pred} - Q^{\rm NL}|}{\max(|Q^{\rm NL}|, Q_{\rm floor})}
   \right\rangle_{\rm holdout}
   \le 0.35 .

Window metadata comes from ``scripts.checks._gates.transport_windows`` and records the
transient cutoff, late-window mean and standard deviation, running-mean drift,
block-bootstrap SEM, sample counts and source provenance. Replicated windows are
combined with ``scripts.checks._gates.transport_windows.nonlinear_window_ensemble_report``,
which requires every input window to be promotion-ready and checks the relative
spread of the late-window means and the combined SEM.

The report builder rejects points whose rule differs from the report's
``saturation_rule``, non-finite predictions or window means, negative window
standard deviations, missing spectrum columns, all-non-finite samples and
non-positive ``delta_ky``.

``calibration_point_from_nonlinear_window_summary`` converts a nonlinear window
summary into a calibration point. CSV inputs use the ``t`` column and the
selected heat-flux column (usually ``heat_flux``). NetCDF inputs use
``Grids/time`` and map ``heat_flux`` to ``Diagnostics/HeatFlux_st`` and
``heat_flux_es``/``heat_flux_apar``/``heat_flux_bpar`` to the matching
``Diagnostics/HeatFlux*_st`` variables. Species are summed by default; pass
``--species-index`` to the report builder for an ion-only or electron-only
target. The window is the summary's ``tmin``/``tmax`` when present, otherwise
the full finite range.

Keep generated calibration reports and spectra outside version control.
Separate training, holdout and audit points and record the selected saturation
rule, spectrum integration weights and nonlinear diagnostic convention.
A fitted multiplier does not establish the physical validity of a saturation
rule. Require resolution checks and independent geometry holdouts before
reporting absolute flux accuracy.
