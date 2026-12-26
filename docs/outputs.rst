Saved Outputs and Restart Files
===============================

GKX supports two saved-output modes:

- lightweight prefix-based JSON/CSV sidecars for quick solver runs,
- nonlinear NetCDF restart bundles for parity, post-processing, and restart.

Nonlinear sampling in physical time
-----------------------------------

``[time] diagnostics_interval`` controls the diagnostics retained in the
returned nonlinear result. An interval is expressed in the same normalized
simulation-time units as ``t_max``. Thresholds are multiples of the interval
on the accumulated time axis, so crossing a runtime chunk does not restart the
sampling phase.

GKX retains the first available accepted-step sample at or after a threshold.
It does not interpolate the state or assign an artificial threshold timestamp.
One large step can cross several thresholds; its diagnostic row is kept only
once. The final accepted sample is always retained once. Thus adaptive sample
spacing can be irregular even when the requested interval is constant.
``dt_t`` remains the integration step associated with a retained sample; it is
not the time difference between adjacent saved rows.
NetCDF stores these steps as the optional float64 variable
``Diagnostics/dt_t``. Readers infer record spacing for legacy files that omit
this variable.

For example, fixed steps ending at ``0.1, 0.2, ..., 1.0`` and an interval of
``0.25`` retain ``0.3, 0.5, 0.8, 1.0``. A run ending before the first threshold
still retains its final sample. Output sampling does not change the integration
horizon or force the timestep controller to land on diagnostic thresholds.

``[output] time_interval`` separately thins nonlinear CSV and NetCDF history
among the diagnostic rows already available. It cannot provide finer time
resolution than the returned diagnostics. The same threshold and final-record
rules apply on the cumulative time axis, including checkpoint append. The
returned result, summary and final state are unchanged. This is a history-row
policy; ``time.nstep_restart`` and ``output.nsave`` still control restart
checkpoint cadence in steps.

For example:

.. code-block:: toml

   [time]
   chunk_steps = 64
   diagnostics_interval = 0.25

   [output]
   time_interval = 1.0

Physical-time interval options apply to nonlinear execution. Unsupported
linear or final-state-only policies raise instead of silently ignoring them.

Chunked runs keep the dense scalar monitoring traces needed for saturation
checks independently of the retained sampling interval. Thinning the returned
history does not itself reduce diagnostic computation or guarantee lower
integration cost. Choose ``resolved_diagnostics = false`` when mode-resolved
history is unnecessary. Unset intervals preserve step-stride sampling.

Runtime progress uses accumulated accepted simulation time against the full
requested horizon, with elapsed wall time accumulated across chunks. It does not restart
at each inner chunk. Saturation can end a run before the horizon is reached.

Lightweight saved outputs
-------------------------

When ``[output].path`` or ``--out`` is a plain prefix such as
``tools_out/runtime_case``, the runtime writes small sidecar files:

- linear point: ``*.summary.json`` and, when available,
  ``*.timeseries.csv`` (``t,signal_real,signal_imag,signal_abs``),
  ``*.eigenfunction.csv`` (``z,eigen_real,eigen_imag,eigen_abs``),
  ``*.wall_flux.csv`` on an open line (below), and
  ``*.state.npy`` when the final state is requested
- linear ``ky`` scan: ``*.summary.json`` and ``*.scan.csv``
- quasilinear diagnostics: ``*.quasilinear.summary.json``,
  ``*.quasilinear_species.csv`` and, for serial scans,
  ``*.quasilinear_spectrum.csv``
- nonlinear runtime: ``*.summary.json``, ``*.diagnostics.csv``, and
  ``*.state.npy`` when the final state is requested

A target that already ends in ``.json`` or ``.csv`` is used as that file's
exact name, and the other sidecars take its stem.

A ``method = "implicit"`` run reports in ``gamma`` and ``omega`` the
eigenvalue recovered from its backward-Euler trace (:doc:`numerics`). The fit
before that map is kept as ``gamma_uncorrected`` and ``omega_uncorrected``,
with the step as ``implicit_dt``: in ``*.summary.json`` and
``RuntimeLinearResult``, and for a scan as two more ``*.scan.csv`` columns and
the ``RuntimeLinearScanResult`` arrays. They are ``null`` (absent from the CSV)
for every other method. A time-fit scan records per ky whether its fit settled,
as a single run's ``fit_settled`` does: the ``fit_settled`` tuple, the summary
list and a ``*.scan.csv`` column (1, 0, or ``nan`` where the fit could not be
checked).

On an open line (``grid.boundary = "open"``) the linear diagnostics record, every
sample, the particle, energy and free-energy flux out through each wall
(``RuntimeLinearResult.wall_flux``, shape ``(t, quantity, wall, s, ky, kx)``, wall 0
at ``z_max``; :func:`gkx.operators.linear.open_boundary.wall_fluxes` times
:math:`v_{ts}`). These are flux densities at the wall: with the flux-tube particle
number :math:`N_s = \sum_z n_s\,\Delta z / B`,
:math:`dN_s/dt = -\sum_\mathrm{walls} \Gamma_s / B_\mathrm{wall}`. ``*.wall_flux.csv``
holds them at the fitted ``(ky, kx)``; ``q`` is ``zmax`` or ``zmin``, ``i`` the
species.

.. csv-table:: ``*.wall_flux.csv`` columns
   :header: "column", "units"

   "``t``", ":math:`a/v_{ti}`"
   "``particle_q_si``", ":math:`n_s v_{ti}/a`, per unit of :math:`z`"
   "``energy_q_si``", ":math:`n_s T_s v_{ti}/a`, per unit of :math:`z`"
   "``free_energy_q_si``", ":math:`\sum |W|^2/2` times :math:`v_{ti}/a`, per unit of :math:`z`"

Free-energy budget
------------------

``[output] free_energy_budget = true`` adds, at every diagnostic row of a
nonlinear run, the budget of the step that ends on that row
(``SimulationDiagnostics.free_energy_budget``, laid out as
``gkx.diagnostics_contract.FREE_ENERGY_BUDGET_LABELS``) as ``budget_*`` columns
of ``*.diagnostics.csv``. The equation and its discrete form are in
:ref:`free-energy-budget`.

.. csv-table:: ``budget_*`` columns
   :header: "column", "meaning"

   "``budget_W``", ":math:`W`, the free energy (``Wg`` plus the field energy of the field solve)"
   "``budget_dWdt``", ":math:`(W_{n+1}-W_n)/\Delta t` over the step"
   "``budget_drive``", "gradient drive, :math:`\sum_s (a/L_{Ts} Q_s + a/L_{ns} T_s\Gamma_s)` in the volume average"
   "``budget_streaming``", "zero on periodic and linked lines; minus the wall outflow on open lines"
   "``budget_mirror``, ``budget_curvature``, ``budget_gradb``", "zero (round-off)"
   "``budget_collisions``", "collisional dissipation, :math:`\le 0`"
   "``budget_hypercollisions``", "Hermite/Laguerre hypercollisions and the reflectionless closure, :math:`\le 0`"
   "``budget_hyperdiffusion``", "perpendicular hyperdiffusion, :math:`\le 0`"
   "``budget_end_damping``", "linked-chain end layers, :math:`\le 0`"
   "``budget_nonlinear``", "zero up to the Laguerre-grid truncation of the bracket"
   "``budget_residual``", "``dWdt`` minus the sum of the terms"

All rates are in :math:`W\,v_{ti}/a`. The residual is what the stepper does
differently from the midpoint rule, plus anything that changes the state outside
the right-hand side (state projection, split collision steps, a restart); it is
second order in ``dt`` for any stepper of order two or more. A rejected step
(``dt = 0``) leaves ``dWdt`` and ``residual`` NaN. A restart appends to the
NetCDF record; rows from a leg that ran without the budget are NaN. The cost is one more
right-hand side per diagnostic row, which is why it is off by default; an
adaptive run diagnoses every step (see "Physical-time" above).

**Worked example.** Add the switch to ``examples/03_nonlinear_tokamak/case_full.toml``
(Cyclone without collisions, 64 x 64 x 24, ``(Nl, Nm) = (4, 8)``), run it to
``t = 200`` and average the second half, where the free energy is steady to 0.5% of the
drive. The run takes about four minutes on a laptop CPU.

.. code-block:: toml

   [time]
   t_max = 200.0
   run_to = "t_max"

   [output]
   free_energy_budget = true

.. code-block:: bash

   gkx run --config case_full.toml --out runs/budget.out.nc

.. code-block:: python

   import numpy as np
   from gkx.diagnostics_contract import FREE_ENERGY_BUDGET_LABELS as LABELS
   from netCDF4 import Dataset

   with Dataset("runs/budget.out.nc") as file:
       t = np.array(file["Grids/time"][:])
       rows = np.array(file["Diagnostics/FreeEnergyBudget_t"][:])

   late = t > 100.0  # the saturated part of the run
   mean = np.average(rows[late], axis=0, weights=np.gradient(t)[late])
   drive = mean[LABELS.index("drive")]
   for name, value in zip(LABELS[1:], mean[1:]):
       print(f"{name:16s} {100 * value / drive:7.2f} %")

.. code-block:: text

   dWdt                0.53 %
   drive             100.00 %
   streaming          -0.00 %
   mirror             -0.00 %
   curvature           0.00 %
   gradb               0.00 %
   collisions          0.00 %
   hypercollisions   -58.01 %
   hyperdiffusion     -9.68 %
   end_damping       -31.74 %
   nonlinear          -0.00 %
   residual           -0.04 %

The gradients put free energy in. Hypercollisions, which end the cascade in
:math:`v_\parallel`, take 58% of it, the end layers of the linked field line 32% and
perpendicular hyperdiffusion 10%. The bracket and the parallel terms exchange free
energy between modes and moments without changing the total. All the losses of this
deck are numerical, because it has no collisions: with collisions on they take 40% of
the drive on the finer Cyclone deck of :ref:`free-energy-budget`.

**What to check.**

- Average over a saturated window: ``dWdt`` is then small against the drive.
- The residual should be small against the drive. If it is not, reduce the step.
- If hypercollisions carry most of the loss, repeat with more Hermite moments and
  another ``nu_hyper_m`` to see whether the heat flux depends on them.
- If the end layers carry much of it, repeat with a longer line.

**Limits.** The budget is recorded for nonlinear runs only. ``FreeEnergyBudget_t`` and
the CSV give totals over the box; ``FreeEnergyBudgetKy_t`` in the NetCDF file says at
which :math:`|k_y|` the free energy goes in or out. Neither resolves :math:`k_x`, nor
which :math:`k_y` the bracket takes the energy from.

Nonlinear NetCDF bundle
-----------------------

When the nonlinear output target ends in ``.out.nc`` (recommended) or another
``.nc`` suffix, GKX writes three coordinated files:

- ``case.out.nc``
- ``case.big.nc``
- ``case.restart.nc``

This is the format for nonlinear parity, restart, and external
post-processing.

The equilibrium shorthand ``gkx wout_XXX.nc`` writes this bundle by default:
a nonlinear run groups its artifacts under ``./<wout-stem>/`` with
``[output] path`` set to ``<wout-stem>/gkx.out.nc``, so the spectra, final
fields and restart file exist for the figure set. A linear run keeps
the plain prefix ``<wout-stem>/gkx``. An explicit ``--out`` or ``[output] path``
is used as given.

``*.out.nc``
^^^^^^^^^^^^

The main nonlinear history file contains:

- ``Grids``: coordinates ``time``, ``kx``, ``ky``, ``kz``, ``x``, ``y``, ``theta``
- ``Geometry``: flux-tube metric arrays and geometry scalars
- ``Inputs``: imported runtime metadata needed by the comparison tooling
- ``Diagnostics``: scalar, species-resolved, and resolved nonlinear outputs

The diagnostic group includes the main history series:

- ``Phi2_t``
- ``Wg_st``
- ``Wphi_st``
- ``Wapar_st``
- ``HeatFlux_st``
- ``ParticleFlux_st``
- ``TurbulentHeating_st`` when available
- ``FreeEnergyBudget_t`` (``time``, ``budget``) with ``[output] free_energy_budget``,
  columns in the order of the ``budget_*`` CSV columns
- ``FreeEnergyBudgetKy_t`` (``time``, ``ky``, ``budget``), the same by
  :math:`|k_y|` (``SimulationDiagnostics.free_energy_budget_ky``). Each row
  holds both signs of :math:`k_y`, so the rows add to the totals without a
  weight; with ``nonlinear_dealias = false`` the rows past the dealiased block
  are not written

It also carries resolved reductions used by the parity tooling, including
``*_kxst``, ``*_kyst``, ``*_kxkyst``, ``*_zst``, and ``Wg_lmst``.

The ``ky``-resolved ``Phi2``, ``Wg``, ``Wphi``, ``Wapar`` and
``TurbulentHeating`` spectra hold one row of each ``(ky, -ky)`` pair (GX
publishes the pair sum, twice these values for ``ky > 0``), so their totals
are the sum with weight 2 on every ``ky > 0`` row; the ``kx`` spectra, the
flux spectra and every ``*_t``/``*_st`` total already include both partners.

GKX weights the electrostatic energy of species :math:`s` by
:math:`n_s Z_s^2 [1-\Gamma_0(b_s)]/(2T_s)` times :math:`|\phi|^2`.
The field solve supplies :math:`b_s`, including its magnetic-field
scaling. GX omits the species factor in this diagnostic. For example,
:math:`n_s=0.2, Z_s=3, T_s=0.5` gives a factor of 3.6 at fixed
:math:`b_s`. The diagnostic evaluates :math:`\Gamma_0` exactly. The field
solve uses the finite Laguerre sum :math:`\sum_\ell J_\ell^2`. At two
Laguerre modes and :math:`b=2` or 5, the diagnostic gives about 5% or 14%
less polarization energy, respectively. This difference persists even
with kinetic electrons. The quasilinear ``field_energy`` normalization
uses the same diagnostic.

With Boltzmann electrons, ``Wg + Wphi`` (plus ``Wapar`` when electromagnetic)
omits their response energy and is not conserved. The unit-species
zero-drive benchmark has bounded excursions of 30--40 per cent with
no secular production and exactly ``gamma = 0``. The
:ref:`free-energy-budget` tracks the discrete balance.

For radial transport spectra, GX places a conjugate pair in the bin of
its positive-``ky`` representative. GKX assigns half of that pair to each
of ``kx`` and ``-kx`` so the radial spectrum is symmetric for real fields.
Self-conjugate rows keep their own contributions. Compare pair sums or total fluxes
across codes. Individual signed radial bins can differ.

``*.big.nc``
^^^^^^^^^^^^

The large-field sidecar stores the final state in forms convenient for
inspection and comparison:

- spectral ``Phi``, ``Apar``, ``Bpar``
- real-space ``PhiXY``, ``AparXY``, ``BparXY``
- basis moments such as ``Density``, ``Upar``, ``Tpar``, ``Tperp``
- particle moments such as ``ParticleDensity``, ``ParticleUpar``,
  ``ParticleUperp``, ``ParticleTemp``

Units of every variable
^^^^^^^^^^^^^^^^^^^^^^^

Every variable of ``*.out.nc`` and ``*.big.nc`` carries a ``units`` attribute.
The units are those of :doc:`normalization`: times in ``a/v_ti``, wave numbers
and lengths in ``rho_i``, fluxes in gyro-Bohm units
(``Q_gB = n_ref T_ref v_ti (rho_i/a)^2``, ``Gamma_gB = n_ref v_ti (rho_i/a)^2``),
the energy density ``W_gB = n_ref T_ref rho_*^2``, and the fields and moments
in the ``rho_*`` scaling of the delta-f. ``1`` is a pure number: a count, a
flag, or a quantity already divided by its reference (the geometry arrays carry
the ``L_ref`` and ``B_ref`` factors). ``Rplot`` and ``Zplot``, written only for
VMEC geometry, are in metres. The attribute is added only; names, dtypes and
the restart file are unchanged. The table below is the source
``gkx.artifacts.spectral_layout.NETCDF_UNITS``, and a test keeps the two equal.

.. csv-table:: Units by variable name
   :header: "Variable", "Units"
   :widths: 60, 40

   "``ny``","``1``"
   "``nx``","``1``"
   "``ntheta``","``1``"
   "``nhermite``","``1``"
   "``nlaguerre``","``1``"
   "``nspecies``","``1``"
   "``nperiod``","``1``"
   "``debug``","``1``"
   "``code_info``","``1``"
   "``nfp``","``1``"
   "``igeo``","``1``"
   "``slab``","``1``"
   "``const_curv``","``1``"
   "``mboz``","``1``"
   "``nboz``","``1``"
   "``geofile_dum``","``1``"
   "``zero_shat``","``1``"
   "``time``","``a/v_ti``"
   "``kx``","``1/rho_i``"
   "``ky``","``1/rho_i``"
   "``kz``","``1``"
   "``x``","``rho_i``"
   "``y``","``rho_i``"
   "``theta``","``1``"
   "``dt_t``","``a/v_ti``"
   "``FreeEnergyBudget_t``","``W_gB (W), W_gB v_ti/a (rates)``"
   "``FreeEnergyBudgetKy_t``","``W_gB (W), W_gB v_ti/a (rates)``"
   "``bmag``","``1``"
   "``bgrad``","``1``"
   "``gbdrift``","``1``"
   "``gbdrift0``","``1``"
   "``cvdrift``","``1``"
   "``cvdrift0``","``1``"
   "``gds2``","``1``"
   "``gds21``","``1``"
   "``gds22``","``1``"
   "``grho``","``1``"
   "``jacobian``","``1``"
   "``gradpar``","``1``"
   "``q``","``1``"
   "``shat``","``1``"
   "``shift``","``1``"
   "``rmaj``","``1``"
   "``aminor``","``1``"
   "``kxfac``","``1``"
   "``drhodpsi``","``1``"
   "``theta_scale``","``1``"
   "``alpha``","``1``"
   "``zeta_center``","``1``"
   "``zeta_plot``","``1``"
   "``Rmaj``","``1``"
   "``eps``","``1``"
   "``kappa``","``1``"
   "``kappa_prime``","``1``"
   "``tri``","``1``"
   "``tri_prime``","``1``"
   "``beta``","``1``"
   "``B_ref``","``1``"
   "``a_ref``","``1``"
   "``grhoavg``","``1``"
   "``surfarea``","``1``"
   "``Rplot``","``m``"
   "``Zplot``","``m``"
   "``Phi``","``rho_* T_ref/e``"
   "``PhiXY``","``rho_* T_ref/e``"
   "``Phi_zonal_mode_kxt``","``rho_* T_ref/e``"
   "``Phi_zonal_line_kxt``","``rho_* T_ref/e``"
   "``Phi2_t``","``(rho_* T_ref/e)^2``"
   "``Phi2_kxt``","``(rho_* T_ref/e)^2``"
   "``Phi2_kyt``","``(rho_* T_ref/e)^2``"
   "``Phi2_kxkyt``","``(rho_* T_ref/e)^2``"
   "``Phi2_zt``","``(rho_* T_ref/e)^2``"
   "``Phi2_zonal_t``","``(rho_* T_ref/e)^2``"
   "``Phi2_zonal_kxt``","``(rho_* T_ref/e)^2``"
   "``Phi2_zonal_zt``","``(rho_* T_ref/e)^2``"
   "``Apar``","``rho_* rho_ref B_ref``"
   "``AparXY``","``rho_* rho_ref B_ref``"
   "``Bpar``","``rho_* B(z)``"
   "``BparXY``","``rho_* B(z)``"
   "``Wg_st``","``W_gB``"
   "``Wg_kxst``","``W_gB``"
   "``Wg_kyst``","``W_gB``"
   "``Wg_kxkyst``","``W_gB``"
   "``Wg_zst``","``W_gB``"
   "``Wphi_st``","``W_gB``"
   "``Wphi_kxst``","``W_gB``"
   "``Wphi_kyst``","``W_gB``"
   "``Wphi_kxkyst``","``W_gB``"
   "``Wphi_zst``","``W_gB``"
   "``Wapar_st``","``W_gB``"
   "``Wapar_kxst``","``W_gB``"
   "``Wapar_kyst``","``W_gB``"
   "``Wapar_kxkyst``","``W_gB``"
   "``Wapar_zst``","``W_gB``"
   "``Wg_lmst``","``W_gB``"
   "``HeatFlux_st``","``Q_gB``"
   "``HeatFlux_kxst``","``Q_gB``"
   "``HeatFlux_kyst``","``Q_gB``"
   "``HeatFlux_kxkyst``","``Q_gB``"
   "``HeatFlux_zst``","``Q_gB``"
   "``HeatFluxES_st``","``Q_gB``"
   "``HeatFluxES_kxst``","``Q_gB``"
   "``HeatFluxES_kyst``","``Q_gB``"
   "``HeatFluxES_kxkyst``","``Q_gB``"
   "``HeatFluxES_zst``","``Q_gB``"
   "``HeatFluxApar_st``","``Q_gB``"
   "``HeatFluxApar_kxst``","``Q_gB``"
   "``HeatFluxApar_kyst``","``Q_gB``"
   "``HeatFluxApar_kxkyst``","``Q_gB``"
   "``HeatFluxApar_zst``","``Q_gB``"
   "``HeatFluxBpar_st``","``Q_gB``"
   "``HeatFluxBpar_kxst``","``Q_gB``"
   "``HeatFluxBpar_kyst``","``Q_gB``"
   "``HeatFluxBpar_kxkyst``","``Q_gB``"
   "``HeatFluxBpar_zst``","``Q_gB``"
   "``ParticleFlux_st``","``Gamma_gB``"
   "``ParticleFlux_kxst``","``Gamma_gB``"
   "``ParticleFlux_kyst``","``Gamma_gB``"
   "``ParticleFlux_kxkyst``","``Gamma_gB``"
   "``ParticleFlux_zst``","``Gamma_gB``"
   "``ParticleFluxES_st``","``Gamma_gB``"
   "``ParticleFluxES_kxst``","``Gamma_gB``"
   "``ParticleFluxES_kyst``","``Gamma_gB``"
   "``ParticleFluxES_kxkyst``","``Gamma_gB``"
   "``ParticleFluxES_zst``","``Gamma_gB``"
   "``ParticleFluxApar_st``","``Gamma_gB``"
   "``ParticleFluxApar_kxst``","``Gamma_gB``"
   "``ParticleFluxApar_kyst``","``Gamma_gB``"
   "``ParticleFluxApar_kxkyst``","``Gamma_gB``"
   "``ParticleFluxApar_zst``","``Gamma_gB``"
   "``ParticleFluxBpar_st``","``Gamma_gB``"
   "``ParticleFluxBpar_kxst``","``Gamma_gB``"
   "``ParticleFluxBpar_kyst``","``Gamma_gB``"
   "``ParticleFluxBpar_kxkyst``","``Gamma_gB``"
   "``ParticleFluxBpar_zst``","``Gamma_gB``"
   "``TurbulentHeating_st``","``W_gB v_ti/a``"
   "``TurbulentHeating_kxst``","``W_gB v_ti/a``"
   "``TurbulentHeating_kyst``","``W_gB v_ti/a``"
   "``TurbulentHeating_kxkyst``","``W_gB v_ti/a``"
   "``TurbulentHeating_zst``","``W_gB v_ti/a``"
   "``Density``","``rho_* n_s``"
   "``DensityXY``","``rho_* n_s``"
   "``ParticleDensity``","``rho_* n_s``"
   "``ParticleDensityXY``","``rho_* n_s``"
   "``Upar``","``rho_* v_ts``"
   "``UparXY``","``rho_* v_ts``"
   "``ParticleUpar``","``rho_* v_ts``"
   "``ParticleUparXY``","``rho_* v_ts``"
   "``ParticleUperp``","``rho_* v_ts``"
   "``ParticleUperpXY``","``rho_* v_ts``"
   "``Tpar``","``rho_* T_s``"
   "``TparXY``","``rho_* T_s``"
   "``Tperp``","``rho_* T_s``"
   "``TperpXY``","``rho_* T_s``"
   "``ParticleTemp``","``rho_* T_s``"
   "``ParticleTempXY``","``rho_* T_s``"

``*.restart.nc``
^^^^^^^^^^^^^^^^

The restart sidecar stores the nonlinear Hermite-Laguerre state in the packed
restart layout together with the final time. ``G`` is stored as ``f8`` when
the run is in float64 and as ``f4`` otherwise, so a fixed-step run split at a
restart equals the uninterrupted run bit for bit in either precision; GX's
``f4`` files still load. An adaptive ``rk4-pi`` run also stores the controller's
next step as the scalar ``dt_next``. An adaptive run does not shorten its last
step onto ``t_max``; it ends on the first step at or past it, as GX does. Legs
counted in steps (``--steps``) or ended by ``t_max`` therefore take the steps of
the uninterrupted run and continue it bit for bit on the same hardware. The
exception is an ``rk4-pi`` or ``lawson-rk4-pi`` leg without ``dt_max`` and ``exb_shear`` that
reaches ``steps * dt`` before its step count: its last step is shortened to end there, and ``dt_next`` is
the controller's step from before the cut, unless the shortened step itself asked for a smaller one. A file without ``dt_next``, or with one that is not a finite
positive number, starts from the CFL limit, as before. GKX can reload this file directly through either:

- the explicit ``[init] init_file`` path, or
- the higher-level ``[output] restart*`` controls.

The file has GX's restart layout: ``G`` has dimensions
``(Nspecies, Nm, Nl, Nz, Nkx, Nky, ri)`` on the dealiased block, ``ky >= 0``
only, with ``kx`` in FFT order (zero, the positive rows, then the negative
rows) and the real and imaginary parts on ``ri``; ``time`` is the final time.
GKX also writes the wavenumbers of the two axes as ``kx`` and ``ky`` and
refuses a file whose wavenumbers differ from the run's (another ``Lx`` or
``Ly``). This is the layout of ``restart_write`` and ``restart_read`` in GX's
``moments.cu`` (checked at GX commit ``3865a537``): a GX restart file starts a
GKX run, and GX reads a GKX file written in float32 (GX reads ``G`` in the
file's own type, so not an ``f8`` file). The root attribute ``schema_version``
is 2. A restart file of GKX 2.10 or earlier (``schema_version`` 1, no ``kx``
variable) stores ``kx`` as negative then positive rows and is refused; a file
with neither is read as a GX file, so a GKX 1.x restart file must be
regenerated too. GKX 2.10 and earlier refuse a file with ``schema_version`` 2
("unsupported GKX NetCDF schema_version 2") instead of reading its rows in the
wrong order.

Restart workflow
----------------

Recommended continuation configuration:

.. code-block:: toml

   [time]
   nstep_restart = 100

   [output]
   path = "tools_out/cyclone_release.out.nc"
   restart_if_exists = true
   save_for_restart = true
   append_on_restart = true
   restart_with_perturb = false

Behavior of the main restart controls:

- ``restart``: require and load a restart file
- ``restart_if_exists``: resume only if the restart file already exists
- ``restart_to_file`` / ``restart_from_file``: override the default sibling
  ``*.restart.nc`` path
- ``restart_scale``: scale the loaded state
- ``restart_with_perturb``: add a new analytic perturbation on top of the
  loaded state instead of replacing it
- ``append_on_restart``: keep prior ``*.out.nc`` history and append new samples;
  without that history (the file is gone, the key is ``false``, or
  ``restart_from_file`` names another run's file) the clock continues from the
  ``time`` stored in the restart file. Either way ``t_max`` is the end time on
  that clock, as in GX, not a duration: a restart already at or past it runs
  nothing, and with fixed steps neither does one within half a step of it; pass
  ``steps`` to run a given number of steps more. A sheared run
  (``exb_shear != 0``) is the exception: it restarts its clock and shearing
  origin at t = 0, so its ``t_max`` counts from the restart
- ``save_for_restart``: emit the checkpoint file during nonlinear runs
- ``time.nstep_restart`` or ``output.nsave``: choose checkpoint cadence in steps

For long jobs, the usual pattern is to rerun the same nonlinear command. If
``restart_if_exists = true`` and the checkpoint is present, the runtime resumes
from ``*.restart.nc`` and runs on to ``t_max``, the end time on the time axis of
``*.out.nc``, for fixed and adaptive steps alike. Raise ``t_max`` to continue a
finished run, or pass ``--steps N`` to add ``N`` steps; a rerun already at
``t_max`` does nothing and says so.

Plotting diagnostics
--------------------

Every run that writes an output prefix also draws its own figures beside that
output, so a finished run leaves both the data and the pictures of it. The
nonlinear figure set is:

- ``<base>.summary.png`` -- the one-page summary: ``Q(t)`` and ``Gamma(t)``
  with the measured window shaded and ``<Q> +/- SEM`` annotated, the ``Q(ky)``
  and ``Phi^2(ky)`` spectra, the real-space potential at the outboard
  midplane, and a text panel naming the equilibrium, the resolution, the input
  deck, the averaging window and where it came from, and the stop time. It is
  always written, and any panel the output form cannot supply says so in
  place rather than costing the page.
- ``<base>.flux_time.png`` -- ``Q(t)`` and ``Gamma(t)`` at full size.
- ``<base>.flux_spectra.png`` and ``<base>.phi2_spectra.png`` -- the
  ``ky``/``kx`` heat-flux spectra and the four-panel ``Phi^2`` summary. Both
  need the k-resolved spectra, which only the NetCDF bundle carries. The
  high-``ky`` check shown on the plot is

  .. math::

     R_{\rm tail} =
     \frac{\max_{k_y\,\mathrm{in\ top\ }10\%}|S(k_y)|}
          {\max_{k_y>0}|S(k_y)|}.

  ``R_tail >= 0.1`` prints a warning: increase ``Ny`` at fixed ``Ly``, then
  repeat a matched ``Nx``/``Ny`` scan. A small tail is necessary but does not
  prove convergence; trust ``Q(ky)`` even when ``Phi^2(ky)`` looks converged.
- ``<base>.snapshot_xy.png`` and ``<base>.flux_tube_3d.png`` -- the final
  potential as an ``x``-``y`` cut and on the field-aligned flux tube itself,
  which is the one figure showing the geometry the run was performed on. Both
  read the ``*.big.nc`` final-field companion and are skipped when the run did
  not write one.

A CSV diagnostics sidecar carries time traces only, so it gets the summary and
the flux traces. A linear point and a ``ky`` scan each write
``<base>.plot.png``; a linear point adds the field-line geometry. ``--plot``
also opens the figures in a window, and writes them beside the current
directory when the deck sets no output path. Pass ``--no-plots``, or set
``[output] plots = false``, to skip them. Plotting never affects a run's exit status: a failure prints a
warning and leaves the saved simulation untouched.

Alongside a NetCDF bundle the runtime also writes ``<base>.summary.json``,
which is where the measured saturation window and ``<Q> +/- SEM`` are recorded
in machine-readable form. ``gkx plot`` reads it back, so a re-plot shades the
same window the run reported rather than falling back to the second half of
the trace.

``gkx run`` also writes the deck as it ran, with flag overrides folded in, to
``<base>.resolved.toml``; rerunning it (with ``--out`` set elsewhere) gives the
same physics values bit for bit on CPU. The summary's ``provenance`` block, and
the root attributes of ``<base>.out.nc``, record the GKX, JAX, jaxlib and
SOLVAX versions, ``jax_enable_x64``, the device kind and count, the command
line (shell-quoted, home directory written ``~``, ``--set`` values as typed, so
do not pass a secret there), the wall time of this call (all checkpoint chunks
of it) and ``os.getloadavg()`` (absent where the platform has none). Neither
the user name nor the host name is recorded, but the resolved deck holds
absolute paths. A rerun into the same folder, or a restart, overwrites the
resolved deck and the attributes with those of the latest call. The command,
wall time and load differ between two runs of the same deck.

To re-render a saved bundle later, or to look at a GX run with the same
command:

.. code-block:: bash

   gkx plot tools_out/cyclone_release.out.nc
   gkx plot gx_run.out.nc --out gx_run_panel.png

``gkx plot`` recognizes GX output as well as GKX's own and draws whatever the
file carries -- ``Phi^2(t)``, the fluxes, and the ``ky`` spectrum when present
-- with a title that names GX, so a panel lifted into a slide cannot be
mistaken for GKX data. On GKX's own nonlinear bundle it rebuilds the whole
figure set listed above.

From Python, ``gkx.artifacts.plotting.plot_saved_output(path, out=None)`` draws
the same overview figure; ``examples/12_restart_and_analysis/run.py`` shows a
saved run being reloaded and analysed.
