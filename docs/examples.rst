Examples
========

The ``examples`` directory is a numbered gallery, one directory per workflow;
``examples/README.md`` lists each group with its purpose and runtime. Each
group has a ``run.py`` and, where deck-driven, a tutorial ``case.toml`` plus the
literature-resolution ``case_full.toml``. Validation decks live in
``benchmarks/cases/``.

Config-backed runtime cases
---------------------------

These scripts are the closest match to the production benchmark workflows.
They load the checked-in runtime TOMLs; the constants at the top of each
``run.py`` are its only settings.

Tokamak cases
^^^^^^^^^^^^^

.. code-block:: bash

   python examples/01_linear_tokamak/run.py
   python examples/03_nonlinear_tokamak/run.py
   gkx benchmarks/cases/etg_linear_scan.toml
   gkx benchmarks/cases/kaw_linear.toml
   python examples/06_electromagnetic/run.py
   python examples/14_zonal_flows/run.py
   gkx benchmarks/cases/kbm_nonlinear.toml
   gkx benchmarks/cases/cyclone_nonlinear_miller.toml

VMEC-backed tokamak and stellarator cases
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. code-block:: bash

   pip install vmex
   cd examples/vmec
   ./generate_wouts.sh
   cd ../..

   gkx run --config benchmarks/cases/circular_vmec_linear.toml
   gkx run --config benchmarks/cases/circular_vmec_nonlinear.toml

   gkx run --config examples/02_linear_stellarator/case_full.toml
   gkx run --config benchmarks/cases/w7x_linear_quasilinear_vmec.toml
   gkx benchmarks/cases/w7x_nonlinear_vmec_geometry.toml
   python examples/04_nonlinear_stellarator/run.py

The linear stellarator decks (example 02) take a fixed ``rk4`` step; the
nonlinear ones (example 04) name no stepper and take the adaptive default.

The bundled VMEC decks are self-contained examples. Exact HSX or W7-X
validation should use the same TOMLs with ``--vmec-file`` pointing to the
machine-specific benchmark WOUT. If you only need one local WOUT, run
``vmex input.NAME`` in ``examples/vmec`` instead of the full
``generate_wouts.sh`` helper.

The shipped nonlinear stellarator runtime TOMLs write artifact bundles
under ``tools_out/`` by default:

- ``tools_out/w7x_nonlinear_vmec_runtime.diagnostics.csv``
- ``tools_out/hsx_nonlinear_vmec_runtime.diagnostics.csv``
- ``tools_out/w7x_nonlinear_imported_runtime.diagnostics.csv``

The Python runtime wrappers use the same artifact-aware nonlinear path as the
executable, so long adaptive runs update that bundle as each
chunk completes.

Runtime TOML entry points
-------------------------

When you want the full config surface instead of the thin case wrappers, use
the executable or the generic example drivers directly. These runtime utilities are
best treated as solver-smoke and exploration entry points; the benchmark
examples remain the audited parity surface for ETG and the other validation
lanes:

.. code-block:: bash

   # CASE at the top of the script selects the deck
   python examples/12_restart_and_analysis/run.py
   gkx benchmarks/cases/etg_linear_scan.toml

   gkx run \
     --config examples/08_quasilinear/case_full.toml \
     --out tools_out/cyclone_quasilinear

   gkx run \
     --config benchmarks/cases/w7x_linear_imported_geometry.toml

   gkx examples/01_linear_tokamak/case_full.toml

``examples/06_electromagnetic/case_full.toml`` is the KBM comparison deck. Its
Krylov path raises unless the eigenpair residual passes the certification gate;
the research path of ``examples/06_electromagnetic/run.py`` solves it and
compares the rates with GX (``src/gkx/data/kbm_reference.csv``).

For a bounded runtime-configured independent ``k_y`` scan that uses
``[parallel] strategy = "batch"`` without changing the single-``k_y`` solver
layout, run:

.. code-block:: bash

   python examples/11_parallel_scan/run.py

The companion
``examples/11_parallel_scan/case.toml`` selects two thread
workers through ``[parallel].num_devices``. The runtime still dispatches normal
single-``k_y`` solver calls and gathers results in input order; it does not opt
into the combined-``k_y`` solver path.

Scaling utilities
-----------------

For production parallelization of independent scans and UQ ensembles, prefer
the package helpers:

.. code-block:: python

   import jax.numpy as jnp
   from gkx.parallel import batch_map, independent_map, ky_scan_batches

   ky = jnp.asarray([0.1, 0.2, 0.3, 0.4])
   chunks = ky_scan_batches(ky, n_batches=2)
   values = batch_map(
       lambda x: {"gamma": x, "ql_weight": x**2},
       ky,
       batch_size=2,
   )

For file-backed calibration and uncertainty workflows that are independent but
not JAX-array ``vmap`` workloads, use ``independent_map``:

.. code-block:: python

   rows = independent_map(
       lambda case: {"case": case, "score": len(case)},
       ["cyclone", "hsx", "w7x"],
       workers=2,
   )

These helpers preserve serial ordering and fall back to a one-device ``vmap``
path on laptops. Multi-device runs should still be checked against the serial
result before publication speedups are claimed.

Autodiff validation reports also accept ``workers`` for thread-parallel
central finite-difference columns; acceptance is numerical identity with the
serial report.

Parallel verification
---------------------

Use ``tests/unit/parallel/`` to compare serial and parallel numerical paths.
See :doc:`parallelization` for supported layouts and identity tolerances.
Scaling requires separate warm-run timing on the intended physical devices.

Plotting outputs
----------------

To visualize nonlinear diagnostic histories from ``*.out.nc`` files:

.. code-block:: bash

   gkx plot <output_file>
   python examples/12_restart_and_analysis/run.py

Geometry examples
-----------------

VMEC and Miller geometry usage examples are documented in :doc:`geometry`.

Nonlinear restart and continuation
----------------------------------

The tracked nonlinear runtime path supports a NetCDF ``out/big/restart``
bundle together with continuation from the saved restart state.

One-shot nonlinear bundle write:

.. code-block:: bash

   gkx run \
     --config examples/03_nonlinear_tokamak/case_full.toml \
     --steps 200 \
     --out tools_out/cyclone_release.out.nc

For the short Cyclone comparison replay (``t_max = 5``, no collisions), use
``benchmarks/cases/cyclone_nonlinear_short.toml``.
That file pins the short-run dissipation contract explicitly
(``p_hyper = 2``, ``damp_ends_rate = 0``) instead of relying on the longer
production defaults.

Restart-aware TOML snippet:

.. code-block:: toml

   [time]
   nstep_restart = 100

   [output]
   path = "tools_out/cyclone_release.out.nc"
   restart_if_exists = true
   save_for_restart = true
   append_on_restart = true
   restart_with_perturb = false

With that configuration, rerunning the same nonlinear command resumes from
``tools_out/cyclone_release.restart.nc`` when it already exists and appends the
continued history to ``tools_out/cyclone_release.out.nc``. This is the
recommended user-facing workflow for long nonlinear turbulence jobs.

Nonlinear kinetic electrons
---------------------------

``examples/05_kinetic_electrons/run.py`` runs nonlinear turbulence with kinetic
ions and electrons (:math:`m_e/m_i = 2.7\times10^{-4}`, :math:`\beta=10^{-4}`)
in the Cyclone base case (``case.toml``) and in the Landreman-Paul precise QA
stellarator (``case_stellarator.toml``, a VMEC flux tube at :math:`s=0.64`).

.. code-block:: bash

   python examples/05_kinetic_electrons/run.py
   gkx examples/05_kinetic_electrons/case.toml

The decks name no stepper, so they run the adaptive ``imex-ark3`` default
(:doc:`inputs`): streaming and the field response are implicit and the step
follows the ion drift. The rest of this section applies to explicit steppers.

Choosing dt. Leave ``fixed_dt = false``: the CFL controller takes the
largest linear frequency on the grid. With kinetic electrons that is electron
parallel streaming, :math:`\sim v_{te}k_{z,\max}`, about
:math:`\sqrt{m_i/m_e}\approx 60` times the ion rate. For decks with a light
kinetic species the controller measures the largest eigenvalue of streaming
plus the field solve by a 30-step Arnoldi at startup (on a half-``ky`` linked
grid, where the operator vanishes outside the kept 2/3 modes, its vectors hold only
those, about 0.45 of the state; its 31 Krylov vectors stay on the device when they and eight working states fit in its free memory, otherwise in host
memory with one state on the device) and takes it when it
exceeds the GX-parity estimate :math:`v_t k_{z,\max}\max(2\sqrt{N_m},
\omega_H)`. The estimate misses an electromagnetic electron :math:`m=1` mode
of the linked box: 702 against 500 on the 16x16x16 tutorial grid at
:math:`\beta=10^{-4}` (1604 against 900 at :math:`10^{-5}`; 454 against 264
on the QA deck), which made the default cfl 0.9 overshoot RK3's
imaginary-axis interval (:math:`|\lambda|\Delta t=2.15>\sqrt3`; :math:`W_g`
grew :math:`10^8` by :math:`t=0.2`). The numbers are in
``diagnostics.cfl_scales``. Measured on the tutorial grid with the default
cfl 0.9:

.. list-table::
   :header-rows: 1

   * - setting
     - controller dt
     - outcome
   * - :math:`\beta=0` (electrostatic)
     - :math:`3.6\times10^{-4}`
     - stable; the :math:`\omega_H` mode at the smallest :math:`k_\perp` sets the step
   * - :math:`\beta=10^{-5}` with :math:`A_\parallel`
     - :math:`9.6\times10^{-4}`
     - stable to :math:`t=1`, nonlinear
   * - :math:`\beta=10^{-4}` with :math:`A_\parallel`
     - :math:`2.2\times10^{-3}`
     - stable to :math:`t=1`; six times fewer steps than electrostatic
   * - :math:`\beta=10^{-3}` with :math:`A_\parallel`
     - :math:`3.0\times10^{-3}`
     - stable to :math:`t=1`

A small finite :math:`\beta` with :math:`A_\parallel` is the usual way to
remove the electrostatic :math:`\omega_H` limit; at :math:`k_y\rho_i=0.3` the
dominant linear eigenvalue of the tutorial linear deck moves by
:math:`2\times10^{-4}` between :math:`\beta=10^{-6}` and :math:`10^{-4}`
(0.62478 and 0.62492).

Implicit linear step (opt-in). ``method = "imex-ars3"`` with
``fixed_dt = true`` removes the streaming limit. Only the stiff terms are
implicit -- parallel streaming with its dissipation (end damping,
hypercollisions, hyperdiffusion), the field response and the electron mirror
force; drifts, the ion mirror and drive stay explicit with the bracket. The
Landau collision operator stays in the RHS, unless it would bound ``dt``
(:math:`\rho(C)\,\mathrm{d}t > 2`, :math:`\nu_e \gtrsim 5` at ``dt`` 0.05): then it is
a local backward-Euler sub-step after each step (``collision_scheme =
"implicit"``, the default; ``"explicit"`` never uses it). These couple modes only
along one twist-shift chain, and per chain the operator is :math:`S+UQ`:
:math:`S` block-tridiagonal in Hermite with one :math:`N\times N` block per
row (:math:`N` = links :math:`\times N_z`; the off-diagonal blocks are the
chain's parallel-gradient matrix times a ladder scalar) and no species or
Laguerre coupling, and :math:`Q` the z-local field solve. GKX probes every
block from the run's own RHS assembly, factors :math:`I-\gamma\Delta t S` by
block Thomas, adds the fields by Woodbury (an equilibrated
:math:`2N\times2N` capacitance per chain) and certifies the factor by one
solve's residual. The step is Ascher-Ruuth-Spiteri ARS(3,4,3): four RHS
evaluations and three solves. Memory is about :math:`(N_m+6)\,n_sN_lN^2`
complex entries per chain against the dense :math:`(n_sN_lN_mN)^2`: 0.15 GB
at 32x32x16 and 1.5 GB at 64x64x24, both (Nl, Nm) = (4, 8), against 5.5 and
53 GB. Measured on an A4000, against RK3 at its CFL-bound fixed dt, heat
flux averaged over :math:`t=75`-150 with 10-unit block errors, both runs
sampled every 0.5:

.. list-table::
   :header-rows: 1

   * - deck
     - step
     - :math:`Q_i`
     - :math:`Q_e`
     - wall to t = 150
   * - Cyclone 64x64x24 (4,8)
     - RK3, dt 1.04e-3
     - 247 ± 22
     - 288 ± 20
     - 6883 s
   * -
     - imex-ars3, dt 0.035
     - 270 ± 14
     - 310 ± 13
     - 678 s (10.1x)
   * - Cyclone 32x32x16 (4,8)
     - RK3, dt 1.7e-3
     - 538 ± 18
     - 674 ± 18
     - 491 s
   * -
     - imex-ars3, dt 0.05
     - 533 ± 14
     - 672 ± 16
     - 113 s (4.4x)
   * - QA 16x16x32 (2,4)
     - RK3, dt 3e-3
     - 250 ± 17
     - 251 ± 16
     - 50 s
   * -
     - imex-ars3, dt 0.05
     - 229 ± 16
     - 230 ± 15
     - 65 s (0.8x)

The imex walls include building the factor (64 s, 31 s and 30 s). Per step,
an imex step costs 2.7 RK3 steps at 64x64x24 and 2.9 at 32x32x16, so the
stepping alone is 12.5x and 10x faster; on the small decks the build and
compilation dominate, and on the QA tutorial grid RK3 is faster outright.
Linear growth (dominant mode, nonlinear term off, fit over :math:`t=15`-20)
agrees with RK3 to :math:`1.4\times10^{-4}`, :math:`3.7\times10^{-4}` and
:math:`4.1\times10^{-4}`. dt is set by the explicit terms, mostly the
bracket: 0.05 went non-finite at :math:`t=15` at 64x64x24 (0.035 and 0.025
are stable) and 0.1 at :math:`t=1.9` at 32x32x16. Limits: fixed dt only (one
factor per dt); derivatives flow through the solve with respect to the state
but not through the factors with respect to parameters; production grids
need ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` (the factors are captured as
constants of the compiled scan, and with the default 75% preallocation the
64x64x24 executable fails to load). With the electron mirror implicit the
electron blocks couple Laguerre moments (:math:`N_l N` square, :math:`N_l`
times the memory); the linear step map is then stable to :math:`\Delta t\approx1`
(0.05 before), and the nonlinear bracket sets dt instead: 0.1 is stable at
32x32x16 and 0.07 at 64x64x16, (4, 8), where 0.2 and 0.1 went non-finite at
:math:`t=24` and 15.6.

Choosing t_max (units of :math:`a/v_{ti}`): the linear phase lasts about
:math:`10/\gamma`, 20-40 here; saturation follows by :math:`t\approx60`-100;
then average the flux over at least 100-200 more, or set
``run_to = "saturation"`` to stop once the mean has converged.

Resolution. The nonlinear tutorial decks use (Nl, Nm) = (2, 4) and 16x16 in the
plane; the linear Cyclone deck uses (16, 48), the smallest velocity grid within
2% of the reference and of the next larger Nm. Production runs use 64-96 points in x and y, Nz = 24-64, Nl = 4 and
Nm = 8-16 on a GPU; check the heat flux against the next Nm before quoting it.

``benchmarks/cases/cyclone_nonlinear_t400.toml`` (64x64x24, (Nl, Nm) = (4, 8))
is a speed benchmark, not a converged calculation. Its saturated heat flux is
Q = 7.3 at Nx = 64 and 5.2 at Nx = 192 (9.1 and 5.0 with the end damping pinned at 0.1;
two seeds, :ref:`common-deck`), and (4, 8) overestimates the linear
growth rate by 9 to 86% at ky = 0.3 to 0.5. Quote transport from a resolution
scan, not from this deck.

For linear growth rates use ``solver = "krylov"``: the eigen solve has no time
step, so the electron-streaming CFL does not apply.

Turbulence movies
-----------------

``docs/figures/turbulence_movies.py`` draws the three README movies. Each puts
runs on one flux tube side by side, one frame every 3 or 4 time units:

* tokamak: Cyclone ITG with Boltzmann electrons
  (``benchmarks/cases/cyclone_nonlinear_miller.toml``) and its ETG image, the
  same deck with the kinetic species' charge reversed and Boltzmann ions;
* stellarators: the deck of example 04 on the quasi-axisymmetric,
  quasi-helically symmetric and quasi-isodynamic equilibria of ``examples/vmec``;
* mirror: the periodic cell of ``examples/15_mirror/case_nonlinear.toml`` beside
  the open line of ``examples/18_open_mirror/sheath.toml``, a density pulse with
  absorbing and with sheath walls.

Each nonlinear run advances in legs of one time unit: after a leg two slices of
the potential are kept, the state is written as a restart file and the next leg
starts from it, as in example 12.

The runs behind the movies:

* Tokamak, 192x64x24 and ``(Nl, Nm) = (4, 8)``. The panels show the potential at
  the outboard midplane over a third of the binormal box; ETG lengths are in
  ``rho_e`` and times in ``a/v_te``. Boltzmann electrons follow the potential
  minus its flux-surface average and Boltzmann ions all of it, which is the only
  difference between the two runs. The ITG run shown gives ``Q_i = 6.89 +- 0.27``
  over ``t = 100-250``, against ``6.98 +- 0.02`` from eight seeds of the deck to
  ``t = 1000``. The ETG flux reaches about 140 in its own gyro-Bohm units by
  ``t = 250`` without saturating. The heat flux is drawn on a symmetric-log axis,
  linear below 1. ``turbulence_loop.webp`` shows the saturated ITG run alone.
  On a laptop CPU at 8 threads the ITG run took 52 minutes and the ETG run 62.
* Stellarators, ``a/L_T = 3``, ``a/L_n = 1``, ``s = 0.64``, 96x96x48,
  ``(4, 8)``, one poloidal turn. The non-zonal potential is drawn on each
  surface along the simulated line, at most one toroidal turn. Over
  ``t = 100-200`` the movie runs give ``Q_i = 7.77 +- 0.12`` (QA),
  ``7.04 +- 0.22`` (QH) and ``4.71 +- 0.17`` (QI), with time-mean
  standard errors. The short line gives illustrative fluxes.
* Mirror cell, 48x48x16, ``(4, 8)``, ion collisions at ``nu = 0.05``, the tube
  radius drawn four times larger. The movie run gives ``Q_i = 16.1 +- 1.4``
  over ``t = 200-400``, with the standard error of the time mean. Its mean
  rises from about 14.8 over ``t = 200-300`` to 17.3 over ``t = 300-400``.
  The resolution is illustrative.
* Open mirror line, mirror ratio 4, kinetic ions and electrons at
  ``m_i/m_e = 100``, ``(4, 32)``, ``k_perp = 0``, on a logarithmic clock.
  The profiles show particles per unit length, ``n/B``, divided by the peak
  at ``t = 0.008``. Kept fractions use the total at the same reference time.
  From the initial state to that time the ion and electron totals change by
  less than 0.01%, and their peaks fall by 0.45% and 9.1%, respectively.
  The ions keep 0.87 at ``t = 20`` against a trapped fraction of 0.86 (0.68 and
  0.92 at mirror ratio 2 and 8, against 0.70 and 0.93). With the sheath the
  electrons keep 0.95 at ``t = 1`` against 0.96 from the orbits, and 0.88 with
  absorbing walls. The truncated Hermite basis traps only approximately, so the
  electrons keep leaking: 0.84 with the sheath and 0.72 without at ``t = 20``.
  Nonlinear runs on the open line refuse Boltzmann species, which carry no
  sheath current; with kinetic electrons and sheath walls the mirror-cell ITG
  deck holds a heat flux of 1.1-2.5 gyro-Bohm units for about 90 time units
  before a box-scale flute grows (:ref:`open-boundary`), so it is not shown.

Five QH seeds give ``7.13 +- 0.37``, five QI seeds give ``5.00 +- 0.33``,
and three periodic mirror seeds give ``16.4 +- 3.7`` (mean and sample
standard deviation across seeds). The table gives time means and standard
errors based on the integrated autocorrelation time. The full and late
windows are ``t = 100-200`` and ``150-200`` for the stellarators, and
``t = 200-400`` and ``300-400`` for the periodic mirror.

.. list-table::
   :header-rows: 1

   * - Case
     - Seed
     - Full-window ``Q_i``
     - Late-window ``Q_i``
   * - QH
     - 1
     - 6.98 +- 0.20
     - 6.93 +- 0.31
   * - QH
     - 2
     - 6.94 +- 0.17
     - 6.64 +- 0.09
   * - QH
     - 3
     - 6.89 +- 0.18
     - 6.59 +- 0.13
   * - QH
     - 4
     - 7.78 +- 0.14
     - 7.58 +- 0.20
   * - QH
     - 5
     - 7.07 +- 0.13
     - 7.02 +- 0.14
   * - QI
     - 1
     - 4.88 +- 0.07
     - 4.83 +- 0.05
   * - QI
     - 2
     - 4.78 +- 0.26
     - 4.43 +- 0.10
   * - QI
     - 3
     - 4.87 +- 0.16
     - 4.66 +- 0.03
   * - QI
     - 4
     - 5.59 +- 0.09
     - 5.51 +- 0.12
   * - QI
     - 5
     - 4.87 +- 0.08
     - 4.79 +- 0.06
   * - Periodic mirror
     - 1
     - 16.54 +- 1.70
     - 18.40 +- 1.64
   * - Periodic mirror
     - 2
     - 12.60 +- 2.60
     - 9.81 +- 2.04
   * - Periodic mirror
     - 3
     - 20.03 +- 2.87
     - 17.73 +- 1.93

Geometry generation workflows
-----------------------------

The runtime geometry path generates imported geometry files from VMEC or
Miller inputs. VMEC uses the ``booz_xform_jax`` bridge installed with GKX;
Miller uses the in-package backend:

.. code-block:: bash

   cd examples/vmec
   vmex input.NuhrenbergZille_1988_QHS
   cd ../..
   gkx geometry vmec \
     --config examples/04_nonlinear_stellarator/case_full.toml

   gkx geometry miller \
     --config benchmarks/cases/cyclone_nonlinear_miller.toml

Benchmark and derivative workflows
----------------------------------

Run the input decks in ``benchmarks/cases/`` with the runtime CLI. Use the
checked-in autodiff examples for parameter sensitivities:

.. code-block:: bash

   python examples/09_autodiff/run.py
   python examples/08_quasilinear/run.py   # implicit eigenpair derivatives, second half

Differentiable optimization examples
------------------------------------

The optimization example uses the summed linear ITG growth rate of a VMEX QA
equilibrium as an objective at fixed aspect ratio and mean iota, with exact
forward-mode derivatives through VMEX and GKX:

.. code-block:: bash

   python examples/10_vmex_optimization/run.py

It prints a finite-difference check of one Jacobian column and the objective
before and after, in under a minute on a laptop CPU. A growth rate is a linear
proxy, not transport; see :doc:`stellarator_optimization`.

``examples/09_autodiff/run.py`` writes a summary JSON, sweeps included, beside the
figure. One observed mode does not identify both gradients; two modes do,
which is why the gallery uses the two-mode construction.


.. figure:: _static/autodiff_inverse_twomode.png
   :width: 90%
   :align: center

   Two-mode inverse validation. The goal is to recover the planted gradients
   from two independent mode observables and verify that the autodiff Jacobian
   stays consistent with finite differences. The shipped result reaches the
   target to numerical precision and is the reviewer-facing parameter-recovery
   validation.

Secondary slab workflow
-----------------------

.. code-block:: bash

   gkx run --config benchmarks/cases/secondary_slab.toml

The deck is the linear seed of the secondary-instability benchmark.

Published nonlinear benchmarks
------------------------------

.. code-block:: bash

   gkx benchmarks/cases/etg_nonlinear.toml
   cd examples/vmec && vmex input.W7X_high_mirror && cd ../..
   gkx benchmarks/cases/w7x_test5_nonlinear.toml

The ETG benchmark of [Nevins06]_ (Boltzmann ions, ``s_hat = 0.1``, electron
units, ``t = 3000 L_T/v_te``; about 2.5 min on one A100) and test 5 of
[GonzalezJerez22]_ (W7-X bean tube, Boltzmann electrons, ``t_paper = 1900``; about
17 min). :doc:`validation` gives the measured heat fluxes and their convergence.
