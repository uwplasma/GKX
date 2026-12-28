Tutorial
========

Fifteen steps, from a first run to a magnetic mirror. Step *N* is
the directory ``examples/NN_*``. Each has one ``run.py`` with the same layout: a docstring, editable
constants, a fast path (the deck run with no tuning: ``ky``, ``kx``, ``Nl``, ``Nm`` and ``solver`` come from the deck's ``[run]`` block), a research path where one
exists (convergence, eigensolver, autodiff and stepper checks) and the outputs
(``summary.json`` and one figure under ``./outputs/NN_*``). Deck-driven steps also have a tutorial
``case.toml`` (seconds to a minute on a laptop CPU) and, where it applies, a
literature-resolution ``case_full.toml``. Tutorial decks are coarse: the
numbers show the workflow, not converged physics.

What GKX solves
---------------

GKX advances the gyrokinetic distribution of each species in a flux tube, a
thin tube along one field line. Schematically, with :math:`h_s` the
non-adiabatic part:

.. math::

   \frac{\partial g_s}{\partial t}
   + v_\parallel\,\hat{\mathbf b}\cdot\nabla h_s
   + i\omega_{ds} h_s
   + \{\langle\chi\rangle, h_s\}
   = i\omega_{*s}^T\langle\chi\rangle F_{Ms} + C[h_s].

The terms are parallel streaming, the curvature and :math:`\nabla B` drift
:math:`\omega_d`, the :math:`E\times B` bracket, the gradient drive
:math:`\omega_*^T\propto k_y\rho\,[a/L_n + a/L_T(v^2/v_t^2-3/2)]`, and
collisions. The potentials :math:`\chi` follow from quasineutrality and, when
electromagnetic, Ampère's law (:doc:`theory`, :doc:`operators`).

Velocity space is a Laguerre (:math:`\mu`, index :math:`\ell<N_l`) and Hermite
(:math:`v_\parallel`, index :math:`m<N_m`) expansion, so ``Nl`` and ``Nm`` set
the velocity resolution. ``Nx``, ``Ny`` count Fourier modes across the tube and
``Nz`` points along it.

Units (:doc:`normalization`): lengths in :math:`a`, perpendicular scales in
:math:`\rho_i`, velocities in :math:`v_{ti}=\sqrt{T_i/m_i}`, time in
:math:`a/v_{ti}`. ``tprim`` and ``fprim`` are :math:`a/L_T` and
:math:`a/L_n`. Heat flux is in gyro-Bohm units.

1. First run
------------

.. code-block:: bash

   pip install gkx
   gkx examples/01_linear_tokamak/case.toml   # one k_y
   python examples/01_linear_tokamak/run.py   # k_y scan and eigenfunction

The Cyclone base case: ion temperature gradient (ITG) drive,
:math:`a/L_T = 2.49`, :math:`a/L_n = 0.8`, kinetic ions and Boltzmann
electrons, :math:`\delta n_e/n_e=\tau_e(\phi-\langle\phi\rangle)`. A linear
mode grows as :math:`\phi\propto e^{(\gamma-i\omega)t}`; GKX fits
:math:`\gamma` and :math:`\omega` over a window and warns when the fit is not
settled (extend ``t_max``).

The plot shows :math:`\gamma(k_y)`, which peaks near
:math:`k_y\rho_i\approx0.3`, :math:`\omega(k_y)` (positive for ITG in GKX's
sign convention, :doc:`conventions`) and the eigenfunction, a ballooning mode
centred on the outboard midplane where curvature is unfavourable.

``case_miller.toml`` is the same deck in Miller geometry (``[geometry] model =
"miller"``, :doc:`geometry`). The research path of the script solves the peak mode
there, circular and with the elongation and triangularity in ``SHAPES``. The exact
Miller metric and drifts do not reproduce the s-alpha rates (:math:`\gamma=0.127` against
0.093 at :math:`k_y\rho_i=0.3`, :math:`(N_l,N_m)=(16,48)`).

The same decks run from the shell; ``examples/README.md`` lists the ``gkx run``,
``gkx scan`` and ``gkx validate`` forms and their overrides.

2. Stellarator geometry
-----------------------

.. code-block:: bash

   python examples/02_linear_stellarator/run.py
   gkx estimate wout_circular_tokamak.nc      # print the chosen grid
   gkx wout_circular_tokamak.nc               # run to saturation
   gkx plot wout_circular_tokamak/gkx.out.nc  # replot the saved bundle

The same ITG physics in an HSX-like quasi-helically symmetric equilibrium. The
flux tube is cut from a VMEC ``wout``, and :math:`B`, :math:`|\nabla\alpha|^2`
and :math:`\omega_d` now vary along the line. The plot shows the rates against
:math:`k_y` and :math:`|\phi|` along the field line.

The script solves the ``wout`` once with ``vmex`` if it is missing (minutes on
a CPU; ``pip install vmex``) and stops with a message if ``vmex`` is absent.
``examples/vmec/generate_wouts.sh`` builds all bundled ones. ``gkx wout_*.nc``
builds a nonlinear deck for any equilibrium and writes the resolved deck so the
run can be repeated with ``gkx <deck>.toml``.

The script then runs one Landreman-Paul QA equilibrium from a VMEC ``wout``, a
DESC output (``case_desc.toml``) and a GVEC state (``case_gvec.toml``) and prints
the three growth rates; they agree to 0.6% (:doc:`geometry`). GKX reads the
DESC and GVEC files itself.

3. Nonlinear turbulence, tokamak
--------------------------------

.. code-block:: bash

   python examples/03_nonlinear_tokamak/run.py

The :math:`\{\langle\chi\rangle,h\}` bracket couples all modes: linear
instabilities grow, drive zonal flows and saturate into turbulence. The figure
shows field amplitude and energies (growth, then a plateau) and the heat flux
:math:`Q_i/Q_{GB}`. A transport number is the time average over the saturated
part; the tutorial horizon stops before saturation.

The research path runs the same box with ``[time] run_to = "saturation"``: the run
stops when the heat-flux window passes the saturation test and reports the verdict
(``saturated``, ``growing``, ``drifting``, ``intermittent`` and others) with the
window mean and its batch-means standard error. Quote the mean only for a
``saturated`` verdict (:doc:`numerics`).

4. Nonlinear turbulence, stellarator
------------------------------------

.. code-block:: bash

   python examples/04_nonlinear_stellarator/run.py

Step 3 in the flux tube of step 2. Compare fluxes between geometries only at
production resolution (``case_full.toml``).

5. Kinetic electrons
--------------------

.. code-block:: bash

   python examples/05_kinetic_electrons/run.py

Electrons become a second kinetic species (:math:`m_e/m_i=2.7\times10^{-4}`,
:math:`\beta=10^{-4}` with :math:`A_\parallel`). Trapped-electron physics
enters and both species carry heat flux. Electrons stream
:math:`\sqrt{m_i/m_e}\approx60` times faster than ions, so an explicit step is
set by electron streaming. The decks name no stepper and run the adaptive
``imex-ark3`` default, which treats streaming implicitly so the step follows the
ion drift. The script plots :math:`Q_i`, :math:`Q_e` and :math:`\Delta t(t)`;
its research path pins explicit ``rk4-pi`` and fixed-step ``imex-ars3`` to
compare the steps. The deck gives each species its own velocity
resolution: ions (4, 8), because they stream slowly and their Larmor radius
needs Laguerre moments, not Hermite; electrons (4, 48), because their fast
streaming and trapped orbits need the Hermite moments. The script prints the
moments per grid point against uniform counts and runs the tokamak with both;
the heat fluxes agree. :doc:`guidance` says when to use which, and how
to check the end-damping rate.

6. Electromagnetic
------------------

.. code-block:: bash

   python examples/06_electromagnetic/run.py

At :math:`\beta=0.015` the parallel vector potential, from Ampère's law
:math:`k_\perp^2A_\parallel\propto\beta\,j_\parallel`, bends field lines and
modifies the ITG. The tutorial deck uses adiabatic electrons and settles in a
few seconds. The kinetic ballooning mode (KBM) needs kinetic electrons and
:math:`(N_l,N_m)=(16,48)`: ``case_full.toml`` (GX's KBM input: circular Miller,
Nz 96; a GPU run) is the deck for
any KBM number, and :doc:`guidance` lists what to check.

7. Collisions
-------------

.. code-block:: bash

   python examples/07_collisions/run.py

Solves the step 1 ITG with each collision operator at collisionality ``NU``
(:math:`\nu a/v_{ti}`). The default is the linearized Landau operator;
Lenard-Bernstein/Dougherty, two Sugama models and the finite-:math:`k_\perp`
Coulomb operator are the alternatives. The bars compare growth rates. Equations
and verification: :doc:`operators`.

8. Quasilinear transport
------------------------

.. code-block:: bash

   python examples/08_quasilinear/run.py

A linear scan gives the flux per unit amplitude :math:`Q/|\phi|^2` at each
:math:`k_y`. A mixing-length rule :math:`|\phi|^2\sim\gamma/\langle k_\perp^2\rangle`
turns it into a saturated estimate. The rule is uncalibrated: it ranks spectra
and designs, and does not predict absolute flux. The deck is a toy model on one
periodic turn, not resolved at :math:`k_y\rho_i` = 0.3 and 0.4; step 1 has the
linked line. The research half of the script
differentiates these observables through the eigenpair and checks them against
finite differences (:doc:`quasilinear`).

9. Automatic differentiation
----------------------------

.. code-block:: bash

   python examples/09_autodiff/run.py

The solve is a JAX program, so :math:`\partial(\gamma,\omega)/\partial(a/L_T,a/L_n)`
is exact. The script plants gradients, observes two modes, and recovers the
gradients by Gauss-Newton from a wrong guess. The plots show the loss, the
parameter path, and autodiff against finite-difference Jacobians
(:doc:`differentiable_eigensolver`, :doc:`nonlinear_autodiff`).

10. Stellarator optimization with VMEX
--------------------------------------

.. code-block:: bash

   pip install vmex
   python examples/10_vmex_optimization/run.py

Shows the derivative path from the boundary of a QA equilibrium to a summed
linear ITG growth rate: checks one Jacobian column against finite differences,
then lets an optimizer use it at fixed aspect ratio and mean iota. The shape it
finds isn't quasi-axisymmetric and its growth rate is not reliable. Under a minute on a laptop CPU;
see :doc:`stellarator_optimization`.

11. Parallel scans
------------------

.. code-block:: bash

   python examples/11_parallel_scan/run.py

Independent :math:`k_y` points run in parallel workers
(``[parallel] strategy = "batch"``) and are gathered in input order, so the
result equals the serial scan; the script checks this (:doc:`parallelization`).
The deck is coarse to keep the scan short: its growth rates are 55 to 115% above
those at :math:`(N_l,N_m)=(12,32)`, a grid that is not settled either.

12. Restart and analysis
------------------------

.. code-block:: bash

   python examples/12_restart_and_analysis/run.py

A long nonlinear run is split into legs: the first writes its state and the
second starts from it (``[init] init_file``). The plot overlays the joined run
on an uninterrupted one and marks the averaging window. The saturation test
classifies the joined trace: the tutorial trace is still growing, so the script
prints the plain mean with no error bar instead of a naive standard error.
:doc:`outputs` lists every stored variable.

13. Advanced: choose the time stepper
-------------------------------------

.. code-block:: bash

   python examples/13_advanced_time_stepping/run.py

The tutorial decks name no stepper. This script runs the Cyclone tutorial with the
default and with pinned steppers (``rk4-pi``, ``lawson-rk4-pi``, an explicit
``cfl_fac``, a fixed-step ``rk2``) and prints the steps and wall time of each.
:doc:`guidance` explains when to pin one. The script ends with ``gkx.prepare``,
which compiles a nonlinear run once so that repeated ``solve`` calls skip the
compilation.

14. Zonal flows
---------------

.. code-block:: bash

   python examples/14_zonal_flows/run.py

The Rosenbluth-Hinton protocol: a density perturbation at :math:`k_y=0`,
:math:`k_x\rho_i=0.05` in a :math:`q=1.4`, :math:`\epsilon=0.1` tokamak with
adiabatic electrons. The flux-surface average :math:`\langle\phi\rangle(t)/\langle\phi\rangle(0)`
oscillates at the geodesic acoustic mode (:math:`\omega_{\rm GAM}\approx1.007\,v_{ti}/a`)
and settles to the residual :math:`1/(1+1.6\,q^2/\sqrt\epsilon)=0.0916`; the script prints
the GAM-averaged residual next to it (0.096 at :math:`(N_l,N_m)=(6,16)`, which falls
towards the formula as velocity space is resolved). The research path adds collisions:
every operator relaxes the residual to about 0.006 at :math:`\nu a/v_{ti}=0.05`
(:doc:`validation`).

15. Mirror
----------

.. code-block:: bash

   gkx examples/15_mirror/case.toml
   python examples/15_mirror/run.py
   gkx examples/15_mirror/case_nonlinear.toml

A paraxial mirror cell with mirror ratio 4 (:ref:`mirror-geometry`) and an ion
temperature gradient. The growth rate is close to the local interchange estimate
:math:`k_y\sqrt{2(a/L_T)\langle c_v\rangle}`: 0.058 against 0.056 at
:math:`k_y\rho_i=0.1`, and -2.6% to +4.7% from it for 0.05 to 0.2 at the deck's
:math:`(N_l,N_m)=(6,16)` (-1.8% to +5.9% at (12, 32)). With a uniform field or the
gradient reversed it is at most 0.006. The uniform-field run can warn that its
eigenvalue may not be the least damped one, because its growth rate is zero. The mode peaks at the midplane, where the curvature
is unfavourable; the script draws it growing in the :math:`(z, y)` plane as
``mirror.webp``. ``gkx examples/15_mirror/case_nonlinear.toml`` runs the same cell
nonlinearly, with ion collisions at :math:`\nu a/v_{ti}=0.05` damping the zonal
flow, to :math:`t=400` (about 7 minutes). The heat flux saturates at
:math:`Q_i\approx16` over :math:`t=200`-400, independent of the radial box and the
time step, but about half that at :math:`(N_l,N_m)=(6,12)`: an illustrative
resolution, not a converged one.

16. Stellarator-mirror hybrid
-----------------------------

.. code-block:: bash

   pip install vmex
   python examples/16_mirror_hybrid/run.py
   gkx examples/16_mirror_hybrid/case.toml

VMEX solves a zero-current racetrack with two straight mirror legs, and
``gkx.geometry.from_vmex_mirror`` takes one closed field line from it. The
script writes the line with ``gkx.geometry.write_geometry_netcdf`` to the
``geometry_file`` the deck names, so the CLI then runs the same line. The ITG
growth rate at :math:`a/L_T=6` is 0.11-0.22 :math:`v_{ti}/a` for
:math:`k_y\rho_i` = 0.26-1.05 at :math:`(N_l,N_m)=(8,16)`, within 0.1% of
:math:`(16,24)`; the drive-free floor of the same operator is below
:math:`-10^{-5}` (:ref:`mirror-geometry` and the closed VMEX mirror section of
:doc:`geometry`).

17. Open field line
-------------------

.. code-block:: bash

   python examples/17_open_field_line/run.py

``grid.boundary = "open"`` (:ref:`open-boundary`): an ion density perturbation
uniform along a shear-free line between two absorbing walls. At
:math:`T_i/T_e=100` the ions stream out freely and :math:`N(t)/N_0` follows
:math:`\mathrm{erf}(s)-(1-e^{-s^2})/(s\sqrt\pi)`, :math:`s=L/(\sqrt2\,v_{ti}t)`,
as the :math:`N_m`-point Gauss-Hermite rule (to 2e-3 at :math:`N_z=64`; the rule
is 1.3e-2 from the formula at :math:`N_m=32`). At :math:`T_i/T_e=1` the
Boltzmann-electron potential pushes the ions out faster. The steps in
:math:`n(z)` are the :math:`N_m` discrete parallel velocities. ``sheath.toml``
adds kinetic electrons with a temperature gradient, electron collisions
(:math:`\nu_e=3\,v_{ti}/a`) and ``grid.open_wall = "sheath"``: the conducting-wall
mode grows at about 2.8 :math:`v_{ti}/a` with the sheath and decays between
absorbing walls (rightmost eigenvalue :math:`-0.11`; the script's fit of that run
is not settled). Without electron collisions its rate did not converge over
:math:`N_m=16`-96 (:ref:`open-boundary`).

18. Open mirror
---------------

.. code-block:: bash

   python examples/18_open_mirror/run.py

A paraxial mirror cell (``geometry.model = "mirror"``) on an open line whose
walls sit beyond the throats, a density pulse at the midplane, :math:`k_\perp=0`.
Without collisions the line keeps the trapped fraction of the launch,
:math:`\sqrt{1-B(z)/B_{max}}` averaged over the pulse (0.704, 0.862, 0.932 at
:math:`R = 2, 4, 8`; the run keeps 0.681, 0.868, 0.917 at :math:`t = 20`), and
collisions empty it at a rate that grows with :math:`\nu`. ``sheath.toml`` adds
kinetic electrons and the sheath: it also keeps the electrons it reflects, 0.947
against 0.963 from the orbits, where absorbing walls keep the trapped 0.878.
