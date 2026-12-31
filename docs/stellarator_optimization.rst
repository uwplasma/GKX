Stellarator optimization
========================

GKX composes with VMEX without intermediate geometry files:

.. math::

   x_{boundary}\rightarrow u_{VMEC}(x)\rightarrow
   \mathcal G(u)\rightarrow \gamma_{GKX}(\mathcal G).

VMEX differentiates its converged three-dimensional equilibrium
[HirshmanWhitson83]_ implicitly; GKX differentiates the dominant eigenvalue of
its linear operator implicitly (one dense ``eig`` and one bordered LU), in
forward and reverse mode. The chain rule is handled by JAX.

Linear growth-rate example
--------------------------

:download:`examples/10_vmex_optimization/run.py <../examples/10_vmex_optimization/run.py>`
starts from the low-resolution QA equilibrium of [LandremanPaul22]_ and
minimizes

.. math::

   \tfrac12\|\mathbf r\|^2,\qquad
   \mathbf r=\left(\frac{\sum_k\gamma_k}{\Gamma_0},\;
      \sqrt{w}\,\frac{A-A_0}{A_0},\;
      \sqrt{w}\,\frac{\bar\iota-\bar\iota_0}{\bar\iota_0}\right),

where :math:`\gamma_k` is the dominant ITG growth rate at two binormal
wavenumbers on the :math:`s=0.5`, :math:`\alpha=0` flux tube
(:math:`a/L_T=3`, :math:`a/L_n=1`, vacuum equilibrium), :math:`\Gamma_0` the
seed's sum, and :math:`w=100`. The eight boundary coefficients with
:math:`|m|,|n|\le1` vary; VMEX assembles the exact Jacobian in forward mode
and SciPy's ``least_squares`` takes the steps.

.. code-block:: bash

   pip install vmex
   python examples/10_vmex_optimization/run.py

On a laptop CPU (Apple M3 Max) it runs in about 40 s with the JAX compilation cache off: the
autodiff Jacobian column of ``RBC(1,0)`` matches central differences to
:math:`3\times10^{-8}`, and the aspect ratio stays at 6.0 and mean iota at 0.42.
The optimized shape isn't quasi-axisymmetric, because no term asks for it: at
:math:`s=0.5` the largest :math:`|B|` is 1.2 times the smallest in the seed and
9 times after the run (VMEX 0.18.2). The growth rate of that shape is not
reliable.
The equilibrium has ``MPOL = NTOR = 4`` and 11 radial surfaces; the gyrokinetic
model has 2 Laguerre, 4 Hermite and 16 parallel points. At these resolutions the
numbers are a demonstration of the derivative path, not a converged growth rate, and a linear growth rate is not
transport: see [Kim24]_ for a nonlinear-transport objective and the VMEX
examples below for larger runs.

``VMEXTransportObjectiveConfig`` and the solver objectives of
``gkx.objectives`` default to ``n_laguerre = 2``, ``n_hermite = 3`` and one
poloidal turn (``npol = 1``), with ``kind="nonlinear_window_heat_flux"``
evaluating an algebraic linear-to-nonlinear proxy from the linear solver table
rather than a nonlinear trajectory window (:doc:`nonlinear_autodiff`). That is a
screening resolution: check an optimised boundary at ``(4, 10)`` and
``npol >= 3`` on sheared surfaces (:doc:`quasilinear`, "Tube length and
velocity resolution of the VMEX objective").

Independent transport validation
--------------------------------

The differentiated window selects a local boundary direction. Evaluate the
initial and candidate boundaries with matched equilibrium tolerances, flux
tubes, species, grids and timestep policies. Use independent saturated runs
and paired seeds for transport acceptance. Save energy and resolved
field/flux spectra as well as heat-flux traces so stationarity and spectral
convergence can be tested.

Uncertainty estimator
---------------------

For design :math:`d\in\{b,c\}`, seed :math:`i`, and :math:`n` samples,

.. math::

   \bar Q_{d,i}=\frac1n\sum_jQ_{d,i,j},\qquad
   \rho_{d,i}(k)=\frac{\operatorname{cov}(Q_j,Q_{j+k})}
                       {\operatorname{var}(Q_j)}.

GKX integrates :math:`\rho` with the trapezoid rule up to its first negative
lag [Sokal97]_. This positive-window estimator gives

.. math::

   \tau_{d,i}=\int_0^{t_{K_0}}\rho_{d,i}(t)\,dt,\qquad
   n_{eff,d,i}=\min\!\left(n,\frac{n\Delta t_s}{2\tau_{d,i}}\right),\qquad
   \sigma_{d,i}=\frac{s_{d,i}}{\sqrt{n_{eff,d,i}}}.

Matched seeds remove much of the initial-condition variance:

.. math::

   r_i=100\left(1-\frac{\bar Q_{c,i}}{\bar Q_{b,i}}\right),\qquad
   \bar r=\frac1M\sum_i r_i.

Two errors are evaluated. The first is the scatter of the :math:`M`
independent seed-pair reductions. The second propagates the two correlated
trace means:

.. math::

   \sigma_{pair}=\frac{s_r}{\sqrt M},\qquad
   \sigma_{IAT}=\frac1M\left[\sum_i100^2\left\{
      \left(\frac{\bar Q_{c,i}\sigma_{b,i}}{\bar Q_{b,i}^2}\right)^2
      +\left(\frac{\sigma_{c,i}}{\bar Q_{b,i}}\right)^2
      \right\}\right]^{1/2}.

The reported interval is conservative,

.. math::

   \sigma=\max(\sigma_{pair},\sigma_{IAT}),\qquad
   \mathrm{CI}_{95}=\bar r\pm t_{0.975,M-1}\sigma.

Stationarity is checked on every trace with the half-window shift and linear
trend,

.. math::

   H=100\frac{\bar Q_2-\bar Q_1}{\bar Q},\qquad
   S=100\frac{\hat\beta(t_{max}-t_{min})}{\bar Q},

where :math:`\hat\beta` is the least-squares slope. The final-drift test is
:math:`|S|\leq20\%`, following [Oberparleiter16]_. The gate is conjunctive over
traces; signed drifts may not cancel across seeds. Heat flux is in gyro-Bohm
units.

Check every trace independently before reporting an ensemble interval.
Opposing signed drifts cannot cancel a stationarity failure. Repeat the
comparison at finer perpendicular, parallel and velocity-space resolutions
and smaller timesteps. A conditional confidence interval at one resolution
does not establish converged transport reduction.

VMEX turbulence examples
------------------------

VMEX ships three QA boundary optimizations that call GKX, in
``examples/optimization/`` of the VMEX repository (``pip install
'vmex[turbulence]'``). Each adds one GKX objective to VMEX's
``QA_optimization.py`` on flux tubes chosen by ``s`` and ``alpha``.

- ``QA_optimization_turbulence_linear.py``: growth rate of the dominant linear
  ITG eigenmode, with VMEX's implicit Jacobian through ``jnp.linalg.eigvals``.
  At ``s = 0.5`` the growth rate went 0.196 to 0.097 (:math:`v_{ti}/a`), the
  aspect ratio 11.5 to 6.4, and the quasisymmetry error rose 0.039 to 0.20.
  28 min, 6.5 GB peak.
- ``QA_optimization_turbulence_quasilinear.py``: mixing-length heat flux
  :math:`\gamma W_Q/\langle k_\perp^2\rangle`, which needs eigenvector
  derivatives. The flux went 2.57 to 0.94, aspect ratio 11.5 to 7.7,
  quasisymmetry error unchanged at 0.04; mean :math:`|\iota|` fell to 0.12,
  below the 0.42 floor these weights do not enforce. 29 min, 6.9 GB peak.
- ``QA_optimization_turbulence_nonlinear.py``: gated saturated heat flux over
  a finite window, differentiated with the checkpointed discrete adjoint from a
  fixed saturated start and passed to L-BFGS-B as one scalar. The flux went
  53.0 +- 2.6 to 36.3 +- 1.8 after stage 1 and 42.6 +- 2.1 after stage 2, which
  traded flux for quasisymmetry (error 2.29 to 0.75); aspect ratio 11.5 to 6.0.
  70 min, 5.5 GB peak.

These numbers were computed with magnetic drifts twice too large (VMEX up to
0.18.2) and are out of date. Each is a single run with default settings on a
shared 36-core CPU host
(12 cores, JAX 0.10.2, GKX 2.4.0, other jobs running). The nonlinear result is
one tube and one seed with no held-out check: it shows the pipeline works, not
a certified transport reduction.

Running and assessing the workflow
----------------------------------

Write generated equilibria, restart states and diagnostics to a separate output
directory. Record the input configuration and source revision with the result;
restart states and analysis windows must use the same operator conventions.

The derivative mathematics and limitations are in :doc:`nonlinear_autodiff`.
Reduced linear and quasilinear objectives provide screening diagnostics;
validate proposed improvements with independent saturated nonlinear runs.
