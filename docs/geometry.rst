Geometry
========

Inputs and what each one needs
------------------------------

``pip install gkx`` reads every input below except the last row, which needs
``vmex``.

.. list-table::
   :header-rows: 1
   :widths: 45 30 25

   * - Input
     - Selected by
     - Install
   * - s-alpha (default), Miller, slab, mirror cell
     - ``geometry.model``
     - ``pip install gkx``
   * - VMEC or VMEX wout (``.nc``)
     - ``geometry.equilibrium_file``
     - ``pip install gkx``
   * - GX-style geometry file (``*.eik.nc``)
     - ``model = "eik"``, ``geometry_file``
     - ``pip install gkx``
   * - DESC equilibrium (``.h5``), or a DESC ``Equilibrium`` in memory
     - ``geometry.equilibrium_file``; ``gkx.geometry.desc_to_wout(eq, path)``
     - ``pip install gkx``
   * - GVEC state (``*_State_*.dat``), its run directory, or a ``gvec.State``
     - ``geometry.equilibrium_file`` (a directory with ``model = "gvec"``);
       ``gvec_to_wout(state, path)``
     - ``pip install gkx``
   * - VMEX state in memory (differentiable), VMEX stellarator-mirror line
     - ``gkx.geometry.from_vmex``, ``from_vmex_mirror``
     - ``pip install vmex``

Without ``vmex``, an in-memory VMEX state stops with an ``ImportError`` that names
the command to run. GKX reads DESC and GVEC files itself: ``gvec`` 1.5.1 has no
wheels on PyPI and builds from Fortran source, which needs a Fortran compiler,
CMake and the netCDF library.

S-alpha flux-tube model
-----------------------

The analytic s-alpha model (``geometry.model = "s-alpha"``, the default) is
the geometry of the Cyclone base case benchmarks. With the shear function
:math:`\sigma(\theta) = \hat{s}\,\theta - \alpha \sin\theta`, the field-aligned
radial wave number is

.. math::

   k_x(\theta) = k_{x0} - \sigma(\theta)\, k_y,

and the metric coefficients are

.. math::

   g_{ds2} = 1 + \sigma^2,\quad
   g_{ds21} = -\hat{s}\,\sigma,\quad
   g_{ds22} = \hat{s}^2 .

The solver writes the perpendicular wave number with the radial wave number
divided by the shear, :math:`\hat{k}_x = k_{x0}/\hat{s}`:

.. math::

   k_\perp^2(\theta) =
   \left[k_y \left(k_y g_{ds2} + 2 \hat{k}_x g_{ds21} \right)
   + \hat{k}_x^2 g_{ds22}\right] B^{-2}(\theta),
   \qquad
   B(\theta) = \frac{1}{1 + \epsilon \cos\theta},

so the factors of :math:`\hat{s}` cancel at finite shear. The :math:`B^{-2}`
factor is applied when ``kperp2_bmag = True`` (see :doc:`normalization`). At
exactly zero shear the solver uses :math:`\hat{k}_x = k_{x0}` and
:math:`g_{ds22} = 1`, so radial modes keep their finite-Larmor-radius
dependence. The same zero-shear contract applies to ``SlabGeometry``
(``gkx.geometry.analytic``).

The metric coefficients select the zero-shear branch with ``jnp.where`` on
``s_hat``, so they stay traceable: at finite shear, ``jax.grad`` and
``jax.jit(jax.grad(...))`` of the s-alpha and slab metric coefficients with
respect to ``s_hat`` agree with central finite differences
(``tests/unit/geometry/test_geometry.py``). Derivatives across the zero-shear
switch are not claimed.

The same holds through the solver: ``sample_flux_tube_geometry`` keeps traced
parameters traced, so ``jax.grad`` of ``solver_growth_rate_from_geometry``
reaches s-alpha ``q``, ``s_hat`` and ``epsilon``, slab ``s_hat`` and mirror
``mirror_ratio``, ``z0`` and ``rhoc``, also with the default
``params_linear=None`` (``kpar_scale`` follows the traced ``gradpar``).
Concrete parameters are still stored as Python floats. Slab ``z0`` is static
pytree metadata and Miller geometry is built on the host with NumPy, so
neither is differentiable. The gradients agree with central differences
(``tests/unit/objectives/test_autodiff_solver_objectives.py``).

Parameters
----------

The geometry is specified by:

- ``q``: safety factor
- ``s_hat``: magnetic shear
- ``epsilon``: inverse aspect ratio
- ``R0``: reference major radius
- ``B0``: reference magnetic field
- ``alpha``: pressure-gradient parameter in :math:`\sigma(\theta)`
- ``drift_scale``: drift normalization (``1.0`` is the tracked default; ``2.0`` selects the alternate doubled-drift convention)

Field-aligned grid parameters
-----------------------------

For direct comparison with published Cyclone base case benchmarks,
``GridConfig`` exposes field-aligned grid inputs:

- ``y0`` sets the minimum binormal wave number via :math:`k_y \rho = 1/y_0`.
  Internally this maps to ``Ly = 2\pi y0`` so that the FFT grid spacing matches.
- ``ntheta`` and ``nperiod`` (or ``zp``) control the parallel grid. For analytic
  geometry we set :math:`Z_p = 2\,nperiod-1` and choose ``Nz = ntheta * Zp``,
  which spans :math:`[-\pi Z_p, \pi Z_p)`. For ``model = "vmec"``, ``ntheta`` is
  the total number of points over :math:`[-\pi n_{pol}, \pi n_{pol}]`.

Curvature and grad-B drift
--------------------------

The magnetic drift frequency used in the linear operator is

.. math::

   \omega_d(\theta) = k_y \left(\mathcal{C}_v + \mathcal{C}_g\right)
   + \hat{k}_x \left(\mathcal{C}_v^0 + \mathcal{C}_g^0\right),

with the same :math:`\hat{k}_x` as above and

.. math::

   \mathcal{C}_v = \mathcal{C}_g =
   d\,\frac{\cos\theta + \sigma(\theta)\sin\theta}{R_0},
   \qquad
   \mathcal{C}_v^0 = \mathcal{C}_g^0 =
   -d\,\frac{\hat{s}\sin\theta}{R_0},

where :math:`d` is ``drift_scale``.

Slab Model
----------

GKX exposes a slab flux-tube geometry contract directly with
``geometry.model = "slab"``. This is the correct backend for slab secondary
and collisional-ETG benchmark families; it is not an ``s-alpha``
approximation.

The slab overrides are:

- ``bmag = 1`` and ``bgrad = 0``
- ``cvdrift = gbdrift = cvdrift0 = gbdrift0 = 0``
- ``gradpar = 1`` by default, or ``1/z0`` when ``geometry.z0 > 0``
- the metric still uses the supplied ``s_hat`` unless ``geometry.zero_shat = true``
- with ``zero_shat = true``, the slab metric becomes ``gds2 = 1``,
  ``gds21 = 0``, ``gds22 = 1`` and the effective solver shear is zero

Unit tests lock this contract.

.. _mirror-geometry:

Mirror Model
------------

``geometry.model = "mirror"`` is a paraxial, axisymmetric vacuum mirror around
a straight axis. One cell, throat to throat, spans :math:`z/z_0\in[-\pi,\pi)`
with on-axis field and flux-conserving tube radius

.. math::

   b = \frac{B}{B_0} = 1 + (R-1)\sin^2\frac{z}{2z_0},\qquad
   r = r_0\, b^{-1/2},

where :math:`R` is ``mirror_ratio``, :math:`z_0` is ``z0`` (``gradpar = 1/z0``)
and :math:`r_0` is ``rhoc``, all lengths in :math:`a`; :math:`r(z)` conserves
the flux :math:`r^2B/2` (Kotelnikov, Lizunov & Zeng, Plasma Sci. Technol. 24,
015102 (2022); arXiv:2011.14555, Eq. (2)). With :math:`x\propto\psi`
and :math:`y=-r_0\varphi`, :math:`|\nabla x|^2=|\nabla y|^2=b` and
:math:`\nabla x\cdot\nabla y=0`, so ``gds2 = gds22 = bmag``, ``gds21 = 0`` and
``s_hat = 0``. The paraxial field :math:`B_r=-rB'/2`, :math:`B_z=B-r^2B''/4`
gives the curvature of the line, :math:`\kappa_r = r[3(B'/B)^2/4-B''/(2B)]`,
and, in vacuum, ``cvdrift = gbdrift``
:math:`=r_0[b''/(2b^2)-3b'^2/(4b^3)]/z_0^2` (primes are :math:`d/d\theta`):
positive (unfavourable) around the midplane, negative near the throats
(Post, Nucl. Fusion 27, 1579 (1987); Ryutov et al., Phys. Plasmas 18, 092301
(2011)). ``bgrad = gradpar d ln b/dz`` and ``cvdrift0 = gbdrift0 = 0``. At
``mirror_ratio = 1`` the arrays are those of the shear-free slab.

The parallel boundary is periodic by default: the cell is one of a closed chain
of identical mirrors. ``grid.boundary = "open"`` ends the line at absorbing or
sheath walls instead (:ref:`open-boundary`); the background stays a Maxwellian,
so a loss-cone equilibrium and its ambipolar potential are not modelled.
``tests/unit/geometry/test_mirror.py`` checks the coefficients against the
field line :math:`r(z)` and the slab, and the growth rate of the ion
temperature-gradient interchange against
:math:`\gamma = k_y\sqrt{2(a/L_T)\langle c_v\rangle}`: the leading order of
:math:`\gamma^2=\omega_T\langle\omega_D\rangle` in the fast-transit flute regime
(:math:`k_\parallel v_{ti}\approx1\gg\gamma`) for adiabatic electrons with
:math:`T_e=T_i`, with :math:`c_v` averaged over the flux-tube volume
(:math:`dl/B`, the Rosenbluth-Longmire integral). GKX is 2-6% above it at
:math:`R=2, 4`, and at :math:`R=4` the rate moves from 0.0572 at
:math:`(N_l,N_m)=(4,12)` to 0.0589 at :math:`(8,32)`. Reversing the gradient or
switching off the drifts leaves 8-10% of the growth rate. With no gradient the
deck's :math:`|k_z|` hypercollisions (exponent :math:`N_m/2`) leave a growth
rate of at most :math:`10^{-3}` (1.8% of the drive) from :math:`(4,12)` to
:math:`(8,32)`; without them the grid-scale streaming-mirror mode described
under the closed VMEX mirror below grows at 1.0-2.6 :math:`v_{ti}/a`.

Geometry Data Contract
----------------------

The linear cache accepts either:

- the analytic ``SAlphaGeometry`` model, or
- a sampled ``FluxTubeGeometryData`` contract.

``FluxTubeGeometryData`` stores the solver-ready profiles on a specific
``theta`` grid:

- ``bmag`` and ``bgrad``,
- ``gradpar``,
- metric coefficients ``(gds2, gds21, gds22)``,
- curvature / grad-B drift coefficients ``(cv, gb, cv0, gb0)``,
- explicit ``jacobian`` and ``grho`` profiles when the source provides them,
- geometry metadata such as ``q``, ``s_hat``, ``R0``, and the
  ``kperp2_bmag`` / ``bessel_bmag_power`` switches.

``sample_flux_tube_geometry`` converts the analytic s-alpha model into the same
contract, and ``ensure_flux_tube_geometry_data`` normalizes analytic and
sampled inputs onto one solver-facing representation. The contract is a JAX
pytree and is accepted by the linear cache, the runtime initial-condition
builder, the RHS assembly entry points, the nonlinear config runner, and the
reference-compatible volume-weight diagnostics.

Imported field-line geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``load_imported_geometry_netcdf`` reads grouped NetCDF files with
``Geometry``/``Grids`` groups and root-level ``*.eik.nc`` field-line geometry
files. A runtime deck selects it with ``geometry.model = "imported-netcdf"``
and ``geometry.geometry_file = "external_geometry.nc"``. The aliases
``"imported-eik"``, ``"vmec-eik"``, and ``"desc-eik"`` use the same importer,
so a deck can record the provenance of a ``*.eik.nc`` file without changing the
solver-facing contract. An imported file can be a grouped diagnostic
``*.out.nc`` file or a VMEC/DESC-generated ``*.eik.nc`` file.

The importer infers whether the terminal theta point is present from the
periodic endpoint content of the profiles, so VMEC-style closed grids and
already-open Miller ``*.eiknc.nc`` grids both map onto the solver's open grid.
Tests lock both cases: closed-interval VMEC/DESC files preserve
``theta_scale``/``nfp`` metadata and trim the terminal point, and GX Miller
``*.eiknc.nc`` files keep their open grid with no trim.

Imported geometry is used as sampled. GKX does not rebuild the twist-shift from
analytic formulas; the runtime takes the file's ``theta`` extent, its
``jtwist``/``x0`` defaults for ``linked`` and ``fix aspect`` boundaries, and
its ``kxfac`` metadata, so the flux-tube grid is built on the field-line domain
the file encodes. The linear cache treats ``"fix aspect"`` and
``"continuous drifts"`` as linked twist-and-shift boundaries.

VMEC runtime bridge
~~~~~~~~~~~~~~~~~~~

With ``geometry.model = "vmec"``, the runtime generates a ``*.eik.nc`` file
from a VMEC WOUT (``gkx.geometry.vmec_eik``) and then re-enters the imported
contract above. When GKX chooses the output path, the file is cached in the
user cache directory (below) by input content and VMEC file timestamp. An explicit ``geometry_file`` is treated as an
output target and regenerated, never reused. For ``fix aspect`` cases the
bridge leaves ``x0`` unset, so the flux-tube cut is chosen from ``y0`` and the
geometry. ``geometry.vmec_file`` expands environment variables and ``~``.

The shipped runtime decks point to relative ``wout_*.nc`` paths under
``examples/vmec``. Generate them from the bundled ``vmex`` input decks with
``examples/vmec/generate_wouts.sh`` or a single ``vmex input.<case>`` command;
``--vmec-file`` overrides the path for a machine-specific equilibrium.

The wout's ``signgs`` gives the handedness of its angles: the edge toroidal flux
is ``signgs * phi / (2 pi)``, as in GX and stella, and a wout without
``signgs`` is read as VMEC's ``-1``. Only a left-handed file (``signgs = +1``)
reads differently from a reader that ignores ``signgs``: its ``gds21``,
``gbdrift0`` and ``cvdrift0`` and the sign of ``theta0`` (``k_x``) flip, while
``gamma`` and ``omega`` at ``k_x = 0`` do not change.

.. _file-flux-tubes:

Flux tubes from an equilibrium file
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A VMEC, DESC or GVEC file gives a flux tube in three steps: a Boozer transform of
the surface, the geometry along one field line, and a change to points equally
spaced in arc length. The accuracy of the tube does not depend on ``ntheta``, which
only sets the parallel grid of the solver.

**The line.** In Boozer angles a field line is :math:`\theta-\iota\zeta=\alpha`, and
every quantity on the surface ``torflux`` is a series summed along it. ``torflux`` is the
normalized toroidal flux, also when ``APHI`` makes the VMEC mesh nonuniform in it.

.. math::

   X(\theta)=\sum_{m=0}^{M-1}\ \sum_{|n|\le N} X_{mn}
   \,\genfrac{}{}{0pt}{}{\cos}{\sin}\!\left(m\theta-n\,n_{fp}\,
   \frac{\theta-\alpha}{\iota}\right),

with :math:`M` = ``mboz`` and :math:`N` = ``nboz`` of ``[geometry]``. Unset, they are
twice the ``mpol`` and twice the ``ntor`` of the file; raise both together. The metric
and the drifts need angle derivatives of :math:`R`, :math:`Z` and :math:`|B|`, which
multiply each term by its mode number.

**Equal-arc points.** The solver takes parallel derivatives with one constant factor
``gradpar``, so its coordinate :math:`z` is proportional to the length :math:`l` along
the line. With :math:`\sqrt g=(G+\iota I)/|B|^2`,

.. math::

   \frac{dl}{d\theta}=\left|\frac{\sqrt g\,|B|}{\iota}\right|
   =\left|\frac{G+\iota I}{\iota}\right|\frac{1}{|B|},\qquad
   z=-\pi+\frac{2\pi\,l(\theta)}{L},\qquad
   \texttt{gradpar}=\frac{2\pi a}{L},

where :math:`L` is the length of the tube and :math:`a` the reference length.

**The sampled line.** The series is summed on 1024 points per poloidal turn. The
boundary cut, the arc length and its inverse are computed on that line with cubic
splines, and the ``ntheta`` points are read from the same splines. A value at a
given angle, the cut, ``gradpar`` and the radial box therefore do not depend on
``ntheta``. On quasisymmetric, W7-X and quasi-omnigenous equilibria the profiles are
within ``5e-7`` of their range of the values from a line four times finer with the
same Boozer modes.

.. csv-table:: Keys that shape a file tube
   :header: "key", "what it sets"

   "``[geometry] equilibrium_file``", "the VMEC wout, DESC or GVEC file"
   "``[geometry] torflux``, ``alpha``", "surface :math:`s` and field line"
   "``[geometry] npol``, ``npol_min``", "length of the line that is searched, in poloidal turns"
   "``[grid] boundary``, ``[geometry] which_crossing``", "where the line is cut (:doc:`inputs`)"
   "``[grid] ntheta``", "points of the parallel grid, in total over the tube"

**Worked example.** The quasi-helical case of ``examples/02_linear_stellarator``, with
its wout from ``cd examples/vmec && vmex input.NuhrenbergZille_1988_QHS``. The script
builds the tube with 48 and with 192 points and compares the points they share:

.. code-block:: python

   from dataclasses import replace

   import gkx
   import numpy as np
   from gkx.geometry.vmec_eik import generate_runtime_vmec_eik
   from netCDF4 import Dataset

   case = gkx.load("examples/02_linear_stellarator/case.toml")


   def tube(ntheta):
       grid = replace(case.grid, ntheta=ntheta)
       with Dataset(generate_runtime_vmec_eik(replace(case, grid=grid))) as file:
           names = ("bmag", "gds22", "cvdrift0")
           return {name: np.array(file[name][:]) for name in names}


   coarse, fine = tube(48), tube(192)
   for name in coarse:
       error = np.max(np.abs(fine[name][::4] - coarse[name])) / np.ptp(fine[name])
       print(f"{name:9s} {error:.0e}")

It prints zero for all three: the profiles are equal to the last digit. What is left to
converge is the solver's parallel grid. The growth rates of that deck, at its tutorial
resolution ``(Nl, Nm) = (4, 8)``, are

.. csv-table:: Growth rate against ``ntheta`` over three poloidal turns
   :header: "``ntheta``", "points per turn", ":math:`k_y=0.2`", "0.4", "0.6", "0.8"

   "48", "16", "0.0293", "0.0850", "0.1505", "0.2099"
   "96", "32", "0.0281", "0.0841", "0.1478", "0.2082"
   "144", "48", "0.0278", "0.0842", "0.1478", "0.2086"
   "192", "64", "0.0278", "0.0842", "0.1479", "0.2085"
   "288", "96", "0.0278", "0.0842", "0.1478", "0.2086"

**Choosing ``ntheta``.** Start from ``npol max(48, 16 nfp / abs(iota))`` (:doc:`inputs`)
and double it until the growth rates of interest stop moving.

**Limits.**

- The number of Boozer modes follows the file. The tube differs from one with 64 x 64
  modes by at most 0.0009% of a profile's range on the vacuum quasi-axisymmetric
  ``LandremanPaul2021_QA_lowres`` (``mpol`` 8), 5.9% on a quasi-axisymmetric
  equilibrium at 1.9% beta (``mpol`` 8) and 4.3% on the quasi-isodynamic
  ``nfp3_QI_fixed_resolution_final`` (``mpol`` 6), at ``torflux = 0.64`` over three
  turns. An equilibrium solved with a larger ``mpol`` and ``ntor`` gives more modes.
- The equilibrium must be stellarator symmetric.
- The route runs once per geometry in NumPy, outside JAX, so it is not
  differentiable. :ref:`in-memory-geometry` keeps the derivatives.
- At ``torflux = 0`` ``gds22``, ``grho`` and the radial drifts have no value. The file
  holds NaN there, with a warning, and a run refuses to load it.
- A warning names the profile when the estimated spline error on the tube is above
  ``1e-5`` of its range. It does not see an error from too few Boozer modes.
- With ``include_shear_variation`` or ``include_pressure_variation`` two integrals along
  the line are trapezoid sums over the same points, second order in their spacing; the
  warning does not cover them.

DESC and GVEC equilibria
~~~~~~~~~~~~~~~~~~~~~~~~

One key takes all three equilibrium formats; the model follows from the suffix
(``.nc`` VMEC wout, ``.h5`` DESC output, ``.dat`` GVEC state) unless
``geometry.model`` is set:

.. code-block:: toml

   [geometry]
   equilibrium_file = "qa.desc.h5"  # or wout_qa.nc, or GVEC_State_0000_00000000.dat
   torflux = 0.5

.. code-block:: python

   import gkx

   case = gkx.load("examples/02_linear_stellarator/case_desc.toml")
   scan = gkx.scan(case, [0.2, 0.4])

``geometry.vmec_file`` with ``model = "desc"`` or ``"gvec"`` still works. The
other ``[geometry]`` keys (``torflux``, ``alpha``, ``npol``) mean what they mean
for VMEC. ``examples/02_linear_stellarator`` runs one QA equilibrium from all three
files; at ``ky = 0.4`` the growth rates are 0.16762 (VMEC), 0.16712 (DESC, -0.3%)
and 0.16712 (GVEC, -0.3%), the frequencies 0.08502, 0.08512 (+0.1%) and 0.08463
(-0.5%).

A DESC file is read by GKX itself; DESC need not be installed. ``netCDF4``
opens DESC's HDF5 output (one group per saved attribute, ``__class__`` naming
the class), and GKX evaluates the stored Fourier-Zernike series of ``R``, ``Z``
and ``lambda``: mode ``(l, m, n)`` multiplies the Zernike radial polynomial
:math:`R_l^{|m|}(\rho)` (normalised to 1 at :math:`\rho = 1`), :math:`\cos m\theta`
(:math:`\sin|m|\theta` for :math:`m < 0`) and :math:`\cos n N_{fp}\zeta`
(:math:`\sin` for :math:`n < 0`), with :math:`\zeta = \phi` and
:math:`\theta^* = \theta + \lambda` (Dudt and Kolemen, Phys. Plasmas 27, 102513
(2020)). The field is

.. math::

   \mathbf{B} = \frac{\psi'(\rho)}{\sqrt{g}}\big[(\iota - \lambda_\zeta)\,\mathbf{e}_\theta
   + (1 + \lambda_\theta)\,\mathbf{e}_\zeta\big],\qquad
   \psi = \frac{\Psi\rho^2}{2\pi},\qquad
   \sqrt{g} = R\,(R_\theta Z_\rho - R_\rho Z_\theta).

When the file stores the enclosed toroidal current :math:`I(\rho)` instead of
:math:`\iota`, :math:`\iota` follows from Ampere's law: the surface average of
:math:`B_\theta` is :math:`\mu_0 I / 2\pi`, which is linear in :math:`\iota`.
Pressure comes from the pressure profile or from the kinetic profiles,
:math:`p = e(n_e T_e + n_i T_i)`. Power-series, two-power and spline (DESC's
``cubic2``) profiles are read; other profile classes stop with an error naming
the class. GKX samples these fields on 64 flux surfaces in VMEC's angles as
DESC's own ``VMECIO.save`` does (VMEC's :math:`u = -\theta` for a right-handed
equilibrium, which flips the signs of :math:`\lambda`, :math:`B_u` and
:math:`\iota`; a left-handed equilibrium keeps :math:`u = \theta`, and its
reversed toroidal field gives a negative flux), Fourier analyses ``R``,
``Z``, ``lambda``, ``|B|`` and the covariant ``B`` components and writes a
stellarator-symmetric WOUT in the user cache (``$GKX_CACHE_DIR``, else
``$XDG_CACHE_HOME/gkx`` or ``~/.cache/gkx``), keyed on the file content. A
saved ``EquilibriaFamily`` gives its last member. An in-memory DESC
``Equilibrium`` goes through the same reader:

.. code-block:: python

   from gkx.geometry import desc_to_wout

   wout = desc_to_wout(eq, "wout_eq.nc")  # then geometry.equilibrium_file = wout

From the WOUT the VMEC bridge above produces every coefficient, so DESC and
GVEC runs use the same Boozer transform, the same flux-tube cut and the same
equal-arc remapping as VMEC runs. GVEC runs with ``zeta = -phi``; the converter
flips the signs of iota, the toroidal flux and the covariant ``B_zeta`` to
match. Asymmetric equilibria are not supported, by this path or from a WOUT with
``lasym``.

The reader agrees with DESC's own ``eq.compute`` to rounding: ``R``, ``Z``,
``lambda``, ``|B|``, ``B_theta`` and ``B_zeta`` within 4e-15 (relative to the
peak) on 12 equilibria (11 shipped with DESC: D-shaped and Solov'ev tokamaks,
the precise QA and QH, W7-X, NCSX, HSX, ESTELL, HELIOTRON and a reactor QA with
kinetic profiles; and the QA fixture of the tests). Where the file stores the
current, iota and ``B_theta`` agree within 5e-8, the resolution of DESC's own
surface average. Files written by DESC 0.4.13 through
0.17.4 give the same numbers as DESC 0.17.4 evaluating them; files from DESC
0.3 (no ``__class__``) are refused.

GKX reads a GVEC state itself (``gkx.geometry.gvec_state``); GVEC need not be
installed. The state file holds the radial basis (B-splines of degree ``p`` and
continuity ``p - 1``, or discontinuous Lagrange polynomials) and Fourier coefficients
of ``X1 = R``, ``X2 = Z`` and ``lambda``, and the profiles at the interpolation points
of the ``X1`` basis, in the one layout GVEC has written from release 0.1 to 1.5.
``parameter.ini`` is not read, so the cache key (the state file) is the whole input.
A run directory (with ``model = "gvec"``) gives its last state; an in-memory ``gvec.State`` is converted with
``gkx.geometry.vmec_eik.gvec_to_wout(state, "wout.nc")``, which reads its
``statefile``. Only GVEC's default map (``which_hmap = 1``, ``X1 = R``, ``X2 = Z``) is
read: the periodic-cylinder, knot, Frenet and axis-frame maps, non-symmetric states and
a Jacobian that changes sign stop with a message. GVEC itself stops on a left-handed
state; one written by hand (Jacobian negative everywhere) is read with VMEC's
``u = -theta``, which gives the same surfaces, as for DESC above. On GVEC 1.5.1 states of GVEC's own
test cases (nfp 1, 2 and 4, degree 3 and 5, a discontinuous basis, a non-uniform radial
grid, both VMEC handednesses) ``R``, ``Z``, ``lambda``, the metric and the Jacobian
agree with GVEC's evaluation to 3e-10 and ``|B|`` to 4e-7. What remains is iota, which
GVEC evaluates from ``parameter.ini`` and the state keeps only at the interpolation
points, read back as GVEC's own post-processing reads it (2e-5 for a spline iota taken
from a VMEC wout, 7e-8 for the QA state).

Validated on the Landreman-Paul precise QA (nfp 2) and a finite-beta
D-shaped tokamak against the VMEC wout the DESC fit (L = 16) and the GVEC state
were made from. Peak-normalised differences at s = 0.5: GVEC 9e-6 (``gradpar``)
to 5e-4 in ``bmag``, ``gradpar`` and the metric and 3.9e-3 in the drifts for the QA,
below 7e-4 for the tokamak; DESC 1e-4 in ``bmag`` and ``gradpar``, 4e-3 to 3e-2 in the metric and
5% in ``gbdrift`` and ``cvdrift`` (21% at s = 0.9, and 30% in the shear at
s = 0.1). The drifts and the shear carry radial derivatives, which the DESC fit
of the VMEC surfaces reproduces least well; since the reader matches DESC to
rounding, that is the accuracy of the fit, not of the reader. The coefficients
are converged in the number of surfaces at 64 (32, 64 and 128 give the same
differences to 2e-3; 16 is up to 10x worse near the axis). Against the
``mpol = ntor = 5`` VMEC wout the DESC and GVEC files were fit to, the QA linear
growth rates agree within 0.1% at ``ky`` = 0.2 and 0.4 (a test) and within 0.34%
from DESC up to ``ky = 0.8``; the -0.3% above is against the example's
``mpol = ntor = 8`` wout.

The GKX geometry built from the WOUT is not differentiable with respect to the
DESC or GVEC equilibrium: the equilibrium is converted once, outside JAX.
``gkx.geometry.vmec_eik.desc_fields`` itself is written in ``jax.numpy``, so
:math:`|B|`, the metric and the covariant field on any grid can be
differentiated with respect to the DESC coefficients. Gradients with respect
to the flux-tube and physics inputs of the VMEC bridge are unchanged.

When ``booz_xform_jax`` is not installed into the active environment, point
GKX at it through ``GKX_BOOZ_XFORM_JAX_PATH``. The
JAX backend is preferred; a ``booz_xform`` install is used only as an automatic
fallback reader. Differentiable VMEC/Boozer transport-gradient audits require a
``booz_xform_jax`` checkout at or after upstream commit ``1d5e8c``. That
revision replaces inactive zero-mode Fourier divisions by safe denominators in
the JAX Boozer transform so reverse-mode cotangents through ``w`` spectrum
reconstruction remain finite. Older checkouts can produce finite values but
non-finite gradients and must not be used for promoted transport-gradient
claims.

Compare imported and in-memory geometry on identical states, including
metrics, fields, energies and flux normalization. Agreement of growth rates
alone cannot identify a geometry or diagnostic convention discrepancy.

Miller geometry
~~~~~~~~~~~~~~~

With ``geometry.model = "miller"``, the in-package backend constructs the
Miller surface, the straight-field-line and equal-arc grids, and the metric and
drift coefficients, writes a root-level ``*.eiknc.nc`` file, and re-enters the
imported contract. An existing generated target is reused unless
``gkx geometry miller --force`` is requested. The Cyclone Miller rows of
:doc:`validation` exercise this backend.

Command-line entry points:

- ``gkx geometry vmec --config ...`` generates a compatible ``*.eik.nc`` file
  from a GKX runtime TOML.
- ``gkx geometry miller --config ...`` generates a compatible Miller
  ``*.eiknc.nc`` file from a GKX runtime TOML, or reuses the existing target
  when its path is already populated.
- ``examples/04_nonlinear_stellarator/run.py`` and
  ``examples/04_nonlinear_stellarator/case_full.toml`` run a nonlinear
  adiabatic-electron ITG case on the bundled QHS VMEC input deck after its
  ``wout_NuhrenbergZille_1988_QHS.nc`` file is generated with ``vmex``.
  They accept ``--vmec-file`` for exact HSX validation WOUTs while GKX
  generates and reuses the field-line geometry.

In-memory geometry adapters
---------------------------

``gkx.geometry.differentiable`` is the in-memory boundary.
``discover_differentiable_geometry_backends()`` reports optional ``vmex`` /
``booz_xform_jax`` availability, and ``flux_tube_geometry_from_mapping(...)``
validates an in-memory, solver-ready field-line bundle before it enters
``FluxTubeGeometryData``. The upstream code must supply the sampled ``theta``,
``bmag``, ``gradpar``, metric, drift, Jacobian, and ``grho`` arrays; GKX invents
none of them. Finite-value checks run on host inputs, and JAX-traced arrays
pass through ``flux_tube_geometry_from_mapping(..., validate_finite=False)``,
so geometry observables, inverse-design objectives, and covariance estimates
can be differentiated.

For a solved VMEX state:

.. code-block:: python

   geometry = gkx.geometry.from_vmex(
       state, runtime, surface_index=surface_index, alpha=alpha
   )

The adapter calls only ``vmex.core.turbulence.gk_fieldline_geometry``, halves
the drifts and runs the mapping validator above. It contains no VMEC spectral or Boozer
reconstruction and does not import VMEX until called. Use ``from_vmex`` for a
solved state, ``from_vmex_wout`` for a standard WOUT, and
``flux_tube_geometry_from_mapping`` when an upstream code already provides the
complete physical array contract. ``booz_xform_jax`` owns Boozer transforms and
spectra; GKX exposes a bounded spectral derivative check and a field-line
``|B|`` evaluator, and neither invents metric or drift coefficients.

VMEX's arrays hold the magnetic drifts of GS2, twice those of GKX's operator
(:doc:`conventions`). The package that hands the arrays over halves them, once:

.. list-table::
   :header-rows: 1
   :widths: 46 30 24

   * - route
     - halved in
     - right from
   * - ``from_vmex``, ``from_vmex_wout``, ``from_vmex_mirror``
     - GKX
     - GKX after 2.12.1, any VMEX
   * - ``vmex.core.turbulence``: ``flux_tube_geometry``,
       ``turbulent_growth_rate``, ``quasilinear_flux_proxy``,
       ``turbulence_objective_vector``
     - VMEX
     - VMEX after 0.18.2, any GKX

Up to these versions these routes used doubled drifts, and their growth rates
and heat fluxes are wrong. Decks with a VMEC file and
``flux_tube_geometry_from_vmec_boozer_state`` were never affected. Code that
passes ``vmex_flux_tube_mapping_from_state`` to
``flux_tube_geometry_from_mapping`` itself has to halve ``cvdrift``,
``gbdrift``, ``cvdrift0`` and ``gbdrift0``.

Closed VMEX mirror geometry
---------------------------

Closed VMEX stellarator--mirror hybrids use the parallel adapter:

.. code-block:: python

   geometry = gkx.geometry.from_vmex_mirror(
       mirror_state,
       setup.discretization,
       setup.axis,
       axial_flux_derivative=0.02,
       current_derivative=0.0,
       ntheta=32,
   )

``vmex.mirror.turbulence.gk_closed_fieldline_geometry`` owns field-line
closure, the Clebsch label, Cartesian metric and drift projections,
normalization, and equal-arc remapping. GKX halves the drifts, as in the table
above, and validates the returned arrays.
The route accepts a line that closes after one periodic racetrack circuit and
sets ``s_hat=0`` so ``kx`` is the direct radial wavenumber. The emitted metric
is complete:

.. math::

   g_{yy}=L_{ref}^2s|\nabla\alpha|^2,\quad
   g_{xy}=\frac{L_{ref}^2}{2}\nabla\alpha\cdot\nabla s,\quad
   g_{xx}=\frac{L_{ref}^2}{4s}|\nabla s|^2,

and the GKX mirror coefficient is

.. math::

   bgrad=L_{ref}\frac{\boldsymbol B\cdot\nabla|B|}{|B|^2}
        =gradpar\,\partial_z\ln|B|.

This is a local-Maxwellian delta-f calculation on a closed periodic mirror
hybrid. It is not an open-mirror end-loss model. Joining VMEX's open end cuts
would omit absorbing/sheath boundaries, sources, ambipolar-potential
formation, collisions that replenish the loss cone, and the non-Maxwellian
background ordering those calculations require. The full derivation,
normalizations, validation ladder, and open-lane literature are maintained in
VMEX's ``mirror-gyrokinetics`` explanation page.

A deck runs such a line through ``geometry_file``:
``gkx.geometry.write_geometry_netcdf(geometry, path)`` writes the sampled
profiles in the grouped layout ``load_imported_geometry_netcdf`` reads back
unchanged, and ``model = "imported-netcdf"`` with ``boundary = "periodic"``
runs them (``examples/16_mirror_hybrid``). ``test_mirror.py`` writes the
analytic mirror this way and recovers the eigenvalue of the
``model = "mirror"`` deck to 1e-6.

On the zero-current racetrack of example 16 (mirror ratio 1.038 along the
line, curvature drift negative everywhere) the ITG growth rate at
:math:`a/L_T=6`, :math:`a/L_n=0.8` is 0.114, 0.208, 0.220 and 0.193
:math:`v_{ti}/a` at :math:`k_y\rho_i` = 0.26, 0.52, 0.79, 1.05. At
:math:`(N_l,N_m)=(8,16)` it is within 0.1% of :math:`(16,24)`, and 64 points
along the line change it by at most :math:`10^{-4}`. With no gradient the
largest real part of the full spectrum is below :math:`-10^{-5}`, and below
:math:`2\times10^{-11}` with hypercollisions off as well. At
:math:`a/L_T=2.49` the rate is 0.056, 0.081 and 0.073 at :math:`k_y\rho_i` =
0.52, 0.79 and 1.05, within 2.1% of :math:`(16,24)`.

.. image:: _static/mirror_hybrid.webp
   :alt: Field strength and curvature drift along a closed line of a VMEX
         stellarator-mirror hybrid; ITG growth rate and frequency against k_y
   :width: 100%

The racetrack before the equilibrium solve (mirror ratio 1.78, sharp
leg-to-return transitions) has a drive-free floor of 0.015-0.065 with
hypercollisions off at :math:`(N_l,N_m)=(4,8)` to :math:`(4,12)`. It is the
streaming-mirror discretization artifact of a modulated :math:`|B|`: it
vanishes with the mirror term off, with a uniform :math:`|B|` or at
:math:`N_l=1`, grows with :math:`N_l` and :math:`N_m`, and does not shrink
with more points along the line; on the analytic mirror of the same ratio the
growing mode sits at the grid's highest :math:`k_z`. The default
:math:`|k_z|` hypercollisions damp it (floor :math:`-7\times10^{-4}` to
:math:`-4\times10^{-3}`).

.. image:: _static/vmex_mirror_gkx_showcase.webp
   :alt: Closed VMEX mirror field line on a solved equilibrium, its
         magnetic-field profile centred on the field-strength minimum, and the
         GKX perpendicular metric
   :width: 100%

Closed-line interpretation
--------------------------

Field-strength modulation along a periodic circuit is not an open-ended
mirror ratio. Check equilibrium force balance and field-line closure at
increasing resolution before interpreting trapped-particle dynamics.
The loss-cone expression for an open mirror must not be applied to a closed
periodic tube. See the source references below for the mirror-coordinate
construction and its assumptions.

Open-ended mirrors are out of scope
-----------------------------------

An open mirror is not a different endpoint option for the periodic flux-tube
solver. Particles cross physical end planes, the loss cone changes the
background distribution, sources replace lost particles, collisions scatter
particles between passing and trapped regions, and the electrostatic potential
adjusts the electron and ion loss rates. These pieces form one kinetic model.
Endpoint damping or a zero-incoming-value rule by itself is only a numerical
outflow experiment.

The minimum conservative one-dimensional model evolves a full distribution
``f_s(z, v_parallel, mu, t)``:

.. math::

   \partial_t(\mathcal J f_s)
   +\partial_z(\mathcal J v_\parallel f_s)
   +\partial_{v_\parallel}(\mathcal J a_{\parallel s}f_s)
   =\mathcal J\left(C_s[f]+S_s\right),

.. math::

   a_{\parallel s}
   =-\frac{\mu}{m_s}\partial_z B
    -\frac{q_s}{m_s}\partial_z\phi,
   \qquad
   \mathcal E_s=\frac{m_s v_\parallel^2}{2}+\mu B+q_s\phi.

Here :math:`\mathcal J` is the gyrocentre phase-space Jacobian. In a static
smooth field, the collisionless interior must preserve magnetic moment
:math:`\mu` and energy :math:`\mathcal E_s` to the scheme's order. With
midplane field :math:`B_0` and throat field :math:`B_m`, the zero-potential
loss-cone boundary is

.. math::

   \sin^2\vartheta_{lc}=\frac{B_0}{B_m}=\frac{1}{R_m}.

An electrostatic barrier shifts this boundary through :math:`\mathcal E_s`; it
must not be represented by changing the geometric mirror ratio. At an end
plane, outgoing characteristics leave the domain and incoming characteristics
need a declared absorbing, logical-sheath, or conducting-sheath rule, with the
reflection cutoff derived from the end potential and field solve. Sources must
state their particle and energy injection, and the collision operator must
state which invariants it preserves and how it repopulates the loss cone.

VMEX owns the open equilibrium, axis/surface geometry, ``B(z)``, metric and
drift arrays, physical end planes, and geometry differentiation. The
conservative phase-space fluxes, velocity-space boundaries, positivity,
sources, collisions, and field/sheath closure belong to an open-kinetic model,
and GKX's local-Maxwellian delta-f core is not one. GX, GS2, stella, and
gyaradax are periodic/twist-linked flux-tube references, and their endpoint
machinery is not evidence for an open model. The primary references are the
full-f conservative open-field-line formulation and sheath treatment of `Shi et
al. (2017) <https://doi.org/10.1017/S002237781700037X>`__, the high-field-mirror
study of `Francisquez et al. (2023) <https://arxiv.org/abs/2305.06372>`__, and
the review of classical end-loss processes by `Baldwin (1977)
<https://doi.org/10.1103/RevModPhys.49.317>`__.

GKX supports closed periodic mirror hybrids only and makes no open-mirror,
Pastukhov, sheath, or confinement-time claim.

VMEX WOUT geometry
------------------

For an existing VMEC-compatible WOUT, use the read-only companion without
reconstructing or re-solving an equilibrium:

.. code-block:: python

   geometry = gkx.geometry.from_vmex_wout(
       "wout_case.nc", surface_index=surface_index, alpha=alpha
   )

This route calls only
``vmex.core.turbulence.gk_fieldline_geometry_from_wout``; VMEX owns file
reading, spectral evaluation, normalization, metrics, and drifts, while GKX
owns only the generic contract and its consumption.

Differentiable geometry verification
------------------------------------

Compare autodiff with finite differences through the equilibrium, Boozer
transform and solver geometry on matched surfaces and field lines. Check the
field-strength and metric tensors before testing reduced solver objectives.
A derivative check on a startup window cannot establish converged nonlinear
transport gradients. See :doc:`validation` and :doc:`nonlinear_autodiff`.

.. _in-memory-geometry:

In-memory differentiable geometry API
-------------------------------------

Differentiable stellarator optimization must stay on the in-memory path:

.. code-block:: python

   from gkx.geometry.vmec_boozer_core import flux_tube_geometry_from_vmec_boozer_state

   geom = flux_tube_geometry_from_vmec_boozer_state(
       state,
       runtime,
       inp,
       wout,
       surface_index=surface_index,
       alpha=0.0,
       ntheta=32,
       mboz=21,
       nboz=21,
   )

This public wrapper converts a solved ``vmex`` state through
``booz_xform_jax`` and returns the GKX ``FluxTubeGeometryData`` solver
contract. The path is
``SpectralState -> Boozer tables -> booz_xform_jax -> FluxTubeGeometryData``
and does not write or reload ``*.eik.nc`` files. The file-backed VMEC/EIK route
is the runtime import path for ordinary examples, but not the path for
differentiable optimization of the whole chain.

The wrapper finds the points of the field line that are equally spaced in arc
length and sums the Boozer series at those points. In Boozer angles
:math:`dl/d\theta` is a surface constant over :math:`|B|`, so the length is the
Fourier series of :math:`1/|B|`, taken on a grid in both angles and integrated
term by term along the line, then inverted by Newton iteration. Profiles are not
interpolated along the line, so the values at a point do not depend on
``ntheta`` and are smooth in the equilibrium, also where a point sits on a
symmetry point of the line. The only approximation is the truncation of the
series; the mapping returns it as ``inverse_b_truncation`` (the largest dropped
harmonic relative to the mean) and concrete values above ``1e-5`` are refused.

The file-backed route sums the same series on a fine line and reads the points from
cubic splines of it (:ref:`file-flux-tubes`).

The wrapper is an API boundary, not a new physics claim. It inherits the
``mboz,nboz >= 21`` and equal-arc parity requirements of the VMEC/Boozer
gates. The parity-matrix tests reject ``mboz,nboz < 21`` and assert that a
passed equal-arc matrix is still tagged as
``not_full_transport_gradient_claim``. The gradient-holdout tests require the
``mode21_vmec_boozer_state`` source scope, ``mboz,nboz >= 21``, and track the
nonlinear-window estimator objectives as a reduced differentiability gate
rather than a production nonlinear-optimization gate.

Compare eigenfrequency and quasilinear objective derivatives with centered
finite differences over a perturbation ladder. Include finite-beta and
pressure cases when those terms are active. For nonlinear-window objectives,
check the mean, variation and trend as well as the derivative. Passing these
checks establishes consistency of the finite objective; independent saturated
runs are required for a transport or optimization claim.

VMEC and Miller runtime examples
--------------------------------

VMEC-driven stellarator runs:

.. code-block:: bash

   cd examples/vmec
   vmex input.nfp3_QI_fixed_resolution_final
   cd ../..
   gkx run \
     --config benchmarks/cases/w7x_nonlinear_vmec_geometry.toml \
     --steps 200 \
     --out tools_out/w7x_vmec.out.nc

   cd examples/vmec
   vmex input.NuhrenbergZille_1988_QHS
   cd ../..
   gkx run \
     --config examples/04_nonlinear_stellarator/case_full.toml \
     --steps 200 \
     --out tools_out/hsx_vmec.out.nc

Miller geometry runs:

.. code-block:: bash

   gkx run \
     --config benchmarks/cases/cyclone_nonlinear_miller.toml \
     --steps 200 \
     --out tools_out/cyclone_miller.out.nc
