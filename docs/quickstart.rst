Quickstart
==========

Install
-------

.. code-block:: bash

   pip install gkx

or install the development checkout:

.. code-block:: bash

   git clone https://github.com/uwplasma/GKX
   cd GKX
   pip install -e .            # or -e ".[dev]" for the test, lint and docs tools

GKX needs Python 3.10 or later. Analytic geometries, VMEC and VMEX wout files,
DESC outputs, GVEC states and GX-style geometry files need nothing more;
``pip install vmex`` adds the in-memory VMEX states
(:doc:`geometry`).

First run
---------

.. code-block:: bash

   gkx

Running ``gkx`` with no TOML launches a short Cyclone initial-value
linear demo, prints live progress with elapsed time and ETA, and writes the
artifacts in the current directory:

- ``gkx_default_linear.toml``: the input file that reproduces the run
- ``gkx_default_linear.summary.json``
- ``gkx_default_linear.timeseries.csv``
- ``gkx_default_linear.eigenfunction.csv``
- ``gkx_default_linear.plot.png``: the figure; every run names its figures
  ``<base>.<figure>.png``

The demo is the Cyclone s-alpha ITG case at ``ky = 0.3`` with
``Nl = 16`` Laguerre and ``Nm = 48`` Hermite moments on a two-period field
line (``Nz = 24``), integrated with ``rk4`` at ``dt = 0.008`` for 12000 steps
(``t = 96``). It prints ``gamma = 0.0928`` and ``omega = 0.2816`` against the
reference 0.0930 and 0.2820, and takes 20 to 40 s on a laptop CPU, most of it
the 12000 steps; compilation adds a few seconds to the first run.
The figure has four panels: the log-scale ``|\phi|^2`` history with the fit
window and fitted ``(\gamma, \omega)``, the normalized eigenfunction along the
field line, ``|B|`` and the magnetic drift on the same line, and
``(\gamma, \omega)`` against the tabulated reference over ``ky``. ``gkx --plot``
also opens it in a window. To rerun the same numerical case explicitly:


.. code-block:: bash

   gkx gkx_default_linear.toml --plot --progress

The commands below that name ``examples/`` run in a clone of the repository
(see Install). A short nonlinear run (50 steps of the Cyclone nonlinear deck)
and a re-plot of either output:

.. code-block:: bash

   gkx run --config examples/03_nonlinear_tokamak/case_full.toml --steps 50 --out tools_out/cyclone_nonlinear.out.nc
   gkx plot tools_out/cyclone_nonlinear.out.nc
   gkx plot gkx_default_linear.summary.json

The nonlinear command already draws its figures beside the output;
``gkx plot`` redraws them from the saved files.

Full Cyclone benchmark deck
---------------------------

``examples/01_linear_tokamak/case_full.toml`` is the literature deck: the
Krylov eigensolver (``[run] solver = "krylov"``) at ``Nl = 16``, ``Nm = 48``.
Its ``[time]`` block (``t_max = 150``, ``dt = 0.004663``, 32168 ``rk4`` steps)
applies only with ``--solver time``. It runs for 15 minutes or more on a laptop
CPU and 16 minutes on an A4000 GPU shared with another job; the demo above is the
quick check. Both commands below run that deck:

.. code-block:: bash

   gkx examples/01_linear_tokamak/case_full.toml
   gkx run --config examples/01_linear_tokamak/case_full.toml --out cyclone_runtime

Progress and output files
-------------------------

The executable prints progress by default, to a terminal and to a log alike;
``--no-progress`` silences it. Every run path prints a line about every two
seconds of wall time, however many steps that is: a linear time run gives the
step, ``t / t_max``, the elapsed and remaining time and a growth-rate estimate
``gamma~`` from the last two lines, a ky scan names the point (``ky=0.3000
(2/3)``) and reports its ``gamma`` and ``omega`` when it finishes, and while
nothing else prints (compilation, a Krylov factorization) a ``still running``
line repeats the last stage every few seconds. A nonlinear run prints one line
about every two seconds with the elapsed time, ``t / t_max`` in ``a/v_ti``, the
percentage, the
remaining time, the current heat flux of each species and the saturation
detector's verdict (``transient``, ``saturating: Q=7.1+-0.4`` or
``saturated``), then a summary line. Inside a long chunk, ``[gkx:segment]``
lines count steps of that chunk. From Python, ``gkx.solve`` and ``gkx.scan`` are
silent unless ``show_progress=True``; pass the same reporter to
``gkx.solve`` and finish with one call that also writes the flux figure:

.. code-block:: python

   from gkx.workflows.runtime.chunks import ProgressReporter

   reporter = ProgressReporter()
   result = gkx.solve(case, status_callback=reporter)
   reporter.finish(result, plot="out/run", ky=ky)  # plot and ky are optional

When ``--out`` is a plain prefix, single-point runs write a JSON summary plus
CSV sidecars under that prefix. If the nonlinear target ends in ``.out.nc`` or
another ``.nc`` suffix, the runtime writes a restartable NetCDF bundle instead:

- ``*.out.nc``: diagnostic history, geometry, and input metadata
- ``*.big.nc``: final fields and moments in spectral and real-space layouts
- ``*.restart.nc``: restart state for continuation runs

The same artifact prefix can be stored in the runtime TOML itself:

.. code-block:: toml

   [output]
   path = "tools_out/cyclone_runtime"

To make the run restart-aware, add the restart controls directly to the TOML:

.. code-block:: toml

   [time]
   nstep_restart = 100

   [output]
   path = "tools_out/cyclone_runtime.out.nc"
   restart_if_exists = true
   save_for_restart = true
   append_on_restart = true

Rerunning the same nonlinear command then resumes from the saved
``*.restart.nc`` checkpoint, runs on to ``t_max`` and appends the continued
history to ``*.out.nc``. ``t_max`` is the end time, not a further interval:
raise it to continue a finished run, or pass ``--steps N`` to add ``N`` steps.
A rerun that is already at ``t_max`` does nothing and says so.
See :doc:`outputs` for the variables in each file.

Precision
---------

Runs use JAX's default float32 (``complex64`` states). Set
``JAX_ENABLE_X64=true`` before Python starts to run in float64, and check
precision and resolution convergence for the observable you report. See
:doc:`inputs` for what float64 changes in the eigensolver certification.

Environment variables
---------------------

``import gkx`` does two things to the environment before any computation. It
turns on JAX's persistent compilation cache in
``$XDG_CACHE_HOME/gkx/jax/jax-<version>`` (``~/.cache/gkx/jax/...``), unless
a JAX cache directory is already set. On a machine with two or three
schedulable CPUs it adds ``--xla_cpu_multi_thread_eigen=false`` to
``XLA_FLAGS``, unless ``XLA_FLAGS`` already names that option.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Effect
   * - ``JAX_ENABLE_X64=true``
     - float64 instead of float32; set it before Python starts
   * - ``JAX_PLATFORMS=cpu`` (or ``cuda``)
     - the JAX platform to run on
   * - ``XLA_PYTHON_CLIENT_PREALLOCATE=false``
     - stops JAX from reserving most of a GPU's memory; use it on a shared GPU
   * - ``GKX_JAX_CACHE=0``
     - no persistent compilation cache; ``=1`` keeps it in a multi-task
       ``srun`` or ``mpirun`` step, where it is off by default
   * - ``GKX_JAX_CACHE_DIR``
     - the compilation cache directory
   * - ``GKX_CACHE_DIR``
     - the user cache of converted equilibria (:doc:`geometry`)
   * - ``GKX_DISTRIBUTED=0``
     - a multi-task step does not join ``jax.distributed``
       (:doc:`parallelization`)

On a GPU, install the accelerator JAX wheel for your CUDA version, for example
``pip install -U gkx "jax[cuda12]!=0.10.*,!=0.11.0.*"`` or the same with
``cuda13`` (see the JAX installation guide); ``gkx doctor case.toml`` prints the
devices JAX sees.

Self-contained VMEC geometry
----------------------------

The VMEC-backed examples are prefilled with relative ``wout_*.nc`` paths. The
repository ships small ``vmex`` input decks, not large generated WOUT
files. Generate the needed equilibria locally, then run the TOMLs directly:

.. code-block:: bash

   pip install vmex
   cd examples/vmec
   vmex input.circular_tokamak
   vmex input.NuhrenbergZille_1988_QHS
   vmex input.nfp3_QI_fixed_resolution_final
   cd ../..

   gkx run --config benchmarks/cases/circular_vmec_linear.toml
   gkx run --config examples/02_linear_stellarator/case_full.toml
   gkx run --config benchmarks/cases/w7x_linear_quasilinear_vmec.toml

The bundled circular, QHS and QI equilibria are self-contained
demonstrators. Exact machine-specific HSX or W7-X validation uses the same TOMLs
with ``--vmec-file`` pointing to the corresponding benchmark ``wout_*.nc``.

A ``wout`` file can also be run directly: ``gkx wout_XXX.nc`` resolves a default
deck, writes the resolved input and all outputs under ``./<wout-stem>/``, and
``gkx my_input.toml wout_XXX.nc`` runs an edited deck against that equilibrium.
The default deck targets a 5% relative standard error on the mean heat flux and prints
:math:`Q \pm` SEM; on the QA equilibrium that is about 18 minutes on one
A4000 GPU (:ref:`turbulence-defaults`). Set ``--set time.saturation_rel_sem=0.1``
for a coarser answer sooner.

Geometry path overrides
-----------------------

The executable can override geometry paths without editing the TOML.
These command-line paths are resolved from the shell's current working
directory, while paths written in the TOML remain resolved from the TOML
location. Use ``--vmec-file`` when the runtime config already uses a
VMEC-backed geometry model:

.. code-block:: bash

   gkx run \
     --config examples/04_nonlinear_stellarator/case_full.toml \
     --vmec-file /absolute/or/relative/wout_machine_specific.nc \
     --out tools_out/hsx_vmec_run

Use ``--geometry-file`` only for advanced imported-geometry configs that
already use ``model = "vmec-eik"``, ``model = "imported-eik"``, or
``model = "imported-netcdf"``. This is not needed for the shipped VMEC examples:

.. code-block:: bash

   gkx run \
     --config external_imported_geometry_case.toml \
     --geometry-file /absolute/or/relative/external_geometry.eik.nc \
     --out tools_out/imported_run

``--geometry-file`` only replaces ``[geometry].geometry_file``; it does not
switch ``model = "vmec"`` into imported-geometry mode. For ``model = "vmec"``,
``geometry_file`` remains the generated ``*.eik.nc`` target/cache path.

Python demo
-----------

.. code-block:: python

   import gkx

   # gkx_default_linear.toml is written by the no-argument ``gkx`` run above.
   case = gkx.load("gkx_default_linear.toml")
   result = gkx.solve(
       case, ky_target=0.3, Nl=16, Nm=48, solver="time", fit_signal="phi"
   )

   print(result.gamma, result.omega)  # gamma about 0.093

Arguments left out of ``gkx.solve`` come from the deck's ``[run]``
table; with no ``Nl``/``Nm`` there either it falls back to
``(Nl, Nm) = (12, 24)``.

Tracked comparison tables are available through :mod:`gkx.benchmarking_shared`.

Run from TOML
-------------

.. code-block:: bash

   gkx examples/01_linear_tokamak/case.toml
   python examples/01_linear_tokamak/run.py   # the same case as a scripted k_y scan

Both take under a minute per ``k_y`` on a laptop CPU and reproduce the reference growth rate
and frequency to 2%, and the next larger ``Nm`` to 2%, at ``k_y = 0.2``, 0.3 and 0.4
(:math:`\gamma` 0.0750, 0.0927 and 0.0803; the reference is 0.0750, 0.0930 and
0.0809). ``case_full.toml`` beside them is the literature-resolution deck.

Figure generation
-----------------

The scripts in ``docs/figures/`` draw the README figures; these two redraw
theirs from the JSON data beside them, over the tracked PNGs in
``docs/_static/`` (``git checkout docs/_static`` restores them):

.. code-block:: bash

   python docs/figures/four_code_comparison.py
   python docs/figures/collision_operators.py
