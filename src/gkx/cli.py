"""Command line interface for GKX."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from gkx.workflows.runtime import (
    wout as runtime_wout,
)
from gkx.workflows.runtime.toml import (
    _SET_OVERRIDES,
    extract_set_overrides,
    load_runtime_from_toml,
    load_toml,
)
from gkx._version import __version__
from gkx.compilation_cache import switched_off
from gkx.config import LINEAR_SOLVERS
from gkx.geometry.miller_eik import generate_runtime_miller_eik
from gkx.geometry.vmec_eik import generate_runtime_vmec_eik
from gkx.artifacts.io import write_runtime_linear_artifacts
from gkx.workflows.linear import run_runtime_linear
from gkx.workflows.runtime.commands import (
    attach_preloaded_runtime_config,
    plot_saved_output_command,
    run_runtime_linear_command,
    run_runtime_nonlinear_command,
    scan_runtime_linear_command,
)


# The demo is the first thing most people run, so it reports a number that can
# be checked rather than a fast one that cannot. Its resolution is the cheapest
# that reproduces the tabulated Cyclone reference (src/gkx/data/cyclone_reference_adiabatic.csv)
# to within 2% in gamma and omega at ky = 0.2, 0.3 and 0.4: Nl = 16, Nm = 48 on a
# two-period field line, also within 2% of Nm = 52 (an earlier Nl = 7, Nm = 14 demo
# printed gamma 11% high). dt sits under the estimated CFL bound and 12000 steps
# reach t = 96, past
# the gamma * t_max >= 7 the fitter asks for, so the run emits no warnings.
# tests/validation/physics_gates/test_collision_physics.py pins the agreement with the eigenvalue and with the reference.
DEFAULT_DEMO_SETTINGS: dict[str, float | int | str] = {
    "ky": 0.3,
    "Nl": 16,
    "Nm": 48,
    "solver": "time",
    "method": "rk4",
    "dt": 0.008,
    "steps": 12000,
    "sample_stride": 50,
    "fit_signal": "phi",
}


def default_demo_plot_path() -> Path:
    """Return the figure path: ``<base>.plot.png``, as ``gkx plot`` names it."""

    return Path("gkx_default_linear.plot.png")


def default_demo_artifact_base() -> Path:
    """Return the artifact stem produced by the no-input executable."""

    return Path("gkx_default_linear")


def default_demo_toml_path() -> Path:
    """Return the reproducer path produced by the no-input executable."""

    return Path("gkx_default_linear.toml")


def default_demo_toml_text() -> str:
    """Build the complete runtime TOML used by the educational demo."""

    settings = DEFAULT_DEMO_SETTINGS
    return f"""# Reproducer for the no-input `gkx` demo.
# Run with: gkx gkx_default_linear.toml --progress

[[species]]
name = "ion"
charge = 1.0
mass = 1.0
density = 1.0
temperature = 1.0
tprim = 2.49
fprim = 0.8
nu = 0.0
kinetic = true

[grid]
Nx = 1
Ny = 24
Nz = 24
Lx = 62.8
Ly = 62.8
boundary = "linked"
y0 = 20.0
ntheta = 12
nperiod = 2

[time]
t_max = {float(settings["dt"]) * int(settings["steps"]):.6g}
dt = {settings["dt"]}
method = "{settings["method"]}"
sample_stride = {settings["sample_stride"]}
progress_bar = true

[geometry]
model = "s-alpha"
q = 1.4
s_hat = 0.8
epsilon = 0.18
R0 = 2.77778

[init]
init_field = "density"
init_amp = 1.0e-10
gaussian_init = true
gaussian_width = 0.5

[physics]
linear = true
nonlinear = false
electrostatic = true
electromagnetic = false
adiabatic_electrons = true
tau_e = 1.0
collisions = true
hypercollisions = true

[collisions]
nu_hermite = 1.0
nu_laguerre = 2.0
nu_hyper = 0.0
p_hyper = 4.0
hypercollisions_const = 0.0
hypercollisions_kz = 1.0
damp_ends_widthfrac = 0.125

[normalization]
contract = "cyclone"
diagnostic_norm = "none"

[terms]
streaming = 1.0
mirror = 1.0
curvature = 1.0
gradb = 1.0
diamagnetic = 1.0
collisions = 1.0
hypercollisions = 1.0
end_damping = 1.0
apar = 1.0
bpar = 0.0
nonlinear = 0.0

[run]
ky = {settings["ky"]}
Nl = {settings["Nl"]}
Nm = {settings["Nm"]}
solver = "{settings["solver"]}"
method = "{settings["method"]}"
dt = {settings["dt"]}
steps = {settings["steps"]}
sample_stride = {settings["sample_stride"]}

[fit]
fit_signal = "{settings["fit_signal"]}"
auto_window = true
window_fraction = 0.4
start_fraction = 0.2
min_points = 25
"""


def _status(message: str) -> None:
    print(f"demo: {message}", flush=True)


def _print_intro(toml_path: Path) -> None:
    settings = DEFAULT_DEMO_SETTINGS
    print(
        "gkx: no input given, running the built-in Cyclone ITG demo "
        f"(ky={settings['ky']}, Nl={settings['Nl']}, Nm={settings['Nm']}, "
        f"{settings['method']}, {settings['steps']} steps; about half a minute).",
        flush=True,
    )
    print(f"gkx: input written to {toml_path}", flush=True)


def _write_plot(result: Any, reference: Any) -> Path:
    import matplotlib.pyplot as plt

    from gkx.artifacts.plotting import linear_runtime_panel_figure

    path = default_demo_plot_path()
    fig, _axes = linear_runtime_panel_figure(
        t=result.t,
        signal=result.signal,
        z=result.z,
        eigenfunction=result.eigenfunction,
        gamma=float(result.gamma),
        omega=float(result.omega),
        ky=float(result.ky),
        field_line=result.field_line,
        fit_window=(result.fit_window_tmin, result.fit_window_tmax),
        reference=reference,
        title="GKX Cyclone base case: ITG with adiabatic electrons",
    )
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def run_default_linear_demo(*, show: bool = False) -> int:
    """Run one small runtime case and write its TOML, data, and figure locally."""

    from gkx.benchmarking_shared import load_cyclone_reference

    settings = DEFAULT_DEMO_SETTINGS
    toml_path = default_demo_toml_path()
    toml_path.write_text(default_demo_toml_text(), encoding="utf-8")
    _print_intro(toml_path)
    cfg, raw = load_runtime_from_toml(toml_path)
    fit = dict(raw.get("fit", {}))
    result = run_runtime_linear(
        cfg,
        ky_target=float(settings["ky"]),
        Nl=int(settings["Nl"]),
        Nm=int(settings["Nm"]),
        solver=str(settings["solver"]),
        method=str(settings["method"]),
        dt=float(settings["dt"]),
        steps=int(settings["steps"]),
        sample_stride=int(settings["sample_stride"]),
        fit_signal=str(fit.pop("fit_signal", settings["fit_signal"])),
        show_progress=True,
        status_callback=_status,
        **fit,
    )
    paths = write_runtime_linear_artifacts(default_demo_artifact_base(), result)
    ref = load_cyclone_reference()
    plot_path = _write_plot(result, ref)
    ref_gamma, ref_omega = (
        np.interp(result.ky, ref.ky, y) for y in (ref.gamma, ref.omega)
    )
    print(
        f"\nky = {result.ky:.2f}: gamma = {result.gamma:.4f}, omega = {result.omega:.4f}"
        f" (reference {ref_gamma:.4f}, {ref_omega:.4f})",
        flush=True,
    )
    for path in (*paths.values(), plot_path):
        print(f"saved {path}", flush=True)
    print(f"rerun with: gkx {toml_path} --plot", flush=True)
    if show:
        from gkx.artifacts.plotting import show_saved_figures

        show_saved_figures([plot_path])
    return 0


def _direct_config_shorthand_args(argv: Sequence[str]) -> list[str] | None:
    """Return parser arguments for ``gkx case.toml`` shorthand."""

    return runtime_wout.direct_config_shorthand_args(argv, load_toml_func=load_toml)


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        cfg, data = load_runtime_from_toml(args.config)
    except (ValueError, OSError) as exc:
        print(f"gkx: error: cannot load {args.config}: {exc}", file=sys.stderr)
        return 2

    attach_preloaded_runtime_config(args, cfg, data)
    if (count := getattr(args, "cpu_threads", None)) is not None:  # before JAX starts
        from gkx.parallel.independent import limit_cpu_threads

        limit_cpu_threads(count)  # gkx run never places itself unasked
    if cfg.physics.nonlinear:
        return run_runtime_nonlinear_command(args)
    return run_runtime_linear_command(args)


def _add_quasilinear_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--quasilinear",
        action="store_true",
        help="Compute quasilinear transport diagnostics",
    )
    for flag, kwargs in (
        ("--ql-mode", {"help": "weights or saturated"}),
        ("--ql-saturation-rule", {"help": "none, mixing_length, or lapillonne_2011"}),
        ("--ql-csat", {"type": float, "help": "Saturation-rule calibration constant"}),
        ("--ql-normalization", {"help": "phi_rms, phi_midplane, or field_energy"}),
        ("--ql-output", {"help": "Optional quasilinear output path"}),
    ):
        options: dict[str, Any] = {"type": str, "default": None, **kwargs}
        cmd.add_argument(flag, **options)


def _add_plot_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip the figures a completed run writes beside its output",
    )
    cmd.add_argument(
        "--plot",
        action="store_true",
        help="Also open the figures in a window (they are always saved as PNG)",
    )


def _add_progress_flags(cmd: argparse.ArgumentParser) -> None:
    group = cmd.add_mutually_exclusive_group()
    group.add_argument("--progress", action="store_true", help="Enable progress output")
    group.add_argument(
        "--no-progress", action="store_true", help="Disable progress output"
    )


def _add_diagnostics_flags(cmd: argparse.ArgumentParser) -> None:
    group = cmd.add_mutually_exclusive_group()
    group.add_argument(
        "--diagnostics", action="store_true", help="Enable diagnostics output"
    )
    group.add_argument(
        "--no-diagnostics", action="store_true", help="Disable diagnostics output"
    )


def _add_saturation_flags(cmd: argparse.ArgumentParser) -> None:
    group = cmd.add_mutually_exclusive_group()
    group.add_argument(
        "--until-saturated",
        action="store_true",
        help="Stop once the heat-flux window saturates ([time] run_to = 'saturation')",
    )
    group.add_argument(
        "--no-until-saturated",
        action="store_true",
        help="Always integrate to t_max ([time] run_to = 't_max')",
    )


def _add_common_flags(cmd: argparse.ArgumentParser) -> None:
    """Add the flags ``gkx run`` and ``gkx scan`` share."""

    cmd.add_argument("--config", required=True, help="Path to TOML config")
    cmd.add_argument("--Nl", type=int, default=None)
    cmd.add_argument("--Nm", type=int, default=None)
    cmd.add_argument(
        "--solver", default=None, choices=LINEAR_SOLVERS, help="linear solver"
    )
    cmd.add_argument("--method", type=str, default=None, help="time integrator method")
    cmd.add_argument("--dt", type=float, default=None)
    cmd.add_argument("--steps", type=int, default=None)
    cmd.add_argument("--sample-stride", type=int, default=None)
    cmd.add_argument(
        "--fit-signal", type=str, default=None, help="auto, phi, or density"
    )


def _add_scan_worker_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--batch-ky", action="store_true", help="Integrate all ky in one batch"
    )
    cmd.add_argument(
        "--workers",
        type=int,
        default=None,
        help="Independent ky workers, including quasilinear spectra. Default on a "
        "CPU: one process per last-level-cache domain for a cold scan; else 1",
    )
    cmd.add_argument(
        "--parallel-executor",
        choices=("thread", "process"),
        default=None,
        help="Executor for independent ky workers (default: process on a CPU, else thread).",
    )
    cmd.add_argument(
        "--warm-start",
        dest="warm_start",
        action="store_true",
        default=None,
        help="Seed each ky from its neighbour's converged state (default off).",
    )
    cmd.add_argument(
        "--no-warm-start",
        dest="warm_start",
        action="store_false",
        help="Start every ky from the cold initial condition (the default).",
    )


def _cmd_generate_geometry(args: argparse.Namespace) -> int:
    cfg, _ = load_runtime_from_toml(args.config)
    if args.geometry == "vmec":
        output = generate_runtime_vmec_eik(
            cfg, output_path=args.out, force=bool(args.force)
        )
    elif args.geometry == "miller":
        output = generate_runtime_miller_eik(
            cfg,
            output_path=args.out,
            force=bool(args.force),
        )
    else:  # pragma: no cover - argparse owns the allowed values.
        raise ValueError(f"unknown geometry backend: {args.geometry}")
    print(output)
    return 0


def _cmd_estimate(args: argparse.Namespace) -> int:
    """Print the deterministic minimum-grid estimate for an equilibrium."""

    from gkx.workflows.runtime.wout import (
        estimate_resolution,
        format_estimate_table,
    )

    estimate = estimate_resolution(
        args.equilibrium,
        torflux=args.torflux,
        target_error=args.tier,
        deck_path=args.config,
    )
    print(f"equilibrium: {args.equilibrium}")
    print(format_estimate_table(estimate))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    """Describe a case or a saved result without running anything."""

    import json

    target = Path(args.target)
    if target.suffix.lower() == ".toml":
        from gkx.workflows.runtime.toml import load

        payload = load(target).summary()
    else:
        from gkx.artifacts.plotting import _artifact_base, _sidecar

        # A run whose output path is foo.out.nc writes foo.summary.json.
        summary_path = _sidecar(_artifact_base(target), ".summary.json")
        if not summary_path.exists():
            print(f"gkx: no summary beside {target}", file=sys.stderr)
            return 1
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    print(json.dumps(payload, indent=2, default=str))
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    """Validate a case file and report the first problem in plain language."""

    from gkx.workflows.runtime.toml import load

    try:
        case = load(Path(args.config))
        case.validate()
        eq = case.geometry.vmec_file
        if (
            case.geometry.model in {"vmec", "desc", "gvec"}
            and not Path(str(eq)).exists()
        ):
            raise FileNotFoundError(f"equilibrium file {eq} does not exist")
    except (ValueError, OSError) as exc:
        print(f"gkx: {args.config} is not runnable: {exc}", file=sys.stderr)
        return 1
    print(f"gkx: {args.config} is a valid case")
    return 0


def _add_product_parsers(sub: argparse._SubParsersAction) -> None:
    """Register estimate, inspect and validate."""

    estimate = sub.add_parser(
        "estimate", help="Print the minimum-grid estimate for an equilibrium"
    )
    estimate.add_argument("equilibrium", type=str)
    estimate.add_argument(
        "--tier",
        choices=("preview", "standard", "cautious"),
        default="standard",
    )
    estimate.add_argument("--torflux", type=float, default=None)
    estimate.add_argument(
        "--config", default=None, help="deck whose settings the estimate starts from"
    )
    estimate.set_defaults(func=_cmd_estimate)

    inspect_p = sub.add_parser(
        "inspect", help="Describe a case TOML or a saved result without running it"
    )
    inspect_p.add_argument("target", type=str)
    inspect_p.set_defaults(func=_cmd_inspect)

    doctor = sub.add_parser(
        "doctor", help="Report the environment, devices and parallel defaults"
    )
    doctor.add_argument(
        "config", nargs="?", help="Deck to show the parallel choice for"
    )
    doctor.set_defaults(
        func=lambda args: __import__("gkx.doctor").doctor.main(args.config)
    )

    validate = sub.add_parser("validate", help="Check that a case TOML is runnable")
    validate.add_argument("config", type=str)
    validate.set_defaults(func=_cmd_validate)


def _add_geometry_parser(sub: argparse._SubParsersAction) -> None:
    geometry = sub.add_parser(
        "geometry", help="Generate solver geometry from a runtime TOML configuration"
    )
    backends = geometry.add_subparsers(dest="geometry", required=True)
    for name, help_text in (
        ("vmec", "Generate a VMEC-derived EIK file"),
        ("miller", "Generate a Miller EIK file"),
    ):
        backend = backends.add_parser(name, help=help_text)
        backend.add_argument("--config", required=True, type=Path)
        backend.add_argument("--out", type=Path, default=None)
        backend.add_argument("--force", action="store_true")
        backend.set_defaults(func=_cmd_generate_geometry)


def _cpu_count(text: str) -> int:
    if (count := int(text)) < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {count}")
    return count


def _add_cpu_threads_flag(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--cpu-threads",
        type=_cpu_count,
        default=None,
        help="Keep the JAX CPU backend on N CPUs of this process's mask, largest "
        "cache domain first (Linux); 0 keeps every CPU. Default: the mask as given",
    )


def _add_generic_run_parser(sub: argparse._SubParsersAction) -> None:
    generic_run = sub.add_parser(
        "run",
        help="Run a simulation from a TOML config (auto-detect linear/nonlinear)",
    )
    _add_common_flags(generic_run)
    generic_run.add_argument("--ky", type=float, default=None)
    generic_run.add_argument("--diagnostics-stride", type=int, default=None)
    _add_diagnostics_flags(generic_run)
    _add_saturation_flags(generic_run)
    generic_run.add_argument(
        "--laguerre-mode", type=str, default=None, help="grid or spectral (nonlinear)"
    )
    generic_run.add_argument(
        "--init-file", type=str, default=None, help="Restart/init state (nonlinear)"
    )
    for flag in ("vmec_file", "geometry_file"):
        generic_run.add_argument(
            f"--{flag.replace('_', '-')}",
            type=str,
            default=None,
            help=f"Override [geometry].{flag}",
        )
    generic_run.add_argument(
        "--out", type=str, default=None, help="Optional output path/prefix"
    )
    _add_quasilinear_flags(generic_run)
    _add_progress_flags(generic_run)
    _add_plot_flags(generic_run)
    _add_cpu_threads_flag(generic_run)
    generic_run.set_defaults(func=_cmd_run)


def _add_scan_parser(sub: argparse._SubParsersAction) -> None:
    scan = sub.add_parser("scan", help="Run a ky scan from unified runtime TOML config")
    _add_common_flags(scan)
    scan.add_argument(
        "--ky-values", type=str, default=None, help="Comma-separated ky list"
    )
    _add_scan_worker_flags(scan)
    scan.add_argument(
        "--out", type=str, default=None, help="Optional scan output path/prefix"
    )
    _add_quasilinear_flags(scan)
    _add_progress_flags(scan)
    _add_plot_flags(scan)
    _add_cpu_threads_flag(scan)
    scan.set_defaults(func=scan_runtime_linear_command)


# Path-valued CLI flags (--vmec-file, --geometry-file, --init-file) follow
# shell conventions: relative paths resolve against cwd, ~ expands to $HOME,
# and $VAR is expanded from the environment. See _apply_runtime_path_overrides.
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name if sys.argv else "gkx",
        description="Run, diagnose, and plot GKX simulations.",
        epilog=(
            "Run without arguments for the self-contained linear demo, and a "
            "deck with: %(prog)s deck.toml [any 'run' option]. "
            "Run a VMEC/VMEX equilibrium with: %(prog)s wout_XXX.nc [deck.toml] "
            "[--linear]. "
            "Plot a saved result with: %(prog)s plot OUTPUT_FILE [--out FIGURE.png]."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="cmd")
    # Listed for --help; main() dispatches it before argparse.
    sub.add_parser(
        "plot", help="Plot a saved result: plot OUTPUT_FILE [--out FIGURE.png]"
    )
    _add_generic_run_parser(sub)
    _add_scan_parser(sub)
    _add_geometry_parser(sub)
    _add_product_parsers(sub)

    return parser


def _start_distributed() -> None:
    """Join the other tasks of an ``srun`` or ``mpirun`` step, one process per GPU.

    A plain ``gkx`` in a batch script is one task whatever ``SLURM_NTASKS``
    says and starts nothing. ``GKX_DISTRIBUTED=0`` opts out, and a caller that
    already initialized JAX's distributed runtime keeps its own.
    """
    env = os.environ
    tasks = env.get("SLURM_STEP_NUM_TASKS") or env.get("OMPI_COMM_WORLD_SIZE") or "1"
    if (
        not switched_off(env.get("GKX_DISTRIBUTED"))
        and tasks.isdecimal()
        and int(tasks) > 1
    ):
        import jax

        if not jax.distributed.is_initialized():
            jax.config.update("jax_cpu_collectives_implementation", "gloo")
            # One visible GPU (srun --gpus-per-task=1) is index 0, not SLURM_LOCALID,
            # and NCCL cannot reach the hidden peers by P2P or shared memory.
            visible = env.get("CUDA_VISIBLE_DEVICES", "")
            one = visible != "" and "," not in visible
            if one:
                env.setdefault("NCCL_P2P_DISABLE", "1")
                env.setdefault("NCCL_SHM_DISABLE", "1")
            jax.distributed.initialize(local_device_ids=[0] if one else None)
        if jax.process_index():  # every task runs the solve; the first reports
            sys.stdout = open(os.devnull, "w")


# Removed spellings and what replaces each; main() refuses them with one message.
_REMOVED_SPELLINGS = {
    "run-runtime-linear": "gkx run --config CASE.toml",
    "run-runtime-nonlinear": "gkx run --config CASE.toml",
    "scan-runtime-linear": "gkx scan --config CASE.toml",
    "--plot": "gkx plot OUTPUT_FILE",
    "--vmec": "gkx wout_XXX.nc [deck.toml]",
    "--vmex": "gkx wout_XXX.nc [deck.toml]",
    "--estimate": "gkx estimate wout_XXX.nc [--tier TIER] [--config deck.toml]",
}
# Removed flags that may follow a positional (the rest are only checked first).
_REMOVED_FLAGS = {"--vmec", "--vmex", "--estimate"}


def _refuse_removed_or_missing(argv: list[str], commands: Sequence[str]) -> int | None:
    """Exit 2 naming the replacement of a removed spelling or a missing input file."""

    names = [arg.split("=", 1)[0] for arg in argv]
    for name in names[:1] + [n for n in names[1:] if n in _REMOVED_FLAGS]:
        if name in _REMOVED_SPELLINGS:
            print(
                f"gkx: '{name}' was removed; use {_REMOVED_SPELLINGS[name]}",
                file=sys.stderr,
            )
            return 2
    first = argv[0]
    if first not in commands and not first.startswith("-") and not Path(first).exists():
        print(
            f"gkx: '{first}' is neither a command ({', '.join(commands)}) nor an "
            "existing file",
            file=sys.stderr,
        )
        return 2
    return None


def main() -> int:
    """Run one command. Its ``--set`` overrides end with it: an in-process call
    (a script, a notebook, a test) leaves later deck loads the caller's."""

    outer = _SET_OVERRIDES[:]
    try:
        return _main()
    finally:
        _SET_OVERRIDES[:] = outer


def _main() -> int:
    _start_distributed()  # before any JAX computation
    argv = extract_set_overrides(sys.argv[1:])
    if not argv or argv == ["--plot"]:
        return run_default_linear_demo(show=bool(argv))
    if argv[0] == "plot":
        from gkx.artifacts.plotting import plot_saved_output

        return plot_saved_output_command(argv, plot_saved_output=plot_saved_output)

    parser = build_parser()
    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    commands = list(sub.choices)
    refused = _refuse_removed_or_missing(argv, commands)
    if refused is not None:
        return refused
    if argv[0] == "run" and argv[1:2] and argv[1].endswith(".toml"):
        argv = ["run", "--config", *argv[1:]]  # gkx run case.toml
    try:  # the deck is read here; a bad one is an input mistake, not a crash
        shorthand_args = _direct_config_shorthand_args(argv)
    except (ValueError, OSError) as exc:
        print(f"gkx: error: {exc}", file=sys.stderr)
        return 2
    if shorthand_args is not None:
        args = parser.parse_args(shorthand_args)
        return args.func(args)

    args = parser.parse_args(argv)
    if args.cmd is None:
        return run_default_linear_demo()
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
