"""TOML-based input helpers for the executable and driver scripts."""

from __future__ import annotations

import dataclasses
import difflib
from dataclasses import is_dataclass, replace
from typing import Any, Callable, Sequence, cast
import os
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib  # type: ignore[import-not-found,no-redef]
from gkx.config import (
    DECK_CHOICES,
    LINEAR_METHODS,
    NONLINEAR_METHODS,
    FIT_KEYS,
    RETIRED_METHODS,
    method_error,
    Case,
    RuntimeCollisionConfig,
    RuntimeConfig,
    RuntimeExpertConfig,
    RuntimeNormalizationConfig,
    RuntimeOutputConfig,
    RuntimeParallelConfig,
    RuntimePhysicsConfig,
    RuntimeQuasilinearConfig,
    RuntimeRunConfig,
    RuntimeSpeciesConfig,
    RuntimeTermsConfig,
)


# Leading bytes of the binary formats a user is most likely to hand the CLI by
# mistake, mapped to what that file actually is.
_BINARY_SIGNATURES: tuple[tuple[bytes, str], ...] = (
    (b"CDF\x01", "a NetCDF classic file"),
    (b"CDF\x02", "a NetCDF 64-bit-offset file"),
    (b"\x89HDF\r\n\x1a\n", "an HDF5 file, which is what NetCDF-4 uses"),
    (b"PK\x03\x04", "a zip archive"),
    (b"\x93NUMPY", "a NumPy array file"),
)


def describe_binary_input(path: Path) -> str | None:
    """Return what ``path`` actually is when it is not text, else ``None``."""

    try:
        with path.open("rb") as handle:
            head = handle.read(8)
    except OSError:
        return None
    for signature, description in _BINARY_SIGNATURES:
        if head.startswith(signature):
            return description
    return None


_SET_OVERRIDES: list[str] = []


def extract_set_overrides(argv: Sequence[str]) -> list[str]:
    """Remove ``--set section.key=value`` pairs from ``argv``; later loads apply them."""

    rest: list[str] = []
    _SET_OVERRIDES.clear()
    items = iter(argv)
    for arg in items:
        if arg == "--set":
            _SET_OVERRIDES.append(next(items, ""))
        elif arg.startswith("--set="):
            _SET_OVERRIDES.append(arg[6:])
        else:
            rest.append(arg)
    return rest


def _apply_set_overrides(data: dict) -> dict:
    for item in _SET_OVERRIDES:
        key, eq, text = item.partition("=")
        if not eq or not key.strip():
            raise ValueError(f"--set expects section.key=value, got {item!r}")
        try:  # TOML syntax (numbers, booleans, lists); anything else is a string
            value = tomllib.loads(f"v = {text}")["v"]
        except tomllib.TOMLDecodeError:
            try:  # "100." and ".5" are floats to Python and strings to TOML
                value = float(text)
            except ValueError:
                value = text
        *tables, leaf = key.strip().split(".")
        node = data
        for name in tables:
            node = node.setdefault(name, {})
            if not isinstance(node, dict):
                raise ValueError(f"--set {key}: {name!r} is not a TOML table")
        node[leaf] = value
    return data


def load_toml(path: str | Path) -> dict:
    """Load TOML, naming common binary formats instead of reporting byte offsets."""

    path = Path(path)
    try:
        with path.open("rb") as f:
            return _apply_set_overrides(tomllib.load(f))
    except UnicodeDecodeError as exc:
        binary = describe_binary_input(path)
        if binary is not None:
            raise ValueError(
                f"{path} is {binary}, not a TOML input file. If this is a VMEC "
                "equilibrium, it was not recognised as one: check that it "
                "carries the wout variables (rmnc, zmns, xm, xn)."
            ) from exc
        raise ValueError(
            f"{path} is not valid UTF-8, so it cannot be a TOML input file."
        ) from exc
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path} is not valid TOML: {exc}") from exc


def _drop_format_marker(data: dict[str, Any]) -> None:
    """Accept the ``schema_version = 1`` line older decks carry; refuse others."""

    marker = data.pop("schema_version", 1)
    if isinstance(marker, bool) or marker != 1:
        raise ValueError(
            "this deck uses a different input format from this GKX version: "
            "remove its version line and check the keys against docs/inputs.rst"
        )


# Removed deck keys (section, key) and values (section, key, value), and what
# replaces each. The unknown-key and unknown-value checks would refuse them too;
# this table only names the replacement in the error.
_DIFFRAX = 'the Diffrax integrators are gone: method = "rk2", "rk3", "rk4" or "sspx3"'
_UNREAD = "no code read it: delete it"
_REMOVED_KEYS: dict[tuple[str, ...], str] = {
    **{("time", key): _DIFFRAX for key in ("use_diffrax", "diffrax_solver")},
    ("time", "diffrax_adaptive"): "fixed_dt = false (nonlinear adaptive step)",
    **{("time", key): "dt" for key in ("diffrax_rtol", "diffrax_atol")},
    ("time", "diffrax_max_steps"): "t_max / dt",
    ("physics", "tau_fac"): "[physics] tau_e",
    ("collisions", "damp_ends_amp"): "[time] damp_ends_rate, a rate",
    ("collisions", "damp_ends_scale_by_dt"): "[time] damp_ends_rate, a rate",
    ("damping_reference", "*"): "[time] damp_ends_rate",
    **{
        key: _UNREAD
        for key in (
            ("geometry", "geometry_helper_python"),
            ("geometry", "geometry_helper_repo"),
            ("physics", "z_ion"),
            ("expert", "dealias_kz"),
            ("time", "save_state"),
            ("parallel", "profile"),
            ("quasilinear", "species"),
            ("quasilinear", "delta_ky"),
            ("quasilinear", "write_spectrum"),
        )
    },
    **{
        ("parallel", "strategy", value): 'strategy = "batch" (it ran one serial worker)'
        for value in ("device_batch", "pmap", "pjit")
    },
    **{
        ("parallel", "backend", value): "the linear Hermite routes were removed: "
        'backend = "auto", "thread" or "process"'
        for value in (
            "electrostatic_species_hermite electrostatic_species "
            "linear_electrostatic_species streaming_only linear_streaming_only "
            "streaming_electrostatic linear_streaming_electrostatic "
            "electrostatic_linear_slices linear_electrostatic_slices"
        ).split()
    },
}


def _refuse_removed_keys(data: dict[str, Any]) -> None:
    """Raise on removed deck keys, naming what replaces each."""

    gone = [
        f"[{section}]{'' if key == '*' else ' ' + ' = '.join([key, *map(repr, value)])}"
        f" ({why})"
        for (section, key, *value), why in _REMOVED_KEYS.items()
        if isinstance(table := data.get(section), dict)
        and (key == "*" or (key in table and value in ([], [table[key]])))
    ]
    if gone:
        raise ValueError("removed deck key(s): " + "; ".join(gone))


def _normalize_choices(data: dict[str, Any]) -> None:
    """Normalize every enumerated deck option in place and refuse unknown values."""

    for (section, key), (choices, sep) in DECK_CHOICES.items():
        table = data.get(section)
        if not isinstance(table, dict) or table.get(key) is None:
            continue
        raw = table[key]
        values = []
        for item in raw if isinstance(raw, list) else [raw]:
            value = str(item).strip().lower()
            if sep is not None:
                value = value.replace("_" if sep == "-" else "-", sep)
            if value not in choices:
                if key == "method" and value in RETIRED_METHODS:
                    raise method_error(value, choices)
                raise ValueError(
                    f"[{section}] {key} = {item!r} is not one of: "
                    + ", ".join(repr(c) for c in choices)
                )
            values.append(value)
        table[key] = values if isinstance(raw, list) else values[0]
    nonlinear = bool((data.get("physics") or {}).get("nonlinear", False))
    route = NONLINEAR_METHODS if nonlinear else LINEAR_METHODS
    for section in ("time", "run"):
        method = (data.get(section) or {}).get("method")
        if (
            method is not None
            and method not in route
            and (section, method) != ("run", "auto")
        ):
            kind = "nonlinear" if nonlinear else "linear"
            raise ValueError(
                f"[{section}] method = {method!r} does not run on a {kind} deck; "
                f"use one of: {', '.join(sorted(route))}"
            )


def resolve_runtime_path(value: str | None, *, base_dir: Path) -> str | None:
    """Expand a config path and resolve it relative to ``base_dir``."""
    if value is None:
        return None
    expanded = os.path.expanduser(os.path.expandvars(value))
    if "$" in expanded:
        return value
    path = Path(expanded)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    else:
        path = path.resolve()
    return str(path)


# Top-level tables and keys a runtime deck may carry. Anything else is a typo
# (``[collision]``) that would otherwise be dropped without a word.
RUNTIME_TOML_SECTIONS = frozenset(
    {
        "species",
        "grid",
        "time",
        "geometry",
        "init",
        "physics",
        "collisions",
        "normalization",
        "terms",
        "expert",
        "output",
        "quasilinear",
        "parallel",
        "run",
        "scan",
        "fit",
    }
)


# Keys the command and case owners read from ``[run]`` and ``[scan]``.
RUNTIME_RUN_KEYS = frozenset(
    {
        "ky",
        "kx",
        "Nl",
        "Nm",
        "mu_vperp_max",
        "solver",
        "method",
        "dt",
        "steps",
        "sample_stride",
        "fit_signal",
        "diagnostics",
        "laguerre_mode",
    }
)
RUNTIME_SCAN_KEYS = frozenset(
    {
        "ky",
        "Nl",
        "Nm",
        "solver",
        "method",
        "dt",
        "steps",
        "sample_stride",
        "fit_signal",
        "warm_start",
    }
)


def reject_unknown_keys(section: str, keys: Any, allowed: Any) -> None:
    """Raise on deck keys no owner reads, naming the closest valid spelling."""

    unknown = sorted(set(keys) - set(allowed))
    if not unknown:
        return
    hints = []
    for key in unknown:
        match = difflib.get_close_matches(key, allowed, n=1, cutoff=0.5)
        if not match:
            folded = {name.lower(): name for name in allowed}
            match = [folded[key.lower()]] if key.lower() in folded else []
        hints.append(f"{key!r}" + (f" (did you mean {match[0]!r}?)" if match else ""))
    raise ValueError(
        f"{section}: unknown key(s) {', '.join(hints)}; a misspelled key would "
        "otherwise run with the default value. Valid keys: "
        + ", ".join(sorted(allowed))
    )


def _merge_dataclass(base: Any, overrides: dict | None, section: str = "[deck]") -> Any:
    """Recursively merge a dict into a dataclass, returning a new instance."""

    if overrides is None:
        return base
    if not is_dataclass(base) or isinstance(base, type):
        raise TypeError("base must be a dataclass instance")
    reject_unknown_keys(
        section,
        overrides,
        base.__dataclass_fields__,  # type: ignore[attr-defined]
    )
    updates = {}
    for field in base.__dataclass_fields__.values():  # type: ignore[attr-defined]
        name = field.name
        if name not in overrides:
            continue
        value = overrides[name]
        if value is None:
            continue
        current = getattr(base, name)
        if is_dataclass(current) and isinstance(value, dict):
            updates[name] = _merge_dataclass(current, value, f"{section}.{name}")
        else:
            updates[name] = value
    return cast(Any, replace(base, **updates))


def _normalize_geometry_overrides(overrides: dict | None) -> dict | None:
    """Return the deck's geometry overrides."""

    if not isinstance(overrides, dict):
        return overrides
    out = dict(overrides)
    path = out.pop("equilibrium_file", None)
    if path is not None:
        if out.get("vmec_file"):
            raise ValueError(
                "set geometry.equilibrium_file or geometry.vmec_file, not both"
            )
        out["vmec_file"] = path
        if "model" not in out:
            out["model"] = equilibrium_model(str(path))
    return out


def equilibrium_model(path: str) -> str:
    """Geometry model of an equilibrium file: VMEC ``.nc``, DESC ``.h5``, GVEC ``.dat``."""

    models = {".nc": "vmec", ".h5": "desc", ".hdf5": "desc", ".dat": "gvec"}
    model = models.get(Path(path).suffix.lower())
    if model is None:
        raise ValueError(
            f"cannot tell the equilibrium format of {path}: expected a VMEC wout (.nc), "
            "a DESC output (.h5) or a GVEC state (.dat); set geometry.model"
        )
    return model


_IMEX_BETA_MAX = 3.0e-4  # electromagnetic threshold for automatic IMEX selection


def _default_nonlinear_stepper(physics: Any) -> str:
    """Stepper of a nonlinear deck with no ``dt`` and no ``method``.

    Kinetic electrons beside kinetic ions at low beta: adaptive ``imex-ark3`` (the
    electron streaming CFL is gone; falls back to ``rk4-pi`` where the factor check
    refuses it). With Boltzmann ions the electrons set every time scale, nothing is
    stiff against them, and the chain factor grows with the linked chain length.
    Everything else: ``auto``, which the run resolves to ``lawson-rk4-pi`` where the drift
    is most of the linear CFL bound and to ``rk4-pi`` elsewhere (about 2x fewer steps than
    ``rk4`` + CFL).
    """

    ph = physics if isinstance(physics, dict) else {}
    kinetic_electrons = not ph.get("adiabatic_electrons", True)
    kinetic_electrons &= not ph.get("adiabatic_ions", False)
    return (
        "imex-ark3"
        if kinetic_electrons and float(ph.get("beta", 0.0)) <= _IMEX_BETA_MAX
        else "auto"
    )


def _normalize_time_overrides(
    overrides: Any, physics: Any = None
) -> dict[str, Any] | None:
    """Pair the integrator with the step policy when the deck chose no step.

    ``ExplicitTimeConfig.dt`` requires a user-selected step; ``TimeConfig.dt``
    supplies a default. A deck with an explicit ``dt`` keeps fixed stepping
    unless it requests adaptation. A deck that omits ``dt`` uses CFL-controlled
    RK4, so the dataclass default cannot silently become an unstable fixed step.
    Adaptive RK2 is avoided because it grows undamped streaming modes.
    """

    raw = dict(overrides) if isinstance(overrides, dict) else {}
    if "dt" in raw and raw.setdefault("fixed_dt", True):
        raw.setdefault("method", "rk2")
        return raw
    # No step was chosen: hand the step to the CFL controller and give it the
    # scheme that makes the controller's step cheapest. An explicit ``method``
    # or ``fixed_dt`` in the deck still wins.
    raw.setdefault("fixed_dt", False)
    nonlinear = isinstance(physics, dict) and bool(physics.get("nonlinear", False))
    raw.setdefault(
        "method", _default_nonlinear_stepper(physics) if nonlinear else "rk4"
    )
    return raw


def _runtime_base_config(data: dict[str, Any]) -> RuntimeConfig:
    """Return a runtime config after applying common dataclass sections."""

    cfg = RuntimeConfig()
    sections = {
        "grid": data.get("grid"),
        "time": _normalize_time_overrides(data.get("time"), data.get("physics")),
        "geometry": _normalize_geometry_overrides(data.get("geometry")),
        "init": data.get("init"),
    }
    for name, overrides in sections.items():
        cfg = replace(
            cfg, **{name: _merge_dataclass(getattr(cfg, name), overrides, f"[{name}]")}
        )
    return cfg


def _replace_runtime_section(
    cfg: RuntimeConfig,
    data: dict[str, Any],
    key: str,
    constructor: Callable[..., Any],
) -> RuntimeConfig:
    """Replace one runtime section when the TOML section is present."""

    raw = data.get(key)
    if not isinstance(raw, dict):
        return cfg
    return cast(RuntimeConfig, replace(cfg, **{key: constructor(**raw)}))


def _apply_runtime_section_overrides(
    cfg: RuntimeConfig,
    data: dict[str, Any],
) -> RuntimeConfig:
    """Apply non-nested runtime config sections from TOML data."""

    section_constructors: tuple[tuple[str, Callable[..., Any]], ...] = (
        ("physics", RuntimePhysicsConfig),
        ("collisions", RuntimeCollisionConfig),
        ("normalization", RuntimeNormalizationConfig),
        ("terms", RuntimeTermsConfig),
        ("expert", RuntimeExpertConfig),
        ("output", RuntimeOutputConfig),
        ("quasilinear", RuntimeQuasilinearConfig),
        ("parallel", RuntimeParallelConfig),
    )
    for key, constructor in section_constructors:
        cfg = _replace_runtime_section(cfg, data, key, constructor)
    return cfg


def _runtime_species_from_toml(
    species_raw: Any,
) -> tuple[RuntimeSpeciesConfig, ...] | None:
    """Parse optional ``[[species]]`` runtime entries."""

    if species_raw is None:
        return None
    if not isinstance(species_raw, list):
        raise TypeError("[[species]] entries must be provided as an array of tables")
    species: list[RuntimeSpeciesConfig] = []
    for item in species_raw:
        if not isinstance(item, dict):
            raise TypeError("Each [[species]] entry must be a table")
        reject_unknown_keys(
            f"[[species]] {item.get('name', len(species))!r}",
            item,
            RuntimeSpeciesConfig.__dataclass_fields__,
        )
        species.append(RuntimeSpeciesConfig(**item))
    return tuple(species) if species else None


def _resolve_runtime_config_paths(
    cfg: RuntimeConfig, *, base_dir: Path
) -> RuntimeConfig:
    """Resolve every path-valued runtime field against the TOML directory."""

    return replace(
        cfg,
        source_dir=str(base_dir),
        geometry=replace(
            cfg.geometry,
            vmec_file=resolve_runtime_path(cfg.geometry.vmec_file, base_dir=base_dir),
            geometry_file=resolve_runtime_path(
                cfg.geometry.geometry_file,
                base_dir=base_dir,
            ),
        ),
        init=replace(
            cfg.init,
            init_file=resolve_runtime_path(cfg.init.init_file, base_dir=base_dir),
        ),
        output=replace(
            cfg.output,
            path=resolve_runtime_path(cfg.output.path, base_dir=base_dir),
            restart_to_file=resolve_runtime_path(
                cfg.output.restart_to_file,
                base_dir=base_dir,
            ),
            restart_from_file=resolve_runtime_path(
                cfg.output.restart_from_file,
                base_dir=base_dir,
            ),
        ),
        quasilinear=replace(
            cfg.quasilinear,
            output_path=resolve_runtime_path(
                cfg.quasilinear.output_path,
                base_dir=base_dir,
            ),
        ),
    )


def load_runtime_from_toml(path: str | Path) -> tuple[RuntimeConfig, dict]:
    """Load unified runtime config from TOML, returning ``(cfg, data)``."""

    path = Path(path)
    data = load_toml(path)
    _drop_format_marker(data)
    _refuse_removed_keys(data)
    reject_unknown_keys(str(path), data, RUNTIME_TOML_SECTIONS)
    _normalize_choices(data)
    for name, allowed in (("run", RUNTIME_RUN_KEYS), ("scan", RUNTIME_SCAN_KEYS)):
        if isinstance(data.get(name), dict):
            reject_unknown_keys(f"[{name}]", data[name], allowed)
    base_dir = path.resolve().parent
    cfg = _apply_runtime_section_overrides(_runtime_base_config(data), data)
    species = _runtime_species_from_toml(data.get("species"))
    if species is not None:
        cfg = replace(cfg, species=species)
    run = _runtime_run_from_toml(data.get("run"))
    if run is not None:
        cfg = replace(cfg, run=run)
    if isinstance(data.get("fit"), dict):
        reject_unknown_keys("[fit]", data["fit"], FIT_KEYS)
        cfg = replace(cfg, fit=tuple(sorted(data["fit"].items())))
    return _resolve_runtime_config_paths(cfg, base_dir=base_dir), data


def _runtime_run_from_toml(section: Any) -> RuntimeRunConfig | None:
    """Read the deck's ``[run]`` selections, or ``None`` when it has none.

    Only the keys the runtime itself resolves are carried. Anything else in the
    table belongs to a subcommand's own parser and is left where it is.
    """

    if not isinstance(section, dict):
        return None
    fields = {f.name for f in dataclasses.fields(RuntimeRunConfig)}
    present = {key: section[key] for key in fields if section.get(key) is not None}
    if not present:
        return None
    return RuntimeRunConfig(**present)


def load(path: str | Path) -> Case:
    """Load a resolved immutable GKX case from TOML."""
    return load_runtime_from_toml(path)[0]
