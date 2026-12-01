"""Optional differentiable-geometry backend discovery helpers."""

from __future__ import annotations

import importlib
import os
import sys
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp


def _jax_float_dtype() -> Any:
    """Return the active JAX floating dtype for small validation arrays."""

    return jnp.float64 if bool(jax.config.read("jax_enable_x64")) else jnp.float32


@contextmanager
def geometry_precision() -> Iterator[None]:
    """Build geometry in float64, then hand back the caller's JAX precision.

    ``vmex`` and ``booz_xform_jax`` set ``jax_enable_x64`` globally on import.
    Unguarded, the first VMEC geometry of a process left the gyrokinetic solve
    after it in float64 (2.2x slower, twice the memory), and a later process
    that hit the cached geometry ran in float32. Inside this scope geometry is
    always float64, as those packages require; outside it nothing changes.
    """

    previous = bool(jax.config.read("jax_enable_x64"))
    jax.config.update("jax_enable_x64", True)
    try:
        yield
    finally:
        jax.config.update("jax_enable_x64", previous)


def _candidate_paths(env_names: Sequence[str], defaults: Sequence[Path]) -> list[Path]:
    """Return existing backend roots from environment variables and defaults."""

    paths: list[Path] = []
    for name in env_names:
        raw = os.environ.get(name)
        if raw:
            paths.append(Path(os.path.expandvars(raw)).expanduser())
    paths.extend(defaults)

    out: list[Path] = []
    for base in paths:
        for candidate in (base, base / "src"):
            resolved = candidate.resolve(strict=False)
            if resolved.exists() and not any(resolved.samefile(path) for path in out):
                out.append(resolved)
    return out


def _find_importable_module(name: str, paths: Sequence[Path]) -> Any | None:
    """Import a backend module, preferring explicitly configured checkout paths."""

    import sys

    def _module_file(module_name: str) -> Path | None:
        module = sys.modules.get(module_name)
        raw = None if module is None else getattr(module, "__file__", None)
        if raw is None:
            return None
        return Path(str(raw)).resolve(strict=False)

    def _inside_candidates(path: Path | None) -> bool:
        # Compare by file identity, not by string: on a case-insensitive file
        # system VMEX/ and vmex/ name the same checkout.
        if path is None:
            return False
        for parent in path.parents:
            for root in paths:
                try:
                    if parent.samefile(root):
                        return True
                except OSError:
                    continue
        return False

    for path in reversed(paths):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)

    # Prefer explicitly configured/local differentiable-geometry checkouts over
    # globally installed packages. Some editable VMEC checkouts carry example
    # data that the site package does not ship, so importing the site package
    # first can silently disable real validation gates.  Only drop an already
    # imported package when a candidate checkout actually exists: re-importing
    # vmex/booz_xform_jax invalidates their pytree registrations and caches.
    root_name = name.split(".", maxsplit=1)[0]
    root_path = _module_file(root_name)
    if paths and root_path is not None and not _inside_candidates(root_path):
        for module_name in list(sys.modules):
            if module_name == root_name or module_name.startswith(f"{root_name}."):
                sys.modules.pop(module_name, None)

    try:
        return importlib.import_module(name)
    except Exception:
        pass
    return None


def _is_traced(value: Any) -> bool:
    """Return true when host NumPy validation would break JAX tracing."""

    if isinstance(value, jax.core.Tracer):
        return True
    if isinstance(value, (tuple, list)):
        return any(_is_traced(item) for item in value)
    if isinstance(value, Mapping):
        return any(_is_traced(item) for item in value.values())
    return False


def discover_differentiable_geometry_backends() -> dict[str, object]:
    """Discover the optional ``vmex`` and ``booz_xform_jax`` bridge APIs.

    ``vmex`` is normally the installed package; the filesystem fallbacks keep
    working for local checkouts (a ``VMEX`` or ``vmex`` clone directory holds the
    vmex source tree).  The report KEY NAMES intentionally keep the legacy
    ``vmex_*`` spelling: they are string-coupled to frozen validation
    artifacts, and the coordinated identifier rename happens in a later phase.
    """

    repo_parent = Path(__file__).resolve().parents[3].parent
    home = Path.home()
    # Keep the spelling on disk: a case-insensitive file system also opens
    # vmex/ as VMEX/. When both directories exist, vmex comes first, as before
    # the repository was renamed.
    vmec_defaults: list[Path] = []
    for parent in (repo_parent, home, home / "local"):
        try:
            entries = os.listdir(parent)
        except OSError:
            continue
        vmec_defaults.extend(
            parent / name for name in ("vmex", "VMEX") if name in entries
        )
    vmec_paths = _candidate_paths(("GKX_VMEX_PATH", "VMEX_PATH"), vmec_defaults)
    booz_paths = _candidate_paths(
        ("GKX_BOOZ_XFORM_JAX_PATH", "BOOZ_XFORM_JAX_PATH"),
        (
            repo_parent / "booz_xform_jax",
            home / "booz_xform_jax",
            home / "local" / "booz_xform_jax",
        ),
    )
    with geometry_precision():
        vmec = _find_importable_module("vmex", vmec_paths)
        booz = _find_importable_module("booz_xform_jax", booz_paths)
        booz_jax_api = (
            None
            if booz is None
            else _find_importable_module("booz_xform_jax.jax_api", booz_paths)
        )

    # The boundary bridge still targets the retired vmex boundary helpers;
    # vmex does not expose them, so this reports False until that route is
    # ported (gkx.geometry.differentiable).
    vmec_boundary_api = vmec is not None and all(
        hasattr(vmec, name)
        for name in (
            "BoundaryCoeffs",
            "boundary_aspect_ratio",
            "build_helical_basis",
            "make_angle_grid",
            "vmec_mode_table",
        )
    )
    booz_api = (
        booz_jax_api is not None
        and hasattr(booz_jax_api, "prepare_booz_xform_constants_from_inputs")
        and hasattr(booz_jax_api, "booz_xform_from_inputs")
        and hasattr(booz_jax_api, "booz_xform_jax_impl")
    )

    return {
        "vmex_available": vmec is not None,
        "vmex_boundary_api_available": vmec_boundary_api,
        "booz_xform_jax_available": booz is not None,
        "booz_xform_jax_api_available": booz_api,
        "vmex_paths": [str(path) for path in vmec_paths],
        "booz_xform_jax_paths": [str(path) for path in booz_paths],
    }


def _booz_xform_jax_search_paths() -> list[Path]:
    repo_root = Path(__file__).resolve().parents[3]
    raw_paths: list[Path] = []
    for env_name in ("GKX_BOOZ_XFORM_JAX_PATH", "BOOZ_XFORM_JAX_PATH"):
        raw = os.environ.get(env_name)
        if raw:
            raw_paths.append(Path(os.path.expandvars(raw)).expanduser())
    raw_paths.append(repo_root.parent / "booz_xform_jax")

    search_paths: list[Path] = []
    seen: set[Path] = set()
    for base in raw_paths:
        for candidate in (base, base / "src"):
            resolved = candidate.resolve(strict=False)
            if resolved in seen or not resolved.exists():
                continue
            seen.add(resolved)
            search_paths.append(resolved)
    return search_paths


def _import_module_with_search_paths(
    name: str, search_paths: list[Path], *, required_attr: str | None = None
) -> Any:
    def _valid(module: Any) -> bool:
        return required_attr is None or hasattr(module, required_attr)

    try:
        module = importlib.import_module(name)
        if _valid(module):
            return module
    except Exception:
        pass

    for path in search_paths:
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
        cached = sys.modules.get(name)
        if cached is not None and not _valid(cached):
            del sys.modules[name]
        try:
            module = importlib.import_module(name)
            if _valid(module):
                return module
        except Exception:
            continue
    raise ImportError(name)


def _import_booz_xform_jax_backend() -> Any:
    search_paths = _booz_xform_jax_search_paths()
    return _import_module_with_search_paths(
        "booz_xform_jax", search_paths, required_attr="Booz_xform"
    )


def _import_booz_xform_backend() -> Any:
    module = importlib.import_module("booz_xform")
    if not hasattr(module, "Booz_xform"):
        raise ImportError("booz_xform backend does not expose Booz_xform")
    return module


def _import_booz_backend(preferred: str | None = None) -> Any:
    choice = (preferred or os.environ.get("GKX_BOOZ_BACKEND", "auto")).strip().lower()
    aliases = {
        "auto": "auto",
        "booz_xform_jax": "booz_xform_jax",
        "jax": "booz_xform_jax",
        "booz_xform": "booz_xform",
        "fortran": "booz_xform",
    }
    if choice not in aliases:
        raise ValueError(
            "GKX_BOOZ_BACKEND must be one of "
            "auto, booz_xform_jax, jax, booz_xform, or fortran"
        )
    choice = aliases[choice]
    if choice == "booz_xform_jax":
        return _import_booz_xform_jax_backend()
    if choice == "booz_xform":
        return _import_booz_xform_backend()

    try:
        return _import_booz_xform_jax_backend()
    except Exception:
        pass
    try:
        return _import_booz_xform_backend()
    except Exception as exc:
        raise ImportError("booz_xform_jax/booz_xform backend unavailable") from exc


def _booz_read_wout_square_layout_failure(exc: BaseException) -> bool:
    message = str(exc)
    return (
        isinstance(exc, ValueError)
        and "rmnc0 has unexpected shape" in message
        and "one dimension must equal ns=" in message
    )


def _new_booz_object(backend: Any, vmec_fname: str) -> Any:
    booz_obj = backend.Booz_xform()
    booz_obj.verbose = 0
    booz_obj.read_wout(str(vmec_fname))
    return booz_obj


# ---------------------------------------------------------------------------
# Public availability check
# ---------------------------------------------------------------------------


def internal_vmec_backend_available() -> bool:
    """Return True when the internal VMEC backend dependencies are present."""

    try:
        import jax  # noqa: F401
        import jax.numpy as jnp  # noqa: F401
    except Exception:
        return False

    try:
        _import_booz_backend()
        return True
    except Exception:
        return False


__all__ = [
    "geometry_precision",
    "_booz_xform_jax_search_paths",
    "_import_module_with_search_paths",
    "_import_booz_xform_jax_backend",
    "_import_booz_xform_backend",
    "_import_booz_backend",
    "_booz_read_wout_square_layout_failure",
    "_new_booz_object",
    "internal_vmec_backend_available",
    "_candidate_paths",
    "_find_importable_module",
    "_is_traced",
    "_jax_float_dtype",
    "discover_differentiable_geometry_backends",
]
