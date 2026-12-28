"""vmex (VMEC-in-JAX) to Boozer equal-arc core-profile bridge."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import importlib
from importlib import resources as importlib_resources
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import jax
import jax.numpy as jnp
import numpy as np

from gkx.geometry.analytic import _float_or_traced
from gkx.geometry.backend_discovery import _is_traced
from gkx.geometry.core import FluxTubeGeometryData
from gkx.geometry.flux_tube_contract import flux_tube_geometry_from_mapping
from gkx.geometry.numerics import (
    _boozer_half_mesh_s_grid,
    _effective_shat,
    _equal_arc_angles,
    _evaluate_boozer_cosine_series_on_field_line,
    _flux_labels,
    _interp_radial,
    _radial_derivative_array,
    _radial_derivative_profile,
)
from gkx.geometry.vmec_boozer_derivatives import (
    boozer_cartesian_derivatives,
    boozer_coordinate_gradients,
    boozer_pfirsch_schluter_beta,
    evaluate_boozer_field_line_derivatives,
    RawDriftProfiles,
    boozer_pressure_gradient,
    raw_drift_profiles,
)


_VMEC_BOOZER_PARITY_MIN_MODE_COUNT = 21


def _grid_mode_limits(ntheta1: int, nzeta: int) -> tuple[int, int]:
    """Return the ``(m_max, n_max)`` grid-representable Fourier cutoffs.

    ``vmex.core.boozer_tables.boozer_input_tables`` projects every surface on
    the grid-representable modes ``m = 0..ntheta1//2 - 1`` and
    ``n = -(nzeta//2 - 1)..nzeta//2 - 1`` (single mode set, wout ordering).
    The cached constants below must reproduce exactly that mode table.
    """

    return max(int(ntheta1) // 2 - 1, 0), max(int(nzeta) // 2 - 1, 0)


@lru_cache(maxsize=32)
def _cached_booz_xform_constants(
    *,
    nfp: int,
    ntheta1: int,
    nzeta: int,
    mboz: int,
    nboz: int,
    asym: bool,
) -> tuple[Any, Any]:
    """Prepare Boozer constants outside traced vmex residual callbacks.

    The mode table matches the single grid-representable mode set emitted by
    ``vmex.core.boozer_tables.boozer_input_tables`` (``xn`` carries ``nfp``;
    ``xm_nyq``/``xn_nyq`` equal ``xm``/``xn`` because the traceable tables
    project ``|B|`` and R/Z/lambda on one mode set).
    """

    fourier_mod = importlib.import_module("vmex.core.fourier")
    bx = importlib.import_module("booz_xform_jax.jax_api")
    m_max, n_max = _grid_mode_limits(int(ntheta1), int(nzeta))
    modes = fourier_mod.mode_table(m_max + 1, n_max)
    xm = np.asarray(modes.m, dtype=np.int32)
    xn = np.asarray(modes.n * int(nfp), dtype=np.int32)
    # Concrete also when the first call is inside a trace: the cache must never
    # keep a tracer, and the mode table has to be static.
    with jax.ensure_compile_time_eval():
        return bx.prepare_booz_xform_constants(
            nfp=int(nfp),
            mboz=int(mboz),
            nboz=int(nboz),
            asym=bool(asym),
            xm=xm,
            xn=xn,
            xm_nyq=xm,
            xn_nyq=xn,
        )


def _import_vmex_boozer_modules() -> tuple[Any, Any]:
    """Import the vmex Boozer-tables seam and the booz_xform_jax API."""

    try:
        boozer_tables_mod = importlib.import_module("vmex.core.boozer_tables")
        bx = importlib.import_module("booz_xform_jax.jax_api")
    except Exception as exc:  # pragma: no cover - environment-dependent
        raise RuntimeError(
            "vmex and booz_xform_jax are required for the VMEC/Boozer bridge"
        ) from exc
    return boozer_tables_mod, bx


def resolve_vmex_case_input_path(case_name: str) -> Path:
    """Resolve a case name (path, vmex packaged resource, or tracked example).

    Accepts an existing filesystem path, a ``vmex.resources/input.<name>``
    resource (e.g. ``nfp4_QH_warm_start``), or ``examples/vmec/input.<name>``.
    """

    direct = Path(str(case_name)).expanduser()
    if direct.is_file():
        return direct.resolve()
    name = str(case_name).removeprefix("input.")
    try:
        packaged_dir: Any = importlib_resources.files("vmex.resources")
    except ModuleNotFoundError:  # pragma: no cover - vmex resources unavailable
        packaged_dir = Path("/nonexistent")
    repo_examples = Path(__file__).resolve().parents[3] / "examples" / "vmec"
    for candidate_dir in (packaged_dir, repo_examples):
        candidate = candidate_dir / f"input.{name}"
        if candidate.is_file():
            return Path(str(candidate)).resolve()
    known = {
        str(entry.name).removeprefix("input.")
        for candidate_dir in (packaged_dir, repo_examples)
        if candidate_dir.is_dir()
        for entry in candidate_dir.iterdir()
        if str(entry.name).startswith("input.")
    }
    raise ValueError(
        f"unknown VMEC/Boozer case {case_name!r}; pass an input-file path or one of: "
        + ", ".join(sorted(known))
    )


@lru_cache(maxsize=8)
def _load_solved_vmex_case_cached(input_path: str) -> tuple[Any, Any, Any, Any]:
    """Parse and converge one VMEC input file (cached; solves are expensive)."""

    _import_vmex_boozer_modules()
    vmex = importlib.import_module("vmex")
    eq = vmex.optimize.solve_equilibrium(vmex.VmecInput.from_file(input_path))
    return eq.inp, eq.state, eq.runtime, eq.wout


def load_solved_vmex_case(case_name: str) -> tuple[Any, Any, Any, Any]:
    """Solve a named VMEC case with vmex; return ``(inp, state, runtime, wout)``.

    The canonical loader for in-memory differentiable VMEC/Boozer geometry:
    the parsed :class:`vmex.VmecInput`, the converged spectral state, the
    matching solver runtime, and the host-NumPy wout dataset.
    """

    return _load_solved_vmex_case_cached(str(resolve_vmex_case_input_path(case_name)))


@dataclass(frozen=True)
class _BoozXformInputs:
    """Duck-typed half-mesh input bundle for ``booz_xform_jax.jax_api``."""

    rmnc: jnp.ndarray
    zmns: jnp.ndarray
    lmns: jnp.ndarray
    bmnc: jnp.ndarray
    bsubumnc: jnp.ndarray
    bsubvmnc: jnp.ndarray
    iota: jnp.ndarray
    xm: np.ndarray
    xn: np.ndarray
    xm_nyq: np.ndarray
    xn_nyq: np.ndarray
    nfp: int
    bmns: Any = None


@dataclass(frozen=True)
class _BoozerCoreRequest:
    ntheta: int
    mboz: int
    nboz: int
    base_Rcos: jnp.ndarray
    ns_full: int
    surface_index: int
    torflux: float
    npol: int = 1
    flux: np.ndarray | None = None  # full-mesh flux labels, None where uniform


@dataclass(frozen=True)
class _ReferenceScales:
    length: Any
    magnetic_field: Any
    edge_toroidal_flux_over_2pi: Any


@dataclass(frozen=True)
class _BoozerRadialProfiles:
    bmnc_b: jnp.ndarray
    rmnc_b: jnp.ndarray
    zmns_b: jnp.ndarray
    numns_b: jnp.ndarray
    d_bmnc_b_d_s: jnp.ndarray
    d_rmnc_b_d_s: jnp.ndarray
    d_zmns_b_d_s: jnp.ndarray
    d_numns_b_d_s: jnp.ndarray
    iota: jnp.ndarray
    d_iota_ds: jnp.ndarray
    iota_safe: jnp.ndarray
    s_hat: jnp.ndarray
    boozer_i: jnp.ndarray
    boozer_g: jnp.ndarray
    d_pressure_ds: jnp.ndarray
    gmnc_b: jnp.ndarray | None = None


@dataclass(frozen=True)
class _EqualArcFieldLine:
    theta_closed: jnp.ndarray  # Boozer angles equally spaced in arc length
    theta_uniform_closed: jnp.ndarray
    truncation: jnp.ndarray
    theta: jnp.ndarray
    mod_b_safe: jnp.ndarray
    sqrt_g_booz: jnp.ndarray
    gradpar_eqarc: jnp.ndarray
    gradpar: jnp.ndarray
    bmag: jnp.ndarray
    bmag_safe: jnp.ndarray
    bgrad: jnp.ndarray
    jacobian: jnp.ndarray


@dataclass(frozen=True)
class _MetricDriftProfiles:
    gds2: jnp.ndarray
    gds21: jnp.ndarray
    gds22: jnp.ndarray
    grho: jnp.ndarray
    cvdrift: jnp.ndarray
    gbdrift: jnp.ndarray
    cvdrift0: jnp.ndarray
    gbdrift0: jnp.ndarray


@dataclass(frozen=True)
class _MetricDifferentialState:
    spectral: Any
    etf: jnp.ndarray
    etf_safe: jnp.ndarray
    eps: jnp.ndarray
    g_sup_psi_psi_safe: jnp.ndarray
    shear_phase: jnp.ndarray
    local_shear_l1: jnp.ndarray
    metric_bmag_sq: jnp.ndarray
    beta_b: jnp.ndarray | None = None


@dataclass(frozen=True)
class _RawMetricProfiles:
    gds2: jnp.ndarray
    gds21: jnp.ndarray
    gds22: jnp.ndarray
    grho: jnp.ndarray


def _resolve_boozer_core_request(
    state: Any,
    *,
    surface_index: int | None,
    torflux: float | None,
    ntheta: int,
    mboz: int,
    nboz: int,
    surface_stencil_width: int | None,
    npol: int = 1,
) -> _BoozerCoreRequest:
    ntheta_int = int(ntheta)
    if ntheta_int < 4:
        raise ValueError("ntheta must be >= 4")
    mboz_int = int(mboz)
    nboz_int = int(nboz)
    if (
        mboz_int < _VMEC_BOOZER_PARITY_MIN_MODE_COUNT
        or nboz_int < _VMEC_BOOZER_PARITY_MIN_MODE_COUNT
    ):
        raise ValueError(
            "mboz and nboz must both be >= "
            f"{_VMEC_BOOZER_PARITY_MIN_MODE_COUNT} for VMEC/Boozer parity gates"
        )

    base_Rcos = jnp.asarray(state.R_cos)
    if base_Rcos.ndim != 2:
        raise RuntimeError("vmex state R_cos array must be two-dimensional")
    ns_full = int(base_Rcos.shape[0])
    if ns_full < 3:
        raise RuntimeError("vmex state needs at least three radial surfaces")

    sidx = (
        max(1, min(ns_full // 2, ns_full - 2))
        if surface_index is None
        else int(surface_index)
    )
    if not (0 < sidx < ns_full - 1):
        raise ValueError("surface_index must be an interior VMEC radial index")
    s_value = (
        float(sidx) / float(max(ns_full - 1, 1)) if torflux is None else float(torflux)
    )
    if not (0.0 < s_value < 1.0):
        raise ValueError("torflux must lie inside (0, 1)")
    if surface_stencil_width is not None and int(surface_stencil_width) < 3:
        raise ValueError("surface_stencil_width must be >= 3 when provided")
    if isinstance(npol, bool) or not isinstance(npol, (int, np.integer)) or npol < 1:
        raise ValueError(f"npol must be a positive integer, got {npol!r}")
    return _BoozerCoreRequest(
        ntheta=ntheta_int,
        mboz=mboz_int,
        nboz=nboz_int,
        base_Rcos=base_Rcos,
        ns_full=ns_full,
        surface_index=sidx,
        torflux=s_value,
        npol=int(npol),
    )


def vmex_reference_wout_from_state(
    state: Any,
    runtime: Any,
    indata: Any,
    *,
    fallback_signgs: int | None = None,
) -> Any:
    """Build differentiable WOUT scale metadata from a VMEX state and runtime.

    Computes ``Aminor_p`` with VMEX's ``aspectratio.f`` boundary quadrature in
    JAX (matching ``wout.Aminor_p`` to machine precision while keeping
    reverse-mode AD intact through boundary shape), full-mesh toroidal flux
    ``phi`` from ``runtime.setup.phips``, ``signgs`` from ``runtime.setup``,
    and the half-mesh pressure profile ``pres`` in Pa. Raises ``ValueError``
    when ``phi`` or ``Aminor_p`` cannot be derived from ``state`` and
    ``runtime``.
    """

    setup = getattr(runtime, "setup", None)
    trig = getattr(runtime, "trig", None)
    phips_raw = getattr(setup, "phips", None)
    if setup is None or phips_raw is None:
        raise ValueError(
            "Cannot derive toroidal flux phi from VMEX runtime: "
            "runtime.setup.phips is required (or pass wout_reference explicitly)."
        )
    sqrts_raw = getattr(setup, "sqrts", None)
    wint_raw = getattr(trig, "wint", None)
    if (
        state is None
        or not hasattr(state, "R_cos")
        or sqrts_raw is None
        or wint_raw is None
    ):
        raise ValueError(
            "Cannot derive Aminor_p from VMEX state and runtime: "
            "state.R_cos, runtime.setup.sqrts, and runtime.trig.wint are required "
            "(or pass wout_reference explicitly)."
        )

    raw_signgs = getattr(setup, "signgs", None)
    if raw_signgs is None:
        raw_signgs = fallback_signgs
    signgs = int(-1 if raw_signgs is None else raw_signgs)

    raw_nfp = getattr(indata, "nfp", None)
    if raw_nfp is None:
        raw_nfp = getattr(getattr(runtime, "resolution", None), "nfp", None)
    if raw_nfp is None:
        raw_nfp = getattr(getattr(runtime, "cfg", None), "nfp", None)
    nfp = int(1 if raw_nfp is None else raw_nfp)

    phips = jnp.asarray(phips_raw)
    hs = 1.0 / float(max(int(phips.shape[0]) - 1, 1))
    phi = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=phips.dtype),
            (2.0 * jnp.pi * float(signgs) * hs) * jnp.cumsum(phips[1:]),
        ]
    )

    # The labels must be static, also where ``phips`` is traced (a derivative in PHIEDGE):
    # ``phips`` is then the slope of the APHI polynomial on the half mesh, up to a factor.
    aphi = getattr(setup, "aphi", getattr(indata, "aphi", None))
    flux: Any = phi
    if not _is_traced(phips_raw):
        flux = np.r_[0.0, np.cumsum(np.asarray(phips_raw)[1:])]
    elif aphi is not None:
        order = np.arange(1, len(aphi) + 1)
        half = (np.arange(1, phips.shape[0]) - 0.5) * hs
        slope = np.polynomial.Polynomial(order * np.asarray(aphi))(half)
        flux = np.r_[0.0, np.cumsum(slope)]

    statephysics = importlib.import_module("vmex.core.statephysics")
    geometry, _, _, fields, _ = statephysics._field_chain(state, runtime)
    sqrts_edge = jnp.asarray(sqrts_raw)[-1]
    rb = jnp.asarray(geometry.R_even)[-1] + sqrts_edge * jnp.asarray(geometry.R_odd)[-1]
    zub = (
        jnp.asarray(geometry.dZ_dtheta_even)[-1]
        + sqrts_edge * jnp.asarray(geometry.dZ_dtheta_odd)[-1]
    )
    wint = jnp.asarray(wint_raw)
    area = 2.0 * jnp.pi * jnp.abs(jnp.sum(rb * zub * wint))
    area_safe = jnp.where(area != 0.0, area, 1.0)
    aminor_p = jnp.sqrt(area_safe / jnp.pi)
    pres_int = jnp.asarray(fields.pressure)
    pres = (
        pres_int.at[0].set(0.0) / (4.0e-7 * np.pi)
        if pres_int.ndim == 1 and int(pres_int.shape[0]) >= 3
        else None
    )

    return SimpleNamespace(
        signgs=signgs,
        nfp=nfp,
        Aminor_p=aminor_p,
        phi=phi,
        flux=flux,
        pres=pres,
    )


def _resolve_reference_scales(
    wout: Any,
    *,
    reference_length: float | None,
    reference_b: float | None,
    dtype: Any = None,
) -> _ReferenceScales:
    raw_length_obj = (
        getattr(wout, "Aminor_p", None)
        if reference_length is None
        else reference_length
    )
    if raw_length_obj is None or jnp.asarray(raw_length_obj).size == 0:
        raise ValueError(
            "Reference length requires a non-empty wout.Aminor_p "
            "(or an explicit reference_length)."
        )
    raw_phi_obj = getattr(wout, "phi", None)
    if (
        raw_phi_obj is None
        or jnp.asarray(raw_phi_obj).ndim == 0
        or int(jnp.asarray(raw_phi_obj).shape[0]) == 0
    ):
        raise ValueError("Reference toroidal flux requires a non-empty wout.phi.")
    raw_signgs_obj = getattr(wout, "signgs", -1)
    scale_dtype = (
        jnp.result_type(
            jnp.asarray(raw_length_obj),
            jnp.asarray(raw_phi_obj),
            jnp.asarray(1.0 if reference_b is None else reference_b),
        )
        if dtype is None
        else dtype
    )
    length_arr = jnp.asarray(raw_length_obj, dtype=scale_dtype)
    length: Any = _float_or_traced(length_arr, "reference_length")
    if isinstance(length, float) and (not np.isfinite(length) or length <= 0.0):
        raise ValueError(
            f"Reference length (wout.Aminor_p) must be positive and finite, got {length!r}."
        )
    phi_arr = jnp.asarray(raw_phi_obj, dtype=scale_dtype)
    # Right-handed edge flux signgs * phi / 2 pi; a wout without signgs reads as -1.
    signgs_arr = jnp.asarray(raw_signgs_obj, dtype=scale_dtype)
    edge_toroidal_flux_over_2pi: Any = signgs_arr * phi_arr[-1] / (2.0 * jnp.pi)
    raw_b_arr = (
        2.0 * jnp.abs(edge_toroidal_flux_over_2pi) / (length_arr * length_arr)
        if reference_b is None
        else jnp.asarray(reference_b, dtype=scale_dtype)
    )
    magnetic_field: Any = _float_or_traced(raw_b_arr, "reference_b")
    if isinstance(magnetic_field, float) and (
        not np.isfinite(magnetic_field) or magnetic_field <= 0.0
    ):
        raise ValueError(
            "Reference magnetic field must be positive and finite, "
            f"got {magnetic_field!r}."
        )
    return _ReferenceScales(
        length=length,
        magnetic_field=magnetic_field,
        edge_toroidal_flux_over_2pi=_float_or_traced(
            edge_toroidal_flux_over_2pi, "edge_toroidal_flux_over_2pi"
        ),
    )


def _surface_indices_for_stencil(
    *,
    surface_stencil_width: int | None,
    ns_full: int,
    torflux: float,
    flux: np.ndarray | None = None,
) -> np.ndarray | None:
    if surface_stencil_width is None:
        return None
    ns_b_est = max(1, int(ns_full) - 1)
    width = min(int(surface_stencil_width), ns_b_est)
    center = int(round(float(torflux) * float(ns_b_est) - 0.5))
    if flux is not None:
        center = int(np.argmin(np.abs(0.5 * (flux[:-1] + flux[1:]) - float(torflux))))
    half_width = width // 2
    start = max(0, min(center - half_width, ns_b_est - width))
    # Static metadata must stay outside the differentiated physics graph.
    return np.arange(start, start + width, dtype=np.int32)


def _boozer_xform_inputs_from_state(
    state: Any,
    runtime: Any,
    *,
    inp: Any,
    wout: Any,
    boozer_tables_mod: Any,
    ns_full: int,
) -> _BoozXformInputs:
    """Stack traceable vmex Boozer tables over all half-mesh rows ``1..ns-1``."""

    if bool(getattr(getattr(runtime, "resolution", None), "lasym", False)):
        raise NotImplementedError(
            "the vmex Boozer-tables bridge is stellarator-symmetric only"
        )
    rows = [
        boozer_tables_mod.boozer_input_tables(state, runtime, int(j))
        for j in range(1, int(ns_full))
    ]
    nfp_raw = getattr(inp, "nfp", None) or getattr(wout, "nfp", None) or 1
    stacked = {
        key: jnp.stack([jnp.asarray(row[key]) for row in rows])
        for key in ("rmnc", "zmns", "lmns", "bmnc", "bsubumnc", "bsubvmnc", "iota")
    }
    xm = np.asarray(rows[0]["xm"], dtype=np.int32)
    xn = np.asarray(rows[0]["xn"], dtype=np.int32)
    return _BoozXformInputs(
        xm=xm, xn=xn, xm_nyq=xm, xn_nyq=xn, nfp=int(nfp_raw), bmns=None, **stacked
    )


def _run_boozer_transform_from_state(
    state: Any,
    runtime: Any,
    inp: Any,
    wout: Any,
    request: _BoozerCoreRequest,
    *,
    jit: bool,
    surface_stencil_width: int | None,
) -> tuple[dict[str, Any], np.ndarray | None]:
    boozer_tables_mod, bx = _import_vmex_boozer_modules()
    surface_indices = _surface_indices_for_stencil(
        surface_stencil_width=surface_stencil_width,
        ns_full=request.ns_full,
        torflux=request.torflux,
        flux=request.flux,
    )
    inputs = _boozer_xform_inputs_from_state(
        state,
        runtime,
        inp=inp,
        wout=wout,
        boozer_tables_mod=boozer_tables_mod,
        ns_full=request.ns_full,
    )
    asym = bool(inputs.bmns is not None)
    try:
        resolution = runtime.resolution
        ntheta1, nzeta = int(resolution.ntheta1), int(resolution.nzeta)
        m_max, n_max = _grid_mode_limits(ntheta1, nzeta)
        if (n_max + 1) + m_max * (2 * n_max + 1) != int(inputs.xm.size):
            raise ValueError("cached mode table does not match vmex Boozer tables")
        constants, grids = _cached_booz_xform_constants(
            nfp=int(inputs.nfp),
            ntheta1=ntheta1,
            nzeta=nzeta,
            mboz=request.mboz,
            nboz=request.nboz,
            asym=asym,
        )
    except (AttributeError, ModuleNotFoundError, ValueError):
        with jax.ensure_compile_time_eval():  # its mode inputs are NumPy
            constants, grids = bx.prepare_booz_xform_constants_from_inputs(
                inputs=inputs,
                mboz=request.mboz,
                nboz=request.nboz,
                asym=asym,
            )
    out = bx.booz_xform_from_inputs(
        inputs=inputs,
        constants=constants,
        grids=grids,
        surface_indices=surface_indices,
        jit=bool(jit),
    )
    # A traced transform returns its mode table as a tracer; take the static one.
    modes = {"ixm_b": np.asarray(grids.xm_b), "ixn_b": np.asarray(grids.xn_b)}
    return {**out, **modes}, surface_indices


def _boozer_surface_grid(
    out: dict[str, Any],
    *,
    base_dtype: Any,
    ns_full: int,
    flux: np.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, float]:
    bmnc_b_all = jnp.asarray(out["bmnc_b"], dtype=base_dtype)
    if bmnc_b_all.ndim != 2:
        raise RuntimeError(
            "booz_xform_jax bmnc_b output must have shape (surface, mode)"
        )
    ns_b = int(bmnc_b_all.shape[0])
    if ns_b < 2:
        raise RuntimeError("booz_xform_jax output needs at least two radial surfaces")
    ns_b_full = max(int(ns_full) - 1, int(ns_b))
    s_half = _boozer_half_mesh_s_grid(
        out.get("jlist"),
        ns_b=ns_b,
        ns_b_full=ns_b_full,
        dtype=base_dtype,
    )
    if flux is not None:
        rows = jnp.rint(s_half * ns_b_full - 0.5).astype(jnp.int32)
        s_half = jnp.asarray(0.5 * (flux[:-1] + flux[1:]), dtype=base_dtype)[rows]
    radial_spacing = 1.0 / float(max(ns_b_full, 1))
    return bmnc_b_all, s_half, radial_spacing


def _interpolate_boozer_radial_profiles(
    out: dict[str, Any],
    request: _BoozerCoreRequest,
    *,
    wout: Any,
    s_half: jnp.ndarray,
    radial_spacing: float,
) -> _BoozerRadialProfiles:
    dtype = request.base_Rcos.dtype
    s_value = request.torflux
    bmnc_b = _interp_radial(jnp.asarray(out["bmnc_b"], dtype=dtype), s_half, s_value)
    # Differences are taken along the mesh; ds/dmesh turns them into d/ds.
    dsdx = (
        None
        if request.flux is None
        else _radial_derivative_profile(s_half, radial_spacing)
    )

    def interp_profile(name: str) -> jnp.ndarray:
        return _interp_radial(jnp.asarray(out[name], dtype=dtype), s_half, s_value)

    def interp_derivative(name: str) -> jnp.ndarray:
        slope = _radial_derivative_array(
            jnp.asarray(out[name], dtype=dtype), radial_spacing
        )
        if dsdx is not None:
            slope = slope / dsdx[:, None]
        return _interp_radial(slope, s_half, s_value)

    iota_profile = jnp.asarray(out["iota_b"], dtype=dtype)
    iota = _interp_radial(iota_profile, s_half, s_value)
    iota_slope = _radial_derivative_profile(iota_profile, radial_spacing)
    if dsdx is not None:
        iota_slope = iota_slope / dsdx
    d_iota_ds = _interp_radial(iota_slope, s_half, s_value)
    iota_safe = jnp.where(
        jnp.abs(iota) < 1.0e-12,
        jnp.sign(iota + 1.0e-30) * 1.0e-12,
        iota,
    )
    s_hat = -2.0 * jnp.asarray(s_value, dtype=dtype) * d_iota_ds / iota_safe
    boozer_i = _interp_radial(jnp.asarray(out["buco_b"], dtype=dtype), s_half, s_value)
    boozer_g = _interp_radial(jnp.asarray(out["bvco_b"], dtype=dtype), s_half, s_value)
    return _BoozerRadialProfiles(
        bmnc_b=bmnc_b,
        rmnc_b=interp_profile("rmnc_b"),
        zmns_b=interp_profile("zmns_b"),
        numns_b=-interp_profile("pmns_b"),
        d_bmnc_b_d_s=interp_derivative("bmnc_b"),
        d_rmnc_b_d_s=interp_derivative("rmnc_b"),
        d_zmns_b_d_s=interp_derivative("zmns_b"),
        d_numns_b_d_s=-interp_derivative("pmns_b"),
        iota=iota,
        d_iota_ds=d_iota_ds,
        iota_safe=iota_safe,
        s_hat=s_hat,
        boozer_i=boozer_i,
        boozer_g=boozer_g,
        d_pressure_ds=boozer_pressure_gradient(
            wout, s_value=s_value, dtype=dtype, flux=request.flux
        ),
        gmnc_b=interp_profile("gmnc_b") if "gmnc_b" in out else None,
    )


def _build_equal_arc_field_line(
    out: dict[str, Any],
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    profiles: _BoozerRadialProfiles,
    *,
    alpha: float,
) -> _EqualArcFieldLine:
    """Locate the equal-arc points of the field line and evaluate |B| there.

    The Boozer series are summed at those points themselves, so no profile is
    interpolated along the line.
    """

    dtype = request.base_Rcos.dtype
    half, nz = jnp.pi * request.npol, request.ntheta * request.npol
    theta_uniform_closed = jnp.linspace(-half, half, nz + 1, dtype=dtype)
    theta_closed, integral, truncation = _equal_arc_angles(
        profiles.bmnc_b,
        out["ixm_b"],
        out["ixn_b"],
        profiles.iota_safe,
        float(alpha),
        theta_uniform_closed,
    )
    mod_b, dmod_b_dtheta = _evaluate_boozer_cosine_series_on_field_line(
        theta_closed,
        coeffs=profiles.bmnc_b,
        ixm_b=jnp.asarray(out["ixm_b"]),
        ixn_b=jnp.asarray(out["ixn_b"]),
        iota=profiles.iota_safe,
        alpha=float(alpha),
    )
    eps = jnp.asarray(1.0e-30, dtype=dtype)
    mod_b_safe = jnp.maximum(jnp.abs(mod_b), eps)
    sqrt_g_booz = (profiles.boozer_g + profiles.iota_safe * profiles.boozer_i) / (
        mod_b_safe * mod_b_safe
    )
    gradpar_raw = jnp.abs(
        jnp.asarray(scales.length, dtype=dtype)
        * profiles.iota_safe
        / jnp.maximum(jnp.abs(mod_b_safe * sqrt_g_booz), eps)
    )
    # dl/dtheta = 1/gradpar is a surface constant over |B|.
    length = integral * mod_b_safe[0] / gradpar_raw[0]
    gradpar_eqarc = 2.0 * half / jnp.maximum(length, eps)
    bmag_closed = mod_b_safe / jnp.asarray(scales.magnetic_field, dtype=dtype)
    bgrad_closed = gradpar_raw * dmod_b_dtheta / mod_b_safe
    theta = theta_uniform_closed[:-1]
    bmag = bmag_closed[:-1]
    gradpar = gradpar_eqarc * jnp.ones_like(theta)
    bmag_safe = jnp.maximum(jnp.abs(bmag), eps)
    bgrad = bgrad_closed[:-1]
    dpsidrho = (
        2.0
        * jnp.sqrt(jnp.asarray(request.torflux, dtype=dtype))
        * jnp.asarray(scales.edge_toroidal_flux_over_2pi, dtype=dtype)
    )
    drhodpsi = 1.0 / jnp.maximum(jnp.abs(dpsidrho), eps)
    jacobian = 1.0 / jnp.maximum(jnp.abs(drhodpsi * gradpar_eqarc * bmag_safe), eps)
    return _EqualArcFieldLine(
        theta_closed=theta_closed,
        theta_uniform_closed=theta_uniform_closed,
        truncation=truncation,
        theta=theta,
        mod_b_safe=mod_b_safe,
        sqrt_g_booz=sqrt_g_booz,
        gradpar_eqarc=gradpar_eqarc,
        gradpar=gradpar,
        bmag=bmag,
        bmag_safe=bmag_safe,
        bgrad=bgrad,
        jacobian=jacobian,
    )


def _metric_differential_state(
    out: dict[str, Any],
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    profiles: _BoozerRadialProfiles,
    equal_arc: _EqualArcFieldLine,
    *,
    alpha: float,
) -> _MetricDifferentialState:
    """Evaluate Boozer differential geometry used by metrics and drifts."""

    dtype = request.base_Rcos.dtype
    eps = jnp.asarray(1.0e-30, dtype=dtype)
    spectral = evaluate_boozer_field_line_derivatives(
        out,
        theta_closed=equal_arc.theta_closed,
        alpha=alpha,
        iota_safe=profiles.iota_safe,
        base_dtype=dtype,
        bmnc_b=profiles.bmnc_b,
        d_bmnc_b_d_s=profiles.d_bmnc_b_d_s,
        rmnc_b=profiles.rmnc_b,
        d_rmnc_b_d_s=profiles.d_rmnc_b_d_s,
        zmns_b=profiles.zmns_b,
        d_zmns_b_d_s=profiles.d_zmns_b_d_s,
        numns_b=profiles.numns_b,
        d_numns_b_d_s=profiles.d_numns_b_d_s,
    )
    cartesian = boozer_cartesian_derivatives(spectral)
    etf = jnp.asarray(scales.edge_toroidal_flux_over_2pi, dtype=dtype)
    etf_floor = jnp.asarray(1.0e-12, dtype=dtype)
    etf_safe = jnp.where(jnp.abs(etf) < etf_floor, jnp.sign(etf + eps) * etf_floor, etf)
    gradients = boozer_coordinate_gradients(
        spectral=spectral,
        cartesian=cartesian,
        sqrt_g_booz=equal_arc.sqrt_g_booz,
        etf_safe=etf_safe,
    )
    grad_psi_x = gradients.grad_psi_x
    grad_psi_y = gradients.grad_psi_y
    grad_psi_z = gradients.grad_psi_z
    g_sup_psi_psi = grad_psi_x**2 + grad_psi_y**2 + grad_psi_z**2
    g_sup_psi_psi_safe = jnp.maximum(g_sup_psi_psi, eps)

    zeta_center = -jnp.asarray(float(alpha), dtype=dtype) / profiles.iota_safe
    shear_phase = spectral.phi_b - zeta_center
    grad_alpha_x = (
        -shear_phase * profiles.d_iota_ds * grad_psi_x / etf_safe
        + gradients.grad_theta_x
        - profiles.iota_safe * gradients.grad_phi_x
    )
    grad_alpha_y = (
        -shear_phase * profiles.d_iota_ds * grad_psi_y / etf_safe
        + gradients.grad_theta_y
        - profiles.iota_safe * gradients.grad_phi_y
    )
    grad_alpha_z = (
        -shear_phase * profiles.d_iota_ds * grad_psi_z / etf_safe
        + gradients.grad_theta_z
        - profiles.iota_safe * gradients.grad_phi_z
    )
    grad_alpha_dot_grad_psi = (
        grad_alpha_x * grad_psi_x
        + grad_alpha_y * grad_psi_y
        + grad_alpha_z * grad_psi_z
    )
    local_shear_l1 = grad_alpha_dot_grad_psi / g_sup_psi_psi_safe
    metric_bmag_sq = equal_arc.mod_b_safe * equal_arc.mod_b_safe
    beta_b = boozer_pfirsch_schluter_beta(
        out,
        theta_closed=equal_arc.theta_closed,
        alpha=alpha,
        iota_safe=profiles.iota_safe,
        gmnc_b=profiles.gmnc_b,
        d_pressure_ds=profiles.d_pressure_ds,
        etf_safe=etf_safe,
        base_dtype=dtype,
    )
    return _MetricDifferentialState(
        spectral=spectral,
        etf=etf,
        etf_safe=etf_safe,
        eps=eps,
        g_sup_psi_psi_safe=g_sup_psi_psi_safe,
        shear_phase=shear_phase,
        local_shear_l1=local_shear_l1,
        metric_bmag_sq=metric_bmag_sq,
        beta_b=beta_b,
    )


def _raw_metric_profiles(
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    profiles: _BoozerRadialProfiles,
    state: _MetricDifferentialState,
) -> _RawMetricProfiles:
    """Compute raw Boozer metric coefficients at the equal-arc points."""

    dtype = request.base_Rcos.dtype
    s_arr = jnp.asarray(request.torflux, dtype=dtype)
    L = jnp.asarray(scales.length, dtype=dtype)
    Bref = jnp.asarray(scales.magnetic_field, dtype=dtype)
    gds2 = (
        (
            state.metric_bmag_sq / state.g_sup_psi_psi_safe
            + state.g_sup_psi_psi_safe * state.local_shear_l1**2
        )
        * L
        * L
        * s_arr
    )
    s_hat_eff = _effective_shat(profiles.s_hat)
    gds21 = state.g_sup_psi_psi_safe * state.local_shear_l1 * s_hat_eff / Bref
    gds22 = (
        state.g_sup_psi_psi_safe * s_hat_eff * s_hat_eff / (L * L * Bref * Bref * s_arr)
    )
    grho = jnp.sqrt(state.g_sup_psi_psi_safe / (L * L * Bref * Bref * s_arr))
    return _RawMetricProfiles(gds2=gds2, gds21=gds21, gds22=gds22, grho=grho)


def _pack_metric_drift_profiles(
    request: _BoozerCoreRequest,
    metrics: _RawMetricProfiles,
    drifts: RawDriftProfiles,
) -> _MetricDriftProfiles:
    """Drop the closing point of the metric and drift coefficients.

    The four drift coefficients are carried independently: at finite beta
    ``gbdrift`` differs from ``cvdrift`` by the pressure gradient.
    """

    dtype = request.base_Rcos.dtype
    drift_loader_factor = jnp.asarray(0.5, dtype=dtype)

    def drift(profile: jnp.ndarray) -> jnp.ndarray:
        return drift_loader_factor * profile[:-1]

    return _MetricDriftProfiles(
        gds2=metrics.gds2[:-1],
        gds21=metrics.gds21[:-1],
        gds22=metrics.gds22[:-1],
        grho=metrics.grho[:-1],
        cvdrift=drift(drifts.cvdrift),
        gbdrift=drift(drifts.gbdrift),
        cvdrift0=drift(drifts.cvdrift0),
        gbdrift0=drift(drifts.gbdrift0),
    )


def _build_metric_and_drift_profiles(
    out: dict[str, Any],
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    profiles: _BoozerRadialProfiles,
    equal_arc: _EqualArcFieldLine,
    *,
    alpha: float,
) -> _MetricDriftProfiles:
    state = _metric_differential_state(
        out,
        request,
        scales,
        profiles,
        equal_arc,
        alpha=alpha,
    )
    metrics = _raw_metric_profiles(request, scales, profiles, state)
    drifts = raw_drift_profiles(request, scales, profiles, equal_arc, state)
    return _pack_metric_drift_profiles(request, metrics, drifts)


def _assemble_core_mapping(
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    profiles: _BoozerRadialProfiles,
    equal_arc: _EqualArcFieldLine,
    metric_drift: _MetricDriftProfiles,
    *,
    surface_stencil_width: int | None,
    surface_indices: np.ndarray | None,
) -> dict[str, Any]:
    eps = jnp.asarray(1.0e-30, dtype=request.base_Rcos.dtype)
    return {
        "theta": equal_arc.theta,
        "theta_equal_arc_closed": equal_arc.theta_uniform_closed,
        "theta_uniform_closed": equal_arc.theta_uniform_closed,
        "inverse_b_truncation": equal_arc.truncation,  # see _inverse_field_terms
        "gradpar": equal_arc.gradpar,
        "bmag": equal_arc.bmag,
        "bgrad": equal_arc.bgrad,
        "jacobian": equal_arc.jacobian,
        "gds2": metric_drift.gds2,
        "gds21": metric_drift.gds21,
        "gds22": metric_drift.gds22,
        "cvdrift": metric_drift.cvdrift,
        "gbdrift": metric_drift.gbdrift,
        "cvdrift0": metric_drift.cvdrift0,
        "gbdrift0": metric_drift.gbdrift0,
        "grho": metric_drift.grho,
        "q": 1.0 / jnp.maximum(jnp.abs(profiles.iota_safe), eps),
        "s_hat": profiles.s_hat,
        "iota": profiles.iota,
        "torflux": float(request.torflux),
        "surface_index": int(request.surface_index),
        "reference_length": _float_or_traced(scales.length, "reference_length"),
        "reference_b": _float_or_traced(scales.magnetic_field, "reference_b"),
        "mboz": int(request.mboz),
        "nboz": int(request.nboz),
        "surface_stencil_width": None
        if surface_stencil_width is None
        else int(surface_stencil_width),
        "boozer_surface_indices": None
        if surface_indices is None
        else [int(x) for x in np.asarray(surface_indices)],
        "field_line_convention": "Boozer theta, alpha=theta-iota*zeta, equal-arc points",
        "scope": (
            "Boozer equal-arc bmag/bgrad/gradpar/Jacobian plus finite-beta "
            "metric/drift parity: the equilibrium mu0 dp/ds and Pfirsch-Schluter "
            "beta_b enter the drifts; Hegna-Nakajima local-equilibrium "
            "shear/pressure variation gates (D_HNGC) remain open"
        ),
    }


def _core_mapping_from_boozer_output(
    out: dict[str, Any],
    request: _BoozerCoreRequest,
    scales: _ReferenceScales,
    *,
    wout: Any,
    alpha: float,
    surface_stencil_width: int | None,
    surface_indices: np.ndarray | None,
) -> dict[str, Any]:
    """Assemble solver-facing core profiles from Boozer transform output."""

    _bmnc_b_all, s_half, radial_spacing = _boozer_surface_grid(
        out,
        base_dtype=request.base_Rcos.dtype,
        ns_full=request.ns_full,
        flux=request.flux,
    )
    profiles = _interpolate_boozer_radial_profiles(
        out,
        request,
        wout=wout,
        s_half=s_half,
        radial_spacing=radial_spacing,
    )
    equal_arc = _build_equal_arc_field_line(
        out,
        request,
        scales,
        profiles,
        alpha=alpha,
    )
    metric_drift = _build_metric_and_drift_profiles(
        out,
        request,
        scales,
        profiles,
        equal_arc,
        alpha=alpha,
    )
    return _assemble_core_mapping(
        request,
        scales,
        profiles,
        equal_arc,
        metric_drift,
        surface_stencil_width=surface_stencil_width,
        surface_indices=surface_indices,
    )


def vmex_boozer_equal_arc_core_profiles_from_state(  # pragma: no cover
    state: Any,
    runtime: Any,
    inp: Any,
    wout: Any,
    *,
    surface_index: int | None = None,
    torflux: float | None = None,
    alpha: float = 0.0,
    ntheta: int = 32,
    mboz: int = _VMEC_BOOZER_PARITY_MIN_MODE_COUNT,
    nboz: int = _VMEC_BOOZER_PARITY_MIN_MODE_COUNT,
    jit: bool = False,
    surface_stencil_width: int | None = None,
    reference_length: float | None = None,
    reference_b: float | None = None,
    npol: int = 1,
) -> dict[str, Any]:
    """Return Boozer equal-arc core profiles from a solved ``vmex`` state.

    ``state``/``runtime``/``inp``/``wout`` come from
    :func:`load_solved_vmex_case` (or any :class:`vmex.optimize.Equilibrium`).
    The bridge keeps the imported VMEC/EIK conventions for the scalar/core
    field-line quantities and the Boozer metric/drift terms from
    ``booz_xform_jax`` output, including the finite-beta pressure gradient read
    from ``wout``; the Hegna-Nakajima local-equilibrium drift gates remain a
    separate promotion step.
    """

    request = _resolve_boozer_core_request(
        state,
        surface_index=surface_index,
        torflux=torflux,
        ntheta=ntheta,
        mboz=mboz,
        nboz=nboz,
        surface_stencil_width=surface_stencil_width,
        npol=npol,
    )
    if wout is None:
        wout = vmex_reference_wout_from_state(state, runtime, inp)
    flux = _flux_labels(getattr(wout, "flux", wout.phi), request.ns_full)
    if flux is not None:
        s_value = flux[request.surface_index] if torflux is None else request.torflux
        request = replace(request, flux=flux, torflux=float(s_value))
    scales = _resolve_reference_scales(
        wout,
        reference_length=reference_length,
        reference_b=reference_b,
        dtype=request.base_Rcos.dtype,
    )
    out, surface_indices = _run_boozer_transform_from_state(
        state,
        runtime,
        inp,
        wout,
        request,
        jit=jit,
        surface_stencil_width=surface_stencil_width,
    )
    return _core_mapping_from_boozer_output(
        out,
        request,
        scales,
        wout=wout,
        alpha=alpha,
        surface_stencil_width=surface_stencil_width,
        surface_indices=surface_indices,
    )


def flux_tube_geometry_from_vmec_boozer_state(  # pragma: no cover
    state: Any,
    runtime: Any,
    inp: Any,
    wout: Any,
    *,
    surface_index: int | None = None,
    torflux: float | None = None,
    alpha: float = 0.0,
    ntheta: int = 32,
    mboz: int = _VMEC_BOOZER_PARITY_MIN_MODE_COUNT,
    nboz: int = _VMEC_BOOZER_PARITY_MIN_MODE_COUNT,
    jit: bool = False,
    surface_stencil_width: int | None = None,
    reference_length: float | None = None,
    reference_b: float | None = None,
    source_model: str = "mode21_vmec_boozer_state",
    validate_finite: bool = True,
    npol: int = 1,
) -> FluxTubeGeometryData:
    """Build solver-ready geometry directly from an in-memory vmex/Boozer state.

    This production bridge stays inside JAX-compatible objects:
    ``SpectralState -> Boozer tables -> booz_xform_jax -> FluxTubeGeometryData``.
    Runtime file generation can still use NetCDF/EIK, but differentiable
    optimization should use this function or a higher-level objective so its
    gradient never passes through filesystem artifacts. The tube spans
    ``npol`` poloidal turns, ``ntheta`` points per turn.
    """

    mapping = vmex_boozer_equal_arc_core_profiles_from_state(
        state,
        runtime,
        inp,
        wout,
        surface_index=surface_index,
        torflux=torflux,
        alpha=alpha,
        ntheta=ntheta,
        mboz=mboz,
        nboz=nboz,
        jit=jit,
        surface_stencil_width=surface_stencil_width,
        reference_length=reference_length,
        reference_b=reference_b,
        npol=npol,
    )
    return flux_tube_geometry_from_mapping(
        mapping,
        source_model=source_model,
        validate_finite=validate_finite,
    )


__all__ = [
    "flux_tube_geometry_from_vmec_boozer_state",
    "load_solved_vmex_case",
    "resolve_vmex_case_input_path",
    "vmex_boozer_equal_arc_core_profiles_from_state",
    "vmex_reference_wout_from_state",
    "_VMEC_BOOZER_PARITY_MIN_MODE_COUNT",
    "_cached_booz_xform_constants",
]
