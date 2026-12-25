from __future__ import annotations

import json
import math

from dataclasses import asdict, dataclass
from typing import Any, Dict
import dataclasses
from pathlib import Path

from gkx.case_paths import anchor_case_paths, field_line_errors, warn_short_field_line
from typing import Mapping, Tuple

REFERENCE_ELECTRON_MASS: float = 2.7e-4
REFERENCE_MASS_RATIO: float = 1.0 / REFERENCE_ELECTRON_MASS
BOUNDARIES: tuple[str, ...] = ("periodic", "linked", "open")
BOUNDARIES += ("fix aspect", "continuous drifts", "exact periodic")  # VMEC cuts


def explicit_method_default_cfl_fac(method: str) -> float:
    """Return the reference explicit-method CFL prefactor for a given method."""

    method_key = method.strip().lower().removeprefix("lawson-")
    if method_key in {"rk3", "sspx3"}:
        return 1.73
    if method_key in {"rk4", "rk4-pi"}:
        return 2.82
    return 1.0


RETIRED_METHODS = {
    "euler": "rk2",
    "k10": "rk4",
    "rk3_heun": "rk3",
    "rk3_classic": "rk3",
    "semi-implicit": "imex",
}


#: The ``[fit]`` keys a deck may set (growth-rate window and signal options).
FIT_KEYS = frozenset(
    "auto_window tmin tmax window_fraction min_points start_fraction growth_weight "
    "require_positive min_amp_fraction window_method mode_method fit_signal".split()
)


def _one_of(words: str, sep: str | None = None) -> tuple[tuple[str, ...], str | None]:
    """Accepted values, space separated (``''`` is the empty string)."""

    return tuple("" if w == "''" else w for w in words.split()), sep


#: ``[time] method`` per route: the loader refuses a method the deck's route
#: (``[physics] nonlinear``) cannot run. A new stepper is added here.
LINEAR_METHODS = frozenset(
    "rk2 rk3 rk4 sspx3 imex imex2 implicit imex-ars3 imex-ark3".split()
)
NONLINEAR_METHODS = frozenset(
    "auto rk2 rk3 rk4 rk4-pi sspx3 imex imex-ars3 imex-ark3 "
    "lawson-rk3 lawson-rk4 lawson-rk4-pi".split()
)
_METHODS = (tuple(sorted(LINEAR_METHODS | NONLINEAR_METHODS)), None)
#: Linear solvers of [run]/[scan] solver, --solver and gkx.solve; "explicit" runs the time path.
LINEAR_SOLVERS = ("auto", "krylov", "explicit_time", "time", "explicit")
_LAGUERRE = _one_of("grid spectral fast spectral_fast spectral-fast")

#: Every enumerated deck option -> (accepted values, separator). The loader
#: strips and lower-cases each value present in a deck (and, with a separator,
#: writes "-"/"_" as that separator, as the option's consumer does), stores the
#: normalized value and refuses anything not listed, before any section is
#: built. Where an option has several consumers ([time] method, [parallel] axis
#: and backend) the union is listed; the consumer still refuses a value its
#: route cannot run.
DECK_CHOICES: dict[tuple[str, str], tuple[tuple[str, ...], str | None]] = {
    **{(s, "method"): _METHODS for s in ("time", "run", "scan")},
    ("time", "collision_operator"): _one_of(
        "none lenard_bernstein landau sugama improved_sugama coulomb_finite_kperp"
    ),
    ("time", "collision_scheme"): _one_of("implicit imex exp sts rkc rkc2"),
    ("time", "state_sharding"): _one_of(
        "'' none off false 0 auto ky kx z l m s species"
    ),
    ("time", "laguerre_nonlinear_mode"): _LAGUERRE,
    ("run", "laguerre_mode"): _LAGUERRE,
    ("time", "run_to"): _one_of("saturation t_max"),
    ("geometry", "model"): _one_of(
        "s-alpha salpha analytic slab mirror miller vmec desc gvec imported-netcdf "
        "imported-nc imported-eik netcdf nc eik vmec-eik desc-eik",
        "-",
    ),
    ("geometry", "geometry_backend"): _one_of("'' auto internal"),
    ("init", "init_field"): _one_of("density upar tpar tperp qpar qperp all phi"),
    ("init", "init_file_mode"): _one_of("replace add"),
    ("physics", "reduced_model"): _one_of("'' gyrokinetic full full-gk"),
    ("normalization", "contract"): _one_of(
        "cyclone etg kinetic kinetic_itg kinetic-electron tem kbm"
    ),
    ("normalization", "diagnostic_norm"): _one_of("'' none rho_star"),
    ("expert", "source"): _one_of("'' default phiext_full"),
    ("quasilinear", "mode"): _one_of("weights saturated"),
    ("quasilinear", "saturation_rule"): _one_of(
        "none mixing_length lapillonne_2011 linear_weight "
        "absolute_growth_mixing_length abs_growth_mixing_length"
    ),
    ("quasilinear", "amplitude_normalization"): _one_of(
        "phi_rms phi_midplane field_energy"
    ),
    ("quasilinear", "kperp_average"): _one_of("phi_weighted"),
    ("quasilinear", "channels"): _one_of("es"),
    ("parallel", "axis"): _one_of(
        "ky species_hermite velocity s_m species m hermite s mixed z", "_"
    ),
    ("parallel", "backend"): _one_of("'' auto thread threads process processes", "_"),
    **{(s, "solver"): (LINEAR_SOLVERS, "_") for s in ("run", "scan")},
    **{(s, "fit_signal"): _one_of("auto phi density") for s in ("run", "scan", "fit")},
    ("fit", "mode_method"): _one_of("z_index max project svd"),
    ("fit", "window_method"): _one_of("stationary loglinear fixed"),
}


def method_error(method: object, allowed) -> ValueError:
    """Error for an unsupported ``method``; retired names point to their replacement."""

    key = str(method).strip().lower()
    if key in RETIRED_METHODS:
        return ValueError(
            f"method '{key}' was retired; use '{RETIRED_METHODS[key]}' instead"
        )
    return ValueError(f"method must be one of {sorted(allowed)}, got '{method}'")


def resolve_cfl_fac(method: str, cfl_fac: float | None) -> float:
    """Resolve an explicit CFL prefactor, falling back to the method default."""

    if cfl_fac is None:
        return explicit_method_default_cfl_fac(method)
    return float(cfl_fac)


# Explicit nonlinear steppers: 60% of the smallest largest-stable factor measured at
# Nl*Nm <= 32 (rk3 3.45, rk4 4.5). The edge then falls with the moment count; the
# exponent keeps the default below 0.65 of every measured edge (PR #452).
# Lawson steppers (drift advanced exactly): 65% of the smallest edge at Nl*Nm <= 32 (3.9).
NONLINEAR_CFL_FAC = {"rk3": 2.1, "rk4": 2.7, "lawson-rk3": 2.5, "lawson-rk4": 2.5}
NONLINEAR_CFL_MOMENTS = 32
LAWSON_METHODS = frozenset({"lawson-rk3", "lawson-rk4", "lawson-rk4-pi"})
# ``auto`` takes ``lawson-rk4-pi`` when the drift is at least LAWSON_DRIFT_SHARE of the linear
# frequency bound and the step cap (``dt_max``, else ``dt``) is LAWSON_CAP_OVER_BOUND times the bound.
LAWSON_DRIFT_SHARE = 0.56
LAWSON_CAP_OVER_BOUND = 2.6


def resolve_nonlinear_cfl_fac(
    method: str, cfl_fac: float | None, moments: int = 0
) -> float:
    """Resolve the CFL prefactor of a nonlinear run with ``moments = Nl * Nm``."""

    if cfl_fac is not None:
        return float(cfl_fac)
    base = NONLINEAR_CFL_FAC.get(method.strip().lower())
    if base is None:
        return resolve_cfl_fac(method, None)
    # The scaling stops at the old rk3 default 1.73 (0.824 of the rk3 base, same for rk4).
    scale = (NONLINEAR_CFL_MOMENTS / max(moments, 1)) ** 0.6
    return base * min(1.0, max(scale, 1.73 / 2.1))


@dataclass(frozen=True)
class InitializationConfig:
    """Initialization options for linear runs."""

    init_field: str = "density"
    init_amp: float = 1.0e-5
    init_single: bool = True
    random_seed: int = 22
    gaussian_init: bool = False
    gaussian_width: float = 0.5
    gaussian_envelope_constant: float = 1.0
    gaussian_envelope_sine: float = 0.0
    kpar_init: float = 0.0
    init_file: str | None = None
    init_file_scale: float = 1.0
    init_file_mode: str = "replace"
    init_electrons_only: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GridConfig:
    """Spectral grid configuration in a flux-tube."""

    Nx: int = 48
    Ny: int = 48
    Nz: int = 64
    Lx: float = 62.8
    Ly: float = 62.8
    boundary: str = "periodic"
    jtwist: int | None = None
    non_twist: bool = False
    kxfac: float = 1.0
    z_min: float = -3.141592653589793
    z_max: float = 3.141592653589793
    y0: float | None = None
    ntheta: int | None = None
    nperiod: int | None = None
    zp: int | None = None
    #: Layout of the ``ky`` axis of every spectral array built from this grid
    #: (:mod:`gkx.core_ky_layout`).  ``"half"`` -- the default --
    #: stores the ``Nyc = 1 + Ny // 2`` non-negative rows and lets the reality
    #: condition hold by construction; ``"full"`` stores the two-sided
    #: ``fftfreq`` axis of length ``Ny`` and rebuilds the negative rows in the
    #: bracket and after every stage.  ``Ny`` means the same thing in both: the
    #: length of the physical ``y`` axis, and therefore the resolution of the
    #: run. Both layouts represent the same physical state; half storage omits
    #: conjugate rows and reconstructs their contribution in diagnostics.
    ky_layout: str = "half"
    #: Walls of ``boundary = "open"``: ``"absorbing"`` or ``"sheath"``; ``sheath_lambda``
    #: overrides the floating ``e phi_sh / T_e`` (:mod:`gkx.operators.linear.open_boundary`).
    open_wall: str = "absorbing"
    sheath_lambda: float | None = None

    def __post_init__(self) -> None:
        layout = str(self.ky_layout).strip().lower()
        if layout not in ("full", "half"):
            raise ValueError(
                f"unknown [grid] ky_layout '{self.ky_layout}'; expected 'full' or 'half'"
            )
        if layout != self.ky_layout:
            object.__setattr__(self, "ky_layout", layout)
        boundary = str(self.boundary).strip().lower()
        if boundary not in BOUNDARIES:
            raise ValueError(f"unknown [grid] boundary {self.boundary!r}: {BOUNDARIES}")
        object.__setattr__(self, "boundary", boundary)
        if self.open_wall not in ("absorbing", "sheath"):
            raise ValueError("[grid] open_wall is 'absorbing' or 'sheath'")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def open_line_errors(cfg: Any, *, nonlinear: bool) -> list[str]:
    """What ``boundary = "open"`` cannot run (numerics docs, open field-line ends)."""

    if cfg.grid.boundary != "open":
        return []
    errors = []
    if (
        cfg.physics.electromagnetic
        or str(cfg.time.method).startswith(("imex", "implicit"))
        or cfg.parallel.strategy != "serial"
    ):
        errors.append("boundary = 'open' runs electrostatic, explicit and serial")
    if nonlinear and (cfg.physics.adiabatic_electrons or cfg.physics.adiabatic_ions):
        errors.append(
            "nonlinear boundary = 'open' refuses a Boltzmann species: it carries no "
            "sheath current, so nothing ties the lines to the walls or keeps the "
            "zonal flow; run every species kinetically"
        )
    return errors


@dataclass(frozen=True)
class TimeConfig:
    """Time integration parameters.

    One policy for the API and for a deck. A caller that chooses ``dt`` gets
    ``rk2`` at that fixed step: the cheaper scheme, since a fixed step gives
    ``rk4`` no step-size compensation for its four stages. A caller that
    chooses no ``dt`` gets the step from the CFL controller and ``rk4`` with it,
    which reaches a given horizon in 29.1% fewer right-hand-side evaluations
    than ``rk2`` because its CFL prefactor is 2.82 against 1.0
    (``gkx.workflows.runtime.toml._normalize_time_overrides`` carries the
    measurement). ``dt``, ``method`` and ``fixed_dt`` default to ``None`` and are
    resolved in ``__post_init__``; an explicit value always wins.
    """

    t_max: float = 100.0
    dt: float = None  # type: ignore[assignment]  # resolved in __post_init__
    method: str = None  # type: ignore[assignment]
    fixed_dt: bool = None  # type: ignore[assignment]
    sample_stride: int = 1
    diagnostics_stride: int = 1
    chunk_steps: int | None = None
    diagnostics_interval: float | None = None
    diagnostics: bool = True
    checkpoint: bool = False
    implicit_restart: int = 20
    implicit_preconditioner: str | None = None
    state_sharding: str | None = None
    progress_bar: bool = False
    dt_min: float = 1.0e-7
    dt_max: float | None = None
    cfl: float = 0.9
    cfl_fac: float | None = None
    nstep_restart: int | None = None
    # True: explicit diagnostic scans apply collisions after the stages (first order).
    collision_split: bool = False
    # Explicit steppers: apply the split collision operator every N steps.
    collision_interval: int = 1
    collision_scheme: str = "implicit"
    collision_operator: str = "landau"
    compressed_real_fft: bool = True
    compact_modes: bool = True  # explicit step on the kept 2/3 block when exact
    nonlinear_dealias: bool = True
    laguerre_nonlinear_mode: str = "grid"
    # Nonlinear stop policy. "saturation" (default) ends a diagnosed run once the
    # physical-time heat-flux detector says saturated (t_max is the hard cap);
    # "t_max" integrates the full horizon. Linear runs ignore these keys.
    run_to: str = "saturation"
    saturation_rel_sem: float = 0.05
    saturation_t_min: float | None = None  # None: min(300, 0.95 t_max)
    saturation_drift_rel: float = 0.10
    damp_ends_rate: float | None = None

    def __post_init__(self) -> None:
        # One policy for the API and for a deck: no ``dt`` chosen means the CFL
        # controller sets the step, with ``rk4``; a chosen ``dt`` is a fixed step
        # with ``rk2``. Explicit ``method`` or ``fixed_dt`` always win.
        chosen = self.dt is not None
        for name, value in (
            ("dt", 0.1),
            ("method", "rk2" if chosen and self.fixed_dt is not False else "rk4"),
            ("fixed_dt", chosen),
        ):
            if getattr(self, name) is None:
                object.__setattr__(self, name, value)
        if self.chunk_steps is not None and (
            isinstance(self.chunk_steps, bool)
            or not isinstance(self.chunk_steps, int)
            or self.chunk_steps < 1
        ):
            raise ValueError("time.chunk_steps must be a positive integer")
        if self.diagnostics_interval is not None and (
            isinstance(self.diagnostics_interval, bool)
            or not math.isfinite(self.diagnostics_interval)
            or self.diagnostics_interval <= 0
        ):
            raise ValueError("time.diagnostics_interval must be finite and positive")
        rate = self.damp_ends_rate
        if rate is not None and (not math.isfinite(rate) or rate < 0.0):
            raise ValueError("time.damp_ends_rate must be finite and nonnegative")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, init=False)
class GeometryConfig:
    """Flux-tube geometry parameters or imported sampled geometry settings."""

    model: str = "s-alpha"
    geometry_backend: str = "auto"
    geometry_file: str | None = None
    vmec_file: str | None = None
    rhoc: float = 0.5
    R_geo: float | None = None
    shift: float = 0.0
    akappa: float = 1.0
    akappri: float = 0.0
    tri: float = 0.0
    tripri: float = 0.0
    torflux: float | None = None
    npol: float | None = None
    npol_min: float | None = None
    isaxisym: bool = False
    which_crossing: int | None = None
    include_shear_variation: bool = False
    include_pressure_variation: bool = False
    betaprim: float | None = None
    q: float = 1.4
    s_hat: float = 0.8
    z0: float | None = None
    zero_shat: bool = False
    epsilon: float = 0.18
    R0: float = 1.0
    B0: float = 1.0
    alpha: float = 0.0
    drift_scale: float = 1.0
    kperp2_bmag: bool = True
    bessel_bmag_power: float = 0.0
    mirror_ratio: float = 1.0
    mboz: int | None = None
    nboz: int | None = None

    def __init__(
        self,
        model: str = "s-alpha",
        geometry_backend: str = "auto",
        geometry_file: str | None = None,
        vmec_file: str | None = None,
        rhoc: float = 0.5,
        R_geo: float | None = None,
        shift: float = 0.0,
        akappa: float = 1.0,
        akappri: float = 0.0,
        tri: float = 0.0,
        tripri: float = 0.0,
        torflux: float | None = None,
        npol: float | None = None,
        npol_min: float | None = None,
        isaxisym: bool = False,
        which_crossing: int | None = None,
        include_shear_variation: bool = False,
        include_pressure_variation: bool = False,
        betaprim: float | None = None,
        q: float = 1.4,
        s_hat: float = 0.8,
        z0: float | None = None,
        zero_shat: bool = False,
        epsilon: float = 0.18,
        R0: float = 1.0,
        B0: float = 1.0,
        alpha: float = 0.0,
        drift_scale: float = 1.0,
        kperp2_bmag: bool = True,
        bessel_bmag_power: float = 0.0,
        mirror_ratio: float = 1.0,
        mboz: int | None = None,
        nboz: int | None = None,
    ) -> None:
        values = {
            "model": model,
            "geometry_backend": geometry_backend,
            "geometry_file": geometry_file,
            "vmec_file": vmec_file,
            "rhoc": rhoc,
            "R_geo": R_geo,
            "shift": shift,
            "akappa": akappa,
            "akappri": akappri,
            "tri": tri,
            "tripri": tripri,
            "torflux": torflux,
            "npol": npol,
            "npol_min": npol_min,
            "isaxisym": isaxisym,
            "which_crossing": which_crossing,
            "include_shear_variation": include_shear_variation,
            "include_pressure_variation": include_pressure_variation,
            "betaprim": betaprim,
            "q": q,
            "s_hat": s_hat,
            "z0": z0,
            "zero_shat": zero_shat,
            "epsilon": epsilon,
            "R0": R0,
            "B0": B0,
            "alpha": alpha,
            "drift_scale": drift_scale,
            "kperp2_bmag": kperp2_bmag,
            "bessel_bmag_power": bessel_bmag_power,
            "mirror_ratio": mirror_ratio,
            "mboz": mboz,
            "nboz": nboz,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        for name in "q s_hat epsilon R0 rhoc shift akappa akappri tri tripri".split():
            if not math.isfinite(float(values[name])):  # type: ignore[arg-type]
                raise ValueError(f"geometry.{name} must be finite, got {values[name]}")
        for name, least in (("mboz", 1), ("nboz", 0)):
            modes = values[name]
            if modes is not None and (type(modes) is not int or modes < least):
                raise ValueError(
                    f"geometry.{name} must be an integer of at least {least}, "
                    f"got {modes!r}"
                )
        if q == 0.0:
            raise ValueError("geometry.q must be nonzero")
        if R0 <= 0.0:
            raise ValueError(f"geometry.R0 must be positive, got {R0}")
        analytic = str(model).strip().lower().replace("_", "-")
        if analytic in {"s-alpha", "salpha", "analytic"} and not 0.0 <= epsilon < 1.0:
            raise ValueError(f"geometry.epsilon must lie in [0, 1), got {epsilon}")
        if analytic == "mirror" and not (mirror_ratio >= 1.0 and rhoc > 0.0):
            raise ValueError("geometry.mirror_ratio must be >= 1 and rhoc > 0")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Literature benchmark presets used by the executable, examples, and public API.
@dataclass(frozen=True)
class ModelConfig:
    r"""Dimensionless gradients for the Cyclone base case.

    These are :math:`a/L_T` and :math:`a/L_n` -- the same quantities the TOML
    ``tprim``/``fprim`` keys carry and the only ones the linear operator
    consumes. With the Cyclone :math:`R_0 = R/a = 2.77778`, ``tprim_i = 2.49``
    is the literature :math:`R/L_T = 6.92`.
    """

    tprim_i: float = 2.49
    tprim_e: float = 0.0
    fprim: float = 0.8
    nu_i: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CycloneBaseCase:
    """Standard parameters for the Cyclone base case ITG benchmark."""

    grid: GridConfig = GridConfig(
        Nx=1,
        Ny=24,
        Nz=96,
        Lx=62.8,
        Ly=62.8,
        boundary="linked",
        y0=20.0,
        ntheta=32,
        nperiod=2,
    )
    time: TimeConfig = TimeConfig(
        t_max=150.0,
        dt=0.01,
        method="rk4",
        fixed_dt=False,
        dt_max=0.05,
    )
    geometry: GeometryConfig = GeometryConfig(
        R0=2.77778,
        drift_scale=1.0,
    )
    model: ModelConfig = ModelConfig()
    init: InitializationConfig = InitializationConfig(
        init_field="density",
        init_amp=1.0e-10,
        gaussian_init=True,
        gaussian_width=0.5,
        gaussian_envelope_constant=1.0,
        gaussian_envelope_sine=0.0,
    )
    reference_aligned: bool = True

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            "grid": self.grid.to_dict(),
            "time": self.time.to_dict(),
            "geometry": self.geometry.to_dict(),
            "model": self.model.to_dict(),
            "init": self.init.to_dict(),
            "reference_alignment": {"enabled": self.reference_aligned},
        }


@dataclass(frozen=True)
class KineticElectronModelConfig:
    r"""Gradients and ratios for a kinetic-electron Cyclone-base-case setup.

    Gradients are :math:`a/L_T` and :math:`a/L_n`, as in :class:`ModelConfig`.
    """

    tprim_i: float = 2.49
    tprim_e: float = 2.49
    fprim: float = 0.8
    Te_over_Ti: float = 1.0
    mass_ratio: float = REFERENCE_MASS_RATIO
    nu_i: float = 0.0
    nu_e: float = 0.0
    beta: float = 1.0e-5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KBMBaseCase:
    """Parameters for an electromagnetic KBM benchmark."""

    grid: GridConfig = GridConfig(
        Nx=1,
        Ny=16,
        Nz=96,
        Lx=62.8,
        Ly=62.8,
        boundary="linked",
        y0=10.0,
        ntheta=32,
        nperiod=2,
    )
    time: TimeConfig = TimeConfig(
        t_max=40.0,
        dt=0.01,
        method="rk4",
    )
    geometry: GeometryConfig = GeometryConfig(R0=2.77778)
    model: KineticElectronModelConfig = KineticElectronModelConfig(beta=0.015)
    init: InitializationConfig = InitializationConfig(
        init_field="all",
        init_amp=1.0e-10,
        gaussian_init=True,
    )

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {
            "grid": self.grid.to_dict(),
            "time": self.time.to_dict(),
            "geometry": self.geometry.to_dict(),
            "model": self.model.to_dict(),
            "init": self.init.to_dict(),
        }


__all__ = [
    "CycloneBaseCase",
    "GeometryConfig",
    "GridConfig",
    "InitializationConfig",
    "KBMBaseCase",
    "KineticElectronModelConfig",
    "ModelConfig",
    "REFERENCE_ELECTRON_MASS",
    "REFERENCE_MASS_RATIO",
    "TimeConfig",
    "RETIRED_METHODS",
    "method_error",
    "explicit_method_default_cfl_fac",
    "resolve_cfl_fac",
    "resolve_nonlinear_cfl_fac",
]


# ---- deck configuration, lifted from workflows/runtime/config.py ----
# RuntimeConfig, aliased Case, is the type a user meets first, and it sat in
# the deepest layer while geometry imported it from the shallowest -- the worst
# inversion in the dependency graph. The deck model depended on nothing but
# this file, so it belongs here.


@dataclass(frozen=True)
class RuntimeSpeciesConfig:
    """Single species definition for runtime-configured simulations."""

    name: str = "ion"
    charge: float = 1.0
    mass: float = 1.0
    density: float = 1.0
    temperature: float = 1.0
    tprim: float = 2.49
    fprim: float = 0.8
    nu: float = 0.0
    kinetic: bool = True
    #: Laguerre / Hermite moments this species keeps, at most the ``[run]`` ``Nl``
    #: / ``Nm`` that sizes the state; ``None`` keeps all of them.
    Nl: int | None = None
    Nm: int | None = None
    #: ``"hypercollision"`` damps a band of high Hermite moments with
    #: ``|k_z|``-scaled hypercollisions; ``"reflectionless"`` absorbs the
    #: outgoing Hermite flux at the last moment instead (Kanekar et al. 2015).
    hermite_closure: str = "hypercollision"

    def __post_init__(self) -> None:
        positive = ("mass", "density", "temperature")
        for key in ("charge", *positive, "tprim", "fprim", "nu"):
            value = float(getattr(self, key))
            need = " and positive" if key in positive else ""
            need = " and nonzero" if key == "charge" else need
            if (
                not math.isfinite(value)
                or (key in positive and value <= 0)
                or (key == "charge" and value == 0)
            ):
                raise ValueError(
                    f"[[species]] {self.name!r}: {key} must be finite{need}, "
                    f"got {value}"
                )
        for name in ("Nl", "Nm"):
            value = getattr(self, name)
            if value is not None and int(value) < 1:
                raise ValueError(f"[[species]] {name} must be a positive integer")
        if self.hermite_closure not in ("hypercollision", "reflectionless"):
            raise ValueError(
                "species hermite_closure must be 'hypercollision' or "
                f"'reflectionless', got {self.hermite_closure!r}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimePhysicsConfig:
    """Physics-family toggles independent from benchmark case names."""

    reduced_model: str = "gyrokinetic"
    linear: bool = True
    nonlinear: bool = False
    electrostatic: bool = True
    electromagnetic: bool = False
    use_apar: bool = False
    use_bpar: bool = False
    adiabatic_electrons: bool = True
    adiabatic_ions: bool = False
    tau_e: float = 1.0
    beta: float = 0.0
    exb_shear: float = 0.0
    zonal_flow: Any = ()
    collisions: bool = True
    hypercollisions: bool = True

    def __post_init__(self) -> None:
        if isinstance(self.zonal_flow, list):  # a TOML list round-trips as a tuple
            object.__setattr__(self, "zonal_flow", tuple(self.zonal_flow))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeCollisionConfig:
    """Collision and end-damping parameters."""

    nu_hermite: float = 1.0
    nu_laguerre: float = 2.0
    nu_hyper: float = 0.0
    p_hyper: float = 4.0
    nu_hyper_l: float = 0.0
    nu_hyper_m: float = 1.0
    nu_hyper_m_const: float | None = None
    nu_hyper_lm: float = 0.0
    p_hyper_l: float = 6.0
    p_hyper_m: float | None = None
    p_hyper_lm: float = 6.0
    D_hyper: float = 0.0
    p_hyper_kperp: float = 2.0
    # Reference nonlinear dissipation path: kz-proportional hypercollisions.
    hypercollisions_const: float = 0.0
    hypercollisions_kz: float = 1.0
    damp_ends_widthfrac: float = 0.125
    #: Opt-in beta=0 electron-ion model with fixed ion flow (Dougherty only).
    electron_ion: bool = False

    def __post_init__(self) -> None:
        self._check_declared_velocity_regularization()

    def _check_declared_velocity_regularization(self) -> None:
        """Refuse a Laguerre sink that the selected branch cannot apply.

        ``nu_hyper_l`` and ``nu_hyper_lm`` reach the distribution only through
        the constant-coefficient hypercollision branch; the ``|k_z|`` branch
        carries no Laguerre index.  With the shipped defaults
        (``hypercollisions_const = 0``, ``hypercollisions_kz = 1``) a deck that
        declares a Laguerre sink therefore ran with **no** Laguerre sink and no
        diagnostic.  A declared regularization must act, so say so here instead
        of silently discarding it.
        """

        if self.hypercollisions_const != 0.0:
            return
        declared = {
            name: getattr(self, name)
            for name in ("nu_hyper_l", "nu_hyper_lm")
            if getattr(self, name) != 0.0
        }
        if not declared:
            return
        named = ", ".join(f"{k}={v!r}" for k, v in sorted(declared.items()))
        raise ValueError(
            f"[collisions] declares a Laguerre hypercollision sink ({named}) "
            "while hypercollisions_const = 0.0, so the constant-coefficient "
            "branch that carries the Laguerre index is off and the sink would "
            "be silently inert. Set hypercollisions_const = 1.0 to apply it "
            "(and nu_hyper_m_const = 0.0 to keep the |k_z| branch as the only "
            "Hermite damping), or remove the Laguerre coefficients."
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeNormalizationConfig:
    """Normalization contract selection + optional explicit overrides."""

    contract: str = "cyclone"
    rho_star: float | None = None
    omega_d_scale: float | None = None
    omega_star_scale: float | None = None
    diagnostic_norm: str = "rho_star"
    flux_scale: float = 1.0
    wphi_scale: float = 1.0

    def __post_init__(self) -> None:
        diagnostic_norm = str(self.diagnostic_norm).strip().lower()
        object.__setattr__(self, "diagnostic_norm", diagnostic_norm)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeTermsConfig:
    """Term toggles for assembly; applies to linear and nonlinear paths."""

    streaming: float = 1.0
    mirror: float = 1.0
    curvature: float = 1.0
    gradb: float = 1.0
    diamagnetic: float = 1.0
    collisions: float = 1.0
    hypercollisions: float = 1.0
    hyperdiffusion: float = 0.0
    end_damping: float = 1.0
    apar: float = 1.0
    bpar: float = 1.0
    nonlinear: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeExpertConfig:
    """Advanced runtime controls that should rarely be needed."""

    fixed_mode: bool = False
    iky_fixed: int | None = None
    ikx_fixed: int | None = None
    source: str = "default"
    phi_ext: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeOutputConfig:
    """Artifact-output controls for runtime executable entry points."""

    path: str | None = None
    restart: bool = False
    restart_if_exists: bool = False
    save_for_restart: bool = True
    restart_to_file: str | None = None
    restart_from_file: str | None = None
    restart_with_perturb: bool = False
    append_on_restart: bool = True
    # In-memory sibling of the restart controls above: carry a converged state
    # from one point of a repeated workload (ky scan, parameter scan) to the
    # next instead of restarting every point from the cold initial condition.
    # It has no effect on a single run, which never has a predecessor.
    # Off by default, on measurement rather than caution: the certified
    # adaptive eigensolver's cost is a fixed-size filtered Arnoldi that does
    # not shrink with a better starting vector, and on a fixed-horizon time
    # integration a warm seed removes a startup transient that the benchmark
    # parity decks are pinned to reproduce. See docs/performance.rst.
    warm_start: bool = False
    resolved_diagnostics: bool = True
    # Record the free-energy budget of the step at every diagnostic row (nonlinear
    # runs). Off by default: it costs one more right-hand side per row.
    free_energy_budget: bool = False
    # Whether a completed run draws its own figures beside its output. On by
    # default: a saved bundle nobody plotted is a run nobody looked at. Set
    # false (or pass --no-plots) on batch surfaces that only want the data.
    plots: bool = True
    restart_scale: float = 1.0
    nsave: int = 10000
    time_interval: float | None = None

    def __post_init__(self) -> None:
        if self.time_interval is not None and (
            isinstance(self.time_interval, bool)
            or not math.isfinite(self.time_interval)
            or self.time_interval <= 0
        ):
            raise ValueError("output.time_interval must be finite and positive")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeQuasilinearConfig:
    """Quasilinear transport diagnostics computed from linear states."""

    enabled: bool = False
    mode: str = "weights"
    saturation_rule: str = "none"
    amplitude_normalization: str = "phi_rms"
    kperp_average: str = "phi_weighted"
    csat: float = 1.0
    gamma_floor: float = 0.0
    include_stable_modes: bool = False
    channels: Tuple[str, ...] = ("es",)
    output_path: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.channels, str):
            channels = (self.channels,)
        else:
            channels = tuple(self.channels)
        object.__setattr__(self, "channels", channels)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Every strategy a deck may name. Named rather than inlined because consumers
# have to classify the whole set, beyond the value in front of them: the ky
# scan decides per strategy whether it describes the scan or the solve, and it
# checks that decision against this set so a strategy added here cannot reach a
# worker unclassified.
PARALLEL_STRATEGIES = frozenset(
    {
        "serial",
        "batch",
        "combined_ky",
        "shard_map",
        "velocity",
    }
)


@dataclass(frozen=True)
class RuntimeParallelConfig:
    """Parallel-execution policy for independent scans and future sharded paths."""

    strategy: str = "serial"
    axis: str = "ky"
    batch_size: int | None = None
    num_devices: int | None = None
    strict_identity: bool = True
    backend: str = "auto"
    auto: bool = False

    def __post_init__(self) -> None:
        strategy = str(self.strategy).strip().lower().replace("-", "_")
        strategy_aliases = {
            "none": "serial",
            "off": "serial",
            "batch_ky": "combined_ky",
            "combinedky": "combined_ky",
        }
        strategy = strategy_aliases.get(strategy, strategy)
        axis = str(self.axis).strip().lower().replace("-", "_")
        if (
            strategy == "state"
            or strategy == "velocity"
            and axis not in {"s", "species"}
        ):
            raise ValueError(  # removed linear routes: no gain over a serial solve
                f"[parallel] strategy='{strategy}', axis='{axis}' was removed; use axis="
                "'species', `gkx scan --workers N`, or (nonlinear) strategy='shard_map'"
            )
        if strategy not in PARALLEL_STRATEGIES:
            raise ValueError(f"Unknown parallel strategy '{self.strategy}'")
        if not axis:
            raise ValueError("parallel axis must be nonempty")
        if bool(self.auto):
            # auto resolves strategy and axis from the visible devices, so an
            # explicit disagreeing request is a conflict to report, not a
            # preference to silently overrule.
            if strategy not in {"serial", "shard_map"}:
                raise ValueError(
                    f"[parallel] auto=true resolves to strategy='shard_map', "
                    f"which conflicts with strategy='{self.strategy}'"
                )
            strategy = "shard_map"
            if axis not in {"ky", "species_hermite", "velocity", "s_m"}:
                raise ValueError(
                    f"[parallel] auto=true resolves to axis='species_hermite', "
                    f"which conflicts with axis='{self.axis}'"
                )
            axis = "species_hermite"
        if self.batch_size is not None and int(self.batch_size) < 1:
            raise ValueError("parallel batch_size must be >= 1 when provided")
        if self.num_devices is not None and int(self.num_devices) < 1:
            raise ValueError("parallel num_devices must be >= 1 when provided")

        object.__setattr__(self, "strategy", strategy)
        object.__setattr__(self, "axis", axis)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuntimeRunConfig:
    """The deck's ``[run]`` selections: which mode, at which velocity resolution.

    These are per-call selections rather than physical model parameters, which
    is why they sit apart from the physics sections. They are still part of the
    case: a deck that asks for ``Nl = 16, Nm = 48`` and a prepared simulation
    that quietly builds ``4, 8`` are not the same calculation.

    ``None`` means the deck did not say, and the caller or the runtime default
    decides. It is distinct from a value the deck chose.
    """

    ky: float | None = None
    kx: float | None = None
    Nl: int | None = None
    Nm: int | None = None
    #: Nodal magnetic-moment grid instead of the Laguerre expansion: its
    #: ``vperp_max`` cutoff (``inf`` for Gauss-Laguerre). ``Nl`` is then the
    #: number of nodes. ``None`` keeps Laguerre.
    mu_vperp_max: float | None = None
    solver: str | None = None
    method: str | None = None
    dt: float | None = None
    steps: int | None = None

    def __post_init__(self) -> None:
        for name in ("Nl", "Nm", "steps"):
            value = getattr(self, name)
            if value is None:
                continue
            coerced = int(value)
            if coerced <= 0:
                raise ValueError(f"[run] {name} must be a positive integer")
            object.__setattr__(self, name, coerced)
        for name in ("ky", "kx", "dt", "mu_vperp_max"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, float(value))

    def is_empty(self) -> bool:
        """True when the deck carried no ``[run]`` table worth preserving."""

        return all(getattr(self, f.name) is None for f in dataclasses.fields(self))

    def to_dict(self) -> Dict[str, Any]:
        return {
            f.name: getattr(self, f.name)
            for f in dataclasses.fields(self)
            if getattr(self, f.name) is not None
        }


@dataclass(frozen=True)
class RuntimeConfig:
    """Unified simulation config for runtime-driven GK runs."""

    grid: GridConfig = GridConfig()
    time: TimeConfig = TimeConfig()
    geometry: GeometryConfig = GeometryConfig()
    init: InitializationConfig = InitializationConfig()
    species: Tuple[RuntimeSpeciesConfig, ...] = (RuntimeSpeciesConfig(),)
    physics: RuntimePhysicsConfig = RuntimePhysicsConfig()
    collisions: RuntimeCollisionConfig = RuntimeCollisionConfig()
    normalization: RuntimeNormalizationConfig = RuntimeNormalizationConfig()
    terms: RuntimeTermsConfig = RuntimeTermsConfig()
    expert: RuntimeExpertConfig = RuntimeExpertConfig()
    output: RuntimeOutputConfig = RuntimeOutputConfig()
    quasilinear: RuntimeQuasilinearConfig = RuntimeQuasilinearConfig()
    parallel: RuntimeParallelConfig = RuntimeParallelConfig()
    run: RuntimeRunConfig = RuntimeRunConfig()
    #: The deck's ``[fit]`` table as sorted ``(key, value)`` pairs: the growth-rate
    #: window options ``gkx.solve`` and ``gkx run`` both pass to the linear fit.
    fit: Tuple[Tuple[str, Any], ...] = ()
    source_dir: str | None = dataclasses.field(default=None, compare=False, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "grid": self.grid.to_dict(),
            "time": self.time.to_dict(),
            "geometry": self.geometry.to_dict(),
            "init": self.init.to_dict(),
            "species": [s.to_dict() for s in self.species],
            "physics": self.physics.to_dict(),
            "collisions": self.collisions.to_dict(),
            "normalization": self.normalization.to_dict(),
            "terms": self.terms.to_dict(),
            "expert": self.expert.to_dict(),
            "output": self.output.to_dict(),
            "quasilinear": self.quasilinear.to_dict(),
            "parallel": self.parallel.to_dict(),
            # Emitted only when the deck carried a [run] table. A deck without
            # one round-trips byte-identically; a deck with one stops losing it.
            **({} if self.run.is_empty() else {"run": self.run.to_dict()}),
            **({"fit": dict(self.fit)} if self.fit else {}),
        }

    def replace(self, **changes: Any) -> "RuntimeConfig":
        """Return a validated copy with ``changes`` applied.

        The dataclass is frozen, so this is the supported way to derive a case.
        The copy is validated before it is returned, so a scan fails on the case
        it built, and relative file paths resolve against the deck directory.
        """

        updated = dataclasses.replace(self, **changes)
        updated = anchor_case_paths(updated, self.source_dir)
        updated.validate()
        return updated

    def with_species_fallback(
        self,
        Nl: int,
        Nm: int,
        table: Mapping[Tuple[int, int], Tuple[Tuple[int, int], ...]],
    ) -> Tuple["RuntimeConfig", int, int]:
        """The config at per-species moment counts, with the ``(Nl, Nm)`` of its state.

        Applies when ``(Nl, Nm)`` is a generic fallback (a key of ``table``), no kinetic
        species names counts, and one is at least 4x faster than another (kinetic
        electrons): the slower species take ``table[Nl, Nm][0]``, the faster ``[1]``.
        Otherwise ``self`` and ``(Nl, Nm)`` come back unchanged.
        """

        kinetic = [s for s in self.species if s.kinetic]
        speed = [(s.temperature / s.mass) ** 0.5 for s in kinetic]
        counts = table.get((Nl, Nm))
        if counts is None or any(s.Nl or s.Nm for s in kinetic):
            return self, Nl, Nm
        if len(kinetic) < 2 or max(speed) < 4 * min(speed):
            return self, Nl, Nm
        pick = iter(counts[v > 2 * min(speed)] for v in speed)
        species = tuple(
            dataclasses.replace(s, **dict(zip(("Nl", "Nm"), next(pick))))
            if s.kinetic
            else s
            for s in self.species
        )
        used = [counts[v > 2 * min(speed)] for v in speed]
        cfg = self.replace(species=species)
        return cfg, max(u[0] for u in used), max(u[1] for u in used)

    def _electron_ion_rates(self) -> tuple[float, ...] | None:
        """Separate e-i rates for the scoped beta=0, fixed-ion-flow model."""

        if not self.collisions.electron_ion:
            return None
        ions = [s for s in self.species if s.charge > 0]
        electrons = [s for s in self.species if s.charge == -1]
        if len(self.species) != 2 or len(ions) != 1 or len(electrons) != 1:
            raise ValueError("electron_ion requires one kinetic ion and one electron")
        ion, electron = ions[0], electrons[0]
        if not all(
            math.isfinite(v) and v > 0
            for s in self.species
            for v in (s.mass, s.density, s.temperature)
        ) or not all(math.isfinite(s.nu) and s.nu >= 0 for s in self.species):
            raise ValueError(
                "electron_ion requires finite positive species data and nu>=0"
            )
        if not all(s.kinetic for s in self.species) or not math.isclose(
            electron.density, ion.charge * ion.density, rel_tol=1e-10, abs_tol=1e-12
        ):
            raise ValueError("electron_ion requires kinetic, quasineutral species")
        if (
            self.physics.electromagnetic
            or not self.physics.electrostatic
            or self.physics.beta != 0
            or self.physics.use_apar
            or self.physics.use_bpar
            or self.physics.adiabatic_electrons
            or self.physics.adiabatic_ions
        ):
            raise ValueError("electron_ion supports electrostatic beta=0 only")
        if (
            self.time.collision_operator.strip().lower() != "lenard_bernstein"
            or self.collisions.nu_hermite != 1
            or self.collisions.nu_laguerre != 2
            or not self.physics.collisions
            or self.terms.collisions == 0
        ):
            raise ValueError(
                "electron_ion requires enabled standard Dougherty collisions"
            )
        if (
            self.run.mu_vperp_max is not None
            or self.parallel.strategy != "serial"
            or self.parallel.auto
            or any(s.Nl or s.Nm for s in self.species)
        ):
            raise ValueError(
                "electron_ion requires uniform, unsharded Laguerre moments"
            )
        return tuple(ion.charge * s.nu if s.charge < 0 else 0.0 for s in self.species)

    def validate(self) -> "RuntimeConfig":
        """Check disagreements between sections and return ``self``."""

        errors: list[str] = []
        if not self.species:
            errors.append("a case needs at least one species")
        kinetic = [s for s in self.species if getattr(s, "kinetic", False)]
        if not kinetic:
            errors.append("a case needs at least one kinetic species")
        if bool(self.physics.linear) and bool(self.physics.nonlinear):
            errors.append("physics.linear and physics.nonlinear cannot both be true")
        flow = self.physics.exb_shear != 0.0 or len(self.physics.zonal_flow)
        if flow and not self.physics.nonlinear:
            errors.append("exb_shear or zonal_flow needs physics.nonlinear = true")
        laguerre_sink_declared = any(
            float(getattr(self.collisions, name)) != 0.0
            for name in ("nu_hyper_l", "nu_hyper_lm")
        )
        if laguerre_sink_declared and not bool(self.physics.hypercollisions):
            errors.append(
                "a declared Laguerre hypercollision sink requires "
                "physics.hypercollisions = true"
            )
        if laguerre_sink_declared and float(self.terms.hypercollisions) == 0.0:
            errors.append(
                "a declared Laguerre hypercollision sink requires a nonzero "
                "terms.hypercollisions weight"
            )
        if float(self.time.dt) <= 0.0:
            errors.append("time.dt must be positive")
        if float(self.time.t_max) <= 0.0:
            errors.append("time.t_max must be positive")
        if (
            self.geometry.model in {"vmec", "desc", "gvec"}
            and not self.geometry.vmec_file
        ):
            errors.append(
                f"model = '{self.geometry.model}' requires geometry.equilibrium_file"
            )
        errors.extend(field_line_errors(self))
        errors.extend(open_line_errors(self, nonlinear=bool(self.physics.nonlinear)))
        if errors:
            raise ValueError("invalid case: " + "; ".join(errors))
        warn_short_field_line(self)
        return self

    def summary(self) -> Dict[str, Any]:
        """Return the scalars that identify this case in a log or a report."""

        return {
            "geometry_model": self.geometry.model,
            "n_species": len(self.species),
            "n_kinetic_species": sum(
                1 for s in self.species if getattr(s, "kinetic", False)
            ),
            "linear": bool(self.physics.linear),
            "nonlinear": bool(self.physics.nonlinear),
            "electromagnetic": bool(getattr(self.physics, "electromagnetic", False)),
            "grid": {
                "Nx": self.grid.Nx,
                "Ny": self.grid.Ny,
                "Nz": self.grid.Nz,
                "y0": self.grid.y0,
            },
            "time": {
                "t_max": self.time.t_max,
                "dt": self.time.dt,
                "method": self.time.method,
                "fixed_dt": self.time.fixed_dt,
            },
        }

    def to_toml(self, path: str | Path) -> Path:
        """Write this case as TOML and return the path written.

        The text round-trips through ``gkx.load``: what is written is what the
        loader reads back, so a case saved from Python and a case edited by hand
        are the same object to the runtime.
        """

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(deck_text(self.to_dict()), encoding="utf-8")
        return target


def _toml_value(value: Any) -> str:
    """Render one scalar or flat array as TOML text."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    raise TypeError(f"unsupported resolved-deck value: {value!r}")


def deck_text(data: dict[str, Any], *, header: tuple[str, ...] = ()) -> str:
    """Render deck data as TOML, with an optional comment header.

    This is the single renderer. ``resolved_deck_text`` supplies the equilibrium
    shorthand's header and delegates here, so a case written by ``Case.to_toml``
    and a deck written by the shorthand share one serializer and cannot drift
    apart in quoting or table ordering.
    """

    lines = list(header)
    tables = {
        key: value
        for key, value in data.items()
        if isinstance(value, dict)
        or (
            isinstance(value, list)
            and value
            and all(isinstance(v, dict) for v in value)
        )
    }
    for key, value in data.items():
        if key not in tables and value is not None:
            lines.append(f"{key} = {_toml_value(value)}")
    for key, value in tables.items():
        items = value if isinstance(value, list) else [value]
        marker = f"[[{key}]]" if isinstance(value, list) else f"[{key}]"
        for item in items:
            lines.append("")
            lines.append(marker)
            # TOML has no null. A field left as None is absent from the file,
            # which is exactly how the loader spells "use the default", so a
            # written case reloads to the case that wrote it.
            lines.extend(
                f"{k} = {_toml_value(v)}" for k, v in item.items() if v is not None
            )
    return "\n".join(lines) + "\n"


Case = RuntimeConfig
