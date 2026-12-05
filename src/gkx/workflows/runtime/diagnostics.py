"""Runtime linear-fit and quasilinear diagnostic helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any
import warnings

import numpy as np

from gkx.diagnostics.growth_rates import (
    invert_backward_euler,
    fit_growth_rate,
    fit_growth_rate_auto,
    fit_growth_rate_auto_with_stats,
    fit_growth_rate_uncertainty,
    fit_growth_rate_with_stats,
)
from gkx.diagnostics.modes import (
    extract_eigenfunction,
    extract_mode_time_series,
)
from gkx.diagnostics.quasilinear_transport import compute_quasilinear_from_linear_state
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import linear_terms_to_term_config
from gkx.workflows.runtime.results import RuntimeLinearResult

__all__ = [
    "RuntimeLinearFitResult",
    "ensure_finite_linear_history",
    "finalize_runtime_linear_quasilinear",
    "fit_runtime_linear_diagnostics",
    "half_horizon_settled_probe",
    "refit_runtime_linear_trajectory",
    "warn_if_growth_unresolved",
]

#: Finite amplitudes beyond this scale are numerical overflow, not physics: a
#: linear mode history this large means the integration blew up before hitting
#: inf, and any growth fit through it would be confidently wrong.
_OVERFLOW_AMPLITUDE = 1.0e30


def _fit_signal_key(fit_signal: str) -> str:
    fit_key = fit_signal.strip().lower()
    if fit_key not in {"phi", "density", "auto"}:
        raise ValueError("fit_signal must be 'phi', 'density', or 'auto'")
    return fit_key


def ensure_finite_linear_history(name: str, values: np.ndarray | None) -> None:
    """Reject non-finite or overflow-scale histories before any growth fit."""

    if values is None:
        return
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(
            f"linear integration produced a non-finite {name} history; "
            "reduce the timestep or select a stable integration policy"
        )
    peak = float(np.max(np.abs(values)))
    if peak > _OVERFLOW_AMPLITUDE:
        raise FloatingPointError(
            f"linear integration produced an overflowing {name} history "
            f"(|{name}| up to {peak:.3g} exceeds {_OVERFLOW_AMPLITUDE:.0e}), "
            "which indicates timestep instability; reduce dt or select a "
            "stable integration policy"
        )


@dataclass(frozen=True)
class RuntimeLinearFitResult:
    """Linear runtime fit payload before diagnostic normalization."""

    gamma: float
    omega: float
    signal: np.ndarray
    z: np.ndarray
    eigenfunction: np.ndarray | None
    fit_window_tmin: float | None
    fit_window_tmax: float | None
    fit_signal_used: str
    # Fit-quality diagnostics over the selected window.
    gamma_stderr: float | None = None
    omega_stderr: float | None = None
    fit_r2: float | None = None
    fit_settled: bool | None = None
    # Implicit runs: the fit before the backward-Euler inversion.
    gamma_uncorrected: float | None = None
    omega_uncorrected: float | None = None


@dataclass(frozen=True)
class _RuntimeLinearFitInputs:
    """Validated arrays and mode-selection policy for a linear fit."""

    fit_key: str
    t: np.ndarray
    phi: np.ndarray
    density: np.ndarray | None
    z: np.ndarray


@dataclass(frozen=True)
class _RuntimeLinearFitCandidate:
    """Candidate growth/frequency fit for one diagnostic channel."""

    signal_name: str
    signal: np.ndarray
    gamma: float
    omega: float
    fit_window_tmin: float | None
    fit_window_tmax: float | None
    score: float


@dataclass(frozen=True)
class _RuntimeLinearFitOptions:
    """Windowing and mode policy for runtime linear fits."""

    mode_method: str
    auto_window: bool
    tmin: float | None
    tmax: float | None
    window_fraction: float
    min_points: int
    start_fraction: float
    growth_weight: float
    require_positive: bool
    min_amp_fraction: float
    window_method: str


def finalize_runtime_linear_quasilinear(
    result: RuntimeLinearResult,
    *,
    enabled: bool,
    cfg: Any,
    grid: Any,
    geom: Any,
    params: Any,
    terms: Any,
    Nl: int,
    Nm: int,
    solver_name: str,
    species_names: tuple[str, ...],
    return_state_requested: bool,
    state_for_quasilinear: np.ndarray | None = None,
    status_callback: Any | None = None,
) -> RuntimeLinearResult:
    """Attach optional quasilinear diagnostics to a linear runtime result."""

    ql_payload = None
    state_for_ql = (
        state_for_quasilinear if state_for_quasilinear is not None else result.state
    )
    if enabled:
        if state_for_ql is None:
            raise RuntimeError("quasilinear diagnostics require a final linear state")
        ql_cfg = cfg.quasilinear
        if status_callback is not None:
            status_callback("computing quasilinear transport weights")
        cache = build_linear_cache(grid, geom, params, Nl, Nm)
        ql_payload = compute_quasilinear_from_linear_state(
            state_for_ql,
            cache=cache,
            grid=grid,
            geom=geom,
            params=params,
            ky=float(result.ky),
            gamma=float(result.gamma),
            omega=float(result.omega),
            terms=linear_terms_to_term_config(terms),
            mode=str(ql_cfg.mode),
            saturation_rule=str(ql_cfg.saturation_rule),
            amplitude_normalization=str(ql_cfg.amplitude_normalization),
            kperp_average=str(ql_cfg.kperp_average),
            csat=float(ql_cfg.csat),
            gamma_floor=float(ql_cfg.gamma_floor),
            include_stable_modes=bool(ql_cfg.include_stable_modes),
            channels=ql_cfg.channels,
            species_names=species_names,
            flux_scale=float(cfg.normalization.flux_scale),
            metadata={
                "runtime_config_enabled": True,
                "solver": solver_name,
            },
        ).to_dict()
        if status_callback is not None:
            status_callback("quasilinear transport weights complete")
    return replace(
        result,
        state=result.state if return_state_requested else None,
        quasilinear=ql_payload,
    )


def _resolved_fit_bounds(
    t_arr: np.ndarray,
    tmin_fit: float | None,
    tmax_fit: float | None,
) -> tuple[float | None, float | None]:
    if t_arr.size == 0:
        return None, None
    tmin_use = float(tmin_fit) if tmin_fit is not None else float(t_arr[0])
    tmax_use = float(tmax_fit) if tmax_fit is not None else float(t_arr[-1])
    return tmin_use, tmax_use


def _prepare_runtime_linear_fit_inputs(
    *,
    t: np.ndarray,
    phi_t: np.ndarray,
    density_t: np.ndarray | None,
    z: np.ndarray,
    fit_signal: str,
) -> _RuntimeLinearFitInputs:
    """Normalize fit arrays and validate the requested diagnostic channel."""

    fit_key = str(fit_signal).strip().lower()
    if fit_key not in {"phi", "density", "auto"}:
        raise ValueError("fit_signal must be 'phi', 'density', or 'auto'")
    inputs = _RuntimeLinearFitInputs(
        fit_key=fit_key,
        t=np.asarray(t, dtype=float),
        phi=np.asarray(phi_t),
        density=None if density_t is None else np.asarray(density_t),
        z=np.asarray(z, dtype=float),
    )
    for name, values in (
        ("time", inputs.t),
        ("field", inputs.phi),
        ("density", inputs.density),
    ):
        ensure_finite_linear_history(name, values)
    return inputs


def _fit_auto_candidate(
    *,
    name: str,
    data: np.ndarray,
    inputs: _RuntimeLinearFitInputs,
    selection: Any,
    options: _RuntimeLinearFitOptions,
) -> _RuntimeLinearFitCandidate:
    """Fit and score one channel for automatic runtime fit-signal selection.

    ``auto`` chooses the diagnostic channel, never the fit window: with
    ``auto_window`` off, each candidate is fitted over the requested window so
    the selected channel reports the same gamma/omega an explicit
    ``fit_signal`` request for that channel would.
    """

    signal = np.asarray(
        extract_mode_time_series(data, selection, method=options.mode_method)
    )
    tmin: float | None
    tmax: float | None
    if options.auto_window:
        gamma, omega, tmin, tmax, r2, r2_phase = fit_growth_rate_auto_with_stats(
            inputs.t,
            signal,
            window_fraction=options.window_fraction,
            min_points=options.min_points,
            start_fraction=options.start_fraction,
            growth_weight=options.growth_weight,
            require_positive=options.require_positive,
            min_amp_fraction=options.min_amp_fraction,
            window_method=options.window_method,
        )
    else:
        gamma, omega, r2, r2_phase = fit_growth_rate_with_stats(
            inputs.t,
            signal,
            tmin=options.tmin,
            tmax=options.tmax,
        )
        tmin, tmax = _resolved_fit_bounds(inputs.t, options.tmin, options.tmax)
    score = float(r2) + 0.2 * float(r2_phase) + options.growth_weight * float(gamma)
    return _RuntimeLinearFitCandidate(
        signal_name=name,
        signal=signal,
        gamma=float(gamma),
        omega=float(omega),
        fit_window_tmin=tmin,
        fit_window_tmax=tmax,
        score=score,
    )


def _choose_auto_runtime_linear_fit(
    inputs: _RuntimeLinearFitInputs,
    *,
    selection: Any,
    options: _RuntimeLinearFitOptions,
) -> _RuntimeLinearFitCandidate:
    """Choose between phi and density using the runtime automatic fit score."""

    candidates = [
        _fit_auto_candidate(
            name="phi",
            data=inputs.phi,
            inputs=inputs,
            selection=selection,
            options=options,
        )
    ]
    if inputs.density is not None:
        candidates.append(
            _fit_auto_candidate(
                name="density",
                data=inputs.density,
                inputs=inputs,
                selection=selection,
                options=options,
            )
        )
    return max(candidates, key=lambda candidate: candidate.score)


def _fit_requested_runtime_linear_signal(
    inputs: _RuntimeLinearFitInputs,
    *,
    selection: Any,
    options: _RuntimeLinearFitOptions,
) -> _RuntimeLinearFitCandidate:
    """Fit the explicitly requested phi or density runtime signal."""

    use_density = inputs.fit_key == "density" and inputs.density is not None
    signal_name = "density" if use_density else "phi"
    source = inputs.density if use_density else inputs.phi
    assert source is not None
    signal = np.asarray(
        extract_mode_time_series(source, selection, method=options.mode_method)
    )
    fit_tmin: float | None
    fit_tmax: float | None
    if options.auto_window:
        gamma, omega, fit_tmin, fit_tmax = fit_growth_rate_auto(
            inputs.t,
            signal,
            window_fraction=options.window_fraction,
            min_points=options.min_points,
            start_fraction=options.start_fraction,
            growth_weight=options.growth_weight,
            require_positive=options.require_positive,
            min_amp_fraction=options.min_amp_fraction,
            window_method=options.window_method,
        )
    else:
        gamma, omega = fit_growth_rate(
            inputs.t,
            signal,
            tmin=options.tmin,
            tmax=options.tmax,
        )
        fit_tmin, fit_tmax = _resolved_fit_bounds(
            inputs.t,
            options.tmin,
            options.tmax,
        )
    return _RuntimeLinearFitCandidate(
        signal_name=signal_name,
        signal=signal,
        gamma=float(gamma),
        omega=float(omega),
        fit_window_tmin=fit_tmin,
        fit_window_tmax=fit_tmax,
        score=float("nan"),
    )


def _extract_runtime_linear_eigenfunction(
    inputs: _RuntimeLinearFitInputs,
    *,
    selection: Any,
    fit_window_tmin: float | None,
    fit_window_tmax: float | None,
) -> np.ndarray | None:
    """Extract a phi eigenfunction, returning None when the SVD path is ill-conditioned."""

    try:
        return np.asarray(
            extract_eigenfunction(
                inputs.phi,
                inputs.t,
                selection,
                z=inputs.z,
                method="svd",
                tmin=fit_window_tmin,
                tmax=fit_window_tmax,
            )
        )
    except Exception:
        return None


def _runtime_linear_fit_statistics(
    t: np.ndarray,
    candidate: _RuntimeLinearFitCandidate,
) -> tuple[float | None, float | None, float | None]:
    """Return ``(gamma_stderr, omega_stderr, r2_log)`` for a fitted candidate.

    Kept separate from ``_prepare_runtime_linear_fit_inputs`` so fit-quality
    reporting composes with (and never alters) the overflow guards there.
    """

    try:
        stats = fit_growth_rate_uncertainty(
            np.asarray(t, dtype=float),
            np.asarray(candidate.signal),
            tmin=candidate.fit_window_tmin,
            tmax=candidate.fit_window_tmax,
        )
    except (ValueError, FloatingPointError):
        return None, None, None
    return float(stats.gamma_stderr), float(stats.omega_stderr), float(stats.r2_log)


def warn_if_growth_unresolved(
    *,
    gamma: float,
    t: np.ndarray,
    fit_window_tmin: float | None,
    fit_window_tmax: float | None,
    min_total_growth_times: float = 7.0,
    min_window_growth_times: float = 2.0,
) -> str | None:
    """Warn when a linear run is too short to resolve its fitted growth rate.

    The controlling parameter is the e-folding count ``N = gamma * t_max``.
    Fixed-horizon linear scans under-report growth one-sidedly downward when
    ``N`` is small -- measured at roughly 9-14% low for ``N ~ 2-3``, 1-6% for
    ``N ~ 5-6``, and under 0.5% for ``N >= 7`` -- so ``min_total_growth_times``
    defaults to 7. The message reports the achieved e-folding count and the
    horizon that would reach the threshold.

    Returns the emitted message, or ``None`` when the run is resolved. Only
    positive growth rates are checked: a decaying fit has no growth to
    resolve.
    """

    if not np.isfinite(gamma) or gamma <= 0.0:
        return None
    t_arr = np.asarray(t, dtype=float)
    t_span = float(t_arr[-1] - t_arr[0]) if t_arr.size > 1 else 0.0
    message: str | None = None
    e_foldings = gamma * t_span
    if e_foldings < min_total_growth_times:
        needed = min_total_growth_times / gamma
        message = (
            f"growth under-resolved: only {e_foldings:.2f} e-foldings over the "
            f"fit signal (want gamma*t_max >= {min_total_growth_times:g}); "
            f"expect a one-sided low bias in gamma -- extend the run to "
            f"t_max >~ {needed:.3g} (about {needed / max(t_span, 1e-30):.1f}x "
            "longer)"
        )
    elif fit_window_tmin is not None and fit_window_tmax is not None:
        window_growth = gamma * float(fit_window_tmax - fit_window_tmin)
        if window_growth < min_window_growth_times:
            message = (
                f"growth marginally resolved: fit window spans only "
                f"{window_growth:.2f} growth times (< "
                f"{min_window_growth_times:g}) -- increase t_max or steps"
            )
    if message is not None:
        warnings.warn(message, RuntimeWarning)
    return message


def half_horizon_settled_probe(
    t: np.ndarray,
    signal: np.ndarray,
    *,
    gamma: float,
    tmin: float | None,
    tmax: float | None,
    rel_tolerance: float = 0.05,
) -> tuple[float | None, bool | None]:
    """Re-fit the second half of the fit window and compare with the full fit.

    A converged linear run has reached its dominant eigenmode, so halving the
    window must not move gamma. Returns ``(relative_drift, settled)``, or
    ``(None, None)`` when the half window has too few points to fit. A drift
    above ``rel_tolerance`` also emits a ``RuntimeWarning``: the reported
    gamma is then still tracking a transient rather than an eigenvalue.
    """

    t_arr = np.asarray(t, dtype=float)
    lo = float(t_arr[0]) if tmin is None else float(tmin)
    hi = float(t_arr[-1]) if tmax is None else float(tmax)
    if not np.isfinite(gamma) or gamma == 0.0 or hi <= lo:
        return None, None
    try:
        half = fit_growth_rate_uncertainty(
            t_arr, np.asarray(signal), tmin=0.5 * (lo + hi), tmax=hi
        )
    except (ValueError, FloatingPointError):
        return None, None
    drift = float(abs(half.gamma - gamma) / abs(gamma))
    settled = bool(drift <= float(rel_tolerance))
    if not settled:
        warnings.warn(
            f"fit not settled: gamma moves {100.0 * drift:.1f}% (to "
            f"{half.gamma:.6g}) when the fit window is halved -- the mode has "
            "not reached exponential dominance; extend the run, or take the "
            'rightmost eigenvalue with run.solver = "krylov"',
            RuntimeWarning,
        )
    return drift, settled


def _select_runtime_linear_fit(
    inputs: _RuntimeLinearFitInputs,
    *,
    selection: Any,
    options: _RuntimeLinearFitOptions,
) -> _RuntimeLinearFitCandidate:
    """Select and fit the runtime diagnostic signal."""

    if inputs.fit_key == "auto":
        return _choose_auto_runtime_linear_fit(
            inputs,
            selection=selection,
            options=options,
        )
    return _fit_requested_runtime_linear_signal(
        inputs,
        selection=selection,
        options=options,
    )


def fit_runtime_linear_diagnostics(
    *,
    t: np.ndarray,
    phi_t: np.ndarray,
    density_t: np.ndarray | None,
    selection: Any,
    z: np.ndarray,
    fit_signal: str,
    mode_method: str,
    auto_window: bool,
    tmin: float | None,
    tmax: float | None,
    window_fraction: float,
    min_points: int,
    start_fraction: float,
    growth_weight: float,
    require_positive: bool,
    min_amp_fraction: float,
    window_method: str = "stationary",
    implicit_dt: float | None = None,
) -> RuntimeLinearFitResult:
    """Fit linear growth/frequency and extract the eigenfunction diagnostic.

    ``implicit_dt`` is the step of a backward-Euler trajectory: the reported
    rate is then :func:`~gkx.diagnostics.growth_rates.invert_backward_euler`
    of the fit, and every check on the trace uses the fitted rate. The map is
    exact for one eigenmode only: a fit window whose halves disagree, that grows
    under two e-folds or that beats is reported unmapped
    (``gamma == gamma_uncorrected``).
    """

    inputs = _prepare_runtime_linear_fit_inputs(
        t=t,
        phi_t=phi_t,
        density_t=density_t,
        z=z,
        fit_signal=fit_signal,
    )
    options = _RuntimeLinearFitOptions(
        mode_method=mode_method,
        auto_window=auto_window,
        tmin=tmin,
        tmax=tmax,
        window_fraction=window_fraction,
        min_points=min_points,
        start_fraction=start_fraction,
        growth_weight=growth_weight,
        require_positive=require_positive,
        min_amp_fraction=min_amp_fraction,
        window_method=window_method,
    )
    fit = _select_runtime_linear_fit(
        inputs,
        selection=selection,
        options=options,
    )
    t_w, t_half = inputs.t, 0.5 * float(inputs.t[0] + inputs.t[-1])
    rising = auto_window and fit.gamma > 0.0 and np.sum(inputs.t >= t_half) > 2
    late = fit_growth_rate(t_w, fit.signal, tmin=t_half) if rising else (0.0, 0.0)
    beat = late[0] * (float(t_w[-1]) - t_half) < -0.1  # falls >10% in its second half
    if beat:  # report the rate at the end of the run, where the slowest mode leads
        warnings.warn(
            f"the auto window rises (gamma = {fit.gamma:.4g}) inside a trace that "
            f"falls over its second half: a beat of damped modes; reporting the "
            f'late-half fit {late[0]:.4g} -- take run.solver = "krylov" for the '
            "rightmost eigenvalue",
            RuntimeWarning,
        )
        fit = replace(fit, gamma=late[0], omega=late[1], fit_window_tmin=t_half)
        fit = replace(fit, fit_window_tmax=float(t_w[-1]))
    eigenfunction = _extract_runtime_linear_eigenfunction(
        inputs,
        selection=selection,
        fit_window_tmin=fit.fit_window_tmin,
        fit_window_tmax=fit.fit_window_tmax,
    )
    gamma_stderr, omega_stderr, fit_r2 = _runtime_linear_fit_statistics(inputs.t, fit)
    unresolved = warn_if_growth_unresolved(
        gamma=fit.gamma,
        t=inputs.t,
        fit_window_tmin=fit.fit_window_tmin,
        fit_window_tmax=fit.fit_window_tmax,
    )
    _drift, fit_settled = half_horizon_settled_probe(
        inputs.t,
        fit.signal,
        gamma=fit.gamma,
        tmin=fit.fit_window_tmin,
        tmax=fit.fit_window_tmax,
    )
    one_mode = fit_settled is not False and not beat  # what the implicit map needs
    if fit_settled and fit.gamma > 0.0:  # conservative: >= 2 fitted and seen e-folds
        t_w, lo, hi = inputs.t, fit.fit_window_tmin, fit.fit_window_tmax
        log_amp = np.log(np.abs(np.asarray(fit.signal)) + 1e-300)
        ends = (t_w[0] if lo is None else lo, t_w[-1] if hi is None else hi)
        grown = np.diff(np.interp(ends, t_w, log_amp))[0]
        one_mode = one_mode and bool(grown >= 2.0)
        fit_settled = unresolved is None and one_mode
    fit_settled = False if beat else fit_settled
    gamma, omega = fit.gamma, fit.omega
    if implicit_dt is not None and not one_mode:
        warnings.warn(
            "implicit fit not settled to one mode (window halves differ by > 5%, "
            "under 2 e-folds, or a beat): backward-Euler map not applied, raw "
            "fit reported",
            RuntimeWarning,
        )
    elif implicit_dt is not None:
        sample_dt = float(np.median(np.diff(inputs.t)))
        gamma, omega, w = invert_backward_euler(gamma, omega, implicit_dt, sample_dt)
        if gamma_stderr is not None and omega_stderr is not None:
            gamma_stderr, omega_stderr = (
                float(np.hypot(w.real * gamma_stderr, w.imag * omega_stderr)),
                float(np.hypot(w.imag * gamma_stderr, w.real * omega_stderr)),
            )

    return RuntimeLinearFitResult(
        gamma=gamma,
        omega=omega,
        signal=fit.signal,
        z=inputs.z,
        eigenfunction=eigenfunction,
        fit_window_tmin=fit.fit_window_tmin,
        fit_window_tmax=fit.fit_window_tmax,
        fit_signal_used=fit.signal_name,
        gamma_stderr=gamma_stderr,
        omega_stderr=omega_stderr,
        fit_r2=fit_r2,
        fit_settled=fit_settled,
        gamma_uncorrected=None if implicit_dt is None else fit.gamma,
        omega_uncorrected=None if implicit_dt is None else fit.omega,
    )


def refit_runtime_linear_trajectory(
    result: RuntimeLinearResult,
    *,
    mode_method: str = "project",
    auto_window: bool = True,
    tmin: float | None = None,
    tmax: float | None = None,
    window_fraction: float = 0.3,
    min_points: int = 40,
    start_fraction: float = 0.2,
    growth_weight: float = 1.0,
    require_positive: bool = True,
    min_amp_fraction: float = 0.0,
    window_method: str = "stationary",
) -> RuntimeLinearResult:
    """Refit one stored trajectory without repeating its integration."""

    if result.t is None or result.field_history is None or result.z is None:
        raise ValueError("result must contain t, field_history, and z")
    fit = fit_runtime_linear_diagnostics(
        t=result.t,
        phi_t=result.field_history,
        density_t=None,
        selection=result.selection,
        z=result.z,
        fit_signal="phi",
        mode_method=mode_method,
        auto_window=auto_window,
        tmin=tmin,
        tmax=tmax,
        window_fraction=window_fraction,
        min_points=min_points,
        start_fraction=start_fraction,
        growth_weight=growth_weight,
        require_positive=require_positive,
        min_amp_fraction=min_amp_fraction,
        window_method=window_method,
        implicit_dt=result.implicit_dt,
    )
    return replace(
        result,
        gamma=float(fit.gamma),
        omega=float(fit.omega),
        signal=fit.signal,
        eigenfunction=fit.eigenfunction,
        fit_window_tmin=fit.fit_window_tmin,
        fit_window_tmax=fit.fit_window_tmax,
        fit_signal_used=fit.fit_signal_used,
        gamma_stderr=fit.gamma_stderr,
        omega_stderr=fit.omega_stderr,
        fit_r2=fit.fit_r2,
        fit_settled=fit.fit_settled,
        gamma_uncorrected=fit.gamma_uncorrected,
        omega_uncorrected=fit.omega_uncorrected,
    )
