"""Analysis helper tests for mode extraction and fit windows."""

from pathlib import Path

import numpy as np
import pytest

from gkx.diagnostics.saturation import (
    SaturationStopConfig,
    assess_saturation,
    make_saturation_check,
)
from gkx.diagnostics.analysis import (
    ModeSelection,
    _log_amp_phase,
    extract_mode,
    extract_eigenfunction,
    extract_mode_time_series,
    fit_growth_rate,
    fit_growth_rate_auto,
    fit_growth_rate_auto_with_stats,
    fit_growth_rate_uncertainty,
    fit_growth_rate_with_stats,
    instantaneous_growth_rate_from_phi,
    select_ky_index,
    select_fit_window,
    select_fit_window_loglinear,
    select_fit_window_stationary,
)
import json
from gkx.diagnostics.growth_rates import invert_backward_euler
from gkx.diagnostics import SimulationDiagnostics
from gkx.diagnostics.analysis import (
    CFL_TERM_UNRESOLVED,
    CFLScales,
    cfl_limiter_report,
    cfl_scales_from_array,
)
from gkx.diagnostics.metadata import CFL_SCALE_LABELS
from gkx.workflows.runtime.diagnostic_arrays import (
    concat_runtime_diagnostics,
    slice_runtime_diagnostics,
    stride_runtime_diagnostics,
    timestep_cost_payload,
    timestep_cost_report,
)
from dataclasses import replace
import matplotlib


def test_growth_rate_public_facades_point_to_numerical_owners() -> None:
    """Growth diagnostics keep stable imports with one owner per algorithm."""

    import gkx.diagnostics.analysis as analysis
    import gkx.diagnostics.growth_rates as growth_rates

    assert growth_rates.instantaneous_growth_rate_from_phi.__module__ == (
        "gkx.diagnostics.growth_rates"
    )
    assert analysis.fit_growth_rate is growth_rates.fit_growth_rate
    assert analysis.fit_growth_rate_auto is growth_rates.fit_growth_rate_auto


def test_extract_mode_time_series_methods():
    """Mode extraction should work for z_index, max, and svd modes."""
    t = np.linspace(0.0, 1.0, 64)
    gamma = 0.1
    omega = 0.2
    ts = np.exp((gamma - 1j * omega) * t)
    spatial = np.linspace(1.0, 2.0, 4)
    data = ts[:, None] * spatial[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=1)

    z_series = extract_mode_time_series(phi_t, sel, method="z_index")
    assert np.allclose(z_series, ts * spatial[1])

    max_series = extract_mode_time_series(phi_t, sel, method="max")
    assert np.allclose(max_series, ts * spatial[-1])

    svd_series = extract_mode_time_series(phi_t, sel, method="svd")
    ratio = svd_series / ts
    ratio_norm = ratio / ratio[0]
    assert np.allclose(ratio_norm, np.ones_like(ratio_norm), atol=1.0e-6)

    project_series = extract_mode_time_series(phi_t, sel, method="project")
    proj_ratio = project_series / ts
    proj_norm = proj_ratio / proj_ratio[0]
    assert np.allclose(proj_norm, np.ones_like(proj_norm), atol=1.0e-6)

    direct = extract_mode(phi_t, sel)
    assert np.allclose(direct, ts * spatial[1])

    try:
        extract_mode_time_series(phi_t, sel, method="bad")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid mode method should raise ValueError")


def test_extract_mode_svd_fallback_nan():
    """SVD mode extraction should fall back when NaNs are present."""
    t = np.linspace(0.0, 1.0, 16)
    gamma = 0.1
    omega = 0.2
    ts = np.exp((gamma - 1j * omega) * t)
    data = ts[:, None] * np.array([1.0, np.nan])[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    svd_series = extract_mode_time_series(phi_t, sel, method="svd")
    proj_series = extract_mode_time_series(phi_t, sel, method="project")
    assert np.allclose(svd_series, proj_series, equal_nan=True)


def test_extract_mode_svd_fallback_linalg(monkeypatch):
    """SVD mode extraction should fall back on LinAlgError."""
    t = np.linspace(0.0, 1.0, 16)
    gamma = 0.1
    omega = 0.2
    ts = np.exp((gamma - 1j * omega) * t)
    data = ts[:, None] * np.linspace(1.0, 2.0, 4)[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)

    def _bad_svd(*_args, **_kwargs):
        raise np.linalg.LinAlgError("forced failure")

    monkeypatch.setattr(np.linalg, "svd", _bad_svd)
    svd_series = extract_mode_time_series(phi_t, sel, method="svd")
    proj_series = extract_mode_time_series(phi_t, sel, method="project")
    assert np.allclose(svd_series, proj_series)


def test_select_fit_window_and_auto_fit():
    """Auto window should favor the clean exponential region."""
    t = np.linspace(0.0, 10.0, 200)
    gamma = 0.12
    omega = 0.3
    signal = np.exp((gamma - 1j * omega) * t)
    signal = signal.copy()
    signal[:40] *= 1.0 + 0.2 * np.sin(5.0 * t[:40])

    tmin, tmax = select_fit_window(t, signal, window_fraction=0.3, min_points=20)
    assert tmax > tmin
    assert tmin >= t[20]

    tmin2, tmax2 = select_fit_window(
        t,
        signal,
        window_fraction=0.3,
        min_points=20,
        start_fraction=0.5,
        growth_weight=1.0,
        require_positive=True,
    )
    assert tmax2 > tmin2
    assert tmin2 >= t[int(0.5 * t.shape[0])]

    g_fit, w_fit, _tmin, _tmax = fit_growth_rate_auto(
        t, signal, window_fraction=0.3, min_points=20
    )
    assert np.isclose(g_fit, gamma, rtol=1e-2, atol=1e-2)
    assert np.isclose(w_fit, omega, rtol=1e-2, atol=1e-2)

    try:
        select_fit_window(np.array([[0.0, 1.0]]), signal)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid t shape should raise ValueError")

    try:
        select_fit_window(t, np.array([[0.0, 1.0]]))
    except ValueError:
        pass
    else:
        raise AssertionError("invalid signal shape should raise ValueError")

    try:
        select_fit_window(t[:5], signal[:3])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched length should raise ValueError")

    try:
        select_fit_window(t[:1], signal[:1])
    except ValueError:
        pass
    else:
        raise AssertionError("too-short signal should raise ValueError")

    try:
        select_fit_window(t[:2], signal[:2], window_fraction=0.1, min_points=1)
    except ValueError:
        pass
    else:
        raise AssertionError("window too short should raise ValueError")

    flat_signal = np.ones_like(signal)
    _ = select_fit_window(t, flat_signal, window_fraction=0.3, min_points=20)

    decaying = np.exp((-0.2 - 1j * omega) * t)
    tmin3, tmax3 = select_fit_window(
        t,
        decaying,
        window_fraction=0.3,
        min_points=20,
        start_fraction=0.1,
        growth_weight=0.5,
        require_positive=True,
    )
    assert tmax3 > tmin3

    g_fit2, w_fit2, _tmin2, _tmax2 = fit_growth_rate_auto(t, signal, tmin=2.0)
    assert np.isfinite(g_fit2)
    assert np.isfinite(w_fit2)

    try:
        select_fit_window(t, signal, start_fraction=-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("invalid start_fraction should raise ValueError")

    try:
        select_fit_window(t, signal, growth_weight=-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative growth_weight should raise ValueError")


def test_fit_growth_rate_auto_fallback_respects_start_fraction() -> None:
    t = np.linspace(0.0, 10.0, 200)
    signal = np.exp((-0.08 - 1j * 0.3) * t)

    _g, _w, tmin, tmax = fit_growth_rate_auto(
        t,
        signal,
        min_points=20,
        start_fraction=0.6,
        min_r2=2.0,
        window_method="loglinear",
    )

    assert tmax > tmin
    assert tmin >= t[int(0.6 * t.size)]


def test_fit_growth_rate_auto_fallback_does_not_fit_a_transient() -> None:
    # No stationary window exists (the amplitude beats), so the log-linear
    # fallback runs; it used to pick a one-time-unit window at gamma ~ 1.2.
    t = np.linspace(0.0, 40.0, 1600)
    signal = np.exp((0.16 - 0.3j) * t) * (1.0 + 0.6 * np.cos(1.5 * t))

    with pytest.warns(RuntimeWarning, match="no stationary growth window"):
        gamma, omega, tmin, tmax = fit_growth_rate_auto(
            t,
            signal,
            min_points=40,
            start_fraction=0.2,
            growth_weight=0.2,
            require_positive=True,
        )

    assert tmax - tmin >= 0.3 * (t[-1] - t[0])
    assert gamma == pytest.approx(0.16, abs=0.02)
    assert omega == pytest.approx(0.3, abs=1e-6)


def test_select_ky_index_prefers_nonzonal_matching_magnitude() -> None:
    ky = np.array([0.0, -0.01])
    assert select_ky_index(ky, 0.01) == 1
    assert select_ky_index(ky, 0.009) == 1


def test_select_ky_index_prefers_sign_match_when_available() -> None:
    ky = np.array([0.0, -0.01, 0.01])
    assert select_ky_index(ky, 0.01) == 2
    assert select_ky_index(ky, -0.01) == 1


def test_select_ky_index_zero_target_chooses_zonal() -> None:
    ky = np.array([0.02, 0.0, -0.03])
    assert select_ky_index(ky, 0.0) == 1


def test_select_ky_index_keeps_zonal_when_request_is_closer_to_zero() -> None:
    ky = np.array([0.0, -0.01])
    assert select_ky_index(ky, 1.0e-4) == 0


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_select_ky_index_breaks_a_halfway_tie_toward_the_larger_row(dtype) -> None:
    """Example 02 (rows 0.2 apart, request 0.3) ran k_y 0.2 in float32 and 0.4 in
    float64: the two distances differed only by round-off."""

    ky = np.arange(7, dtype=dtype) * dtype(0.2)
    with pytest.warns(RuntimeWarning, match=r"^ky=0.3 is halfway .* ky=0.4$"):
        assert select_ky_index(ky, 0.3) == 2


def test_select_ky_index_refuses_target_beyond_grid() -> None:
    # Full FFT grid: +1.5 is the largest positive row, -1.8 the Nyquist row.
    ky = np.fft.fftfreq(12, d=1.0 / (0.3 * 12))
    assert select_ky_index(ky, 1.5) == int(np.argmin(np.abs(ky - 1.5)))
    for target in (1.6, 5.0):
        with pytest.raises(ValueError, match="beyond the grid"):
            select_ky_index(ky, target)


def test_select_ky_index_validates_shape() -> None:
    with pytest.raises(ValueError):
        select_ky_index(np.array([]), 0.1)
    with pytest.raises(ValueError):
        select_ky_index(np.array([[0.0, 0.1]]), 0.1)


def test_extract_eigenfunction_svd_and_snapshot():
    """Eigenfunction extraction should recover the spatial mode."""
    t = np.linspace(0.0, 1.0, 64)
    gamma = 0.2
    omega = 0.4
    ts = np.exp((gamma - 1j * omega) * t)
    mode = np.array([1.0, 2.0, 3.0, 4.0])
    data = ts[:, None] * mode[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)

    svd_mode = extract_eigenfunction(phi_t, t, sel, method="svd")
    snapshot_mode = extract_eigenfunction(phi_t, t, sel, method="snapshot")
    assert np.allclose(svd_mode / svd_mode[0], mode / mode[0])
    assert np.allclose(snapshot_mode / snapshot_mode[0], mode / mode[0])


def test_extract_eigenfunction_invalid():
    """Eigenfunction extraction should validate inputs."""
    t = np.linspace(0.0, 1.0, 8)
    phi_t = np.zeros((8, 1, 1, 4))
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t[None, ...], t, sel)
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t[None, :], sel)
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t[:-1], sel)
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t, sel, method="bad")
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t, sel, tmin=2.0, tmax=3.0)
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t, sel, z=np.zeros(3))
    with pytest.raises(ValueError):
        extract_eigenfunction(phi_t, t, sel, z=np.zeros((2, 2)))


def test_extract_eigenfunction_z_normalization():
    """Eigenfunction should normalize to theta=0 when z is provided."""
    t = np.linspace(0.0, 1.0, 8)
    z = np.array([-1.0, 0.0, 1.0, 2.0])
    mode = np.array([2.0, 4.0, 6.0, 8.0])
    phi_t = np.ones((t.size, 1, 1, mode.size)) * mode[None, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    out = extract_eigenfunction(phi_t, t, sel, z=z, method="snapshot")
    assert np.isclose(out[1], 1.0)


def test_extract_eigenfunction_z_zero_fallback():
    """If theta=0 value is zero, normalization should fall back to max."""
    t = np.linspace(0.0, 1.0, 8)
    z = np.array([-1.0, 0.0, 1.0, 2.0])
    mode = np.array([1.0, 0.0, 2.0, 3.0])
    phi_t = np.ones((t.size, 1, 1, mode.size)) * mode[None, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    out = extract_eigenfunction(phi_t, t, sel, z=z, method="snapshot")
    assert np.isclose(np.max(np.abs(out)), 1.0)


def test_extract_eigenfunction_nan_fallback():
    """SVD eigenfunction extraction should fall back on NaNs."""
    t = np.linspace(0.0, 1.0, 16)
    ts = np.exp((0.1 - 1j * 0.2) * t)
    data = ts[:, None] * np.array([1.0, np.nan])[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    svd_mode = extract_eigenfunction(phi_t, t, sel, method="svd")
    snap_mode = extract_eigenfunction(phi_t, t, sel, method="snapshot")
    assert np.allclose(svd_mode, snap_mode, equal_nan=True)


def test_extract_eigenfunction_linalg_fallback(monkeypatch):
    """SVD eigenfunction extraction should fall back on LinAlgError."""
    t = np.linspace(0.0, 1.0, 16)
    ts = np.exp((0.1 - 1j * 0.2) * t)
    data = ts[:, None] * np.linspace(1.0, 2.0, 4)[None, :]
    phi_t = data[:, None, None, :]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)

    def _bad_svd(*_args, **_kwargs):
        raise np.linalg.LinAlgError("forced failure")

    monkeypatch.setattr(np.linalg, "svd", _bad_svd)
    svd_mode = extract_eigenfunction(phi_t, t, sel, method="svd")
    snap_mode = extract_eigenfunction(phi_t, t, sel, method="snapshot")
    assert np.allclose(svd_mode, snap_mode)


def test_extract_eigenfunction_zero_signal():
    """Zero signals should return a finite eigenfunction."""
    t = np.linspace(0.0, 1.0, 8)
    phi_t = np.zeros((8, 1, 1, 4))
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    mode = extract_eigenfunction(phi_t, t, sel, method="svd")
    assert np.all(np.isfinite(mode))


def test_invert_backward_euler_is_exact_for_a_scalar_ode_and_a_rotation() -> None:
    """dG/dt = lambda G stepped by backward Euler is z^n, z = 1/(1 - dt lambda);
    the fit then holds log(z)/dt and the inversion returns lambda to round-off:
    growing, damped and purely oscillating, up to dt |lambda| = 4.5. The real
    2x2 system x' = [[g, w], [-w, g]] x carries x0 + i x1 at g - i w: stepping
    the matrix (not the scalar) gives the fit's sign of omega."""

    n = np.arange(1, 13)
    for lam in (0.3 - 0.8j, -2.0 + 0.0j, -1.5j, 0.1 + 0.05j):
        for dt in (0.01, 0.5, 3.0):
            fit = fit_growth_rate(dt * n, (1.0 - dt * lam) ** -n.astype(float))
            gamma, omega, _ = invert_backward_euler(*fit, dt, dt)
            assert gamma == pytest.approx(lam.real, abs=1e-9)
            assert omega == pytest.approx(-lam.imag, abs=1e-9)
    for g, w, dt in ((0.0, 1.3, 0.7), (0.2, -0.9, 0.4), (-0.5, 2.0, 1.1)):
        step = np.linalg.inv(np.eye(2) - dt * np.array([[g, w], [-w, g]]))
        x = [np.array([1.0, 0.0])]
        for _ in n:
            x.append(step @ x[-1])
        sig = np.array([v[0] + 1j * v[1] for v in x[1:]])
        assert invert_backward_euler(*fit_growth_rate(dt * n, sig), dt, dt)[
            :2
        ] == pytest.approx((g, w), abs=1e-9)

    # One or two steps a sample: the branch is unique, also at dt gamma = 2 and
    # at 1.75 rad a sample. Three: up to pi/2 a sample. Four or more: never
    # unique (lambda = -5.8i, true advance 5.6 rad, fits as 0.68 rad).
    def fit(lam, s):
        k = s * n
        return fit_growth_rate(k, (1.0 - lam) ** -k.astype(float))

    for lam, s in ((2.0 - 0.1j, 1), (-1.2j, 2), (-0.3j, 3)):
        assert invert_backward_euler(*fit(lam, s), 1, s)[:2] == pytest.approx(
            (lam.real, -lam.imag), abs=1e-9
        )
    for lam, s in ((-0.8j, 3), (-5.8j, 4)):
        with pytest.raises(ValueError, match="alias"):
            invert_backward_euler(*fit(lam, s), 1, s)
    with pytest.raises(ValueError, match="overflows"):  # dt gamma below -709
        invert_backward_euler(-800.0, 0.0, 1.0, 1.0)


def test_fit_growth_rate_validates_and_filters_nonfinite() -> None:
    t = np.array([0.0, 1.0, 2.0, 3.0])
    signal = np.exp((0.4 - 0.25j) * t)
    signal = signal.astype(np.complex128)
    signal[1] = np.nan + 1j * np.nan
    gamma, omega = fit_growth_rate(t, signal)
    assert np.isclose(gamma, 0.4, atol=1.0e-6)
    assert np.isclose(omega, 0.25, atol=1.0e-6)

    with pytest.raises(ValueError):
        fit_growth_rate(t[None, :], signal)
    with pytest.raises(ValueError):
        fit_growth_rate(t, signal[None, :])
    with pytest.raises(ValueError):
        fit_growth_rate(t[:-1], signal)
    with pytest.raises(ValueError):
        fit_growth_rate(np.array([0.0]), np.array([np.nan + 0.0j]))


def test_fit_growth_rate_with_stats_handles_flat_signal() -> None:
    t = np.linspace(0.0, 1.0, 8)
    signal = np.ones_like(t, dtype=np.complex128)
    gamma, omega, r2_log, r2_phase = fit_growth_rate_with_stats(t, signal)
    assert np.isfinite(gamma)
    assert np.isfinite(omega)
    assert r2_log == -np.inf
    assert r2_phase == 1.0  # constant phase: exact (zero-frequency) fit


def test_select_fit_window_loglinear_validates_arguments() -> None:
    t = np.linspace(0.0, 1.0, 16)
    signal = np.exp((0.1 - 0.2j) * t)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t[None, :], signal)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal[None, :])
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t[:-1], signal)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, min_points=1)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, start_fraction=-0.1)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, max_fraction=0.0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, end_fraction=0.0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, num_windows=0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, growth_weight=-1.0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, min_amp_fraction=1.0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, max_amp_fraction=0.0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, late_penalty=-0.1)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, min_slope_frac=-0.1)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, slope_var_weight=-0.1)


def test_fit_growth_rate_auto_fixed_and_invalid_method() -> None:
    t = np.linspace(0.0, 5.0, 64)
    signal = np.exp((0.2 - 0.1j) * t)
    gamma, omega, tmin, tmax = fit_growth_rate_auto(
        t,
        signal,
        window_method="fixed",
        min_points=8,
        window_fraction=0.5,
    )
    assert np.isfinite(gamma)
    assert np.isfinite(omega)
    assert tmax > tmin

    zeros = np.array([np.nan + 0.0j])
    with pytest.raises(ValueError, match="finite"):  # not a neutral mode
        fit_growth_rate_auto(np.array([0.0]), zeros)

    with pytest.raises(ValueError):
        fit_growth_rate_auto(t, signal, window_method="bad")


def test_fit_growth_rate_auto_with_stats_fallback(monkeypatch) -> None:
    t = np.linspace(0.0, 5.0, 64)
    signal = np.exp((0.2 - 0.1j) * t)

    def _boom(*_args, **_kwargs):
        raise ValueError("forced")

    monkeypatch.setattr(
        "gkx.diagnostics.growth_rates.fit_growth_rate_with_stats", _boom
    )
    gamma, omega, tmin, tmax, r2_log, r2_phase = fit_growth_rate_auto_with_stats(
        t, signal
    )
    assert np.isfinite(gamma)
    assert np.isfinite(omega)
    assert tmax > tmin
    assert r2_log == -np.inf
    assert r2_phase == -np.inf


def test_instantaneous_growth_rate_from_phi_supports_projected_branch_selection():
    """Projected GX growth extraction should recover the dominant full-z branch."""

    t = np.linspace(0.0, 15.0, 256)
    gamma_dom = 0.2
    omega_dom = 1.1
    gamma_mid = 0.05
    omega_mid = -0.3
    dominant = np.exp((gamma_dom - 1j * omega_dom) * t)
    midplane_branch = np.exp((gamma_mid - 1j * omega_mid) * t)

    phi_t = np.zeros((t.size, 1, 1, 4), dtype=np.complex128)
    phi_t[:, 0, 0, :] = (
        dominant[:, None] * np.array([0.0, 1.0, 1.0, 1.0])[None, :]
        + midplane_branch[:, None] * np.array([1.0, 0.0, 0.0, 0.0])[None, :]
    )
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)

    gamma_z, omega_z, _gz, _oz, _tmid = instantaneous_growth_rate_from_phi(
        phi_t, t, sel, navg_fraction=0.5, mode_method="z_index"
    )
    gamma_proj, omega_proj, _gp, _op, _tmidp = instantaneous_growth_rate_from_phi(
        phi_t, t, sel, navg_fraction=0.5, mode_method="project"
    )

    assert np.isclose(gamma_z, gamma_mid, rtol=5.0e-2, atol=5.0e-3)
    assert np.isclose(omega_z, omega_mid, rtol=5.0e-2, atol=5.0e-3)
    assert np.isclose(gamma_proj, gamma_dom, rtol=5.0e-2, atol=5.0e-3)
    assert np.isclose(omega_proj, omega_dom, rtol=5.0e-2, atol=5.0e-3)


def test_instantaneous_growth_rate_from_phi_validates_inputs_and_handles_last_sample() -> (
    None
):
    t = np.linspace(0.0, 1.0, 8)
    phi_t = np.ones((8, 1, 1, 2), dtype=np.complex128)
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)

    g, w, gamma_t, omega_t, t_mid = instantaneous_growth_rate_from_phi(
        phi_t, t, sel, use_last=True
    )
    assert np.isfinite(g)
    assert np.isfinite(w)
    assert gamma_t.size == omega_t.size == t_mid.size

    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t[None, ...], t, sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t[None, :], sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t[:-1], sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(
            np.ones((1, 1, 1, 2), dtype=np.complex128), np.array([0.0]), sel
        )
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t, sel, mode_method="bad")

    phi_bad = phi_t.copy()
    phi_bad[:-1] = 0.0
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_bad, t, sel)


def test_log_amp_phase_handles_empty_and_nonfinite() -> None:
    with pytest.raises(ValueError):
        _log_amp_phase(np.asarray([], dtype=np.complex128))

    log_amp, phase = _log_amp_phase(
        np.array([np.nan + 0.0j, 1.0 + 0.0j], dtype=np.complex128)
    )
    assert np.all(np.isfinite(log_amp))
    assert np.all(np.isfinite(phase))


def test_fit_growth_rate_is_exact_over_a_window_of_many_e_folds() -> None:
    """A window of 100 e-folds: amplitudes below 1e-30 of the peak are data, not floor.

    With the old floor the fit read 0.772 of gamma here and 0.977 at 76 e-folds.
    """

    gamma, omega = 0.25, 0.3
    t = np.linspace(0.0, 100.0 / gamma, 2001)
    fit = fit_growth_rate(t, 1.0e-10 * np.exp((gamma - 1j * omega) * t))
    assert fit == pytest.approx((gamma, omega), rel=1.0e-12)


@pytest.mark.parametrize("sample", [np.nan, np.inf, 0.0, -1.0])
def test_fit_edge_samples_behave_as_before_the_floor_change(sample) -> None:
    """One bad sample in a 40 a/v window, as on main before only zeros were floored.

    NaN and Inf are dropped by the fit and, like an exact zero, take the floor in
    the log amplitude; a negative sample keeps its modulus. A zero sample is kept
    by the fit and leaves it unsettled.
    """

    from gkx.workflows.runtime.diagnostics import half_horizon_settled_probe

    t = np.linspace(0.0, 40.0, 401)
    signal = 1.0e-6 * np.exp((0.25 - 0.3j) * t)
    peak = float(np.abs(signal).max())
    signal[200] = sample * abs(signal[200]) if sample == -1.0 else sample
    log_amp, _phase = _log_amp_phase(signal)
    floor = np.log(1.0e-30) + np.log(peak)
    assert log_amp[200] == pytest.approx(
        floor if sample != -1.0 else np.log(abs(signal[200]))
    )
    if sample == 0.0:
        with pytest.warns(RuntimeWarning, match="not settled"):
            _drift, settled = half_horizon_settled_probe(
                t, signal, gamma=0.25, tmin=None, tmax=None
            )
        assert settled is False
    else:
        assert fit_growth_rate(t, signal) == pytest.approx((0.25, 0.3), rel=1e-12)


def test_extract_mode_time_series_project_falls_back_to_z_index_when_all_rows_invalid() -> (
    None
):
    phi_t = np.full((4, 1, 1, 2), np.nan + 1j * np.nan)
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=1)
    out = extract_mode_time_series(phi_t, sel, method="project")
    assert np.isnan(out).all()


def test_extract_mode_time_series_project_uses_full_history_finite_rows() -> None:
    phi_t = np.full((6, 1, 1, 2), np.nan + 1j * np.nan)
    phi_t[1, 0, 0, :] = np.array([1.0 + 0.0j, 2.0 + 0.0j])
    phi_t[2, 0, 0, :] = np.array([2.0 + 0.0j, 4.0 + 0.0j])
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    out = extract_mode_time_series(phi_t, sel, method="project")
    assert np.all(np.isfinite(out[1:3]))


def test_fit_growth_rate_raises_when_too_few_points_after_mask() -> None:
    t = np.array([0.0, 1.0])
    signal = np.array([1.0 + 0.0j, 2.0 + 0.0j])
    with pytest.raises(ValueError):
        fit_growth_rate(t, signal, tmin=2.0)


def test_fit_growth_rate_with_stats_validation_and_finite_fallbacks() -> None:
    t = np.array([0.0, 1.0, 2.0])
    signal = np.array([1.0 + 0.0j, np.nan + 0.0j, np.nan + 0.0j])
    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t[None, :], np.ones(3))
    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t, np.ones((3, 1)))
    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t[:-1], np.ones(3))
    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t, signal)
    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t, np.ones(3), tmin=3.0)


def test_select_fit_window_extra_validation_and_amp_threshold_path() -> None:
    t = np.linspace(0.0, 4.0, 40)
    signal = np.exp((0.2 - 1j * 0.3) * t)
    with pytest.raises(ValueError):
        select_fit_window(t, signal, min_amp_fraction=1.0)
    bad_signal = np.full_like(signal, np.nan + 0.0j)
    bad_signal[0] = 1.0 + 0.0j
    with pytest.raises(ValueError):
        select_fit_window(t, bad_signal)

    tmin, tmax = select_fit_window(t, signal, min_points=10, min_amp_fraction=0.3)
    assert tmax > tmin


def test_select_fit_window_loglinear_additional_validation_and_fallbacks() -> None:
    t = np.linspace(0.0, 4.0, 40)
    signal = np.exp((0.2 - 1j * 0.3) * t)
    bad_signal = np.full_like(signal, np.nan + 0.0j)
    bad_signal[0] = 1.0 + 0.0j
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, bad_signal)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(np.array([0.0]), np.array([1.0 + 0.0j]))
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, num_windows=0)
    with pytest.raises(ValueError):
        select_fit_window_loglinear(t, signal, max_fraction=0.0)

    flat = np.ones_like(signal)
    tmin, tmax = select_fit_window_loglinear(
        t, flat, min_points=10, min_slope_frac=0.5, growth_weight=0.2
    )
    assert tmax > tmin


def test_select_fit_window_loglinear_prefers_clean_late_growth_branch() -> None:
    t = np.linspace(0.0, 9.0, 181)
    omega = 0.35
    gamma_profile = np.where(t < 2.0, -0.04, np.where(t < 5.0, 0.05, 0.18))
    dt = t[1] - t[0]
    log_amp = np.cumsum(gamma_profile) * dt
    signal = np.exp(log_amp - 1j * omega * t)
    signal[:40] *= 1.0 + 0.12 * np.sin(6.0 * t[:40])

    tmin, tmax = select_fit_window_loglinear(
        t,
        signal,
        min_points=20,
        start_fraction=0.0,
        require_positive=True,
        min_amp_fraction=0.2,
        min_slope_frac=0.8,
        growth_weight=0.5,
        slope_var_weight=0.2,
        late_penalty=0.05,
    )

    assert tmax > tmin
    assert tmin >= 4.5


def test_select_fit_window_loglinear_handles_zero_amplitude_reference() -> None:
    t = np.linspace(0.0, 3.0, 24)
    signal = np.zeros_like(t, dtype=np.complex128)

    tmin, tmax = select_fit_window_loglinear(
        t,
        signal,
        min_points=8,
        min_amp_fraction=0.2,
        max_amp_fraction=0.8,
    )

    assert tmax > tmin


def test_fit_growth_rate_auto_validation_and_nonfinite_paths() -> None:
    with pytest.raises(ValueError):
        fit_growth_rate_auto(np.array([[0.0, 1.0]]), np.array([1.0 + 0.0j, 2.0 + 0.0j]))
    with pytest.raises(ValueError):
        fit_growth_rate_auto(np.array([0.0, 1.0]), np.array([1.0 + 0.0j]))
    t = np.linspace(0.0, 1.0, 8)
    signal = np.full(t.shape, np.nan + 0.0j, dtype=np.complex128)
    signal[0] = 1.0 + 0.0j
    with pytest.raises(ValueError, match="finite"):
        fit_growth_rate_auto(t, signal)


def test_fit_growth_rate_auto_invalid_window_method_and_stats_fallback(
    monkeypatch,
) -> None:
    t = np.linspace(0.0, 2.0, 16)
    signal = np.exp((0.1 - 1j * 0.2) * t)
    with pytest.raises(ValueError):
        fit_growth_rate_auto(t, signal, window_method="bad")

    monkeypatch.setattr(
        "gkx.diagnostics.growth_rates.fit_growth_rate_with_stats",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("forced")),
    )
    gamma, omega, tmin, tmax, r2_log, r2_phase = fit_growth_rate_auto_with_stats(
        t, signal, window_method="fixed"
    )
    assert np.isfinite(gamma)
    assert np.isfinite(omega)
    assert tmax > tmin
    assert r2_log == -np.inf
    assert r2_phase == -np.inf


def test_fit_growth_rate_with_stats_applies_tmax_and_handles_flat_signal() -> None:
    t = np.linspace(0.0, 2.0, 9)
    signal = np.ones_like(t, dtype=np.complex128)

    gamma, omega, r2_log, r2_phase = fit_growth_rate_with_stats(t, signal, tmax=1.0)
    assert np.isfinite(gamma)
    assert np.isfinite(omega)
    assert r2_log == -np.inf
    assert r2_phase == 1.0  # constant phase: exact (zero-frequency) fit

    with pytest.raises(ValueError):
        fit_growth_rate_with_stats(t, signal, tmax=0.0)


def test_instantaneous_growth_rate_from_phi_uses_default_time_axis() -> None:
    phi_t = np.ones((3, 1, 1, 1), dtype=np.complex128)
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    gamma_avg, omega_avg, gamma_t, omega_t, t_mid = instantaneous_growth_rate_from_phi(
        phi_t, None, sel
    )
    assert gamma_t.shape == (2,)
    assert omega_t.shape == (2,)
    assert t_mid.shape == (2,)
    assert np.isfinite(gamma_avg)
    assert np.isfinite(omega_avg)


def test_instantaneous_growth_rate_from_phi_branches_and_validation() -> None:
    t = np.array([0.0, 1.0, 2.0])
    phi_t = np.exp((0.2 - 1j * 0.5) * t)[:, None, None, None]
    sel = ModeSelection(ky_index=0, kx_index=0, z_index=0)
    gamma_avg, omega_avg, gamma_t, omega_t, t_mid = instantaneous_growth_rate_from_phi(
        phi_t,
        t,
        sel,
        use_last=True,
        mode_method="max",
    )
    assert np.isclose(gamma_avg, gamma_t[-1])
    assert np.isclose(omega_avg, omega_t[-1])
    assert t_mid.shape == (2,)

    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t[0], t, sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t[:, None], sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t[:-1], sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t[:1], t[:1], sel)
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(phi_t, t, sel, mode_method="bad")
    with pytest.raises(ValueError):
        instantaneous_growth_rate_from_phi(
            np.array([[[[0.0 + 0.0j]]], [[[np.nan + 0.0j]]]]), np.array([0.0, 1.0]), sel
        )


def test_log_amp_phase_handles_all_nonfinite_and_zero_scale() -> None:
    log_amp, phase = _log_amp_phase(np.array([np.nan + 0.0j, np.nan + 1.0j]))
    assert log_amp.shape == (2,)
    assert phase.shape == (2,)

    log_amp_zero, phase_zero = _log_amp_phase(np.array([0.0 + 0.0j, 0.0 + 0.0j]))
    assert np.all(np.isfinite(log_amp_zero))
    assert np.all(np.isfinite(phase_zero))


def _transient_then_exponential(
    *,
    gamma: float = 0.25,
    omega: float = 0.4,
    n: int = 800,
    t_max: float = 40.0,
) -> tuple[np.ndarray, np.ndarray]:
    """A decaying transient branch plus the dominant growing branch."""

    t = np.linspace(0.0, t_max, n)
    dominant = np.exp((gamma - 1j * omega) * t)
    transient = 30.0 * np.exp((-0.9 - 1j * 2.5) * t)
    return t, dominant + transient


def test_select_fit_window_stationary_skips_the_transient() -> None:
    """The stationary window starts after the subdominant branch has decayed."""

    t, signal = _transient_then_exponential()
    window = select_fit_window_stationary(t, signal, min_points=20)
    assert window is not None
    tmin, tmax = window
    # The transient is 30x larger at t=0 and decays at rate 0.9, so it is
    # negligible only after t ~ 8; the window must not reach back into it.
    assert tmin > 6.0
    assert tmax > 0.5 * t[-1]
    assert (tmax - tmin) * 0.25 >= 2.0  # at least two growth times


def test_fit_growth_rate_auto_stationary_beats_loglinear_on_a_transient() -> None:
    """Stationary window selection recovers the dominant branch accurately."""

    gamma_true, omega_true = 0.25, 0.4
    t, signal = _transient_then_exponential(gamma=gamma_true, omega=omega_true)

    g_stat, w_stat, tmin, tmax = fit_growth_rate_auto(
        t, signal, min_points=20, window_method="stationary"
    )
    assert g_stat == pytest.approx(gamma_true, rel=1e-3)
    assert w_stat == pytest.approx(omega_true, rel=1e-3)
    assert tmin < tmax

    g_log, _w_log, _tmin, _tmax = fit_growth_rate_auto(
        t, signal, min_points=20, window_method="loglinear"
    )
    # Both methods must be sane here; the stationary one is at least as close
    # to the true dominant growth rate.
    assert abs(g_stat - gamma_true) <= abs(g_log - gamma_true) + 1e-12


def test_fit_growth_rate_auto_falls_back_when_no_stationary_window() -> None:
    """A purely damped signal has no growth window, so auto falls back."""

    t = np.linspace(0.0, 10.0, 200)
    signal = np.exp((-0.5 - 1j * 0.3) * t)
    assert select_fit_window_stationary(t, signal, min_points=20) is None

    with pytest.warns(RuntimeWarning, match="no stationary growth window"):
        gamma, _omega, _tmin, _tmax = fit_growth_rate_auto(
            t, signal, min_points=20, window_method="stationary"
        )
    assert gamma == pytest.approx(-0.5, abs=1e-6)


def test_fit_growth_rate_auto_rejects_unknown_window_method() -> None:
    t = np.linspace(0.0, 10.0, 64)
    signal = np.exp((0.2 - 1j * 0.1) * t)
    with pytest.raises(ValueError, match="window_method"):
        fit_growth_rate_auto(t, signal, window_method="bogus")


def test_fit_growth_rate_uncertainty_reports_stderr_and_r2() -> None:
    """A clean exponential fits exactly; noise inflates the slope stderr."""

    t = np.linspace(0.0, 20.0, 400)
    clean = np.exp((0.3 - 1j * 0.7) * t)
    stats = fit_growth_rate_uncertainty(t, clean)
    assert stats.gamma == pytest.approx(0.3, rel=1e-9)
    assert stats.omega == pytest.approx(0.7, rel=1e-9)
    assert stats.r2_log == pytest.approx(1.0, abs=1e-9)
    assert stats.gamma_stderr < 1e-6
    assert stats.n_points == 400
    assert (stats.tmin, stats.tmax) == (pytest.approx(0.0), pytest.approx(20.0))

    rng = np.random.default_rng(0)
    noisy = clean * np.exp(rng.normal(scale=0.05, size=t.size))
    noisy_stats = fit_growth_rate_uncertainty(t, noisy)
    assert noisy_stats.gamma_stderr > stats.gamma_stderr
    assert noisy_stats.gamma == pytest.approx(0.3, abs=5.0 * noisy_stats.gamma_stderr)


def test_fit_growth_rate_uncertainty_honours_the_window() -> None:
    t = np.linspace(0.0, 20.0, 400)
    signal = np.exp((0.3 - 1j * 0.7) * t)
    stats = fit_growth_rate_uncertainty(t, signal, tmin=5.0, tmax=15.0)
    assert stats.tmin >= 5.0
    assert stats.tmax <= 15.0
    assert stats.n_points < 400
    assert stats.gamma == pytest.approx(0.3, rel=1e-9)


def test_select_fit_window_stationary_tolerates_sub_percent_drift() -> None:
    """A window drifting well under a percent still counts as stationary.

    gamma(t) is smoothed before the stationarity test, so its residual scatter
    on a clean run is orders of magnitude below any meaningful drift. The
    acceptance band is therefore floored at ``rel_tolerance`` times the mean,
    without which the selector refuses windows that are stationary to 0.5%.
    """

    t = np.linspace(0.0, 120.0, 2400)
    gamma0 = 0.1
    # gamma(t) relaxes onto gamma0 from 0.5% above it with a long time
    # constant: over the late half the drift is well under one percent.
    gamma_t = gamma0 * (1.0 + 0.005 * np.exp(-t / 40.0))
    phase = -0.3 * t
    signal = np.exp(np.cumsum(gamma_t) * (t[1] - t[0]) + 1j * phase)

    window = select_fit_window_stationary(t, signal, min_points=40)
    assert window is not None
    tmin, tmax = window
    assert (tmax - tmin) * gamma0 >= 2.0

    g, _w, _a, _b = fit_growth_rate_auto(
        t, signal, min_points=40, window_method="stationary"
    )
    assert g == pytest.approx(gamma0, rel=0.01)


# ---- from test_timestep_cost.py ----
# Time-step cost and CFL-attribution diagnostics.
#
# Every expected number here is hand-computable from the synthetic series, so a
# regression in the reported cost per unit of simulated time shows up as a
# concrete arithmetic mismatch rather than a shifted baseline.


def _series(dt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t, dt)`` with the runtime convention ``t[i] - t[i-1] == dt[i]``."""

    return np.cumsum(dt), dt


def _diag(t: np.ndarray, dt: np.ndarray, **kwargs: object) -> SimulationDiagnostics:
    zeros = np.zeros_like(t)
    return SimulationDiagnostics(
        t=t,
        dt_t=dt,
        dt_mean=np.asarray(np.mean(dt)),
        gamma_t=zeros,
        omega_t=zeros,
        Wg_t=zeros,
        Wphi_t=zeros,
        Wapar_t=zeros,
        heat_flux_t=zeros,
        particle_flux_t=zeros,
        energy_t=zeros,
        **kwargs,
    )


# --- cost per unit of simulated time --------------------------------------


def test_steps_and_dt_collapse_match_a_hand_computed_series() -> None:
    """Reported cost reproduces arithmetic done by hand on a known series."""

    # dt halves every step: four samples, so three gaps, each of which is
    # exactly one step. t runs 1.0, 1.5, 1.75, 1.875 -> span 0.875.
    t, dt = _series(np.array([1.0, 0.5, 0.25, 0.125]))
    report = timestep_cost_report(t, dt, wall_seconds=8.75)

    assert report.n_samples == 4
    assert report.t_start == pytest.approx(1.0)
    assert report.t_end == pytest.approx(1.875)
    assert report.t_span == pytest.approx(0.875)
    assert report.steps == pytest.approx(3.0)
    assert report.steps_are_exact is True
    assert report.steps_per_unit_time == pytest.approx(3.0 / 0.875)
    assert report.wall_seconds_per_unit_time == pytest.approx(8.75 / 0.875)
    assert report.dt_initial == pytest.approx(1.0)
    assert report.dt_min == pytest.approx(0.125)
    assert report.dt_final == pytest.approx(0.125)
    # The headline collapse number: the first step was eight times the smallest.
    assert report.dt_collapse_ratio == pytest.approx(8.0)


def test_cost_growth_ratio_compares_the_first_and_last_quarter_of_a_run() -> None:
    """Within-run degradation is measured over time, not sample index."""

    # First half at dt=1 (1 step per unit t), second half at dt=0.25 (4 per
    # unit t). The quarters therefore differ by exactly a factor of four.
    dt = np.concatenate([np.full(40, 1.0), np.full(160, 0.25)])
    t, dt = _series(dt)
    report = timestep_cost_report(t, dt)

    assert report.steps_per_unit_time_first_quarter == pytest.approx(1.0)
    assert report.steps_per_unit_time_last_quarter == pytest.approx(4.0)
    assert report.cost_growth_ratio == pytest.approx(4.0)


def test_strided_series_is_reported_as_an_estimate_not_a_count() -> None:
    """Striding makes the step count approximate, and the report says so."""

    t_full, dt_full = _series(np.full(101, 0.25))
    report = timestep_cost_report(t_full[::5], dt_full[::5])

    assert report.steps_are_exact is False
    assert any("strided" in note for note in report.notes)
    # Each retained gap spans five steps, so the estimate recovers the truth
    # here precisely because dt is constant.
    assert report.steps == pytest.approx(100.0)


def test_report_rejects_mismatched_and_unusable_series() -> None:
    """A malformed series raises rather than reporting a meaningless number."""

    with pytest.raises(ValueError, match="same length"):
        timestep_cost_report(np.arange(3.0), np.ones(4))
    with pytest.raises(ValueError, match="usable sample"):
        timestep_cost_report(np.array([np.nan]), np.array([np.nan]))


# --- which CFL term is limiting --------------------------------------------


def test_dt_trajectory_inverts_to_a_growing_exb_share() -> None:
    """A collapsing dt is attributed to the ExB excess over the linear floor."""

    # Linear floor 1 + 2 + 3 = 6, numerator 12, so dt = 12 / omega_total.
    scales = CFLScales(1.0, 2.0, 3.0, 12.0, 1.0e-3, 10.0)
    # omega_total = 6 (pure linear floor) then 12, 24, 48.
    report = cfl_limiter_report(np.array([2.0, 1.0, 0.5, 0.25]), scales)

    assert report.omega_linear_floor == pytest.approx(6.0)
    assert report.omega_total_initial == pytest.approx(6.0)
    assert report.omega_total_final == pytest.approx(48.0)
    assert report.exb_share_initial == pytest.approx(0.0)
    # At the end ExB supplies 48 - 6 = 42 of the 48.
    assert report.exb_share_final == pytest.approx(42.0 / 48.0)
    assert report.limiting_term_initial == "parallel_streaming"
    assert report.limiting_term_final == "exb"
    assert report.limiting_term_final_share == pytest.approx(42.0 / 48.0)
    assert report.limiting_term_sample_fractions["exb"] == pytest.approx(0.75)
    assert report.samples_attributed == 4


def test_a_run_pinned_at_the_dt_ceiling_is_reported_as_capped_not_limited() -> None:
    """A capped step only bounds the frequency, so no term is named."""

    scales = CFLScales(1.0, 2.0, 3.0, 12.0, 1.0e-3, 2.0)
    report = cfl_limiter_report(np.full(5, 2.0), scales)

    assert report.samples_at_dt_ceiling == 5
    assert report.samples_attributed == 0
    assert report.limiting_term_final == CFL_TERM_UNRESOLVED
    assert np.isnan(report.omega_total_final)


def test_scales_decode_round_trips_and_rejects_unusable_vectors() -> None:
    """The recorded vector decodes positionally and fails closed."""

    values = [1.0, 2.0, 3.0, 12.0, 1.0e-3, 10.0]
    assert len(CFL_SCALE_LABELS) == len(values)
    assert cfl_scales_from_array(np.asarray(values)) == CFLScales(*values)
    assert cfl_scales_from_array(None) is None
    assert cfl_scales_from_array(np.asarray(values[:-1])) is None
    assert cfl_scales_from_array(np.asarray([1.0, 2.0, 3.0, 0.0, 1e-3, 10.0])) is None
    assert cfl_scales_from_array(np.asarray([np.nan, *values[1:]])) is None


# --- what a run's own summary reports --------------------------------------


def test_summary_payload_is_json_safe_and_carries_the_cost_block() -> None:
    """The block a user reads is valid JSON even where ratios are undefined."""

    t, dt = _series(np.array([2.0, 1.0, 0.5, 0.25]))
    scales = np.asarray([1.0, 2.0, 3.0, 12.0, 1.0e-3, 10.0])
    payload = timestep_cost_payload(_diag(t, dt, cfl_scales=scales), wall_seconds=42.0)

    assert payload["dt_collapse_ratio"] == pytest.approx(8.0)
    assert payload["wall_seconds_per_unit_time"] == pytest.approx(42.0 / 1.75)
    assert payload["cfl"]["limiting_term_final"] == "exb"
    # exb_growth_ratio is infinite here (the run starts on the linear floor);
    # strict JSON has no Infinity, so it must serialise as null.
    assert payload["cfl"]["exb_growth_ratio"] is None
    json.loads(json.dumps(payload, allow_nan=False))


def test_summary_payload_survives_a_run_without_recorded_cfl_scales() -> None:
    """Fixed-step and reloaded runs still report cost, without attribution."""

    t, dt = _series(np.full(5, 0.5))
    payload = timestep_cost_payload(_diag(t, dt))

    assert payload["cfl"] is None
    assert payload["steps_per_unit_time"] == pytest.approx(2.0)


def test_empty_diagnostics_yield_an_empty_block_rather_than_a_write_failure() -> None:
    """A summary artifact never fails to write because of the cost block."""

    empty = np.asarray([], dtype=float)
    assert timestep_cost_payload(_diag(empty, empty)) == {}


def test_cfl_scales_survive_slicing_striding_and_concatenation() -> None:
    """Run-constant scales are not per-sample, so reshaping must not drop them."""

    t, dt = _series(np.full(8, 0.5))
    scales = np.asarray([1.0, 2.0, 3.0, 12.0, 1.0e-3, 10.0])
    diag = _diag(t, dt, cfl_scales=scales)

    for reshaped in (
        slice_runtime_diagnostics(diag, 4),
        stride_runtime_diagnostics(diag, stride=2),
        concat_runtime_diagnostics([diag, diag]),
    ):
        assert reshaped.cfl_scales is not None
        np.testing.assert_allclose(np.asarray(reshaped.cfl_scales), scales)


# ---- from test_plotting.py ----
# Plotting utilities should generate figures without errors.


matplotlib.use("Agg")

import pathlib

import numpy as np

from gkx.benchmarking_shared import CycloneReference, CycloneScanResult
import matplotlib.pyplot as plt
import gkx.artifacts.plotting as plotting
from gkx.workflows.runtime.results import plot
from scripts.checks._gates.zonal_validation import zonal_flow_response_figure
from gkx.artifacts.plotting import (
    cyclone_comparison_figure,
    cyclone_reference_figure,
    growth_fit_figure,
    linear_validation_figure,
    LinearValidationPanel,
    linear_runtime_panel_figure,
    nonlinear_runtime_panel_figure,
    plot_saved_output,
    scan_comparison_figure,
)


def test_plotting_facade_dir_and_style():
    names = dir(plotting)
    assert "plot_saved_output" in names
    grid = plt.rcParams["axes.grid"]
    with plotting.panel_style():
        assert plt.rcParams["axes.grid"] is True
    assert plt.rcParams["axes.grid"] is grid  # GKX never changes the user's defaults


def test_cyclone_reference_figure(tmp_path):
    """The Cyclone reference plot should save successfully."""
    ref = CycloneReference(
        ky=np.array([0.1, 0.2]),
        omega=np.array([0.3, 0.4]),
        gamma=np.array([0.05, 0.06]),
    )
    fig, _axes = cyclone_reference_figure(ref)
    out = tmp_path / "ref.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_cyclone_comparison_figure(tmp_path):
    """Comparison plot should render with both curves."""
    ref = CycloneReference(
        ky=np.array([0.1, 0.2]),
        omega=np.array([0.3, 0.4]),
        gamma=np.array([0.05, 0.06]),
    )
    scan = CycloneScanResult(
        ky=np.array([0.1, 0.2]),
        omega=np.array([0.25, 0.35]),
        gamma=np.array([0.04, 0.05]),
    )
    fig, _axes = cyclone_comparison_figure(ref, scan)
    out = tmp_path / "comparison.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_linear_validation_figure(tmp_path):
    """Summary panel should render and save."""
    z = np.linspace(-1.0, 1.0, 8)
    panel = LinearValidationPanel(
        name="Cyclone",
        z=z,
        eigenfunction=np.exp(1j * z),
        x=np.array([0.2, 0.3]),
        gamma=np.array([0.1, 0.2]),
        omega=np.array([0.3, 0.4]),
        x_label=r"$k_y$",
        x_ref=np.array([0.2, 0.3]),
        gamma_ref=np.array([0.11, 0.21]),
        omega_ref=np.array([0.31, 0.41]),
    )
    fig, _axes = linear_validation_figure([panel])
    out = tmp_path / "summary.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_linear_validation_empty():
    """Empty panel list should raise."""
    try:
        linear_validation_figure([])
    except ValueError:
        pass
    else:
        raise AssertionError("empty panels should raise ValueError")


def test_linear_validation_multiple_panels(tmp_path):
    """Multiple panels should render without errors."""
    z = np.linspace(-1.0, 1.0, 8)
    panels = [
        LinearValidationPanel(
            name="Cyclone",
            z=z,
            eigenfunction=np.exp(1j * z),
            x=np.array([0.2, 0.3]),
            gamma=np.array([0.1, 0.2]),
            omega=np.array([0.3, 0.4]),
            x_label=r"$k_y$",
        ),
        LinearValidationPanel(
            name="ITG",
            z=z,
            eigenfunction=np.exp(1j * 0.5 * z),
            x=np.array([0.2, 0.3]),
            gamma=np.array([0.15, 0.25]),
            omega=np.array([0.35, 0.45]),
            x_label=r"$k_y$",
        ),
    ]
    fig, _axes = linear_validation_figure(panels)
    out = tmp_path / "summary_multi.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_linear_runtime_panel_figure(tmp_path):
    t = np.linspace(0.1, 1.0, 8)
    signal = np.exp((0.2 - 0.3j) * t)
    z = np.linspace(-np.pi, np.pi, 16)
    eigen = np.cos(z) + 1j * np.sin(z)
    fig, _axes = linear_runtime_panel_figure(
        t=t,
        signal=signal,
        z=z,
        eigenfunction=eigen,
        gamma=0.2,
        omega=-0.3,
    )
    out = tmp_path / "linear_runtime_panel.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_nonlinear_runtime_panel_figure(tmp_path):
    t = np.linspace(0.1, 1.0, 8)
    fig, _axes = nonlinear_runtime_panel_figure(
        t=t,
        phi2=np.exp(t),
        wphi=np.linspace(1.0, 2.0, 8),
        heat_flux=np.linspace(0.1, 0.8, 8),
        gamma=np.linspace(0.01, 0.08, 8),
        omega=np.linspace(-0.1, -0.8, 8),
    )
    out = tmp_path / "nonlinear_runtime_panel.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_plot_dispatches_promoted_runtime_results_without_side_effects():
    from gkx.diagnostics import SimulationDiagnostics
    from gkx.diagnostics.modes import ModeSelection
    from gkx.workflows.runtime.results import (
        RuntimeLinearResult,
        RuntimeLinearScanResult,
        RuntimeNonlinearResult,
    )

    t = np.linspace(0.1, 1.0, 8)
    z = np.linspace(-np.pi, np.pi, 16)
    linear = RuntimeLinearResult(
        ky=0.2,
        gamma=0.3,
        omega=-0.4,
        selection=ModeSelection(0, 0),
        t=t,
        signal=np.exp((0.3 - 0.4j) * t),
        z=z,
        eigenfunction=np.cos(z) + 0.2j * np.sin(z),
    )
    fig, axes = plot(linear)
    assert np.asarray(axes).size == 2
    plt.close(fig)
    fig, axes = plot(replace(linear, t=None, signal=None))
    assert np.asarray(axes).size == 3
    plt.close(fig)

    scan = RuntimeLinearScanResult(
        ky=np.array([0.1, 0.2]),
        gamma=np.array([0.2, 0.3]),
        omega=np.array([-0.4, -0.5]),
    )
    fig, axes = plot(scan)
    assert np.asarray(axes).size == 2
    plt.close(fig)

    ones = np.ones_like(t)
    diagnostics = SimulationDiagnostics(
        t=t,
        dt_t=ones,
        dt_mean=np.asarray(1.0),
        gamma_t=0.1 * ones,
        omega_t=-0.2 * ones,
        Wg_t=ones,
        Wphi_t=2.0 * ones,
        Wapar_t=np.zeros_like(t),
        heat_flux_t=0.3 * ones,
        particle_flux_t=0.1 * ones,
        energy_t=3.0 * ones,
    )
    nonlinear = RuntimeNonlinearResult(t=t, diagnostics=diagnostics)
    fig, axes = plot(nonlinear)
    assert np.asarray(axes).size == 3
    plt.close(fig)

    with pytest.raises(ValueError, match="z and eigenfunction"):
        plot(replace(linear, z=None, eigenfunction=None))
    with pytest.raises(ValueError, match="time diagnostics"):
        plot(replace(nonlinear, diagnostics=None))
    with pytest.raises(TypeError, match="LinearResult"):
        plot(object())


def test_zonal_flow_response_figure(tmp_path):
    t = np.linspace(0.0, 20.0, 2001)
    response = 0.15 + np.exp(-0.08 * t) * np.cos(1.5 * t)

    fig, _axes = zonal_flow_response_figure(t, response, title="ZF response")
    out = tmp_path / "zf_response.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_zonal_flow_response_figure_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        zonal_flow_response_figure(np.array([0.0, 1.0]), np.array([1.0]))


def test_plot_saved_output_linear_bundle(tmp_path):
    base = tmp_path / "linear_case"
    (tmp_path / "linear_case.summary.json").write_text(
        '{"kind":"linear","gamma":0.2,"omega":-0.3}',
        encoding="utf-8",
    )
    (tmp_path / "linear_case.timeseries.csv").write_text(
        "t,signal_real,signal_imag,signal_abs\n0.1,1.0,0.0,1.0\n0.2,1.2,0.1,1.204159\n",
        encoding="utf-8",
    )
    (tmp_path / "linear_case.eigenfunction.csv").write_text(
        "z,eigen_real,eigen_imag,eigen_abs\n-1.0,0.5,-0.2,0.538516\n0.0,1.0,0.0,1.0\n1.0,0.5,0.2,0.538516\n",
        encoding="utf-8",
    )
    out = plot_saved_output(base.with_suffix(".summary.json"))
    assert out.exists()


def test_plot_saved_output_nonlinear_csv_bundle(tmp_path):
    base = tmp_path / "nonlinear_case"
    (tmp_path / "nonlinear_case.summary.json").write_text(
        '{"kind":"nonlinear"}',
        encoding="utf-8",
    )
    (tmp_path / "nonlinear_case.diagnostics.csv").write_text(
        "t,dt,gamma,omega,Wg,Wphi,Wapar,energy,heat_flux,particle_flux\n"
        "0.1,0.1,0.01,-0.02,1.0,2.0,0.0,3.0,0.4,0.0\n"
        "0.2,0.1,0.02,-0.03,1.1,2.1,0.0,3.2,0.5,0.0\n",
        encoding="utf-8",
    )
    out = plot_saved_output(base.with_suffix(".summary.json"))
    assert out.exists()


def test_scan_comparison_figure_with_reference_and_log_scale(tmp_path):
    x = np.array([0.1, 0.2, 0.4])
    fig, axes = scan_comparison_figure(
        x,
        np.array([0.2, 0.3, 0.4]),
        np.array([-0.1, -0.2, -0.3]),
        r"$k_y$",
        "Scan",
        x_ref=x,
        gamma_ref=np.array([0.21, 0.31, 0.41]),
        omega_ref=np.array([-0.11, -0.21, -0.31]),
        log_x=True,
    )
    out = tmp_path / "scan_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()
    assert axes[0].get_xscale() == "log"


def test_growth_fit_figure_with_window(tmp_path):
    t = np.linspace(0.0, 4.0, 32)
    signal = np.exp((0.2 - 0.1j) * t)
    fig, axes = growth_fit_figure(t, signal, tmin=1.0, tmax=3.0)
    fit_x = np.asarray(axes[1].lines[1].get_xdata())
    assert fit_x.min() >= 1.0
    assert fit_x.max() <= 3.0
    out = tmp_path / "growth_fit.png"
    fig.savefig(out)
    plt.close(fig)
    assert out.exists()


def test_plot_saved_output_missing_summary_and_bad_kind(tmp_path):
    with np.testing.assert_raises(FileNotFoundError):
        plot_saved_output(tmp_path / "missing.summary.json")

    (tmp_path / "unknown.summary.json").write_text(
        '{"kind":"mystery"}', encoding="utf-8"
    )
    with np.testing.assert_raises(ValueError):
        plot_saved_output(tmp_path / "unknown.summary.json")


def test_plot_saved_output_nonlinear_netcdf_bundle(tmp_path):
    netcdf4 = pytest.importorskip("netCDF4")
    dataset = netcdf4.Dataset
    path = tmp_path / "nonlinear_case.out.nc"
    with dataset(path, "w") as root:
        diag = root.createGroup("Diagnostics")
        diag.createDimension("time", 2)
        diag.createDimension("species", 1)
        t_var = diag.createVariable("t", "f8", ("time",))
        t_var[:] = np.array([0.1, 0.2])
        phi2 = diag.createVariable("Phi2_t", "f8", ("time",))
        phi2[:] = np.array([1.0, 2.0])
        wphi = diag.createVariable("Wphi_st", "f8", ("time", "species"))
        wphi[:] = np.array([[2.0], [3.0]])
        heat = diag.createVariable("HeatFlux_st", "f8", ("time", "species"))
        heat[:] = np.array([[0.4], [0.5]])

    out = plot_saved_output(path)
    assert out.exists()


# ---------------------------------------------------------------------------
# Publication nonlinear-transport figures and real-space snapshots.
# ---------------------------------------------------------------------------

from types import SimpleNamespace

import gkx.artifacts.run_summary as snapshots
from gkx.artifacts.transport_figures import (
    flux_spectra_figure,
    heat_flux_time_figure,
    ky_spectrum_tail_ratio,
    phi2_spectra_figure,
    spectrum_cutoff_warnings,
)


def _memory_nonlinear_diag(*, nt=30, ns=2, nky=5, nkx=7, with_resolved=True):
    from gkx.diagnostics import ResolvedDiagnostics, SimulationDiagnostics

    t = np.linspace(0.0, 30.0, nt)
    heat_species = np.stack(
        [0.6 + 0.1 * np.sin(0.3 * t), 0.3 + 0.05 * np.cos(0.2 * t)][:ns], axis=1
    )
    particle_species = 0.1 * heat_species
    ky = np.linspace(0.0, 1.2, nky)
    kx = np.linspace(-1.5, 1.5, nkx)

    resolved = None
    if with_resolved:
        heat_kyst = (
            np.maximum(
                np.einsum("t,k->tk", 1.0 + 0.05 * np.sin(t), ky * np.exp(-3.0 * ky)),
                0.0,
            )[:, None, :]
            * np.array([1.0, 0.5][:ns])[None, :, None]
        )
        heat_kxst = np.exp(-2.0 * np.abs(kx))[None, None, :] * np.ones((nt, ns, 1))
        phi2_kxky = (
            np.exp(-2.0 * np.abs(kx))[None, None, :]
            * np.exp(-3.0 * ky)[None, :, None]
            * (1.0 + 0.1 * np.cos(0.2 * t))[:, None, None]
        )
        resolved = ResolvedDiagnostics(
            Phi2_kxkyt=phi2_kxky,
            Phi2_zonal_t=phi2_kxky[:, 0, :].sum(axis=-1),
            HeatFlux_kyst=heat_kyst,
            HeatFlux_kxst=heat_kxst,
        )
    zeros = np.zeros_like(t)
    diag = SimulationDiagnostics(
        t=t,
        dt_t=np.full_like(t, 0.05),
        dt_mean=np.asarray(0.05),
        gamma_t=zeros,
        omega_t=zeros,
        Wg_t=1.0 + t,
        Wphi_t=0.5 + 0.1 * t,
        Wapar_t=zeros,
        heat_flux_t=heat_species.sum(axis=1),
        particle_flux_t=particle_species.sum(axis=1),
        energy_t=1.5 + 1.1 * t,
        heat_flux_species_t=heat_species,
        particle_flux_species_t=particle_species,
        resolved=resolved,
    )
    return diag, ky, kx


def _write_synthetic_out_nc(path, *, nt=12, ns=2, nky=5, nkx=7):
    netcdf4 = pytest.importorskip("netCDF4")
    t = np.linspace(0.5, 12.0, nt)
    ky = np.linspace(0.0, 1.2, nky)
    kx = np.linspace(-1.5, 1.5, nkx)
    with netcdf4.Dataset(path, "w") as root:
        for name, size in (("time", nt), ("s", ns), ("ky", nky), ("kx", nkx)):
            root.createDimension(name, size)
        grids = root.createGroup("Grids")
        grids.createVariable("time", "f8", ("time",))[:] = t
        grids.createVariable("ky", "f4", ("ky",))[:] = ky
        grids.createVariable("kx", "f4", ("kx",))[:] = kx
        diag = root.createGroup("Diagnostics")
        species_history = 0.5 + 0.1 * np.outer(t, np.arange(1, ns + 1))
        for name in (
            "Wg_st",
            "Wphi_st",
            "Wapar_st",
            "HeatFlux_st",
            "ParticleFlux_st",
        ):
            diag.createVariable(name, "f4", ("time", "s"))[:, :] = species_history
        heat_kyst = np.broadcast_to(
            (ky * np.exp(-3.0 * ky))[None, None, :], (nt, ns, nky)
        )
        diag.createVariable("HeatFlux_kyst", "f4", ("time", "s", "ky"))[:, :, :] = (
            heat_kyst
        )
        heat_kxst = np.broadcast_to(
            np.exp(-2.0 * np.abs(kx))[None, None, :], (nt, ns, nkx)
        )
        diag.createVariable("HeatFlux_kxst", "f4", ("time", "s", "kx"))[:, :, :] = (
            heat_kxst
        )
        phi2_kxky = np.broadcast_to(
            (np.exp(-3.0 * ky)[:, None] * np.exp(-2.0 * np.abs(kx))[None, :])[
                None, :, :
            ],
            (nt, nky, nkx),
        )
        diag.createVariable("Phi2_kxkyt", "f4", ("time", "ky", "kx"))[:, :, :] = (
            phi2_kxky
        )
        diag.createVariable("Phi2_zonal_t", "f4", ("time",))[:] = phi2_kxky[
            :, 0, :
        ].sum(axis=-1)
    return path


def _write_csv_sidecar(tmp_path, name="nl_case"):
    base = tmp_path / name
    (tmp_path / f"{name}.summary.json").write_text(
        '{"kind":"nonlinear"}', encoding="utf-8"
    )
    (tmp_path / f"{name}.diagnostics.csv").write_text(
        "t,dt,gamma,omega,Wg,Wphi,Wapar,energy,heat_flux,particle_flux,"
        "heat_flux_s0,heat_flux_s1,particle_flux_s0,particle_flux_s1\n"
        "0.1,0.1,0.01,-0.02,1.0,2.0,0.0,3.0,0.4,0.02,0.3,0.1,0.01,0.01\n"
        "0.2,0.1,0.02,-0.03,1.1,2.1,0.0,3.2,0.5,0.03,0.35,0.15,0.02,0.01\n"
        "0.3,0.1,0.02,-0.03,1.2,2.2,0.0,3.4,0.6,0.04,0.4,0.2,0.02,0.02\n",
        encoding="utf-8",
    )
    return base


def test_heat_flux_time_figure_from_arrays(tmp_path):
    diag, _ky, _kx = _memory_nonlinear_diag()
    out = tmp_path / "heat_flux_time.png"
    fig, axes = heat_flux_time_figure(diag, window=(15.0, 30.0), out=out)
    plt.close(fig)
    assert out.exists()
    assert axes[0].get_ylabel()
    assert axes[1].get_xlabel()


def test_heat_flux_time_figure_from_csv_sidecar(tmp_path):
    base = _write_csv_sidecar(tmp_path)
    base.with_suffix(".summary.json").write_text(
        '{"saturation":{"window_tmin":0.1,"window_tmax":0.3,'
        '"mean":7.25,"sem":0.125,"saturated":true}}'
    )
    out = tmp_path / "heat_flux_csv.png"
    fig, axes = heat_flux_time_figure(
        base.with_suffix(".diagnostics.csv"), window=(0.1, 0.3), out=out
    )
    assert "7.25" in axes[0].texts[-1].get_text()
    assert "recorded SEM" in axes[0].texts[-1].get_text()
    assert "sample IID SEM" in axes[1].texts[-1].get_text()
    plt.close(fig)
    fig, axes = heat_flux_time_figure(base, window=(0.2, 0.3))
    assert "sample IID SEM" in axes[0].texts[-1].get_text()
    plt.close(fig)
    assert out.exists()


def test_flux_spectra_figure_from_netcdf(tmp_path):
    path = _write_synthetic_out_nc(tmp_path / "case.out.nc")
    out = tmp_path / "flux_spectra.png"
    fig, axes = flux_spectra_figure(path, out=out)
    plt.close(fig)
    assert out.exists()
    assert len(axes) == 2


def test_ky_spectrum_tail_ratio_distinguishes_cutoff_decay():
    ky = np.arange(9, dtype=float)
    resolved = np.array([0.0, 1.0, 0.7, 0.4, 0.2, 0.08, 0.03, 0.01, 0.005])
    unresolved = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6])

    assert ky_spectrum_tail_ratio(ky, resolved) == pytest.approx(0.005)
    assert ky_spectrum_tail_ratio(ky, unresolved) == pytest.approx(1.0)
    assert ky_spectrum_tail_ratio(ky[:4], resolved[:4]) is None


def test_spectrum_cutoff_warning_names_resolution_action(tmp_path):
    path = _write_synthetic_out_nc(tmp_path / "case.out.nc", nky=9)
    netcdf4 = pytest.importorskip("netCDF4")
    with netcdf4.Dataset(path, "a") as root:
        heat = root.groups["Diagnostics"].variables["HeatFlux_kyst"]
        heat[:, :, :] = np.arange(9, dtype=float)[None, None, :]

    warnings = spectrum_cutoff_warnings(path)

    assert len(warnings) == 1
    assert "heat-flux ky cutoff is unresolved" in warnings[0]
    assert "Increase Ny at fixed Ly" in warnings[0]
    assert "Nx/Ny convergence" in warnings[0]


@pytest.mark.parametrize("saturated", [True, False, None])
def test_run_figures_give_ky_cutoff_advice_only_for_a_saturated_window(
    saturated, tmp_path, capsys, monkeypatch
):
    """Before saturation the spectrum is the initial condition: no resolution advice."""

    from gkx.artifacts.run_figures import write_nonlinear_run_figures

    path = _write_synthetic_out_nc(tmp_path / "case.out.nc", nky=9)
    netcdf4 = pytest.importorskip("netCDF4")
    with netcdf4.Dataset(path, "a") as root:
        heat = root.groups["Diagnostics"].variables["HeatFlux_kyst"]
        heat[:, :, :] = np.arange(9, dtype=float)[None, None, :]
    monkeypatch.setattr("gkx.artifacts.run_figures._render", lambda *_a: None)

    window = None if saturated is None else (3.0, 12.0)
    write_nonlinear_run_figures(path, window=window, saturated=saturated)

    warned = "ky cutoff is unresolved" in capsys.readouterr().err
    assert warned is (saturated is True)


def test_flux_spectrum_marks_unresolved_ky_cutoff():
    diag, ky, kx = _memory_nonlinear_diag(nky=9)
    heat = np.broadcast_to(
        np.arange(9, dtype=float)[None, None, :],
        (diag.t.size, 2, 9),
    )
    diag = replace(diag, resolved=replace(diag.resolved, HeatFlux_kyst=heat))

    fig, axes = flux_spectra_figure(diag, ky=ky, kx=kx)

    assert any("cutoff unresolved" in text.get_text() for text in axes[0].texts)
    plt.close(fig)


def test_phi2_spectra_figure_from_netcdf(tmp_path):
    path = _write_synthetic_out_nc(tmp_path / "case.out.nc")
    out = tmp_path / "phi2_spectra.png"
    fig, axes = phi2_spectra_figure(path, out=out)
    plt.close(fig)
    assert out.exists()
    assert axes.shape == (2, 2)


def test_flux_spectra_figure_from_memory_arrays(tmp_path):
    diag, ky, kx = _memory_nonlinear_diag()
    with pytest.raises(ValueError, match="ky"):
        flux_spectra_figure(diag)
    out = tmp_path / "flux_spectra_memory.png"
    fig, _axes = flux_spectra_figure(diag, ky=ky, kx=kx, window=(10.0, 30.0), out=out)
    plt.close(fig)
    assert out.exists()
    plt.close(flux_spectra_figure(diag, ky=ky, panels=("ky",))[0])  # no kx axis needed


def test_phi2_spectra_figure_from_memory_arrays(tmp_path):
    diag, ky, kx = _memory_nonlinear_diag()
    out = tmp_path / "phi2_spectra_memory.png"
    fig, _axes = phi2_spectra_figure(diag, ky=ky, kx=kx, out=out)
    plt.close(fig)
    assert out.exists()


def test_spectra_figures_reject_csv_sidecar(tmp_path):
    base = _write_csv_sidecar(tmp_path)
    for figure in (flux_spectra_figure, phi2_spectra_figure):
        with pytest.raises(ValueError, match=r"out\.nc"):
            figure(base.with_suffix(".diagnostics.csv"))


def test_spectra_figures_reject_missing_resolved():
    diag, ky, kx = _memory_nonlinear_diag(with_resolved=False)
    for figure in (flux_spectra_figure, phi2_spectra_figure):
        with pytest.raises(ValueError, match="resolved"):
            figure(diag, ky=ky, kx=kx)


def _synthetic_spectral_phi(*, nx=12, ny=10, nz=6, seed=3):
    rng = np.random.default_rng(seed)
    real_xyz = rng.normal(size=(nx, ny, nz))
    real_yxz = np.transpose(real_xyz, (1, 0, 2))
    spectral = np.fft.rfft2(real_yxz, axes=(-2, -3)) / float(nx * ny)
    return real_xyz, spectral


def test_potential_real_space_round_trip():
    real_xyz, spectral = _synthetic_spectral_phi()
    ny = real_xyz.shape[1]
    recovered = snapshots.potential_real_space(spectral, ny_full=ny)
    np.testing.assert_allclose(recovered, real_xyz, atol=1e-12)

    full = np.fft.fft2(np.transpose(real_xyz, (1, 0, 2)), axes=(0, 1)) / float(
        real_xyz.shape[0] * ny
    )
    recovered_full = snapshots.potential_real_space(full)
    np.testing.assert_allclose(recovered_full, real_xyz, atol=1e-12)

    with pytest.raises(ValueError):
        snapshots.potential_real_space(spectral[:2], ny_full=ny)


def test_phi_xy_snapshot_figure_renders(tmp_path):
    _real, spectral = _synthetic_spectral_phi()
    grid = SimpleNamespace(x0=1.6, y0=2.4)
    out = tmp_path / "phi_xy_snapshot.png"
    fig, ax = snapshots.phi_xy_snapshot_figure(
        spectral, grid, ny_full=10, time=12.5, out=out
    )
    plt.close(fig)
    assert out.exists()
    assert ax.get_xlabel() == r"$x/\rho_i$"


def test_flux_tube_3d_figure_renders(tmp_path):
    real_xyz, _spectral = _synthetic_spectral_phi()
    geom = SimpleNamespace(q=1.4, epsilon=0.18, R0=2.78, nfp=1)
    out = tmp_path / "flux_tube_3d.png"
    fig, _ax3d = snapshots.flux_tube_3d_figure(real_xyz, geom, time=12.5, out=out)
    plt.close(fig)
    assert out.exists()


def test_flux_tube_uses_imported_cylindrical_field_line() -> None:
    R = np.asarray([4.0, 5.0, 4.5])
    Z = np.asarray([-0.2, 0.1, 0.4])
    zeta = np.asarray([-0.5, 0.0, 0.7])
    geom = SimpleNamespace(
        q=1.4,
        epsilon=0.18,
        R0=2.78,
        cylindrical_R_profile=R,
        cylindrical_Z_profile=Z,
        toroidal_angle_profile=zeta,
    )

    centre, *_ = snapshots._field_line_tube(geom, samples=3)

    np.testing.assert_allclose(centre[:, 0], R * np.cos(zeta))
    np.testing.assert_allclose(centre[:, 1], R * np.sin(zeta))
    np.testing.assert_allclose(centre[:, 2], Z)


def _colorbar_axes(fig, main_ax):
    extra = [ax for ax in fig.axes if ax is not main_ax]
    assert extra, "expected a colorbar axes"
    return extra[0]


def test_small_amplitude_colorbar_states_its_decade_in_the_label():
    """A 1e-5 field must not park offset text where the title ends up.

    matplotlib would otherwise print a floating "1e-5" above the colorbar, in
    the same corner the left-aligned title reaches once a time stamp is
    appended -- the two overprinted each other on real saturated output.
    """

    _real, spectral = _synthetic_spectral_phi()
    fig, ax = snapshots.phi_xy_snapshot_figure(1.0e-5 * spectral, ny_full=10, time=12.5)
    fig.canvas.draw()  # offset text is only populated at draw time
    bar_ax = _colorbar_axes(fig, ax)
    assert r"\times 10^{-5}" in bar_ax.get_ylabel()
    assert bar_ax.yaxis.get_offset_text().get_text() == ""
    plt.close(fig)


def test_order_one_colorbar_keeps_a_plain_label():
    _real, spectral = _synthetic_spectral_phi()
    fig, ax = snapshots.phi_xy_snapshot_figure(spectral, ny_full=10)
    fig.canvas.draw()
    bar_ax = _colorbar_axes(fig, ax)
    assert r"\times" not in bar_ax.get_ylabel()
    assert bar_ax.yaxis.get_offset_text().get_text() == ""
    plt.close(fig)


def test_flux_spectra_annotation_gets_clear_headroom():
    """The averaging-window box must not be drawn over the spectrum itself."""

    diag, ky, kx = _memory_nonlinear_diag()
    fig, axes = flux_spectra_figure(diag, ky=ky, kx=kx, window=(10.0, 30.0))
    ky_ax = axes[0]
    drawn = np.concatenate(
        [np.asarray(line.get_ydata(), dtype=float) for line in ky_ax.get_lines()]
    )
    assert ky_ax.get_ylim()[1] > float(np.nanmax(drawn))
    plt.close(fig)


# ---------------------------------------------------------------------------
# The one-page run summary: every panel drawn by the function that owns it.
# ---------------------------------------------------------------------------


def _write_final_field_bundle(base, *, nx=8, ny=6, nz=4, t_last=12.0):
    """Write the ``*.big.nc`` companion that carries a run's final fields."""

    netcdf4 = pytest.importorskip("netCDF4")
    rng = np.random.default_rng(5)
    phi_yxz = rng.normal(size=(ny, nx, nz)) * 1e-3
    path = pathlib.Path(f"{base}.big.nc")
    with netcdf4.Dataset(path, "w") as root:
        for name, size in (("time", 1), ("x", nx), ("y", ny), ("theta", nz)):
            root.createDimension(name, size)
        grids = root.createGroup("Grids")
        grids.createVariable("time", "f8", ("time",))[:] = np.asarray([t_last])
        grids.createVariable("x", "f4", ("x",))[:] = np.linspace(
            0.0, 40.0, nx, endpoint=False
        )
        grids.createVariable("y", "f4", ("y",))[:] = np.linspace(
            0.0, 30.0, ny, endpoint=False
        )
        geom = root.createGroup("Geometry")
        for name, value in (("q", 1.4), ("rmaj", 3.0), ("aminor", 0.5), ("nfp", 3)):
            geom.createVariable(name, "f4", ())[:] = np.float32(value)
        diag = root.createGroup("Diagnostics")
        diag.createVariable("PhiXY", "f4", ("time", "y", "x", "theta"))[0, ...] = (
            phi_yxz
        )
    return phi_yxz, path


def test_run_summary_figure_draws_every_panel_from_a_bundle(tmp_path):
    """The summary page carries the traces, both spectra, the map, and the text."""

    from gkx.artifacts.run_summary import nonlinear_summary_figure

    base = tmp_path / "case"
    _write_synthetic_out_nc(tmp_path / "case.out.nc")
    _write_final_field_bundle(base)
    (tmp_path / "case.toml").write_text(
        '[geometry]\nmodel = "vmec"\nvmec_file = "wout_demo.nc"\n'
        "torflux = 0.64\n"
        "[grid]\nNx = 8\nNy = 6\nNz = 4\n"
        "[run]\nNl = 2\nNm = 3\n",
        encoding="utf-8",
    )
    out = tmp_path / "case.summary.png"

    fig, axes = nonlinear_summary_figure(
        tmp_path / "case.out.nc", window=(6.0, 12.0), saturated=True, out=out
    )
    try:
        assert out.exists()
        assert set(axes) == {
            "heat_flux",
            "particle_flux",
            "metadata",
            "flux_spectrum",
            "phi2_spectrum",
            "potential",
        }
        # Every data panel carries a labelled axis, and the potential a colorbar.
        assert axes["heat_flux"].get_ylabel()
        assert axes["particle_flux"].get_xlabel()
        assert axes["flux_spectrum"].get_xlabel()
        assert axes["phi2_spectrum"].get_ylabel()
        assert axes["potential"].images
        assert axes["potential"].get_xlabel() and axes["potential"].get_ylabel()
        extras = [ax for ax in fig.axes if ax not in axes.values()]
        assert extras and extras[0].get_ylabel(), "potential needs a labelled colorbar"
        # The window is shaded on both traces rather than only annotated.
        assert axes["heat_flux"].patches and axes["particle_flux"].patches
        # The metadata panel is text-only and names the deck and equilibrium.
        assert not axes["metadata"].axison
        text = " ".join(item.get_text() for item in axes["metadata"].texts)
        assert "wout_demo.nc" in text
        assert "case.toml" in text
        assert "8 x 6 x 4" in text
        assert "measured saturation" in text
    finally:
        plt.close(fig)


def test_run_summary_does_not_plot_a_rejected_window(tmp_path):
    """Keep a failed stop-policy window in metadata, not in plotted averages."""

    from gkx.artifacts.run_summary import nonlinear_summary_figure

    _write_synthetic_out_nc(tmp_path / "capped.out.nc")
    _write_final_field_bundle(tmp_path / "capped")

    fig, axes = nonlinear_summary_figure(
        tmp_path / "capped.out.nc", window=(6.0, 12.0), saturated=False
    )
    try:
        assert not axes["heat_flux"].patches
        assert not axes["particle_flux"].patches
        text = " ".join(item.get_text() for item in axes["metadata"].texts)
        assert "NOT saturated" in text
        assert "[6, 12]" in text
    finally:
        plt.close(fig)


def test_run_summary_figure_survives_a_bundle_without_spectra(tmp_path):
    """A CSV sidecar still gets a page; the panels it cannot draw say why."""

    from gkx.artifacts.run_summary import nonlinear_summary_figure

    base = _write_csv_sidecar(tmp_path, name="thin_case")
    out = tmp_path / "thin.summary.png"

    fig, axes = nonlinear_summary_figure(base.with_suffix(".diagnostics.csv"), out=out)
    try:
        assert out.exists()
        assert axes["heat_flux"].get_lines()
        for key in ("flux_spectrum", "phi2_spectrum", "potential"):
            note = " ".join(item.get_text() for item in axes[key].texts)
            assert "out.nc" in note or "final-field" in note
        text = " ".join(item.get_text() for item in axes["metadata"].texts)
        assert "second half" in text
    finally:
        plt.close(fig)


def test_run_summary_final_field_undoes_the_writer_normalization(tmp_path):
    """``PhiXY`` is stored through ifft2, so the amplitude needs its Ny*Nx back."""

    from gkx.artifacts.run_summary import load_final_field

    base = tmp_path / "amp"
    phi_yxz, _path = _write_final_field_bundle(base, nx=8, ny=6)
    field = load_final_field(tmp_path / "amp.out.nc")

    expected = np.transpose(phi_yxz, (1, 0, 2)) * (6 * 8)
    assert np.allclose(field.phi_xyz, expected, rtol=1e-5, atol=1e-9)
    # The stored axes drop the repeated endpoint, so the box length is the last
    # sample plus one spacing -- the extent the writer was handed.
    assert field.extent == pytest.approx((40.0, 30.0))
    assert field.geometry.nfp == 3
    assert field.geometry.epsilon == pytest.approx(0.5 / 3.0)
    assert field.time == pytest.approx(12.0)


def test_flux_tube_figure_renders_from_a_saved_bundle(tmp_path):
    """The 3-D tube reads the same companion and labels its own amplitude."""

    from gkx.artifacts.run_summary import flux_tube_figure

    _write_final_field_bundle(tmp_path / "tube")
    out = tmp_path / "tube.flux_tube_3d.png"

    fig, ax3d = flux_tube_figure(tmp_path / "tube.out.nc", out=out)
    try:
        assert out.exists()
        assert ax3d.collections
        assert r"c_s/a" in ax3d.get_title()
    finally:
        plt.close(fig)


def test_embedded_spectra_panels_leave_the_host_figure_alone(tmp_path):
    """``axes=``/``panels=`` draw into a caller's figure without owning it."""

    path = _write_synthetic_out_nc(tmp_path / "embed.out.nc")
    fig, (left, right) = plt.subplots(1, 2)
    try:
        flux_spectra_figure(path, panels=("ky",), axes=(left,), out=tmp_path / "no.png")
        phi2_spectra_figure(path, panels=("ky",), axes=(right,))
        # No suptitle, and nothing saved: layout and output stay the caller's.
        assert not (tmp_path / "no.png").exists()
        assert fig._suptitle is None
        assert left.get_lines() and right.get_lines()
        with pytest.raises(ValueError, match="axes="):
            flux_spectra_figure(path, panels=("ky", "kx"), axes=(left,))
        with pytest.raises(ValueError, match="unknown panels"):
            phi2_spectra_figure(path, panels=("nope",), axes=(right,))
    finally:
        plt.close(fig)


def test_summary_does_not_call_an_unsaturated_window_a_measurement() -> None:
    """A run that hit its cap must not read as converged.

    The stop policy records the window it evaluated whether or not the trace
    settled in it, so the window alone cannot distinguish the two. Labelling a
    capped run "measured saturation" tells a reader the flux converged while it
    was still climbing.
    """

    from gkx.artifacts.run_figures import measured_window_is_saturated

    assert measured_window_is_saturated({"saturation": {"saturated": False}}) is False
    assert measured_window_is_saturated({"saturation": {"saturated": True}}) is True
    assert measured_window_is_saturated({}) is None


def test_loglinear_window_does_not_depend_on_a_constant_phase() -> None:
    """A purely growing mode (constant phase) and the same mode rotating at a
    fixed real frequency have identical log-amplitudes and exactly linear
    phases, so the log-linear search must pick the same window for both."""

    from gkx.diagnostics.analysis import select_fit_window_loglinear

    t = np.linspace(0.0, 20.0, 200)
    envelope = np.exp(0.3 * t) * (1.0 + 0.5 * np.exp(-t))
    rotating = select_fit_window_loglinear(t, envelope * np.exp(-0.7j * t))
    growing = select_fit_window_loglinear(t, envelope.astype(complex))
    assert growing == rotating
    assert growing[1] - growing[0] > 5.0


def test_growth_fit_review_findings_2026_10_15():
    """A late start raises, a zero-frequency mode fits its phase, NaN refuses."""

    import pytest
    from gkx.diagnostics import growth_rates as gr

    t = np.arange(100.0)
    with pytest.raises(ValueError, match="no 30-point window"):
        gr.select_fit_window(
            t, np.exp(0.1 * t), window_fraction=0.3, start_fraction=0.9
        )
    assert gr.fit_growth_rate_with_stats(t, np.exp(0.2 * t))[-1] == 1.0
    with pytest.raises(ValueError, match="finite"):
        gr.fit_growth_rate_auto(t, np.full(100, np.nan + 0j))


def test_sokal_autocorrelation_time_of_a_cosine_is_its_quarter_period_integral() -> (
    None
):
    from gkx.diagnostics.analysis import (
        integrated_autocorrelation_time,
        sokal_autocorrelation_time,
    )

    dt, period = 0.01, 2.0
    t = np.arange(4000) * dt
    tau, cut, rho = sokal_autocorrelation_time(np.cos(2.0 * np.pi * t / period), dt)
    assert rho[0] == pytest.approx(1.0)
    assert cut * dt == pytest.approx(period / 4.0, abs=2 * dt)
    assert tau == pytest.approx(period / (2.0 * np.pi), rel=0.02)
    assert sokal_autocorrelation_time(np.ones(16), dt)[:2] == (0.0, 1)
    assert integrated_autocorrelation_time(np.cos(2.0 * np.pi * t / period), dt) == tau


# ---- saturation detector: synthetic regimes, the stop schedule, recorded traces ----

T = np.arange(0.0, 1000.0, 0.5)


def _ou(n: int, h: float, tau: float, rng) -> np.ndarray:
    a = np.exp(-h / tau)
    e = rng.normal(size=n) * np.sqrt(1 - a * a)
    x = np.empty(n)
    x[0] = rng.normal()
    for i in range(1, n):
        x[i] = a * x[i - 1] + e[i]
    return x


def _lognormal(tau=10.0, sig=0.25, seed=3, t=T) -> np.ndarray:
    x = _ou(t.size, t[1] - t[0], tau, np.random.default_rng(seed))
    return np.exp(sig * x - sig**2 / 2)


def _status(q, t=T, **kw) -> str:
    return assess_saturation(t, q, SaturationStopConfig(**kw))["status"]


def test_plateau_is_saturated_with_a_mean_inside_its_error() -> None:
    r = assess_saturation(T, 1.0 * _lognormal(sig=0.3))
    assert r["status"] == "saturated" and r["saturated"] is True
    assert abs(r["mean"] - 1.0) < 3 * r["sem"]
    assert r["window_tmin"] >= 0.0 and r["window_tmax"] == pytest.approx(T[-1])


def test_post_linear_spike_is_cut_from_the_window() -> None:
    q = np.where(T < 60, 0.003 * np.exp(T / 6), 1 + 3 * np.exp(-(T - 60) / 40))
    r = assess_saturation(T, q * _lognormal(sig=0.3))
    assert r["status"] == "saturated"
    assert r["t_start"] > 100.0  # the spike and its decay are not averaged
    assert abs(r["mean"] - 1.0) < 3 * r["sem"] + 0.05


def test_late_rise_is_not_called_saturated_and_early_look_is_refused() -> None:
    rise = (1.5 + 0.8 * np.clip((T - 700) / 150, 0, 1)) * _lognormal()
    assert _status(rise) != "saturated"
    early = T < 690  # the plateau before the rise looks stationary ...
    assert _status(rise[early], T[early]) == "saturated"
    # ... but a long t_min refuses it
    assert _status(rise[early], T[early], t_min=800.0) == "too_short"


@pytest.mark.parametrize(
    ("slope", "expected"), [(0.5, {"drifting"}), (0.04, {"saturated"})]
)
def test_linear_drift_threshold(slope: float, expected: set) -> None:
    assert _status((1 + slope * T / 1000) * _lognormal()) in expected


def test_error_rates_over_seeds() -> None:
    """Fixed-seed rates: a plateau passes most of the time, drifting traces never."""
    plateau = [_status(_lognormal(sig=0.3, seed=s)) for s in range(20)]
    rise = [
        _status((1.5 + 0.8 * np.clip((T - 700) / 150, 0, 1)) * _lognormal(seed=s))
        for s in range(20)
    ]
    drift = [_status((1 + 0.5 * T / 1000) * _lognormal(seed=s)) for s in range(20)]
    assert plateau.count("saturated") >= 15
    assert "saturated" not in rise and "saturated" not in drift


def test_growth_decay_and_bursts_are_named() -> None:
    assert _status(1e-4 * np.exp(0.02 * T) * _lognormal(5, 0.1)) == "growing"
    assert _status(0.002 * T + 1e-3) in {"growing", "drifting"}
    assert _status(0.5 * np.exp(-T / 50) * _lognormal(5, 0.1) + 1e-6) == "quiescent"
    rng = np.random.default_rng(3)
    q = np.ones(T.size)
    for tb in rng.uniform(0, 1000, 12):
        q += 12 * np.exp(-np.clip(T - tb, 0, None) / 6) * (T >= tb)
    assert _status(q * _lognormal(3, 0.1, seed=3)) != "saturated"


def test_empty_and_identically_zero_traces_are_not_saturated() -> None:
    assert assess_saturation([0.0], [1.0])["status"] == "too_short"
    assert _status(np.zeros(T.size)) == "quiescent"  # zonal-response style: Q = 0


def test_species_are_gated_individually_and_cancellation_is_safe() -> None:
    ion = 2 * _lognormal(10, 0.15, seed=4)
    ele = -1.8 * _lognormal(10, 0.15, seed=5)
    both = np.c_[ion, ele]  # sum ~ 0.2, scale uses |species|
    assert _status(both, rel_sem=0.1) == "saturated"
    drifting_electron = ele * (1 + 0.6 * T / 1000)
    assert _status(np.c_[ion, drifting_electron]) == "drifting"


def test_verdict_does_not_depend_on_the_sampling() -> None:
    base = _lognormal(sig=0.3, seed=6)
    rng = np.random.default_rng(7)
    t = np.cumsum(5e-3 * rng.uniform(0.5, 1.5, 200_000))  # irregular, ~1000 a/v_t
    q = np.interp(t, T, base) * (1 + 0.2 * np.sin(2 * np.pi * t / 0.05))
    a = assess_saturation(t, q)  # fast ripple, 5e-3 steps
    b = assess_saturation(T, base)  # the same signal sampled every 0.5
    assert a["status"] == b["status"]
    assert abs(a["mean"] - b["mean"]) < 3 * max(a["sem"] or 0, b["sem"] or 0)


def test_check_waits_for_t_min_then_stops_on_a_plateau() -> None:
    """The default rule: no stop before t_min, then a 5% error bar and the mean."""
    cfg = SaturationStopConfig()
    assert (cfg.rel_sem, cfg.t_min) == (0.05, 300.0)
    q = 6.0 * _lognormal(tau=7.5, sig=0.11)  # spread and correlation of the QA run
    check = make_saturation_check(cfg, t_cap=1000.0)
    stop = None
    for i in range(127, T.size, 128):
        d = check(T[: i + 1], q[: i + 1], False)
        if d["stop"]:
            stop = T[i]
            break
    assert stop is not None and 300.0 <= stop < 800.0 and d["status"] == "saturated"
    assert d["rel_sem"] <= 0.05 and abs(d["mean"] / 6.0 - 1.0) < 0.05


def test_check_reports_the_status_when_the_cap_is_reached() -> None:
    q = (1 + 0.5 * T / 1000) * _lognormal()
    check = make_saturation_check(SaturationStopConfig(), t_cap=1000.0)
    assert check(T, q, False)["status"] == "drifting"
    assert check(T, q, True)["status"] == "cap_reached:drifting"
    short = make_saturation_check(SaturationStopConfig(), t_cap=100.0)
    assert short(T[:200], q[:200], True)["status"].startswith("cap_reached:")


def test_default_floor_and_window_shrink_to_a_short_t_max() -> None:
    """A t_max=100 deck can saturate, and a growing trace there still cannot."""
    t = T[:200]  # t < 100
    flat = _lognormal(tau=1.0, sig=0.3, t=T)[:200]
    assert make_saturation_check(SaturationStopConfig(), 100.0)(t, flat, True)[
        "saturated"
    ]
    grow = np.exp(t / 30) * flat
    grown = make_saturation_check(SaturationStopConfig(), 100.0)(t, grow, True)
    assert grown["status"] == "cap_reached:growing"


def test_check_does_not_reassess_between_looks() -> None:
    check = make_saturation_check(SaturationStopConfig(), t_cap=1000.0)
    q = _lognormal()
    first = check(T[:1700], q[:1700], False)  # t = 850: first look
    assert check(T[:1710], q[:1710], False) is first  # 5 a/v_t later: no new look
    assert check(T[:1900], q[:1900], False) is not first  # 50 a/v_t later: new look


_TRACES = Path(__file__).with_name("saturation_traces.csv")


def _recorded(name: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [r.split(",") for r in _TRACES.read_text().splitlines()[1:]]
    pick = [(float(t), float(q)) for n, t, q in rows if n == name]
    return tuple(np.array(c) for c in zip(*pick))  # type: ignore[return-value]


@pytest.mark.parametrize(
    ("name", "status"),
    [
        ("cyclone", "saturated"),  # Cyclone, adiabatic electrons: Q ~ 31
        ("growing", "growing"),  # stellarator case still rising at t = 1000
        ("quiescent", "quiescent"),  # linearly stable, Q ~ 1e-8
        ("intermittent", "intermittent"),  # correlation time too long for the window
    ],
)
def test_recorded_gkx_traces(name: str, status: str) -> None:
    t, q = _recorded(name)
    r = assess_saturation(t, q)
    assert r["status"] == status
    if status == "saturated":
        assert r["mean"] == pytest.approx(31.4, rel=0.03)
        assert r["window_tmin"] > 50.0


def test_zonal_response_is_the_jacobian_average_normalized_at_t0() -> None:
    from gkx.diagnostics.modes import zonal_response

    t = 0.1 * np.arange(1, 6)
    z = np.linspace(-np.pi, np.pi, 8, endpoint=False)
    jac = 1.0 + 0.3 * np.cos(z)
    mean = 2.0 + 0.5 * t + 0.1 * t**2
    ripple = 0.7 - t + 0.3 * t**2
    phi = np.zeros((t.size, 1, 3, z.size), dtype=complex)
    phi[:, 0, 1, :] = mean[:, None] + ripple[:, None] * np.cos(z)[None, :]
    phi[:, 0, 2, :] = 1.0e3  # another kx must not leak in
    cos_avg = float(jac @ np.cos(z) / jac.sum())

    time, ratio = zonal_response(t, phi, ModeSelection(0, 1), jac)

    # The first saved sample is not t = 0; the quadratic history is recovered exactly.
    def exact(s):
        return (2.0 + 0.5 * s + 0.1 * s**2) + (0.7 - s + 0.3 * s**2) * cos_avg

    np.testing.assert_allclose(time, np.concatenate(([0.0], t)))
    np.testing.assert_allclose(ratio, exact(np.concatenate(([0.0], t))) / exact(0.0))


@pytest.mark.parametrize("samples", [0, 1, 2])
def test_zonal_response_needs_three_samples(samples) -> None:
    from gkx.diagnostics.modes import zonal_response

    t = 0.1 * np.arange(1, samples + 1)
    phi = np.ones((samples, 1, 3, 4), dtype=complex)
    with pytest.raises(ValueError, match="at least 3"):
        zonal_response(t, phi, ModeSelection(0, 1), np.ones(4))


def test_run_summary_spectral_potential_transform_checks_its_layout() -> None:
    from gkx.artifacts.run_summary import _as_real_space, potential_real_space

    nkx, ny, nz = 4, 6, 2
    phi = np.zeros((ny // 2 + 1, nkx, nz), dtype=complex)
    phi[0, 0, :] = 1.0  # the mean mode: phi(x, y, z) is a constant, scale = ny*nkx
    for arg in (phi, np.concatenate([phi, phi[1:-1][::-1].conj()])):
        real = potential_real_space(arg, ny_full=ny)
        assert real.shape == (nkx, ny, nz)
        np.testing.assert_allclose(real, 1.0)
    assert potential_real_space(np.ones((4, 3, 2), dtype=complex)).shape == (3, 4, 2)
    with pytest.raises(ValueError, match="shape"):
        potential_real_space(phi[0])
    with pytest.raises(ValueError, match="ky rows"):
        potential_real_space(phi[:2], ny_full=ny)
    assert _as_real_space(np.ones((2, 3, 4), dtype=int)).dtype == float
    with pytest.raises(ValueError, match="real space"):
        _as_real_space(np.ones((3, 4)))


def test_run_summary_plot_helpers_refuse_bad_shapes_and_read_loose_inputs(tmp_path):
    import matplotlib.pyplot as plt
    from types import SimpleNamespace

    from gkx.artifacts import run_summary as rs

    assert rs._grid_extent(None) is None
    assert rs._grid_extent(SimpleNamespace(x0=1.0)) is None
    assert rs._grid_extent(SimpleNamespace(x0=1.0, y0=2.0)) == pytest.approx(
        (2 * np.pi, 4 * np.pi)
    )
    assert rs._decade_factor(float("nan")) == (1.0, "")
    assert rs._decade_factor(0.5) == (1.0, "")
    factor, label = rs._decade_factor(2.0e5)
    assert factor == 1.0e5 and "10^{5}" in label
    assert rs._axis_extent(None) is None and rs._axis_extent(np.array([1.0])) is None
    assert rs._axis_extent(np.array([0.0, 1.0, 2.0])) == 3.0

    _fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="2D"):
        rs.draw_phi_xy_cut(ax, np.zeros((2, 3, 4)), scale=1.0)
    with pytest.raises(ValueError, match="x, y, z"):
        rs.draw_flux_tube_3d(ax, np.zeros((2, 3)), SimpleNamespace(), scale=1.0)
    plt.close("all")

    group = SimpleNamespace(variables={"a": np.array([]), "b": np.array([1.0, np.nan])})
    assert rs._scalar(None, "a", 2.0) == 2.0
    assert rs._scalar(group, "missing", 2.0) == 2.0
    assert rs._profile(group, "b") is None and rs._profile(None, "b") is None

    base = tmp_path / "run.out.nc"
    assert rs._read_deck(base) == (None, None)
    (tmp_path / "run.toml").write_text("not = [valid", encoding="utf-8")
    assert rs._read_deck(base) == (None, tmp_path / "run.toml")
    assert rs._root_resolution(tmp_path / "run.csv") == {}


def test_run_summary_resolution_and_species_lines_fall_back_gracefully() -> None:
    from gkx.artifacts.run_summary import _resolution_lines

    assert _resolution_lines(None, {}) == []
    lines = dict(
        _resolution_lines(
            {"species": [{"name": "e", "Nm": 16}]}, {"nlaguerre": 4, "nhermite": 8}
        )
    )
    assert lines["moments"] == "Nl x Nm = 4 x 8"
    assert lines["species moments"] == "e 4 x 16"


def test_run_summary_grid_line_counts_ntheta_by_geometry_model() -> None:
    from gkx.artifacts.run_summary import _resolution_lines

    def grid_line(model, **grid):
        deck = {
            "geometry": {"model": model},
            "grid": {"Nx": 8, "Ny": 8, "Nz": 16, **grid},
        }
        return dict(_resolution_lines(deck, {}))["grid"]

    assert grid_line("vmec", ntheta=144, nperiod=2) == "Nx x Ny x Nz = 8 x 8 x 144"
    assert grid_line("s-alpha", ntheta=32, nperiod=2) == "Nx x Ny x Nz = 8 x 8 x 96"
    assert grid_line("s-alpha") == "Nx x Ny x Nz = 8 x 8 x 16"
