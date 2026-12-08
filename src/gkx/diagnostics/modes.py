"""Mode-selection and eigenfunction extraction diagnostics."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EigenfunctionComparisonMetrics:
    """Phase-aligned eigenfunction comparison summary."""

    overlap: float
    relative_l2: float
    phase_shift: float


@dataclass(frozen=True)
class ModeSelection:
    ky_index: int
    kx_index: int
    z_index: int = 0


def select_ky_index(ky: np.ndarray, ky_target: float) -> int:
    """Return the best ky index for a requested target.

    For nonzero requests, prefer a nonzonal mode with the closest absolute
    magnitude, then prefer a sign match when one exists. This avoids collapsing
    sparse signed grids such as ``[0, -k]`` onto the zonal row when the user
    requests ``+k``.
    """

    ky_arr = np.asarray(ky, dtype=float)
    if ky_arr.ndim != 1 or ky_arr.size == 0:
        raise ValueError("ky must be a non-empty one-dimensional array")

    if np.isclose(ky_target, 0.0):
        return int(np.argmin(np.abs(ky_arr)))

    abs_target = abs(float(ky_target))
    same = np.abs(ky_arr[(ky_arr != 0) & (np.signbit(ky_arr) == np.signbit(ky_target))])
    if same.size and abs_target > same.max() * (1 + 1e-6):  # else: opposite-sign alias
        raise ValueError(f"ky={ky_target:g} is beyond the grid (max {same.max():g})")
    magnitude_error = np.abs(np.abs(ky_arr) - abs_target)
    # Rows equidistant from the request up to round-off tie, and the larger |ky|
    # wins, so float32 and float64 grids pick the same row.
    tol = 1e-6 * float(np.max(np.abs(ky_arr)))
    tied = magnitude_error <= magnitude_error.min() + tol
    nonzero_penalty = np.isclose(ky_arr, 0.0).astype(int)
    sign_penalty = np.where(np.signbit(ky_arr) == np.signbit(ky_target), 0, 1)
    direct_error = np.abs(ky_arr - float(ky_target))

    keys = (direct_error, -np.abs(ky_arr), sign_penalty, nonzero_penalty, ~tied)
    pick = int(np.lexsort(keys)[0])
    if np.ptp(np.abs(ky_arr[tied])) > tol:
        warnings.warn(
            f"ky={ky_target:g} is halfway between grid rows; the larger row is "
            f"taken, ky={abs(ky_arr[pick]):.6g}",
            RuntimeWarning,
            stacklevel=2,
        )
    return pick


def extract_mode_time_series(
    phi_t: np.ndarray, sel: ModeSelection, method: str = "z_index"
) -> np.ndarray:
    """Extract a complex mode time series from phi_t(t, ky, kx, z)."""

    data = phi_t[:, sel.ky_index, sel.kx_index, :]
    z_index = min(max(int(sel.z_index), 0), max(data.shape[1] - 1, 0))

    def _late_time_mode(arr: np.ndarray, *, mode_method: str) -> np.ndarray:
        n = arr.shape[0]
        tail_start = int(0.6 * n)
        tail = arr[tail_start:] if tail_start < n else arr
        finite_rows = np.isfinite(tail).all(axis=1)
        if finite_rows.any():
            tail = tail[finite_rows]
        else:
            finite_all = np.isfinite(arr).all(axis=1)
            if finite_all.any():
                tail = arr[finite_all]
        if tail.shape[0] == 0:
            raise ValueError("not enough finite samples for late-time mode extraction")
        if mode_method == "snapshot":
            ref_idx = int(np.argmax(np.linalg.norm(tail, axis=1)))
            return tail[ref_idx]
        if mode_method == "svd":
            _u, _s, vh = np.linalg.svd(tail, full_matrices=False)
            mode = vh[0]
            ref_idx = int(np.argmax(np.linalg.norm(tail, axis=1)))
            ref = tail[ref_idx]
            phase = np.vdot(mode, ref)
            if phase != 0.0:
                mode = mode * np.exp(-1j * np.angle(phase))
            return mode
        raise ValueError("mode_method must be 'snapshot' or 'svd'")

    def _project_onto_mode(arr: np.ndarray, mode: np.ndarray) -> np.ndarray:
        denom = np.vdot(mode, mode)
        if not np.isfinite(denom) or abs(denom) <= 0.0:
            return arr[:, z_index]
        return (arr @ mode.conj()) / denom

    if method == "z_index":
        return data[:, z_index]
    if method == "max":
        idx = np.argmax(np.abs(data), axis=1)
        return data[np.arange(data.shape[0]), idx]
    if method == "project":
        try:
            mode = _late_time_mode(data, mode_method="snapshot")
        except ValueError:
            return data[:, z_index]
        return _project_onto_mode(data, mode)
    if method == "svd":
        if not np.isfinite(data).all():
            return extract_mode_time_series(phi_t, sel, method="z_index")
        try:
            mode = _late_time_mode(data, mode_method="svd")
        except np.linalg.LinAlgError:
            return extract_mode_time_series(phi_t, sel, method="project")
        return _project_onto_mode(data, mode)
    raise ValueError("method must be one of {'z_index', 'max', 'project', 'svd'}")


def extract_mode(phi_t: np.ndarray, sel: ModeSelection) -> np.ndarray:
    """Extract a complex mode time series from phi_t(t, ky, kx, z)."""

    return extract_mode_time_series(phi_t, sel, method="z_index")


def extract_eigenfunction(
    phi_t: np.ndarray,
    t: np.ndarray,
    sel: ModeSelection,
    z: np.ndarray | None = None,
    method: str = "svd",
    tmin: float | None = None,
    tmax: float | None = None,
) -> np.ndarray:
    """Extract a normalized eigenfunction in z from phi_t(t, ky, kx, z)."""

    if phi_t.ndim != 4:
        raise ValueError("phi_t must have shape (t, ky, kx, z)")
    if t.ndim != 1:
        raise ValueError("t must be 1D")
    if t.shape[0] != phi_t.shape[0]:
        raise ValueError("t and phi_t must have consistent time dimension")

    mask = np.ones_like(t, dtype=bool)
    if tmin is not None:
        mask &= t >= tmin
    if tmax is not None:
        mask &= t <= tmax
    data = phi_t[mask, sel.ky_index, sel.kx_index, :]
    if data.shape[0] == 0:
        raise ValueError("empty time window for eigenfunction extraction")

    def _snapshot_mode(arr: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(arr, axis=1)
        idx = int(np.argmax(norms))
        return arr[idx]

    if method == "snapshot":
        finite_rows = np.isfinite(data).all(axis=1)
        data_finite = data[finite_rows] if finite_rows.any() else data
        mode = _snapshot_mode(data_finite)
    elif method == "svd":
        if not np.isfinite(data).all():
            finite_rows = np.isfinite(data).all(axis=1)
            data_finite = data[finite_rows] if finite_rows.any() else data
            mode = _snapshot_mode(data_finite)
        else:
            try:
                _u, _s, vh = np.linalg.svd(data, full_matrices=False)
                mode = vh[0]
                ref = _snapshot_mode(data)
                phase = np.vdot(mode, ref)
                if phase != 0.0:
                    mode = mode * np.exp(-1j * np.angle(phase))
            except np.linalg.LinAlgError:
                mode = _snapshot_mode(data)
    else:
        raise ValueError("method must be one of {'svd', 'snapshot'}")

    if z is not None:
        if z.ndim != 1:
            raise ValueError("z must be 1D when provided")
        if z.shape[0] != mode.shape[0]:
            raise ValueError("z must have the same length as the eigenfunction")
        idx0 = int(np.argmin(np.abs(z)))
        ref = mode[idx0]
        if ref != 0.0:
            mode = mode / ref
        else:
            scale = np.max(np.abs(mode))
            if scale > 0.0:
                mode = mode / scale
    else:
        scale = np.max(np.abs(mode))
        if scale > 0.0:
            mode = mode / scale
    return mode


def normalize_eigenfunction(eigenfunction: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Normalize an eigenfunction by its value at theta=0 (nearest z=0)."""

    idx = int(np.argmin(np.abs(z)))
    scale = eigenfunction[idx]
    if scale == 0:
        return eigenfunction
    return eigenfunction / scale


def zonal_response(
    t: np.ndarray,
    phi_t: np.ndarray,
    selection: ModeSelection,
    jacobian: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(t, <phi>(t) / <phi>(0))`` for a zonal (``k_y = 0``) mode.

    ``<phi>`` is the flux-surface average, the sum over ``z`` weighted by the
    geometry Jacobian, of the potential history at the selected ``k_x``; it is
    what the Rosenbluth-Hinton residual and the collisional zonal damping are
    stated for, unlike the midplane value in ``RuntimeLinearResult.signal``.
    Saved samples start at the first sampling time, so ``<phi>(0)`` is the
    quadratic extrapolation of the first three, and the trace is returned with
    the ``t = 0`` point prepended.
    """

    if np.shape(t)[0] < 3 or np.shape(phi_t)[0] < 3:
        raise ValueError(
            "zonal_response needs at least 3 saved samples to extrapolate t = 0"
        )
    w = np.asarray(jacobian, dtype=float)
    w = w / w.sum()
    avg = np.asarray(phi_t)[:, selection.ky_index, selection.kx_index, :] @ w
    p0 = 3.0 * avg[0] - 3.0 * avg[1] + avg[2]
    return np.concatenate(([0.0], t)), np.concatenate(([1.0], avg / p0))


__all__ = [
    "EigenfunctionComparisonMetrics",
    "ModeSelection",
    "extract_eigenfunction",
    "extract_mode",
    "extract_mode_time_series",
    "normalize_eigenfunction",
    "select_ky_index",
    "zonal_response",
]
