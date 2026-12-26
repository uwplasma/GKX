"""Pure numerical helpers for differentiable geometry bridge routines."""

from __future__ import annotations

import warnings
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.geometry.backend_discovery import _is_traced


def _effective_shat(shat: Any) -> Any:
    """Replace exact zero shear with unity for radial coordinate normalization."""

    if isinstance(shat, np.ndarray):
        return np.where(shat == 0.0, 1.0, shat)
    arr = jnp.asarray(shat)
    return jnp.where(arr == 0.0, jnp.ones_like(arr), arr)


def _interp_radial(
    values: jnp.ndarray, s_grid: jnp.ndarray, s_value: float
) -> jnp.ndarray:
    arr = jnp.asarray(values)
    s = jnp.asarray(s_grid, dtype=arr.dtype)
    s_val = jnp.asarray(float(s_value), dtype=arr.dtype)
    if arr.ndim == 1:
        return jnp.interp(s_val, s, arr)
    if arr.ndim == 2:
        return jax.vmap(lambda col: jnp.interp(s_val, s, col), in_axes=1, out_axes=0)(
            arr
        )
    raise ValueError("radial interpolation expects a one- or two-dimensional array")


def _boozer_half_mesh_s_grid(
    raw_jlist: Any | None,
    *,
    ns_b: int,
    ns_b_full: int,
    dtype: Any,
) -> jnp.ndarray:
    """Return normalized Boozer half-mesh coordinates from API surface indices.

    ``booz_xform_jax`` exposes ``jlist`` using VMEC/Fortran half-mesh indexing
    where the first interior half mesh is ``j=2``.  The corresponding normalized
    radial coordinate is therefore ``(j - 1.5) / ns_b_full``, matching the
    imported VMEC/EIK half mesh ``0.5 * (s_full[:-1] + s_full[1:])``.
    """

    if raw_jlist is None:
        return (jnp.arange(int(ns_b), dtype=dtype) + 0.5) / float(
            max(int(ns_b_full), 1)
        )
    jlist = jnp.asarray(raw_jlist, dtype=dtype)
    return (jlist - 1.5) / float(max(int(ns_b_full), 1))


def _flux_labels(phi: Any, ns: int) -> np.ndarray | None:
    """Return the normalized flux of the ``ns`` full-mesh surfaces of a VMEC ``phi``.

    ``None`` means a mesh uniform in flux (``APHI = 1``), or one whose inner flux values
    are missing or not monotonic: that case warns, and the surfaces are then labelled by
    mesh position. Traced fluxes and a nonfinite edge flux raise ``ValueError``.
    """

    if isinstance(phi, jax.core.Tracer):
        raise ValueError(
            "the flux labels of the VMEC surfaces must be static under a JAX trace: "
            "pass a VMEC input with APHI, or a wout whose phi is not traced"
        )
    uniform = np.linspace(0.0, 1.0, int(ns))
    try:
        flux = np.zeros(0) if phi is None else np.asarray(phi, dtype=float)
    except (TypeError, ValueError):
        flux = np.zeros(0)
    if flux.size and not np.isfinite(flux.flat[-1]):
        raise ValueError("the edge toroidal flux of the VMEC equilibrium is not finite")
    known = flux.shape == uniform.shape and flux[-1] != 0.0
    if known:
        label = flux / flux[-1]
        known = bool(np.all(np.diff(label) > 0.0))
    if not known:
        warnings.warn(
            "the toroidal flux of the VMEC surfaces is unknown or not monotonic; "
            "taking the mesh as uniform in flux (APHI = 1)",
            stacklevel=2,
        )
        return None
    # 1e-6 also accepts a uniform mesh stored in single precision.
    return None if np.allclose(label, uniform, rtol=0.0, atol=1.0e-6) else label


def _radial_derivative_profile(values: jnp.ndarray, spacing: float) -> jnp.ndarray:
    arr = jnp.asarray(values)
    if arr.ndim != 1:
        raise ValueError("radial derivative expects a one-dimensional profile")
    if int(arr.shape[0]) < 2:
        return jnp.zeros_like(arr)
    ds = jnp.asarray(float(spacing), dtype=arr.dtype)
    deriv = jnp.empty_like(arr)
    deriv = deriv.at[0].set((arr[1] - arr[0]) / ds)
    deriv = deriv.at[-1].set((arr[-1] - arr[-2]) / ds)
    if int(arr.shape[0]) > 2:
        deriv = deriv.at[1:-1].set((arr[2:] - arr[:-2]) / (2.0 * ds))
    return deriv


def _radial_derivative_array(values: jnp.ndarray, spacing: float) -> jnp.ndarray:
    arr = jnp.asarray(values)
    if arr.ndim != 2:
        raise ValueError(
            "radial derivative expects a two-dimensional surface-mode array"
        )
    if int(arr.shape[0]) < 2:
        return jnp.zeros_like(arr)
    ds = jnp.asarray(float(spacing), dtype=arr.dtype)
    deriv = jnp.empty_like(arr)
    deriv = deriv.at[0].set((arr[1] - arr[0]) / ds)
    deriv = deriv.at[-1].set((arr[-1] - arr[-2]) / ds)
    if int(arr.shape[0]) > 2:
        deriv = deriv.at[1:-1].set((arr[2:] - arr[:-2]) / (2.0 * ds))
    return deriv


def _evaluate_boozer_cosine_series_on_field_line(
    theta: jnp.ndarray,
    *,
    coeffs: jnp.ndarray,
    ixm_b: jnp.ndarray,
    ixn_b: jnp.ndarray,
    iota: jnp.ndarray,
    alpha: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    theta_arr = jnp.asarray(theta)
    coeff_arr = jnp.asarray(coeffs, dtype=theta_arr.dtype)
    m = jnp.asarray(ixm_b, dtype=theta_arr.dtype)
    n = jnp.asarray(ixn_b, dtype=theta_arr.dtype)
    iota_safe = jnp.where(
        jnp.abs(iota) < 1.0e-12, jnp.sign(iota + 1.0e-30) * 1.0e-12, iota
    )
    zeta = (theta_arr - jnp.asarray(float(alpha), dtype=theta_arr.dtype)) / iota_safe
    phase = m[:, None] * theta_arr[None, :] - n[:, None] * zeta[None, :]
    dphase_dtheta = m[:, None] - n[:, None] / iota_safe
    values = jnp.sum(coeff_arr[:, None] * jnp.cos(phase), axis=0)
    dvalues_dtheta = jnp.sum(
        -coeff_arr[:, None] * dphase_dtheta * jnp.sin(phase), axis=0
    )
    return values, dvalues_dtheta


def _sinc(x: jnp.ndarray) -> jnp.ndarray:
    """``sin(x) / x``, by its power series near zero, where the quotient loses digits."""

    near = jnp.abs(x) < 0.5
    y = jnp.where(near, x * x, 0.0)
    far = jnp.where(near, 1.0, x)
    series = 1 - y / 6 * (1 - y / 20 * (1 - y / 42 * (1 - y / 72 * (1 - y / 110))))
    return jnp.where(near, series, jnp.sin(far) / far)


def _inverse_field_terms(bmnc, xm, xn, iota, alpha, *, oversample=8, keep=3):
    """Fourier terms of ``1/|B|`` on the field line ``alpha = theta - iota zeta``.

    ``|B| = sum bmnc cos(xm theta - xn zeta)`` is sampled on a grid in both
    angles, inverted and transformed back, so that on the line
    ``1/|B| = Re sum c exp(i k theta)`` with ``k = m - n/iota``. Kept are
    ``keep`` times the m and n range of the mode table (at least 16 each); the
    grid has ``oversample`` times that range. Returns ``k``, ``c`` and the
    truncation: the largest dropped harmonic of ``1/|B|`` (its cosine amplitude)
    relative to its mean. Concrete values above 1e-5 are refused; traced calls
    are not checked. A harmonic of ``|B|`` with relative amplitude 0.3 gives
    5e-11 at a quarter of the table's range and 4e-6 at half of it.
    """

    xm, xn = np.asarray(xm).astype(int), np.asarray(xn).astype(int)
    period = int(np.gcd.reduce(np.abs(xn))) or 1
    n = xn // period
    m_max = max(int(np.abs(xm).max()), 16)
    n_max = max(int(np.abs(n).max()), 16) if n.any() else 0
    shape = (oversample * m_max, max(oversample * n_max, 1))
    bmnc = jnp.asarray(bmnc)
    spectrum = jnp.zeros(shape, dtype=jnp.result_type(bmnc.dtype, jnp.complex64))
    spectrum = spectrum.at[xm % shape[0], -n % shape[1]].add(bmnc)
    field = jnp.abs(jnp.fft.ifft2(spectrum).real) * spectrum.size
    inverse = jnp.fft.rfft2(1.0 / jnp.maximum(field, 1.0e-30)) / field.size
    m = np.rint(np.fft.fftfreq(shape[0], 1.0 / shape[0])).astype(int)
    rows = np.flatnonzero(np.abs(m) <= keep * m_max)
    columns = np.arange(keep * n_max + 1)
    size = jax.lax.stop_gradient(jnp.abs(inverse))
    truncation = 2.0 * jnp.max(size.at[np.ix_(rows, columns)].set(0.0)) / size[0, 0]
    if not _is_traced(truncation) and float(truncation) > 1.0e-5:
        raise ValueError(
            f"1/|B| is not resolved by the mode table: a dropped harmonic has "
            f"{float(truncation):.1e} of the mean (limit 1e-5); raise mboz and nboz"
        )
    nz = jnp.asarray(columns * period, dtype=size.dtype)
    k = jnp.asarray(m[rows], dtype=size.dtype)[:, None] + nz[None, :] / iota
    c = inverse[np.ix_(rows, columns)] * jnp.where(nz == 0, 1.0, 2.0)
    c = c * jnp.exp(-1j * nz * alpha / iota)
    return k.ravel(), c.ravel(), truncation


@jax.jit  # compiled also when the caller differentiates eagerly
def _line_integral(theta, start, k, c):
    """``int_start^theta dtheta / |B|`` and its integrand at ``theta``."""

    width = theta - start
    middle = k * (0.5 * (theta + start))[:, None]
    waves = _sinc(0.5 * k * width[:, None])
    integral = (waves * jnp.cos(middle)) @ c.real - (waves * jnp.sin(middle)) @ c.imag
    phase = k * theta[:, None]
    return width * integral, jnp.cos(phase) @ c.real - jnp.sin(phase) @ c.imag


def _equal_arc_angles(bmnc, xm, xn, iota, alpha, uniform):
    """Angles that divide a field line into intervals of equal arc length.

    In Boozer angles ``dl/dtheta`` is a surface constant over ``|B|``. The line
    runs from ``uniform[0]`` to ``uniform[-1]``, and the spacing of ``uniform``
    gives the wanted fractions of its length. The series of ``1/|B|`` is
    integrated term by term and inverted by Newton; the last two steps are
    traced and give first and second derivatives. Returns the angles,
    ``int dtheta / |B|`` over the line and the truncation of the series (see
    :func:`_inverse_field_terms`).
    """

    uniform = jnp.asarray(uniform)
    start, end = uniform[0], uniform[-1]
    k, c, truncation = _inverse_field_terms(bmnc, xm, xn, iota, alpha)
    fixed = jax.lax.stop_gradient((k, c))
    cells = max(256, 2 * (uniform.size - 1))
    edges = jnp.linspace(start, end, cells + 1, dtype=uniform.dtype)
    table = _line_integral(edges, start, *fixed)[0]
    total = _line_integral(uniform[-1:], start, k, c)[0][0]
    target = (uniform - start) / (end - start) * total
    goal = jax.lax.stop_gradient(target)
    theta = jnp.interp(goal, table, edges)
    cell = jnp.clip(jnp.searchsorted(table, goal, side="right") - 1, 0, cells - 1)
    for _ in range(3):  # safeguarded: each angle stays in the cell that holds it
        value, density = _line_integral(theta, start, *fixed)
        theta = jnp.clip(theta - (value - goal) / density, edges[cell], edges[cell + 1])
    theta = jax.lax.stop_gradient(theta)
    # One traced step makes the first derivative exact, the second one the second.
    for _ in range(2):
        value, density = _line_integral(theta, start, k, c)
        theta = theta - (value - target) / density
    return theta, total, truncation


__all__ = [
    "_boozer_half_mesh_s_grid",
    "_effective_shat",
    "_equal_arc_angles",
    "_evaluate_boozer_cosine_series_on_field_line",
    "_flux_labels",
    "_interp_radial",
    "_radial_derivative_array",
    "_radial_derivative_profile",
]
