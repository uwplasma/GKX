"""Pure numerical helpers for differentiable geometry bridge routines."""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np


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


def _equal_arc_angles(
    arc_density: Callable[[jnp.ndarray], jnp.ndarray],
    uniform: jnp.ndarray,
    cells: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Angles that divide a field line into intervals of equal arc length.

    ``arc_density(theta)`` is ``dl/dtheta`` at arbitrary angles and ``uniform``
    the equally spaced angles from one end of the line to the other. The length
    is integrated with four-point Gauss-Legendre on ``cells`` cells and inverted
    by Newton. The last Newton step stays outside ``stop_gradient`` and carries
    the implicit derivative, so the angles are smooth in every parameter of
    ``arc_density``. Returns the angles and the total length.
    """

    dtype = uniform.dtype
    nodes, weights = np.polynomial.legendre.leggauss(4)
    x = jnp.asarray(0.5 * (nodes + 1.0), dtype=dtype)
    w = jnp.asarray(0.5 * weights, dtype=dtype)
    edges = jnp.linspace(uniform[0], uniform[-1], cells + 1, dtype=dtype)
    step = edges[1] - edges[0]

    def integral(start: jnp.ndarray, width: jnp.ndarray) -> jnp.ndarray:
        points = start[:, None] + width[:, None] * x
        return width * (arc_density(points.ravel()).reshape(points.shape) @ w)

    length = jnp.concatenate(
        [
            jnp.zeros((1,), dtype=dtype),
            jnp.cumsum(integral(edges[:-1], jnp.full((cells,), step, dtype=dtype))),
        ]
    )
    target = (uniform - uniform[0]) / (uniform[-1] - uniform[0]) * length[-1]
    theta = jax.lax.stop_gradient(jnp.interp(target, length, edges))
    cell = jnp.clip(jnp.searchsorted(edges, theta, side="right") - 1, 0, cells - 1)

    def newton(theta: jnp.ndarray) -> jnp.ndarray:
        residual = length[cell] + integral(edges[cell], theta - edges[cell]) - target
        return theta - residual / jax.lax.stop_gradient(arc_density(theta))

    for _ in range(2):
        theta = jax.lax.stop_gradient(newton(theta))
    return newton(theta), length[-1]


__all__ = [
    "_boozer_half_mesh_s_grid",
    "_effective_shat",
    "_equal_arc_angles",
    "_evaluate_boozer_cosine_series_on_field_line",
    "_interp_radial",
    "_radial_derivative_array",
    "_radial_derivative_profile",
]
