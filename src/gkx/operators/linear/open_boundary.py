r"""Open field-line ends: parallel streaming between absorbing walls.

``grid.boundary = "open"`` ends the field line at two walls. A Fourier ``z``
cannot carry such an end, so streaming is taken to its characteristics. The
Hermite streaming operator is ``dG/dt = -k_par v_th A dH/dz``, where ``H`` is the
non-adiabatic moment state (``G`` plus the gyroaveraged field terms on
``m = 0, 1``, :func:`gkx.operators.linear.moments.build_H`) and ``A`` is the
truncated Hermite ladder, ``A[m, m+1] = A[m+1, m] = sqrt(m+1)``. ``A`` is the
Jacobi matrix of the probabilists' Hermite polynomials, so
``A = V diag(x) V^T`` with ``x`` the ``Nm`` Gauss-Hermite nodes and ``V`` the
normalized Hermite functions at the nodes (Golub & Welsch 1969).
``W = V^T H`` is ``h`` at the discrete parallel velocities ``x_k``, and each
``W_k`` is advected at ``k_par v_th x_k``. As on periodic and linked lines
(:func:`gkx.terms.linear_terms.mirror_term`), ``d/dz`` is taken in the
skew-symmetric form ``B^{1/2} d/dz (B^{-1/2} .)``: the mirror term carries the
other ``b'/2`` ladder, and ``B^{-1/2} W_k`` is plain constant-speed advection.

Each ``W_k`` is differentiated with the third-order upwind-biased stencil
over two ghost cells per end. The ``Nz`` points are cell centres and the walls
sit half a cell outside the first and last point, so the line is
``L = Nz dz`` long. On the inflow side of a node the ghosts hold
:func:`wall_inflow`, zero: incoming ``h = 0``, as GS2's ``nonad_zero``. On the
outflow side a quadratic extrapolation turns the last point into the
second-order one-sided upwind difference. The Laguerre index and the species are spectators.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

NODE_AXIS = -4


@lru_cache(maxsize=None)
def hermite_characteristics(nm: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``x`` and orthonormal ``V`` with ``A = V diag(x) V^T`` (float64)."""

    off = np.sqrt(np.arange(1.0, nm))
    return np.linalg.eigh(np.diag(off, 1) + np.diag(off, -1))


def wall_inflow(mirrored: jnp.ndarray, reflection: Any = 0.0) -> jnp.ndarray:
    """Incoming characteristic values at a wall.

    ``mirrored`` holds the outgoing values next to the wall moved onto the
    incoming nodes (``x -> -x``) and onto the ghost cells by reflection about
    the wall. A wall returns ``reflection`` times them; ``0`` is the absorbing
    wall. A sheath that reflects electrons below a cutoff plugs in here.
    """

    return reflection * mirrored


def upwind_dz(
    W: jnp.ndarray, positive: jnp.ndarray, dz: Any, reflection: Any = 0.0
) -> jnp.ndarray:
    """Upwind ``dW/dz`` of characteristics; ``positive`` marks right-moving nodes.

    Interior: ``(W[j-2] - 6 W[j-1] + 3 W[j] + 2 W[j+1]) / (6 dz)`` for a right
    mover, mirrored for a left mover, written as the fourth-order centred
    difference plus ``sign / 12`` times the fourth difference.
    """

    if W.shape[-1] < 3:
        raise ValueError("boundary = 'open' needs Nz >= 3")

    def mirror(part: jnp.ndarray) -> jnp.ndarray:
        return wall_inflow(jnp.flip(part, axis=NODE_AXIS), reflection)

    def extrapolate(a, b, c):
        return jnp.repeat(3.0 * a - 3.0 * b + c, 2, axis=-1)

    left = jnp.where(
        positive,
        mirror(W[..., 1::-1]),
        extrapolate(W[..., :1], W[..., 1:2], W[..., 2:3]),
    )
    right = jnp.where(
        positive,
        extrapolate(W[..., -1:], W[..., -2:-1], W[..., -3:-2]),
        mirror(W[..., :-3:-1]),
    )
    P = jnp.concatenate([left, W, right], axis=-1)
    a, b, c, d, e = (P[..., i : P.shape[-1] - 4 + i] for i in range(5))
    sign = jnp.where(positive, 1.0, -1.0).astype(jnp.real(W).dtype)
    centred = a - 8.0 * b + 8.0 * d - e
    fourth = a - 4.0 * b + 6.0 * c - 4.0 * d + e
    dz_val = jnp.asarray(dz, dtype=jnp.real(W).dtype)
    return (centred + sign * fourth) / (12.0 * dz_val)


def open_stream(
    fields: Any, cache: Any, species: Any, scalars: Any, weights: Any, window: Any
) -> jnp.ndarray:
    """``-k_par v_th A dH/dz`` with absorbing walls; ``fields.H`` is ``(s, l, m, ky, kx, z)``."""

    if window is not None:
        raise NotImplementedError("boundary = 'open' runs unsharded in Hermite")
    H = fields.H
    real = jnp.real(H).dtype
    nodes_np, V_np = hermite_characteristics(int(H.shape[NODE_AXIS]))
    nodes, V = jnp.asarray(nodes_np, real), jnp.asarray(V_np, real)
    kpar, root_b = scalars.kpar_scale, jnp.sqrt(jnp.asarray(cache.bmag, real))
    W = jnp.einsum("mk,slm...->slk...", V, H / root_b)
    positive = (jnp.asarray(kpar, real) * nodes > 0.0).reshape(-1, 1, 1, 1)
    dW = root_b * upwind_dz(W, positive, cache.dz)
    out = jnp.einsum("mk,k,slk...->slm...", V, nodes, dW)
    vth = jnp.asarray(species.vth, real).reshape(-1, 1, 1, 1, 1, 1)
    return -weights.streaming * kpar * vth * out


def refuse_open(cache: Any, feature: str) -> None:
    """Raise when ``feature``, which needs a periodic or linked ``z``, meets open ends."""

    if getattr(cache, "open_ends", False):
        raise NotImplementedError(
            f"{feature} assumes a periodic or linked z; boundary = 'open' supports "
            "the explicit serial steppers only"
        )


def _nonzero(value: Any) -> bool:
    return isinstance(value, jax.core.Tracer) or bool(np.any(np.asarray(value) != 0))


def open_cache(cache: Any, boundary: str, grid: Any, geom: Any, params: Any) -> Any:
    """Mark the cache of an open line; refuse what an open line cannot honour."""

    if boundary != "open":
        return cache
    problems = []
    if bool(getattr(grid, "non_twist", False)) or _nonzero(geom.s_hat):
        problems.append("zero magnetic shear (no twist-and-shift chains)")
    if _nonzero(params.closure):
        problems.append("hermite_closure = 'hypercollision' (|k_z| closure)")
    if _nonzero(params.hypercollisions_kz) and _nonzero(params.nu_hyper_m):
        problems.append("hypercollisions_kz = 0 (|k_z| hypercollisions)")
    if problems:
        raise NotImplementedError("boundary = 'open' needs " + "; ".join(problems))
    return replace(cache, open_ends=True)
