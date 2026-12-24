r"""Open field-line ends: parallel streaming between walls.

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

``grid.open_wall = "sheath"`` replaces the absorbing wall by the linearised
conducting sheath (:func:`sheath_nodes`).
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12

NODE_AXIS = -4
# An A100's default float32 contraction is TF32: 1.3% on the wall damping rate.
_EXACT = jax.lax.Precision.HIGHEST


@lru_cache(maxsize=None)
def hermite_characteristics(nm: int) -> tuple[np.ndarray, np.ndarray]:
    """Nodes ``x`` and orthonormal ``V`` with ``A = V diag(x) V^T`` (float64)."""

    off = np.sqrt(np.arange(1.0, nm))
    x, V = np.linalg.eigh(np.diag(off, 1) + np.diag(off, -1))
    return x, V * np.sign(V[0])  # V[0] = sqrt(w) > 0: W_k = sqrt(w_k) (h/F0)(x_k)


def floating_lambda(mass_ratio: float, tau: float = 0.0) -> float:
    r"""Floating sheath drop ``Lambda = e phi_sh / T_e``.

    .. math:: \Lambda = \tfrac12 \ln[m_i / (2 \pi m_e (1 + T_i/T_e))],

    where the one-sided Maxwellian electron flux ``n v_te e^{-Lambda}/sqrt(2 pi)``
    equals the Bohm ion flux ``n c_s sqrt(1 + T_i/T_e)`` (Shi, PhD thesis,
    arXiv:1708.07283, eqs. E.21-E.22 for ``T_i = 0``; Giacomin et al.,
    J. Comput. Phys. 463, 111294 (2022), eqs. 61-62 and below 66).
    """

    return 0.5 * float(np.log(mass_ratio / (2.0 * np.pi * (1.0 + tau))))


def sheath_drop(grid: Any, species: Any) -> float | None:
    """``Lambda`` of ``[grid] open_wall = "sheath"``: ``sheath_lambda``, else floating."""

    if grid.open_wall != "sheath" or grid.sheath_lambda is not None:
        return grid.sheath_lambda if grid.open_wall == "sheath" else None
    ion = next((s for s in species if s.charge > 0.0), None)
    electron = next((s for s in species if s.charge < 0.0), None)
    if ion is None or electron is None:
        raise ValueError("open_wall = 'sheath' needs kinetic ions and electrons")
    tau = ion.temperature / electron.temperature
    return floating_lambda(ion.mass / electron.mass, tau)


@lru_cache(maxsize=None)
def sheath_nodes(nm: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Reflection ``theta_k`` and cutoff source ``s_k`` of the linearised sheath.

    An electron leaving with ``x^2 / 2 < Lambda`` (``x = v_par / v_te``) is
    reflected, a faster one is absorbed, ions are absorbed (logical/conducting
    sheath: Parker et al., J. Comput. Phys. 104, 41 (1993); Shi et al.,
    J. Plasma Phys. 83, 905830304 (2017), Sec. 3, wall grounded). Linearised
    about a Maxwellian (derived here), the incoming ``g`` at the wall is

    .. math:: g_{in}(x) = \theta(x) g_{out}(-x)
              + F_0(x_c) \delta x_c \delta(|x| - x_c),
              \quad x_c = \sqrt{2 \Lambda},
              \quad \delta x_c = e \delta\phi_{sh} / (T_e x_c),

    the second term being the cutoff shift by the sheath-entrance potential.
    Filling the nodes' fluxes ``x_k w_k`` from the fastest down, ``theta_k``
    is the reflected fraction of node ``k`` that absorbs exactly the
    continuous flux ``e^{-Lambda} / sqrt(2 pi)`` of ``g_out = F_0`` (a partial
    node, as the flux-weighted partial cell of Shi et al. 2017, eq. 3.1). The
    source is shared linearly between the two nodes around ``x_c``, so its
    density and particle flux are exact. ``s_k`` is per unit
    ``e delta phi_sh / T_e``, in node units ``W_k = sqrt(w_k) g / F_0``.
    """

    x, V = hermite_characteristics(nm)
    a = np.abs(x - x[::-1]) / 2.0  # exact +-x pairs
    w = np.maximum((V[0] ** 2 + V[0, ::-1] ** 2) / 2.0, 1e-300)  # far nodes underflow
    xc, pdf = float(np.sqrt(2.0 * lam)), np.exp(-lam) / np.sqrt(2.0 * np.pi)
    above = 0.5 * np.sum(np.where(a[None, :] > a[:, None], a * w, 0.0), axis=1)
    theta = np.where(a > 0.0, np.clip(1.0 - (pdf - above) / (a * w + 1e-300), 0, 1), 1)
    grid = np.unique(a[a > 0.0])
    share = np.asarray([np.interp(xc, grid, e) for e in np.eye(grid.size)])
    share = np.where(
        a > 0.0, share[np.minimum(np.searchsorted(grid, a), grid.size - 1)], 0
    )
    return theta, share * pdf / (xc * np.sqrt(w))


def wall_inflow(
    mirrored: jnp.ndarray, reflection: Any = 0.0, offset: Any = None
) -> jnp.ndarray:
    """Incoming characteristic values at a wall.

    ``mirrored`` holds the outgoing values next to the wall moved onto the
    incoming nodes (``x -> -x``) and onto the ghost cells by reflection about
    the wall. A wall returns ``reflection`` times them plus ``offset``; ``0``
    and ``None`` is the absorbing wall (incoming ``h = 0``). The sheath's
    ``offset`` turns the reflection of ``h`` into one of ``g`` and adds the
    cutoff source (:func:`open_stream`).
    """

    inflow = reflection * mirrored
    return inflow if offset is None else inflow + offset


def upwind_dz(
    W: jnp.ndarray,
    positive: jnp.ndarray,
    dz: Any,
    reflection: Any = 0.0,
    offset: Any = None,
) -> jnp.ndarray:
    """Upwind ``dW/dz`` of characteristics; ``positive`` marks right-moving nodes.

    Interior: ``(W[j-2] - 6 W[j-1] + 3 W[j] + 2 W[j+1]) / (6 dz)`` for a right
    mover, mirrored for a left mover, written as the fourth-order centred
    difference plus ``sign / 12`` times the fourth difference. ``offset`` is
    ``None`` or ``(coef, chi)``: ``coef * chi`` is added to the inflow, with
    ``chi`` on the ``z`` cells (reflected about the wall like ``W``).
    """

    if W.shape[-1] < 3:
        raise ValueError("boundary = 'open' needs Nz >= 3")

    def mirror(part: jnp.ndarray, cells: slice) -> jnp.ndarray:
        off = None if offset is None else offset[0] * offset[1][..., cells]
        return wall_inflow(jnp.flip(part, axis=NODE_AXIS), reflection, off)

    def extrapolate(a, b, c):
        return jnp.repeat(3.0 * a - 3.0 * b + c, 2, axis=-1)

    left = jnp.where(
        positive,
        mirror(W[..., 1::-1], slice(1, None, -1)),
        extrapolate(W[..., :1], W[..., 1:2], W[..., 2:3]),
    )
    right = jnp.where(
        positive,
        extrapolate(W[..., -1:], W[..., -2:-1], W[..., -3:-2]),
        mirror(W[..., :-3:-1], slice(None, -3, -1)),
    )
    P = jnp.concatenate([left, W, right], axis=-1)
    a, b, c, d, e = (P[..., i : P.shape[-1] - 4 + i] for i in range(5))
    sign = jnp.where(positive, 1.0, -1.0).astype(jnp.real(W).dtype)
    centred = a - 8.0 * b + 8.0 * d - e
    fourth = a - 4.0 * b + 6.0 * c - 4.0 * d + e
    dz_val = jnp.asarray(dz, dtype=jnp.real(W).dtype)
    return (centred + sign * fourth) / (12.0 * dz_val)


def wall_closure(cache: Any, species: Any, H: jnp.ndarray, chi: Any) -> tuple:
    """``(reflection, offset)`` of :func:`upwind_dz`: absorbing, or the sheath.

    ``chi = Z J_l phi / T`` on ``m = 0`` (``H - G`` there), shaped like ``H[:, :, :1]``.
    Ions come in with ``g = 0``: a Bohm outflow ``c_s' dn_i`` needs a flowing
    background, which a Maxwellian at rest does not have (docs, open-boundary).
    """

    lam = getattr(cache, "sheath_lambda", None)
    if lam is None:
        return 0.0, None
    real = jnp.real(H).dtype
    theta, source = (
        jnp.asarray(a, real).reshape(-1, 1, 1, 1)
        for a in sheath_nodes(int(H.shape[NODE_AXIS]), lam)
    )
    root_w = jnp.asarray(hermite_characteristics(int(H.shape[NODE_AXIS]))[1][0], real)
    root_w = root_w.reshape(-1, 1, 1, 1)
    electron = (jnp.asarray(species.charge) < 0.0).reshape(-1, 1, 1, 1, 1, 1)
    coef = jnp.where(electron, (1.0 - theta) * root_w - source, root_w)
    return jnp.where(electron, theta, 0.0), (coef, chi)


def wall_fluxes(
    H: jnp.ndarray, G: jnp.ndarray, cache: Any, species: Any, kpar: Any = 1.0
) -> dict[str, jnp.ndarray]:
    r"""Particle, energy and free-energy flux out through each wall.

    Arrays ``(wall, s, ky, kx)``, wall 0 at ``z_max`` and 1 at ``z_min``, per
    unit ``n_s`` (energy also per ``T_s``) and in units of ``k_par v_ts``. The
    outgoing nodes are extrapolated quadratically to the wall, the incoming
    ones are the wall closure of them; with ``g = W - sqrt(w) chi``,
    ``particle = sum_k x_k sqrt(w_k) g_k`` (``l = 0``),
    ``energy = sum_k x_k sqrt(w_k) [(x_k^2/2 + 1) g_{0k} + g_{1k}]``
    (``m v_par^2/2 + mu B`` in the Laguerre basis) and
    ``free_energy = sum_{l,k} x_k |W_k|^2 / 2``, the wall term of
    ``dW/dt`` of stage 1. Electrostatic, ``H`` and ``G`` as in :func:`open_stream`.
    """

    real = jnp.real(H).dtype
    x_np, V_np = hermite_characteristics(int(H.shape[NODE_AXIS]))
    x = jnp.asarray(x_np, real).reshape(-1, 1, 1, 1)
    root_w = jnp.asarray(V_np[0], real).reshape(-1, 1, 1, 1)
    W = jnp.einsum("mk,slm...->slk...", jnp.asarray(V_np, real), H, precision=_EXACT)
    chi = (H - G)[:, :, :1]
    reflection, offset = wall_closure(cache, species, H, chi)
    rows: dict[str, list] = {"particle": [], "energy": [], "free_energy": []}
    for (a, b, c), sign in (((-1, -2, -3), 1.0), ((0, 1, 2), -1.0)):

        def at_wall(A):
            cell = lambda j: A[..., j : (j + 1) or None]  # noqa: E731
            return (15.0 * cell(a) - 10.0 * cell(b) + 3.0 * cell(c)) / 8.0

        Ww, chi_w = at_wall(W), at_wall(chi)
        off = None if offset is None else offset[0] * chi_w
        inflow = wall_inflow(jnp.flip(Ww, axis=NODE_AXIS), reflection, off)
        Ww = jnp.where(sign * kpar * x > 0.0, Ww, inflow)[..., 0]
        g = Ww - (root_w * chi_w)[..., 0]
        flux = (sign * kpar * x * root_w)[..., 0]
        g1 = g[:, 1] if g.shape[1] > 1 else 0.0
        energy = (x[..., 0] ** 2 / 2.0 + 1.0) * g[:, 0] + g1
        rows["particle"].append(jnp.sum(flux * g[:, 0], axis=1))
        rows["energy"].append(jnp.sum(flux * energy, axis=1))
        rows["free_energy"].append(
            jnp.sum(sign * kpar * x[..., 0] * jnp.abs(Ww) ** 2 / 2.0, axis=(1, 2))
        )
    return {key: jnp.stack(value) for key, value in rows.items()}


def open_stream(
    fields: Any, cache: Any, species: Any, scalars: Any, weights: Any, window: Any
) -> jnp.ndarray:
    """``-k_par v_th A dH/dz`` between walls; ``fields.H`` is ``(s, l, m, ky, kx, z)``.

    With the sheath, ``chi = Z J_l phi / T`` (the field part of ``H`` on
    ``m = 0``) and the incoming ``h = g + chi F_0`` follows from
    :func:`sheath_nodes`: electrons (``Z < 0``, ``e delta phi / T_e = -chi``)
    get ``theta_k`` and ``coef = (1 - theta) sqrt(w) - s``, the other species
    incoming ``g = 0``. ``chi`` is scaled by ``B^{-1/2}`` like ``H``.
    """

    if window is not None:
        raise NotImplementedError("boundary = 'open' runs unsharded in Hermite")
    H = fields.H
    real = jnp.real(H).dtype
    nodes_np, V_np = hermite_characteristics(int(H.shape[NODE_AXIS]))
    nodes, V = jnp.asarray(nodes_np, real), jnp.asarray(V_np, real)
    kpar, root_b = scalars.kpar_scale, jnp.sqrt(jnp.asarray(cache.bmag, real))
    W = jnp.einsum("mk,slm...->slk...", V, H / root_b, precision=_EXACT)
    positive = (jnp.asarray(kpar, real) * nodes > 0.0).reshape(-1, 1, 1, 1)
    chi = None
    if getattr(cache, "sheath_lambda", None) is not None:
        Jl = cache.Jl if cache.Jl.ndim == 5 else cache.Jl[None]
        tz = jnp.asarray(species.tz).reshape(-1, 1, 1, 1, 1)
        chi = (Jl * fields.fields.phi / tz)[:, :, None] / root_b
    reflection, offset = wall_closure(cache, species, H, chi)
    dW = root_b * upwind_dz(W, positive, cache.dz, reflection, offset)
    out = jnp.einsum("mk,k,slk...->slm...", V, nodes, dW, precision=_EXACT)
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

    lam = getattr(params, "sheath_lambda", None)
    if boundary != "open":
        if lam is not None:
            raise NotImplementedError("a sheath needs boundary = 'open'")
        return cache
    problems = []
    if lam is not None and not np.any(np.asarray(params.charge_sign) < 0.0):
        problems.append("kinetic electrons for the sheath")
    if bool(getattr(grid, "non_twist", False)) or _nonzero(geom.s_hat):
        problems.append("zero magnetic shear (no twist-and-shift chains)")
    if _nonzero(params.closure):
        problems.append("hermite_closure = 'hypercollision' (|k_z| closure)")
    if _nonzero(params.hypercollisions_kz) and _nonzero(params.nu_hyper_m):
        problems.append("hypercollisions_kz = 0 (|k_z| hypercollisions)")
    if problems:
        raise NotImplementedError("boundary = 'open' needs " + "; ".join(problems))
    return replace(
        cache,
        open_ends=True,
        sheath_lambda=lam,
        bgrad=jnp.asarray(geom.bgrad(grid.z), dtype=cache.bmag.dtype),
    )
