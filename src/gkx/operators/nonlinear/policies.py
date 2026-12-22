"""Helper policies and operators for nonlinear gyrokinetic drivers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Callable

import jax.numpy as jnp
import jax
import numpy as np

from gkx.config import LAWSON_METHODS
from gkx.core_grid import SpectralGrid, _gyrokinetic_moment_shape, real_fft_mesh
from gkx.core_ky_layout import HALF, source_ky_layout, source_ny_full
from gkx.solvers.linear.implicit import _build_implicit_operator
from gkx.operators.linear.cache_arrays import (
    SpectralDamping,
    combine_spectral_damping,
    hypercollision_damping,
)
from gkx.operators.linear.cache_model import (
    LinearCache,
    compact_cache,
    kept_block_chains,
)
from gkx.operators.linear.params import (
    PR3_PRECOND_NAMES,
    LinearParams,
    _resolve_implicit_preconditioner,
    term_config_to_linear_terms,
)
from gkx.operators.nonlinear.collisions import (
    NonlinearCollisionSplitPolicy,
    build_nonlinear_collision_split_policy,
)
from gkx.operators.nonlinear.projection import (
    ShearingCoordinateUpdate,
    _make_nonlinear_state_projector,
    advance_shearing_coordinates,
)
from gkx.terms.config import FieldState, TermConfig
from gkx.operators.nonlinear.brackets import _broadcast_grid, _ifft2_xy

__all__ = [
    "IMEXLinearOperator",
    "NonlinearCollisionSplitPolicy",
    "NonlinearDiagnosticSetup",
    "NonlinearTimeStepPolicy",
    "ShearingCoordinateUpdate",
    "advance_shearing_coordinates",
    "build_nonlinear_collision_split_policy",
    "build_nonlinear_diagnostic_setup",
    "build_nonlinear_imex_operator",
    "build_nonlinear_time_step_policy",
]


@dataclass(frozen=True)
class IMEXLinearOperator:
    """Reusable matrix-free linear operator for nonlinear IMEX solves."""

    state_dtype: jnp.dtype
    shape: tuple[int, ...]
    dt_val: jnp.ndarray
    precond_op: Callable[[jnp.ndarray], jnp.ndarray] | None
    matvec: Callable[[jnp.ndarray], jnp.ndarray]
    squeeze_species: bool


@dataclass(frozen=True)
class NonlinearDiagnosticSetup:
    """Shared cache, weights, masks, and projection policy for diagnostics."""

    geom: Any
    cache: LinearCache
    vol_fac: jnp.ndarray
    flux_fac: jnp.ndarray
    mask: jnp.ndarray
    z_idx: int
    use_dealias: bool
    project_state: Callable[[jnp.ndarray], jnp.ndarray]


@dataclass(frozen=True)
class NonlinearTimeStepPolicy:
    """Initial step, progress horizon, and adaptive update callable."""

    dt_init: jnp.ndarray
    progress_total: jnp.ndarray
    update_dt: Callable[[FieldState, jnp.ndarray], jnp.ndarray]
    # Run-constant CFL scales in CFL_SCALE_LABELS order, or None for fixed dt.
    # ``update_dt`` throws away everything but the resulting step, so these are
    # the only handle a post-hoc reader has on which term set that step.
    cfl_scales: jnp.ndarray | None = None


@dataclass(frozen=True)
class _TimeStepLimits:
    dt_init: jnp.ndarray
    progress_total: jnp.ndarray
    dt_min: jnp.ndarray
    dt_max: jnp.ndarray
    cfl: jnp.ndarray
    cfl_fac: jnp.ndarray


@dataclass(frozen=True)
class _NonlinearCFLBounds:
    kx_max: jnp.ndarray
    ky_max: jnp.ndarray
    vpar_max: jnp.ndarray
    muB_max: jnp.ndarray
    kxfac: jnp.ndarray
    linear_omega: jnp.ndarray


def build_nonlinear_diagnostic_setup(
    G0: jnp.ndarray,
    grid: SpectralGrid,
    geom: Any,
    params: LinearParams,
    *,
    cache: LinearCache | None,
    use_dealias_mask: bool,
    z_index: int | None,
    compressed_real_fft: bool,
    fixed_mode_ky_index: int | None,
    fixed_mode_kx_index: int | None,
    ensure_geometry_fn: Callable[..., Any],
    build_cache_fn: Callable[..., LinearCache],
    quadrature_weights_fn: Callable[..., tuple[jnp.ndarray, jnp.ndarray]],
    omega_mask_fn: Callable[..., jnp.ndarray],
    midplane_index_fn: Callable[[int], int],
) -> NonlinearDiagnosticSetup:
    """Build the shared diagnostic setup used by explicit and IMEX scans."""

    geom_eff = ensure_geometry_fn(geom, grid.z)
    if cache is None:
        nl, nm = _gyrokinetic_moment_shape(G0)
        cache = build_cache_fn(grid, geom_eff, params, nl, nm)

    vol_fac, flux_fac = quadrature_weights_fn(geom_eff, grid)
    mask = omega_mask_fn(grid, cache, compressed_real_fft=compressed_real_fft)
    z_idx = midplane_index_fn(grid.z.size) if z_index is None else int(z_index)
    project_state = _make_nonlinear_state_projector(
        G0,
        ky_vals=np.asarray(grid.ky),
        nx=int(grid.kx.size),
        compressed_real_fft=compressed_real_fft,
        fixed_mode_ky_index=fixed_mode_ky_index,
        fixed_mode_kx_index=fixed_mode_kx_index,
    )
    return NonlinearDiagnosticSetup(
        geom=geom_eff,
        cache=cache,
        vol_fac=vol_fac,
        flux_fac=flux_fac,
        mask=mask,
        z_idx=z_idx,
        use_dealias=bool(use_dealias_mask),
        project_state=project_state,
    )


def _build_time_step_limits(
    *,
    method: str,
    dt: float,
    steps: int,
    fixed_dt: bool,
    dt_min: float,
    dt_max: float | None,
    cfl: float,
    cfl_fac: float | None,
    real_dtype: Any,
    resolve_cfl_fac_fn: Callable[[str, float | None, int], float],
    moments: int,
) -> _TimeStepLimits:
    dt_init = jnp.asarray(dt, dtype=real_dtype)
    progress_total = (
        jnp.asarray(float(steps) * float(dt), dtype=real_dtype)
        if fixed_dt
        else jnp.asarray(jnp.nan, dtype=real_dtype)
    )
    return _TimeStepLimits(
        dt_init=dt_init,
        progress_total=progress_total,
        dt_min=jnp.asarray(dt_min, dtype=real_dtype),
        # Unset: the controlled rk4-pi steppers are bounded by 2x CFL and their
        # error estimate, so the deck dt is only their first step.
        dt_max=jnp.asarray(
            (jnp.inf if method.endswith("rk4-pi") else dt)
            if dt_max is None
            else dt_max,
            dtype=real_dtype,
        ),
        cfl=jnp.asarray(cfl, dtype=real_dtype),
        cfl_fac=jnp.asarray(
            resolve_cfl_fac_fn(method, cfl_fac, moments), dtype=real_dtype
        ),
    )


# Krylov dimension of the streaming-frequency measurement: 30 Arnoldi steps
# reproduce ARPACK's largest |lambda| to 1e-4 on the kinetic-electron Cyclone
# box (702.15 against 702.15; 20 steps give 701.2, 10 give 666).
_STREAMING_ARNOLDI_STEPS = 30
# Hypercollision rate, in units of the streaming frequency, above which the two are
# measured together: below it RK4 at cfl cfl_fac = 2.43 holds both unmeasured.
_STIFF_DAMPING = 0.4
# Above 0.4, no measurement while streaming and damping without fields stay below
# this: most decks are there, and the estimate costs a compile and 31 states.
_FIELD_ROOM = 0.8


# TermConfig float leaves are traced here: no Python branches on them.
@partial(jax.jit, static_argnames="shape")
def _streaming_operator(G, *, keep, cache, params, terms, shape):
    from gkx.terms.assembly import assemble_rhs_cached

    return keep * assemble_rhs_cached(keep * G, cache, params, terms=terms)[0].reshape(
        shape
    )


@jax.jit
def _inner(v: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """``<v, w>`` summed over the unflattened arrays: ``vdot`` ravels, which reshards
    a mesh state (two to three times slower than serial on two A100s)."""

    return jnp.sum(jnp.conj(v) * w)


def _require_basis_memory(shape: tuple, dtype: Any, sharding: Any, k: int) -> None:
    """Refuse the estimate on every process of a mesh alike when a device cannot
    hold its share of the basis.

    About ``k + 10`` state blocks per device at the peak (the basis, the operator
    and its temporaries; measured on A100). An out-of-memory error on one process
    inside the sharded iteration would leave the others waiting in its
    collectives, so the decision is agreed before the first one.
    """

    from jax.experimental.multihost_utils import process_allgather

    need = (
        (k + 10) * int(np.prod(sharding.shard_shape(shape))) * np.dtype(dtype).itemsize
    )
    stats = [device.memory_stats() or {} for device in sharding.addressable_devices]
    fits = all(s["bytes_limit"] - s.get("bytes_in_use", 0) >= need for s in stats if "bytes_limit" in s)  # fmt: skip
    if jax.process_count() > 1:
        fits = bool(process_allgather(np.asarray(fits)).all())
    if not fits:
        raise MemoryError(
            f"the streaming-frequency estimate needs about {need / 1e9:.1f} GB per "
            f"device for its {k + 1}-vector Krylov basis"
        )


def _krylov_basis_module(nbytes: int) -> Any:
    """Return ``jnp`` when ``nbytes`` (the Krylov basis plus the operator's working
    states) fits in the free memory of this process's first device, else ``np`` (the
    basis then lives in host memory and the device holds one state at a time).

    On an A100 the device basis is ten times faster at Nm = 64 (9 s against 105 s);
    on a CPU backend, which reports no memory statistics, the host arrays are the
    faster.
    """

    stats = jax.local_devices()[0].memory_stats() or {}
    free = stats.get("bytes_limit", 0) - stats.get("bytes_in_use", 0)
    return jnp if nbytes <= free else np


@jax.jit  # one compile: op by op this costs a few tenths of a second per start
def _hypercollision_parts(cache: LinearCache, params: LinearParams, weight: Any) -> Any:
    """The hypercollision damping as the RHS applies it (:class:`SpectralDamping`)."""
    dtype = cache.kz.dtype
    local = weight * hypercollision_damping(cache, params, dtype)
    return combine_spectral_damping(local, cache, params, weight, dtype)


def _fieldless_radius(params: LinearParams, cache: LinearCache, weight: Any) -> float:
    """Largest |eigenvalue| of streaming plus hypercollisions without the field solve:
    one Hermite matrix per species, Laguerre index and |k_z|, whatever kx and ky."""
    top, a = 0.0, 0
    for c in cache.groups or (cache,):
        ns, nl, nm = *c.Jl.shape[:2], c.m.size
        q = params.species_slice(a, a + ns) if cache.groups else params
        a += ns
        kzs = (c.kz, *(c.linked_kz or ()))
        kz = np.unique(np.abs(np.concatenate([np.ravel(k) for k in kzs])))
        d = _hypercollision_parts(c, q, weight)
        local, coef = (
            np.broadcast_to(x, (ns, nl, nm, 1, 1, 1))[..., 0, 0, 0]
            for x in (d.local, d.rate)
        )
        rate = np.abs(np.asarray(q.vth, float) * np.asarray(q.kpar_scale, float))
        ladder = np.diag(np.sqrt(np.arange(1.0, nm)), 1)
        ik = 1j * np.multiply.outer(np.broadcast_to(rate, ns), kz)[:, None, :, None]
        damp = local[:, :, None] + coef[:, :, None] * kz[:, None]
        ops = ik[..., None] * (ladder + ladder.T) - damp[..., None] * np.eye(nm)
        top = max(top, float(np.abs(np.linalg.eigvals(ops)).max()))
    return top


def measured_streaming_frequency(
    params: LinearParams,
    cache: LinearCache,
    *,
    nl: int,
    nm: int,
    hypercollisions: float = 0.0,
    absorber_vs: float | None = None,
    absorber_only: bool = False,
    mesh_operator: Callable[..., Any] | None = None,
) -> float:
    """Largest |eigenvalue| of parallel streaming plus the field solve.

    The analytic estimate ``v_t k_z,max max(2 sqrt(Nm), omega_H guard)``
    misses the electromagnetic electron mode of a linked kinetic-electron box:
    on the Cyclone tutorial deck (beta 1e-4, 16^3, Nl 2, Nm 4) the operator has
    |lambda| = 702 against the estimate's 500 (1.38x; 1.76x at beta 1e-5, 1.56x
    with Ny 32), an almost pure electron m = 1 oscillation, so the controller's
    step at cfl 0.9 sits at |lambda| dt = 2.15 > sqrt(3), outside RK3's
    imaginary-axis interval. Measured here by Arnoldi on the operator the run
    applies, restricted to ky >= 0 (the two-sided layout rebuilds ky < 0 from
    them). ``hypercollisions=1`` keeps the hypercollision damping, which for
    kinetic electrons (kz-dependent, ~ v_te k_z) is as large as the streaming
    rate and bounds an explicit linear step too. ``absorber_vs`` (an analytic
    streaming bound) adds the end absorber: it damps ``g``, so its eigenvalues
    are ``-nu_end d(z)`` with no field gain, and it is skipped when twice its
    peak rate stays below that bound: a layer slower than streaming lowers the
    radius (0.995 to 0.952 of it at rate / radius 0.25 to 0.9 on a 4x4x8
    kinetic-electron box, dense spectrum).
    A hypercollision rate above ``_STIFF_DAMPING`` times ``absorber_vs`` is
    measured too, unless the operator without fields stays below ``_FIELD_ROOM``
    times it: a mode that streams and is damped can exceed both. Otherwise only
    for decks with a light kinetic species (v_t ratio > 4), and not even then
    with ``absorber_only``; returns 0 otherwise or when the cache is traced.
    ``mesh_operator`` (``gkx.parallel.integrators.mesh_streaming_operator``) applies
    the operator on the run's device mesh, so each device keeps only its shards of
    the Krylov basis (31 state-sized vectors).
    """

    vth = np.abs(np.atleast_1d(np.asarray(params.vth, dtype=float)))
    if nm < 2 or any(
        isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(cache)
    ):
        return 0.0
    light = vth.size > 1 and float(vth.max()) > 4.0 * float(vth.min())
    absorber = False
    if absorber_vs is not None:
        z_extent = cache.dz * cache.damp_profile.shape[-1]
        rate = float(np.max(np.asarray(cache.damp_profile))) * float(
            params.end_damping_rate(z_extent, cache.damp_profile.dtype)
        )
        absorber = rate > 0.0 and 2.0 * rate >= absorber_vs
    needed = absorber or (light and not absorber_only)
    damp = 0.0
    if absorber_vs is not None:
        damp = max_hypercollision_rate(params, cache, hypercollisions)
    if not needed and not (
        damp
        and damp > _STIFF_DAMPING * absorber_vs
        and (
            getattr(cache, "open_ends", False)  # no Fourier |k_z| to shortcut with
            or _fieldless_radius(params, cache, hypercollisions)
            > _FIELD_ROOM * absorber_vs
        )
    ):
        return 0.0
    if (
        cache.use_twist_shift and cache.ntft_m0 is None and cache.ky.size < (cache.ny_full or 0)
        and all(c.linked_indices and kept_block_chains(c)[2] for c in (cache, *(cache.groups or ())))
    ):  # fmt: skip
        # The operator vanishes off the linked chains: where they cover exactly
        # the kept 2/3 block of a half-ky grid, the same nonzero spectrum lives
        # in about 0.45 of the state.
        cache = compact_cache(cache)
    terms = TermConfig(
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=0.0,
        hypercollisions=hypercollisions,
        end_damping=float(absorber),
    )
    ky = np.asarray(cache.ky)
    keep = jnp.asarray((ky >= 0.0)[:, None, None], dtype=jnp.result_type(float))
    shape = (
        vth.size,
        nl,
        nm,
        ky.size,
        int(np.asarray(cache.kx).size),
        int(np.asarray(cache.kz).size),
    )
    dtype = jnp.result_type(1j * jnp.zeros((), jnp.result_type(float)))

    op = partial(
        _streaming_operator,
        keep=keep,
        cache=cache,
        params=params,
        terms=terms,
        shape=shape,
    )

    def start():
        return jax.random.normal(jax.random.PRNGKey(0), shape).astype(dtype) * keep

    sharding = None
    if mesh_operator is not None:
        op, sharding = mesh_operator(keep, cache, params, terms, shape, dtype)
        start = jax.jit(start, out_shardings=sharding)
    k = _STREAMING_ARNOLDI_STEPS
    v = start()
    # Arnoldi (Saad, Numerical Methods for Large Eigenvalue Problems, 2nd ed.,
    # 2011, Sec. 6.2) by classical Gram-Schmidt, repeated when the norm falls
    # below 1/sqrt(2) of its value (Daniel, Gragg, Kaufman & Stewart, Math.
    # Comp. 30, 772, 1976), as ARPACK does.
    if sharding is None:
        xp = _krylov_basis_module((k + 9) * v.nbytes)  # basis + 8 working states
    else:  # a mesh keeps its shards on the devices, if every process can
        xp = jnp
        try:
            _require_basis_memory(shape, dtype, sharding, k)
        except MemoryError:
            if needed:
                raise
            # Wanted for the damping only: bound a mode with both without a basis.
            return float(np.hypot(absorber_vs, damp))
    inner = np.vdot if xp is np else _inner
    basis = [xp.asarray(v / jnp.linalg.norm(v))]
    hess = np.zeros((k + 1, k), dtype=complex)
    for j in range(k):
        w = xp.asarray(op(jnp.asarray(basis[j])))
        norm = float(xp.linalg.norm(w))
        for _ in range(2):
            # One host read per pass: on a multi-process mesh each read is a barrier.
            c = np.asarray(jax.device_get([inner(b, w) for b in basis]))
            hess[: j + 1, j] += c
            w = w - sum(complex(ci) * b for ci, b in zip(c, basis))
            norm, before = float(xp.linalg.norm(w)), norm
            if norm > before / np.sqrt(2.0):
                break
        hess[j + 1, j] = norm
        if norm <= 1e-12 * max(float(np.abs(hess[: j + 1, j]).max()), 1e-300):
            k = j + 1
            break
        basis.append(w / norm)
    return float(np.max(np.abs(np.linalg.eigvals(hess[:k, :k]))))


def max_hypercollision_rate(
    params: LinearParams, cache: LinearCache, weight: Any = 1.0
) -> float:
    """Largest hypercollision damping rate of the moments, ``|k_z|`` part included.

    A real negative eigenvalue of this size limits an explicit step like a
    frequency. ``weight`` is ``TermConfig.hypercollisions``; returns 0 when it
    is zero, and when it, the parameters or the cache are traced.
    """

    if any(
        isinstance(x, jax.core.Tracer)
        for x in jax.tree_util.tree_leaves((cache, params, weight))
    ) or not np.any(weight):
        return 0.0
    if cache.groups:  # each group is damped at its own moment counts, as in the RHS
        rates, a = [], 0
        for c in cache.groups:
            b = a + c.Jl.shape[0]
            rates.append(max_hypercollision_rate(params.species_slice(a, b), c, weight))
            a = b
        return max(rates)
    damping = _hypercollision_parts(cache, params, weight)
    if not isinstance(damping, SpectralDamping):
        return float(jnp.max(jnp.abs(damping)))
    kz = max(float(jnp.max(jnp.abs(k))) for k in (damping.kz, *damping.linked_kz))
    rate = max(float(jnp.max(jnp.abs(r))) for r in (damping.rate, damping.top))
    return float(jnp.max(jnp.abs(damping.local))) + kz * rate


def _build_nonlinear_cfl_bounds(
    grid: SpectralGrid,
    geom: Any,
    params: LinearParams,
    cache: LinearCache,
    *,
    real_dtype: Any,
    linear_frequency_bound_fn: Callable[..., Any],
    laguerre_velocity_max_fn: Callable[..., float],
    drift_exact: bool = False,
    mesh_operator: Callable[..., Any] | None = None,
    hypercollisions: Any = 0.0,
) -> _NonlinearCFLBounds:
    nl, nm = int(cache.l.shape[0]), int(cache.m.shape[1])
    linear_omega = np.array(
        linear_frequency_bound_fn(
            grid, geom, params, nl, nm, include_diamagnetic_drive=False
        ),
        dtype=float,
    )
    # The end absorber adds -nu_end d(z) to the streaming spectrum: measure the sum.
    # Hypercollisions enter as in the linear path; their largest rate is a floor.
    if any(
        isinstance(x, jax.core.Tracer)
        for x in jax.tree_util.tree_leaves((params, hypercollisions))
    ):
        hypercollisions = 0.0  # traced: no estimate, as for a traced cache
    linear_omega[2] = max(
        linear_omega[2],
        measured_streaming_frequency(
            params,
            cache,
            nl=nl,
            nm=nm,
            hypercollisions=hypercollisions,
            absorber_vs=linear_omega[2],
            mesh_operator=mesh_operator,
        ),
        max_hypercollision_rate(params, cache, hypercollisions),
    )
    if drift_exact:  # the drift is advanced exactly: no explicit limit
        linear_omega[:2] = 0.0
    return _NonlinearCFLBounds(
        **_bracket_bounds(grid, params, cache, real_dtype, laguerre_velocity_max_fn),
        linear_omega=jnp.asarray(linear_omega, dtype=real_dtype),
    )


def _bracket_bounds(grid, params, cache, real_dtype, laguerre_velocity_max_fn):
    nx, ny = int(grid.kx.size), source_ny_full(grid)
    kx = jnp.asarray(cache.kx, dtype=real_dtype)
    ky = jnp.asarray(cache.ky, dtype=real_dtype)
    nl, nm = int(cache.l.shape[0]), int(cache.m.shape[1])
    vtmax = jnp.max(jnp.abs(jnp.asarray(params.vth, dtype=real_dtype)))
    tzmax = jnp.max(jnp.abs(jnp.asarray(params.tz, dtype=real_dtype)))
    return dict(
        kx_max=jnp.abs(kx[(nx - 1) // 3]) if nx > 1 else jnp.zeros((), real_dtype),
        ky_max=jnp.abs(ky[(ny - 1) // 3]) if ny > 1 else jnp.zeros((), real_dtype),
        vpar_max=2.0 * jnp.sqrt(jnp.asarray(max(nm, 1), real_dtype)) * vtmax,
        muB_max=jnp.asarray(laguerre_velocity_max_fn(nl, node_max=True), real_dtype)
        * tzmax,
        kxfac=jnp.asarray(cache.kxfac, dtype=real_dtype),
    )


def bracket_cfl_rate(
    grid: SpectralGrid,
    params: LinearParams,
    cache: LinearCache,
    *,
    compressed_real_fft: bool,
    real_dtype: Any,
    laguerre_velocity_max_fn: Callable[..., float],
) -> Callable[[FieldState], jnp.ndarray]:
    """``fields -> w_x + w_y``, the bracket's CFL rate (no linear terms)."""
    kw = _bracket_bounds(grid, params, cache, real_dtype, laguerre_velocity_max_fn)

    def rate(fields: FieldState) -> jnp.ndarray:
        wx, wy = _nonlinear_cfl_frequency_components(
            fields, grid, cache, compressed_real_fft=compressed_real_fft, **kw
        )
        return wx + wy

    return rate


def _make_nonlinear_dt_update(
    grid: SpectralGrid,
    cache: LinearCache,
    *,
    fixed_dt: bool,
    compressed_real_fft: bool,
    real_dtype: Any,
    limits: _TimeStepLimits,
    bounds: _NonlinearCFLBounds,
    cfl_frequency_components_fn: Callable[..., tuple[jnp.ndarray, jnp.ndarray]],
) -> Callable[[FieldState, jnp.ndarray], jnp.ndarray]:
    def update_dt(fields_state: FieldState, dt_prev: jnp.ndarray) -> jnp.ndarray:
        if fixed_dt:
            return jnp.asarray(dt_prev, dtype=real_dtype)
        omega_nl_x, omega_nl_y = cfl_frequency_components_fn(
            fields_state,
            grid,
            cache,
            compressed_real_fft=compressed_real_fft,
            kx_max=bounds.kx_max,
            ky_max=bounds.ky_max,
            kxfac=bounds.kxfac,
            vpar_max=bounds.vpar_max,
            muB_max=bounds.muB_max,
        )
        wmax = (
            jnp.maximum(bounds.linear_omega[0], omega_nl_x)
            + jnp.maximum(bounds.linear_omega[1], omega_nl_y)
            + bounds.linear_omega[2]
        )
        dt_guess = jnp.where(wmax > 0.0, limits.cfl_fac * limits.cfl / wmax, dt_prev)
        return jnp.asarray(
            jnp.clip(dt_guess, limits.dt_min, limits.dt_max), dtype=real_dtype
        )

    return update_dt


def build_nonlinear_time_step_policy(
    grid: SpectralGrid,
    geom: Any,
    params: LinearParams,
    cache: LinearCache,
    *,
    method: str,
    dt: float,
    steps: int,
    fixed_dt: bool,
    dt_min: float,
    dt_max: float | None,
    cfl: float,
    cfl_fac: float | None,
    compressed_real_fft: bool,
    real_dtype: Any,
    resolve_cfl_fac_fn: Callable[[str, float | None, int], float],
    linear_frequency_bound_fn: Callable[..., Any],
    laguerre_velocity_max_fn: Callable[..., float],
    cfl_frequency_components_fn: Callable[..., tuple[jnp.ndarray, jnp.ndarray]],
    mesh_operator: Callable[..., Any] | None = None,
    hypercollisions: Any = 0.0,
) -> NonlinearTimeStepPolicy:
    """Build the fixed/adaptive nonlinear time-step update policy.

    ``hypercollisions`` is the term weight of the explicit stages (0 when the
    hypercollisions are split off and applied implicitly).
    """

    limits = _build_time_step_limits(
        method=method,
        dt=dt,
        steps=steps,
        fixed_dt=fixed_dt,
        dt_min=dt_min,
        dt_max=dt_max,
        cfl=cfl,
        cfl_fac=cfl_fac,
        real_dtype=real_dtype,
        resolve_cfl_fac_fn=resolve_cfl_fac_fn,
        moments=int(cache.l.shape[0]) * int(cache.m.shape[1]),
    )
    if fixed_dt:

        def fixed_update(_fields: FieldState, dt_prev: jnp.ndarray) -> jnp.ndarray:
            return jnp.asarray(dt_prev, dtype=real_dtype)

        return NonlinearTimeStepPolicy(
            dt_init=limits.dt_init,
            progress_total=limits.progress_total,
            update_dt=fixed_update,
        )
    bounds = _build_nonlinear_cfl_bounds(
        grid,
        geom,
        params,
        cache,
        real_dtype=real_dtype,
        linear_frequency_bound_fn=linear_frequency_bound_fn,
        laguerre_velocity_max_fn=laguerre_velocity_max_fn,
        drift_exact=method in LAWSON_METHODS,
        mesh_operator=mesh_operator,
        hypercollisions=hypercollisions,
    )
    update_dt = _make_nonlinear_dt_update(
        grid,
        cache,
        fixed_dt=fixed_dt,
        compressed_real_fft=compressed_real_fft,
        real_dtype=real_dtype,
        limits=limits,
        bounds=bounds,
        cfl_frequency_components_fn=cfl_frequency_components_fn,
    )

    return NonlinearTimeStepPolicy(
        dt_init=limits.dt_init,
        progress_total=limits.progress_total,
        update_dt=update_dt,
        cfl_scales=_nonlinear_cfl_scales(limits, bounds, real_dtype=real_dtype),
    )


def _nonlinear_cfl_scales(
    limits: _TimeStepLimits,
    bounds: _NonlinearCFLBounds,
    *,
    real_dtype: Any,
) -> jnp.ndarray:
    """Return the run-constant CFL scales in ``CFL_SCALE_LABELS`` order.

    ``dt_cfl_numerator`` is ``cfl_fac * cfl`` so that the adaptive rule reads
    ``dt = clip(numerator / omega_total, dt_min, dt_max)``; a reader with the
    recorded ``dt`` can therefore recover ``omega_total`` exactly wherever the
    step was not clipped.
    """

    return jnp.asarray(
        [
            bounds.linear_omega[0],
            bounds.linear_omega[1],
            bounds.linear_omega[2],
            limits.cfl_fac * limits.cfl,
            limits.dt_min,
            limits.dt_max,
        ],
        dtype=real_dtype,
    )


def _compressed_real_cfl_gradient(
    field: jnp.ndarray,
    *,
    nyc: int,
    kx_b: jnp.ndarray,
    ky_b: jnp.ndarray,
    imag: jnp.ndarray,
    ifft_scale: jnp.ndarray,
    grid: SpectralGrid,
    use_batched_fft: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return physical-space gradients for an rFFT-compressed spectral field."""

    field_nyc = field[:nyc, :, :]
    if use_batched_fft:
        grad = jnp.stack([imag * kx_b * field_nyc, imag * ky_b * field_nyc], axis=0)
        grad = (
            jnp.fft.irfft2(grad, s=(grid.kx.size, source_ny_full(grid)), axes=(-2, -3))
            * ifft_scale
        )
        return grad[0], grad[1]
    dfdx = jnp.fft.irfft2(
        imag * kx_b * field_nyc,
        s=(grid.kx.size, source_ny_full(grid)),
        axes=(-2, -3),
    )
    dfdy = jnp.fft.irfft2(
        imag * ky_b * field_nyc,
        s=(grid.kx.size, source_ny_full(grid)),
        axes=(-2, -3),
    )
    return dfdx * ifft_scale, dfdy * ifft_scale


def _full_complex_cfl_gradient(
    field: jnp.ndarray,
    *,
    kx_b: jnp.ndarray,
    ky_b: jnp.ndarray,
    imag: jnp.ndarray,
    ifft_scale: jnp.ndarray,
    use_batched_fft: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return physical-space gradients for a full complex spectral field."""

    if use_batched_fft:
        grad = (
            _ifft2_xy(jnp.stack([imag * kx_b * field, imag * ky_b * field], axis=0))
            * ifft_scale
        )
        return grad[0], grad[1]
    dfdx = _ifft2_xy(imag * kx_b * field) * ifft_scale
    dfdy = _ifft2_xy(imag * ky_b * field) * ifft_scale
    return dfdx, dfdy


def _field_gradient_for_cfl(
    field: jnp.ndarray,
    *,
    compressed_real_fft: bool,
    nyc: int,
    kx_b: jnp.ndarray,
    ky_b: jnp.ndarray,
    imag: jnp.ndarray,
    ifft_scale: jnp.ndarray,
    grid: SpectralGrid,
    use_batched_fft: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Dispatch the nonlinear CFL gradient transform for the current layout."""

    if compressed_real_fft:
        return _compressed_real_cfl_gradient(
            field,
            nyc=nyc,
            kx_b=kx_b,
            ky_b=ky_b,
            imag=imag,
            ifft_scale=ifft_scale,
            grid=grid,
            use_batched_fft=use_batched_fft,
        )
    return _full_complex_cfl_gradient(
        field,
        kx_b=kx_b,
        ky_b=ky_b,
        imag=imag,
        ifft_scale=ifft_scale,
        use_batched_fft=use_batched_fft,
    )


def _accumulate_electromagnetic_cfl_gradients(
    dphi_dx: jnp.ndarray,
    dphi_dy: jnp.ndarray,
    fields: FieldState,
    *,
    grad_fn: Callable[[jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]],
    vpar_max: float,
    muB_max: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Add optional Apar/Bpar gradient speeds to the electrostatic CFL speeds."""

    speed_x = jnp.abs(dphi_dx)
    speed_y = jnp.abs(dphi_dy)
    if fields.apar is not None:
        dap_dx, dap_dy = grad_fn(fields.apar)
        speed_x = speed_x + vpar_max * jnp.abs(dap_dx)
        speed_y = speed_y + vpar_max * jnp.abs(dap_dy)
    if fields.bpar is not None:
        dbp_dx, dbp_dy = grad_fn(fields.bpar)
        speed_x = speed_x + muB_max * jnp.abs(dbp_dx)
        speed_y = speed_y + muB_max * jnp.abs(dbp_dy)
    return speed_x, speed_y


def _cfl_frequencies_from_physical_speeds(
    speed_x: jnp.ndarray,
    speed_y: jnp.ndarray,
    *,
    real_dtype: jnp.dtype,
    kxfac: jnp.ndarray,
    kx_max: float,
    ky_max: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Reduce physical-space nonlinear speeds to x/y CFL frequencies."""

    vmax_x = jnp.max(speed_y)
    vmax_y = jnp.max(speed_x)
    scale = jnp.asarray(0.5, dtype=real_dtype)
    omega_x = jnp.abs(kxfac) * jnp.asarray(kx_max, dtype=real_dtype) * vmax_x * scale
    omega_y = jnp.abs(kxfac) * jnp.asarray(ky_max, dtype=real_dtype) * vmax_y * scale
    return jnp.asarray(omega_x, dtype=real_dtype), jnp.asarray(
        omega_y, dtype=real_dtype
    )


def _nonlinear_cfl_frequency_components(
    fields: FieldState,
    grid: SpectralGrid,
    cache: LinearCache,
    *,
    compressed_real_fft: bool,
    kx_max: float,
    ky_max: float,
    kxfac: float,
    vpar_max: float,
    muB_max: float,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Nonlinear x/y CFL frequency components from grad(phi, apar, bpar)."""

    phi = fields.phi

    ny = source_ny_full(grid)
    nyc = 1 + ny // 2

    real_dtype = jnp.real(jnp.empty((), dtype=phi.dtype)).dtype
    kxfac_val = jnp.asarray(kxfac, dtype=real_dtype)
    imag = jnp.asarray(1j, dtype=phi.dtype)

    fft_norm = float(ny * grid.kx.size)
    ifft_scale = jnp.asarray(fft_norm, dtype=real_dtype)
    use_batched_fft = jax.default_backend() != "cpu"

    if compressed_real_fft:
        kx_r, _, kx_nyc, ky_nyc = real_fft_mesh(cache.kx_grid, cache.ky_grid)
        if source_ky_layout(grid) == HALF:  # real_fft_mesh re-sliced a half axis
            ky_nyc, kx_nyc = jnp.meshgrid(cache.ky_grid[:, 0], kx_r, indexing="ij")
        nyc = int(ky_nyc.shape[0])
        kx_b = _broadcast_grid(kx_nyc, phi[:nyc, :, :].ndim)
        ky_b = _broadcast_grid(ky_nyc, phi[:nyc, :, :].ndim)
    else:
        kx_b = _broadcast_grid(cache.kx_grid, phi.ndim)
        ky_b = _broadcast_grid(cache.ky_grid, phi.ndim)

    def grad_fn(field: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return _field_gradient_for_cfl(
            field,
            compressed_real_fft=compressed_real_fft,
            nyc=nyc,
            kx_b=kx_b,
            ky_b=ky_b,
            imag=imag,
            ifft_scale=ifft_scale,
            grid=grid,
            use_batched_fft=use_batched_fft,
        )

    dphi_dx, dphi_dy = grad_fn(phi)
    speed_x, speed_y = _accumulate_electromagnetic_cfl_gradients(
        dphi_dx,
        dphi_dy,
        fields,
        grad_fn=grad_fn,
        vpar_max=vpar_max,
        muB_max=muB_max,
    )
    return _cfl_frequencies_from_physical_speeds(
        speed_x,
        speed_y,
        real_dtype=real_dtype,
        kxfac=kxfac_val,
        kx_max=kx_max,
        ky_max=ky_max,
    )


def _diagnostic_omega_mode_mask(
    grid: SpectralGrid,
    cache: LinearCache,
    *,
    compressed_real_fft: bool,
) -> jnp.ndarray:
    """Mask used to reduce mode-wise nonlinear omega/gamma diagnostics."""

    ny = int(grid.ky.size)
    nx = int(grid.kx.size)
    if compressed_real_fft and bool(np.any(np.asarray(grid.ky) < 0.0)):
        # Full-ky GKX layout stores the rFFT-unique modes in the first
        # Ny//2+1 entries, including the Nyquist row when Ny is even.
        ky_unique = jnp.arange(ny, dtype=jnp.int32)[:, None] < (ny // 2 + 1)
    else:
        ky_unique = jnp.asarray(cache.ky)[:, None] >= 0.0
    return jnp.asarray(grid.dealias_mask, dtype=bool) & jnp.broadcast_to(
        ky_unique, (ny, nx)
    )


def build_nonlinear_imex_operator(
    G0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    dt: float,
    *,
    terms: TermConfig | None = None,
    implicit_preconditioner: str | None = None,
    compressed_real_fft: bool = True,
    build_implicit_operator_fn: Callable[..., tuple[Any, ...]] | None = None,
) -> IMEXLinearOperator:
    """Build and cache the matrix-free linear operator used by nonlinear IMEX."""

    del compressed_real_fft
    term_cfg = terms or TermConfig()
    linear_terms = term_config_to_linear_terms(term_cfg)
    if _resolve_implicit_preconditioner(implicit_preconditioner) in PR3_PRECOND_NAMES:
        raise ValueError(
            "implicit_preconditioner='pr3-cm' is for linear implicit runs (one kx, "
            "no zonal rows); nonlinear IMEX takes 'diag' or 'hermite-line'"
        )
    if build_implicit_operator_fn is None:
        build_implicit_operator_fn = _build_implicit_operator
    G, shape, _size, dt_val, precond_op, matvec, squeeze_species = (
        build_implicit_operator_fn(
            G0,
            cache,
            params,
            dt,
            linear_terms,
            # Unset and "auto" are the diagonal here: on nonlinear kinetic-electron
            # IMEX steps the Hermite line took 2.5x the GMRES iterations, or stalled.
            "diag"
            if _resolve_implicit_preconditioner(implicit_preconditioner) == "auto"
            else implicit_preconditioner,
        )
    )
    return IMEXLinearOperator(
        state_dtype=G.dtype,
        shape=shape,
        dt_val=dt_val,
        precond_op=precond_op,
        matvec=matvec,
        squeeze_species=squeeze_species,
    )
