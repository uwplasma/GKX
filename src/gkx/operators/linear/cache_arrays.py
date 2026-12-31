"""Array factories and damping factors for the linear cache."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from gkx.case_paths import MaskedHypercollisionWarning
from gkx.core_ky_layout import kept_rows, nyc_from_ny
from gkx.core_velocity import J_l_all, mu_grid_lb_rate, mu_grid_nodes
from gkx.operators.linear.dissipation import (
    hermite_closure_profile,
    nyquist_sink_spared,
)
from gkx.operators.linear.params import LinearParams, _as_species_array, _is_tracer
from gkx.operators.linear.streaming import shift_axis

if TYPE_CHECKING:
    from gkx.operators.linear.cache_model import LinearCache


def _numpy_dtype_for_jax(real_dtype: jnp.dtype) -> type[np.float32] | type[np.float64]:
    return np.float64 if real_dtype == jnp.float64 else np.float32


def _build_low_rank_moment_cache_arrays(
    Nl: int,
    Nm: int,
    params: LinearParams,
    real_dtype: jnp.dtype,
) -> dict[str, jnp.ndarray]:
    """Build small moment-space cache arrays without many eager JAX dispatches."""

    if getattr(params, "_nu_ei", None) is not None and (
        params.beta != 0
        or params.fapar != 0
        or params.mu_vperp_max is not None
        or params.collision_model != "dougherty"
        or params.moments is not None
        or params.nu_hermite != 1
        or params.nu_laguerre != 2
        or Nl < 2
        or Nm < 3
    ):
        raise ValueError(
            "electron_ion requires ES Dougherty, Nl>=2, Nm>=3, uniform Laguerre"
        )
    warn_masked_kz_hypercollisions(Nm, params)
    np_dtype: Any = _numpy_dtype_for_jax(real_dtype)
    ell: Any = np.arange(Nl, dtype=np_dtype).reshape(Nl, 1, 1, 1, 1)
    m: Any = np.arange(Nm, dtype=np_dtype).reshape(1, Nm, 1, 1, 1)
    lb_lam_np = (
        float(params.nu_laguerre) * np.arange(Nl, dtype=np_dtype)[:, None]
        + float(params.nu_hermite) * np.arange(Nm, dtype=np_dtype)[None, :]
    )
    sqrt_shape = (1, 1, Nm, 1, 1, 1)
    hermite_index: Any = np.arange(Nm, dtype=np_dtype)
    sqrt_p_np = np.sqrt(hermite_index + np_dtype(1.0)).reshape(sqrt_shape)
    sqrt_m_ladder_np = np.sqrt(hermite_index).reshape(sqrt_shape)
    l_norm = np_dtype(max(Nl - 1, 1))
    m_norm = np_dtype(max(Nm - 1, 1))
    l_norm_full = np_dtype(max(Nl, 1))
    m_norm_full = np_dtype(max(Nm, 1))
    m_norm_kz = np_dtype(max(Nm - 1, 1))
    p_hyper_l = np_dtype(params.p_hyper_l)
    p_hyper_m = np_dtype(params.p_hyper_m)
    p_hyper_lm = np_dtype(params.p_hyper_lm)
    normalized_m = m / m_norm_kz
    return {
        "lb_lam": jnp.asarray(lb_lam_np, dtype=real_dtype),
        "l": jnp.asarray(ell, dtype=real_dtype),
        "m": jnp.asarray(m, dtype=real_dtype),
        "l4": jnp.asarray(
            np.arange(Nl, dtype=np_dtype).reshape(Nl, 1, 1, 1), dtype=real_dtype
        ),
        "sqrt_m": jnp.asarray(np.sqrt(m), dtype=real_dtype),
        "sqrt_m_p1": jnp.asarray(np.sqrt(m + np_dtype(1.0)), dtype=real_dtype),
        "sqrt_p": jnp.asarray(sqrt_p_np, dtype=real_dtype),
        "sqrt_m_ladder": jnp.asarray(sqrt_m_ladder_np, dtype=real_dtype),
        "hyper_ratio": jnp.asarray(
            (ell / l_norm) ** params.p_hyper + (m / m_norm) ** params.p_hyper,
            dtype=real_dtype,
        ),
        "ratio_l": jnp.asarray((ell / l_norm_full) ** p_hyper_l, dtype=real_dtype),
        "ratio_m": jnp.asarray((m / m_norm_full) ** p_hyper_m, dtype=real_dtype),
        "ratio_lm": jnp.asarray(
            ((2.0 * ell + m) / (2.0 * l_norm_full + m_norm_full)) ** p_hyper_lm,
            dtype=real_dtype,
        ),
        "mask_const": jnp.asarray((m > 2.0) | (ell > 1.0), dtype=bool),
        "mask_kz": jnp.asarray(m > 2.0, dtype=bool),
        "m_pow": jnp.asarray(normalized_m**p_hyper_m, dtype=real_dtype),
        "m_norm_kz_factor": jnp.asarray(
            (p_hyper_m + 0.5) / np.sqrt(m_norm_kz), dtype=real_dtype
        ),
    }


def warn_masked_kz_hypercollisions(Nm: int, params: LinearParams) -> None:
    """Warn when ``|k_z|`` hypercollisions are requested but ``mask_kz`` removes every moment.

    ``mask_kz`` keeps ``m > 2``, so at ``Nm <= 3`` only the ``k_y = 0`` row's
    z-Nyquist sink acts. Traced amplitudes are not checked.
    """

    values = (params.hypercollisions_kz, params.nu_hyper_m, params.closure)
    if Nm > 3 or any(_is_tracer(v) for v in values):
        return
    kz, nu, closure = (np.asarray(v) for v in values)
    if np.any(kz * nu != 0.0) and np.any(closure != 1.0):
        warnings.warn(
            f"n_hermite = {Nm}: the |k_z| hypercollisions act on Hermite moments "
            "m > 2 only, so they damp no moment below n_hermite = 4; on k_y > 0 the "
            "operator equals the one with them off (only the k_y = 0 row's z-Nyquist "
            "sink remains)",
            MaskedHypercollisionWarning,
            stacklevel=4,
        )


def _build_end_damping_profile_array(
    Nz: int,
    widthfrac: float,
    boundary: str,
    real_dtype: jnp.dtype,
) -> np.ndarray:
    """Build the one-dimensional end-damping profile as one host array.

    The result stays on the host; :func:`_pack_linear_cache` moves the finished
    cache to the device in a single pass.
    """

    np_dtype = np.float32
    width = max(1, int(np.floor(float(widthfrac) * int(Nz))))
    idx = np.arange(Nz, dtype=np_dtype)
    width_f = np_dtype(width)
    left_mask = idx <= width_f
    right_mask = idx >= (Nz - width_f)
    x_left = np.where(left_mask, idx / width_f, 0.0)
    x_right = np.where(right_mask, (Nz - idx) / width_f, 0.0)
    nu_left = np.where(left_mask, 1.0 - 2.0 * x_left * x_left / (1.0 + x_left**4), 0.0)
    nu_right = np.where(
        right_mask, 1.0 - 2.0 * x_right * x_right / (1.0 + x_right**4), 0.0
    )
    damp_profile_np = np.maximum(nu_left, nu_right).astype(np_dtype)
    if boundary in ("periodic", "exact periodic", "open"):  # no absorbing end layer
        damp_profile_np = np.zeros_like(damp_profile_np)
    return damp_profile_np.astype(real_dtype)


def _build_gyroaverage_cache_arrays(
    b: jnp.ndarray,
    Nl: int,
    real_dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Build species-major gyroaverage factors without a Python-level vmap."""

    Jl = jnp.moveaxis(J_l_all(b, l_max=Nl - 1), 0, 1).astype(real_dtype)
    JlB = Jl + shift_axis(Jl, -1, axis=1)
    return Jl, JlB.astype(real_dtype)


def with_mu_grid(cache: Any, params: LinearParams) -> Any:
    """Mark ``cache`` as nodal and add the nodal Lenard-Bernstein rate (identity otherwise)."""

    vperp_max = getattr(params, "mu_vperp_max", None)
    if vperp_max is None:
        return cache
    nodes, weights = mu_grid_nodes(cache.Jl.shape[1], float(vperp_max))
    dtype = cache.bmag.dtype
    rate = mu_grid_lb_rate(nodes, weights, np.asarray(cache.bmag, dtype=np.float64))
    hermite = float(params.nu_hermite) * np.asarray(cache.m).reshape(1, -1)
    return replace(
        cache,
        mu_grid=True,
        mu_lb=jnp.asarray(0.5 * float(params.nu_laguerre) * rate, dtype=dtype),
        lb_lam=jnp.broadcast_to(jnp.asarray(hermite, dtype=dtype), cache.lb_lam.shape),
    )


def with_species_groups(
    cache: Any,
    params: LinearParams,
    build: Callable[..., Any],
    *args: Any,
) -> Any:
    """Attach one exact-size cache per run of species keeping the same ``(nl, nm)``.

    ``build(*args, params_g, nl, nm)`` makes a group's cache. The field solve runs on the full
    state, so the gyro factors above a species' ``nl`` are zeroed in ``cache`` itself:
    its polarization and gyroaverages then carry that species' own Laguerre terms.
    Collisions between species couple the groups: ``cache`` alone keeps those blocks.
    Identity when ``params.moments`` is ``None`` or every species keeps the state's.
    """

    if params.moments is None:
        return cache
    Nl, Nm = cache.Jl.shape[1], cache.m.size
    rows = [
        (Nl if nl is None else nl, Nm if nm is None else nm, p)
        for nl, nm, p in params.moments
    ]
    if any(nl > Nl or nm > Nm for nl, nm, _ in rows):
        raise ValueError(f"a species keeps more moments than the state ({Nl}, {Nm})")
    if all(r[:2] == (Nl, Nm) for r in rows):
        return cache
    if params.mu_vperp_max is not None and any(r[0] != Nl for r in rows):
        raise ValueError("a species cannot keep fewer Laguerre nodes on the mu grid")
    runs: list[list[int]] = []
    for i, row in enumerate(rows):
        if runs and rows[runs[-1][0]] == row:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    groups = tuple(
        build(
            *args,
            params.species_slice(
                a, b, p_hyper_m=rows[a][2], collision_model="dougherty"
            ),
            *rows[a][:2],
        )
        for a, b in runs
    )
    nl = np.array([r[0] for r in rows])
    keep = np.arange(Nl)[None, :, None, None, None] < nl[:, None, None, None, None]
    return replace(cache, Jl=cache.Jl * keep, JlB=cache.JlB * keep, groups=groups)


def keep_moments(state: Any, moments: tuple | None) -> Any:
    """Zero the moments each species does not keep in a ``(Ns, Nl, Nm, ...)`` state."""

    for i, (nl, nm, _) in enumerate(moments or ()):
        state = jnp.asarray(state).at[i, nl or state.shape[1] :].set(0)
        state = state.at[i, :, nm or state.shape[2] :].set(0)
    return state


def check_mu_grid_params(params: LinearParams) -> None:
    """Refuse the terms the nodal mu grid does not implement (traced values pass)."""

    if any(_is_tracer(v) for v in (params.nu, params.nu_hyper, params.nu_hyper_l)):
        return
    refused = {
        f"nu with collision_model={params.collision_model!r}": params.collision_model
        != "dougherty"
        and np.any(np.asarray(params.nu) != 0.0),
        "nu_hyper": params.nu_hyper != 0.0,
        "nu_hyper_l": params.nu_hyper_l != 0.0,
        "nu_hyper_lm": params.nu_hyper_lm != 0.0,
        "hypercollisions_const": params.hypercollisions_const != 0.0,
    }
    if bad := [name for name, hit in refused.items() if hit]:
        raise NotImplementedError(
            f"the nodal mu grid has no collision operator "
            f"(collision_model={params.collision_model!r}) and no Laguerre-index "
            f"dissipation; set {', '.join(bad)} to zero"
        )


def hypercollision_damping(
    cache: "LinearCache",
    params: "LinearParams",
    real_dtype: jnp.dtype,
) -> jnp.ndarray:
    """Assemble benchmark-compatible hypercollision damping factors."""

    Nl = jnp.asarray(max(int(cache.l.shape[0]), 1), dtype=real_dtype)
    Nm = jnp.asarray(max(int(cache.m.shape[1]), 1), dtype=real_dtype)

    nu_hyper = jnp.asarray(params.nu_hyper, dtype=real_dtype)
    nu_hyper_l = jnp.asarray(params.nu_hyper_l, dtype=real_dtype)
    nu_hyper_lm = jnp.asarray(params.nu_hyper_lm, dtype=real_dtype)
    w_const = jnp.asarray(params.hypercollisions_const, dtype=real_dtype)

    vth = jnp.asarray(params.vth, dtype=real_dtype)
    vth_s = vth if vth.ndim == 0 else vth[:, None, None, None, None, None]

    ratio_l = cache.ratio_l.astype(real_dtype)
    ratio_m = cache.ratio_m.astype(real_dtype)
    ratio_lm = cache.ratio_lm.astype(real_dtype)
    scaled_nu_l = Nl * nu_hyper_l
    scaled_nu_m = Nm * jnp.asarray(params.const_branch_nu_hyper_m(), dtype=real_dtype)
    mask_const = cache.mask_const
    const_coeff = (
        vth_s * (scaled_nu_l * ratio_l + scaled_nu_m * ratio_m) + nu_hyper_lm * ratio_lm
    )

    hyper = nu_hyper * cache.hyper_ratio.astype(real_dtype)
    hyper = hyper + w_const * jnp.where(mask_const, const_coeff, 0.0)
    if hyper.ndim == 5:
        hyper = hyper[None, ...]
    return hyper


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SpectralDamping:
    """Real-space diagonal damping combined with Fourier ``|k_z|`` hypercollisions."""

    local: jnp.ndarray
    rate: jnp.ndarray
    top: jnp.ndarray
    kz: jnp.ndarray
    linked_kz: tuple[jnp.ndarray, ...]
    linked_indices: tuple[jnp.ndarray, ...]
    ny_full: int | None

    def tree_flatten(self):
        return (
            (
                self.local,
                self.rate,
                self.top,
                self.kz,
                self.linked_kz,
                self.linked_indices,
            ),
            {"ny_full": self.ny_full},
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, ny_full=aux_data["ny_full"])


def _is_static_zero_scalar(value: Any) -> bool:
    if _is_tracer(value):
        return False
    return bool(np.all(np.asarray(value) == 0.0))


def combine_spectral_damping(
    local_damping: jnp.ndarray,
    cache: Any,
    params: Any,
    hyper_weight: Any,
    real_dtype: jnp.dtype,
    *,
    squeeze_species: bool = False,
) -> jnp.ndarray | SpectralDamping:
    """Combine real-space diagonal damping with spectral ``|k_z|`` hypercollisions."""

    required = ("kz", "mask_kz", "m_pow", "m_norm_kz_factor", "m")
    if any(getattr(cache, attr, None) is None for attr in required):
        return local_damping
    if _is_static_zero_scalar(hyper_weight):
        return local_damping
    kz_on = getattr(params, "hypercollisions_kz", 0.0)
    nu_m = getattr(params, "nu_hyper_m", 0.0)
    closure = getattr(params, "closure", 0.0)
    if (
        _is_static_zero_scalar(kz_on) or _is_static_zero_scalar(nu_m)
    ) and _is_static_zero_scalar(closure):
        return local_damping

    w = jnp.asarray(hyper_weight, dtype=real_dtype)
    rate = (w * hypercollision_kz_coefficient(cache, params, real_dtype)).astype(
        real_dtype
    )
    top = (
        w * hypercollision_kz_coefficient(cache, params, real_dtype, nyquist=True)
    ).astype(real_dtype)
    if squeeze_species:
        if rate.ndim == 6:
            rate = rate[0]
        if top.ndim == 6:
            top = top[0]
    use_linked = bool(
        getattr(cache, "use_twist_shift", False)
        and getattr(cache, "linked_indices", ())
    )
    linked_indices = (
        tuple(jnp.asarray(idx, dtype=jnp.int32) for idx in cache.linked_indices)
        if use_linked
        else ()
    )
    linked_kz = (
        tuple(jnp.asarray(kz_l, dtype=real_dtype) for kz_l in cache.linked_kz)
        if use_linked
        else ()
    )
    local = local_damping.astype(real_dtype)
    if not use_linked and local.ndim >= 1 and local.shape[-1] > 1:
        local = jnp.mean(local, axis=-1, keepdims=True)
    return SpectralDamping(
        local=local,
        rate=rate,
        top=top,
        kz=jnp.asarray(cache.kz, dtype=real_dtype),
        linked_kz=linked_kz,
        linked_indices=linked_indices,
        ny_full=getattr(cache, "ny_full", None),
    )


def _apply_spectral_damping_fn(
    G: jnp.ndarray,
    damping: SpectralDamping,
    fn: Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray],
) -> jnp.ndarray:
    """Evaluate a diagonal spectral function ``fn(G_hat, lam)`` in ``k_z`` space."""

    real_dtype = jnp.real(jnp.empty((), dtype=G.dtype)).dtype
    ny, nx, nz = int(G.shape[-3]), int(G.shape[-2]), int(G.shape[-1])
    ny_full = damping.ny_full
    use_nyq = (
        ny_full is not None
        and nz % 2 == 0
        and ny in (int(ny_full), nyc_from_ny(ny_full), kept_rows(ny_full))
    )
    if not damping.linked_indices:
        abs_kz = jnp.abs(damping.kz).astype(real_dtype)
        if use_nyq:
            at_nyq = (jnp.arange(ny) == 0)[:, None, None] & (jnp.arange(nz) == nz // 2)[
                None, None, :
            ]
            kz_lam = jnp.where(at_nyq, damping.top, damping.rate) * abs_kz
        else:
            kz_lam = damping.rate * abs_kz
        total_lam = damping.local + kz_lam
        g_hat = jnp.fft.fft(G, axis=-1)
        return jnp.fft.ifft(fn(g_hat, total_lam), axis=-1).astype(G.dtype)

    lead = G.shape[:-3]

    def flat(arr: jnp.ndarray) -> jnp.ndarray:
        return jnp.swapaxes(arr, -3, -2).reshape(
            *arr.shape[:-3], nx * ny, arr.shape[-1]
        )

    g_flat = flat(G)
    local_flat = flat(jnp.broadcast_to(damping.local, G.shape))
    rate_c = damping.rate[..., 0, :, :]
    top_c = damping.top[..., 0, :, :]
    out_flat = jnp.zeros_like(g_flat)
    for idx_map, kz_link in zip(damping.linked_indices, damping.linked_kz):
        n_chains, n_links = idx_map.shape
        idx = idx_map.reshape(-1)
        g_chain = jnp.take(g_flat, idx, axis=-2).reshape(*lead, n_chains, n_links * nz)
        l_chain = jnp.mean(
            jnp.take(local_flat, idx, axis=-2).reshape(*lead, n_chains, n_links * nz),
            axis=-1,
            keepdims=True,
        )
        abs_kz_link = jnp.abs(kz_link).astype(real_dtype)
        if use_nyq and n_links == 1:
            is_ky0 = (idx_map[:, 0] % ny) == 0
            at_nyq = is_ky0[:, None] & (jnp.arange(nz) == nz // 2)[None, :]
            kz_lam = jnp.where(at_nyq, top_c, rate_c) * abs_kz_link
        else:
            kz_lam = rate_c * abs_kz_link
        y_chain = jnp.fft.ifft(
            fn(jnp.fft.fft(g_chain, axis=-1), l_chain + kz_lam), axis=-1
        ).astype(G.dtype)
        out_flat = out_flat.at[..., idx, :].add(
            y_chain.reshape(*lead, n_chains * n_links, nz)
        )
    covered = jnp.concatenate([i.reshape(-1) for i in damping.linked_indices])
    uncovered = jnp.ones(nx * ny, dtype=bool).at[covered].set(False)
    out_flat = out_flat + jnp.where(uncovered[:, None], fn(g_flat, local_flat), 0.0)
    return jnp.swapaxes(out_flat.reshape(*lead, nx, ny, nz), -3, -2).astype(G.dtype)


def apply_damping_operator(
    G: jnp.ndarray, damping: jnp.ndarray | SpectralDamping
) -> jnp.ndarray:
    """Apply real-space or spectral ``|k_z|`` damping ``D G``."""

    if isinstance(damping, SpectralDamping):
        return _apply_spectral_damping_fn(G, damping, lambda g_hat, lam: lam * g_hat)
    return (damping * G).astype(G.dtype)


def solve_damping_operator(
    G: jnp.ndarray, damping: jnp.ndarray | SpectralDamping, alpha: jnp.ndarray
) -> jnp.ndarray:
    """Apply ``(I + alpha * D)^{-1} G`` for real-space or spectral damping."""

    if isinstance(damping, SpectralDamping):
        return _apply_spectral_damping_fn(
            G, damping, lambda g_hat, lam: g_hat / (1.0 + alpha * lam)
        )
    return (G / (1.0 + alpha * damping)).astype(G.dtype)


def exp_damping_operator(
    G: jnp.ndarray, damping: jnp.ndarray | SpectralDamping, alpha: jnp.ndarray
) -> jnp.ndarray:
    """Apply ``exp(-alpha * D) G`` for real-space or spectral damping."""

    if isinstance(damping, SpectralDamping):
        return _apply_spectral_damping_fn(
            G, damping, lambda g_hat, lam: g_hat * jnp.exp(-alpha * lam)
        )
    return (G * jnp.exp(-alpha * damping)).astype(G.dtype)


def hypercollision_kz_coefficient(
    cache: "LinearCache",
    params: "LinearParams",
    real_dtype: jnp.dtype,
    nyquist: bool = False,
) -> jnp.ndarray:
    """Coefficient of the Fourier multiplier ``abs(kz)``, not a spatial diagonal.

    ``nyquist`` gives the rate of the real rows' z-Nyquist wave: the top moment's
    on every moment but the rows :func:`nyquist_sink_spared` leaves alone
    (``_hypercollision_kz_source``).
    """
    vth = jnp.asarray(params.vth, dtype=real_dtype)
    vth_s = vth if vth.ndim == 0 else vth[:, None, None, None, None, None]
    nu_hyp_m = (
        jnp.asarray(params.nu_hyper_m, dtype=real_dtype)
        * cache.m_norm_kz_factor.astype(real_dtype)
        * 2.3
        * vth_s
        * jnp.abs(jnp.asarray(params.kpar_scale, dtype=real_dtype))
    )
    weight = jnp.asarray(params.hypercollisions_kz, dtype=real_dtype)
    rate = weight * jnp.where(
        cache.mask_kz, nu_hyp_m * cache.m_pow.astype(real_dtype), 0.0
    )
    if nyquist:  # the spared rows keep their own rate
        spared = nyquist_sink_spared(None, int(cache.m.shape[1]))
        rate = jnp.where(spared[:, None, None, None], rate, weight * nu_hyp_m)
    if vth.ndim == 0:
        return rate
    closure = jnp.asarray(params.closure, dtype=real_dtype)
    closure = jnp.broadcast_to(closure, vth.shape)[:, None, None, None, None, None]
    sink = hermite_closure_profile(int(cache.m.shape[1])) * vth_s
    sink = sink * jnp.abs(jnp.asarray(params.kpar_scale, dtype=real_dtype))
    return (1.0 - closure) * rate + closure * sink


def collision_damping(
    cache: "LinearCache",
    params: "LinearParams",
    real_dtype: jnp.dtype,
    *,
    squeeze_species: bool = False,
) -> jnp.ndarray:
    """Assemble collision damping from cached low-rank factors.

    Runtime caches store ``lb_lam`` as the Hermite-Laguerre Lenard-Bernstein
    diagonal only, with shape ``(Nl, Nm)``. Direct unit tests may also provide
    a pre-expanded array to exercise the damping assembly policy.
    """

    lb_lam = cache.lb_lam.astype(real_dtype)
    pairs = getattr(cache, "landau_pairs", None)
    if pairs is not None:
        ns, nl, nm = int(cache.b.shape[0]), int(lb_lam.shape[0]), int(lb_lam.shape[1])
        diagonal = -pairs.diagonal(
            nu=_as_species_array(params.nu, ns, "nu"),
            density=_as_species_array(params.density, ns, "density"),
            charge=_as_species_array(params.charge_sign, ns, "charge_sign"),
        ).astype(real_dtype)
        damping = diagonal.reshape(ns, nm, nl).swapaxes(1, 2)[..., None, None, None]
        return damping[0] if squeeze_species else damping
    if lb_lam.ndim == 2:
        b = jnp.asarray(cache.b, dtype=real_dtype)
        ns = int(b.shape[0])
        nu = _as_species_array(params.nu, ns, "nu").astype(real_dtype)
        if (nu_ei := getattr(params, "_nu_ei", None)) is not None:
            nu = nu + _as_species_array(nu_ei, ns, "nu_ei").astype(real_dtype)
        nu_s = nu[:, None, None, None, None, None]
        damping = nu_s * lb_lam[None, :, :, None, None, None]
        damping = damping + nu_s * b[:, None, None, ...]
        if squeeze_species:
            damping = damping[0]
        return damping.astype(real_dtype)

    if lb_lam.ndim == 6:
        ns = int(lb_lam.shape[0])
        nu = _as_species_array(params.nu, ns, "nu").astype(real_dtype)
        damping = nu[:, None, None, None, None, None] * lb_lam
        if squeeze_species:
            damping = damping[0]
        return damping.astype(real_dtype)

    return (jnp.asarray(params.nu, dtype=real_dtype) * lb_lam).astype(real_dtype)
