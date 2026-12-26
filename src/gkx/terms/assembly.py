"""Term-wise cached RHS assembly for gyrokinetic evolution."""

from __future__ import annotations

from dataclasses import dataclass, fields as dataclass_fields, replace
import functools
from typing import Any, Callable, Tuple

import jax
import jax.numpy as jnp

from gkx.operators.collision import CollisionOperator
from gkx.operators.linear.cache_model import HermiteWindow, LinearCache
from gkx.operators.linear.moments import build_H
from gkx.operators.linear.params import LinearParams, _as_species_array, _check_positive
from gkx.terms.config import FieldState, TermConfig
from gkx.terms.fields import _solve_fields_impl, solve_fields
from gkx.operators.linear.cache_arrays import keep_moments
from gkx.operators.linear.collisions import apply_linearized_landau
from gkx.operators.linear.dissipation import (
    _constant_hypercollision_contribution,
    _hypercollision_kz_source,
    _hypercollision_operator_is_static_zero,
    _is_static_zero,
    custom_collision_contribution,
    _collision_contribution_or_zero,
    end_damping_contribution,
    hypercollisions_contribution,
    hyperdiffusion_contribution,
    terms_without_builtin_collisions,
)
from gkx.operators.linear.streaming import _linked_fft_apply
from gkx.operators.linear.open_boundary import open_stream
from gkx.terms.linear_terms import (
    diamagnetic_contribution,
    drift_contributions,
    linked_streaming_contribution,
    linked_streaming_operand,
    mu_energy,
)

RhsCallable = Callable[..., tuple[jnp.ndarray, FieldState]]


@dataclass(frozen=True)
class _RHSState:
    G: jnp.ndarray
    out_dtype: Any
    real_dtype: Any
    imag: jnp.ndarray
    squeeze_species: bool


@dataclass(frozen=True)
class _SpeciesArrays:
    charge: jnp.ndarray
    density: jnp.ndarray
    mass: jnp.ndarray
    temp: jnp.ndarray
    tz: jnp.ndarray
    vth: jnp.ndarray
    tprim: jnp.ndarray
    fprim: jnp.ndarray
    nu: jnp.ndarray
    nu_ei: jnp.ndarray | None
    closure: jnp.ndarray


@dataclass(frozen=True)
class _ScalarParams:
    omega_d_scale: jnp.ndarray
    omega_star_scale: jnp.ndarray
    kpar_scale: jnp.ndarray
    nu_hyper: jnp.ndarray
    nu_hyper_l: jnp.ndarray
    nu_hyper_m: jnp.ndarray
    nu_hyper_m_const: jnp.ndarray
    nu_hyper_lm: jnp.ndarray
    hypercollisions_const: jnp.ndarray
    hypercollisions_kz: jnp.ndarray
    damp_amp: jnp.ndarray
    D_hyper: jnp.ndarray
    p_hyper_kperp: jnp.ndarray


@dataclass(frozen=True)
class _TermWeights:
    streaming: jnp.ndarray
    mirror: jnp.ndarray
    curvature: jnp.ndarray
    gradb: jnp.ndarray
    diamagnetic: jnp.ndarray
    collisions: jnp.ndarray
    hypercollisions: jnp.ndarray
    hyperdiffusion: jnp.ndarray
    end_damping: jnp.ndarray
    bpar: jnp.ndarray
    fapar: jnp.ndarray


@dataclass(frozen=True)
class _RHSFields:
    fields: FieldState
    H: jnp.ndarray
    h_apar: jnp.ndarray | None
    h_bpar: jnp.ndarray | None


_TERM_SUM_ORDER = (
    "mirror",
    "curvature",
    "gradb",
    "diamagnetic",
    "collisions",
    "hypercollisions",
    "hyperdiffusion",
    "end_damping",
)


def _apply_external_phi_source(
    fields: FieldState,
    *,
    external_phi: jnp.ndarray | float | None,
) -> FieldState:
    """Apply a external electrostatic source after the field solve."""

    if external_phi is None:
        return fields
    phi_shift = jnp.asarray(external_phi, dtype=fields.phi.dtype)
    if phi_shift.ndim > fields.phi.ndim:
        raise ValueError("external_phi must be broadcastable to the solved phi field")
    return FieldState(phi=fields.phi + phi_shift, apar=fields.apar, bpar=fields.bpar)


def _rhs_field_views(
    fields: FieldState,
    terms: TermConfig,
    *,
    force_electrostatic_fields: bool = False,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray | None, jnp.ndarray | None]:
    """Return zero-filled RHS fields and optional Hamiltonian fields.

    Streaming and diamagnetic terms expect array-valued electromagnetic fields.
    ``build_H`` already has an electrostatic path when these fields are ``None``;
    keeping disabled fields as ``None`` there avoids compiling zero-valued
    electromagnetic Hamiltonian branches in electrostatic nonlinear runs.
    """

    apar = fields.apar if fields.apar is not None else jnp.zeros_like(fields.phi)
    bpar = fields.bpar if fields.bpar is not None else jnp.zeros_like(fields.phi)
    h_apar = (
        None
        if force_electrostatic_fields
        or fields.apar is None
        or _is_static_zero(terms.apar)
        else fields.apar
    )
    h_bpar = (
        None
        if force_electrostatic_fields
        or fields.bpar is None
        or _is_static_zero(terms.bpar)
        else fields.bpar
    )
    return apar, bpar, h_apar, h_bpar


def _normalized_rhs_state(G: jnp.ndarray, cache: LinearCache) -> _RHSState:
    """Normalize RHS state shape while preserving the public output convention."""

    out_dtype = jnp.result_type(G, jnp.complex64)
    G_arr = jnp.asarray(G, dtype=out_dtype)
    real_dtype = jnp.real(jnp.empty((), dtype=out_dtype)).dtype
    squeeze_species = False
    if G_arr.ndim == 5:
        G_arr = G_arr[None, ...]
        squeeze_species = True
    if G_arr.ndim != 6:
        raise ValueError(
            "G must have shape (Nl, Nm, Ny, Nx, Nz) or (Ns, Nl, Nm, Ny, Nx, Nz)"
        )
    if cache.Jl.shape[0] != G_arr.shape[0]:
        raise ValueError("Cache species dimension does not match G")
    return _RHSState(
        G=G_arr,
        out_dtype=out_dtype,
        real_dtype=real_dtype,
        imag=jnp.asarray(1j, dtype=out_dtype),
        squeeze_species=squeeze_species,
    )


def _species_arrays(params: LinearParams, ns: int, real_dtype: Any) -> _SpeciesArrays:
    """Expand scalar or per-species parameters into arrays used by RHS terms."""

    def array(name: str, attr: str | None = None) -> jnp.ndarray:
        attr = attr or name
        return _as_species_array(getattr(params, attr), ns, attr).astype(real_dtype)

    return _SpeciesArrays(
        charge=array("charge", "charge_sign"),
        nu_ei=None if params._nu_ei is None else array("nu_ei", "_nu_ei"),
        **{
            f.name: array(f.name)
            for f in dataclass_fields(_SpeciesArrays)
            if f.name not in {"charge", "nu_ei"}
        },
    )


def _scalar_params(
    params: LinearParams,
    real_dtype: Any,
    cache: LinearCache,
) -> _ScalarParams:
    """Resolve the scalar coefficients; the end-damping rate is timestep-free."""

    z_extent = cache.dz * cache.damp_profile.shape[-1]
    damp_amp = params.end_damping_rate(z_extent, real_dtype)
    return _ScalarParams(
        omega_d_scale=jnp.asarray(params.omega_d_scale, dtype=real_dtype),
        omega_star_scale=jnp.asarray(params.omega_star_scale, dtype=real_dtype),
        kpar_scale=jnp.asarray(params.kpar_scale, dtype=real_dtype),
        nu_hyper=jnp.asarray(params.nu_hyper, dtype=real_dtype),
        nu_hyper_l=jnp.asarray(params.nu_hyper_l, dtype=real_dtype),
        nu_hyper_m=jnp.asarray(params.nu_hyper_m, dtype=real_dtype),
        nu_hyper_m_const=jnp.asarray(
            params.const_branch_nu_hyper_m(), dtype=real_dtype
        ),
        nu_hyper_lm=jnp.asarray(params.nu_hyper_lm, dtype=real_dtype),
        hypercollisions_const=jnp.asarray(
            params.hypercollisions_const, dtype=real_dtype
        ),
        hypercollisions_kz=jnp.asarray(params.hypercollisions_kz, dtype=real_dtype),
        damp_amp=damp_amp,
        D_hyper=jnp.asarray(params.D_hyper, dtype=real_dtype),
        p_hyper_kperp=jnp.asarray(params.p_hyper_kperp, dtype=real_dtype),
    )


def _term_weights(
    params: LinearParams,
    term_cfg: TermConfig,
    real_dtype: Any,
) -> _TermWeights:
    """Return term weights in the active real dtype."""

    weights = {
        f.name: jnp.asarray(getattr(term_cfg, f.name), dtype=real_dtype)
        for f in dataclass_fields(_TermWeights)
        if f.name != "fapar"
    }
    w_apar = jnp.asarray(term_cfg.apar, dtype=real_dtype)
    return _TermWeights(
        **weights, fapar=jnp.asarray(params.fapar, dtype=real_dtype) * w_apar
    )


def _solved_rhs_fields(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: TermConfig,
    species: _SpeciesArrays,
    weights: _TermWeights,
    *,
    use_custom_vjp: bool,
    external_phi: jnp.ndarray | float | None = None,
    force_electrostatic_fields: bool = False,
    build_H_fn: Callable[..., jnp.ndarray],
) -> _RHSFields:
    """Solve fields and build the Hamiltonian views used by RHS terms."""

    fields = _solve_cached_fields(
        G,
        cache,
        params,
        species=species,
        weights=weights,
        use_custom_vjp=use_custom_vjp,
        external_phi=external_phi,
    )
    _, _, h_apar, h_bpar = _rhs_field_views(
        fields,
        term_cfg,
        force_electrostatic_fields=force_electrostatic_fields,
    )
    H = build_H_fn(
        G,
        cache.Jl,
        fields.phi,
        species.tz,
        apar=h_apar,
        vth=species.vth,
        bpar=h_bpar,
        JlB=cache.JlB,
    )
    return _RHSFields(fields=fields, H=H, h_apar=h_apar, h_bpar=h_bpar)


def _solve_cached_fields(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    species: _SpeciesArrays,
    weights: _TermWeights,
    use_custom_vjp: bool,
    external_phi: jnp.ndarray | float | None = None,
) -> FieldState:
    """Solve cached fields after shared RHS state/species normalization."""

    fields_fn = solve_fields if use_custom_vjp else _solve_fields_impl
    fields = fields_fn(
        G,
        cache,
        params,
        charge=species.charge,
        density=species.density,
        temp=species.temp,
        mass=species.mass,
        tz=species.tz,
        vth=species.vth,
        fapar=weights.fapar,
        w_bpar=weights.bpar,
    )
    return _apply_external_phi_source(fields, external_phi=external_phi)


def split_species(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    fn: Callable[[jnp.ndarray, LinearCache, LinearParams, slice], Any],
) -> Any:
    """``fn(G_g, cache_g, params_g, species_slice)`` over each group at its own ``(nl, nm)``.

    The groups are the exact-size caches of ``cache.groups``; each result is zero-padded
    back to the moment extents of ``G`` and the species are concatenated in order.
    """

    out: Any = None
    a = 0
    # the end-damping rate follows the fastest species of the whole run, not of a group
    rate = params.end_damping_rate(
        cache.dz * cache.damp_profile.shape[-1], jnp.real(G).dtype
    )
    for c in cache.groups or ():
        ns, nl, nm = c.Jl.shape[0], c.Jl.shape[1], c.m.size
        sl = slice(a, a + ns)
        d = jax.lax.optimization_barrier(
            fn(
                G[sl, :nl, :nm],
                c,
                params.species_slice(a, a + ns, damp_ends_rate=rate),
                sl,
            )
        )
        if out is None:  # an array, or a dict of them (the per-term RHS)
            out = jax.tree.map(lambda x: jnp.zeros(G.shape, x.dtype), d)
        out = jax.tree.map(lambda o, x: o.at[sl, :nl, :nm].set(x), out, d)
        a += ns
    return out


def _streaming_contribution(
    G: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    rhs_fields: _RHSFields,
    hermite_window: HermiteWindow | None = None,
) -> jnp.ndarray:
    if getattr(cache, "open_ends", False):
        return open_stream(rhs_fields, cache, species, scalars, weights, hermite_window)
    return linked_streaming_contribution(
        G,
        phi=rhs_fields.fields.phi,
        apar=rhs_fields.h_apar,
        bpar=rhs_fields.h_bpar,
        Jl=cache.Jl,
        JlB=cache.JlB,
        tz=species.tz,
        kz=cache.kz,
        dz=cache.dz,
        vth=species.vth,
        sqrt_p=cache.sqrt_p,
        sqrt_m=cache.sqrt_m_ladder,
        kpar_scale=scalars.kpar_scale,
        weight=weights.streaming,
        linked_indices=cache.linked_indices,
        linked_kz=cache.linked_kz,
        linked_inverse_permutation=cache.linked_inverse_permutation,
        linked_full_cover=cache.linked_full_cover,
        linked_gather_map=cache.linked_gather_map,
        linked_gather_mask=cache.linked_gather_mask,
        linked_use_gather=cache.linked_use_gather,
        ny_full=getattr(cache, "ny_full", None),
        ntft_m0=getattr(cache, "ntft_m0", None),
        use_twist_shift=cache.use_twist_shift,
        hermite_window=hermite_window,
        bmag=cache.bmag,
    )


def _drift_contributions(
    H: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    imag: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    return drift_contributions(
        H,
        cache,
        vth=species.vth,
        tz=species.tz,
        omega_d_scale=scalars.omega_d_scale,
        weights=(weights.mirror, weights.curvature, weights.gradb),
        imag=imag,
    )


def _diamagnetic_contribution(
    G: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    rhs_fields: _RHSFields,
    imag: jnp.ndarray,
    hermite_window: HermiteWindow | None = None,
) -> jnp.ndarray:
    return diamagnetic_contribution(
        jnp.zeros_like(G),
        phi=rhs_fields.fields.phi,
        apar=rhs_fields.h_apar,
        bpar=rhs_fields.h_bpar,
        Jl=cache.Jl,
        b=None if getattr(cache, "mu_grid", False) else cache.b,
        JlB=cache.JlB,
        l4=(
            0.5 * (mu_energy(cache, 4) - 1.0)
            if getattr(cache, "mu_grid", False)
            else cache.l4
        ),
        tprim=species.tprim,
        fprim=species.fprim,
        tz=species.tz,
        vth=species.vth,
        omega_star_scale=scalars.omega_star_scale,
        ky=cache.ky,
        imag=imag,
        hermite_window=hermite_window,
        weight=weights.diamagnetic,
    )


def _shared_linked_streaming_hypercollisions(
    G: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    rhs_fields: _RHSFields,
    hermite_window: HermiteWindow | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray] | None:
    """Streaming and hypercollisions through one linked transform per chain class.

    On linked tubes both terms scale the state by coefficients that do not
    depend on ``(ky, kx, z)`` and then apply one diagonal multiplier of the
    same chain spectrum: ``i k_z`` for streaming, ``|k_z|`` for the
    hypercollision branch. Stacked on a leading axis, the two operands share
    each class's gather, FFT, IFFT and scatter, halving the transform launches
    without changing any per-element operation. Chains of different lengths
    still need their own transform (a length-``N`` chain owns the frequencies
    ``2 pi j / (N dz)``), so launches stay proportional to the class count.
    ``None`` means a static switch leaves one of the two terms off, or the
    operands differ in dtype; the separate routes then apply.
    """

    real_dtype = jnp.real(G).dtype
    kz_off = (
        _is_static_zero(weights.hypercollisions, real_dtype)
        or _hypercollision_operator_is_static_zero(
            weight=weights.hypercollisions,
            nu_hyper=scalars.nu_hyper,
            nu_hyper_l=scalars.nu_hyper_l,
            nu_hyper_m=scalars.nu_hyper_m,
            nu_hyper_lm=scalars.nu_hyper_lm,
            hypercollisions_const=scalars.hypercollisions_const,
            hypercollisions_kz=scalars.hypercollisions_kz,
            dtype=real_dtype,
            nu_hyper_m_const=scalars.nu_hyper_m_const,
            closure=species.closure,
        )
        or (
            _is_static_zero(
                weights.hypercollisions * scalars.hypercollisions_kz, real_dtype
            )
            and _is_static_zero(species.closure)
        )
    )
    if (
        kz_off
        or not (cache.use_twist_shift and cache.linked_indices and cache.linked_kz)
        or _is_static_zero(weights.streaming, real_dtype)
    ):
        return None
    root_b = jnp.sqrt(cache.bmag)  # skew-symmetric streaming (linear_terms)
    operand = linked_streaming_operand(
        G,
        phi=rhs_fields.fields.phi,
        apar=rhs_fields.h_apar,
        bpar=rhs_fields.h_bpar,
        Jl=cache.Jl,
        JlB=cache.JlB,
        tz=species.tz,
        vth=species.vth,
        sqrt_p=cache.sqrt_p,
        sqrt_m=cache.sqrt_m_ladder,
        kpar_scale=scalars.kpar_scale / root_b,
        hermite_window=hermite_window,
    )
    kz_source = _hypercollision_kz_source(
        G,
        weight=weights.hypercollisions,
        hypercollisions_kz=scalars.hypercollisions_kz,
        nu_hyper_m=scalars.nu_hyper_m,
        m_norm_kz_factor=cache.m_norm_kz_factor,
        vth=species.vth,
        kpar_scale=scalars.kpar_scale,
        mask_kz=cache.mask_kz,
        m_pow=cache.m_pow,
        closure=species.closure,
        hermite_window=hermite_window,
        ny_full=getattr(cache, "ny_full", None),
    )
    if operand.dtype != kz_source.dtype:
        return None
    _check_positive(cache.dz, "dz")
    transformed = _linked_fft_apply(
        (operand, kz_source),
        cache.linked_indices,
        cache.linked_kz,
        operator=("grad", "abs"),
        linked_inverse_permutation=cache.linked_inverse_permutation,
        linked_full_cover=cache.linked_full_cover,
        linked_gather_map=cache.linked_gather_map,
        linked_gather_mask=cache.linked_gather_mask,
        linked_use_gather=cache.linked_use_gather,
        ny_full=getattr(cache, "ny_full", None),
        ntft_m0=getattr(cache, "ntft_m0", None),
        post=jnp.stack([root_b, jnp.ones_like(root_b)]).reshape(
            2, *[1] * (G.ndim - 2), -1
        ),
    )
    local = _constant_hypercollision_contribution(
        G,
        vth=species.vth,
        nu_hyper=scalars.nu_hyper,
        nu_hyper_l=scalars.nu_hyper_l,
        nu_hyper_m=scalars.nu_hyper_m,
        nu_hyper_lm=scalars.nu_hyper_lm,
        hyper_ratio=cache.hyper_ratio,
        ratio_l=cache.ratio_l,
        ratio_m=cache.ratio_m,
        ratio_lm=cache.ratio_lm,
        mask_const=cache.mask_const,
        hypercollisions_const=scalars.hypercollisions_const,
        weight=weights.hypercollisions,
        hermite_window=hermite_window,
        nu_hyper_m_const=scalars.nu_hyper_m_const,
    )
    return weights.streaming * transformed[0], local + transformed[1]


def _collisions_contribution(
    G: jnp.ndarray,
    H: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    weights: _TermWeights,
    hermite_window: HermiteWindow | None = None,
) -> jnp.ndarray:
    """The collision term of the RHS: Landau pairs, or the Dougherty-type operator."""

    pairs = getattr(cache, "landau_pairs", None)
    landau = pairs is not None
    if landau and _is_static_zero(weights.collisions, jnp.real(G).dtype):
        collisions = jnp.zeros_like(H)
    elif pairs is not None:
        if hermite_window is not None:
            raise NotImplementedError(
                "the linearized Landau operator couples all Hermite moments; "
                "Hermite-sharded runs need collision_operator = 'lenard_bernstein'"
            )
        # Traced zero weights (collisions switched off) skip the matrix product.
        collisions = jax.lax.cond(
            jnp.all(weights.collisions == 0.0),
            lambda: jnp.zeros_like(H),
            lambda: (
                weights.collisions
                * apply_linearized_landau(
                    H,
                    pairs,
                    nu=species.nu,
                    density=species.density,
                    charge=species.charge,
                )
            ),
        )
    else:
        collisions = _collision_contribution_or_zero(
            H,
            G=G,
            Jl=cache.Jl,
            JlB=cache.JlB,
            b=cache.b,
            nu=species.nu,
            nu_ei=species.nu_ei,
            collision_lam=cache.collision_lam,
            lb_lam=cache.lb_lam,
            weight=weights.collisions,
            mu_grid=(
                (cache.mu_lb, mu_energy(cache, 4))
                if getattr(cache, "mu_grid", False)
                else None
            ),
        )
    return collisions


def _dissipation_contributions(
    G: jnp.ndarray,
    H: jnp.ndarray,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    hermite_window: HermiteWindow | None = None,
    hypercollisions: jnp.ndarray | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    collisions = _collisions_contribution(G, H, cache, species, weights, hermite_window)
    if hypercollisions is None:
        hypercollisions = hypercollisions_contribution(
            G,
            vth=species.vth,
            nu_hyper=scalars.nu_hyper,
            nu_hyper_l=scalars.nu_hyper_l,
            nu_hyper_m=scalars.nu_hyper_m,
            nu_hyper_lm=scalars.nu_hyper_lm,
            hyper_ratio=cache.hyper_ratio,
            ratio_l=cache.ratio_l,
            ratio_m=cache.ratio_m,
            ratio_lm=cache.ratio_lm,
            mask_const=cache.mask_const,
            mask_kz=cache.mask_kz,
            m_pow=cache.m_pow,
            m_norm_kz_factor=cache.m_norm_kz_factor,
            kz=cache.kz,
            kpar_scale=scalars.kpar_scale,
            hypercollisions_const=scalars.hypercollisions_const,
            hypercollisions_kz=scalars.hypercollisions_kz,
            weight=weights.hypercollisions,
            nu_hyper_m_const=scalars.nu_hyper_m_const,
            linked_indices=cache.linked_indices,
            linked_kz=cache.linked_kz,
            linked_inverse_permutation=cache.linked_inverse_permutation,
            linked_full_cover=cache.linked_full_cover,
            linked_gather_map=cache.linked_gather_map,
            linked_gather_mask=cache.linked_gather_mask,
            linked_use_gather=cache.linked_use_gather,
            ny_full=getattr(cache, "ny_full", None),
            ntft_m0=getattr(cache, "ntft_m0", None),
            hermite_window=hermite_window,
            closure=species.closure,
        )
    hyperdiffusion = hyperdiffusion_contribution(
        G,
        kx=cache.kx_grid,
        ky=cache.ky,
        ny_full=getattr(cache, "ny_full", None),
        ky_cut=getattr(cache, "ky_cut", None),
        nx_full=getattr(cache, "nx_full", None),
        dealias_mask=cache.dealias_mask,
        D_hyper=scalars.D_hyper,
        p_hyper_kperp=scalars.p_hyper_kperp,
        weight=weights.hyperdiffusion,
    )
    end_damping = end_damping_contribution(
        G,
        ky=cache.ky,
        damp_profile=cache.damp_profile,
        linked_damp_profile=cache.linked_damp_profile,
        damp_amp=scalars.damp_amp,
        weight=weights.end_damping,
    )
    return collisions, hypercollisions, hyperdiffusion, end_damping


def _rhs_term_contributions(
    state: _RHSState,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    rhs_fields: _RHSFields,
    *,
    skip_dissipation: bool = False,
    hermite_window: HermiteWindow | None = None,
) -> dict[str, jnp.ndarray]:
    """Return named RHS contributions in the fixed diagnostic sum convention."""

    mirror, curvature, gradb = _drift_contributions(
        rhs_fields.H,
        cache,
        species,
        scalars,
        weights,
        state.imag,
    )
    shared = (
        None
        if skip_dissipation
        else _shared_linked_streaming_hypercollisions(
            state.G, cache, species, scalars, weights, rhs_fields, hermite_window
        )
    )
    if skip_dissipation:
        collisions = hypercollisions = hyperdiffusion = end_damping = jnp.zeros_like(
            state.G
        )
    else:
        collisions, hypercollisions, hyperdiffusion, end_damping = (
            _dissipation_contributions(
                state.G,
                rhs_fields.H,
                cache,
                species,
                scalars,
                weights,
                hermite_window,
                hypercollisions=None if shared is None else shared[1],
            )
        )
    return {
        "streaming": (
            _streaming_contribution(
                state.G, cache, species, scalars, weights, rhs_fields, hermite_window
            )
            if shared is None
            else shared[0]
        ),
        "mirror": mirror,
        "curvature": curvature,
        "gradb": gradb,
        "diamagnetic": _diamagnetic_contribution(
            state.G,
            cache,
            species,
            scalars,
            weights,
            rhs_fields,
            state.imag,
            hermite_window,
        ),
        "collisions": collisions,
        "hypercollisions": hypercollisions,
        "hyperdiffusion": hyperdiffusion,
        "end_damping": end_damping,
    }


def _sum_rhs_terms(contrib: dict[str, jnp.ndarray]) -> jnp.ndarray:
    """Sum RHS terms in the historical fixed order used by diagnostics."""
    total = contrib["streaming"]
    for key in _TERM_SUM_ORDER:
        total = total + contrib[key]
    return total


def _assemble_normalized_rhs(
    state: _RHSState,
    cache: LinearCache,
    species: _SpeciesArrays,
    scalars: _ScalarParams,
    weights: _TermWeights,
    rhs_fields: _RHSFields,
    *,
    skip_dissipation: bool = False,
    hermite_window: HermiteWindow | None = None,
    collisions_only: bool = False,
) -> jnp.ndarray:
    if collisions_only:  # the other terms would run with traced zero weights
        dG = _collisions_contribution(
            state.G, rhs_fields.H, cache, species, weights, hermite_window
        )
        return (dG[0] if state.squeeze_species else dG).astype(state.out_dtype)
    contrib = _rhs_term_contributions(
        state,
        cache,
        species,
        scalars,
        weights,
        rhs_fields,
        skip_dissipation=skip_dissipation,
        hermite_window=hermite_window,
    )
    dG = _sum_rhs_terms(contrib)
    if state.squeeze_species:
        dG = dG[0]
    return dG.astype(state.out_dtype)


def assemble_rhs_cached(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    terms: TermConfig | None = None,
    use_custom_vjp: bool = True,
    external_phi: jnp.ndarray | float | None = None,
    force_electrostatic_fields: bool = False,
    collisions_only: bool = False,
) -> Tuple[jnp.ndarray, FieldState]:
    """Assemble the cached full RHS from named physics stages.

    ``collisions_only`` returns the collision term alone, at the cost of the
    fields, ``H`` and the operator.

    The production path shares the same state normalization, species/scalar
    expansion, field/Hamiltonian construction, term contribution, and fixed-order
    summation helpers used by the per-term diagnostic path. This keeps the fast
    RHS and debug RHS numerically aligned while preserving the public return
    convention for single-species states.
    """

    term_cfg = terms or TermConfig()
    state = _normalized_rhs_state(G, cache)
    species = _species_arrays(params, state.G.shape[0], state.real_dtype)
    scalars = _scalar_params(params, state.real_dtype, cache)
    weights = _term_weights(params, term_cfg, state.real_dtype)
    if cache.groups is not None:
        fields = _solve_cached_fields(
            state.G,
            cache,
            params,
            species=species,
            weights=weights,
            use_custom_vjp=use_custom_vjp,
            external_phi=external_phi,
        )
        dG = assemble_rhs_cached_with_fields(
            state.G,
            cache,
            params,
            fields,
            terms=term_cfg,
            force_electrostatic_fields=force_electrostatic_fields,
            collisions_only=collisions_only,
        )
        return dG.astype(state.out_dtype), fields
    rhs_fields = _solved_rhs_fields(
        state.G,
        cache,
        params,
        term_cfg,
        species,
        weights,
        use_custom_vjp=use_custom_vjp,
        external_phi=external_phi,
        force_electrostatic_fields=force_electrostatic_fields,
        build_H_fn=build_H,
    )
    return (
        _assemble_normalized_rhs(
            state,
            cache,
            species,
            scalars,
            weights,
            rhs_fields,
            collisions_only=collisions_only,
        ),
        rhs_fields.fields,
    )


def _all_species_collisions(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    fields: FieldState,
    terms: TermConfig,
    force_electrostatic_fields: bool,
) -> jnp.ndarray:
    """Pair collisions of species that keep different ``(Nl, Nm)``.

    The entries of the operator do not depend on the truncation, so the operator at
    the state's counts, between projections on the moments each species keeps, is the
    one of the kept moments, with every pair of species.
    """

    state = _normalized_rhs_state(G, cache)
    species = _species_arrays(params, state.G.shape[0], state.real_dtype)
    _, _, h_apar, h_bpar = _rhs_field_views(
        fields, terms, force_electrostatic_fields=force_electrostatic_fields
    )
    H = build_H(
        state.G,
        cache.Jl,
        fields.phi,
        species.tz,
        apar=h_apar,
        vth=species.vth,
        bpar=h_bpar,
        JlB=cache.JlB,
    )
    weights = _term_weights(params, terms, state.real_dtype)
    collisions = _collisions_contribution(
        state.G, keep_moments(H, params.moments), cache, species, weights
    )
    return keep_moments(collisions, params.moments).astype(state.out_dtype)


def assemble_rhs_cached_with_fields(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    fields: FieldState,
    *,
    terms: TermConfig | None = None,
    force_electrostatic_fields: bool = False,
    skip_dissipation: bool = False,
    hermite_window: HermiteWindow | None = None,
    collisions_only: bool = False,
    per_term: bool = False,
) -> Any:
    """Assemble local RHS terms from fields reduced outside this state shard.

    ``per_term`` returns the named terms of :func:`_rhs_term_contributions`
    instead of their sum.

    ``hermite_window`` names the global Hermite coordinates of ``G`` when the
    caller passes a Hermite-sharded slab (optionally widened by ghost rows).
    Without it every moment-index-dependent coefficient -- field drives, the
    closure, the hypercollision normalization -- would be computed against the
    slab's own ``arange`` and silently answer a different problem.
    """

    term_cfg = terms or TermConfig()
    if hermite_window is not None and params._nu_ei is not None:
        raise NotImplementedError("electron_ion does not support Hermite shards")
    if cache.groups is not None:
        if hermite_window is not None:
            raise NotImplementedError("a Hermite-sharded route needs one moment count")
        collisions = None
        if cache.landau_pairs is not None and not skip_dissipation:
            collisions = _all_species_collisions(
                G, cache, params, fields, term_cfg, force_electrostatic_fields
            )
            if collisions_only:
                return collisions
            term_cfg = replace(term_cfg, collisions=0.0)
        rhs = split_species(
            G,
            cache,
            params,
            lambda g, c, p, sl: assemble_rhs_cached_with_fields(
                g,
                c,
                p,
                fields,
                terms=jax.tree.map(  # species-shaped weights (the IMEX mirror) follow
                    lambda x: x[sl] if getattr(x, "ndim", 0) == 6 else x, term_cfg
                ),
                force_electrostatic_fields=force_electrostatic_fields,
                skip_dissipation=skip_dissipation,
                collisions_only=collisions_only,
                per_term=per_term,
            ),
        )
        if collisions is None:
            return rhs
        if per_term:
            return {**rhs, "collisions": collisions}
        return rhs + collisions
    state = _normalized_rhs_state(G, cache)
    species = _species_arrays(params, state.G.shape[0], state.real_dtype)
    scalars = _scalar_params(params, state.real_dtype, cache)
    weights = _term_weights(params, term_cfg, state.real_dtype)
    _, _, h_apar, h_bpar = _rhs_field_views(
        fields, term_cfg, force_electrostatic_fields=force_electrostatic_fields
    )
    rhs_fields = _RHSFields(
        fields=fields,
        H=build_H(
            state.G,
            cache.Jl,
            fields.phi,
            species.tz,
            apar=h_apar,
            vth=species.vth,
            bpar=h_bpar,
            JlB=cache.JlB,
            hermite_window=hermite_window,
        ),
        h_apar=h_apar,
        h_bpar=h_bpar,
    )
    if per_term:
        return _rhs_term_contributions(
            state,
            cache,
            species,
            scalars,
            weights,
            rhs_fields,
            skip_dissipation=skip_dissipation,
            hermite_window=hermite_window,
        )
    return _assemble_normalized_rhs(
        state,
        cache,
        species,
        scalars,
        weights,
        rhs_fields,
        skip_dissipation=skip_dissipation,
        hermite_window=hermite_window,
        collisions_only=collisions_only,
    )


def assemble_rhs_cached_jit(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: TermConfig,
    external_phi: jnp.ndarray | float | None = None,
) -> Tuple[jnp.ndarray, FieldState]:
    """Jitted wrapper for cached RHS assembly."""

    return assemble_rhs_cached(G, cache, params, terms=terms, external_phi=external_phi)


@functools.partial(jax.jit)
def assemble_rhs_cached_electrostatic_jit(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: TermConfig,
    external_phi: jnp.ndarray | float | None = None,
) -> Tuple[jnp.ndarray, FieldState]:
    """Jitted cached RHS assembly for statically electrostatic field terms."""

    return assemble_rhs_cached(
        G,
        cache,
        params,
        terms=terms,
        external_phi=external_phi,
        force_electrostatic_fields=True,
    )


def linear_rhs_jit_for_terms(
    term_cfg: TermConfig,
    *,
    electrostatic_rhs_fn: RhsCallable = assemble_rhs_cached_electrostatic_jit,
    full_rhs_fn: RhsCallable = assemble_rhs_cached_jit,
    is_static_zero_fn: Callable[[object], bool] = _is_static_zero,
) -> RhsCallable:
    """Return the narrowest compiled linear RHS route for ``term_cfg``."""

    return (
        electrostatic_rhs_fn
        if is_static_zero_fn(term_cfg.apar) and is_static_zero_fn(term_cfg.bpar)
        else full_rhs_fn
    )


def assemble_linear_rhs_cached(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    terms: TermConfig | None = None,
    use_jit: bool = True,
    use_custom_vjp: bool = True,
    external_phi: jnp.ndarray | float | None = None,
    electrostatic_fields: bool | None = None,
    collision_operator: CollisionOperator | None = None,
    electrostatic_rhs_fn: RhsCallable | None = None,
    full_rhs_fn: RhsCallable | None = None,
    eager_rhs_fn: RhsCallable | None = None,
    is_static_zero_fn: Callable[[object], bool] = _is_static_zero,
) -> tuple[jnp.ndarray, FieldState]:
    """Assemble cached linear terms and any replacing custom collision."""

    if collision_operator is not None and getattr(cache, "groups", None):
        raise NotImplementedError("a custom collision operator needs one moment count")
    electrostatic_rhs_fn = electrostatic_rhs_fn or assemble_rhs_cached_electrostatic_jit
    full_rhs_fn = full_rhs_fn or assemble_rhs_cached_jit
    eager_rhs_fn = eager_rhs_fn or assemble_rhs_cached
    term_cfg = terms or TermConfig()
    assembled_terms = terms_without_builtin_collisions(term_cfg, collision_operator)
    electrostatic = (
        is_static_zero_fn(assembled_terms.apar)
        and is_static_zero_fn(assembled_terms.bpar)
        if electrostatic_fields is None
        else electrostatic_fields
    )

    if use_jit:
        rhs_fn = electrostatic_rhs_fn if electrostatic else full_rhs_fn
        dG, fields = rhs_fn(
            G,
            cache,
            params,
            assembled_terms,
            external_phi=external_phi,
        )
    else:
        dG, fields = eager_rhs_fn(
            G,
            cache,
            params,
            terms=assembled_terms,
            use_custom_vjp=use_custom_vjp,
            external_phi=external_phi,
            force_electrostatic_fields=electrostatic,
        )
    collision_rhs = custom_collision_contribution(
        G,
        fields,
        cache,
        params,
        term_cfg,
        collision_operator,
        force_electrostatic_fields=electrostatic,
    )
    if collision_rhs is not None:
        dG = dG + collision_rhs
    return dG, fields


def compute_fields_cached(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    terms: TermConfig | None = None,
    use_custom_vjp: bool = True,
    external_phi: jnp.ndarray | float | None = None,
) -> FieldState:
    """Compute fields for a cached state without assembling the RHS."""

    term_cfg = terms or TermConfig()
    state = _normalized_rhs_state(G, cache)
    species = _species_arrays(params, state.G.shape[0], state.real_dtype)
    weights = _term_weights(params, term_cfg, state.real_dtype)
    fields = _solve_cached_fields(
        state.G,
        cache,
        params,
        species=species,
        weights=weights,
        use_custom_vjp=use_custom_vjp,
        external_phi=external_phi,
    )
    if state.squeeze_species:
        return FieldState(phi=fields.phi, apar=fields.apar, bpar=fields.bpar)
    return fields


def assemble_rhs_terms_cached(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    *,
    terms: TermConfig | None = None,
    use_custom_vjp: bool = True,
) -> tuple[jnp.ndarray, FieldState, dict[str, jnp.ndarray]]:
    """Assemble per-term RHS contributions for diagnostics and audits.

    Returns ``(total_rhs, fields, term_contributions)``. The production RHS and
    this diagnostic path share the same state normalization, species expansion,
    field solve, Hamiltonian construction, and fixed-order summation helpers so
    a term audit compares named physics pieces without duplicating numerical
    policy.
    """

    term_cfg = terms or TermConfig()
    state = _normalized_rhs_state(G, cache)
    fields = compute_fields_cached(
        state.G, cache, params, terms=term_cfg, use_custom_vjp=use_custom_vjp
    )

    contrib = assemble_rhs_cached_with_fields(
        state.G, cache, params, fields, terms=term_cfg, per_term=True
    )
    total = _sum_rhs_terms(contrib)
    if state.squeeze_species:
        total, contrib = total[0], {key: arr[0] for key, arr in contrib.items()}
    return total.astype(state.out_dtype), fields, contrib


__all__ = [
    "_RHSFields",
    "_RHSState",
    "_ScalarParams",
    "_SpeciesArrays",
    "_TermWeights",
    "_apply_external_phi_source",
    "_collision_contribution_or_zero",
    "_diamagnetic_contribution",
    "_dissipation_contributions",
    "_drift_contributions",
    "_is_static_zero",
    "_normalized_rhs_state",
    "_rhs_field_views",
    "_rhs_term_contributions",
    "_scalar_params",
    "_solved_rhs_fields",
    "_species_arrays",
    "_streaming_contribution",
    "_sum_rhs_terms",
    "_term_weights",
    "assemble_linear_rhs_cached",
    "assemble_rhs_cached",
    "assemble_rhs_cached_electrostatic_jit",
    "assemble_rhs_cached_jit",
    "assemble_rhs_terms_cached",
    "compute_fields_cached",
    "linear_rhs_jit_for_terms",
    "split_species",
]
