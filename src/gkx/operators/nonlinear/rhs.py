"""Nonlinear RHS assembly helpers.

This module owns the performance-critical RHS composition path.  The nonlinear
integration solvers in :mod:`gkx.solvers.nonlinear.diagnostics` pass their
module-level callables into these helpers so existing tests and downstream
monkeypatch/debug workflows keep the same seams while the implementation stays
isolated and easier to profile.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import jax.numpy as jnp
import numpy as np

from gkx.core_ky_layout import nyc_from_ny
from gkx.diagnostics_contract import FREE_ENERGY_BUDGET_LABELS
from gkx.operators.collision import CollisionOperator
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.moments import build_H
from gkx.operators.linear.params import LinearParams
from gkx.operators.moments import _cached_hermitian_mode_weight, _species_array
from gkx.terms.assembly import (
    _rhs_field_views,
    assemble_rhs_terms_cached,
    compute_fields_cached,
    _is_static_zero,
    assemble_linear_rhs_cached,
    assemble_rhs_cached,
    assemble_rhs_cached_electrostatic_jit,
    assemble_rhs_cached_jit,
    linear_rhs_jit_for_terms as linear_rhs_jit_for_terms_impl,
    split_species,
)
from gkx.terms.config import FieldState, TermConfig
from gkx.terms.linear_terms import mu_energy
from gkx.terms.nonlinear import nonlinear_em_contribution

RhsCallable = Callable[..., tuple[jnp.ndarray, FieldState]]
StaticZeroCallable = Callable[[object], bool]
NonlinearContributionCallable = Callable[..., jnp.ndarray]
FieldSolveCallable = Callable[..., FieldState]


def _bracket(
    fn: NonlinearContributionCallable,
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    **kwargs: Any,
) -> jnp.ndarray:
    """The nonlinear bracket of ``G``, run per species group when moments differ."""

    def one(
        g: jnp.ndarray, c: LinearCache, p: LinearParams, _: Any = None
    ) -> jnp.ndarray:
        kw = kwargs
        if p.zonal_flow is not None:
            # The imposed zonal potential advects g but is not part of the field solve.
            phi = kwargs["phi"]
            zonal = jnp.asarray(p.zonal_flow, dtype=phi.dtype)[:, None]
            kw = {**kwargs, "phi": phi.at[..., 0, :, :].add(zonal)}
        return fn(
            g,
            Jl=c.Jl,
            JlB=c.JlB,
            tz=jnp.asarray(p.tz),
            vth=jnp.asarray(p.vth),
            sqrt_m=c.sqrt_m,
            sqrt_m_p1=c.sqrt_m_p1,
            kx_grid=c.kx_grid,
            ky_grid=c.ky_grid,
            ny_full=getattr(c, "ny_full", None),
            nx_full=getattr(c, "nx_full", None),
            dealias_mask=c.dealias_mask,
            kxfac=c.kxfac,
            laguerre_to_grid=c.laguerre_to_grid,
            laguerre_to_spectral=c.laguerre_to_spectral,
            laguerre_roots=(
                mu_energy(c, 2) if getattr(c, "mu_grid", False) else c.laguerre_roots
            ),
            laguerre_j0=c.laguerre_j0,
            laguerre_j1_over_alpha=c.laguerre_j1_over_alpha,
            b=c.b,
            **kw,
        )

    if getattr(cache, "groups", None) is None:
        return one(G, cache, params)
    return split_species(G, cache, params, one)


def zonal_flow_modes(spec: Any, grid: Any) -> jnp.ndarray | None:
    r"""Project an imposed zonal potential onto the ``kx`` modes of ``grid``.

    ``spec`` is empty (no flow), a path or an ``(N, 2)`` array of ``(x, phi_ext)``
    samples across the box in :math:`\rho_{ref}`, or a 1-D list of cosine
    amplitudes :math:`a_n` of :math:`\phi_{ext} = \sum_n a_n\cos(2\pi n x/L_x)`.
    A profile is taken as periodic over :math:`L_x = 2\pi/\Delta k_x` (the box the
    grid actually has) and its mean is dropped, since a uniform
    :math:`E\times B` flow is a Doppler shift. Returns one coefficient per ``kx``.
    """

    if isinstance(spec, (str, Path)):
        spec = np.loadtxt(spec)
    spec = np.asarray(spec, dtype=float)
    if spec.size == 0:
        return None
    kx = np.asarray(grid.kx)
    dkx = float(np.min(np.abs(kx[kx != 0.0])))
    n = np.rint(kx / dkx).astype(int)
    if spec.ndim == 1:
        coeff = sum(a / 2.0 * (np.abs(n) == h) for h, a in enumerate(spec, 1))
    else:
        points = max(256, 8 * kx.size)
        length = 2.0 * np.pi / dkx
        extent = float(spec[-1, 0] - spec[0, 0])
        if abs(extent - length) > 0.01 * length:
            raise ValueError(
                f"zonal_flow profile spans {extent:.4g} rho_ref but the built box "
                f"is Lx = {length:.4g}; resample the profile onto that box"
            )
        grid_x = np.arange(points) * length / points
        values = np.interp(grid_x, spec[:, 0] - spec[0, 0], spec[:, 1], period=length)
        coeff = np.fft.fft(values)[n % points] / points
    dtype = jnp.result_type(
        jnp.asarray(grid.kx), 1j
    )  # complex64 on f32, else complex128
    return jnp.asarray(np.where(n == 0, 0.0, coeff), dtype=dtype)


def _nonlinear_term(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    fields: FieldState,
    term_cfg: TermConfig,
    *,
    is_static_zero_fn: StaticZeroCallable = _is_static_zero,
    nonlinear_contribution_fn: NonlinearContributionCallable = nonlinear_em_contribution,
    **kwargs: Any,
) -> jnp.ndarray:
    """The weighted E x B (and flutter) bracket of ``G`` in the solved ``fields``."""

    real_dtype = jnp.real(jnp.empty((), dtype=G.dtype)).dtype
    apar = (
        None if fields.apar is None or is_static_zero_fn(term_cfg.apar) else fields.apar
    )
    bpar = (
        None if fields.bpar is None or is_static_zero_fn(term_cfg.bpar) else fields.bpar
    )
    return _bracket(
        nonlinear_contribution_fn,
        G,
        cache,
        params,
        phi=fields.phi,
        apar=apar,
        bpar=bpar,
        weight=jnp.asarray(term_cfg.nonlinear, dtype=real_dtype),
        apar_weight=float(term_cfg.apar),
        bpar_weight=float(term_cfg.bpar),
        **kwargs,
    )


def free_energy_budget(
    G: jnp.ndarray,
    G_prev: jnp.ndarray,
    dt: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: TermConfig,
    vol_fac: jnp.ndarray,
    *,
    use_dealias: bool = True,
    by_ky: bool = False,
    **bracket_options: Any,
) -> jnp.ndarray:
    r"""Free-energy budget of the step ``G_prev -> G``, laid out as ``FREE_ENERGY_BUDGET_LABELS``.

    :math:`W=\tfrac12\sum_s n_sT_s\langle\mathrm{Re}\,\bar H_sG_s\rangle` with the
    Hermitian-mode and field-line volume weights of ``Wg``: ``Wg`` plus the field
    energy the field solve implies. ``G -> H - G`` is self-adjoint in this inner
    product, so the step changes ``W`` by exactly
    :math:`\Delta t\,\mathrm{Re}\langle H(\bar G),\Delta G/\Delta t\rangle` at the
    midpoint :math:`\bar G`. Each term's rate is
    :math:`\mathrm{Re}\langle H(\bar G),\mathrm{RHS}_k(\bar G)\rangle` and the
    residual is the rest: the departure of the stepper (and of any split or
    implicit stage) from the midpoint rule. See docs/numerics.rst, "Free-energy
    budget". ``dWdt`` and ``residual`` are NaN for a step of zero length.
    ``by_ky`` returns ``(ky, columns)``, one row per ``|ky|`` holding both signs;
    the columns are otherwise its sum over ``ky``.
    """

    six = (lambda x: x) if G.ndim == 6 else (lambda x: x[None])
    G, G_prev = six(G), six(G_prev)
    mid = 0.5 * (G + G_prev)
    _, fields, rates = assemble_rhs_terms_cached(mid, cache, params, terms=terms)
    rates["drive"] = rates.pop("diamagnetic")
    rates["nonlinear"] = (
        jnp.zeros_like(mid)
        if _is_static_zero(terms.nonlinear)
        else _nonlinear_term(mid, cache, params, fields, terms, **bracket_options)
    )
    fac = _cached_hermitian_mode_weight(cache, use_dealias=use_dealias)
    ns = G.shape[0]
    nt = _species_array(params.density, ns) * _species_array(params.temp, ns)
    weight = nt[:, None, None, None, None, None] * fac[..., None] * vol_fac

    def hamiltonian(state: jnp.ndarray, f: FieldState) -> jnp.ndarray:
        _, _, apar, bpar = _rhs_field_views(f, terms)
        tz, vth = (_species_array(getattr(params, k), ns) for k in ("tz", "vth"))
        return build_H(state, cache.Jl, f.phi, tz, apar, vth, bpar, cache.JlB)

    def inner(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
        return jnp.sum(weight * jnp.real(jnp.conj(a) * b), axis=(0, 1, 2, 4, 5))

    H_mid = hamiltonian(mid, fields)
    W = 0.5 * inner(
        hamiltonian(G, compute_fields_cached(G, cache, params, terms=terms)), G
    )
    step = jnp.asarray(dt, dtype=W.dtype)
    dWdt = jnp.where(
        step > 0, inner(H_mid, G - G_prev) / jnp.where(step > 0, step, 1), jnp.nan
    )
    budget = [inner(H_mid, rates[k]) for k in FREE_ENERGY_BUDGET_LABELS[2:-1]]
    table = jnp.stack([W, dWdt, *budget, dWdt - sum(budget)], axis=-1)
    if (ny := cache.ny_full) == table.shape[0]:  # two-sided axis: add -ky onto ky
        n = nyc_from_ny(ny)
        table = table[:n].at[1 : ny - n + 1].add(table[n:][::-1])
    return table if by_ky else table.sum(axis=0)


def nonlinear_rhs_cached_impl(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    terms: TermConfig | None = None,
    *,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    external_phi: jnp.ndarray | float | None = None,
    collision_operator: CollisionOperator | None = None,
    radial_phase: jnp.ndarray | None = None,
    differentiable: bool = False,
    electrostatic_rhs_fn: RhsCallable = assemble_rhs_cached_electrostatic_jit,
    full_rhs_fn: RhsCallable = assemble_rhs_cached_jit,
    differentiable_rhs_fn: RhsCallable = assemble_rhs_cached,
    is_static_zero_fn: StaticZeroCallable = _is_static_zero,
    nonlinear_contribution_fn: NonlinearContributionCallable = nonlinear_em_contribution,
) -> tuple[jnp.ndarray, FieldState]:
    """Compute the assembled nonlinear RHS and electromagnetic field state."""

    term_cfg = terms or TermConfig()
    dG, fields = assemble_linear_rhs_cached(
        G,
        cache,
        params,
        terms=term_cfg,
        use_jit=not differentiable,
        use_custom_vjp=not differentiable,
        external_phi=external_phi,
        electrostatic_fields=None,
        collision_operator=collision_operator,
        electrostatic_rhs_fn=electrostatic_rhs_fn,
        full_rhs_fn=full_rhs_fn,
        eager_rhs_fn=differentiable_rhs_fn,
        is_static_zero_fn=is_static_zero_fn,
    )
    if term_cfg.nonlinear != 0.0:
        dG = dG + _nonlinear_term(
            G,
            cache,
            params,
            fields,
            term_cfg,
            is_static_zero_fn=is_static_zero_fn,
            nonlinear_contribution_fn=nonlinear_contribution_fn,
            compressed_real_fft=compressed_real_fft,
            laguerre_mode=laguerre_mode,
            radial_phase=radial_phase,
        )
    return dG, fields


def nonlinear_em_term_cached_impl(
    G: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: TermConfig,
    *,
    real_dtype: Any | None = None,
    external_phi: jnp.ndarray | float | None = None,
    compressed_real_fft: bool = True,
    laguerre_mode: str = "grid",
    radial_phase: jnp.ndarray | None = None,
    fields_fn: FieldSolveCallable,
    nonlinear_contribution_fn: NonlinearContributionCallable = nonlinear_em_contribution,
) -> jnp.ndarray:
    """Return the explicit electromagnetic nonlinear term used by IMEX paths."""

    if term_cfg.nonlinear == 0.0:
        return jnp.zeros_like(G)
    dtype = real_dtype or jnp.real(jnp.empty((), dtype=G.dtype)).dtype
    weight = jnp.asarray(term_cfg.nonlinear, dtype=dtype)
    fields = fields_fn(G, cache, params, terms=term_cfg, external_phi=external_phi)
    return _bracket(
        nonlinear_contribution_fn,
        G,
        cache,
        params,
        phi=fields.phi,
        apar=fields.apar,
        bpar=fields.bpar,
        weight=weight,
        apar_weight=float(term_cfg.apar),
        bpar_weight=float(term_cfg.bpar),
        compressed_real_fft=compressed_real_fft,
        laguerre_mode=laguerre_mode,
        radial_phase=radial_phase,
    )


__all__ = [
    "RhsCallable",
    "free_energy_budget",
    "linear_rhs_jit_for_terms_impl",
    "nonlinear_em_term_cached_impl",
    "nonlinear_rhs_cached_impl",
    "zonal_flow_modes",
]
