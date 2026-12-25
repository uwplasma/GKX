"""Quasilinear transport diagnostics from linear gyrokinetic states.

The routines in this module compute linear heat and particle flux weights
from an eigenstate or late-time linear state.  Saturation rules are kept
explicitly separate from the linear weights so calibration and uncertainty
metadata can be audited case by case.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

import jax.numpy as jnp
import numpy as np

from gkx.diagnostics import (
    electrostatic_field_energy,
    heat_flux_species,
    particle_flux_species,
    fieldline_quadrature_weights,
)
from gkx.geometry import FluxTubeGeometryLike
from gkx.core_grid import SpectralGrid
from gkx.core_ky_layout import hermitian_mode_weights
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import LinearParams
from gkx.terms.assembly import compute_fields_cached
from gkx.terms.config import TermConfig


_SUPPORTED_NORMALIZATIONS = {"phi_rms", "phi_midplane", "field_energy"}
_SUPPORTED_RULES = {
    "none",
    "mixing_length",
    "lapillonne_2011",
    "linear_weight",
    "absolute_growth_mixing_length",
    "abs_growth_mixing_length",
}
_SUPPORTED_MODES = {"weights", "saturated"}

__all__ = [
    "QuasilinearTransportResult",
    "compute_quasilinear_from_linear_state",
    "effective_kperp2",
    "mixing_length_amplitude2_jax",
    "normalize_quasilinear_channels",
    "phi_norm2",
    "quasilinear_feature_objective",
    "saturation_amplitude2",
    "saturated_flux_from_linear_weight",
    "spectral_phi_weights",
]


@dataclass(frozen=True)
class QuasilinearTransportResult:
    """JSON-friendly quasilinear diagnostic payload for one linear mode."""

    ky: float
    gamma: float
    omega: float
    mode: str
    saturation_rule: str
    amplitude_normalization: str
    channels: tuple[str, ...]
    kperp_average: str
    kperp_eff2: float
    phi_norm2: float
    amplitude2: float | None
    heat_flux_weight_species: tuple[float, ...]
    particle_flux_weight_species: tuple[float, ...]
    saturated_heat_flux_species: tuple[float, ...] | None
    saturated_particle_flux_species: tuple[float, ...] | None
    species: tuple[str, ...]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-serializable representation."""

        payload = asdict(self)
        payload["channels"] = list(self.channels)
        payload["species"] = list(self.species)
        payload["heat_flux_weight_species"] = list(self.heat_flux_weight_species)
        payload["particle_flux_weight_species"] = list(
            self.particle_flux_weight_species
        )
        if self.saturated_heat_flux_species is not None:
            payload["saturated_heat_flux_species"] = list(
                self.saturated_heat_flux_species
            )
        if self.saturated_particle_flux_species is not None:
            payload["saturated_particle_flux_species"] = list(
                self.saturated_particle_flux_species
            )
        payload["heat_flux_weight_total"] = float(sum(self.heat_flux_weight_species))
        payload["particle_flux_weight_total"] = float(
            sum(self.particle_flux_weight_species)
        )
        if self.saturated_heat_flux_species is not None:
            payload["saturated_heat_flux_total"] = float(
                sum(self.saturated_heat_flux_species)
            )
        else:
            payload["saturated_heat_flux_total"] = None
        if self.saturated_particle_flux_species is not None:
            payload["saturated_particle_flux_total"] = float(
                sum(self.saturated_particle_flux_species)
            )
        else:
            payload["saturated_particle_flux_total"] = None
        return payload


@dataclass(frozen=True)
class _QuasilinearOptions:
    """Validated options for one quasilinear transport diagnostic."""

    mode: str
    channels: tuple[str, ...]
    kperp_average: str


@dataclass(frozen=True)
class _LinearFluxWeights:
    """Amplitude-normalized linear transport weights for all species."""

    kperp_eff2: float
    phi_norm2: float
    heat: np.ndarray
    particle: np.ndarray


def normalize_quasilinear_channels(channels: Iterable[str] | str) -> tuple[str, ...]:
    """Normalize and validate quasilinear field channels."""

    values: tuple[str, ...]
    if isinstance(channels, str):
        values = (channels,)
    else:
        values = tuple(str(ch).strip().lower() for ch in channels)
    values = tuple(dict.fromkeys(ch for ch in values if ch))
    if not values:
        values = ("es",)
    unsupported = [ch for ch in values if ch != "es"]
    if unsupported:
        raise NotImplementedError(
            "Only electrostatic quasilinear flux channels are validated so far; "
            f"unsupported channels: {unsupported}"
        )
    return values


def spectral_phi_weights(
    phi: jnp.ndarray,
    cache: LinearCache,
    vol_fac: jnp.ndarray,
    *,
    use_dealias: bool = True,
) -> jnp.ndarray:
    """Return ``(ky, kx, z)`` weights used for ``|phi|^2`` averages.

    The ``(ky, kx)`` factor is the layout contract's Hermitian reduction
    weight, owned by :func:`gkx.core_ky_layout.hermitian_mode_weights`, not a
    fourth copy of it.
    """

    fac = hermitian_mode_weights(
        jnp.asarray(cache.ky),
        int(cache.kx.size),
        ny_full=getattr(cache, "ny_full", None),
        dealias_mask=cache.dealias_mask if use_dealias else None,
    )
    return (jnp.abs(phi) ** 2) * fac[:, :, None] * vol_fac[None, None, :]


def effective_kperp2(
    phi: jnp.ndarray,
    cache: LinearCache,
    vol_fac: jnp.ndarray,
    *,
    use_dealias: bool = True,
    eps: float = 1.0e-30,
) -> jnp.ndarray:
    """Compute ``<k_perp^2 |phi|^2>/<|phi|^2>`` for a linear mode."""

    weights = spectral_phi_weights(phi, cache, vol_fac, use_dealias=use_dealias)
    denom = jnp.sum(weights)
    return jnp.sum(cache.kperp2 * weights) / jnp.maximum(
        denom, jnp.asarray(eps, dtype=denom.dtype)
    )


def phi_norm2(
    phi: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    vol_fac: jnp.ndarray,
    *,
    normalization: str = "phi_rms",
    use_dealias: bool = True,
    eps: float = 1.0e-30,
) -> jnp.ndarray:
    """Return the amplitude normalization used for quasilinear weights."""

    norm_key = normalization.strip().lower()
    if norm_key not in _SUPPORTED_NORMALIZATIONS:
        raise ValueError(
            f"Unknown quasilinear amplitude normalization '{normalization}'"
        )
    if norm_key == "phi_rms":
        return jnp.maximum(
            jnp.sum(spectral_phi_weights(phi, cache, vol_fac, use_dealias=use_dealias)),
            jnp.asarray(eps, dtype=jnp.real(phi).dtype),
        )
    if norm_key == "phi_midplane":
        z_index = int(phi.shape[-1] // 2)
        return jnp.maximum(
            jnp.max(jnp.abs(phi[:, :, z_index]) ** 2),
            jnp.asarray(eps, dtype=jnp.real(phi).dtype),
        )
    return jnp.maximum(
        electrostatic_field_energy(
            phi, cache, params, vol_fac, use_dealias=use_dealias
        ),
        jnp.asarray(eps, dtype=jnp.real(phi).dtype),
    )


def saturation_amplitude2(
    *,
    gamma: float,
    kperp_eff2_value: float,
    rule: str,
    csat: float = 1.0,
    gamma_floor: float = 0.0,
    include_stable_modes: bool = False,
) -> float | None:
    """Return the squared amplitude implied by a named saturation rule."""

    rule_key = rule.strip().lower()
    if rule_key not in _SUPPORTED_RULES:
        raise NotImplementedError(
            f"Quasilinear saturation rule '{rule}' is not implemented"
        )
    if rule_key == "none":
        return None
    if kperp_eff2_value <= 0.0 or not np.isfinite(kperp_eff2_value):
        return 0.0
    if rule_key == "linear_weight":
        return float(csat)
    if rule_key in {"absolute_growth_mixing_length", "abs_growth_mixing_length"}:
        return float(csat) * abs(float(gamma)) / float(kperp_eff2_value)
    if rule_key in {"mixing_length", "lapillonne_2011"}:
        return float(
            mixing_length_amplitude2_jax(
                gamma,
                kperp_eff2_value,
                csat=csat,
                gamma_floor=gamma_floor,
                include_stable_modes=include_stable_modes,
            )
        )
    return None


def _smooth_positive(x: jnp.ndarray | float, *, beta: float) -> jnp.ndarray:
    """C^2 smooth positive part ``max(x, 0) * tanh(beta * max(x, 0))**2``.

    Identically zero (with zero first and second derivatives) for ``x <= 0``,
    strictly non-negative and monotone non-decreasing everywhere, and within
    0.14% of ``x`` by ``x = 4 / beta``. Its slope is non-negative everywhere
    and reaches a peak of ~1.321 near ``beta * x = 1.35`` before relaxing to
    ``1``, while ``0 <= f(x) <= max(x, 0)`` everywhere. Unlike
    ``softplus_beta(x)`` it has no ``log 2 / beta`` offset at ``x = 0``, and
    unlike ``x * sigmoid(beta * x)`` it never dips negative or reverses slope
    for damped modes ``x < 0``.
    """

    arr = jnp.asarray(x)
    pos = jnp.maximum(arr, jnp.asarray(0.0, dtype=arr.dtype))
    gate = jnp.tanh(jnp.asarray(beta, dtype=arr.dtype) * pos)
    return pos * gate * gate


def mixing_length_amplitude2_jax(
    gamma: jnp.ndarray | float,
    kperp_eff2_value: jnp.ndarray | float,
    *,
    csat: float = 1.0,
    gamma_floor: float = 0.0,
    include_stable_modes: bool = False,
    growth_softplus_beta: float | None = None,
    eps: float = 1.0e-30,
) -> jnp.ndarray:
    """The one mixing-length squared-amplitude rule, ``csat * drive / kperp_eff2``.

    ``drive`` is ``gamma - gamma_floor``, clamped at zero unless
    ``include_stable_modes``. With ``growth_softplus_beta`` (the sharpness
    ``beta``) the drive is the smooth positive part :func:`_smooth_positive` of
    ``x = gamma - gamma_floor``, ``max(x, 0) * tanh(beta * max(x, 0))**2``:
    zero for ``x <= 0``, strictly non-negative and monotone non-decreasing, and
    ``0.999 x`` at ``x = 4 / beta``. Every caller (runtime payload, feature
    objective, solver objectives) goes through this function.
    """

    gamma_arr = jnp.asarray(gamma)
    kperp_arr = jnp.asarray(kperp_eff2_value)
    drive = gamma_arr - jnp.asarray(gamma_floor, dtype=gamma_arr.dtype)
    if growth_softplus_beta is not None:
        if float(growth_softplus_beta) <= 0.0:
            raise ValueError("growth_softplus_beta must be positive")
        drive = _smooth_positive(drive, beta=growth_softplus_beta)
    elif not include_stable_modes:
        drive = jnp.maximum(drive, jnp.asarray(0.0, dtype=gamma_arr.dtype))
    denom = jnp.maximum(kperp_arr, jnp.asarray(eps, dtype=kperp_arr.dtype))
    return jnp.asarray(csat, dtype=gamma_arr.dtype) * drive / denom


def saturated_flux_from_linear_weight(
    linear_flux_weight: jnp.ndarray | float,
    gamma: jnp.ndarray | float,
    kperp_eff2_value: jnp.ndarray | float,
    *,
    csat: float = 1.0,
    gamma_floor: float = 0.0,
    include_stable_modes: bool = False,
    growth_softplus_beta: float | None = None,
) -> jnp.ndarray:
    """The quasilinear flux: linear flux weight times the mixing-length amplitude."""

    amp2 = mixing_length_amplitude2_jax(
        gamma,
        kperp_eff2_value,
        csat=csat,
        gamma_floor=gamma_floor,
        include_stable_modes=include_stable_modes,
        growth_softplus_beta=growth_softplus_beta,
    )
    return jnp.asarray(linear_flux_weight) * amp2


def quasilinear_feature_objective(
    features: jnp.ndarray | Sequence[float],
    *,
    rule: str = "mixing_length",
    csat: float = 1.0,
    gamma_floor: float = 0.0,
    include_stable_modes: bool = False,
) -> jnp.ndarray:
    """Differentiable objective from ``[gamma, kperp_eff2, flux_weight]``.

    This helper is intentionally small: it is the reduced objective used by
    derivative validation tests and optimization examples once a linear scan has
    produced quasilinear weights.
    """

    x = jnp.asarray(features)
    if x.shape[-1] != 3:
        raise ValueError("features must end with [gamma, kperp_eff2, flux_weight]")
    rule_key = rule.strip().lower()
    if rule_key == "linear_weight":
        return jnp.asarray(csat, dtype=x.dtype) * x[..., 2]
    if rule_key in {"absolute_growth_mixing_length", "abs_growth_mixing_length"}:
        denom = jnp.maximum(x[..., 1], jnp.asarray(1.0e-30, dtype=x.dtype))
        return jnp.asarray(csat, dtype=x.dtype) * jnp.abs(x[..., 0]) * x[..., 2] / denom
    if rule_key not in {"mixing_length", "lapillonne_2011"}:
        raise NotImplementedError(
            f"Quasilinear feature rule '{rule}' is not implemented"
        )
    return saturated_flux_from_linear_weight(
        x[..., 2],
        x[..., 0],
        x[..., 1],
        csat=csat,
        gamma_floor=gamma_floor,
        include_stable_modes=include_stable_modes,
    )


def _resolve_quasilinear_options(
    *,
    mode: str,
    channels: Sequence[str] | str,
    kperp_average: str,
) -> _QuasilinearOptions:
    """Validate model-selection knobs before computing linear weights."""

    mode_key = mode.strip().lower()
    if mode_key not in _SUPPORTED_MODES:
        raise ValueError(f"Unknown quasilinear mode '{mode}'")
    channels_use = normalize_quasilinear_channels(channels)
    kperp_key = kperp_average.strip().lower()
    if kperp_key != "phi_weighted":
        raise NotImplementedError(
            "Only phi_weighted kperp averaging is validated so far"
        )
    return _QuasilinearOptions(
        mode=mode_key,
        channels=channels_use,
        kperp_average=kperp_key,
    )


def _linear_flux_weights_from_state(
    state: jnp.ndarray | np.ndarray,
    *,
    cache: LinearCache,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    terms: TermConfig | None,
    amplitude_normalization: str,
    use_dealias: bool,
    flux_scale: float,
) -> _LinearFluxWeights:
    """Compute amplitude-invariant linear heat and particle flux weights."""

    G = jnp.asarray(state)
    fields = compute_fields_cached(G, cache, params, terms=terms)
    phi = fields.phi
    zero_field = jnp.zeros_like(phi)
    vol_fac, flux_fac = fieldline_quadrature_weights(geom, grid)

    norm2 = phi_norm2(
        phi,
        cache,
        params,
        vol_fac,
        normalization=amplitude_normalization,
        use_dealias=use_dealias,
    )
    kperp_eff = effective_kperp2(phi, cache, vol_fac, use_dealias=use_dealias)
    heat = heat_flux_species(
        G,
        phi,
        zero_field,
        zero_field,
        cache,
        grid,
        params,
        flux_fac,
        use_dealias=use_dealias,
        flux_scale=flux_scale,
    )
    particle = particle_flux_species(
        G,
        phi,
        zero_field,
        zero_field,
        cache,
        grid,
        params,
        flux_fac,
        use_dealias=use_dealias,
        flux_scale=flux_scale,
    )
    return _LinearFluxWeights(
        kperp_eff2=float(np.asarray(kperp_eff)),
        phi_norm2=float(np.asarray(norm2)),
        heat=np.asarray(jnp.real(heat / norm2), dtype=float).reshape(-1),
        particle=np.asarray(jnp.real(particle / norm2), dtype=float).reshape(-1),
    )


def _quasilinear_species_labels(
    species_names: Sequence[str] | None,
    n_species: int,
) -> tuple[str, ...]:
    """Return validated species labels for the diagnostic payload."""

    species = tuple(species_names or tuple(f"s{i}" for i in range(n_species)))
    if len(species) != n_species:
        return tuple(f"s{i}" for i in range(n_species))
    return species


def _saturated_species_fluxes(
    *,
    mode: str,
    heat_weights: np.ndarray,
    particle_weights: np.ndarray,
    amplitude2: float | None,
) -> tuple[tuple[float, ...] | None, tuple[float, ...] | None]:
    """Apply a selected saturation rule to linear weights when requested."""

    if mode != "saturated" or amplitude2 is None:
        return None, None
    return (
        tuple(float(x) for x in heat_weights * amplitude2),
        tuple(float(x) for x in particle_weights * amplitude2),
    )


def _quasilinear_metadata(
    metadata: dict[str, Any] | None,
    *,
    amplitude2: float | None,
    channels: tuple[str, ...],
) -> dict[str, Any]:
    """Attach explicit claim-scope metadata to a quasilinear payload."""

    meta = dict(metadata or {})
    meta.setdefault(
        "claim_level",
        "linear_weights" if amplitude2 is None else "uncalibrated_saturation_rule",
    )
    meta.setdefault("field_channels_validated", list(channels))
    meta.setdefault("electromagnetic_channels", "disabled_until_validated")
    return meta


def _saturation_outputs(
    *,
    options: _QuasilinearOptions,
    weights: _LinearFluxWeights,
    gamma: float,
    saturation_rule: str,
    csat: float,
    gamma_floor: float,
    include_stable_modes: bool,
) -> tuple[float | None, tuple[float, ...] | None, tuple[float, ...] | None]:
    """Return saturation amplitude and saturated species fluxes."""

    amp2 = saturation_amplitude2(
        gamma=gamma,
        kperp_eff2_value=weights.kperp_eff2,
        rule=saturation_rule,
        csat=csat,
        gamma_floor=gamma_floor,
        include_stable_modes=include_stable_modes,
    )
    saturated_heat, saturated_particle = _saturated_species_fluxes(
        mode=options.mode,
        heat_weights=weights.heat,
        particle_weights=weights.particle,
        amplitude2=amp2,
    )
    return amp2, saturated_heat, saturated_particle


def _build_quasilinear_transport_result(
    *,
    ky: float,
    gamma: float,
    omega: float,
    options: _QuasilinearOptions,
    saturation_rule: str,
    amplitude_normalization: str,
    weights: _LinearFluxWeights,
    species: tuple[str, ...],
    amplitude2: float | None,
    saturated_heat: tuple[float, ...] | None,
    saturated_particle: tuple[float, ...] | None,
    metadata: dict[str, Any] | None,
) -> QuasilinearTransportResult:
    """Pack one validated quasilinear diagnostic payload."""

    return QuasilinearTransportResult(
        ky=float(ky),
        gamma=float(gamma),
        omega=float(omega),
        mode=options.mode,
        saturation_rule=saturation_rule.strip().lower(),
        amplitude_normalization=amplitude_normalization.strip().lower(),
        channels=options.channels,
        kperp_average=options.kperp_average,
        kperp_eff2=weights.kperp_eff2,
        phi_norm2=weights.phi_norm2,
        amplitude2=None if amplitude2 is None else float(amplitude2),
        heat_flux_weight_species=tuple(float(x) for x in weights.heat),
        particle_flux_weight_species=tuple(float(x) for x in weights.particle),
        saturated_heat_flux_species=saturated_heat,
        saturated_particle_flux_species=saturated_particle,
        species=species,
        metadata=_quasilinear_metadata(
            metadata,
            amplitude2=amplitude2,
            channels=options.channels,
        ),
    )


def compute_quasilinear_from_linear_state(
    state: jnp.ndarray | np.ndarray,
    *,
    cache: LinearCache,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    ky: float,
    gamma: float,
    omega: float,
    terms: TermConfig | None = None,
    mode: str = "weights",
    saturation_rule: str = "none",
    amplitude_normalization: str = "phi_rms",
    kperp_average: str = "phi_weighted",
    csat: float = 1.0,
    gamma_floor: float = 0.0,
    include_stable_modes: bool = False,
    channels: Sequence[str] | str = ("es",),
    species_names: Sequence[str] | None = None,
    use_dealias: bool = True,
    flux_scale: float = 1.0,
    metadata: dict[str, Any] | None = None,
) -> QuasilinearTransportResult:
    """Compute quasilinear transport weights from a linear state.

    The returned heat and particle flux weights are divided by the selected
    mode-amplitude normalization, so they are invariant under complex phase
    rotations and real amplitude rescalings of the eigenstate.
    """

    options = _resolve_quasilinear_options(
        mode=mode,
        channels=channels,
        kperp_average=kperp_average,
    )
    weights = _linear_flux_weights_from_state(
        state,
        cache=cache,
        grid=grid,
        geom=geom,
        params=params,
        terms=terms,
        amplitude_normalization=amplitude_normalization,
        use_dealias=use_dealias,
        flux_scale=flux_scale,
    )
    species = _quasilinear_species_labels(species_names, weights.heat.size)
    amp2, saturated_heat, saturated_particle = _saturation_outputs(
        options=options,
        weights=weights,
        gamma=gamma,
        saturation_rule=saturation_rule,
        csat=csat,
        gamma_floor=gamma_floor,
        include_stable_modes=include_stable_modes,
    )

    return _build_quasilinear_transport_result(
        ky=ky,
        gamma=gamma,
        omega=omega,
        options=options,
        saturation_rule=saturation_rule,
        amplitude_normalization=amplitude_normalization,
        weights=weights,
        species=species,
        amplitude2=amp2,
        saturated_heat=saturated_heat,
        saturated_particle=saturated_particle,
        metadata=metadata,
    )
