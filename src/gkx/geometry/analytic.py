"""Analytic flux-tube geometry models.

This module contains closed-form solver-ready geometry models. Sampled VMEC,
Boozer, and imported field-line data live in :mod:`gkx.geometry.flux_tube`.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Protocol, cast

import jax
import jax.numpy as jnp
import numpy as np
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12

from gkx.config import GeometryConfig
from gkx.geometry.backend_discovery import _is_traced

ZERO_SHAT_THRESHOLD = 1.0e-5


def _float_or_traced(value, name: str = "value"):
    """Return ``float(value)``, or a traced scalar unchanged.

    Concrete inputs keep the host-float contract. A JAX tracer passes through
    so that ``jax.grad`` and ``jax.jacfwd`` can reach geometry parameters; only
    its (static) shape is checked.
    """

    if _is_traced(value):
        if jnp.ndim(value) != 0:
            raise ValueError(f"{name} must be scalar")
        return value
    return float(value)


def zero_shear_enabled(
    s_hat: float,
    *,
    zero_shat: bool = False,
    threshold: float = ZERO_SHAT_THRESHOLD,
) -> bool:
    """Return the effective zero-shear state."""

    return bool(zero_shat) or abs(float(s_hat)) < float(threshold)


def effective_boundary(
    boundary: str,
    *,
    s_hat: float,
    zero_shat: bool = False,
    threshold: float = ZERO_SHAT_THRESHOLD,
) -> str:
    """Return the effective boundary after zero-shear promotion.

    ``"open"`` is never promoted; it needs zero shear.
    """

    if boundary == "open":
        if not zero_shear_enabled(s_hat, zero_shat=zero_shat, threshold=threshold):
            raise ValueError("boundary = 'open' needs zero magnetic shear")
        return boundary
    if zero_shear_enabled(s_hat, zero_shat=zero_shat, threshold=threshold):
        return "periodic"
    return str(boundary)


class _SpectralGeometry(Protocol):
    """Methods and coefficients shared by analytic and sampled geometries."""

    s_hat: float
    kperp2_bmag: bool

    def bmag(self, theta: jnp.ndarray) -> jnp.ndarray: ...

    def metric_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]: ...

    def drift_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]: ...


class _SpectralGeometryMixin:
    """Shared Fourier-space geometry contractions."""

    def k_perp2(
        self, kx0: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        geometry = cast(_SpectralGeometry, self)
        gds2, gds21, gds22 = geometry.metric_coeffs(theta)
        s_hat = jnp.asarray(geometry.s_hat)
        s_hat_safe = jnp.where(s_hat == 0.0, 1.0, s_hat)
        kx_hat = kx0 / s_hat_safe
        kx_hat = jnp.where(s_hat == 0.0, kx0, kx_hat)
        kperp2 = ky * (ky * gds2 + 2.0 * kx_hat * gds21) + (kx_hat * kx_hat) * gds22
        if geometry.kperp2_bmag:
            bmag_inv = 1.0 / geometry.bmag(theta)
            return kperp2 * (bmag_inv * bmag_inv)
        return kperp2

    def drift_components(
        self, kx: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        geometry = cast(_SpectralGeometry, self)
        kx0 = kx[None, :, None]
        ky0 = ky[:, None, None]
        cv, gb, cv0, gb0 = geometry.drift_coeffs(theta[None, None, :])
        s_hat = jnp.asarray(geometry.s_hat)
        s_hat_safe = jnp.where(s_hat == 0.0, 1.0, s_hat)
        kx_hat = kx0 / s_hat_safe
        kx_hat = jnp.where(s_hat == 0.0, kx0, kx_hat)
        return ky0 * cv + kx_hat * cv0, ky0 * gb + kx_hat * gb0

    def omega_d(
        self, kx: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        cv_d, gb_d = self.drift_components(kx, ky, theta)
        return cv_d + gb_d


@dataclass(frozen=True)
class MillerCoreParams:
    """Core Miller parameters needed by the low-level Miller geometry formulas."""

    ntgrid: int
    nperiod: int
    rhoc: float
    qinp: float
    shat: float
    rmaj: float
    r_geo: float
    shift: float
    akappa: float
    tri: float
    akappri: float
    tripri: float
    betaprim: float
    delrho: float = 1.0e-3


def build_collocation_surfaces(
    params: MillerCoreParams,
) -> dict[str, np.ndarray | float]:
    """Construct the Miller surface on the collocation grid."""

    no_of_surfs = 3
    theta = np.linspace(0.0, np.pi, int(params.ntgrid), dtype=float)
    r0 = np.array(
        [
            params.rmaj - params.shift * params.delrho,
            params.rmaj,
            params.rmaj + params.shift * params.delrho,
        ],
        dtype=float,
    )
    rho = np.array(
        [params.rhoc - params.delrho, params.rhoc, params.rhoc + params.delrho],
        dtype=float,
    )
    qfac = np.array(
        [
            params.qinp - params.shat * (params.qinp / params.rhoc) * params.delrho,
            params.qinp,
            params.qinp + params.shat * (params.qinp / params.rhoc) * params.delrho,
        ],
        dtype=float,
    )
    kappa = np.array(
        [
            params.akappa - params.akappri * params.delrho,
            params.akappa,
            params.akappa + params.akappri * params.delrho,
        ],
        dtype=float,
    )
    delta = np.array(
        [
            params.tri - params.tripri * params.delrho,
            params.tri,
            params.tri + params.tripri * params.delrho,
        ],
        dtype=float,
    )

    r = np.array(
        [
            r0[i] + rho[i] * np.cos(theta + np.arcsin(delta[i]) * np.sin(theta))
            for i in range(no_of_surfs)
        ],
        dtype=float,
    )
    z = np.array(
        [kappa[i] * rho[i] * np.sin(theta) for i in range(no_of_surfs)], dtype=float
    )
    theta_common_mag_axis = np.arctan2(z, r - params.rmaj)

    return {
        "theta": theta,
        "rho": rho,
        "qfac": qfac,
        "r": r,
        "z": z,
        "theta_common_mag_axis": theta_common_mag_axis,
        "dpdrho": 0.5 * float(params.betaprim),
        "no_of_surfs": float(no_of_surfs),
    }


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SAlphaGeometry(_SpectralGeometryMixin):
    """Simple s-alpha geometry with circular concentric flux surfaces."""

    q: float
    s_hat: float
    epsilon: float
    R0: float = 1.0
    B0: float = 1.0
    alpha: float = 0.0
    drift_scale: float = 1.0
    kperp2_bmag: bool = True
    bessel_bmag_power: float = 0.0

    def tree_flatten(self):
        children = (
            self.q,
            self.s_hat,
            self.epsilon,
            self.R0,
            self.B0,
            self.alpha,
            self.drift_scale,
            self.kperp2_bmag,
            self.bessel_bmag_power,
        )
        return children, None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    @staticmethod
    def from_config(cfg: GeometryConfig) -> "SAlphaGeometry":
        zero_shat = zero_shear_enabled(cfg.s_hat, zero_shat=cfg.zero_shat)
        return SAlphaGeometry(
            q=cfg.q,
            s_hat=0.0 if zero_shat else cfg.s_hat,
            epsilon=cfg.epsilon,
            R0=cfg.R0,
            B0=cfg.B0,
            alpha=cfg.alpha,
            drift_scale=cfg.drift_scale,
            kperp2_bmag=cfg.kperp2_bmag,
            bessel_bmag_power=cfg.bessel_bmag_power,
        )

    def kx_effective(
        self, kx0: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        """Field-aligned kx(theta) with s-alpha shear shift."""

        shear = self.s_hat * theta - self.alpha * jnp.sin(theta)
        return kx0 - shear * ky

    def bmag(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Magnetic field strength for circular s-alpha geometry."""

        return 1.0 / (1.0 + self.epsilon * jnp.cos(theta))

    def gradpar(self) -> float:
        """Parallel gradient factor for s-alpha geometry (constant for equal-arc)."""

        return _float_or_traced(abs(1.0 / (self.q * self.R0)), "gradpar")

    def bgrad(self, theta: jnp.ndarray) -> jnp.ndarray:
        """Magnetic field gradient term used in mirror force."""

        bmag = self.bmag(theta)
        return self.gradpar() * self.epsilon * jnp.sin(theta) * bmag

    def metric_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Metric coefficients (gds2, gds21, gds22) for s-alpha geometry."""

        shear = self.s_hat * theta - self.alpha * jnp.sin(theta)
        gds2 = 1.0 + shear * shear
        gds21 = -self.s_hat * shear
        # ``k_perp2`` divides kx by s_hat, so the kx contribution is
        # ``(kx/s_hat)**2 * gds22`` and the two factors cancel at finite shear.
        # At exact zero shear it uses kx directly, so gds22 must be 1 rather than
        # s_hat**2; leaving it at zero erases the radial-mode FLR dependence.
        # This is a distinct coordinate contract shared with SlabGeometry;
        # derivatives across its zero-shear switch are intentionally not claimed.
        s_hat = jnp.asarray(self.s_hat)
        gds22 = jnp.where(s_hat == 0.0, jnp.ones_like(theta), s_hat * s_hat)
        return gds2, gds21, gds22

    def drift_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Curvature and grad-B drift coefficients for s-alpha geometry."""

        shear = self.s_hat * theta - self.alpha * jnp.sin(theta)
        base = jnp.cos(theta) + shear * jnp.sin(theta)
        scale = jnp.asarray(self.drift_scale)
        cv = scale * base / self.R0
        gb = cv
        cv0 = scale * (-self.s_hat * jnp.sin(theta)) / self.R0
        gb0 = cv0
        return cv, gb, cv0, gb0


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class SlabGeometry:
    """Reference slab geometry contract."""

    s_hat: float = 0.0
    z0: float | None = None
    q: float = 1.0
    epsilon: float = 0.0
    R0: float = 1.0
    B0: float = 1.0
    alpha: float = 0.0
    drift_scale: float = 0.0
    kperp2_bmag: bool = True
    bessel_bmag_power: float = 0.0
    zero_shat: bool = False

    def tree_flatten(self):
        children = (
            self.s_hat,
            self.q,
            self.epsilon,
            self.R0,
            self.B0,
            self.alpha,
            self.drift_scale,
            self.kperp2_bmag,
            self.bessel_bmag_power,
        )
        return children, {"z0": self.z0, "zero_shat": self.zero_shat}

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            s_hat,
            q,
            epsilon,
            R0,
            B0,
            alpha,
            drift_scale,
            kperp2_bmag,
            bessel_bmag_power,
        ) = children
        return cls(
            s_hat=s_hat,
            z0=aux_data["z0"],
            q=q,
            epsilon=epsilon,
            R0=R0,
            B0=B0,
            alpha=alpha,
            drift_scale=drift_scale,
            kperp2_bmag=kperp2_bmag,
            bessel_bmag_power=bessel_bmag_power,
            zero_shat=aux_data["zero_shat"],
        )

    @staticmethod
    def from_config(cfg: GeometryConfig) -> "SlabGeometry":
        zero_shat = zero_shear_enabled(cfg.s_hat, zero_shat=cfg.zero_shat)
        shat = 0.0 if zero_shat else float(cfg.s_hat)
        return SlabGeometry(
            s_hat=shat,
            z0=cfg.z0,
            q=1.0,
            epsilon=0.0,
            R0=cfg.R0,
            B0=cfg.B0,
            alpha=0.0,
            drift_scale=0.0,
            kperp2_bmag=cfg.kperp2_bmag,
            bessel_bmag_power=cfg.bessel_bmag_power,
            zero_shat=zero_shat,
        )

    def kx_effective(
        self, kx0: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        shear = jnp.asarray(self.s_hat) * theta
        return kx0 - shear * ky

    def bmag(self, theta: jnp.ndarray) -> jnp.ndarray:
        return jnp.ones_like(jnp.asarray(theta))

    def gradpar(self) -> float:
        if self.z0 is not None and float(self.z0) > 0.0:
            return float(1.0 / float(self.z0))
        return 1.0

    def bgrad(self, theta: jnp.ndarray) -> jnp.ndarray:
        return jnp.zeros_like(jnp.asarray(theta))

    def metric_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        theta_arr = jnp.asarray(theta)
        shear = jnp.asarray(self.s_hat) * theta_arr
        gds2 = 1.0 + shear * shear
        gds21 = -jnp.asarray(self.s_hat) * shear
        s_hat = jnp.asarray(self.s_hat)
        gds22 = jnp.where(s_hat == 0.0, jnp.ones_like(theta_arr), s_hat * s_hat)
        return gds2, gds21, gds22

    def k_perp2(
        self, kx0: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        gds2, gds21, gds22 = self.metric_coeffs(theta)
        s_hat = jnp.asarray(self.s_hat)
        s_hat_safe = jnp.where(s_hat == 0.0, 1.0, s_hat)
        kx_hat = kx0 / s_hat_safe
        kx_hat = jnp.where(s_hat == 0.0, kx0, kx_hat)
        kperp2 = ky * (ky * gds2 + 2.0 * kx_hat * gds21) + (kx_hat * kx_hat) * gds22
        return kperp2

    def drift_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        theta_arr = jnp.asarray(theta)
        zeros = jnp.zeros_like(theta_arr)
        return zeros, zeros, zeros, zeros

    def drift_components(
        self, kx: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray]:
        kx0 = jnp.asarray(kx)
        ky0 = jnp.asarray(ky)
        theta0 = jnp.asarray(theta)
        zeros = jnp.zeros(
            (ky0.shape[0], kx0.shape[0], theta0.shape[0]), dtype=theta0.dtype
        )
        return zeros, zeros

    def omega_d(
        self, kx: jnp.ndarray, ky: jnp.ndarray, theta: jnp.ndarray
    ) -> jnp.ndarray:
        kx0 = jnp.asarray(kx)
        ky0 = jnp.asarray(ky)
        theta0 = jnp.asarray(theta)
        return jnp.zeros(
            (ky0.shape[0], kx0.shape[0], theta0.shape[0]), dtype=theta0.dtype
        )


@partial(
    jax.tree_util.register_dataclass,
    data_fields=["mirror_ratio", "z0", "rhoc"],
    meta_fields=["kperp2_bmag", "bessel_bmag_power"],
)
@dataclass(frozen=True)
class MirrorGeometry(_SpectralGeometryMixin):
    r"""Paraxial axisymmetric vacuum mirror around a straight axis.

    One cell, throat to throat, spans :math:`\theta\in[-\pi,\pi)`, i.e.
    :math:`z = z_0\theta`, with on-axis field
    :math:`b = B/B_0 = 1 + (R-1)\sin^2(\theta/2)` (midplane minimum
    :math:`B_0`, throat :math:`RB_0`). Lengths are in :math:`L_{ref}=a`,
    :math:`B_{ref}=B_0`. Flux conservation :math:`\psi = Br^2/2` gives the line
    :math:`r = r_0 b^{-1/2}`, :math:`r_0` = ``rhoc``. With :math:`x\propto\psi`,
    :math:`y=-r_0\varphi`, :math:`B = B_0\nabla x\times\nabla y` and
    :math:`|\nabla x|^2=|\nabla y|^2=b`, :math:`\nabla x\cdot\nabla y=0`
    (no shear). The paraxial vacuum field
    :math:`B_r=-rB'/2,\ B_z=B-r^2B''/4` has
    :math:`\kappa_r = \partial_\perp\ln B = r[3(B'/B)^2/4 - B''/(2B)]`,
    so ``cv = gb`` :math:`= (b\times\kappa)\cdot\nabla y/b
    = r_0 g^2[b''/(2b^2) - 3b'^2/(4b^3)]` with :math:`g = 1/z_0` and
    :math:`'=d/d\theta`: positive (unfavourable) at the midplane, negative
    near the throats (Post, Nucl. Fusion 27, 1579 (1987); Ryutov et al.,
    Phys. Plasmas 18, 092301 (2011)). The periodic cell is one cell of a
    closed chain of identical mirrors; end losses are not modelled.
    """

    mirror_ratio: float = 1.0
    z0: float = 1.0
    rhoc: float = 0.5
    kperp2_bmag: bool = True
    bessel_bmag_power: float = 0.0
    s_hat = alpha = epsilon = 0.0
    q = R0 = B0 = drift_scale = 1.0
    source_model = "mirror"

    @staticmethod
    def from_config(cfg: GeometryConfig) -> "MirrorGeometry":
        return MirrorGeometry(
            mirror_ratio=cfg.mirror_ratio,
            z0=1.0 if cfg.z0 is None else cfg.z0,
            rhoc=cfg.rhoc,
            kperp2_bmag=cfg.kperp2_bmag,
            bessel_bmag_power=cfg.bessel_bmag_power,
        )

    def _b(self, theta: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        half = 0.5 * (self.mirror_ratio - 1.0)
        b = 1.0 + half * (1.0 - jnp.cos(theta))
        return b, half * jnp.sin(theta), half * jnp.cos(theta)

    def bmag(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._b(theta)[0]

    def gradpar(self) -> float:
        return 1.0 / self.z0

    def bgrad(self, theta: jnp.ndarray) -> jnp.ndarray:
        b, db, _ = self._b(theta)
        return db / (self.z0 * b)

    def metric_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        b = self._b(theta)[0]
        return b, jnp.zeros_like(b), b

    def drift_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        b, db, d2b = self._b(theta)
        cv = self.rhoc / self.z0**2 * (d2b / (2 * b**2) - 0.75 * db**2 / b**3)
        return cv, cv, jnp.zeros_like(cv), jnp.zeros_like(cv)
