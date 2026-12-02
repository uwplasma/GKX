"""Hold the dissipation fixed in physical units when a grid is refined.

The nonlinear decks write both dissipations in grid units. Hyperdiffusion is
``-D (k_perp^2 / k_perp,max^2)^n`` with ``k_perp,max`` the largest dealiased
wavenumber of the grid, and the Hermite hypercollision rate is
``nu (p + 1/2) / sqrt(M - 1) (m / (M - 1))^p`` with ``M`` the Hermite count. A
deck refined at its old ``D_hyper`` and ``nu_hyper_m`` therefore also changes
the damping at a fixed physical ``k_perp`` or ``m``, and a convergence test on
it changes two things at once. :func:`rescale_dissipation` returns the
coefficients that give the base grid's rate at every physical ``k_perp`` and
every ``m`` on a refined grid.
"""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class DissipationGrid:
    """The grid and dissipation coefficients that fix the two rates.

    ``kx_min`` and ``ky_min`` are the box wavenumbers ``1 / x0`` and ``1 / y0``,
    ``nx`` and ``ny`` the real-space point counts (the dealiased edge is at index
    ``(n - 1) // 3``), ``nm`` the Hermite count and ``p_hyper_m`` the hypercollision
    exponent. ``p_hyper_kperp`` is the exponent of ``k_perp^2 / k_perp,max^2``.
    """

    nx: int
    ny: int
    kx_min: float
    ky_min: float
    nm: int
    D_hyper: float
    nu_hyper_m: float
    p_hyper_m: float
    p_hyper_kperp: float = 2.0

    def kperp2_max(self) -> float:
        """Square of the largest dealiased ``k_perp`` of the grid."""
        kx = ((self.nx - 1) // 3) * self.kx_min
        ky = ((self.ny - 1) // 3) * self.ky_min
        return kx * kx + ky * ky


def rescale_dissipation(base: DissipationGrid, new: DissipationGrid) -> DissipationGrid:
    """Return ``new`` with ``D_hyper`` and ``nu_hyper_m`` that match ``base``.

    ``new.D_hyper`` and ``new.nu_hyper_m`` are ignored. The exponents are taken
    from ``base``: a rate cannot be held at every ``m`` across two different
    exponents, so a changed ``p_hyper_m`` or ``p_hyper_kperp`` is an error.
    Hyperdiffusion is scaled by ``(kperp2_max_new / kperp2_max_base)^n``; the
    hypercollision coefficient by ``sqrt((M' - 1) / (M - 1)) ((M' - 1) / (M - 1))^p``
    with ``M`` the Hermite count.
    """
    if (new.p_hyper_m, new.p_hyper_kperp) != (base.p_hyper_m, base.p_hyper_kperp):
        raise ValueError(
            "the exponents must equal the base deck's to keep the rate at every k and m; "
            f"base ({base.p_hyper_m}, {base.p_hyper_kperp}), new ({new.p_hyper_m}, {new.p_hyper_kperp})"
        )
    k2_base, k2_new = base.kperp2_max(), new.kperp2_max()
    if min(k2_base, k2_new) <= 0.0:
        raise ValueError(
            "kperp2_max must be positive: a grid needs at least four points per axis"
        )
    d_hyper = base.D_hyper * (k2_new / k2_base) ** base.p_hyper_kperp
    r = max(new.nm - 1, 1) / max(base.nm - 1, 1)
    nu_hyper_m = base.nu_hyper_m * r ** (base.p_hyper_m + 0.5)
    return replace(new, D_hyper=d_hyper, nu_hyper_m=nu_hyper_m)


__all__ = ["DissipationGrid", "rescale_dissipation"]
