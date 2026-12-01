"""Holding the dissipation fixed in physical units across a grid refinement."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gkx.operators.linear.cache_arrays import _build_low_rank_moment_cache_arrays
from gkx.operators.linear.dissipation import hyperdiffusion_contribution
from gkx.operators.linear.params import LinearParams
from gkx.workflows.convergence import DissipationGrid, rescale_dissipation

# The W7-X base deck of the stellarator study: 64 x 64, (4, 8), the box x0 = 21.05, y0 = 21.
_K = 1.0 / 21.05
_BASE = DissipationGrid(64, 64, _K, 1.0 / 21.0, 8, 0.05, 1.0, 4.0)


def _grid(nx: int, ny: int, nm: int = 8) -> DissipationGrid:
    return DissipationGrid(nx, ny, _K, 1.0 / 21.0, nm, 0.0, 0.0, 4.0)


@pytest.mark.parametrize(
    ("nx", "ny", "nm", "d_hyper", "nu_hyper_m"),
    [
        (128, 64, 8, 0.3125, 1.0),  # one kx doubling: (5.0 / 2.0)^2 times 0.05
        (128, 128, 8, 0.8, 1.0),
        (256, 128, 8, 5.0, 1.0),
        (128, 256, 8, 5.0, 1.0),
        (64, 64, 12, 0.05, 7.64),  # (4, 8) to (6, 12): (11 / 7)^4.5
    ],
)
def test_coefficients_equal_the_hand_scaling(nx, ny, nm, d_hyper, nu_hyper_m) -> None:
    # The hand values round k_perp,max (the dealiased edge is 0.998 and 1.995 times the
    # nominal 1 and 2), so D agrees to 5%; the exact 128 x 256 value is 5.21.
    out = rescale_dissipation(_BASE, _grid(nx, ny, nm))
    assert out.D_hyper == pytest.approx(d_hyper, rel=5e-2)
    assert out.nu_hyper_m == pytest.approx(nu_hyper_m, rel=2e-3)
    assert (out.nx, out.ny, out.nm) == (nx, ny, nm)


def _hyperdiffusion_rate(g: DissipationGrid, kx_index: int, ky_index: int) -> float:
    """Rate of the kernel on the mode ``(kx_index, ky_index)`` of a grid of ``g``."""
    kx = jnp.asarray(np.arange(g.nx) * g.kx_min)
    ky = jnp.asarray(np.arange(g.ny) * g.ky_min)
    G = jnp.ones((1, 1, 1, g.ny, g.nx, 1), jnp.complex128)
    out = hyperdiffusion_contribution(
        G,
        kx=kx,
        ky=ky,
        dealias_mask=jnp.ones((g.ny, g.nx), bool),
        D_hyper=jnp.asarray(g.D_hyper),
        p_hyper_kperp=jnp.asarray(g.p_hyper_kperp),
        weight=jnp.asarray(1.0),
    )
    return -float(out[0, 0, 0, ky_index, kx_index, 0].real)


def test_hyperdiffusion_rate_is_the_same_at_a_fixed_physical_k() -> None:
    base = DissipationGrid(13, 13, 0.1, 0.1, 8, 0.4, 1.0, 4.0)
    new = rescale_dissipation(base, DissipationGrid(25, 13, 0.1, 0.1, 8, 0.0, 0.0, 4.0))
    mode = (2, 3)  # (kx, ky) in box units, present on both grids
    kept = _hyperdiffusion_rate(new, *mode)
    assert kept == pytest.approx(
        _hyperdiffusion_rate(base, *mode),
        rel=1e-12 if jax.config.jax_enable_x64 else 1e-5,
    )
    unscaled = _hyperdiffusion_rate(replace_d(new, base.D_hyper), *mode)
    # without the rescale the rate falls by (kperp2_max_base / kperp2_max_new)^2
    assert unscaled / kept == pytest.approx((base.kperp2_max() / new.kperp2_max()) ** 2)


def replace_d(g: DissipationGrid, d: float) -> DissipationGrid:
    return DissipationGrid(
        g.nx, g.ny, g.kx_min, g.ky_min, g.nm, d, g.nu_hyper_m, g.p_hyper_m
    )


def _hypercollision_rate(g: DissipationGrid) -> np.ndarray:
    """Rate per Hermite index m, without the common factor 2.3 v_t |k_z|."""
    cache = _build_low_rank_moment_cache_arrays(
        1, g.nm, LinearParams(p_hyper_m=g.p_hyper_m), jnp.float64
    )
    shape = np.asarray(cache["m_pow"]).reshape(-1)
    return g.nu_hyper_m * float(cache["m_norm_kz_factor"]) * shape


def test_hypercollision_rate_is_the_same_at_every_shared_m() -> None:
    new = rescale_dissipation(_BASE, _grid(64, 64, 12))
    old_rate, new_rate = _hypercollision_rate(_BASE), _hypercollision_rate(new)
    np.testing.assert_allclose(new_rate[:8], old_rate, rtol=1e-6)
    # the unscaled coefficient is not the same rate: the check can fail
    assert not np.allclose(
        _hypercollision_rate(replace_nu(new, 1.0))[3:8], old_rate[3:8], rtol=0.1
    )


def replace_nu(g: DissipationGrid, nu: float) -> DissipationGrid:
    return DissipationGrid(
        g.nx, g.ny, g.kx_min, g.ky_min, g.nm, g.D_hyper, nu, g.p_hyper_m
    )


def test_same_grid_is_the_identity_and_refinements_compose() -> None:
    same = rescale_dissipation(_BASE, _grid(64, 64))
    assert (same.D_hyper, same.nu_hyper_m) == (_BASE.D_hyper, _BASE.nu_hyper_m)
    mid = rescale_dissipation(_BASE, _grid(128, 64, 12))
    two_steps = rescale_dissipation(mid, _grid(128, 256, 6))
    one_step = rescale_dissipation(_BASE, _grid(128, 256, 6))
    assert two_steps.D_hyper == pytest.approx(one_step.D_hyper, rel=1e-12)
    assert two_steps.nu_hyper_m == pytest.approx(one_step.nu_hyper_m, rel=1e-12)


def test_changed_exponent_and_degenerate_grid_are_refused() -> None:
    with pytest.raises(ValueError, match="exponents"):
        rescale_dissipation(_BASE, DissipationGrid(128, 128, _K, _K, 8, 0, 0, 2.0))
    with pytest.raises(ValueError, match="exponents"):
        rescale_dissipation(_BASE, DissipationGrid(128, 128, _K, _K, 8, 0, 0, 4.0, 4.0))
    with pytest.raises(ValueError, match="positive"):
        rescale_dissipation(_BASE, DissipationGrid(2, 2, _K, _K, 8, 0, 0, 4.0))
