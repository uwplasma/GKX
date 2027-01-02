"""ExB bracket and secondary-instability tests."""

from __future__ import annotations


from gkx.config import GridConfig
from gkx.config import InitializationConfig, TimeConfig
from gkx.core_grid import build_spectral_grid, real_fft_mesh, real_fft_ordered_kx
from gkx.core_ky_layout import kept_block, kept_rows, ky_row_weights
from gkx.core_velocity import (
    _laguerre_bpar_correction,
    _laguerre_bpar_correction_precomputed,
    _laguerre_j0_field,
    _laguerre_j0_field_precomputed,
    _laguerre_to_grid,
    _laguerre_to_spectral,
)
from gkx.core_velocity import bessel_j0, bessel_j1, laguerre_transform
from gkx.operators.nonlinear.brackets import (
    _apply_mask_xy,
    _broadcast_grid,
    _broadcast_mask,
    _broadcast_to_G,
    _spectral_bracket,
    _spectral_bracket_multi_real_fft,
    _stack_fields,
)
from support.helpers import by_precision
from scripts.checks._gates.validation_gates import (
    _spectral_bracket_multi,
)
from gkx.operators.nonlinear.projection import advance_shearing_coordinates
from gkx.terms import nonlinear as nonlinear_terms_module
from gkx.terms.nonlinear import (
    _apply_flutter,
    nonlinear_em_contribution,
)
from scripts.checks._gates.validation_gates import (
    exb_nonlinear_contribution,
)
from gkx.config import (
    RuntimeConfig,
    RuntimeSpeciesConfig,
)
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pathlib import Path


def test_nonlinear_em_contribution_masks_nonlaguerre_fields_once(monkeypatch):
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    G = jnp.ones(
        (1, 1, 1, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    )
    phi = jnp.ones((grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64)
    calls: list[tuple[int, ...]] = []

    def _fake_apply_mask(field, mask):
        calls.append(tuple(field.shape))
        return field

    def _fake_spectral_bracket(G_arg, chi_arg, **kwargs):
        return jnp.zeros_like(G_arg)

    monkeypatch.setattr(nonlinear_terms_module, "_apply_mask_xy", _fake_apply_mask)
    monkeypatch.setattr(
        nonlinear_terms_module, "_spectral_bracket", _fake_spectral_bracket
    )

    out = nonlinear_terms_module.nonlinear_em_contribution(
        G,
        phi=phi,
        apar=None,
        bpar=None,
        Jl=jnp.ones((1, 1, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.float32),
        JlB=jnp.ones(
            (1, 1, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.float32
        ),
        tz=jnp.asarray([1.0]),
        vth=jnp.asarray([1.0]),
        sqrt_m=jnp.ones((1, 1, 1, 1, 1), dtype=jnp.float32),
        sqrt_m_p1=jnp.ones((1, 1, 1, 1, 1), dtype=jnp.float32),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=0.0,
        laguerre_to_grid=None,
        laguerre_to_spectral=None,
        laguerre_roots=None,
        b=None,
    )

    assert out.shape == G.shape
    assert calls == [tuple(phi.shape)]


def _expand_hermitian(pos: np.ndarray, ny_full: int) -> np.ndarray:
    """Expand rFFT-unique ky rows into full Hermitian spectrum."""
    nyc = ny_full // 2 + 1
    if nyc <= 2:
        return pos
    neg_hi = nyc - 1 if (ny_full % 2 == 0) else nyc
    neg = np.conj(pos[..., 1:neg_hi, :, :])
    neg = neg[..., ::-1, :, :]
    nx = pos.shape[-2]
    if nx > 1:
        kx_neg = np.concatenate(([0], np.arange(nx - 1, 0, -1)))
        neg = neg[..., kx_neg, :]
    return np.concatenate([pos, neg], axis=-3)


def test_exb_bracket_zero_mean_mode():
    grid = build_spectral_grid(
        GridConfig(Nx=8, Ny=8, Nz=4, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(0)
    G_real = rng.normal(size=(1, 2, 3, grid.ky.size, grid.kx.size, grid.z.size))
    phi_real = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size))
    G = np.fft.fft2(G_real, axes=(-3, -2))
    phi = np.fft.fft2(phi_real, axes=(0, 1))
    dG = exb_nonlinear_contribution(
        jnp.asarray(G),
        phi=jnp.asarray(phi),
        dealias_mask=grid.dealias_mask,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        weight=jnp.asarray(1.0),
    )
    mean_mode = np.asarray(dG[..., 0, 0, :])
    assert np.max(np.abs(mean_mode)) < 1.0e-3


def test_exb_bracket_matches_finite_difference():
    grid = build_spectral_grid(
        GridConfig(Nx=8, Ny=8, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    phi_hat = np.zeros((grid.ky.size, grid.kx.size, grid.z.size), dtype=np.complex128)
    G_hat = np.zeros_like(phi_hat)
    phi_hat[1, 2, 0] = 1.0
    phi_hat[-1, -2, 0] = 1.0
    G_hat[2, 1, 0] = 0.5
    G_hat[-2, -1, 0] = 0.5
    kx = np.asarray(grid.kx_grid)
    ky = np.asarray(grid.ky_grid)
    Nxy = grid.kx.size * grid.ky.size
    dphi_dx = np.fft.ifft2(1j * kx * phi_hat[:, :, 0]) * Nxy
    dphi_dy = np.fft.ifft2(1j * ky * phi_hat[:, :, 0]) * Nxy
    dG_dx = np.fft.ifft2(1j * kx * G_hat[:, :, 0]) * Nxy
    dG_dy = np.fft.ifft2(1j * ky * G_hat[:, :, 0]) * Nxy
    bracket = dG_dx * dphi_dy - dG_dy * dphi_dx
    bracket_ref = np.fft.fft2(bracket) / Nxy
    bracket_spec = exb_nonlinear_contribution(
        jnp.asarray(G_hat[None, None, None, ...]),
        phi=jnp.asarray(phi_hat),
        dealias_mask=jnp.ones_like(grid.dealias_mask),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        weight=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    bracket_spec_hat = np.asarray(bracket_spec[0, 0, 0, :, :, 0])
    assert np.max(np.abs(bracket_spec_hat - bracket_ref)) < 5.0e-6


def test_spectral_bracket_is_antisymmetric_for_periodic_fields():
    grid = build_spectral_grid(
        GridConfig(Nx=8, Ny=8, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    x = np.arange(grid.kx.size) * 2.0 * np.pi / grid.kx.size
    y = np.arange(grid.ky.size) * 2.0 * np.pi / grid.ky.size
    Y, X = np.meshgrid(y, x, indexing="ij")
    f = np.sin(X + 2.0 * Y) + 0.3 * np.cos(2.0 * X - Y)
    g = np.cos(2.0 * X + Y) - 0.2 * np.sin(X - Y)
    nxy = grid.kx.size * grid.ky.size
    f_hat = (np.fft.fft2(f) / nxy)[:, :, None]
    g_hat = (np.fft.fft2(g) / nxy)[:, :, None]
    full_mask = jnp.ones_like(grid.dealias_mask)

    bracket_fg = _spectral_bracket(
        jnp.asarray(f_hat[None, None, None, ...]),
        jnp.asarray(g_hat),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=full_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    bracket_gf = _spectral_bracket(
        jnp.asarray(g_hat[None, None, None, ...]),
        jnp.asarray(f_hat),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=full_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )

    np.testing.assert_allclose(np.asarray(bracket_fg + bracket_gf), 0.0, atol=1.0e-6)


def test_exb_bracket_free_energy_inner_product_vanishes_for_periodic_scalar():
    grid = build_spectral_grid(
        GridConfig(Nx=8, Ny=8, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    x = np.arange(grid.kx.size) * 2.0 * np.pi / grid.kx.size
    y = np.arange(grid.ky.size) * 2.0 * np.pi / grid.ky.size
    Y, X = np.meshgrid(y, x, indexing="ij")
    G_real = np.sin(X + 2.0 * Y) + 0.3 * np.cos(2.0 * X - Y)
    phi_real = np.cos(2.0 * X + Y) - 0.2 * np.sin(X - Y)
    nxy = grid.kx.size * grid.ky.size
    G_hat = (np.fft.fft2(G_real) / nxy)[:, :, None]
    phi_hat = (np.fft.fft2(phi_real) / nxy)[:, :, None]
    full_mask = jnp.ones_like(grid.dealias_mask)

    dG_hat = exb_nonlinear_contribution(
        jnp.asarray(G_hat[None, None, None, ...]),
        phi=jnp.asarray(phi_hat),
        dealias_mask=full_mask,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        weight=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    dG_real = np.fft.ifft2(np.asarray(dG_hat[0, 0, 0, :, :, 0])) * nxy
    free_energy_rate = np.mean(np.real(np.conj(G_real) * dG_real))

    assert np.max(np.abs(dG_real)) > 1.0
    assert abs(float(free_energy_rate)) < 1.0e-6


def test_apar_flutter_hermite_ladder():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(3)
    G = rng.normal(
        size=(1, 1, 3, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(1, 1, 3, grid.ky.size, grid.kx.size, grid.z.size))
    apar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    Jl = jnp.ones((1, 1, grid.ky.size, grid.kx.size, grid.z.size))
    JlB = jnp.ones_like(Jl)
    vth = jnp.asarray([1.2])
    sqrt_m = jnp.sqrt(jnp.arange(3, dtype=jnp.float32))[None, :, None, None, None]
    sqrt_m_p1 = jnp.sqrt(jnp.arange(1, 4, dtype=jnp.float32))[None, :, None, None, None]

    apar_masked = _apply_mask_xy(jnp.asarray(apar), grid.dealias_mask)
    bracket_apar = _spectral_bracket(
        jnp.asarray(G),
        Jl * apar_masked[None, None, ...],
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
    )
    flutter_expected = _apply_flutter(bracket_apar, vth, sqrt_m, sqrt_m_p1)

    dG = nonlinear_em_contribution(
        jnp.asarray(G),
        phi=jnp.zeros_like(jnp.asarray(apar)),
        apar=apar_masked,
        bpar=None,
        Jl=Jl,
        JlB=JlB,
        tz=jnp.asarray([1.0]),
        vth=vth,
        sqrt_m=sqrt_m,
        sqrt_m_p1=sqrt_m_p1,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=1.0,
        bpar_weight=1.0,
    )
    error = np.max(np.abs(np.asarray(dG - flutter_expected)))
    assert error < by_precision(1.0e-6, 2.0e-5)  # float32: |dG| ~ 30, so ~5 ulp


def test_apar_flutter_no_wrap_boundary():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    Nm = 4
    bracket = jnp.zeros(
        (1, 1, Nm, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex64
    )
    bracket = bracket.at[:, :, -1, 0, 0, 0].set(1.0 + 0.0j)
    sqrt_m = jnp.sqrt(jnp.arange(Nm, dtype=jnp.float32))[None, :, None, None, None]
    sqrt_m_p1 = jnp.sqrt(jnp.arange(1, Nm + 1, dtype=jnp.float32))[
        None, :, None, None, None
    ]
    flutter = _apply_flutter(bracket, jnp.asarray([1.0]), sqrt_m, sqrt_m_p1)
    flutter_np = np.asarray(flutter)
    assert np.allclose(flutter_np[:, :, 0, 0, 0, 0], 0.0)
    assert np.allclose(flutter_np[:, :, -1, 0, 0, 0], 0.0)
    expected = -np.sqrt(Nm - 1)
    assert np.allclose(flutter_np[:, :, -2, 0, 0, 0], expected)


def test_em_weights_are_toggles():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(5)
    G = rng.normal(
        size=(1, 1, 3, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(1, 1, 3, grid.ky.size, grid.kx.size, grid.z.size))
    apar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    bpar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    Jl = jnp.ones((1, 1, grid.ky.size, grid.kx.size, grid.z.size))
    JlB = jnp.ones_like(Jl)
    common = dict(
        phi=jnp.zeros_like(jnp.asarray(apar)),
        apar=jnp.asarray(apar),
        bpar=jnp.asarray(bpar),
        Jl=Jl,
        JlB=JlB,
        tz=jnp.asarray([1.0]),
        vth=jnp.asarray([1.0]),
        sqrt_m=jnp.sqrt(jnp.arange(3, dtype=jnp.float32))[None, :, None, None, None],
        sqrt_m_p1=jnp.sqrt(jnp.arange(1, 4, dtype=jnp.float32))[
            None, :, None, None, None
        ],
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
    )
    dG_on = nonlinear_em_contribution(
        jnp.asarray(G),
        apar_weight=1.0,
        bpar_weight=1.0,
        weight=jnp.asarray(1.0),
        **common,
    )
    dG_off = nonlinear_em_contribution(
        jnp.asarray(G),
        apar_weight=1.0,
        bpar_weight=1.0,
        weight=jnp.asarray(0.0),
        **common,
    )
    assert np.max(np.abs(np.asarray(dG_off))) < 1.0e-8
    assert np.max(np.abs(np.asarray(dG_on))) > 0.0


@pytest.mark.parametrize(("ny_config", "seed"), [(8, 42), (7, 321)])
def test_compressed_real_fft_bracket_match(ny_config: int, seed: int) -> None:
    """Even and odd Ny: the half-spectrum bracket equals the full-FFT reference."""

    grid = build_spectral_grid(
        GridConfig(Nx=6, Ny=ny_config, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    ny = grid.ky.size
    nx = grid.kx.size
    nyc = ny // 2 + 1
    rng = np.random.default_rng(seed)
    G_nyc = rng.normal(size=(1, 1, 1, nyc, nx, grid.z.size)) + 1j * rng.normal(
        size=(1, 1, 1, nyc, nx, grid.z.size)
    )
    phi_nyc = rng.normal(size=(nyc, nx, grid.z.size)) + 1j * rng.normal(
        size=(nyc, nx, grid.z.size)
    )

    G_full = _expand_hermitian(G_nyc, ny)
    phi_full = _expand_hermitian(phi_nyc[None, ...], ny)[0]

    bracket_hat = _spectral_bracket(
        jnp.asarray(G_full),
        jnp.asarray(phi_full),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=True,
    )

    Nxy = nx * ny
    _, _, kx_nyc, ky_nyc = real_fft_mesh(grid.kx_grid, grid.ky_grid)
    kx_b = kx_nyc[None, None, None, :, :, None]
    ky_b = ky_nyc[None, None, None, :, :, None]
    kx_c = kx_nyc[None, None, :, :, None]
    ky_c = ky_nyc[None, None, :, :, None]

    dG_dx = np.fft.irfft2(1j * kx_b * G_nyc, s=(nx, ny), axes=(-2, -3)) * Nxy
    dG_dy = np.fft.irfft2(1j * ky_b * G_nyc, s=(nx, ny), axes=(-2, -3)) * Nxy
    dphi_dx = np.fft.irfft2(1j * kx_c * phi_nyc, s=(nx, ny), axes=(-2, -3)) * Nxy
    dphi_dy = np.fft.irfft2(1j * ky_c * phi_nyc, s=(nx, ny), axes=(-2, -3)) * Nxy
    bracket = dG_dx * dphi_dy[:, :, None, ...] - dG_dy * dphi_dx[:, :, None, ...]
    bracket_hat_nyc = np.fft.rfft2(bracket, axes=(-2, -3)) / Nxy
    mask_nyc = np.asarray(grid.dealias_mask)[:nyc, :]
    bracket_hat_nyc = bracket_hat_nyc * mask_nyc[None, None, None, :, :, None]
    bracket_hat_ref = _expand_hermitian(bracket_hat_nyc, ny)

    assert np.allclose(
        np.asarray(bracket_hat),
        bracket_hat_ref,
        rtol=1.0e-4,
        atol=2.0e-5,
    )


def test_compressed_real_fft_toggle_matches_full_fft_for_hermitian():
    # The subject is the agreement between the two bracket routes, so the grid
    # has to carry the two-sided ky axis the full-FFT route reads.
    grid = build_spectral_grid(
        GridConfig(Nx=6, Ny=8, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi, ky_layout="full")
    )
    ny = grid.ky.size
    nx = grid.kx.size
    rng = np.random.default_rng(123)
    normalization = float(ny * nx)
    G_full = (
        np.fft.fft2(
            rng.normal(size=(1, 1, 1, ny, nx, grid.z.size)),
            axes=(-3, -2),
        )
        / normalization
    )
    chi_full = (
        np.fft.fft2(
            rng.normal(size=(ny, nx, grid.z.size)),
            axes=(-3, -2),
        )
        / normalization
    )
    mask = np.asarray(grid.dealias_mask)
    G_full *= mask[None, None, None, :, :, None]
    chi_full *= mask[:, :, None]

    bracket_compressed = _spectral_bracket(
        jnp.asarray(G_full),
        jnp.asarray(chi_full),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=True,
    )
    bracket_full = _spectral_bracket(
        jnp.asarray(G_full),
        jnp.asarray(chi_full),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    np.testing.assert_allclose(
        bracket_compressed, bracket_full, rtol=2.0e-5, atol=2.0e-6
    )

    # At an integer radial shift the residual phase is unity. Both
    # representations must therefore produce the same post-remap bracket.
    state_update = advance_shearing_coordinates(
        jnp.asarray(G_full),
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=1.0,
        previous_time=0.0,
        time=1.0,
        dealias_mask=grid.dealias_mask,
    )
    field_update = advance_shearing_coordinates(
        jnp.asarray(chi_full),
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=1.0,
        previous_time=0.0,
        time=1.0,
        dealias_mask=grid.dealias_mask,
    )
    np.testing.assert_allclose(state_update.phase, 1.0, atol=2.0e-6)
    bracket_remapped_compressed = _spectral_bracket(
        state_update.state,
        field_update.state,
        kx_grid=state_update.effective_kx,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=True,
    )
    bracket_remapped_full = _spectral_bracket(
        state_update.state,
        field_update.state,
        kx_grid=state_update.effective_kx,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        radial_phase=state_update.phase,
        compressed_real_fft=False,
    )
    np.testing.assert_allclose(
        bracket_remapped_compressed,
        bracket_remapped_full,
        rtol=2.0e-5,
        atol=2.0e-6,
    )

    # At a fractional shift, the full kernel carries the residual radial phase
    # explicitly. The compressed kernel evaluates the equivalent canonical
    # shearing-coordinate bracket with the base radial wavenumbers.
    state_fractional = advance_shearing_coordinates(
        jnp.asarray(G_full),
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=1.0,
        previous_time=0.0,
        time=0.23,
        dealias_mask=grid.dealias_mask,
    )
    field_fractional = advance_shearing_coordinates(
        jnp.asarray(chi_full),
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=1.0,
        previous_time=0.0,
        time=0.23,
        dealias_mask=grid.dealias_mask,
    )
    assert float(jnp.max(jnp.abs(state_fractional.phase - 1.0))) > 0.1
    bracket_fractional_full = _spectral_bracket(
        state_fractional.state,
        field_fractional.state,
        kx_grid=state_fractional.effective_kx,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        radial_phase=state_fractional.phase,
        compressed_real_fft=False,
    )
    bracket_fractional_compressed = _spectral_bracket(
        state_fractional.state,
        field_fractional.state,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=True,
    )
    np.testing.assert_allclose(
        bracket_fractional_compressed,
        bracket_fractional_full,
        rtol=2.0e-5,
        atol=2.0e-6,
    )

    def bracket_norm(scale):
        bracket = _spectral_bracket(
            scale * state_fractional.state,
            field_fractional.state,
            kx_grid=state_fractional.effective_kx,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=jnp.asarray(1.0),
            radial_phase=state_fractional.phase,
            compressed_real_fft=True,
        )
        return jnp.real(jnp.vdot(bracket, bracket))

    scale = jnp.asarray(1.0, dtype=jnp.float32)
    _, tangent = jax.jvp(bracket_norm, (scale,), (jnp.ones_like(scale),))
    step = jnp.asarray(1.0e-3, dtype=scale.dtype)
    finite_difference = (bracket_norm(scale + step) - bracket_norm(scale - step)) / (
        2.0 * step
    )
    np.testing.assert_allclose(tangent, finite_difference, rtol=2.0e-4)


def test_full_fft_shearing_phase_preserves_poisson_bracket_coordinates():
    # This pins the shearing phase inside the full-FFT bracket, which is defined
    # only on the two-sided ky axis, so the grid declares that layout.
    grid = build_spectral_grid(
        GridConfig(Nx=6, Ny=6, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi, ky_layout="full")
    )
    rng = np.random.default_rng(401)
    G = rng.normal(size=(1, 1, 1, 6, 6, 1)) + 1j * rng.normal(size=(1, 1, 1, 6, 6, 1))
    chi = rng.normal(size=(6, 6, 1)) + 1j * rng.normal(size=(6, 6, 1))
    mask = np.asarray(grid.dealias_mask)
    G *= mask[None, None, None, :, :, None]
    chi *= mask[:, :, None]

    reference = _spectral_bracket(
        jnp.asarray(G),
        jnp.asarray(chi),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    radial_x = 2.0 * jnp.pi * grid.x0 * jnp.arange(6) / 6.0
    shear_displacement = jnp.asarray(0.23)
    residual_kx = -grid.ky * shear_displacement
    phase = jnp.exp(1j * residual_kx[:, None] * radial_x[None, :])
    effective_kx = grid.kx_grid + residual_kx[:, None]
    sheared = _spectral_bracket(
        jnp.asarray(G),
        jnp.asarray(chi),
        kx_grid=effective_kx,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        radial_phase=phase,
        compressed_real_fft=False,
    )
    np.testing.assert_allclose(sheared, reference, rtol=2.0e-5, atol=2.0e-5)

    with pytest.raises(ValueError, match="radial_phase must have shape"):
        _spectral_bracket(
            jnp.asarray(G),
            jnp.asarray(chi),
            kx_grid=effective_kx,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=jnp.asarray(1.0),
            radial_phase=phase[:, :-1],
            compressed_real_fft=True,
        )


def test_compressed_real_fft_bracket_preserves_full_hermitian_symmetry():
    grid = build_spectral_grid(
        GridConfig(Nx=6, Ny=8, Nz=2, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    ny = grid.ky.size
    nx = grid.kx.size
    nyc = ny // 2 + 1
    rng = np.random.default_rng(7)
    G_nyc = rng.normal(size=(1, 1, 2, nyc, nx, grid.z.size)) + 1j * rng.normal(
        size=(1, 1, 2, nyc, nx, grid.z.size)
    )
    phi_nyc = rng.normal(size=(nyc, nx, grid.z.size)) + 1j * rng.normal(
        size=(nyc, nx, grid.z.size)
    )
    G_full = _expand_hermitian(G_nyc, ny)
    phi_full = _expand_hermitian(phi_nyc[None, ...], ny)[0]

    bracket_hat = np.asarray(
        _spectral_bracket(
            jnp.asarray(G_full),
            jnp.asarray(phi_full),
            kx_grid=grid.kx_grid,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=jnp.asarray(1.0),
            compressed_real_fft=True,
        )
    )

    neg_hi = nyc - 1 if (ny % 2 == 0) else nyc
    kx_neg = np.concatenate(([0], np.arange(nx - 1, 0, -1)))
    neg_ref = np.conj(bracket_hat[..., 1:neg_hi, :, :])[..., ::-1, :, :]
    neg_ref = neg_ref[..., kx_neg, :]
    assert np.allclose(bracket_hat[..., nyc:, :, :], neg_ref, rtol=1.0e-6, atol=1.0e-6)


@pytest.mark.parametrize("ny", (8, 9))
@pytest.mark.parametrize("compact", (False, True))
def test_half_layout_bracket_matches_real_transforms_and_conserves_free_energy(
    ny, compact
):
    """The paired-gradient kernel equals the separate real transforms.

    The state is dealiased, as the evolved one always is, and the check runs
    through the summed multi-field path so the shared forward transform is
    covered too.  The free-energy rate ``<G*, {G, chi}>`` of the bracket of a
    distribution with a field vanishes, which is checked on the half-spectrum
    with the row weights that reconstruct the two-sided sum.
    """

    nx, nz = 12, 3
    grid = build_spectral_grid(
        GridConfig(Nx=nx, Ny=ny, Nz=nz, Lx=2.0 * np.pi, Ly=2.0 * np.pi),
        ky_layout="half",
    )
    nyc = ny // 2 + 1
    mask = np.asarray(grid.dealias_mask)[:, :, None]
    rng = np.random.default_rng(5)

    def spectrum(*lead):
        shape = (*lead, nyc, nx, nz)
        field = rng.normal(size=shape) + 1j * rng.normal(size=shape)
        return field * mask  # dealiased modes only

    G, chi = spectrum(1, 2, 3), np.stack([spectrum(1, 2, 1), spectrum(1, 2, 1)])
    kwargs = dict(
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        ny_full=ny,
    )
    kx_nyc = np.asarray(real_fft_ordered_kx(grid.kx_grid))[None, :, None]
    ky_nyc = np.asarray(grid.ky_grid)[:, :1, None]

    def gradient(f):
        return tuple(
            np.fft.irfft2(1j * k * f, s=(nx, ny), axes=(-2, -3)) * nx * ny
            for k in (kx_nyc, ky_nyc)
        )

    dG_dx, dG_dy = gradient(G)
    products = [
        dG_dx * dchi_dy - dG_dy * dchi_dx
        for dchi_dx, dchi_dy in (gradient(c) for c in chi)
    ]
    reference = np.fft.rfft2(products[0] - 2.0 * products[1], axes=(-2, -3)) / (nx * ny)
    reference = reference * mask
    weights = np.asarray(ky_row_weights(ny))[:, None, None]
    if compact:
        rows, nkx = kept_rows(ny), 1 + 2 * ((nx - 1) // 3)
        G = kept_block(G, rows=rows, nkx=nkx)
        chi = kept_block(chi, rows=rows, nkx=nkx)
        reference = kept_block(reference, rows=rows, nkx=nkx)
        weights = weights[:rows]
        for name in ("kx_grid", "ky_grid", "dealias_mask"):
            kwargs[name] = kept_block(kwargs[name], rows=rows, nkx=nkx, axis=0)
        kwargs["nx_full"] = nx

    @jax.jit
    def combined(g, fields):
        return _spectral_bracket_multi_real_fft(
            g,
            fields,
            combine=lambda products: products[0] - 2.0 * products[1],
            **kwargs,
        )

    got = combined(jnp.asarray(G), jnp.asarray(chi))
    scale = np.max(np.abs(reference))
    tol = 1.0e-11 if got.dtype == jnp.complex128 else 2.0e-5
    assert scale > 0.0
    np.testing.assert_allclose(np.asarray(got), reference, rtol=0.0, atol=tol * scale)

    # The bracket is linear in each operand, so its derivative is exact.
    primals = (jnp.asarray(G), jnp.asarray(chi))
    tangents = (primals[0][:, ::-1], primals[1][::-1])
    _, derivative = jax.jvp(combined, primals, tangents)
    expected = combined(tangents[0], primals[1]) + combined(primals[0], tangents[1])
    size = jnp.max(jnp.abs(expected))
    np.testing.assert_allclose(derivative, expected, rtol=0.0, atol=tol * size)
    # The reverse derivative gives the same inner product as the forward one.
    pulled = jax.vjp(combined, *primals)[1](got)
    backward = sum(jnp.sum(p * t).real for p, t in zip(pulled, tangents, strict=True))
    forward = jnp.sum(got * derivative).real
    bound = jnp.sum(jnp.abs(got) * jnp.abs(derivative))
    assert abs(backward - forward) < tol * bound

    rate = jax.jit(lambda g, field: _spectral_bracket(g, field, **kwargs))(
        jnp.asarray(G), jnp.asarray(chi[0])
    )
    free_energy_rate = np.sum(weights * np.real(np.conj(G) * np.asarray(rate)))
    assert abs(free_energy_rate) < tol * np.sum(
        weights * np.abs(np.conj(G) * np.asarray(rate))
    )


def test_bpar_contributes_to_chi():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(4)
    G = rng.normal(
        size=(1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size))
    phi = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    bpar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    Jl = jnp.ones((1, 1, grid.ky.size, grid.kx.size, grid.z.size))
    JlB = 2.0 * jnp.ones_like(Jl)
    phi_masked = _apply_mask_xy(jnp.asarray(phi), grid.dealias_mask)
    bpar_masked = _apply_mask_xy(jnp.asarray(bpar), grid.dealias_mask)
    chi = Jl * phi_masked[None, None, ...] + JlB * bpar_masked[None, None, ...]
    bracket_expected = _spectral_bracket(
        jnp.asarray(G),
        chi,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
    )
    dG = nonlinear_em_contribution(
        jnp.asarray(G),
        phi=phi_masked,
        apar=None,
        bpar=bpar_masked,
        Jl=Jl,
        JlB=JlB,
        tz=jnp.asarray([1.0]),
        vth=jnp.asarray([1.0]),
        sqrt_m=jnp.sqrt(jnp.arange(2, dtype=jnp.float32))[None, :, None, None, None],
        sqrt_m_p1=jnp.sqrt(jnp.arange(1, 3, dtype=jnp.float32))[
            None, :, None, None, None
        ],
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=1.0,
        bpar_weight=1.0,
    )
    assert np.max(np.abs(np.asarray(dG - bracket_expected))) < 1.0e-5


@pytest.mark.parametrize(
    "batch", [(1, 2, 3), (2, 1, 3), (2, 2, 1), (2, 2, 3), (1, 1, 1)]
)
def test_real_fft_singleton_batch_axes_preserve_bracket_and_vjp(batch):
    """Reshape optimization preserves broadcast outputs and both operand adjoints."""
    from gkx.operators.nonlinear.brackets import (
        _spectral_bracket_real_fft_core,
        _spectral_bracket_multi_real_fft,
    )

    with jax.enable_x64():
        grid = build_spectral_grid(GridConfig(Nx=8, Ny=8, Nz=4))
        shape = (grid.ky.size, grid.kx.size, grid.z.size)
        rng = np.random.default_rng(31)
        state = jnp.asarray(rng.normal(size=batch + shape), dtype=jnp.complex128)
        fields = jnp.asarray(
            rng.normal(size=(3, batch[0], batch[1], 1) + shape), dtype=jnp.complex128
        )
        kwargs = dict(
            kx_grid=grid.kx_grid,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=1.0,
        )

        def original(g, c):
            return _spectral_bracket_real_fft_core(g, c, multiple_fields=True, **kwargs)

        def reduced(g, c):
            return _spectral_bracket_multi_real_fft(g, c, **kwargs)

        reference, pullback = jax.vjp(original, state, fields)
        actual, reduced_pullback = jax.vjp(reduced, state, fields)
        assert actual.shape == (3,) + state.shape
        np.testing.assert_allclose(actual, reference, rtol=2e-13, atol=2e-13)
        cotangent = jnp.asarray(
            rng.normal(size=actual.shape) + 1j * rng.normal(size=actual.shape),
            dtype=actual.dtype,
        )
        for got, expected in zip(
            reduced_pullback(cotangent), pullback(cotangent), strict=True
        ):
            np.testing.assert_allclose(got, expected, rtol=2e-13, atol=2e-13)

        # One forward FFT of the summed products: value and both adjoints.
        one_fft = lambda g, c: _spectral_bracket_multi_real_fft(  # noqa: E731
            g, c, combine=lambda p: p.sum(0), **kwargs
        )
        summed = lambda g, c: original(g, c).sum(0)  # noqa: E731
        (got_sum, got_pull), (ref_sum, ref_pull) = (
            jax.vjp(f, state, fields) for f in (one_fft, summed)
        )
        np.testing.assert_allclose(got_sum, ref_sum, rtol=2e-13, atol=2e-13)
        for got, expected in zip(
            got_pull(cotangent[0]), ref_pull(cotangent[0]), strict=True
        ):
            np.testing.assert_allclose(got, expected, rtol=2e-13, atol=2e-13)


def test_bracket_multi_matches_separate():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(11)
    G = rng.normal(
        size=(1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(1, 1, 2, grid.ky.size, grid.kx.size, grid.z.size))
    phi = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    bpar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    Jl = jnp.ones((1, 1, grid.ky.size, grid.kx.size, grid.z.size))
    JlB = 2.0 * jnp.ones_like(Jl)
    chi_phi = Jl * phi[None, None, ...]
    chi_bpar = JlB * bpar[None, None, ...]
    chi_stack = _stack_fields(
        jnp.asarray(G), [jnp.asarray(chi_phi), jnp.asarray(chi_bpar)]
    )
    brackets = _spectral_bracket_multi(
        jnp.asarray(G),
        chi_stack,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    bracket_phi = _spectral_bracket(
        jnp.asarray(G),
        jnp.asarray(chi_phi),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    bracket_bpar = _spectral_bracket(
        jnp.asarray(G),
        jnp.asarray(chi_bpar),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    assert np.allclose(
        np.asarray(brackets[0]), np.asarray(bracket_phi), rtol=1.0e-6, atol=1.0e-6
    )
    assert np.allclose(
        np.asarray(brackets[1]), np.asarray(bracket_bpar), rtol=1.0e-6, atol=1.0e-6
    )


def test_single_field_bracket_fast_path_matches_multi_reference():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=6, Nz=2, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(41)
    G = rng.normal(
        size=(1, 2, 3, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(1, 2, 3, grid.ky.size, grid.kx.size, grid.z.size))
    chi = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    chi_stack = _stack_fields(jnp.asarray(G), [jnp.asarray(chi)])

    for compressed_real_fft in (False, True):
        single = _spectral_bracket(
            jnp.asarray(G),
            jnp.asarray(chi),
            kx_grid=grid.kx_grid,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=jnp.asarray(1.0),
            compressed_real_fft=compressed_real_fft,
        )
        multi = _spectral_bracket_multi(
            jnp.asarray(G),
            chi_stack,
            kx_grid=grid.kx_grid,
            ky_grid=grid.ky_grid,
            dealias_mask=grid.dealias_mask,
            kxfac=jnp.asarray(1.0),
            compressed_real_fft=compressed_real_fft,
        )[0]
        assert np.allclose(
            np.asarray(single), np.asarray(multi), rtol=1.0e-6, atol=1.0e-6
        )


def test_laguerre_precompute_matches_direct():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(21)
    Ns, Nl, Nm = 1, 2, 2
    G = rng.normal(
        size=(Ns, Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(Ns, Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size))
    phi = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    apar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    bpar = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    b = np.full((Ns, grid.ky.size, grid.kx.size, grid.z.size), 0.05, dtype=np.float64)
    lag_to_grid, lag_to_spec, lag_roots = laguerre_transform(Nl)
    laguerre_to_grid = jnp.asarray(lag_to_grid, dtype=jnp.float64)
    laguerre_to_spectral = jnp.asarray(lag_to_spec, dtype=jnp.float64)
    laguerre_roots = jnp.asarray(lag_roots, dtype=jnp.float64)
    alpha = jnp.sqrt(
        jnp.maximum(
            0.0,
            2.0
            * laguerre_roots[None, :, None, None, None]
            * jnp.asarray(b)[:, None, ...],
        )
    )
    j0 = bessel_j0(alpha)
    j1 = bessel_j1(alpha)
    j1_over_alpha = jnp.where(alpha < 1.0e-8, 0.5, j1 / alpha)

    common = dict(
        phi=jnp.asarray(phi),
        apar=jnp.asarray(apar),
        bpar=jnp.asarray(bpar),
        Jl=jnp.ones((Ns, Nl, grid.ky.size, grid.kx.size, grid.z.size)),
        JlB=jnp.ones((Ns, Nl, grid.ky.size, grid.kx.size, grid.z.size)),
        tz=jnp.asarray([1.0]),
        vth=jnp.asarray([1.0]),
        sqrt_m=jnp.sqrt(jnp.arange(Nm, dtype=jnp.float32))[None, :, None, None, None],
        sqrt_m_p1=jnp.sqrt(jnp.arange(1, Nm + 1, dtype=jnp.float32))[
            None, :, None, None, None
        ],
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=1.0,
        bpar_weight=1.0,
        laguerre_to_grid=laguerre_to_grid,
        laguerre_to_spectral=laguerre_to_spectral,
        laguerre_roots=laguerre_roots,
        b=jnp.asarray(b),
        compressed_real_fft=False,
    )
    dG_direct = nonlinear_em_contribution(jnp.asarray(G), **common)
    dG_cached = nonlinear_em_contribution(
        jnp.asarray(G),
        laguerre_j0=j0,
        laguerre_j1_over_alpha=j1_over_alpha,
        **common,
    )
    assert np.allclose(
        np.asarray(dG_direct), np.asarray(dG_cached), rtol=1.0e-6, atol=1.0e-6
    )


def test_laguerre_mode_spectral_matches_identity_grid():
    grid = build_spectral_grid(
        GridConfig(Nx=4, Ny=4, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    rng = np.random.default_rng(12)
    Ns, Nl, Nm = 1, 1, 1
    G = rng.normal(
        size=(Ns, Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size)
    ) + 1j * rng.normal(size=(Ns, Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size))
    phi = rng.normal(size=(grid.ky.size, grid.kx.size, grid.z.size)) + 1j * rng.normal(
        size=(grid.ky.size, grid.kx.size, grid.z.size)
    )
    laguerre_to_grid = jnp.asarray([[1.0]], dtype=jnp.float64)
    laguerre_to_spectral = jnp.asarray([[1.0]], dtype=jnp.float64)
    laguerre_roots = jnp.asarray([0.0], dtype=jnp.float64)
    b = jnp.zeros((Ns, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.float64)
    j0 = jnp.ones((Ns, 1, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.float64)
    j1_over_alpha = jnp.full_like(j0, 0.5)

    common = dict(
        phi=jnp.asarray(phi),
        apar=None,
        bpar=None,
        Jl=jnp.ones((Ns, Nl, grid.ky.size, grid.kx.size, grid.z.size)),
        JlB=jnp.ones((Ns, Nl, grid.ky.size, grid.kx.size, grid.z.size)),
        tz=jnp.asarray([1.0]),
        vth=jnp.asarray([1.0]),
        sqrt_m=jnp.zeros((Ns, Nm, 1, 1, 1), dtype=jnp.float32),
        sqrt_m_p1=jnp.ones((Ns, Nm, 1, 1, 1), dtype=jnp.float32),
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        dealias_mask=grid.dealias_mask,
        kxfac=jnp.asarray(1.0),
        weight=jnp.asarray(1.0),
        apar_weight=0.0,
        bpar_weight=0.0,
        laguerre_to_grid=laguerre_to_grid,
        laguerre_to_spectral=laguerre_to_spectral,
        laguerre_roots=laguerre_roots,
        laguerre_j0=j0,
        laguerre_j1_over_alpha=j1_over_alpha,
        b=b,
        compressed_real_fft=False,
    )

    dG_grid = nonlinear_em_contribution(jnp.asarray(G), laguerre_mode="grid", **common)
    dG_spec = nonlinear_em_contribution(
        jnp.asarray(G), laguerre_mode="spectral", **common
    )
    assert np.allclose(
        np.asarray(dG_grid), np.asarray(dG_spec), rtol=1.0e-6, atol=1.0e-6
    )


def test_exb_bracket_energy_conserves():
    grid = build_spectral_grid(
        GridConfig(Nx=8, Ny=8, Nz=1, Lx=2.0 * np.pi, Ly=2.0 * np.pi)
    )
    G_hat = np.zeros(
        (1, 1, 1, grid.ky.size, grid.kx.size, grid.z.size), dtype=np.complex128
    )
    phi_hat = np.zeros((grid.ky.size, grid.kx.size, grid.z.size), dtype=np.complex128)
    G_hat[0, 0, 0, 1, 2, 0] = 1.0
    phi_hat[1, 2, 0] = 2.0
    dG = exb_nonlinear_contribution(
        jnp.asarray(G_hat),
        phi=jnp.asarray(phi_hat),
        dealias_mask=grid.dealias_mask,
        kx_grid=grid.kx_grid,
        ky_grid=grid.ky_grid,
        weight=jnp.asarray(1.0),
        compressed_real_fft=False,
    )
    assert np.max(np.abs(np.asarray(dG))) < 1.0e-6


def test_nonlinear_broadcast_helpers_cover_shape_contracts():
    mask = jnp.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.float32)
    grid = jnp.asarray([[0.1, 0.2], [0.3, 0.4]], dtype=jnp.float32)
    field = jnp.ones((2, 2, 3), dtype=jnp.complex64)
    G = jnp.zeros((1, 2, 3, 2, 2, 3), dtype=jnp.complex64)

    mask_b = _broadcast_mask(mask, 5)
    grid_b = _broadcast_grid(grid, 5)
    assert mask_b.shape == (1, 1, 2, 2, 1)
    assert grid_b.shape == (1, 1, 2, 2, 1)

    masked = _apply_mask_xy(field, mask)
    assert masked.shape == field.shape
    assert np.allclose(np.asarray(masked[0, 1, :]), 0.0)
    assert np.allclose(np.asarray(_apply_mask_xy(field, None)), np.asarray(field))

    same = _broadcast_to_G(G, G)
    assert same.shape == G.shape
    assert _broadcast_to_G(field, G).shape == (1, 1, 1, 2, 2, 3)
    assert _broadcast_to_G(jnp.ones((2, 3), dtype=jnp.float32), G).shape == (
        1,
        1,
        1,
        1,
        2,
        3,
    )


def test_laguerre_transform_helpers_roundtrip():
    rng = np.random.default_rng(1234)
    G = rng.normal(size=(1, 2, 3, 2, 2, 1)) + 1j * rng.normal(size=(1, 2, 3, 2, 2, 1))
    laguerre_to_grid = np.asarray([[1.0, 0.25], [0.0, 1.0]], dtype=np.float64)
    laguerre_to_spectral = np.linalg.inv(laguerre_to_grid)

    g_mu = _laguerre_to_grid(jnp.asarray(G), jnp.asarray(laguerre_to_grid))
    restored = _laguerre_to_spectral(g_mu, jnp.asarray(laguerre_to_spectral))
    assert g_mu.shape == (1, 2, 3, 2, 2, 1)
    assert np.allclose(np.asarray(restored), G, rtol=1.0e-6, atol=1.0e-6)


def test_precomputed_bessel_helpers_match_direct_evaluation():
    field = jnp.asarray([[[1.0 + 0.5j]]], dtype=jnp.complex64)
    b = jnp.asarray([[[0.05]]], dtype=jnp.float32)
    roots = jnp.asarray([0.0, 1.5], dtype=jnp.float32)
    tz = jnp.asarray([1.0], dtype=jnp.float32)

    direct_j0 = _laguerre_j0_field(field, b, roots, 1.0)
    b_species = b[None, ...]
    alpha = jnp.sqrt(
        jnp.maximum(
            0.0, 2.0 * roots[None, :, None, None, None] * b_species[:, None, ...]
        )
    )
    from gkx.core_velocity import bessel_j0 as _b0, bessel_j1 as _b1

    j0 = _b0(alpha)
    j1 = _b1(alpha)
    j1_over_alpha = jnp.where(alpha < 1.0e-8, 0.5, j1 / alpha)
    cached_j0 = _laguerre_j0_field_precomputed(field, j0, 1.0)
    assert np.allclose(
        np.asarray(direct_j0), np.asarray(cached_j0), rtol=1.0e-6, atol=1.0e-6
    )

    bpar = jnp.asarray([[[0.3 + 0.1j]]], dtype=jnp.complex64)
    direct_bpar = _laguerre_bpar_correction(bpar, b, roots, tz, 1.0)
    cached_bpar = _laguerre_bpar_correction_precomputed(
        bpar, j1_over_alpha, roots, tz, 1.0
    )
    assert np.allclose(
        np.asarray(direct_bpar), np.asarray(cached_bpar), rtol=1.0e-6, atol=1.0e-6
    )
    cached_scalar_tz = _laguerre_bpar_correction_precomputed(
        bpar,
        j1_over_alpha,
        roots,
        jnp.asarray(1.0, dtype=jnp.float32),
        1.0,
    )
    assert cached_scalar_tz.shape == cached_bpar.shape

    scalar_j0 = _laguerre_j0_field(field, b, jnp.asarray(0.0, dtype=jnp.float32), 1.0)
    scalar_bpar = _laguerre_bpar_correction(
        bpar,
        b,
        jnp.asarray(0.0, dtype=jnp.float32),
        jnp.asarray(1.0, dtype=jnp.float32),
        1.0,
    )
    assert scalar_j0.shape == (1, 1, 1, 1, 1)
    assert scalar_bpar.shape == (1, 1, 1, 1, 1)

    flutter_scalar_vth = _apply_flutter(
        jnp.ones((1, 1, 2, 1, 1, 1), dtype=jnp.complex64),
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.sqrt(jnp.arange(2, dtype=jnp.float32))[None, :, None, None, None],
        jnp.sqrt(jnp.arange(1, 3, dtype=jnp.float32))[None, :, None, None, None],
    )
    assert flutter_scalar_vth.shape == (1, 1, 2, 1, 1, 1)


def test_stack_fields_output_contract():
    G = jnp.zeros((1, 2, 3, 4, 5, 1), dtype=jnp.complex64)
    phi = jnp.ones((4, 5, 1), dtype=jnp.complex64)
    apar = 2.0 * jnp.ones((1, 1, 4, 5, 1), dtype=jnp.complex64)

    stacked = _stack_fields(G, [phi, apar])
    assert stacked.shape == (2, 1, 1, 1, 4, 5, 1)
    assert np.allclose(np.asarray(stacked[0, 0, 0, 0]), np.asarray(phi))
    assert np.allclose(np.asarray(stacked[1, 0, 0, 0]), 2.0)


# ---- from test_secondary.py ----
# Tests for staged secondary-instability helpers.


def _base_cfg() -> RuntimeConfig:
    return RuntimeConfig(
        species=(RuntimeSpeciesConfig(name="ion"),),
        grid=GridConfig(
            Nx=4,
            Ny=4,
            Nz=8,
            Lx=125.66370614359172,
            Ly=62.83185307179586,
            boundary="periodic",
            y0=10.0,
        ),
        time=TimeConfig(t_max=2.0, dt=1.0, method="sspx3"),
        init=InitializationConfig(
            init_field="density", init_amp=1.0, gaussian_init=False, init_single=True
        ),
    )


# ---- equilibrium ExB flow shear (``[physics] exb_shear``) ----


def test_shearing_wave_is_exact_in_real_space():
    # A passive wave psi = a exp(i ky y) is advected to exp(i ky (y - gamma_E x t)):
    # its radial wavenumber is -ky gamma_E t, however many cells it has crossed.
    grid = build_spectral_grid(GridConfig(Nx=32, Ny=8, Nz=4, Lx=40.0, Ly=20.0))
    kx, ky = np.asarray(grid.kx), np.asarray(grid.ky)
    state = np.zeros((1, 1, ky.size, kx.size, 4), dtype=complex)
    state[0, 0, 1, int(np.argmin(abs(kx))), :] = 1.0
    x = 2.0 * np.pi * 40.0 * np.arange(kx.size) / kx.size / (2.0 * np.pi)
    rate = 0.05
    for time in (3.0, 7.7, 12.0):
        up = advance_shearing_coordinates(
            jnp.asarray(state),
            kx=grid.kx,
            ky=grid.ky,
            x0=grid.x0,
            shear_rate=rate,
            previous_time=0.0,
            time=time,
        )
        modes = np.asarray(up.state)[0, 0, 1, :, 0]
        field = np.exp(1j * np.outer(x, kx)) @ modes * np.asarray(up.phase)[1]
        expected = np.exp(-1j * ky[1] * rate * time * x)
        np.testing.assert_allclose(field, expected, atol=1e-12)
        assert int(up.cumulative_mode_shift[1]) != 0 or time < 4.0


def test_exb_shear_deck_key_and_zonal_modes_unsheared():
    from dataclasses import replace

    from gkx.config import RuntimePhysicsConfig

    assert RuntimePhysicsConfig().exb_shear == 0.0
    case = RuntimeConfig(
        species=(RuntimeSpeciesConfig(name="ion"),),
        physics=RuntimePhysicsConfig(linear=True, nonlinear=False, exb_shear=0.1),
    )
    with pytest.raises(ValueError, match="needs physics.nonlinear"):
        case.validate()
    # The ky = 0 row carries no shear: a zonal mode stays on its radial mode.
    grid = build_spectral_grid(GridConfig(Nx=16, Ny=8, Nz=4, Lx=40.0, Ly=20.0))
    zonal = jnp.ones((1, 1, grid.ky.size, grid.kx.size, 4), dtype=complex)
    up = advance_shearing_coordinates(
        zonal,
        kx=grid.kx,
        ky=grid.ky,
        x0=grid.x0,
        shear_rate=0.3,
        previous_time=0.0,
        time=9.0,
    )
    np.testing.assert_array_equal(np.asarray(up.state[0, 0, 0]), 1.0)
    assert float(jnp.abs(up.effective_kx[0] - grid.kx).max()) == 0.0
    del replace


def _sheared_flux(shear: float, *, restart=None):
    from dataclasses import replace

    import gkx
    from gkx.workflows.runtime.artifacts import run_runtime_nonlinear_with_artifacts

    case = gkx.load("examples/03_nonlinear_tokamak/case.toml")
    case = replace(
        case,
        grid=replace(case.grid, Nx=16, Ny=4, Nz=8, Lx=60.0, y0=3.333),
        time=replace(
            case.time,
            t_max=20.0 if restart is None else 2.0,
            fixed_dt=True,
            dt=0.05,
            method="rk3",
            sample_stride=1,
            diagnostics_stride=1,
        ),
        init=replace(case.init, init_single=True, init_amp=1e-6),
        terms=replace(case.terms, nonlinear=0.0),
        physics=replace(case.physics, exb_shear=shear),
        run=replace(case.run, Nl=2, Nm=4, ky=0.3, kx=0.0),
    )
    if restart is None:
        return np.asarray(gkx.solve(case).diagnostics.heat_flux_t)
    out = restart / "run.out.nc"
    first, _ = run_runtime_nonlinear_with_artifacts(case, out=out, ky_target=0.3)
    resumed = replace(case, output=replace(case.output, restart=True))
    second, _ = run_runtime_nonlinear_with_artifacts(resumed, out=out, ky_target=0.3)
    return np.asarray(first.diagnostics.heat_flux_t), np.asarray(
        second.diagnostics.heat_flux_t
    )


def test_linear_sheared_amplitude_is_suppressed_and_even_in_sign():
    # Cyclone ITG, ky = 0.3, kx = 0 start: shear carries the mode to large kx,
    # where it is damped, so the sheared flux after a fixed time is far below the
    # unsheared one; up-down symmetry makes it even in gamma_E.
    base, plus, minus = (_sheared_flux(g)[-1] for g in (0.0, 0.1, -0.1))
    assert plus < 1e-2 * base
    np.testing.assert_allclose(plus, minus, rtol=0.15)


def test_sheared_run_restarts_from_its_final_state(tmp_path):
    # The restart carries the state; the shearing origin restarts at t = 0.
    first, second = _sheared_flux(0.1, restart=tmp_path)
    assert second[0] > 10 * first[0]
    np.testing.assert_allclose(second[0], first[-1], rtol=0.05)


def test_growth_is_differentiable_in_exb_shear():
    from gkx.config import CycloneBaseCase
    from gkx.geometry import SAlphaGeometry, ensure_flux_tube_geometry_data
    from gkx.operators.linear.params import LinearParams
    from gkx.solvers.nonlinear.transport_window import integrate_nonlinear_sheared
    from gkx.terms.config import TermConfig

    cfg = CycloneBaseCase(grid=GridConfig(Nx=4, Ny=4, Nz=4, Lx=20.0, Ly=20.0))
    grid = build_spectral_grid(cfg.grid)
    geom = ensure_flux_tube_geometry_data(
        SAlphaGeometry.from_config(cfg.geometry), grid.z
    )
    shape = (1, 2, grid.ky.size, grid.kx.size, grid.z.size)
    state = jnp.zeros(shape, dtype=jnp.complex128).at[:, :, 1, 0, :].set(1.0)

    def flux(rate):
        _, fields = integrate_nonlinear_sheared(
            state,
            grid,
            geom,
            LinearParams(nu=0.05),
            0.05,
            6,
            shear_rate=rate,
            terms=TermConfig(nonlinear=0.0),
            differentiable=True,
        )
        return jnp.sum(jnp.abs(fields.phi[-1]) ** 2)

    # float32: the flux rounds at ~1e-7, so h = 3e-2 (truncation 3e-5 in float64).
    rate, h = 0.9, by_precision(1e-5, 3e-2)
    grad = float(jax.grad(flux)(rate))
    fd = float((flux(rate + h) - flux(rate - h)) / (2 * h))
    assert np.isfinite(grad) and grad != 0.0
    np.testing.assert_allclose(grad, fd, rtol=2e-3)


# ---- imposed zonal ExB flow (``[physics] zonal_flow``) ----


def _zonal_setup(amplitudes, nx=64):
    from dataclasses import replace

    from gkx.geometry import SAlphaGeometry
    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import LinearParams
    from gkx.operators.nonlinear.rhs import zonal_flow_modes

    grid = build_spectral_grid(
        GridConfig(Nx=nx, Ny=4, Nz=4, Lx=60.0, Ly=20.0, boundary="periodic")
    )
    params = LinearParams(rho_star=1.0, nu_hyper=0.0, nu_hyper_m=0.0)
    cache = build_linear_cache(
        grid, SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18), params, Nl=1, Nm=1
    )
    with_flow = replace(params, zonal_flow=zonal_flow_modes(amplitudes, grid))
    return grid, cache, params, with_flow


def _packet(grid, centre_fraction=0.5, width_fraction=0.1):
    kx = np.asarray(grid.kx)
    length = 2.0 * np.pi / abs(kx[1] - kx[0])
    x = np.arange(kx.size) * length / kx.size
    env = np.exp(-(((x - centre_fraction * length) / (width_fraction * length)) ** 2))
    modes = np.array([np.sum(env * np.exp(-1j * k * x)) / kx.size for k in kx])
    state = np.zeros((1, 1, np.asarray(grid.ky).size, kx.size, 4), dtype=complex)
    state[0, 0, 1] = 1e-6 * modes[:, None]
    return jnp.asarray(state), x, env, length


def _bracket_rhs(state, cache, params):
    from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached
    from support.helpers import only_terms

    return nonlinear_rhs_cached(state, cache, params, terms=only_terms(nonlinear=1.0))[
        0
    ]


def test_zonal_flow_doppler_shift_is_local_and_exact():
    # g(ky) is advected by V_y(x) = dphi_ext/dx (gyroaveraged): d_t g = -i ky V_y(x) g.
    amplitudes = [0.3, 0.1]
    grid, cache, params, flowing = _zonal_setup(amplitudes)
    state, x, env, length = _packet(grid)
    ky = float(np.asarray(grid.ky)[1])
    kx = np.asarray(grid.kx)
    delta = np.asarray(
        _bracket_rhs(state, cache, flowing) - _bracket_rhs(state, cache, params)
    )
    rate = np.array([np.sum(delta[0, 0, 1, :, 0] * np.exp(1j * kx * xi)) for xi in x])
    speed = sum(
        -a
        * float(cache.Jl[0, 0, 0, n, 0])
        * 2
        * np.pi
        * n
        / length
        * np.sin(2 * np.pi * n * x / length)
        for n, a in enumerate(amplitudes, 1)
    )
    core = env > 0.5
    np.testing.assert_allclose(
        rate[core],
        -1j * ky * speed[core] * 1e-6 * env[core],
        rtol=0,
        atol=2e-4 * 1e-6 * ky * 0.3,
    )


def test_zonal_flow_local_shear_matches_exb_shear_convention():
    # A packet in a flow with local shear gamma_E = d2(phi)/dx2 acquires
    # kx*(T) = -ky gamma_E T, the exb_shear convention kx* = kx - ky gamma_E t.
    amplitudes = [3.0]
    grid, cache, _, flowing = _zonal_setup(amplitudes)
    state, x, env, length = _packet(grid, centre_fraction=0.125, width_fraction=0.04)
    ky = float(np.asarray(grid.ky)[1])
    kx = np.asarray(grid.kx)
    steps, dt = 50, 0.1
    for _ in range(steps):  # RK4 on the linear advection
        k1 = _bracket_rhs(state, cache, flowing)
        k2 = _bracket_rhs(state + 0.5 * dt * k1, cache, flowing)
        k3 = _bracket_rhs(state + 0.5 * dt * k2, cache, flowing)
        k4 = _bracket_rhs(state + dt * k3, cache, flowing)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    modes = np.asarray(state)[0, 0, 1, :, 0]
    mean_kx = float(np.sum(kx * abs(modes) ** 2) / np.sum(abs(modes) ** 2))
    shear = (
        -3.0
        * float(cache.Jl[0, 0, 0, 1, 0])
        * (2 * np.pi / length) ** 2
        * np.cos(2 * np.pi * x / length)
    )
    expected = -ky * steps * dt * float(np.sum(shear * env**2) / np.sum(env**2))
    assert abs(expected) > 0.02
    np.testing.assert_allclose(mean_kx, expected, rtol=2e-2)


def test_zonal_flow_off_is_bitwise_and_profile_projection(tmp_path):
    from gkx.operators.nonlinear.rhs import zonal_flow_modes

    grid, cache, params, zero_flow = _zonal_setup([0.0])
    state, *_ = _packet(grid)
    np.testing.assert_array_equal(
        np.asarray(_bracket_rhs(state, cache, zero_flow)),
        np.asarray(_bracket_rhs(state, cache, params)),
    )
    assert zonal_flow_modes((), grid) is None
    assert zonal_flow_modes([0.3], grid).dtype == jnp.result_type(grid.kx, 1j)
    with pytest.raises(ValueError, match="built box"):
        zonal_flow_modes(
            np.column_stack([np.linspace(0, 90.3, 50), np.zeros(50)]), grid
        )
    # A sampled profile (mean included) projects to the same modes as the cosines.
    length = 2.0 * np.pi / abs(float(np.asarray(grid.kx)[1]))
    xs = np.linspace(0.0, length, 301)
    profile = (
        5.0
        + 0.3 * np.cos(2 * np.pi * xs / length)
        + 0.1 * np.cos(4 * np.pi * xs / length)
    )
    path = tmp_path / "phi.txt"
    np.savetxt(path, np.column_stack([xs, profile]))
    np.testing.assert_allclose(
        np.asarray(zonal_flow_modes(str(path), grid)),
        np.asarray(zonal_flow_modes([0.3, 0.1], grid)),
        atol=1e-4,  # linear interpolation of 301 samples
    )


def test_zonal_flow_deck_key(tmp_path):
    import gkx

    text = Path("examples/03_nonlinear_tokamak/case.toml").read_text()
    deck = tmp_path / "case.toml"
    deck.write_text(
        text.replace("linear = false", "linear = false\nzonal_flow = [0.3, 0.1]")
    )
    assert list(gkx.load(deck).physics.zonal_flow) == [0.3, 0.1]
    from dataclasses import replace

    case = gkx.load(deck)
    linear = replace(case, physics=replace(case.physics, linear=True, nonlinear=False))
    with pytest.raises(ValueError, match="zonal_flow needs physics.nonlinear"):
        linear.validate()


def test_compressed_real_fft_sheared_bracket_matches_full_complex_across_remaps():
    """Sheared real-FFT bracket must apply radial_phase when integer shifts vary with ky."""

    with jax.enable_x64():
        cfg = GridConfig(
            Nx=16,
            Ny=16,
            Nz=4,
            Lx=2.0 * np.pi * 10.0,
            Ly=2.0 * np.pi * 10.0,
            ky_layout="full",
        )
        grid = build_spectral_grid(cfg)
        rng = np.random.default_rng(42)
        G_hat = (
            jnp.fft.fft2(
                jnp.asarray(rng.normal(size=(1, 1, 1, 16, 16, 4))), axes=(-3, -2)
            )
            / 256.0
        )
        chi_hat = (
            jnp.fft.fft2(
                jnp.asarray(rng.normal(size=(1, 1, 1, 16, 16, 4))), axes=(-3, -2)
            )
            / 256.0
        )
        mask = grid.dealias_mask
        G_hat = G_hat * mask[None, None, None, :, :, None]
        chi_hat = chi_hat * mask[None, None, None, :, :, None]

        upd_G = advance_shearing_coordinates(
            G_hat,
            kx=grid.kx,
            ky=grid.ky,
            x0=grid.x0,
            shear_rate=1.0,
            previous_time=0.0,
            time=0.4,
            dealias_mask=mask,
        )
        upd_chi = advance_shearing_coordinates(
            chi_hat,
            kx=grid.kx,
            ky=grid.ky,
            x0=grid.x0,
            shear_rate=1.0,
            previous_time=0.0,
            time=0.4,
            dealias_mask=mask,
        )
        # Verify distinct integer remaps across ky rows so residual_kx is nonlinear in ky.
        shifts = np.asarray(upd_G.cumulative_mode_shift)
        assert int(shifts[1]) != int(shifts[2])

        b_full = _spectral_bracket(
            upd_G.state,
            upd_chi.state,
            compressed_real_fft=False,
            kx_grid=upd_G.effective_kx,
            ky_grid=grid.ky_grid,
            dealias_mask=mask,
            kxfac=jnp.asarray(1.0),
            radial_phase=upd_G.phase,
            ny_full=16,
        )
        b_rfft_full = _spectral_bracket(
            upd_G.state,
            upd_chi.state,
            compressed_real_fft=True,
            kx_grid=upd_G.effective_kx,
            ky_grid=grid.ky_grid,
            dealias_mask=mask,
            kxfac=jnp.asarray(1.0),
            radial_phase=upd_G.phase,
            ny_full=16,
        )
        with pytest.raises(ValueError, match="compact nx_full"):
            _spectral_bracket(
                upd_G.state[..., :9, :, :],
                upd_chi.state[..., :9, :, :],
                compressed_real_fft=True,
                kx_grid=upd_G.effective_kx[:9],
                ky_grid=jnp.abs(grid.ky_grid[:9]),
                dealias_mask=mask[:9],
                kxfac=jnp.asarray(1.0),
                radial_phase=upd_G.phase[:9],
                ny_full=16,
                nx_full=16,
            )
        b_rfft_half = _spectral_bracket(
            upd_G.state[..., :9, :, :],
            upd_chi.state[..., :9, :, :],
            compressed_real_fft=True,
            kx_grid=upd_G.effective_kx[:9],
            ky_grid=jnp.abs(grid.ky_grid[:9]),
            dealias_mask=mask[:9],
            kxfac=jnp.asarray(1.0),
            radial_phase=upd_G.phase[:9],
            ny_full=16,
        )
        rel_full = float(
            jnp.linalg.norm(b_full - b_rfft_full) / jnp.linalg.norm(b_full)
        )
        rel_half = float(
            jnp.linalg.norm(b_full[..., :9, :, :] - b_rfft_half)
            / jnp.linalg.norm(b_full[..., :9, :, :])
        )
        assert rel_full < 1.0e-13
        assert rel_half < 1.0e-13
