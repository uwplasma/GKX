"""Pseudo-spectral bracket kernels for nonlinear gyrokinetic terms."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Sequence

import jax.numpy as jnp
from jax import lax

from gkx.core_grid import real_fft_ordered_kx
from gkx.core_ky_layout import (
    conjugate_kx_order,
    half_dealias_mask,
    is_half,
    kept_block,
    pad_kept_block,
    paired_row_limit,
    self_conjugate_rows,
    to_full,
    to_half,
)

# Laguerre moment l advected by the l-th Laguerre coefficient J_l of the
# gyroaverage, without the quadrature: exact only for Nl = 1.
SPECTRAL_LAGUERRE_MODES = {"spectral", "fast", "spectral_fast", "spectral-fast"}


def refuse_spectral_laguerre(mode: str, nl: int) -> None:
    """Raise for the spectral Laguerre bracket with more than one Laguerre moment."""
    if nl > 1 and str(mode).lower() in SPECTRAL_LAGUERRE_MODES:
        raise ValueError(
            f"laguerre_nonlinear_mode = {mode!r} needs Nl = 1: it advects Laguerre "
            "moment l by the gyroaverage's l-th coefficient J_l, which vanishes for "
            "l >= 1 as k_perp rho -> 0, so those moments lose their E x B advection; "
            "use 'grid'"
        )


def _fft2_xy(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.fft.fft2(x, axes=(-3, -2))


def _ifft2_xy(x: jnp.ndarray) -> jnp.ndarray:
    return jnp.fft.ifft2(x, axes=(-3, -2))


def _ifft2_xy_with_radial_phase(
    x: jnp.ndarray, radial_phase: jnp.ndarray
) -> jnp.ndarray:
    """Transform a shearing wave after applying its fractional radial phase."""

    radial = jnp.fft.ifft(x, axis=-2)
    radial *= _broadcast_grid(radial_phase, radial.ndim)
    return jnp.fft.ifft(radial, axis=-3)


def _fft2_xy_remove_radial_phase(
    x: jnp.ndarray, radial_phase: jnp.ndarray
) -> jnp.ndarray:
    """Return a physical field to its nearest-cell shearing-wave coefficients."""

    binormal = jnp.fft.fft(x, axis=-3)
    binormal *= _broadcast_grid(jnp.conj(radial_phase), binormal.ndim)
    return jnp.fft.fft(binormal, axis=-2)


def _broadcast_mask(mask: jnp.ndarray, ndim: int) -> jnp.ndarray:
    shape = (1,) * (ndim - 3) + mask.shape + (1,)
    return jnp.reshape(mask, shape)


def _broadcast_grid(grid: jnp.ndarray, ndim: int) -> jnp.ndarray:
    shape = (1,) * (ndim - 3) + grid.shape + (1,)
    return jnp.reshape(grid, shape)


def _apply_mask_xy(field: jnp.ndarray, mask: jnp.ndarray | None) -> jnp.ndarray:
    if mask is None:
        return field
    real_dtype = jnp.real(jnp.empty((), dtype=field.dtype)).dtype
    mask_b = _broadcast_mask(jnp.asarray(mask, dtype=real_dtype), field.ndim)
    return field * mask_b


def _broadcast_to_G(x: jnp.ndarray, G: jnp.ndarray) -> jnp.ndarray:
    if x.ndim == G.ndim:
        return x
    if x.ndim == G.ndim - 1:
        return jnp.expand_dims(x, axis=-4)
    if x.ndim == 3:
        shape = (1,) * (G.ndim - 3) + x.shape
        return jnp.reshape(x, shape)
    if x.ndim < G.ndim:
        shape = (1,) * (G.ndim - x.ndim) + x.shape
        return jnp.reshape(x, shape)
    return x


def _stack_fields(G_hat: jnp.ndarray, fields: Sequence[jnp.ndarray]) -> jnp.ndarray:
    return jnp.stack(
        [_broadcast_to_G(jnp.asarray(field), G_hat) for field in fields], axis=0
    )


def _fft_scales(
    ky_grid: jnp.ndarray,
    *,
    real_dtype: jnp.dtype,
    fft_norm: float | None = None,
    ny_full: int | None = None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the ``(ifft, fft)`` normalizations for an ``Ny x Nx`` transform.

    The pair is fixed by the *physical* grid, ``Ny * Nx``, not by how many
    ``ky`` rows the operand stores: a half-spectrum operand is transformed with
    ``irfft2``/``rfft2`` over the same ``Ny`` real-space rows.
    """

    rows = int(ky_grid.shape[0]) if ny_full is None else int(ny_full)
    norm = float(rows * ky_grid.shape[1]) if fft_norm is None else float(fft_norm)
    return (
        jnp.asarray(norm, dtype=real_dtype),
        jnp.asarray(1.0 / norm, dtype=real_dtype),
    )


def _complete_hermitian_ky(
    positive_ky: jnp.ndarray,
    ny_full: int,
    nx: int,
    conjugate_kx: Any | None = None,
) -> jnp.ndarray:
    """Widen a ``ky >= 0`` block onto the two-sided axis.

    The rule lives in :mod:`gkx.core_ky_layout`; this wrapper keeps the
    positional signature the nonlinear kernels and their tests already use.
    """

    return to_full(
        positive_ky, ny_full=int(ny_full), nx=int(nx), conjugate_kx=conjugate_kx
    )


def _spectral_bracket_half_core(
    G_hat: jnp.ndarray,
    chi_hat: jnp.ndarray,
    *,
    kx_grid: jnp.ndarray,
    ky_grid: jnp.ndarray,
    dealias_mask: jnp.ndarray,
    fft_norm: float | None = None,
    radial_phase: jnp.ndarray | None = None,
    ny_full: int | None = None,
    nx_full: int | None = None,
    multiple_fields: bool,
    combine: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> tuple[jnp.ndarray, int, int]:
    """Return the bracket on the ``ky >= 0`` rows, with ``(ny_full, nx)``.

    This is the whole pseudo-spectral kernel: both operands are read on their
    non-negative rows, the two gradient components of each are transformed
    together with one complex FFT, multiplied in real space, and the product is
    transformed back with ``rfft2``, which lands it on ``Nyc = 1 + Ny // 2``
    rows.  Nothing in it needs the negative half stored, so it is the primitive
    the ``ky >= 0`` state layout calls directly;
    :func:`_spectral_bracket_real_fft_core` is this function plus the widening
    that a two-sided state still requires.

    ``ny_full`` is the length of the two-sided ``ky`` axis and must be supplied
    whenever the operands are already in the half layout, because ``Nyc`` alone
    cannot say how long its own full axis is (:mod:`gkx.core_ky_layout`).
    Omitting it on a half operand is not a shape error -- the slice, the
    transform length and the mask all still compose -- it just computes the
    bracket of a different grid, which is why the argument is explicit rather
    than inferred.

    ``nx_full`` marks operands that hold only the kept 2/3 block
    (:func:`gkx.operators.linear.cache_model.compact_cache`): they and the
    gradient multipliers are zero-padded to ``Nyc x nx_full`` for the transforms
    and the product is cut back to the block, which is the dealias mask. On CPU
    the omitted ``ky`` rows are added after the transform in ``kx`` instead.
    """

    complex_dtype = jnp.result_type(G_hat, chi_hat, jnp.complex64)
    real_dtype = jnp.real(jnp.empty((), dtype=complex_dtype)).dtype
    imag = jnp.asarray(1j, dtype=complex_dtype)
    G_hat = jnp.asarray(G_hat, dtype=complex_dtype)
    chi_hat = jnp.asarray(chi_hat, dtype=complex_dtype)
    mask = jnp.asarray(dealias_mask, dtype=real_dtype)
    kx = jnp.asarray(kx_grid, dtype=real_dtype)
    ky = jnp.asarray(ky_grid, dtype=real_dtype)
    rows = int(ky.shape[0])
    ny = rows if ny_full is None else int(ny_full)
    nkx = int(kx.shape[1])
    nx = nkx if nx_full is None else int(nx_full)
    ifft_scale, fft_scale = _fft_scales(
        ky_grid,
        real_dtype=real_dtype,
        fft_norm=float(ny * nx) if fft_norm is None and nx_full else fft_norm,
        ny_full=ny,
    )
    pairs = slice(1, paired_row_limit(ny))
    kx_order = conjugate_kx_order(nx)

    if radial_phase is not None:
        phase = jnp.asarray(radial_phase, dtype=complex_dtype)
        if tuple(phase.shape) != tuple(kx.shape):
            raise ValueError("radial_phase must have shape (ky, x)")
        if nx_full is not None:
            raise ValueError("radial_phase is not supported with compact nx_full grids")
        nyc = ny // 2 + 1
        phase_half = phase[:nyc]
        phase_full = (
            phase
            if int(phase.shape[0]) == ny
            else jnp.concatenate(
                [phase_half, jnp.conj(phase_half[pairs][::-1])], axis=0
            )
        )
        kx_half = kx[:nyc]
        ky_stored = ky[:nyc, :1]
        ky_pos = jnp.abs(ky_stored)
        kx_row0 = real_fft_ordered_kx(kx_half[:1])
        own_kx = kx_half.at[0].set(kx_row0)
        own_sheared = (imag * own_kx - ky_stored)[..., None]
        mirror_row0 = (imag * kx_half[0])[..., None]
        if int(kx.shape[0]) == ny:
            neg_rows = jnp.asarray(
                [ny - r for r in range(1, paired_row_limit(ny))], dtype=jnp.int32
            )
            kx_mirror_pairs = kx[neg_rows]
        else:
            kx_mirror_pairs = kx_half[:1] - (kx_half[pairs, :1] - kx_half[:1, :1])
        mirror_pairs = (imag * kx_mirror_pairs + ky_pos[pairs])[..., None]

        def sheared_gradient_fft(f: jnp.ndarray) -> jnp.ndarray:
            f_half = to_half(f, ny_full=ny)
            stored = own_sheared * f_half
            mine0 = f_half[..., :1, :, :]
            partner0 = mirror_row0 * jnp.conj(mine0[..., kx_order, :])
            stored = stored.at[..., :1, :, :].add(
                (partner0 - own_sheared[0] * mine0) / 2
            )
            reflected = mirror_pairs * jnp.conj(
                f_half[..., pairs, :, :][..., kx_order, :]
            )
            spectrum = jnp.concatenate([stored, reflected[..., ::-1, :, :]], axis=-3)
            return _ifft2_xy_with_radial_phase(spectrum, phase_full) * ifft_scale

        z_G, z_chi = sheared_gradient_fft(G_hat), sheared_gradient_fft(chi_hat)
        bracket = jnp.imag(jnp.conj(z_G[None, ...] if multiple_fields else z_G) * z_chi)
        if combine is not None:
            bracket = combine(bracket)
        binormal = jnp.fft.rfft(bracket, axis=-3)
        binormal = binormal * _broadcast_grid(jnp.conj(phase_half), binormal.ndim)
        positive_ky = jnp.fft.fft(binormal, axis=-2) * fft_scale
        mask = half_dealias_mask(mask, ny_full=ny)
        positive_ky *= _broadcast_mask(mask, positive_ky.ndim)
        return positive_ky, ny, nkx

    # Both gradient components of a real field come out of one complex FFT: with
    # ``Z = d_x f + i d_y f`` the two-sided spectrum is ``i (kx + i ky) F``, so
    # the bracket ``d_x G d_y chi - d_y G d_x chi`` is ``Im(conj(Z_G) Z_chi)``.
    # The inverse transform is a forward FFT of the conjugate, which XLA runs
    # without the 1/N rescale and operand copy its inverse real transforms add.
    # The negative rows are the conjugate partners of the stored ones; a
    # self-conjugate row averages itself with its partner (the Hermitian part in
    # ``kx``, as a real transform keeps).  Stored rows read the Nyquist ``kx``
    # column as ``+|kx|``, partners as signed, and the Nyquist ``ky`` as ``+|ky|``.
    # Only the rows that need a partner are gathered along ``kx``: a gather of
    # the whole state is fused by XLA into the linear term's relayout of it.
    scale = ifft_scale / (ny * nx)
    ky_half = jnp.abs(ky[: ny // 2 + 1, :1])
    own = (scale * (imag * real_fft_ordered_kx(kx)[None, :] - ky_half))[..., None]
    mirror = (scale * (imag * kx[:1] + ky_half))[..., None]

    def transform(
        g: jnp.ndarray, chi: jnp.ndarray, *, kept_ky: bool = False
    ) -> jnp.ndarray:
        pad = (
            (lambda f: f)
            if nx_full is None
            else partial(pad_kept_block, rows=rows if kept_ky else ny // 2 + 1, nx=nx)
        )
        own_weights, mirror_weights = pad(own), pad(mirror)
        self_rows = (0,) if kept_ky else self_conjugate_rows(ny)

        def gradient_fft(f: jnp.ndarray) -> jnp.ndarray:
            f = pad(f)
            if not kept_ky:
                f = to_half(f, ny_full=ny)
            stored = own_weights * f
            for row in self_rows:
                mine = f[..., row : row + 1, :, :]
                partner = mirror_weights[row] * jnp.conj(mine[..., kx_order, :])
                stored = stored.at[..., row : row + 1, :, :].add(
                    (partner - own_weights[row] * mine) / 2
                )
            reflected = mirror_weights[pairs] * jnp.conj(
                f[..., pairs, :, :][..., kx_order, :]
            )
            spectrum = jnp.concatenate([stored, reflected[..., ::-1, :, :]], axis=-3)
            if kept_ky:
                # Omitted ky rows are zero in every kx column. Transform
                # just the kept rows in x, then pad for the transform in y.
                radial = jnp.fft.fft(jnp.conj(spectrum), axis=-2)
                radial = jnp.swapaxes(radial, -3, -2)
                radial = pad_kept_block(radial, rows=nx, nx=ny)
                return jnp.fft.fft(jnp.swapaxes(radial, -3, -2), axis=-3)
            return jnp.fft.fft2(jnp.conj(spectrum), axes=(-3, -2))

        z_G, z_chi = gradient_fft(g), gradient_fft(chi)
        bracket = jnp.imag(
            (z_G[None, ...] if multiple_fields else z_G) * jnp.conj(z_chi)
        )
        if combine is not None:  # linear in the real-space products: one forward FFT
            bracket = combine(bracket)
        if kept_ky:
            binormal = jnp.fft.rfft(bracket, axis=-3)[..., :rows, :, :]
            return jnp.fft.fft(binormal, axis=-2)
        positive = jnp.fft.rfft2(bracket, axes=(-2, -3))
        return positive[..., :rows, :, :] if nx_full is not None else positive

    if (
        nx_full is not None
        and 0 < rows < ny // 2 + 1
        and G_hat.shape[-3:-1] == chi_hat.shape[-3:-1] == (rows, nkx)
    ):
        positive_ky = lax.platform_dependent(
            G_hat, chi_hat, cpu=partial(transform, kept_ky=True), default=transform
        )
    else:
        positive_ky = transform(G_hat, chi_hat)
    positive_ky *= fft_scale
    if nx_full is not None:
        positive_ky = kept_block(positive_ky, rows=rows, nkx=nkx)
    else:
        mask = half_dealias_mask(mask, ny_full=ny)
    positive_ky *= _broadcast_mask(mask, positive_ky.ndim)
    return positive_ky, ny, nkx


def _spectral_bracket_real_fft_core(
    G_hat: jnp.ndarray,
    chi_hat: jnp.ndarray,
    *,
    kxfac: jnp.ndarray,
    **kwargs: Any,
) -> jnp.ndarray:
    """Return the bracket in the ``ky`` layout its operands arrived in.

    The kernel is the same either way.  A two-sided operand pays the widening
    back onto ``Ny`` rows; a half-spectrum one does not. The stored layout
    determines how the reality condition is enforced.
    """

    rows = int(jnp.asarray(kwargs["ky_grid"]).shape[0])
    # A kept-block operand (``nx_full`` given) is half by construction.
    half_operands = kwargs.get("nx_full") is not None or is_half(
        rows, kwargs.get("ny_full")
    )
    positive_ky, ny_full, nx = _spectral_bracket_half_core(G_hat, chi_hat, **kwargs)
    real_dtype = jnp.real(jnp.empty((), dtype=positive_ky.dtype)).dtype
    bracket_hat = (
        positive_ky
        if half_operands
        else _complete_hermitian_ky(positive_ky, ny_full, nx)
    )
    return jnp.asarray(kxfac, dtype=real_dtype) * bracket_hat


def _spectral_bracket_full_core(
    G_hat: jnp.ndarray,
    chi_hat: jnp.ndarray,
    *,
    kx_grid: jnp.ndarray,
    ky_grid: jnp.ndarray,
    dealias_mask: jnp.ndarray,
    kxfac: jnp.ndarray,
    fft_norm: float | None = None,
    radial_phase: jnp.ndarray | None = None,
    ny_full: int | None = None,
    nx_full: int | None = None,
    multiple_fields: bool,
    combine: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
) -> jnp.ndarray:
    """Return the bracket by full complex transforms on a two-sided ``ky`` axis.

    This route multiplies the whole two-sided spectrum in real space, so it has
    no half-spectrum form: a state carrying only ``ky >= 0`` is refused here
    rather than transformed as if its rows were the full axis, which would
    silently compute the bracket of a different field.
    """

    if nx_full is not None or is_half(int(jnp.asarray(ky_grid).shape[0]), ny_full):
        raise ValueError(
            "the full-complex bracket needs the two-sided ky axis; this grid "
            "stores the ky >= 0 half. Use the compressed real-FFT bracket "
            "(compressed_real_fft=True) with a half-spectrum state."
        )
    complex_dtype = jnp.result_type(G_hat, chi_hat, jnp.complex64)
    real_dtype = jnp.real(jnp.empty((), dtype=complex_dtype)).dtype
    imag = jnp.asarray(1j, dtype=complex_dtype)
    G_hat = jnp.asarray(G_hat, dtype=complex_dtype)
    chi_hat = jnp.asarray(chi_hat, dtype=complex_dtype)
    mask = jnp.asarray(dealias_mask, dtype=real_dtype)
    kx = jnp.asarray(kx_grid, dtype=real_dtype)
    ky = jnp.asarray(ky_grid, dtype=real_dtype)
    ifft_scale, fft_scale = _fft_scales(
        ky_grid, real_dtype=real_dtype, fft_norm=fft_norm
    )
    phase = None
    if radial_phase is not None:
        phase = jnp.asarray(radial_phase, dtype=complex_dtype)
        if tuple(phase.shape) != tuple(kx.shape):
            raise ValueError("radial_phase must have shape (ky, x)")

    kx_b = _broadcast_grid(kx, G_hat.ndim)
    ky_b = _broadcast_grid(ky, G_hat.ndim)
    grad_G = jnp.stack([imag * kx_b * G_hat, imag * ky_b * G_hat], axis=0)
    if phase is None:
        dG_dx, dG_dy = _ifft2_xy(grad_G) * ifft_scale
    else:
        dG_dx, dG_dy = _ifft2_xy_with_radial_phase(grad_G, phase) * ifft_scale

    kx_chi = _broadcast_grid(kx, chi_hat.ndim)
    ky_chi = _broadcast_grid(ky, chi_hat.ndim)
    grad_chi = jnp.stack([imag * kx_chi * chi_hat, imag * ky_chi * chi_hat], axis=0)
    if phase is None:
        dchi_dx, dchi_dy = _ifft2_xy(grad_chi) * ifft_scale
    else:
        dchi_dx, dchi_dy = _ifft2_xy_with_radial_phase(grad_chi, phase) * ifft_scale

    if multiple_fields:
        bracket = dG_dx[None, ...] * dchi_dy - dG_dy[None, ...] * dchi_dx
    else:
        bracket = dG_dx * dchi_dy - dG_dy * dchi_dx
    if combine is not None:
        bracket = combine(bracket)
    bracket_hat = (
        _fft2_xy(bracket)
        if phase is None
        else _fft2_xy_remove_radial_phase(bracket, phase)
    ) * fft_scale
    bracket_hat *= _broadcast_mask(mask, bracket_hat.ndim)
    return jnp.asarray(kxfac, dtype=real_dtype) * bracket_hat


def _spectral_bracket_multi_real_fft(
    G_hat: jnp.ndarray,
    chi_hat_stack: jnp.ndarray,
    combine: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    **kwargs,
) -> jnp.ndarray:
    """Bracket of ``G`` with each field of the stack.

    ``combine`` reduces the field axis of the real-space products (linear, so
    one forward FFT serves every field); without it each field keeps its own.
    """

    # Shared singleton batch axes trigger XLA:CPU YNN's f32 VJP reduction fault.
    # Keep the original GPU layout: squeezing increases its VJP temporary memory.
    axes = tuple(
        i
        for i, n in enumerate(G_hat.shape[:-3])
        if n == 1 and chi_hat_stack.shape[i + 1] == 1
    )
    field_axes = tuple(i + 1 for i in axes)

    def run(g, chi, combine):
        return _spectral_bracket_real_fft_core(
            g, chi, multiple_fields=True, combine=combine, **kwargs
        )

    def reduced(g, chi):
        def squeezed(products):  # the caller's sum sees the full batch shape
            return jnp.squeeze(combine(jnp.expand_dims(products, field_axes)), axes)

        result = run(
            jnp.squeeze(g, axis=axes),
            jnp.squeeze(chi, axis=field_axes),
            None if combine is None else squeezed,
        )
        return jnp.expand_dims(result, axis=field_axes if combine is None else axes)

    return lax.platform_dependent(
        G_hat,
        chi_hat_stack,
        cpu=reduced,
        default=lambda g, chi: run(g, chi, combine),
    )


def _spectral_bracket_multi_full(
    G_hat: jnp.ndarray,
    chi_hat_stack: jnp.ndarray,
    combine: Callable[[jnp.ndarray], jnp.ndarray] | None = None,
    **kwargs,
) -> jnp.ndarray:
    return _spectral_bracket_full_core(
        G_hat, chi_hat_stack, multiple_fields=True, combine=combine, **kwargs
    )


def _single_field(core: Callable[..., jnp.ndarray]) -> Callable[..., jnp.ndarray]:
    def bracket(G_hat: jnp.ndarray, chi_hat: jnp.ndarray, **kwargs) -> jnp.ndarray:
        chi = _broadcast_to_G(jnp.asarray(chi_hat), G_hat)
        return core(G_hat, chi, multiple_fields=False, **kwargs)

    return bracket


_spectral_bracket_real_fft = _single_field(_spectral_bracket_real_fft_core)
_spectral_bracket_full = _single_field(_spectral_bracket_full_core)


def _spectral_bracket(
    G_hat: jnp.ndarray,
    chi_hat: jnp.ndarray,
    *,
    compressed_real_fft: bool = True,
    **kwargs,
) -> jnp.ndarray:
    kernel = (
        _spectral_bracket_real_fft if compressed_real_fft else _spectral_bracket_full
    )
    return kernel(G_hat, chi_hat, **kwargs)
