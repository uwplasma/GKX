"""Velocity-space basis and gyroaverage utilities."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax.scipy.special import gammaln, i0e
import numpy as np
import solvax  # noqa: F401  # before the first trace: CPU hangs of jax < 0.12


def laguerre(x: jnp.ndarray, l_max: int) -> jnp.ndarray:
    """Laguerre polynomials L_l(x) for l=0..l_max.

    Weight: exp(-x). Recurrence:
        L_0 = 1
        L_1 = 1 - x
        (l+1) L_{l+1} = (2l+1-x) L_l - l L_{l-1}
    """

    x = jnp.asarray(x)
    if l_max < 0:
        raise ValueError("l_max must be >= 0")
    if l_max == 0:
        return jnp.expand_dims(jnp.ones_like(x), axis=0)
    l0 = jnp.ones_like(x)
    l1 = 1.0 - x

    def step(carry, ell_idx):
        l_prev, l_curr = carry
        l_next = ((2.0 * ell_idx + 1.0 - x) * l_curr - ell_idx * l_prev) / (
            ell_idx + 1.0
        )
        return (l_curr, l_next), l_next

    _, tail = jax.lax.scan(step, (l0, l1), jnp.arange(1, l_max))
    return jnp.concatenate([l0[None, ...], l1[None, ...], tail], axis=0)


def hermite_ladder_coeffs(n_max: int) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return sqrt(n+1) and sqrt(n) arrays for Hermite ladder operators."""

    if n_max < 0:
        raise ValueError("n_max must be >= 0")
    n = jnp.arange(0, n_max + 1)
    return jnp.sqrt(n + 1.0), jnp.sqrt(n)


def gamma0(b: jnp.ndarray) -> jnp.ndarray:
    """Compute Gamma_0(b) = exp(-b) I_0(b) using i0e for stability."""

    b = jnp.asarray(b)
    return i0e(b)


def bessel_j0(x: jnp.ndarray, *, xp: Any = jnp) -> jnp.ndarray:
    """Return J0(x) using a Cephes-style approximation (Cephes-compatible).

    ``xp`` selects the array namespace. The default stages the evaluation onto
    the device; passing ``numpy`` evaluates the identical expression on the
    host, which one-shot cache construction uses to avoid compiling a kernel
    per polynomial term. Every operation here is arithmetic, ``sqrt``, ``cos``
    or ``sin``, which both libraries evaluate identically in float64.
    """

    x = xp.asarray(x)
    ax = xp.abs(x)
    y = x * x
    r = 57568490574.0 + y * (
        -13362590354.0
        + y * (651619640.7 + y * (-11214424.18 + y * (77392.33017 + y * -184.9052456)))
    )
    s = 57568490411.0 + y * (
        1029532985.0 + y * (9494680.718 + y * (59272.64853 + y * (267.8532712 + y)))
    )
    res_small = r / s
    z = 8.0 / xp.maximum(ax, 1.0e-30)
    y2 = z * z
    xx = ax - 0.785398164
    p = 1.0 + y2 * (
        -0.1098628627e-2
        + y2 * (0.2734510407e-4 + y2 * (-0.2073370639e-5 + y2 * 0.2093887211e-6))
    )
    q = -0.1562499995e-1 + y2 * (
        0.1430488765e-3
        + y2 * (-0.6911147651e-5 + y2 * (0.7621095161e-6 + y2 * -0.934945152e-7))
    )
    res_large = xp.sqrt(0.636619772 / xp.maximum(ax, 1.0e-30)) * (
        xp.cos(xx) * p - z * xp.sin(xx) * q
    )
    out = xp.where(ax < 8.0, res_small, res_large)
    return xp.where(xp.isfinite(out), out, res_small)


def bessel_j1(x: jnp.ndarray, *, xp: Any = jnp) -> jnp.ndarray:
    """Return J1(x) using a Cephes-style approximation (Cephes-compatible).

    ``xp`` selects the array namespace, as in :func:`bessel_j0`.
    """

    x = xp.asarray(x)
    ax = xp.abs(x)
    y = x * x
    r = 72362614232.0 + y * (
        -7895059235.0
        + y * (242396853.1 + y * (-2972611.439 + y * (15704.48260 + y * -30.16036606)))
    )
    s = 144725228442.0 + y * (
        2300535178.0 + y * (18583304.74 + y * (99447.43394 + y * (376.9991397 + y)))
    )
    res_small = x * (r / s)
    z = 8.0 / xp.maximum(ax, 1.0e-30)
    y2 = z * z
    xx = ax - 2.356194491
    p = 1.0 + y2 * (
        0.183105e-2
        + y2 * (-0.3516396496e-4 + y2 * (0.2457520174e-5 + y2 * -0.240337019e-6))
    )
    q = 0.04687499995 + y2 * (
        -0.2002690873e-3
        + y2 * (0.8449199096e-5 + y2 * (-0.88228987e-6 + y2 * 0.105787412e-6))
    )
    res_large = xp.sqrt(0.636619772 / xp.maximum(ax, 1.0e-30)) * (
        xp.cos(xx) * p - z * xp.sin(xx) * q
    )
    res_large = xp.where(x < 0.0, -res_large, res_large)
    out = xp.where(ax < 8.0, res_small, res_large)
    return xp.where(xp.isfinite(out), out, res_small)


def _gyro_bessel_factors(
    alpha2: jnp.ndarray, *, xp: Any = jnp
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return ``J0(sqrt(alpha2))`` and ``J1(sqrt(alpha2))/sqrt(alpha2)``.

    ``xp`` selects the array namespace, as in :func:`bessel_j0`.
    """

    alpha2 = xp.asarray(alpha2)
    small = alpha2 < 1.0e-4
    safe_alpha = xp.sqrt(xp.where(small, 1.0, alpha2))
    alpha4 = alpha2 * alpha2
    alpha6 = alpha4 * alpha2
    j0_series = 1.0 - 0.25 * alpha2 + alpha4 / 64.0 - alpha6 / 2304.0
    j1_over_alpha_series = 0.5 - alpha2 / 16.0 + alpha4 / 384.0 - alpha6 / 18432.0
    j0 = xp.where(small, j0_series, bessel_j0(safe_alpha, xp=xp))
    j1_over_alpha = xp.where(
        small, j1_over_alpha_series, bessel_j1(safe_alpha, xp=xp) / safe_alpha
    )
    return j0, j1_over_alpha


def bessel_laguerre_kernels(bessel_argument: jnp.ndarray, n_max: int) -> jnp.ndarray:
    r"""Return finite-Larmor Bessel--Laguerre kernels through order ``n_max``.

    The coefficients

    .. math::

       K_n(b) = \exp(-b^2/4)\frac{(b^2/4)^n}{n!}

    expand :math:`J_0(B\sqrt{x})` in ordinary Laguerre polynomials, where
    :math:`B=k_\perp v_{\mathrm{th}}/\Omega`. A recurrence
    avoids factorial overflow and preserves the exact ``b=0`` limit.  The leading
    axis indexes ``n=0, ..., n_max``.

    References
    ----------
    Frei et al., *Journal of Plasma Physics* 87, 905870501 (2021), Eq. (2.13).
    """

    if n_max < 0:
        raise ValueError("n_max must be >= 0")
    b = jnp.asarray(bessel_argument)
    if not jnp.issubdtype(b.dtype, jnp.inexact):
        b = b.astype(jnp.float32)
    argument = 0.25 * b * b
    kernel0 = jnp.exp(-argument)
    if n_max == 0:
        return kernel0[None, ...]

    def step(kernel, order):
        next_kernel = kernel * argument / order
        return next_kernel, next_kernel

    _, tail = jax.lax.scan(
        step,
        kernel0,
        jnp.arange(1, n_max + 1, dtype=argument.dtype),
    )
    return jnp.concatenate([kernel0[None, ...], tail], axis=0)


def associated_bessel_laguerre_coefficients(
    bessel_argument: jnp.ndarray,
    bessel_order: int,
    n_max: int,
) -> jnp.ndarray:
    r"""Return coefficients of the associated-Laguerre expansion of ``J_m``.

    For ``m = bessel_order``, the returned coefficients are

    .. math::

       A_n^m(b) = \frac{n!}{(n+m)!}\left(\frac{b}{2}\right)^m K_n(b),

    so that :math:`J_m(B\sqrt{x}) = x^{m/2}\sum_n A_n^m L_n^m(x)`, with
    :math:`B=k_\perp v_{\mathrm{th}}/\Omega`.
    The leading axis indexes ``n=0, ..., n_max``.
    """

    if bessel_order < 0:
        raise ValueError("bessel_order must be >= 0")
    if n_max < 0:
        raise ValueError("n_max must be >= 0")
    b = jnp.asarray(bessel_argument)
    if not jnp.issubdtype(b.dtype, jnp.inexact):
        b = b.astype(jnp.float32)
    half_b = 0.5 * b
    argument = half_b * half_b
    coefficient0 = (
        jnp.exp(-argument - gammaln(jnp.asarray(bessel_order + 1, dtype=b.dtype)))
        * half_b**bessel_order
    )
    if n_max == 0:
        return coefficient0[None, ...]

    def step(coefficient, denominator):
        next_coefficient = coefficient * argument / denominator
        return next_coefficient, next_coefficient

    _, tail = jax.lax.scan(
        step,
        coefficient0,
        jnp.arange(
            bessel_order + 1,
            bessel_order + n_max + 1,
            dtype=argument.dtype,
        ),
    )
    return jnp.concatenate([coefficient0[None, ...], tail], axis=0)


def J_l_all(b: jnp.ndarray, l_max: int) -> jnp.ndarray:
    """Gyroaveraging coefficients matching the Laguerre-Hermite quadrature convention."""

    if l_max < 0:
        raise ValueError("l_max must be >= 0")
    b = jnp.asarray(b)
    ell = jnp.arange(l_max + 1, dtype=b.dtype)
    l_shape = (l_max + 1,) + (1,) * b.ndim
    ell = ell.reshape(l_shape)
    sign = jnp.where((ell % 2) == 0, 1.0, -1.0)
    half_b = 0.5 * b
    half_b_safe = jnp.where(half_b > 0.0, half_b, 1.0)
    log_abs = (
        ell * jnp.log(half_b_safe[None, ...]) - gammaln(ell + 1.0) - half_b[None, ...]
    )
    orders = jnp.arange(1, l_max + 1, dtype=b.dtype).reshape((l_max,) + (1,) * b.ndim)
    ratios = -jnp.broadcast_to(half_b, (l_max,) + b.shape) / orders
    powers = jnp.concatenate([jnp.ones_like(half_b)[None], jnp.cumprod(ratios, axis=0)])
    recurrent = jnp.exp(-half_b)[None] * powers
    return jnp.where((half_b < 1.0e-4)[None], recurrent, sign * jnp.exp(log_abs))


def laguerre_gyroaverage_neighbors(
    coefficients: jnp.ndarray,
    b: jnp.ndarray,
    *,
    axis: int,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    r"""Return the lower and upper Laguerre neighbors of gyroaverage coefficients.

    The upper neighbor at the truncation boundary is known analytically even
    though the corresponding distribution moment is not retained. For
    :math:`\mathcal J_\ell=(-1)^\ell e^{-b/2}(b/2)^\ell/\ell!`, it is
    :math:`\mathcal J_{L}=-\mathcal J_{L-1}(b/2)/L`. Zero-padding that value
    drops a physical term from the highest retained diamagnetic-drive equation.
    """

    values = jnp.moveaxis(jnp.asarray(coefficients), axis, 0)
    if values.shape[0] < 1:
        raise ValueError("Laguerre coefficient axis must be non-empty")
    b_arr = jnp.asarray(b, dtype=values.dtype)
    lower = jnp.concatenate([jnp.zeros_like(values[:1]), values[:-1]], axis=0)
    order = jnp.asarray(values.shape[0], dtype=values.dtype)
    boundary = -values[-1] * (0.5 * b_arr) / order
    upper = jnp.concatenate([values[1:], boundary[None, ...]], axis=0)
    return jnp.moveaxis(lower, 0, axis), jnp.moveaxis(upper, 0, axis)


def laguerre_quadrature_count(nl: int) -> int:
    """Default number of Laguerre quadrature points."""

    return max(1, 3 * nl // 2 - 1)


def laguerre_scaled_functions(x: np.ndarray, n_max: int) -> np.ndarray:
    r"""Scaled Laguerre functions :math:`\tilde L_n(x)=e^{-x/2}L_n(x)`.

    The exponential rides along in the seed of the standard three-term
    recurrence instead of being applied afterwards, so the bare :math:`L_n(x)`
    is never formed -- it reaches :math:`10^{18}` at the outermost Gauss node
    of even a modest grid. Szego's bound gives :math:`|\tilde L_n(x)|\le 1` for
    :math:`x\ge 0`, so every intermediate here is O(1):

    .. math::
        \tilde L_0 = e^{-x/2},\qquad \tilde L_1 = (1-x)\,e^{-x/2},\\
        (n+1)\,\tilde L_{n+1} = (2n+1-x)\,\tilde L_n - n\,\tilde L_{n-1}.

    Returns an array of shape ``(n_max + 1, x.size)``.
    """

    if n_max < 0:
        raise ValueError("n_max must be >= 0")
    x = np.asarray(x, dtype=float)
    out = np.zeros((n_max + 1, x.size), dtype=float)
    out[0] = np.exp(-0.5 * x)
    if n_max >= 1:
        out[1] = (1.0 - x) * out[0]
    for n in range(1, n_max):
        out[n + 1] = ((2.0 * n + 1.0 - x) * out[n] - n * out[n - 1]) / (n + 1.0)
    return out


def laguerre_transform(nl: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Return Laguerre transform matrices and roots.

    The Gauss-Laguerre weight :math:`e^{-x}` is split evenly between the two
    matrices, which are therefore built from the scaled functions
    :math:`\tilde L_\ell=e^{-x/2}L_\ell` and the rescaled weights
    :math:`\tilde W_j=w_j e^{x_j}`:

    .. math::
        \mathrm{to\_grid}[\ell,j] = (-1)^\ell\,\tilde L_\ell(x_j),\qquad
        \mathrm{to\_spectral}[j,\ell] = (-1)^\ell\,\tilde L_\ell(x_j)\,\tilde W_j.

    ``to_grid @ to_spectral`` is the identity, exactly as it is for the unsplit
    pair :math:`L_\ell(x_j)` / :math:`L_\ell(x_j)w_j`, and so is every
    ``to_spectral @ diag(f(x)) @ to_grid`` round trip through a pointwise
    factor on the quadrature grid: the two :math:`e^{\mp x/2}` cancel. Since
    each nonlinear bracket carries exactly one factor of the transformed
    distribution against gyroaverage fields built directly from ``roots``, the
    split is invisible to the physics. What it buys is conditioning --
    ``cond(to_grid)`` stays under 20 instead of hitting 9e18 at ``nl=20``,
    where the unsplit form has no correct digits left.

    The intermediate grid values are consequently :math:`e^{-x_j/2}g(x_j)`
    rather than :math:`g(x_j)`, so anything comparing raw quadrature-grid
    values against an implementation that carries the weight separately has to
    undo that factor first.

    The :math:`(-1)^\ell` sign is the established GKX runtime convention that
    the shipped collision tables are keyed to (the ``laguerre_convention``
    fields under ``gkx/data``), and is preserved here unchanged.
    """

    if nl < 1:
        raise ValueError("nl must be >= 1")
    nj = laguerre_quadrature_count(nl)
    jac = np.zeros((nj, nj), dtype=float)
    for i in range(nj - 1):
        jac[i, i] = 2.0 * i + 1.0
        jac[i, i + 1] = i + 1.0
        jac[i + 1, i] = i + 1.0
    jac[nj - 1, nj - 1] = 2.0 * nj - 1.0

    evals = np.linalg.eigvalsh(jac)
    roots = np.sort(np.abs(evals)).astype(float)

    # The weights are the analytic Gauss-Laguerre ones, not the Golub-Welsch
    # eigenvector entries: the true w_j ~ e^{-x_j} is ~1e-54 at the outermost
    # node, far below the ~1e-16 relative accuracy of an eigenvector
    # component, so those entries are pure noise there. In scaled form
    # W_j = x_j / [(nj+1)^2 Ltilde_{nj+1}(x_j)^2] stays O(10) throughout.
    scaled = laguerre_scaled_functions(roots, max(nl - 1, nj + 1))
    weights = roots / (((nj + 1.0) ** 2) * scaled[nj + 1] ** 2)

    sign = ((-1.0) ** np.arange(nl))[:, None]
    to_grid = sign * scaled[:nl]
    to_spectral = np.ascontiguousarray((to_grid * weights[None, :]).T)

    _check_laguerre_transform_conditioning(to_grid, to_spectral, nl)
    return to_grid, to_spectral, roots


def mu_grid_nodes(nmu: int, vperp_max: float) -> tuple[np.ndarray, np.ndarray]:
    r"""Nodes :math:`\hat\mu_j` and scaled weights :math:`w_j e^{\hat\mu_j}` of the mu grid.

    The rule integrates against :math:`e^{-\hat\mu}` exactly for polynomials of
    degree :math:`2 n_\mu - 1`. A finite ``vperp_max`` truncates it to
    :math:`[0, v_{\perp,\max}^2/2]`;
    ``inf`` gives the standard Gauss-Laguerre rule, whose weights are returned
    in the scaled form :math:`w_j e^{\hat\mu_j}` because :math:`w_j` itself
    underflows.
    """

    if nmu < 1:
        raise ValueError("nmu must be >= 1")
    if np.isinf(vperp_max):
        jac = np.diag(2.0 * np.arange(nmu) + 1.0) + np.diag(np.arange(1.0, nmu), 1)
        x = np.linalg.eigvalsh(jac + np.triu(jac, 1).T)
        scaled = laguerre_scaled_functions(x, nmu + 1)
        return x, x / (((nmu + 1.0) ** 2) * scaled[nmu + 1] ** 2)
    if vperp_max <= 0.0:
        raise ValueError("vperp_max must be positive")
    # Lanczos/Stieltjes on a fine Gauss-Legendre discretization of the weight.
    t, wt = np.polynomial.legendre.leggauss(256)
    xmax = 0.5 * vperp_max**2
    pts, mass = (
        0.5 * xmax * (t + 1.0),
        0.5 * xmax * wt * np.exp(-0.5 * xmax * (t + 1.0)),
    )
    q_old, q = np.zeros_like(pts), np.full_like(pts, 1.0 / np.sqrt(mass.sum()))
    alpha, beta = np.zeros(nmu), np.zeros(nmu - 1)
    for k in range(nmu):
        alpha[k] = np.sum(mass * pts * q * q)
        if k == nmu - 1:
            break
        r = (pts - alpha[k]) * q - (beta[k - 1] * q_old if k else 0.0)
        beta[k] = np.sqrt(np.sum(mass * r * r))
        q_old, q = q, r / beta[k]
    vals, vecs = np.linalg.eigh(np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1))
    return vals, mass.sum() * vecs[0] ** 2 * np.exp(vals)


def mu_grid_gyro_factors(
    vperp_max: float,
    b: Any,
    bmag: Any,
    nmu: int,
    real_dtype: Any,
    xp: Any,
) -> tuple[Any, ...]:
    r"""Gyro factors of the nodal mu grid, in the slots of the Laguerre ones.

    The state is the node amplitude scaled by :math:`a_j=\sqrt{(B/B_0)\,w_j
    e^{\hat\mu_j}}`, so the Laguerre field sums apply unchanged with
    :math:`J_j=a_j e^{-\mu_j B/2} J_0(\alpha_j)` and
    :math:`J^B_j=2\mu_j B\,a_j e^{-\mu_j B/2} J_1(\alpha_j)/\alpha_j`,
    :math:`\alpha_j^2=2\mu_j B\,b`. Returns ``(Jl, JlB, to_grid, to_spectral,
    roots, j0, j1_over_alpha)``; the transforms are identities.
    """

    nodes, scaled_weights = mu_grid_nodes(nmu, float(vperp_max))
    roots = xp.asarray(nodes, dtype=real_dtype)
    energy = (roots[:, None] * bmag[None, :])[None, :, None, None, :]  # mu_j B(z)
    weight = xp.asarray(scaled_weights, dtype=real_dtype)[:, None] * bmag[None, :]
    amp = xp.sqrt(weight)[None, :, None, None, :] * xp.exp(-0.5 * energy)
    alpha2 = xp.maximum(0.0, 2.0 * energy * b[:, None, ...])
    j0, j1a = (f.astype(real_dtype) for f in _gyro_bessel_factors(alpha2, xp=xp))
    eye = xp.eye(nmu, dtype=real_dtype)
    return amp * j0, amp * 2.0 * energy * j1a, eye, eye, roots, j0, j1a


def mu_grid_laguerre_modes(nodes: Any, scaled_weights: Any, bmag: Any, n_l: int) -> Any:
    r"""Node values ``a_j e^{-x_j/2} (-1)^l L_l(x_j)`` of Laguerre moment ``l``, shape ``(l, nmu, Nz)``.

    Their sums against ``J_j`` give the Laguerre moments of a nodal state
    (``P_l = sum_j mode_l,j G_j``) and, as a seed, a nodal state that carries
    Laguerre moment ``l`` (orthonormal up to the ``vperp_max`` truncation).
    """

    x = nodes[:, None] * bmag[None, :]
    amp = np.sqrt(bmag[None, :] * scaled_weights[:, None]) * np.exp(-0.5 * x)
    sign = ((-1.0) ** np.arange(n_l))[:, None, None]
    return sign * np.asarray(laguerre(x, n_l - 1)) * amp[None]


def mu_grid_lb_rate(nodes: Any, scaled_weights: Any, bmag: Any) -> Any:
    r"""Perpendicular Lenard-Bernstein rate ``R(z)`` on the nodes, shape ``(nmu, nmu, Nz)``.

    With ``beta = B/B0`` and ``u = e^{beta mu/2} G`` the operator is
    ``d_t u = (2/beta) e^{beta mu} d_mu[mu e^{-beta mu} d_mu u]`` (eigenvalues ``-2 l``
    on ``u = L_l(beta mu)``). Discretized by summation by parts,
    ``M d_t u = -D^T diag(kappa) D u`` with the Lagrange derivative matrix ``D``,
    ``M_j = w_j e^{mu_j - beta mu_j}`` and ``kappa_j = (2/beta) mu_j M_j``, it conserves
    ``sum_j M_j u_j`` exactly, annihilates ``u = 1`` and has ``u^T M R u >= 0``.
    Returned for the scaled amplitude ``a G`` (``a_j = sqrt(beta w_j e^{mu_j})``).
    """

    x = np.asarray(nodes)
    n = x.size
    diff = x[:, None] - x[None, :] + np.eye(n)
    bary = 1.0 / np.prod(diff, axis=1)
    off = (bary[None, :] / bary[:, None]) / diff
    off = off - np.diag(np.diag(off))
    deriv = off - np.diag(off.sum(axis=1))
    beta = np.asarray(bmag)[None, :]
    mass = scaled_weights[:, None] * np.exp(-beta * x[:, None])  # (n, Nz)
    kappa = 2.0 / beta * x[:, None] * mass
    stiff = np.einsum("ji,jz,jk->ikz", deriv, kappa, deriv)
    half = np.exp(0.5 * beta * x[:, None])
    amp = np.sqrt(beta * scaled_weights[:, None])
    rate = amp[:, None, :] / half[:, None, :] * (stiff / mass[:, None, :])
    return rate * (half / amp)[None, :, :]


# Round-trip accuracy that still leaves headroom below the physics tolerances.
_LAGUERRE_ROUNDTRIP_TOLERANCE = 1.0e-8


def _check_laguerre_transform_conditioning(
    to_grid: np.ndarray, to_spectral: np.ndarray, nl: int
) -> None:
    """Reject a Laguerre transform that has lost its round-trip identity.

    A tripwire, not a limit: with the scaled recurrence and the analytic
    weights the measured error is 7e-14 at ``nl = 16``, 7e-13 at 32 and 1e-11
    at 96, so the ``1e-8`` tolerance is orders of magnitude away from anything
    a healthy build produces. It exists because the previous unweighted
    construction degraded *silently* -- 4e-10 at ``nl = 17``, 1e-3 at 20, and
    total garbage by 24, with no error raised and no visible symptom in the
    physics -- and that failure mode must not be able to return unnoticed.

    The remaining hard limit is the seed ``exp(-x/2)`` underflowing float64
    once the largest node passes ``x ~ 1490``, around ``nl ~ 250``; the same
    check catches it.

    The cost is one small matrix product per cache build.
    """

    identity_error = float(
        np.abs(to_grid @ to_spectral - np.eye(nl, dtype=float)).max()
    )
    if (
        not np.isfinite(identity_error)
        or identity_error > _LAGUERRE_ROUNDTRIP_TOLERANCE
    ):
        raise ValueError(
            f"Laguerre transform for nl={nl} is numerically unusable: the "
            f"round-trip identity error is {identity_error:.3e}, not finite or above the "
            f"{_LAGUERRE_ROUNDTRIP_TOLERANCE:.0e} tolerance. The scaled "
            "recurrence holds to ~1e-11 through nl=96, so this means either "
            "the exp(-x/2) seed has underflowed (expected only past nl~250) "
            "or the construction has regressed."
        )


# Nonlinear Laguerre quadrature kernels live with the velocity basis they transform.


def _laguerre_contract_axis1(state: jnp.ndarray, matrix: jnp.ndarray) -> jnp.ndarray:
    """Contract ``state`` axis 1 with ``matrix`` row axis, left to right.

    This is ``einsum("s a m y x z,a b -> s b m y x z")`` written as an explicit
    accumulation over ``a``. The contraction is tiny (``Nl`` is single digit)
    but the free axis is the whole perpendicular-parallel grid, so XLA's dot
    emitter runs it as a degenerate GEMM that streams the state through a
    library kernel instead of fusing it. Spelling the same sum as broadcast
    multiply-adds keeps it a single fusible loop.

    The accumulation runs ``a = 0, 1, ...``, the order a ``dot_general``
    reduction over that axis uses, so this returns the same bits as the
    ``Precision.HIGHEST`` einsum it replaces rather than merely the same value:
    the whole nonlinear RHS, the linear RHS, the field solve and a hand-built
    RK3 step are bitwise unchanged across it, in float32 and in x64. Only
    inside ``lax.scan`` do last bits move, and there the scan's compiled step
    already differs from the same step unrolled by more than this change moves
    it -- compiler scheduling freedom that the unmodified code has too, not a
    different contraction.

    Keep the loop written out. A ``dot_general`` here is both slower and, on
    Ampere and later NVIDIA GPUs, silently lowered to TF32 unless it is pinned;
    broadcast multiply-adds have nothing to lower.
    """

    state = jnp.asarray(state)
    matrix = jnp.asarray(matrix)
    if state.ndim != 6 or matrix.ndim != 2:
        raise ValueError(
            "Laguerre contraction expects a 6D state and a 2D transform matrix"
        )
    out_shape = (1, matrix.shape[1]) + (1,) * (state.ndim - 2)
    total = None
    for index in range(matrix.shape[0]):
        term = state[:, index][:, None, ...] * jnp.reshape(matrix[index], out_shape)
        total = term if total is None else total + term
    if total is None:  # pragma: no cover - Nl is always at least one
        raise ValueError("Laguerre transform matrix cannot be empty")
    return total


def _laguerre_to_grid(G: jnp.ndarray, laguerre_to_grid: jnp.ndarray) -> jnp.ndarray:
    """Transform Laguerre moments to the muB quadrature grid.

    The barrier keeps the contraction a separate pass from whatever reads its
    result. Its only consumer is the nonlinear bracket, which reads the grid
    values through the transpose that moves ``z`` off the minor axis for the
    perpendicular transform. Fused, that made the contraction re-read the
    moment array once per Laguerre point at the transpose's stride -- one cache
    line fetched per eight bytes used. Kept apart, the contraction streams the
    moments contiguously and the transpose becomes XLA's own blocked copy.
    """

    return jax.lax.optimization_barrier(_laguerre_contract_axis1(G, laguerre_to_grid))


def _laguerre_to_spectral(
    g_mu: jnp.ndarray, laguerre_to_spectral: jnp.ndarray
) -> jnp.ndarray:
    """Transform muB quadrature-grid values back to Laguerre moments."""
    return _laguerre_contract_axis1(g_mu, laguerre_to_spectral)


def _broadcast_roots(roots: jnp.ndarray) -> jnp.ndarray:
    """Broadcast 1-D Laguerre roots ``(Nl,)`` or 2-D nodal energies ``(Nmu, Nz)``."""
    roots = jnp.asarray(roots)
    if roots.ndim == 0:
        return roots[None, None, None, None, None]
    if roots.ndim == 1:
        return roots[None, :, None, None, None]
    if roots.ndim == 2:
        return roots[None, :, None, None, :]
    raise ValueError(f"unexpected laguerre_roots rank {roots.ndim}; expected 1 or 2")


def _laguerre_j0_field(
    field: jnp.ndarray,
    b: jnp.ndarray,
    roots: jnp.ndarray,
    factor: float,
) -> jnp.ndarray:
    """Apply J0(field) on the Laguerre quadrature grid."""
    b = jnp.asarray(b)
    field = jnp.asarray(field)
    if b.ndim == 3:
        b = b[None, ...]
    alpha2 = jnp.maximum(0.0, 2.0 * _broadcast_roots(roots) * b[:, None, ...])
    j0, _j1_over_alpha = _gyro_bessel_factors(alpha2)
    field_b = field[None, None, ...]
    return j0 * field_b * jnp.asarray(factor, dtype=field.dtype)


def _laguerre_j0_field_precomputed(
    field: jnp.ndarray,
    j0: jnp.ndarray,
    factor: float,
) -> jnp.ndarray:
    field = jnp.asarray(field)
    field_b = field[None, None, ...]
    return j0 * field_b * jnp.asarray(factor, dtype=field.dtype)


def _laguerre_bpar_correction(
    bpar: jnp.ndarray,
    b: jnp.ndarray,
    roots: jnp.ndarray,
    tz: jnp.ndarray,
    factor: float,
) -> jnp.ndarray:
    """Return the bpar correction term on the Laguerre quadrature grid."""
    b = jnp.asarray(b)
    bpar = jnp.asarray(bpar)
    if b.ndim == 3:
        b = b[None, ...]
    tz_arr = jnp.asarray(tz)
    if tz_arr.ndim == 0:
        tz_arr = tz_arr[None]
    roots_b = _broadcast_roots(roots)
    alpha2 = jnp.maximum(0.0, 2.0 * roots_b * b[:, None, ...])
    _j0, j1_over_alpha = _gyro_bessel_factors(alpha2)
    coeff = tz_arr[:, None, None, None, None] * 2.0 * roots_b * j1_over_alpha
    bpar_b = bpar[None, None, ...]
    return coeff * bpar_b * jnp.asarray(factor, dtype=bpar.dtype)


def _laguerre_bpar_correction_precomputed(
    bpar: jnp.ndarray,
    j1_over_alpha: jnp.ndarray,
    roots: jnp.ndarray,
    tz: jnp.ndarray,
    factor: float,
) -> jnp.ndarray:
    bpar = jnp.asarray(bpar)
    tz_arr = jnp.asarray(tz)
    if tz_arr.ndim == 0:
        tz_arr = tz_arr[None]
    coeff = (
        tz_arr[:, None, None, None, None]
        * 2.0
        * _broadcast_roots(roots)
        * j1_over_alpha
    )
    bpar_b = bpar[None, None, ...]
    return coeff * bpar_b * jnp.asarray(factor, dtype=bpar.dtype)
