"""Resolvent, exponential and phi functions of operators ``s_k M``: a scalar per index times a fixed matrix.

The operator is ``diag(s) (x) M`` acting on columns ``x[:, k]``. One eigendecomposition
``M = V diag(w) V^-1`` serves every scalar: ``(I - a s M)^-1 = V diag(1 / (1 - a s w)) V^-1``,
``exp(t s M) = V diag(exp(t s w)) V^-1`` and ``phi_j(t s M) = V diag(phi_j(t s w)) V^-1``, each two
small products and an elementwise factor, with nothing factored again when ``a`` or ``t`` changes.
The interface takes and returns arrays only.

A stack of matrices ``M[c, n, n]`` is applied class by class to ``x[c, n, K]``, with the leading
axes broadcast. The eigenbasis is built once on the host in float64; a matrix whose eigenvector
condition number exceeds ``max_condition`` (a defective matrix, for which the factors lose all
digits) is refused with that number. Derivatives with respect to ``x``, ``a``, ``t`` and ``s`` are
those of the ops (no custom rule); ``M`` is a constant.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_HI = jax.lax.Precision.HIGHEST
_SERIES = (
    24  # Taylor terms of phi_j; used for |z| < 1, where the recurrence loses digits
)


class ScaledEigenResolvent(NamedTuple):
    """Eigenvalues ``w[..., n]``, eigenvectors ``V`` and their inverse of ``M[..., n, n]``."""

    w: jnp.ndarray
    V: jnp.ndarray
    Vinv: jnp.ndarray
    condition: float  # largest 2-norm condition number of an eigenvector matrix

    def _apply(self, x: jnp.ndarray, factor: jnp.ndarray) -> jnp.ndarray:
        dtype = jnp.result_type(x.dtype, jnp.complex64)
        V, Vinv = self.V.astype(dtype), self.Vinv.astype(dtype)
        y = jnp.matmul(Vinv, x.astype(dtype), precision=_HI)
        return jnp.matmul(V, factor.astype(dtype) * y, precision=_HI)

    def _z(self, t, s) -> jnp.ndarray:
        """``t s w`` with ``w[..., n]`` broadcast against ``s[..., K]`` to ``(..., n, K)``."""
        return jnp.asarray(t) * jnp.asarray(s)[..., None, :] * self.w[..., :, None]

    def solve(self, x: jnp.ndarray, a, s) -> jnp.ndarray:
        """``(I - a s M)^-1 x`` column by column."""
        return self._apply(x, 1.0 / (1.0 - self._z(a, s)))

    def expm(self, x: jnp.ndarray, t, s) -> jnp.ndarray:
        """``exp(t s M) x``."""
        return self._apply(x, jnp.exp(self._z(t, s)))

    def phi(self, x: jnp.ndarray, t, s, j: int) -> jnp.ndarray:
        """``phi_j(t s M) x`` with ``phi_0 = exp`` and ``phi_{j+1}(z) = (phi_j(z) - 1/j!) / z``."""
        return self._apply(x, phi_function(self._z(t, s), j))


def scaled_eigen_resolvent(M, *, max_condition: float = 1e6) -> ScaledEigenResolvent:
    """Eigenbasis of ``M[..., n, n]`` (float64, once); refuses a basis worse than ``max_condition``."""
    mats = np.asarray(M)
    w, V = np.linalg.eig(mats.astype(np.complex128))
    Vinv = np.linalg.inv(V)
    cond = float(np.max(np.linalg.cond(V)))
    if not cond <= max_condition:  # also refuses a nan
        raise ValueError(
            f"M is (nearly) defective: eigenvector condition number {cond:.3g} "
            f"exceeds the limit {max_condition:.3g}; no usable eigenbasis"
        )
    return ScaledEigenResolvent(jnp.asarray(w), jnp.asarray(V), jnp.asarray(Vinv), cond)


def phi_function(z: jnp.ndarray, j: int) -> jnp.ndarray:
    """``phi_j(z) = sum_k z^k / (k + j)!``: the series for ``|z| < 1``, the recurrence beyond."""
    z = jnp.asarray(z)
    fact = [1.0]
    for i in range(1, j + _SERIES + 1):
        fact.append(fact[-1] * i)
    small = jnp.abs(z) < 1.0
    zs = jnp.where(small, z, 0.0)
    series = sum(zs**k / fact[k + j] for k in range(_SERIES))
    zb = jnp.where(small, 1.0, z)  # keeps the unused branch finite, and its derivative
    p = jnp.exp(zb)
    for i in range(j):
        p = (p - 1.0 / fact[i]) / zb
    return jnp.where(small, series, p)
