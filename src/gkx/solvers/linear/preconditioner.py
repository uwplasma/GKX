"""The ``pr3-cm`` structured preconditioner, for shift-invert and the implicit step.

The design
----------
``pr3-cm`` is a right preconditioner for ``B = A - sigma I``. It splits the
linear operator into two halves that are each invertible in closed form and
sweeps between them:

``S~``  streaming and hypercollisions, **plus the z-mean of the drift
        diagonal**: what :func:`gkx.solvers.linear.implicit.
        _build_shifted_hermite_preconditioner` inverts with collisions off
        (spectral in z, tridiagonal in the Hermite index). Moving that mean
        into this half is what the ``-cm`` suffix names.
``D~``  everything else at one z: drift with its exact ``omega_d(z)``, mirror,
        diamagnetic drive, end damping, collisions and the local field
        response, minus the z-mean drift that ``S~`` took. This half is
        z-local: one dense ``(species l, m)`` block per ``(ky, kx, z)``.

With ``s1 = sigma/2 - alpha`` one Peaceman-Rachford double sweep of
``(S~ - s1)`` and ``(D~ - s1)`` costs one solve of each half and no operator
application; ``pr3-cm`` is three sweeps started from zero. The implicit step
solves ``(I - dt A) x = b``, i.e. ``-dt (A - 1/dt) x = b``, so it uses
``-(1/dt) pr3(sigma = 1/dt)``.

The z-local block
-----------------
Without collisions the field-free part of ``D~`` is block-tridiagonal in the
(species-folded) Laguerre index with ``Nm x Nm`` blocks, and the field part is
``R F``: ``F`` maps the state at one z to the active fields there and ``R``
maps those fields back, rank one per active field. ``D~ - s1`` is then solved
exactly by block-Thomas plus a rank-``r`` Woodbury correction
(``r`` = number of active fields). Collisions couple the Laguerre index
through their conserving moments, so with collisions on (or a nodal mu grid)
the blocks are probed whole and inverted densely.

Setup
-----
Everything is built on the device, in one jitted function of
``(v0, cache, params, terms, sigma)``:

* the tridiagonal blocks from ``3 Nm`` probes of the field-free z-local
  operator (columns coloured by Laguerre index mod 3; each row block meets one
  column of each colour), the dense blocks from ``Nl Nm`` probes;
* ``R`` from one unit field everywhere, ``F`` from the transpose of the field
  solve against unit cotangents (both z-local, so one call covers every block);
* the factorization from ``s1``, which is the only ``sigma``-dependent piece:
  a traced ``dt`` reuses the compiled setup.

The factors are wrapped in ``stop_gradient``: a derivative of a preconditioned
solve never needs the derivative of the preconditioner. Eager callers also get
a measured defect of the block model against the operator on a random vector,
which refuses an operator that is not z-local and sends a structure the rule
misjudged to the dense blocks.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.params import (
    PR3_PRECOND_NAMES,
    LinearParams,
    linear_terms_to_term_config,
)
from gkx.terms.assembly import (
    assemble_rhs_cached,
    assemble_rhs_cached_with_fields,
    compute_fields_cached,
)
from gkx.terms.config import FieldState, TermConfig

__all__ = [
    "PR3_BLOCK_SOLVE_CHOICES",
    "PR3_MAX_FACTOR_BYTES",
    "PR3_PRECOND_NAMES",
    "Pr3Factors",
    "build_pr3_apply",
    "build_pr3_factors",
    "pr3_factor_bytes",
    "pr3_implicit_preconditioner",
    "pr3_or",
]

PR3_BLOCK_SOLVE_CHOICES: tuple[str, ...] = ("auto", "block-thomas", "dense")
PR3_SWEEPS: int = 3
# Factor storage above which pr3-cm is refused (and never picked by "auto").
PR3_MAX_FACTOR_BYTES: int = 4 * 2**30
# A block model within this relative error of the operator is accepted outright;
# above it, it is held to 10x the dense model's defect (the round-off floor at
# the working precision), and a dense defect above max(this, sqrt(eps)) means
# the operator is not z-local (float32 GPU products default to TF32).
_LOCALITY_DEFECT_TOL: float = 1.0e-8
_NOT_Z_LOCAL = (
    "the pr3-cm preconditioner splits the operator into a spectral streaming "
    "half and a z-local half, and this operator's non-streaming part is not "
    "z-local (zonal rows under adiabatic electrons); use 'hermite-line' or the "
    "diagonal preconditioner "
)


class Pr3Factors(NamedTuple):
    """Everything :func:`build_pr3_apply` needs, as one pytree argument.

    ``blocks`` is the block-Thomas factorization of the field-free
    ``D~ - s1`` (with ``tr = (D0 - s1)^-1 R``, ``f = F`` and ``cap`` the
    inverse ``r x r`` Woodbury capacitance), or the dense inverse of the whole
    ``D~ - s1`` with the three Woodbury leaves ``None``.
    """

    alpha: jax.Array
    s1: jax.Array
    blocks: Any
    tr: jax.Array | None
    f: jax.Array | None
    cap: jax.Array | None


def _block_shape(state_shape: tuple[int, ...]) -> tuple[int, ...]:
    """``(1, species*Nl, Nm, Ny, Nx, Nz)``: fields couple species at one z."""

    if len(state_shape) == 5:
        return (1, *state_shape)
    ns, nl, *rest = state_shape
    return (1, ns * nl, *rest)


def _to_blocks(x: jnp.ndarray, shape: tuple[int, ...]) -> jnp.ndarray:
    """One state -> ``(nblocks, L*Nm)`` z-local rows."""

    _one, nl, nm, ny, nx, nz = shape
    x = x.reshape(nl, nm, ny, nx, nz)
    return jnp.transpose(x, (2, 3, 4, 0, 1)).reshape(ny * nx * nz, nl * nm)


def _from_blocks(y: jnp.ndarray, shape: tuple[int, ...]) -> jnp.ndarray:
    """Inverse of :func:`_to_blocks`, as a flat state vector."""

    _one, nl, nm, ny, nx, nz = shape
    y = y.reshape(ny, nx, nz, nl, nm)
    return jnp.transpose(y, (3, 4, 0, 1, 2)).reshape(-1)


def _z_local_terms(term_cfg: TermConfig) -> TermConfig:
    """The ``D~`` half: every term except streaming and hypercollisions."""

    return replace(term_cfg, streaming=0.0, hypercollisions=0.0)


def _line_terms(term_cfg: TermConfig) -> TermConfig:
    """``S~``: the Hermite-line builder with collisions off (they are in ``D~``)."""

    return replace(term_cfg, collisions=0.0)


def _streaming_terms(term_cfg: TermConfig) -> TermConfig:
    """Streaming alone, with the field switches: the line's field response."""

    off = "mirror curvature gradb diamagnetic collisions hypercollisions"
    off += " hyperdiffusion end_damping nonlinear"
    return replace(term_cfg, **dict.fromkeys(off.split(), 0.0))


def _on(value: Any, structural: bool) -> bool:
    """Whether ``value`` is non-zero; a traced value takes the deck's structure.

    A JVP tracer shows its primal; any other tracer hides its value, and then
    ``structural`` (what the cache recorded when it was built) decides, so a
    ``jit`` over the parameters keeps the deck's structured path.
    """

    while isinstance(value, jax.core.Tracer) and hasattr(value, "primal"):
        value = value.primal
    if isinstance(value, jax.core.Tracer):
        return structural
    return bool(np.any(np.asarray(value) != 0.0))


def _magnetic(cache: LinearCache, params: LinearParams, term_cfg: TermConfig) -> bool:
    """Whether A_par or B_par can be non-zero (beta and a magnetic switch on)."""

    switches = _on(term_cfg.apar, True) or _on(term_cfg.bpar, True)
    return switches and _on(params.beta, cache.rates_on[1])


def _needs_dense(
    cache: LinearCache, params: LinearParams, term_cfg: TermConfig
) -> bool:
    """Whether the z-block can leave the Laguerre-tridiagonal form.

    Collision conservation and the nodal mu-grid operator couple every
    Laguerre index.
    """

    rates = getattr(params, "_nu_ei", None) is not None or _on(
        params.nu, cache.rates_on[0]
    )
    return bool(cache.mu_grid) or (_on(term_cfg.collisions, True) and rates)


def pr3_factor_bytes(state_shape: tuple[int, ...], dtype: Any, dense: bool) -> int:
    """Bytes of the stored factors (dense: one ``(L Nm)^2`` inverse per block)."""

    _one, nl, nm, ny, nx, nz = _block_shape(tuple(state_shape))
    per = (nl * nm) ** 2 if dense else 3 * nl * nm * nm + 8 * nl * nm + 9
    return (ny * nx * nz * per + 2) * jnp.dtype(dtype).itemsize


def _ladder_radius(nm: int) -> float:
    """Largest root of He_Nm: spectral radius of the ladder (sqrt m, sqrt(m+1))."""

    if nm < 2:
        return 0.0
    return float(np.linalg.eigvalsh(np.diag(np.sqrt(np.arange(1.0, nm)), 1), "U")[-1])


def _probe(apply: Callable, columns: jnp.ndarray, shape, state_shape, dtype):
    """Images of ``apply`` on unit states, as ``(ncols, nblocks, L*Nm)`` rows.

    ``columns`` is a boolean ``(ncols, L, Nm)`` mask; each probe is that
    ``(l, m)`` pattern set at every ``(ky, kx, z)``, which reads a whole column
    of every block at once only because ``apply`` is z-local.
    """

    def one(mask: jnp.ndarray) -> jnp.ndarray:
        probe = jnp.broadcast_to(mask[..., None, None, None], shape[1:]).astype(dtype)
        return _to_blocks(apply(probe.reshape(state_shape)), shape)

    return jax.lax.map(one, columns, batch_size=max(1, shape[2]))


def _mean_drift(v0, cache, params, term_cfg, shape) -> jnp.ndarray:
    """The z-mean drift diagonal the Hermite line adds to ``S~``, as block rows.

    Read off the same analytic diagonal the line builder uses, so the quantity
    removed from ``D~`` is the quantity ``S~`` carries.
    """

    from gkx.solvers.linear.implicit import (
        _build_implicit_preconditioner_data,
        _prepare_implicit_state,
    )

    drift_only = replace(term_cfg, collisions=0.0, hypercollisions=0.0)
    state = _prepare_implicit_state(v0, 1.0, drift_only)
    data = _build_implicit_preconditioner_data(cache, params, state)
    drift = 1.0 - jnp.reciprocal(data.precond_full)
    mean = jnp.broadcast_to(drift.mean(axis=-1, keepdims=True), drift.shape)
    return _to_blocks(mean.astype(v0.dtype), shape)


def _symbol_bound(cache, params, term_cfg, v0) -> jnp.ndarray:
    """``S~``'s symbol at the smallest non-zero ``|kz|`` (streaming + hyper)."""

    from gkx.solvers.linear.implicit import (
        _build_implicit_preconditioner_data,
        _prepare_implicit_state,
    )

    state = _prepare_implicit_state(v0, 1.0, _line_terms(term_cfg))
    data = _build_implicit_preconditioner_data(cache, params, state)
    coefficient = jnp.abs(
        data.w_stream * params.kpar_scale * jnp.reshape(data.vth, (-1,))[0]
    )
    kz = jnp.abs(cache.kz.astype(state.real_dtype))
    symbol = (
        coefficient * _ladder_radius(state.shape[2]) + jnp.max(data.hyper_kz)
    ) * kz
    return jnp.min(jnp.where(kz > 0.0, symbol, jnp.inf), initial=jnp.inf)


def _assemble(v0, cache, params, term_cfg, dense: bool):
    """The ``sigma``-free pieces: blocks, Woodbury factors, alpha's ``d``, defect."""

    state_shape = tuple(int(s) for s in v0.shape)
    shape = _block_shape(state_shape)
    _one, nl, nm, ny, nx, nz = shape
    dtype = v0.dtype
    local = _z_local_terms(term_cfg)
    zero = jnp.zeros(state_shape, dtype)
    mean = _mean_drift(v0, cache, params, term_cfg, shape)
    l_idx = jnp.arange(nl)[:, None]
    m_idx = jnp.arange(nm)[None, :]

    def full(g: jnp.ndarray) -> jnp.ndarray:
        return assemble_rhs_cached(g, cache, params, terms=local, use_custom_vjp=False)[
            0
        ]

    test = jax.random.normal(jax.random.PRNGKey(0), state_shape, dtype)
    exact = _to_blocks(full(test), shape)
    rows = _to_blocks(test, shape)
    if dense:
        cols = jnp.arange(nl * nm)
        images = _probe(
            full,
            (l_idx * nm + m_idx)[None] == cols[:, None, None],
            shape,
            state_shape,
            dtype,
        )
        blocks = jnp.moveaxis(images, 0, -1)  # (nblocks, rows, cols)
        model = jnp.einsum("bij,bj->bi", blocks, rows)
        idx = jnp.arange(nl * nm)
        blocks = blocks.at[:, idx, idx].add(-mean)
        pieces: tuple[Any, ...] = (blocks, None, None, None, None)
        apply_d = lambda x: jnp.einsum("bij,bj->bi", blocks, x)  # noqa: E731
    else:
        fields0 = compute_fields_cached(
            zero, cache, params, terms=local, use_custom_vjp=False
        )
        names = [n for n in ("phi", "apar", "bpar") if getattr(fields0, n) is not None]

        def free(g: jnp.ndarray) -> jnp.ndarray:
            return assemble_rhs_cached_with_fields(
                g, cache, params, fields0, terms=local
            )

        colour = jnp.arange(3)[:, None, None, None]
        masks = (l_idx[None, None] % 3 == colour) & (
            m_idx[None, None] == jnp.arange(nm)[None, :, None, None]
        )
        images = _probe(free, masks.reshape(3 * nm, nl, nm), shape, state_shape, dtype)
        images = images.reshape(
            3, nm, ny * nx * nz, nl, nm
        )  # [colour, col m, b, row l, row m]
        a = jnp.arange(nl)

        def band(offset: int) -> jnp.ndarray:
            picked = images[(a + offset) % 3, :, :, a, :]  # (row l, col m, b, row m)
            return jnp.transpose(picked, (2, 0, 3, 1))  # (b, row l, row m, col m)

        diag, lower, upper = band(0), band(-1), band(1)
        diag = diag - jnp.einsum(
            "bli,ij->blij", mean.reshape(-1, nl, nm), jnp.eye(nm, dtype=dtype)
        )

        # R: the response to a unit field everywhere; F: the field solve's
        # transpose against unit cotangents. Both are z-local, so one call
        # gives the column (row) of every block.
        r = jnp.stack(
            [
                _to_blocks(
                    assemble_rhs_cached_with_fields(
                        zero, cache, params, _only(fields0, n), terms=local
                    ),
                    shape,
                )
                for n in names
            ],
            axis=-1,
        )
        transpose = jax.linear_transpose(
            lambda g: compute_fields_cached(
                g, cache, params, terms=local, use_custom_vjp=False
            ),
            zero,
        )
        f = jnp.stack(
            [_to_blocks(transpose(_only(fields0, n))[0], shape) for n in names], axis=1
        )

        def apply_d(x: jnp.ndarray) -> jnp.ndarray:
            x3 = x.reshape(x.shape[0], nl, nm)
            y = jnp.einsum("blij,blj->bli", diag, x3)
            y = y.at[:, 1:].add(jnp.einsum("blij,blj->bli", lower[:, 1:], x3[:, :-1]))
            y = y.at[:, :-1].add(jnp.einsum("blij,blj->bli", upper[:, :-1], x3[:, 1:]))
            return y.reshape(x.shape) + (r @ (f @ x[..., None]))[..., 0]

        model = apply_d(rows) + mean * rows
        pieces = (diag, lower, upper, r, f)
    scale = jnp.maximum(jnp.linalg.norm(exact), jnp.finfo(jnp.real(exact).dtype).tiny)
    defect = jnp.linalg.norm(model - exact) / scale

    # Largest per-block Rayleigh quotient of D~ by power iteration.
    def power(_i, v):
        w = apply_d(v)
        n = jnp.linalg.norm(w, axis=1, keepdims=True)
        return w / jnp.where(n > 0.0, n, 1.0)

    v = jax.lax.fori_loop(
        0, 60, power, rows / jnp.linalg.norm(rows, axis=1, keepdims=True)
    )
    radius = jnp.max(jnp.abs(jnp.einsum("bi,bi->b", v.conj(), apply_d(v))))
    return pieces, radius, defect


def _only(fields: FieldState, name: str) -> FieldState:
    """Unit field ``name`` everywhere, the other active fields zero."""

    def pick(n: str) -> jnp.ndarray | None:
        value = getattr(fields, n)
        if value is None:
            return None
        return jnp.ones_like(value) if n == name else jnp.zeros_like(value)

    phi = pick("phi")
    assert phi is not None
    return FieldState(phi=phi, apar=pick("apar"), bpar=pick("bpar"))


def _thomas_factor(diag, lower, upper, s1):
    """Block-Thomas in the Laguerre index from the top, storing inverses.

    ``Delta_{L-1} = D_{L-1} - s1``, ``Delta_a = D_a - s1 - U_a Delta_{a+1}^-1
    L_{a+1}``. Kept as ``Delta_a^-1``, ``W_a = U_a Delta_{a+1}^-1`` and
    ``V_a = Delta_a^-1 L_a`` so a solve is three batched products per row
    block and no triangular solve (1.7x faster than SOLVAX's normalized LU
    solve on CPU at production size).
    """

    eye = jnp.eye(diag.shape[-1], dtype=diag.dtype)
    last = jnp.linalg.inv(diag[:, -1] - s1 * eye)

    def step(inv_next, a):
        inv = jnp.linalg.inv(
            diag[:, a] - s1 * eye - upper[:, a] @ inv_next @ lower[:, a + 1]
        )
        return inv, inv

    _, invs = jax.lax.scan(step, last, jnp.arange(diag.shape[1] - 2, -1, -1))
    inv = jnp.concatenate([invs[::-1], last[None]]).swapaxes(0, 1)
    return inv, upper[:, :-1] @ inv[:, 1:], inv[:, 1:] @ lower[:, 1:]


def _thomas_solve(factors, b: jnp.ndarray) -> jnp.ndarray:
    """``(T - s1)^-1 b`` for ``b`` of shape ``(nblocks, L, Nm, k)``.

    The two sweeps are ``lax.scan``s on CPU and unrolled over the (static,
    small) Laguerre count elsewhere: unrolled is 3.4-4.1x faster on an A100
    (launch bound) and 3.4x slower on an EPYC host, with identical results.
    """

    inv, w, v = factors
    L = b.shape[1]
    if L == 1:
        return (inv[:, 0] @ b[:, 0])[:, None]

    def scanned(b: jnp.ndarray) -> jnp.ndarray:
        def down(s_next, a):
            s = b[:, a] - w[:, a] @ s_next
            return s, s

        _, sig = jax.lax.scan(down, b[:, -1], jnp.arange(L - 2, -1, -1))
        sig = jnp.concatenate([sig[::-1], b[:, -1][None]])

        def up(x_prev, a):
            x = inv[:, a] @ sig[a] - v[:, a - 1] @ x_prev
            return x, x

        x0 = inv[:, 0] @ sig[0]
        _, xs = jax.lax.scan(up, x0, jnp.arange(1, L))
        return jnp.concatenate([x0[None], xs]).swapaxes(0, 1)

    def unrolled(b: jnp.ndarray) -> jnp.ndarray:
        sig = [b[:, L - 1]]
        for a in range(L - 2, -1, -1):
            sig.append(b[:, a] - w[:, a] @ sig[-1])
        sig.reverse()
        x = [inv[:, 0] @ sig[0]]
        for a in range(1, L):
            x.append(inv[:, a] @ sig[a] - v[:, a - 1] @ x[-1])
        return jnp.stack(x, axis=1)

    return jax.lax.platform_dependent(b, cpu=scanned, default=unrolled)


def _factor(pieces, s1: jax.Array, dense: bool):
    """``(D~ - s1)^-1`` from the ``sigma``-free pieces: the only ``sigma`` work."""

    if dense:
        blocks = pieces[0]
        eye = jnp.eye(blocks.shape[-1], dtype=blocks.dtype)
        return jnp.linalg.inv(blocks - s1 * eye), None, None, None
    diag, lower, upper, r, f = pieces
    tf = _thomas_factor(diag, lower, upper, s1)
    nb, nl, nm = diag.shape[:3]
    tr = _thomas_solve(tf, r.reshape(nb, nl, nm, -1)).reshape(nb, nl * nm, -1)
    cap = jnp.linalg.inv(jnp.eye(r.shape[-1], dtype=r.dtype) + f @ tr)
    return tf, tr, f, cap


@functools.partial(jax.jit, static_argnames=("dense", "explicit_alpha"))
def _build(
    v0, cache, params, term_cfg, sigma, alpha, *, dense: bool, explicit_alpha: bool
):
    pieces, radius, defect = _assemble(v0, cache, params, term_cfg, dense)
    if not explicit_alpha:
        # alpha = -sqrt(s d): s the S~ symbol at the smallest non-zero |kz|,
        # d the spectral radius of the D~ blocks.
        alpha = -jnp.sqrt(
            jnp.maximum(_symbol_bound(cache, params, term_cfg, v0) * radius, 0.0)
        )
        alpha = jnp.where(jnp.isfinite(alpha) & (alpha != 0.0), alpha, -1.0)
    alpha = jnp.asarray(alpha, v0.dtype)
    s1 = jnp.asarray(sigma, v0.dtype) / 2.0 - alpha
    factors = Pr3Factors(alpha, s1, *_factor(pieces, s1, dense))
    return jax.lax.stop_gradient(factors), defect, radius


def build_pr3_factors(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: TermConfig,
    sigma: Any,
    *,
    alpha: float | complex | None = None,
    block_solve: str = "auto",
) -> tuple[Pr3Factors, dict[str, Any]]:
    """Build ``pr3-cm``'s factors for one shift, on the device.

    Traceable in every argument. ``block_solve="auto"`` takes the tridiagonal
    blocks unless collisions or the nodal mu grid are on (or cannot be seen to
    be off). When the inputs are concrete the block model is checked against
    the operator: a misjudged structure falls back to the dense blocks
    (``"auto"``) or raises (``"block-thomas"``), and an operator that is not
    z-local raises.
    """

    if block_solve not in PR3_BLOCK_SOLVE_CHOICES:
        raise ValueError(
            f"shift_precond_block_solve must be one of "
            f"{', '.join(PR3_BLOCK_SOLVE_CHOICES)}, got {block_solve!r}"
        )
    if v0.ndim not in (5, 6):
        raise ValueError(
            "the pr3-cm preconditioner needs a (species, Nl, Nm, Ny, Nx, Nz) "
            f"state, or the same without the species axis; got shape {tuple(v0.shape)}"
        )
    if alpha is not None and complex(alpha) == 0:
        raise ValueError("the pr3-cm parameter alpha must be non-zero")
    rule = _needs_dense(cache, params, term_cfg)
    dense = block_solve == "dense" or (block_solve == "auto" and rule)
    reason = (
        "requested"
        if block_solve != "auto"
        else (
            "collisions or the mu grid couple the Laguerre index"
            if rule
            else "block is l-tridiagonal plus the active fields"
        )
    )
    inputs = jax.tree.leaves((v0, cache, params, term_cfg, sigma, alpha))
    if any(isinstance(x, jax.core.Tracer) for x in inputs) and min(v0.shape[-3:-1]) > 1:
        # Traced inputs cannot be checked against the operator, so the one
        # known non-z-local case is refused by shape: ky = 0 rows with kx != 0.
        raise ValueError(_NOT_Z_LOCAL + "(a traced build with several ky and kx).")
    floor = max(_LOCALITY_DEFECT_TOL, float(jnp.finfo(jnp.real(v0).dtype).eps) ** 0.5)
    while True:
        nbytes = pr3_factor_bytes(v0.shape, v0.dtype, dense)
        if nbytes > PR3_MAX_FACTOR_BYTES:
            raise ValueError(
                f"pr3-cm would store {nbytes / 2**30:.2f} GiB of factors "
                f"(limit {PR3_MAX_FACTOR_BYTES / 2**30:.0f} GiB); use the "
                "'hermite-line' or diagonal preconditioner at this size"
            )
        a = jnp.asarray(0.0 if alpha is None else alpha)
        args = (v0, cache, params, term_cfg, sigma, a)
        factors, defect, radius = _build(
            *args, dense=dense, explicit_alpha=alpha is not None
        )
        traced = any(
            isinstance(x, jax.core.Tracer)
            for x in jax.tree.leaves((factors, defect, radius))
        )
        if traced or float(defect) <= _LOCALITY_DEFECT_TOL:
            break
        # The dense blocks are exact up to round-off: their defect is the noise
        # floor a structured model is held to, at the working precision.
        affordable = pr3_factor_bytes(v0.shape, v0.dtype, True) <= PR3_MAX_FACTOR_BYTES
        noise = (
            float(defect)
            if dense
            else float(_build(*args, dense=True, explicit_alpha=True)[1])
            if affordable
            else floor / 10.0
        )
        if noise > floor:
            raise ValueError(_NOT_Z_LOCAL + f"(relative {noise:.3e} > {floor:.1e}).")
        if dense or float(defect) <= max(_LOCALITY_DEFECT_TOL, 10.0 * noise):
            break
        if block_solve == "block-thomas":
            raise ValueError(
                "shift_precond_block_solve='block-thomas' was requested but the "
                "z-local block is not l-tridiagonal plus the field part: the model "
                f"misses the operator by relative {float(defect):.3e}"
            )
        dense = True
        reason = f"dense: the tridiagonal model missed by {float(defect):.2e}"
    meta: dict[str, Any] = {
        "block_solve": "dense" if dense else "block-thomas",
        "block_solve_reason": reason,
        "alpha_source": "symbol-bounds" if alpha is None else "explicit",
        "sweeps": PR3_SWEEPS,
        "blocks": int(np.prod(v0.shape[-3:])),
        "block_size": int(np.prod(_block_shape(tuple(v0.shape))[1:3])),
        "factor_bytes": sum(
            x.size * x.dtype.itemsize for x in jax.tree.leaves(factors)
        ),
    }
    if not traced:
        alpha_c, s1_c = complex(factors.alpha), complex(factors.s1)
        meta.update(
            alpha=[alpha_c.real, alpha_c.imag],
            s1=[s1_c.real, s1_c.imag],
            locality_defect=float(defect),
            block_spectral_radius=float(radius),
        )
    return factors, meta


def _frozen(tree: Any) -> Any:
    """``stop_gradient`` on every array leaf: the preconditioner is not differentiated."""

    return jax.tree.map(
        lambda x: jax.lax.stop_gradient(x) if isinstance(x, jax.Array) else x, tree
    )


def _block_solver(
    factors: Pr3Factors, nl: int, nm: int
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """``(D~ - s1)^-1`` on stacked ``(nblocks, L*Nm)`` rows."""

    if factors.tr is None:
        return lambda rows: jnp.einsum("bij,bj->bi", factors.blocks, rows)
    tr, cap, f = factors.tr, factors.cap, factors.f
    assert cap is not None and f is not None

    def solve(rows: jnp.ndarray) -> jnp.ndarray:
        y = _thomas_solve(factors.blocks, rows.reshape(-1, nl, nm, 1)).reshape(
            rows.shape
        )
        weights = cap @ (f @ y[..., None])  # (nblocks, r, 1)
        return y - (tr @ weights)[..., 0]

    return solve


def build_pr3_apply(
    v0: jnp.ndarray,
    cache: LinearCache,
    params: LinearParams,
    term_cfg: TermConfig,
    factors: Pr3Factors,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Three Peaceman-Rachford double sweeps, as a flat-vector right inverse.

    One sweep costs one Hermite-line solve and one z-block solve and applies the
    operator zero times; the recurrence carries ``(D~ - alpha) y`` forward so
    that no residual has to be recomputed.
    """

    from gkx.solvers.linear import implicit

    shape = _block_shape(tuple(int(s) for s in v0.shape))
    nl, nm = shape[1], shape[2]
    params, cache = _frozen((params, cache))
    if _magnetic(cache, params, term_cfg):
        # The streaming half keeps its A_par (and B_par) coupling through a
        # Woodbury correction over the line's field points (Appendix C of
        # arXiv:2611.00675): without it the shielded electron m = 1
        # response is a near-zero eigenvalue of the preconditioned operator.
        line = implicit._build_field_corrected_shifted_preconditioner(
            v0, cache, params, _line_terms(term_cfg), factors.s1,
            response_terms=_streaming_terms(term_cfg),
        )  # fmt: skip
    else:
        line = implicit._build_shifted_hermite_preconditioner(
            v0, cache, params, _line_terms(term_cfg), factors.s1
        )
    block = _block_solver(factors, nl, nm)
    two_alpha = 2.0 * factors.alpha

    def apply(x_flat: jnp.ndarray) -> jnp.ndarray:
        x = x_flat.reshape(-1).astype(jnp.result_type(x_flat.dtype, factors.s1.dtype))
        carry = jnp.zeros_like(x)  # (D~ - alpha) y of the previous sweep
        y = carry
        for _ in range(PR3_SWEEPS):
            half = line(x - carry)
            residual = carry + two_alpha * half
            y = _from_blocks(block(_to_blocks(residual, shape)), shape)
            carry = residual - two_alpha * y
        return y.reshape(x_flat.shape).astype(x_flat.dtype)

    return apply


def pr3_implicit_preconditioner(
    state: Any,
    cache: LinearCache,
    params: LinearParams,
    take: jax.Array | None = None,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """``-(1/dt) pr3(sigma = 1/dt)`` ~ ``(I - dt A)^-1`` for an implicit state.

    A traced ``take`` builds the factors inside ``lax.cond``, so a step that
    does not take pr3-cm does not compute them (it still holds zeros of their
    size; under ``vmap`` with a batched ``take`` both branches run).
    """

    tc = linear_terms_to_term_config(state.terms)
    sigma = jax.lax.stop_gradient(1.0 / jnp.asarray(state.dt_val, state.G.dtype))
    G, cache, params = _frozen((state.G, cache, params))

    def build(_: Any) -> Pr3Factors:
        return build_pr3_factors(G, cache, params, tc, sigma)[0]

    if take is None:
        factors = build(None)
    else:
        zeros = jax.tree.map(
            lambda a: jnp.zeros(a.shape, a.dtype), jax.eval_shape(build, None)
        )
        factors = jax.lax.cond(take, build, lambda _: zeros, None)
    apply = build_pr3_apply(G, cache, params, tc, factors)
    return lambda x_flat: (-sigma * apply(x_flat)).astype(x_flat.dtype)


# ``auto`` takes pr3-cm where the diagonal it would pick leaves out dt-scaled
# streaming above AUTO_PR3_LEFT_OUT[0], or the line a dt-scaled drift spread
# above AUTO_PR3_LEFT_OUT[1]: a heuristic set on examples 01, 02, 05-07, 15 and
# the TEM benchmark (docs/numerics.rst).
AUTO_PR3_LEFT_OUT: tuple[float, float] = (1.5, 4.0)


def pr3_or(
    cheap: Callable[[jnp.ndarray], jnp.ndarray],
    line: jax.Array,
    left_out: jax.Array,
    state: Any,
    cache: LinearCache,
    params: LinearParams,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """``auto``: pr3-cm when ``left_out`` exceeds the bound for the ``cheap`` pick
    (``line`` true: the Hermite line), ``cheap`` otherwise.

    pr3-cm needs one ``kx`` (zonal rows couple z) and factors under the memory
    limit; a traced ``left_out`` picks with ``lax.cond``.
    """

    G, tc = state.G, linear_terms_to_term_config(state.terms)
    take = left_out > jnp.where(line, *AUTO_PR3_LEFT_OUT[::-1])
    concrete = not isinstance(take, jax.core.Tracer)
    dense = _needs_dense(cache, params, tc)
    if (
        G.shape[-2] != 1
        or pr3_factor_bytes(G.shape, G.dtype, dense) > PR3_MAX_FACTOR_BYTES
        or (concrete and not bool(take))
    ):
        return cheap
    try:
        pr3 = pr3_implicit_preconditioner(
            state, cache, params, None if concrete else take
        )
    except ValueError:  # refused: not z-local
        return cheap
    if concrete:
        return pr3
    return lambda x_flat: jax.lax.cond(take, pr3, cheap, x_flat)
