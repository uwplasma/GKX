"""Reproducible memory, runtime, and accuracy benchmark for the three-term
finite-wavelength Coulomb field identity.

Compares four regimes separately for table storage, isolated-process peak memory,
build time, apply time, and accuracy:
  - ``dense``: upstream ``_finite_wavelength_species_field_matrices`` field table
  - ``three_term``: pointwise three-term anti-diagonal factors + matrix-free apply
  - ``masked_dense``: local reproduction of open PR #762's fixed 2/3-mask
    sharing (kept points + 1 masked point) with dense matrices
  - ``masked_three_term``: three-term identity combined with fixed 2/3-mask sharing

For uncontaminated peak device memory, run one ``--cases`` and one ``--modes``
value per fresh process (no dense reference is retained during timing):

    JAX_ENABLE_X64=true GKX_X64=1 python benchmarks/coulomb_three_term_memory.py \
        --cases med_8x16 --modes three_term --max-gib 70 --rounds 5

Pass ``--verify-accuracy`` to run a separate accuracy comparison against the
dense baseline (full-grid where dense fits, full-grid masked vs masked on
intermediate grids, or an unmasked dense spot-check via ``--spot-check-points``
on larger grids):

    JAX_ENABLE_X64=false GKX_X64=0 python benchmarks/coulomb_three_term_memory.py \
        --cases large_8x24 --verify-accuracy --max-gib 24 --spot-check-points 64
"""

from __future__ import annotations

import argparse
import gc
import json
import resource
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.config import GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.collision_tables import (
    _finite_wavelength_species_field_matrices,
    _species_on_one_wavenumber,
    apply_finite_wavelength_species_field_three_term,
    finite_wavelength_coulomb_species_three_term_coefficients,
    reconstruct_finite_wavelength_field_matrix,
)
from gkx.operators.linear.params import LinearParams

DEFAULT_CASES: dict[str, tuple[int, int, int, int, int]] = {
    # name: (Nx, Ny, Nz, Nl, Nm)
    "small_4x16": (16, 16, 16, 4, 16),
    "med_8x16": (32, 32, 16, 8, 16),
    "large_8x24": (64, 64, 32, 8, 24),
    "large_16x32": (64, 64, 32, 16, 32),
}


def _device_stats() -> tuple[float | None, float | None]:
    """Return ``(bytes_in_use_gib, peak_bytes_in_use_gib)`` or RSS fallback."""

    stats = [d.memory_stats() or {} for d in jax.local_devices()]
    live = [s.get("bytes_in_use") for s in stats if s and "bytes_in_use" in s]
    peak = [s.get("peak_bytes_in_use") for s in stats if s and "peak_bytes_in_use" in s]
    if live and peak:
        return round(max(live) / 2**30, 4), round(max(peak) / 2**30, 4)
    scale = 2**30 if sys.platform == "darwin" else 2**20
    rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale, 4)
    return None, rss


def _build_b_and_mask(
    nx: int, ny: int, nz: int, ns: int, dtype: Any
) -> tuple[jnp.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build physical single-``k_perp`` ``b`` on an s-alpha grid with its 2/3 mask."""

    if ns == 1:
        masses = np.asarray([1.0], dtype=np.float64)
        temps = np.asarray([1.0], dtype=np.float64)
        charges = np.asarray([1.0], dtype=np.float64)
    else:
        masses = np.asarray([1.0 / 3670.0, 1.0], dtype=np.float64)
        temps = np.asarray([1.0, 1.0], dtype=np.float64)
        charges = np.asarray([-1.0, 1.0], dtype=np.float64)

    ones = np.ones(ns, dtype=np.float64)
    params = LinearParams(
        mass=jnp.asarray(masses),
        temp=jnp.asarray(temps),
        density=jnp.asarray(ones),
        charge_sign=jnp.asarray(charges),
        rho=jnp.asarray(np.sqrt(masses * temps) / np.abs(charges)),
        vth=jnp.asarray(np.sqrt(2.0 * temps / masses)),
        nu=jnp.asarray(0.1 * ones),
        fprim=jnp.asarray(ones),
        tprim=jnp.asarray(ones),
    )
    grid = build_spectral_grid(
        GridConfig(Nx=nx, Ny=ny, Nz=nz, Lx=6.0, Ly=6.0, boundary="periodic")
    )
    cache = build_linear_cache(
        grid,
        SAlphaGeometry(q=1.4, s_hat=0.8, epsilon=0.18),
        params,
        Nl=1,
        Nm=1,
    )
    mask_2d = np.asarray(cache.dealias_mask, dtype=bool)
    if dtype == jnp.float32:
        rho2 = (masses * temps / charges**2).astype(np.float32)
        b_ion = np.asarray(cache.b[-1:], dtype=np.float32) / rho2[-1]
        b_full = jnp.asarray(b_ion * rho2.reshape(-1, 1, 1, 1), dtype=jnp.float32)
    else:
        b_full = jnp.asarray(cache.b, dtype=dtype)
    kept_flat = np.repeat(mask_2d, nz).reshape(-1)
    return b_full, kept_flat, masses, temps, charges


def _dense_apply(
    field: jnp.ndarray, freq: jnp.ndarray, state: jnp.ndarray
) -> jnp.ndarray:
    """Apply dense ``(ns, ns, n, n, X)`` field table to ``(ns, n, X)`` state."""

    # Match PR #762's fused layout: sum over source species and input moment.
    weight = freq.reshape(freq.shape + (1,) * (field.ndim - 2))
    return jnp.sum(weight * field * state[None, :, None, :, :], axis=(1, 3))


def _masked_dense_apply(
    field: jnp.ndarray,
    freq: jnp.ndarray,
    state_flat: jnp.ndarray,
    order: jnp.ndarray,
    kept: int,
) -> jnp.ndarray:
    """Match PR #762: apply kept + 1 matrices and share the last matrix across masked points."""

    inside = _dense_apply(field, freq, state_flat[:, :, order[: kept + 1]])
    outside = jnp.einsum(
        "ab,abpq,bqx->apx",
        freq,
        field[..., kept],
        state_flat[:, :, order[kept + 1 :]],
        precision=jax.lax.Precision.HIGHEST,
    )
    out = jnp.zeros_like(state_flat)
    return out.at[:, :, order].set(
        jnp.concatenate([inside, outside], axis=-1), unique_indices=True
    )


def _masked_three_term_apply(
    coeffs: jnp.ndarray,
    scale: jnp.ndarray,
    offset: jnp.ndarray,
    freq: jnp.ndarray,
    state_flat: jnp.ndarray,
    order: jnp.ndarray,
    kept: int,
) -> jnp.ndarray:
    """Combine three-term factors with PR #762's shared zero-b point on masked modes."""

    inside = apply_finite_wavelength_species_field_three_term(
        coeffs, scale, offset, freq, state_flat[:, :, order[: kept + 1]]
    )
    shared_matrix = reconstruct_finite_wavelength_field_matrix(
        coeffs[..., kept], scale, offset
    )
    outside = jnp.einsum(
        "ab,abpq,bqx->apx",
        freq,
        shared_matrix,
        state_flat[:, :, order[kept + 1 :]],
        precision=jax.lax.Precision.HIGHEST,
    )
    out = jnp.zeros_like(state_flat)
    return out.at[:, :, order].set(
        jnp.concatenate([inside, outside], axis=-1), unique_indices=True
    )


def _masked_order(kept_flat: np.ndarray) -> tuple[np.ndarray, int]:
    order = np.argsort(~kept_flat, kind="stable").astype(np.int32)
    return order, int(kept_flat.sum())


def _dense_bytes(ns: int, nl: int, nm: int, n_pts: int, itemsize: int) -> int:
    return (ns * ns) * (nl * nm) ** 2 * n_pts * itemsize


def _three_term_bytes(ns: int, nl: int, nm: int, n_pts: int, itemsize: int) -> int:
    return (ns * ns) * (3 * nm * nl * nl * n_pts + 2 * nm * nm) * itemsize


def run_benchmark(
    name: str,
    spec: tuple[int, int, int, int, int],
    *,
    ns: int,
    modes: list[str],
    rounds: int,
    max_gib: float,
    dtype: Any,
) -> list[dict[str, Any]]:
    """Measure table storage, peak memory, build time, and apply time only."""

    nx, ny, nz, nl, nm = spec
    b_full, kept_flat, masses, temps, charges = _build_b_and_mask(nx, ny, nz, ns, dtype)
    n_total = int(b_full[0].size)
    order, kept = _masked_order(kept_flat)
    n_masked = kept + 1
    itemsize = np.dtype(dtype).itemsize

    b_flat = b_full.reshape(ns, n_total)
    b_masked = b_flat[:, order[:n_masked]]
    order_j = jnp.asarray(order)
    freq = jnp.ones((ns, ns), dtype=dtype)
    rng = np.random.default_rng(42)
    state_flat = jnp.asarray(rng.normal(size=(ns, nl * nm, n_total)), dtype=dtype)

    dense_full_bytes = _dense_bytes(ns, nl, nm, n_total, itemsize)
    masked_dense_bytes = _dense_bytes(ns, nl, nm, n_masked, itemsize)
    rows: list[dict[str, Any]] = []

    for mode in modes:
        is_masked = mode.startswith("masked_")
        is_tt = mode.endswith("three_term")
        n_stored = n_masked if is_masked else n_total
        table_bytes = (
            _three_term_bytes(ns, nl, nm, n_stored, itemsize)
            if is_tt
            else _dense_bytes(ns, nl, nm, n_stored, itemsize)
        )
        table_gib = round(table_bytes / 2**30, 4)

        row: dict[str, Any] = {
            "kind": "performance",
            "case": name,
            "mode": mode,
            "platform": jax.default_backend(),
            "dtype": str(np.dtype(dtype)),
            "ns": ns,
            "grid": [nx, ny, nz],
            "nl": nl,
            "nm": nm,
            "n_total": n_total,
            "n_stored": n_stored,
            "max_gib": max_gib,
            "rounds": rounds,
            "table_gib": table_gib,
            "ratio_vs_masked_dense": round(masked_dense_bytes / table_bytes, 3),
            "ratio_vs_full_dense": round(dense_full_bytes / table_bytes, 3),
        }

        if table_gib > max_gib:
            row["status"] = f"skipped_exceeds_budget_{max_gib}GiB"
            rows.append(row)
            print(json.dumps(row), flush=True)
            continue

        b_in = b_masked if is_masked else b_flat
        try:
            t0 = time.perf_counter()
            if is_tt:
                coeffs, scale, offset = (
                    finite_wavelength_coulomb_species_three_term_coefficients(
                        b_in, nl, nm, masses, temps, charge=charges
                    )
                )
                jax.block_until_ready(coeffs)
                build_s = time.perf_counter() - t0
                actual_bytes = int(coeffs.nbytes + scale.nbytes + offset.nbytes)

                if is_masked:
                    apply_fn = jax.jit(
                        lambda c, s, o, f, g: _masked_three_term_apply(
                            c, s, o, f, g, order_j, kept
                        )
                    )
                else:
                    apply_fn = jax.jit(
                        lambda c, s, o, f, g: (
                            apply_finite_wavelength_species_field_three_term(
                                c, s, o, f, g
                            )
                        )
                    )
                t0 = time.perf_counter()
                out = apply_fn(coeffs, scale, offset, freq, state_flat)
                jax.block_until_ready(out)
                cold_apply_ms = 1e3 * (time.perf_counter() - t0)

                warm_ms = []
                for _ in range(rounds):
                    t0 = time.perf_counter()
                    out = apply_fn(coeffs, scale, offset, freq, state_flat)
                    jax.block_until_ready(out)
                    warm_ms.append(1e3 * (time.perf_counter() - t0))
                live_with_table_gib, peak_gib = _device_stats()
                del coeffs, scale, offset
            else:
                checked = _species_on_one_wavenumber(b_in, masses, temps, charges)
                field = _finite_wavelength_species_field_matrices(nl, nm, *checked)
                jax.block_until_ready(field)
                build_s = time.perf_counter() - t0
                actual_bytes = int(field.nbytes)

                if is_masked:
                    apply_fn = jax.jit(
                        lambda m, f, g: _masked_dense_apply(m, f, g, order_j, kept)
                    )
                else:
                    apply_fn = jax.jit(_dense_apply)
                t0 = time.perf_counter()
                out = apply_fn(field, freq, state_flat)
                jax.block_until_ready(out)
                cold_apply_ms = 1e3 * (time.perf_counter() - t0)

                warm_ms = []
                for _ in range(rounds):
                    t0 = time.perf_counter()
                    out = apply_fn(field, freq, state_flat)
                    jax.block_until_ready(out)
                    warm_ms.append(1e3 * (time.perf_counter() - t0))
                live_with_table_gib, peak_gib = _device_stats()
                del field

            finite = bool(jnp.all(jnp.isfinite(out)))
            row.update(
                status="ok",
                actual_table_gib=round(actual_bytes / 2**30, 4),
                build_s=round(build_s, 4),
                cold_apply_ms=round(cold_apply_ms, 3),
                warm_apply_median_ms=round(float(np.median(warm_ms)), 3),
                warm_apply_min_ms=round(float(np.min(warm_ms)), 3),
                finite=finite,
                live_with_table_gib=live_with_table_gib,
                peak_gib=peak_gib,
            )
            del out
            gc.collect()
        except Exception as exc:
            row.update(status="error", error=f"{type(exc).__name__}: {str(exc)[:320]}")

        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


def run_accuracy(
    name: str,
    spec: tuple[int, int, int, int, int],
    *,
    ns: int,
    max_gib: float,
    spot_check_points: int,
    dtype: Any,
) -> dict[str, Any]:
    """Run an isolated accuracy comparison (full-grid or chunked spot-check)."""

    nx, ny, nz, nl, nm = spec
    b_full, kept_flat, masses, temps, charges = _build_b_and_mask(nx, ny, nz, ns, dtype)
    n_total = int(b_full[0].size)
    order, kept = _masked_order(kept_flat)
    n_masked = kept + 1
    itemsize = np.dtype(dtype).itemsize

    b_flat = b_full.reshape(ns, n_total)
    order_j = jnp.asarray(order)
    freq = jnp.ones((ns, ns), dtype=dtype)
    rng = np.random.default_rng(42)
    state_flat = jnp.asarray(rng.normal(size=(ns, nl * nm, n_total)), dtype=dtype)

    dense_full_gib = _dense_bytes(ns, nl, nm, n_total, itemsize) / 2**30
    masked_dense_gib = _dense_bytes(ns, nl, nm, n_masked, itemsize) / 2**30
    row: dict[str, Any] = {
        "kind": "accuracy",
        "case": name,
        "platform": jax.default_backend(),
        "dtype": str(np.dtype(dtype)),
        "ns": ns,
        "grid": [nx, ny, nz],
        "nl": nl,
        "nm": nm,
        "n_total": n_total,
        "max_gib": max_gib,
        "spot_check_points": spot_check_points,
    }

    if dense_full_gib <= max_gib:
        checked = _species_on_one_wavenumber(b_flat, masses, temps, charges)
        ref_field = _finite_wavelength_species_field_matrices(nl, nm, *checked)
        ref_out = np.asarray(_dense_apply(ref_field, freq, state_flat))
        del ref_field
        gc.collect()
        denom = max(float(np.max(np.abs(ref_out))), 1e-30)

        c_tt, s_tt, o_tt = finite_wavelength_coulomb_species_three_term_coefficients(
            b_flat, nl, nm, masses, temps, charge=charges
        )
        tt_out = np.asarray(
            apply_finite_wavelength_species_field_three_term(
                c_tt, s_tt, o_tt, freq, state_flat
            )
        )
        del c_tt, s_tt, o_tt
        gc.collect()

        b_masked = b_flat[:, order[:n_masked]]
        checked_m = _species_on_one_wavenumber(b_masked, masses, temps, charges)
        m_field = _finite_wavelength_species_field_matrices(nl, nm, *checked_m)
        md_out = np.asarray(
            _masked_dense_apply(m_field, freq, state_flat, order_j, kept)
        )
        del m_field
        gc.collect()

        cm, sm, om = finite_wavelength_coulomb_species_three_term_coefficients(
            b_masked, nl, nm, masses, temps, charge=charges
        )
        mtt_out = np.asarray(
            _masked_three_term_apply(cm, sm, om, freq, state_flat, order_j, kept)
        )
        del cm, sm, om
        gc.collect()

        row.update(
            scope="full_grid_vs_dense",
            three_term_max_rel=float(f"{np.max(np.abs(tt_out - ref_out)) / denom:.3e}"),
            masked_dense_max_rel=float(
                f"{np.max(np.abs(md_out - ref_out)) / denom:.3e}"
            ),
            masked_three_term_max_rel=float(
                f"{np.max(np.abs(mtt_out - ref_out)) / denom:.3e}"
            ),
        )
    elif masked_dense_gib <= max_gib:
        b_masked = b_flat[:, order[:n_masked]]
        checked_m = _species_on_one_wavenumber(b_masked, masses, temps, charges)
        m_field = _finite_wavelength_species_field_matrices(nl, nm, *checked_m)
        md_out = np.asarray(
            _masked_dense_apply(m_field, freq, state_flat, order_j, kept)
        )
        del m_field
        gc.collect()

        cm, sm, om = finite_wavelength_coulomb_species_three_term_coefficients(
            b_masked, nl, nm, masses, temps, charge=charges
        )
        mtt_out = np.asarray(
            _masked_three_term_apply(cm, sm, om, freq, state_flat, order_j, kept)
        )
        del cm, sm, om
        gc.collect()

        denom = max(float(np.max(np.abs(md_out))), 1e-30)
        row.update(
            scope="full_grid_masked_three_term_vs_masked_dense",
            masked_three_term_vs_masked_dense_max_rel=float(
                f"{np.max(np.abs(mtt_out - md_out)) / denom:.3e}"
            ),
        )
    else:
        # Chunked dense spot-check covering zero, quantiles, and peak b points.
        b_ion = np.asarray(b_flat[-1])
        order_b = np.argsort(b_ion)
        pick = order_b[
            np.unique(np.linspace(0, n_total - 1, spot_check_points, dtype=int))
        ]
        b_sub = b_flat[:, pick]
        st_sub = state_flat[:, :, pick]
        checked_s = _species_on_one_wavenumber(b_sub, masses, temps, charges)
        ref_sub = _finite_wavelength_species_field_matrices(nl, nm, *checked_s)
        ref_out = np.asarray(_dense_apply(ref_sub, freq, st_sub))
        del ref_sub
        gc.collect()

        c_sub, s_sub, o_sub = finite_wavelength_coulomb_species_three_term_coefficients(
            b_sub, nl, nm, masses, temps, charge=charges
        )
        tt_out = np.asarray(
            apply_finite_wavelength_species_field_three_term(
                c_sub, s_sub, o_sub, freq, st_sub
            )
        )
        denom = max(float(np.max(np.abs(ref_out))), 1e-30)
        row.update(
            scope=f"unmasked_dense_spot_check_{pick.size}_points",
            spot_check_points=int(pick.size),
            b_ion_min=float(np.min(b_ion[pick])),
            b_ion_max=float(np.max(b_ion[pick])),
            three_term_max_rel=float(f"{np.max(np.abs(tt_out - ref_out)) / denom:.3e}"),
        )

    print(json.dumps(row), flush=True)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        nargs="+",
        default=list(DEFAULT_CASES),
        choices=list(DEFAULT_CASES),
        help="Grid/moment presets to benchmark.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["dense", "three_term", "masked_dense", "masked_three_term"],
        choices=["dense", "three_term", "masked_dense", "masked_three_term"],
        help="Storage/apply regimes to measure.",
    )
    parser.add_argument("--species", type=int, default=2, choices=[1, 2])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument(
        "--max-gib",
        type=float,
        default=64.0,
        help="Skip regimes whose analytical field table exceeds this GiB budget.",
    )
    parser.add_argument(
        "--verify-accuracy",
        action="store_true",
        help="Run isolated accuracy verification instead of performance timing.",
    )
    parser.add_argument(
        "--spot-check-points",
        type=int,
        default=64,
        help="Number of spatial points for chunked dense spot-check when full dense exceeds --max-gib.",
    )
    args = parser.parse_args(argv)
    dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32
    for case in args.cases:
        if args.verify_accuracy:
            run_accuracy(
                case,
                DEFAULT_CASES[case],
                ns=args.species,
                max_gib=args.max_gib,
                spot_check_points=args.spot_check_points,
                dtype=dtype,
            )
        else:
            run_benchmark(
                case,
                DEFAULT_CASES[case],
                ns=args.species,
                modes=args.modes,
                rounds=args.rounds,
                max_gib=args.max_gib,
                dtype=dtype,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
