"""Reference physics helpers shared by validation tests.

Extracted from evidence generators that were removed from ``scripts/``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import Any
import numpy as np
import jax
import jax.numpy as jnp
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from scipy.integrate import solve_ivp
from scipy.special import ive, wofz
from scipy.optimize import curve_fit, fsolve
from gkx.config import GeometryConfig, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SlabGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearTerms, linear_params_for_geometry
from gkx.operators.linear.rhs import linear_rhs_cached
from gkx.terms.linear_terms import hermite_closure_coefficient
from gkx.workflows.runtime.toml import load_runtime_from_toml
from support.literature import theta_xc06
from gkx.operators.linear.params import (
    LinearParams,
)
from gkx.operators.linear.params import build_linear_params
from typing import Sequence
from gkx.config import InitializationConfig
from gkx.core_grid import SpectralGrid
from gkx.geometry import FluxTubeGeometryLike
from gkx.operators.linear.params import Species


# --- from scripts/artifacts/build_linear_validation_artifacts.py (removed; see plan/log.md) ---
def _coulomb_e_mp(order: int, chi: Any, mp: Any) -> Any:
    half = mp.mpf("0.5")
    return mp.gamma(order + half) / (mp.gamma(half) * (1 + chi * chi) ** (order + half))


def _coulomb_E_mp(order: int, chi: Any, mp: Any) -> Any:
    return (
        chi
        / 2
        * sum(
            mp.factorial(order) / mp.factorial(index) * _coulomb_e_mp(index, chi, mp)
            for index in range(order + 1)
        )
    )


def _cached_coulomb_integrals_mp(
    chi: Any, mp: Any
) -> tuple[Callable[[int], Any], Callable[[int], Any]]:
    """Return call-local Appendix-A integrals with the exact E-order recurrence."""

    @cache
    def coulomb_e(order: int) -> Any:
        return _coulomb_e_mp(order, chi, mp)

    @cache
    def coulomb_E(order: int) -> Any:
        if order == 0:
            return chi * coulomb_e(0) / 2
        return order * coulomb_E(order - 1) + chi * coulomb_e(order) / 2

    return coulomb_e, coulomb_E


def _coulomb_speed_moments_mp(
    spherical_order: int,
    spherical_radial_order: int,
    speed_power_order: int,
    mass_ratio: Any,
    temperature_ratio: Any,
    collision_frequency: Any,
    mp: Any,
    *,
    coulomb_e: Callable[[int], Any] | None = None,
    coulomb_E: Callable[[int], Any] | None = None,
) -> tuple[Any, Any]:
    p = spherical_order
    j = spherical_radial_order
    d = speed_power_order
    sigma = mp.mpf(mass_ratio)
    tau = mp.mpf(temperature_ratio)
    nu = mp.mpf(collision_frequency)
    chi = mp.sqrt(tau / sigma)
    e_integral = (
        (lambda order: _coulomb_e_mp(order, chi, mp))
        if coulomb_e is None
        else coulomb_e
    )
    E_integral = (
        (lambda order: _coulomb_E_mp(order, chi, mp))
        if coulomb_E is None
        else coulomb_E
    )
    inverse_sqrt_pi = 1 / mp.sqrt(mp.pi)
    test_moment = mp.mpf(0)
    field_moment = mp.mpf(0)

    for monomial_order in range(j + 1):
        laguerre_coefficient = _associated_laguerre_monomial_coefficient_mp(
            j,
            p,
            monomial_order,
            mp,
        )
        common_polynomial = (
            4 * monomial_order**2
            + 4 * monomial_order * (p - 1)
            + mp.mpf("1.5") * p * (p - 1)
        )
        test_erf_coefficients = (
            -4 * sigma * (tau - 1) / tau,
            4 * sigma / tau * monomial_order * (tau - 2)
            - p * (p - 2 * sigma + 4 * sigma / tau + 1),
            sigma / tau * common_polynomial,
        )
        test_gaussian_coefficients = (
            4 * (tau - 1) * (sigma + tau) / tau,
            -2 * (p + 2 * monomial_order) * (sigma / tau * (tau - 2) - 1),
            -sigma / tau * common_polynomial,
        )
        for summation_order in range(3):
            erf_coefficient = test_erf_coefficients[summation_order]
            gaussian_coefficient = test_gaussian_coefficients[summation_order]
            if erf_coefficient != 0:
                integral_order = d + monomial_order + p - summation_order
                test_moment += (
                    laguerre_coefficient
                    * erf_coefficient
                    * 4
                    * nu
                    * inverse_sqrt_pi
                    * E_integral(integral_order)
                )
            if gaussian_coefficient != 0:
                integral_order = d + monomial_order + p - summation_order + 1
                test_moment += (
                    laguerre_coefficient
                    * gaussian_coefficient
                    * 4
                    * chi
                    * nu
                    * inverse_sqrt_pi
                    * e_integral(integral_order)
                )

        field_prime_coefficients = (
            4 * tau**2 / sigma,
            -8 * (p * p + p - 1) / ((2 * p - 1) * (2 * p + 3)),
        )
        field_plus_coefficients = (
            -8 * p * (p - 1) * (monomial_order + 1) / ((2 * p + 1) * (2 * p - 1))
            - 8 * tau * (1 + p - sigma * p) / (sigma * (2 * p + 1)),
            8 * (p + 1) * (p + 2) / ((2 * p + 1) * (2 * p + 3)),
        )
        field_minus_coefficients = (
            4
            * (p + 1)
            * (p + 2)
            * (2 * p + 2 * monomial_order + 3)
            / ((2 * p + 1) * (2 * p + 3))
            + 8 * chi**2 * (p - sigma * p - sigma) / (2 * p + 1),
            -8 * p * (p - 1) / ((2 * p + 1) * (2 * p - 1)),
        )
        for summation_order in range(2):
            beta_e = (
                4
                * nu
                * inverse_sqrt_pi
                * chi ** (p + 2 * monomial_order + 2 * summation_order - 1)
                * e_integral(p + 1 + d + monomial_order + summation_order)
            )
            beta_plus = (
                4
                * nu
                * inverse_sqrt_pi
                * chi ** (p + 2 * summation_order - 1)
                * sum(
                    chi ** (2 * inner_order)
                    * mp.factorial(monomial_order)
                    / mp.factorial(inner_order)
                    * e_integral(p + summation_order + 1 + d + inner_order)
                    / 2
                    for inner_order in range(monomial_order + 1)
                )
            )
            gamma_factor = mp.gamma(p + monomial_order + mp.mpf("1.5"))
            beta_minus = (
                4
                * nu
                * inverse_sqrt_pi
                * chi ** (2 * summation_order - p - 2)
                * (
                    gamma_factor
                    / mp.gamma(mp.mpf("1.5"))
                    * E_integral(d + summation_order)
                    / 2
                    - sum(
                        chi ** (2 * inner_order + 1)
                        * gamma_factor
                        / mp.gamma(inner_order + mp.mpf("1.5"))
                        * e_integral(d + summation_order + inner_order + 1)
                        / 2
                        for inner_order in range(p + monomial_order + 1)
                    )
                )
            )
            field_moment += laguerre_coefficient * (
                field_prime_coefficients[summation_order] * beta_e
                + field_plus_coefficients[summation_order] * beta_plus
                + field_minus_coefficients[summation_order] * beta_minus
            )
    return test_moment, field_moment


def _associated_laguerre_monomial_coefficient_mp(
    polynomial_order: int,
    tensor_order: Any,
    monomial_order: int,
    mp: Any,
) -> Any:
    half = mp.mpf("0.5")
    return (
        (-1) ** monomial_order
        * mp.gamma(tensor_order + polynomial_order + 1 + half)
        / (
            mp.factorial(polynomial_order - monomial_order)
            * mp.gamma(monomial_order + tensor_order + 1 + half)
            * mp.factorial(monomial_order)
        )
    )


def _legendre_monomial_coefficient_mp(order: int, power: int, mp: Any) -> Any:
    if power < 0 or power > order or (order - power) % 2:
        return mp.mpf(0)
    half_difference = (order - power) // 2
    return (
        (-1) ** half_difference
        * mp.factorial(order + power)
        / (
            mp.power(2, order)
            * mp.factorial(half_difference)
            * mp.factorial((order + power) // 2)
            * mp.factorial(power)
        )
    )


def _spherical_polynomial_mp(
    legendre_order: int,
    radial_order: int,
    mp: Any,
    *,
    associated_laguerre: Callable[[int, Any, int], Any] | None = None,
    legendre_monomial: Callable[[int, int], Any] | None = None,
) -> tuple[tuple[int, int, Any], ...]:
    """Expand one spherical basis polynomial in parallel/perpendicular powers."""

    if associated_laguerre is None:
        associated_laguerre = lambda n, alpha, power: (  # noqa: E731
            _associated_laguerre_monomial_coefficient_mp(n, alpha, power, mp)
        )
    if legendre_monomial is None:
        legendre_monomial = lambda n, power: _legendre_monomial_coefficient_mp(  # noqa: E731
            n, power, mp
        )
    coefficients: dict[tuple[int, int], Any] = {}
    for parallel_power in range(legendre_order + 1):
        legendre = legendre_monomial(legendre_order, parallel_power)
        if legendre == 0:
            continue
        for radial_power in range(radial_order + 1):
            laguerre = associated_laguerre(
                radial_order,
                legendre_order,
                radial_power,
            )
            total_radial_power = (legendre_order - parallel_power) // 2 + radial_power
            for parallel_radial_power in range(total_radial_power + 1):
                key = (
                    parallel_power + 2 * parallel_radial_power,
                    total_radial_power - parallel_radial_power,
                )
                coefficients[key] = coefficients.get(key, mp.mpf(0)) + (
                    legendre
                    * laguerre
                    * math.comb(total_radial_power, parallel_radial_power)
                )
    return tuple(
        (parallel_power, perpendicular_power, coefficient)
        for (parallel_power, perpendicular_power), coefficient in sorted(
            coefficients.items()
        )
        if coefficient != 0
    )


def _hermite_gaussian_moment_mp(hermite_order: int, power: int, mp: Any) -> Any:
    """Integrate ``exp(-x**2) H_n(x) x**power`` analytically."""

    total = mp.mpf(0)
    for pair_order in range(hermite_order // 2 + 1):
        combined_power = power + hermite_order - 2 * pair_order
        if combined_power % 2:
            continue
        coefficient = (
            (-1) ** pair_order
            * mp.factorial(hermite_order)
            * mp.power(2, hermite_order - 2 * pair_order)
            / (mp.factorial(pair_order) * mp.factorial(hermite_order - 2 * pair_order))
        )
        total += coefficient * mp.gamma((combined_power + 1) / 2)
    return total


def _laguerre_exponential_moment_mp(
    laguerre_order: int,
    power: int,
    mp: Any,
    *,
    associated_laguerre: Callable[[int, Any, int], Any] | None = None,
) -> Any:
    """Integrate ``exp(-x) L_n(x) x**power`` analytically."""

    if associated_laguerre is None:
        associated_laguerre = lambda n, alpha, monomial: (  # noqa: E731
            _associated_laguerre_monomial_coefficient_mp(n, alpha, monomial, mp)
        )
    return sum(
        associated_laguerre(laguerre_order, -mp.mpf("0.5"), monomial_order)
        * mp.factorial(power + monomial_order)
        for monomial_order in range(laguerre_order + 1)
    )


def _legendre_to_hermite_laguerre_mp(
    legendre_order: int,
    radial_order: int,
    hermite_order: int,
    laguerre_order: int,
    mp: Any,
    *,
    spherical_polynomial: Callable[[int, int], tuple[tuple[int, int, Any], ...]]
    | None = None,
    hermite_gaussian_moment: Callable[[int, int], Any] | None = None,
    laguerre_exponential_moment: Callable[[int, int], Any] | None = None,
) -> Any:
    if spherical_polynomial is None:
        spherical_polynomial = lambda p, j: _spherical_polynomial_mp(  # noqa: E731
            p, j, mp
        )
    if hermite_gaussian_moment is None:
        hermite_gaussian_moment = lambda g, power: (  # noqa: E731
            _hermite_gaussian_moment_mp(g, power, mp)
        )
    if laguerre_exponential_moment is None:
        laguerre_exponential_moment = lambda h, power: (  # noqa: E731
            _laguerre_exponential_moment_mp(h, power, mp)
        )
    projection = sum(
        coefficient
        * hermite_gaussian_moment(hermite_order, parallel_power)
        * laguerre_exponential_moment(laguerre_order, perpendicular_power)
        for parallel_power, perpendicular_power, coefficient in spherical_polynomial(
            legendre_order, radial_order
        )
    )
    return projection / (
        mp.sqrt(mp.pi) * mp.power(2, hermite_order) * mp.factorial(hermite_order)
    )


def _forked_ordered_map(
    builder: Callable[[int], Any],
    item_count: int,
    worker_count: int,
) -> list[Any]:
    """Evaluate disjoint offline rows with copy-on-write precomputed state."""

    if worker_count == 1:
        return [builder(index) for index in range(item_count)]

    import multiprocessing

    if "fork" not in multiprocessing.get_all_start_methods():
        raise RuntimeError("parallel collision generation requires POSIX fork")
    context = multiprocessing.get_context("fork")
    chunks = [
        tuple(range(worker, item_count, worker_count)) for worker in range(worker_count)
    ]
    readers = []
    processes = []

    def run_chunk(indices: tuple[int, ...], writer: Any) -> None:
        try:
            writer.send((True, [builder(index) for index in indices]))
        except Exception as error:  # pragma: no cover - child failure propagation
            writer.send((False, repr(error)))
        finally:
            writer.close()

    for chunk in chunks:
        reader, writer = context.Pipe(duplex=False)
        process = context.Process(target=run_chunk, args=(chunk, writer))
        process.start()
        writer.close()
        readers.append(reader)
        processes.append(process)

    results = []
    try:
        for reader in readers:
            passed, payload = reader.recv()
            if not passed:
                raise RuntimeError(f"parallel collision row failed: {payload}")
            results.extend(payload)
    finally:
        for reader in readers:
            reader.close()
        for process in processes:
            process.join()
            if process.is_alive():
                process.terminate()
    return sorted(results, key=lambda result: result[0])


def coulomb_drift_kinetic_moment_matrices(
    maximum_hermite_order: int,
    maximum_laguerre_order: int,
    mass_ratio: float,
    temperature_ratio: float,
    *,
    maximum_spherical_order: int | None = None,
    maximum_spherical_radial_order: int | None = None,
    digits: int = 80,
    float64_final_contraction: bool = False,
    worker_count: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Generate drift-kinetic Coulomb test and field moment matrices.

    This evaluates equations (3.53)--(3.56) of Frei et al. (2021) directly.
    At zero Larmor radius only the azimuthal harmonic ``m=0`` remains, so the
    Bessel and Laguerre-product sums used by the finite-wavelength generator
    collapse exactly. Rows and columns use Hermite-major ``p * Nl + j``
    ordering and the paper's Laguerre convention.

    The spherical and radial limits remain explicit because collision-table
    promotion requires a resolved hierarchy, not only a resolved runtime
    Hermite--Laguerre state. ``worker_count`` partitions independent Coulomb
    speed moments through POSIX ``fork`` while keeping one worker as the
    portable default. ``float64_final_contraction`` converts only the final
    dense product after all coefficients have been evaluated at ``digits``
    precision; it is intended for bounded high-order artifact generation.
    """

    if maximum_hermite_order < 0:
        raise ValueError("maximum_hermite_order must be >= 0")
    if maximum_laguerre_order < 0:
        raise ValueError("maximum_laguerre_order must be >= 0")
    if mass_ratio <= 0.0 or not math.isfinite(mass_ratio):
        raise ValueError("mass_ratio must be finite and > 0")
    if temperature_ratio <= 0.0 or not math.isfinite(temperature_ratio):
        raise ValueError("temperature_ratio must be finite and > 0")
    if digits < 16:
        raise ValueError("digits must be >= 16")
    if worker_count < 1:
        raise ValueError("worker_count must be >= 1")

    maximum_degree = maximum_hermite_order + 2 * maximum_laguerre_order
    spherical_limit = (
        maximum_degree if maximum_spherical_order is None else maximum_spherical_order
    )
    radial_limit = (
        maximum_degree // 2
        if maximum_spherical_radial_order is None
        else maximum_spherical_radial_order
    )
    if spherical_limit < 0:
        raise ValueError("maximum_spherical_order must be >= 0")
    if radial_limit < 0:
        raise ValueError("maximum_spherical_radial_order must be >= 0")

    import mpmath as mp

    n_laguerre = maximum_laguerre_order + 1
    n_modes = (maximum_hermite_order + 1) * n_laguerre
    moment_orders = tuple(
        (p, j) for p in range(spherical_limit + 1) for j in range(radial_limit + 1)
    )

    with mp.workdps(digits):
        sigma = mp.mpf(mass_ratio)
        tau = mp.mpf(temperature_ratio)
        chi = mp.sqrt(tau / sigma)

        coulomb_e, coulomb_E = _cached_coulomb_integrals_mp(chi, mp)

        @cache
        def spherical_polynomial(p: int, j: int) -> tuple[tuple[int, int, Any], ...]:
            return _spherical_polynomial_mp(p, j, mp)

        @cache
        def hermite_gaussian_moment(g: int, power: int) -> Any:
            return _hermite_gaussian_moment_mp(g, power, mp)

        @cache
        def laguerre_exponential_moment(h: int, power: int) -> Any:
            return _laguerre_exponential_moment_mp(h, power, mp)

        @cache
        def transform(p: int, j: int, g: int, h: int) -> Any:
            left_degree = p + 2 * j
            right_degree = g + 2 * h
            if right_degree > left_degree or (left_degree - right_degree) % 2:
                return mp.mpf(0)
            return _legendre_to_hermite_laguerre_mp(
                p,
                j,
                g,
                h,
                mp,
                spherical_polynomial=spherical_polynomial,
                hermite_gaussian_moment=hermite_gaussian_moment,
                laguerre_exponential_moment=laguerre_exponential_moment,
            )

        @cache
        def direct_speed_moment(p: int, j: int, speed_power: int) -> tuple[Any, Any]:
            return _coulomb_speed_moments_mp(
                p,
                j,
                speed_power,
                sigma,
                tau,
                1,
                mp,
                coulomb_e=coulomb_e,
                coulomb_E=coulomb_E,
            )

        speed_keys: set[tuple[int, int, int]] = set()
        for output_hermite in range(maximum_hermite_order + 1):
            for output_laguerre in range(n_laguerre):
                output_degree = output_hermite + 2 * output_laguerre
                maximum_speed_order = output_laguerre + output_hermite // 2
                for p, j in moment_orders:
                    if p > output_degree:
                        continue
                    for speed_order in range(maximum_speed_order + 1):
                        if output_laguerre > speed_order + p // 2:
                            continue
                        if output_degree > p + 2 * speed_order:
                            continue
                        if (p + 2 * speed_order - output_degree) % 2:
                            continue
                        speed_keys.update(
                            (p, j, speed_power)
                            for speed_power in range(speed_order + 1)
                        )
        ordered_speed_keys = tuple(sorted(speed_keys))

        def build_speed_moment(index: int):
            key = ordered_speed_keys[index]
            return key, direct_speed_moment(*key)

        speed_moments = dict(
            _forked_ordered_map(
                build_speed_moment,
                len(ordered_speed_keys),
                min(worker_count, len(ordered_speed_keys)),
            )
        )

        @cache
        def integrated_speed(p: int, j: int, t: int) -> tuple[Any, Any]:
            test_speed = mp.mpf(0)
            field_speed = mp.mpf(0)
            for speed_power in range(t + 1):
                laguerre_coefficient = _associated_laguerre_monomial_coefficient_mp(
                    t, p, speed_power, mp
                )
                test_term, field_term = speed_moments[(p, j, speed_power)]
                test_speed += laguerre_coefficient * test_term
                field_speed += laguerre_coefficient * field_term
            return test_speed, field_speed

        # Equation (3.54): map runtime Hermite--Laguerre coefficients to the
        # particle spherical moments used by both collision components.
        moment_map = mp.matrix(len(moment_orders), n_modes)
        for moment_index, (p, j) in enumerate(moment_orders):
            for g in range(maximum_hermite_order + 1):
                normalization = mp.sqrt(mp.power(2, g) * mp.factorial(g))
                for h in range(n_laguerre):
                    moment_map[moment_index, g * n_laguerre + h] = (
                        transform(p, j, g, h) * normalization
                    )

        test_projection = mp.matrix(n_modes, len(moment_orders))
        field_projection = mp.matrix(n_modes, len(moment_orders))
        for output_hermite in range(maximum_hermite_order + 1):
            output_normalization = mp.sqrt(
                mp.power(2, output_hermite) * mp.factorial(output_hermite)
            )
            for output_laguerre in range(n_laguerre):
                row = output_hermite * n_laguerre + output_laguerre
                maximum_speed_order = output_laguerre + output_hermite // 2
                for moment_index, (p, j) in enumerate(moment_orders):
                    if p > output_hermite + 2 * output_laguerre:
                        continue
                    sigma_pj = (
                        mp.factorial(p)
                        * mp.gamma(p + j + mp.mpf("1.5"))
                        / (
                            mp.power(2, p)
                            * mp.gamma(p + mp.mpf("1.5"))
                            * mp.factorial(j)
                        )
                    )
                    angular = (
                        mp.power(2, p)
                        * mp.factorial(p) ** 2
                        / (sigma_pj * mp.factorial(2 * p) * (2 * p + 1))
                    )
                    test_coefficient = mp.mpf(0)
                    field_coefficient = mp.mpf(0)
                    for speed_order in range(maximum_speed_order + 1):
                        if output_laguerre > speed_order + p // 2:
                            continue
                        inverse_prefactor = (
                            mp.sqrt(mp.pi)
                            * mp.power(2, output_hermite)
                            * mp.factorial(output_hermite)
                            * mp.factorial(speed_order)
                            * (p + mp.mpf("0.5"))
                            / mp.gamma(speed_order + p + mp.mpf("1.5"))
                        )
                        inverse = inverse_prefactor * transform(
                            p,
                            speed_order,
                            output_hermite,
                            output_laguerre,
                        )
                        if inverse == 0:
                            continue
                        test_speed, field_speed = integrated_speed(p, j, speed_order)
                        common = angular * inverse / output_normalization
                        test_coefficient += common * test_speed
                        field_coefficient += common * field_speed
                    test_projection[row, moment_index] = test_coefficient
                    field_projection[row, moment_index] = field_coefficient

        if float64_final_contraction:
            moment_map_float = np.asarray(moment_map.tolist(), dtype=np.float64)
            test = (
                np.asarray(test_projection.tolist(), dtype=np.float64)
                @ moment_map_float
            )
            field = (
                np.asarray(field_projection.tolist(), dtype=np.float64)
                @ moment_map_float
            )
        else:
            test = np.asarray((test_projection * moment_map).tolist(), dtype=np.float64)
            field = np.asarray(
                (field_projection * moment_map).tolist(), dtype=np.float64
            )
    return test, field


# --- gyrokinetic like-species Coulomb operator: independent quadratures ---
def _gyrokinetic_basis(nl: int, nm: int, par: np.ndarray, perp2: np.ndarray):
    """Signed Hermite-Laguerre functions and their gradient factors."""

    from scipy.special import eval_genlaguerre, eval_hermite, gammaln

    values, perp_factor, par_derivative = [], [], []
    for p in range(nm):
        norm = np.exp(-0.5 * (p * np.log(2.0) + gammaln(p + 1)))
        h = norm * eval_hermite(p, par)
        dh = norm * 2 * p * eval_hermite(p - 1, par) if p else 0 * par
        for j in range(nl):
            lag = (-1) ** j * eval_genlaguerre(j, 0, perp2)
            dlag = (
                (-1) ** (j + 1) * eval_genlaguerre(j - 1, 1, perp2) if j else 0 * perp2
            )
            values.append(h * lag)
            perp_factor.append(2 * h * dlag)  # d/dx1 = x1 * this
            par_derivative.append(dh * lag)
    return np.array(values), np.array(perp_factor), np.array(par_derivative)


def _spherical_rule(nx: int, nxi: int, nth: int, xmax: float = 8.0, panels: int = 4):
    from scipy.special import roots_legendre

    edges = np.linspace(0.0, xmax, panels + 1)
    t, w = roots_legendre(nx)
    x = np.concatenate(
        [(a + b) / 2 + (b - a) / 2 * t for a, b in zip(edges, edges[1:])]
    )
    wx = np.concatenate([(b - a) / 2 * w for a, b in zip(edges, edges[1:])])
    xi, wxi = roots_legendre(nxi)
    theta = 2 * np.pi * np.arange(nth) / nth
    X, XI, TH = np.meshgrid(x, xi, theta, indexing="ij")
    W = (wx * x**2)[:, None, None] * wxi[None, :, None] * (2 * np.pi / nth)
    return X, XI, TH, W * np.pi**-1.5 * np.exp(-(X**2))


def gyrokinetic_coulomb_test_part_quadrature(
    nl: int, nm: int, bessel_argument: float, nx: int = 16, nxi: int = 12, nth: int = 32
) -> np.ndarray:
    """Brute-force gyroaveraged linearized Landau test part in the moment basis.

    ``-int F_M (grad psi_i + i q psi_i) . D . (grad psi_j - i q psi_j) d^3x`` with
    ``q = B e_1``, ``D = D_par xx + D_perp (I - xx)``, ``D_par = G(x)/x`` and
    ``D_perp = (erf x - G)/(2x)``; 3D product rule in (x, xi, gyroangle). The
    imaginary part vanishes by symmetry and is returned for checking.
    """

    from scipy.special import erf

    X, XI, TH, W = _spherical_rule(nx, nxi, nth)
    par, perp = X * XI, X * np.sqrt(1 - XI**2)
    x1, x2 = perp * np.cos(TH), perp * np.sin(TH)
    G = (erf(X) - 2 * X * np.exp(-X * X) / np.sqrt(np.pi)) / (2 * X * X)
    d_par, d_perp = G / X, (erf(X) - G) / (2 * X)
    unit = np.stack([x1, x2, par]) / X
    value, perp_factor, par_derivative = _gyrokinetic_basis(nl, nm, par, perp**2)
    phase = np.exp(-1j * bessel_argument * x1)
    grad = np.stack(
        [
            phase * (perp_factor * x1 - 1j * bessel_argument * value),
            phase * perp_factor * x2,
            phase * par_derivative,
        ],
        axis=1,
    )
    along = np.einsum("c...,nc...->n...", unit, grad)
    flux = d_perp * grad + (d_par - d_perp) * unit[None] * along[:, None]
    n = grad.shape[0]
    return -(np.conj(grad) * W).reshape(n, -1) @ flux.reshape(n, -1).T


def gyrokinetic_coulomb_field_part_projection(
    nl: int, nm: int, bessel_argument: float, degree: int
) -> np.ndarray:
    """Field part from the spherical-harmonic expansion of ``exp(-i q.x) psi_j``.

    Each ``psi_j exp(-i B x1)`` is projected on orthonormal
    ``N_lk x^l L_k^(l+1/2)(x^2) sqrt(4 pi/(2l+1)) Y_lm`` up to total degree
    ``degree`` by (x, xi) quadrature, the gyroangle integral giving
    ``(-i)^m J_m(B x_perp)``; GKX's drift-kinetic Legendre-Sonine field blocks
    act on each ``(l, m)``.
    """

    from scipy.special import eval_genlaguerre, gammaln, jv, lpmv, roots_legendre

    from gkx.operators.linear.collision_tables import (
        _hermite_laguerre_to_legendre_sonine,
        _landau_parts,
    )

    edges = np.linspace(0.0, 8.0, 9)
    t, w = roots_legendre(20)
    x = np.concatenate(
        [(a + b) / 2 + (b - a) / 2 * t for a, b in zip(edges, edges[1:])]
    )
    wx = np.concatenate([(b - a) / 2 * w for a, b in zip(edges, edges[1:])])
    xi, wxi = roots_legendre(degree + 12)
    X, XI = np.meshgrid(x, xi, indexing="ij")
    weight = (wx * x**2)[:, None] * wxi[None, :] * 2 * np.pi**-0.5 * np.exp(-(X**2))
    perp = X * np.sqrt(1 - XI**2)
    psi = _gyrokinetic_basis(nl, nm, X * XI, perp**2)[0].reshape(nl * nm, -1)
    field = _landau_parts(1, degree + 1, 1.0, 1.0, True)[2]
    labels = np.asarray(_hermite_laguerre_to_legendre_sonine(1, degree + 1)[1])
    out = np.zeros((nl * nm, nl * nm))
    for m in range(degree + 1):
        bessel = jv(m, bessel_argument * perp) * weight
        for l in range(m, degree + 1):  # noqa: E741
            k = np.arange((degree - l) // 2 + 1)
            norm = np.exp(
                0.5 * (0.5 * np.log(np.pi) + np.log(2 * l + 1) + gammaln(k + 1))
                - 0.5 * (np.log(2.0) + gammaln(k + l + 1.5))
            )
            ylm = np.sqrt(np.exp(gammaln(l - m + 1) - gammaln(l + m + 1))) * lpmv(
                m, l, XI
            )
            rows = np.stack(
                [
                    n * X**l * eval_genlaguerre(kk, l + 0.5, X**2) * ylm
                    for n, kk in zip(norm, k)
                ]
            ).reshape(len(k), -1)
            projection = rows @ (bessel.ravel() * psi).T
            block = field[np.ix_(labels == l, labels == l)]
            out += (1 if m == 0 else 2) * projection.T @ block @ projection
    return out


# --- from scripts/campaigns/vmec_state_sensitivity.py (removed; see plan/log.md) ---
def _array_parity_metrics(
    candidate: Any, reference: Any, *, floor: float = 1.0e-12
) -> dict[str, object]:
    cand = np.asarray(candidate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    metrics: dict[str, object] = {
        "candidate_shape": [int(v) for v in cand.shape],
        "reference_shape": [int(v) for v in ref.shape],
        "shape_match": bool(cand.shape == ref.shape),
    }
    if cand.shape != ref.shape:
        return metrics
    diff = cand - ref
    ref_scale = max(float(np.nanmax(np.abs(ref))) if ref.size else 0.0, float(floor))
    local_scale = np.maximum(np.abs(ref), float(floor))
    metrics.update(
        {
            "max_abs": float(np.nanmax(np.abs(diff))) if diff.size else 0.0,
            "rms_abs": float(np.sqrt(np.nanmean(diff * diff))) if diff.size else 0.0,
            "max_rel_pointwise": float(np.nanmax(np.abs(diff) / local_scale))
            if diff.size
            else 0.0,
            "rms_rel_pointwise": float(np.sqrt(np.nanmean((diff / local_scale) ** 2)))
            if diff.size
            else 0.0,
            "reference_scale": ref_scale,
            "normalized_max_abs": float(np.nanmax(np.abs(diff)) / ref_scale)
            if diff.size
            else 0.0,
            "candidate_min": float(np.nanmin(cand)) if cand.size else 0.0,
            "candidate_max": float(np.nanmax(cand)) if cand.size else 0.0,
            "reference_min": float(np.nanmin(ref)) if ref.size else 0.0,
            "reference_max": float(np.nanmax(ref)) if ref.size else 0.0,
        }
    )
    return metrics


def _scalar_parity_metrics(
    candidate: Any, reference: Any, *, floor: float = 1.0e-12
) -> dict[str, float]:
    cand = float(np.asarray(candidate))
    ref = float(np.asarray(reference))
    diff = cand - ref
    scale = max(abs(ref), float(floor))
    return {
        "candidate": cand,
        "reference": ref,
        "abs": abs(diff),
        "rel": abs(diff) / scale,
    }


# --- from scripts/artifacts/build_analytic_benchmarks.py (removed; see plan/log.md) ---
ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "docs/_static/analytic_benchmarks.json"

ZONAL_DECK = ROOT / "benchmarks/cases/miller_zonal_response.toml"

EM_DECK = ROOT / "examples/06_electromagnetic/case_full.toml"

R_OVER_A = 2.77778

M_E = 1.0 / 1836.15


def rosenbluth_hinton(q: float, eps: float) -> float:
    """Rosenbluth & Hinton, PRL 80, 724 (1998): 1/(1 + 1.6 q^2/sqrt(eps))."""
    return 1.0 / (1.0 + 1.6 * q**2 / np.sqrt(eps))


def xiao_catto(
    q: float, eps: float, kappa: float = 1.0, delta: float = 0.0, shift: float = 0.0
) -> float:
    """Xiao & Catto, PoP 13, 082307 (2006), Eqs. (38)-(39)."""
    s = (
        3.27
        + np.sqrt(eps)
        + 0.722 * eps
        - 1.443 * delta
        - 2.945 * shift / eps
        + (0.692 * kappa**2 - 0.722) / q**2 * eps
    ) / (1.0 + kappa**2)
    return 1.0 / (1.0 + s * q**2 / np.sqrt(eps))


def xiao_catto_short_wavelength(q: float, eps: float, k_rho_p: float) -> float:
    """Xiao & Catto, PoP 13, 102311 (2006), Eqs. (13)-(16), collisionless residual.

    ``1 / (1 + q^2 Theta / eps^2)`` with ``Theta`` from
    ``support.literature.theta_xc06``; ``k_rho_p = k_x rho_i q / eps`` is the
    wavenumber times the poloidal gyroradius. Concentric circles, accurate to
    O(eps^(7/2)) and requiring ``(k_rho_p)^4 << 1``. The paper checks it
    against its own numerical polarization up to ``k_rho_p`` about 0.7 and
    ``eps`` 0.3, and the helper refuses anything outside ``eps <= 0.3`` and
    ``k_rho_p <= 1``. The ``k_rho_p`` term of ``Theta`` changes sign of
    ``Theta`` at ``k_rho_p`` = 2.7, 2.1, 1.6 for ``eps`` = 0.1, 0.18, 0.3, so
    inside that range ``Theta`` stays positive; ``k_rho_p -> 0`` gives the
    long-wavelength polarization of the same paper (Eq. (13)), which differs
    from ``xiao_catto`` (PoP 13, 082307) by 1.6% at ``q = 1.4``, ``eps`` 0.18.
    """
    if not 0.0 < eps <= 0.3:
        raise ValueError(f"eps={eps} outside the range 0 < eps <= 0.3 of the formula")
    if not 0.0 <= k_rho_p <= 1.0:
        raise ValueError(f"k_rho_p={k_rho_p} outside 0 <= k_rho_p <= 1 of the formula")
    return 1.0 / (1.0 + q**2 * theta_xc06(eps, k_rho_p) / eps**2)


def _zfun(z: complex) -> complex:
    return 1j * np.sqrt(np.pi) * wofz(z)


def sw_gam_formula(
    q: float, tau_e: float = 1.0, krai: float = 0.0
) -> tuple[float, float]:
    """Sugama & Watanabe, JPP 72, 825 (2006), Eqs. (2.9)-(2.10).

    Returns (omega_G, gamma) in v_ti/R0 (GKX units); tau_e = T_e/T_i and
    krai = k_r rho_i (GKX rho_i = sqrt(T_i/m_i)/Omega_i).
    """
    w = np.sqrt(7 + 4 * tau_e) / 2
    w *= np.sqrt(
        1 + 2 * (23 + 16 * tau_e + 4 * tau_e**2) / (q**2 * (7 + 4 * tau_e) ** 2)
    )
    wh, kq2 = q * w, 2 * (krai * q) ** 2
    corr = 1 + 2 * (23 / 4 + 4 * tau_e + tau_e**2) / (q**2 * (7 / 2 + 2 * tau_e) ** 2)
    br = np.exp(-(wh**2)) * (wh**4 + (1 + 2 * tau_e) * wh**2) + 0.25 * kq2 * np.exp(
        -(wh**2) / 4
    ) * (wh**6 / 64 + (1 + 3 * tau_e / 8) * (wh**4 / 8 + 3 * wh**2 / 4))
    return float(np.sqrt(2) * w), float(-np.sqrt(2 * np.pi) / 2 * q * br / corr)


def _sw_inverse_k(wh: complex, q: float, tau_e: float, krai: float) -> complex:
    """SW Eq. (2.7); wh = R0 q omega / sqrt(2 T_i/m_i). Z_r is read as Re Z."""
    z = _zfun(wh)
    a = 2 * wh + (2 * wh**2 + 1) * z
    d = 1.0 / tau_e + 1 + wh * z
    main = 2 * wh**3 + 3 * wh + (2 * wh**4 + 2 * wh**2 + 1) * z - wh / 2 * a**2 / d
    wr = wh.real
    zr = _zfun(wr)
    ar, dr = 2 * wr + (2 * wr**2 + 1) * zr, 1.0 / tau_e + 1 + wr * zr.real
    orbit = wr**6 / 64 + (wr**4 / 8 + 3 * wr**2 / 4 + 3 + 6 / wr**2) * (
        1 - 3 * wr / 16 * ar / dr
    )
    main += 1j * np.sqrt(np.pi) / 2 * 2 * (krai * q) ** 2 * np.exp(-(wr**2) / 4) * orbit
    return -1j * wh - 1j * q**2 / 2 * main


def sw_gam_root(q: float, tau_e: float = 1.0, krai: float = 0.0) -> tuple[float, float]:
    """Root of SW Eq. (2.7), (omega_G, gamma) in v_ti/R0 (GKX units)."""
    w, g = (x / np.sqrt(2) for x in sw_gam_formula(q, tau_e, krai))
    x0, x1 = q * complex(w, g), q * complex(1.01 * w, g)
    f0, f1 = _sw_inverse_k(x0, q, tau_e, krai), _sw_inverse_k(x1, q, tau_e, krai)
    for _ in range(100):
        x0, x1 = x1, x1 - f1 * (x1 - x0) / (f1 - f0)
        f0, f1 = f1, _sw_inverse_k(x1, q, tau_e, krai)
        if abs(x1 - x0) < 1e-12:
            break
    return float(np.sqrt(2) * x1.real / q), float(np.sqrt(2) * x1.imag / q)


def _ballooning_crosses(s: float, a: float, tmax: float) -> bool:
    """Even solution of CHT Eq. (10) has a zero on (0, tmax] (Newcomb: unstable)."""

    def rhs(t: float, y: np.ndarray) -> list[float]:
        h = s * t - a * np.sin(t)
        return [y[1] / (1 + h * h), -a * (np.cos(t) + h * np.sin(t)) * y[0]]

    def event(t: float, y: np.ndarray) -> float:
        return y[0]

    event.terminal = True  # type: ignore[attr-defined]
    sol = solve_ivp(
        rhs, [0.0, tmax], [1.0, 0.0], events=event, rtol=1e-10, atol=1e-13, max_step=0.5
    )
    return sol.t_events[0].size > 0


def cht_alpha_crit(
    s: float,
    tmax: float = 400.0,
    tol: float = 1e-4,
    bracket: tuple[float, float] | None = None,
) -> float:
    """Ideal s-alpha first-stability boundary, Connor-Hastie-Taylor PRL 40, 396.

    The truncated domain overestimates by O(1/tmax): 400 is within 2e-3 of the
    converged values in REPORT.md section 2.6 for 0.4 <= s <= 1.5. `bracket`
    (stable, unstable) skips the coarse scan.
    """
    if bracket is None:
        grid = np.linspace(0.05, 2.0, 40)
        i = next(k for k, a in enumerate(grid) if _ballooning_crosses(s, a, tmax))
        bracket = (grid[i - 1], grid[i])
    lo, hi = bracket
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if _ballooning_crosses(s, mid, tmax) else (mid, hi)
    return float(0.5 * (lo + hi))


def pkj_beta_mhd(s_hat: float, q: float, rln: float, rlti: float, rlte: float) -> float:
    """Pueschel-Kammerer-Jenko PoP 15, 102310 (2008): 0.6 s/(q^2 sum R/L)."""
    return 0.6 * s_hat / (q**2 * (2 * rln + rlti + rlte))


def fit_zonal_response(
    t: np.ndarray, phi: np.ndarray, tmin: float = 2.0
) -> tuple[float, float, float]:
    """Fit phi_inf + A cos(omega t + p) exp(gamma t) over t >= tmin.

    Returns (residual, omega_G, gamma) in the units of ``t``. Fitting the GAM
    and the residual together removes the bias of a tail mean over a few
    weakly damped GAM periods.
    """
    from scipy.optimize import curve_fit

    t, phi = np.asarray(t, float), np.asarray(phi, float)
    keep = t >= tmin
    spectrum = np.abs(np.fft.rfft(phi[keep] - phi[keep].mean()))
    omega0 = (
        2 * np.pi * np.fft.rfftfreq(keep.sum(), t[1] - t[0])[int(np.argmax(spectrum))]
    )

    def model(
        x: np.ndarray, res: float, amp: float, om: float, gam: float, ph: float
    ) -> np.ndarray:
        return res + amp * np.cos(om * x + ph) * np.exp(gam * (x - tmin))

    p0 = [float(phi[keep][-len(phi[keep]) // 3 :].mean()), 0.3, omega0, -0.05, 0.0]
    popt, _ = curve_fit(model, t[keep], phi[keep], p0=p0, maxfev=20000)
    return float(popt[0]), float(abs(popt[2])), float(popt[3])


def zonal_run(
    q: float,
    eps: float,
    kx: float,
    *,
    model: str = "s-alpha",
    kappa: float = 1.0,
    Nm: int = 128,
    Nz: int = 32,
    t_max_R0: float = 22.0,
    dt: float = 2.5e-3,
    hyper: bool = False,
    Nl: int = 4,
) -> dict:
    """ky = 0, Boltzmann electrons with the zonal correction, rhoc = 0.5 a.

    Returns the z-averaged zonal potential over its t = 0 value, t in R0/v_ti.
    `hyper` switches on the GX |k_z| Hermite hypercollisions, which absorb the
    free-streaming recurrence of a low-Nm run.
    """
    from gkx.runtime import run_runtime_linear

    cfg, _ = load_runtime_from_toml(ZONAL_DECK)
    r0 = 0.5 / eps
    geo = replace(
        cfg.geometry, model=model, q=q, s_hat=0.8, epsilon=eps, R0=r0, rhoc=0.5
    )
    if model == "miller":
        geo = replace(
            geo, R_geo=r0, shift=0.0, akappa=kappa, akappri=0.0, tri=0.0, tripri=0.0
        )
    cfg = replace(cfg, geometry=geo, grid=replace(cfg.grid, Nz=Nz, Lx=2 * np.pi / kx))
    if hyper:
        cfg = replace(
            cfg,
            physics=replace(cfg.physics, hypercollisions=True),
            terms=replace(cfg.terms, hypercollisions=1.0),
            collisions=replace(cfg.collisions, hypercollisions_kz=1.0),
        )
    stride = max(1, int(round(0.05 / dt)))
    res = run_runtime_linear(
        cfg,
        ky_target=0.0,
        kx_target=kx,
        Nl=Nl,
        Nm=Nm,
        solver="time",
        dt=dt,
        steps=stride * int(np.ceil(t_max_R0 * r0 / dt / stride)),
        sample_stride=stride,
        fit_signal="phi",
        require_positive=False,
        min_points=4,
    )
    field = np.asarray(res.field_history)[:, 0]
    k = int(np.argmax(np.abs(field[0]).max(axis=1)))
    trace = np.real(field[:, k].mean(axis=1))
    return {
        "t": (np.asarray(res.t) / r0).round(5).tolist(),
        "phi": (trace / trace[0]).round(6).tolist(),
    }


def em_run(
    ky: float,
    beta: float,
    tprim: float,
    *,
    fprim: float = 0.8,
    geom: str = "s-alpha",
    consistent: bool = False,
    bpar: bool = False,
    q: float = 1.4,
    s_hat: float = 0.786,
    eps: float = 0.18,
    Nm: int = 16,
    Nl: int = 4,
    nperiod: int = 3,
    t_max: float = 60.0,
    dt: float = 1e-3,
) -> dict:
    """Linear EM CBC-like point, kinetic hydrogen electrons, lengths in a (R0 = 2.78 a).

    `consistent` sets the s-alpha alpha (or Miller betaprim) from beta and the
    gradients; otherwise alpha = 0 as in Pueschel-Kammerer-Jenko.
    """
    from gkx.runtime import run_runtime_linear

    cfg, _ = load_runtime_from_toml(EM_DECK)
    species = tuple(
        replace(s, tprim=tprim, fprim=fprim, mass=M_E if s.charge < 0 else 1.0)
        for s in cfg.species
    )
    drive = 2 * (tprim + fprim)
    geo = replace(cfg.geometry, q=q, s_hat=s_hat, epsilon=eps, R0=R_OVER_A)
    if geom == "miller":
        geo = replace(
            geo,
            model="miller",
            R_geo=R_OVER_A,
            shift=0.0,
            akappa=1.0,
            akappri=0.0,
            tri=0.0,
            tripri=0.0,
            betaprim=-beta * drive if consistent else 0.0,
        )
    else:
        geo = replace(
            geo,
            model="s-alpha",
            alpha=q**2 * beta * drive * R_OVER_A if consistent else 0.0,
        )
    cfg = replace(
        cfg,
        species=species,
        geometry=geo,
        grid=replace(
            cfg.grid, nperiod=nperiod, ntheta=32, Nz=32 * (2 * nperiod - 1), y0=1.0 / ky
        ),
        physics=replace(cfg.physics, beta=beta, use_bpar=bpar),
        terms=replace(cfg.terms, bpar=float(bpar)),
        time=replace(cfg.time, damp_ends_rate=100.0, t_max=t_max, dt=dt),
    )
    stride = max(1, int(round(0.2 / dt)))
    res = run_runtime_linear(
        cfg,
        ky_target=ky,
        Nl=Nl,
        Nm=Nm,
        solver="time",
        dt=dt,
        steps=stride * int(np.ceil(t_max / dt / stride)),
        sample_stride=stride,
        require_positive=False,
    )
    return {
        "ky": float(res.ky),
        "beta": beta,
        "tprim": tprim,
        "fprim": fprim,
        "geom": geom,
        "consistent": consistent,
        "bpar": bpar,
        "Nm": Nm,
        "nperiod": nperiod,
        "gamma": float(res.gamma),
        "omega": float(res.omega),
        "settled": bool(res.fit_settled),
    }


def _zonal_job(args: tuple) -> tuple[str, dict]:
    name, a, kw = args
    return name, {"args": a, **kw, **zonal_run(*a, **kw)}


def _em_job(kw: dict) -> dict:
    return em_run(**kw)


ZONAL_CASES = {
    "rh_q1.4": ((1.4, 0.18, 0.05), {}),
    "rh_q1.4_kx0.025": ((1.4, 0.18, 0.025), {}),
    "rh_q1.0": ((1.0, 0.18, 0.05), {}),
    "rh_q2.0": ((2.0, 0.18, 0.05), {}),
    "rh_miller_q1.4": ((1.4, 0.18, 0.05), {"model": "miller"}),
    "xc_kappa1": ((2.0, 0.2, 0.05), {"model": "miller", "kappa": 1.0}),
    "xc_kappa3": ((2.0, 0.2, 0.05), {"model": "miller", "kappa": 3.0}),
    "sw_fig1": ((1.5, 0.1, 0.131), {}),
}


def em_cases(case: str) -> list[dict]:
    if case == "pkj":
        return [
            {"ky": 0.2, "beta": b, "tprim": 6.89 / R_OVER_A, "bpar": bp}
            for bp in (False, True)
            for b in (0.012, 0.013, 0.014, 0.015, 0.016, 0.017, 0.018)
        ]
    if case == "az":
        return [
            {
                "ky": ky,
                "beta": 0.015,
                "tprim": rlt / R_OVER_A,
                "geom": geom,
                "consistent": True,
                "bpar": True,
                "t_max": 20.0,
                "dt": 2.5e-4,
                "nperiod": 6,
                "Nm": 32,
            }
            for geom in ("miller", "s-alpha")
            for rlt in (35.0, 15.0)
            for ky in (0.05, 0.1, 0.2)
        ]
    if case == "cht":
        return [
            {
                "ky": 0.05,
                "beta": b,
                "tprim": 6.89 / R_OVER_A,
                "geom": "miller",
                "consistent": True,
                "bpar": True,
                "t_max": 100.0,
                "nperiod": 6,
            }
            for b in (0.008, 0.010, 0.012, 0.014, 0.016)
        ]
    raise SystemExit(f"unknown case {case!r}")


def main(argv: list[str]) -> int:
    data = json.loads(OUT.read_text()) if OUT.exists() else {}
    with ProcessPoolExecutor(max_workers=8) as pool:
        for case in argv:
            if case == "zonal":
                jobs = [(n, a, kw) for n, (a, kw) in ZONAL_CASES.items()]
                data["zonal"] = dict(pool.map(_zonal_job, jobs))
            else:
                data[case] = list(pool.map(_em_job, em_cases(case)))
            OUT.write_text(json.dumps(data, indent=1) + "\n")
    return 0


# --- from scripts/artifacts/build_landau_damping_figure.py (removed; see plan/log.md) ---
_CONVENTION = np.sqrt(2.0)

_NU_SCAN = np.array([0.020, 0.015, 0.010, 0.0075, 0.005, 0.004, 0.003, 0.002])

_TERMS = LinearTerms(
    mirror=0.0,
    curvature=0.0,
    gradb=0.0,
    diamagnetic=0.0,
    collisions=1.0,
    hypercollisions=0.0,
    end_damping=0.0,
)


def plasma_dispersion(zeta: complex) -> complex:
    """Fried-Conte ``Z(zeta)`` via the Faddeeva function."""

    return 1j * np.sqrt(np.pi) * wofz(zeta)


def exact_root(te_over_ti: float, guess: complex) -> complex:
    """Root of ``1 + T_i/T_e + zeta Z(zeta) = 0`` as ``omega/(k_par v_ti)``."""

    tau = 1.0 / te_over_ti

    def residual(v: np.ndarray) -> list[float]:
        z = complex(v[0], v[1])
        f = 1.0 + tau + z * plasma_dispersion(z)
        return [f.real, f.imag]

    sol = fsolve(residual, [guess.real, guess.imag])
    return _CONVENTION * complex(sol[0], sol[1])


def _slab_setup(hermite: int, nu: float, te_over_ti: float):
    """Build the GKX slab flux tube, cache and jitted RHS for this problem.

    ``Ly`` is deliberately huge so the single retained ``ky`` is ~1e-4: that is
    the ``k_perp rho_i -> 0`` limit the dispersion relation is written in. The
    box length in ``z`` makes the parallel harmonic satisfy ``k_par v_ti = 1``,
    so time is directly comparable with the root.
    """

    grid = build_spectral_grid(
        GridConfig(Nx=1, Ny=2, Nz=32, Lx=1.0e4, Ly=1.0e4, boundary="periodic")
    )
    geometry = SlabGeometry.from_config(
        GeometryConfig(q=1.0, s_hat=0.0, epsilon=0.0, R0=1.0)
    )
    # GKX's tau_e is T_i/T_e (docs/theory.rst), the reciprocal of the ratio this
    # script is parameterized by. T_e = T_i cannot distinguish the two, so the
    # T_e/T_i = 10 case is what actually pins the convention.
    params = linear_params_for_geometry(geometry, tau_e=1.0 / te_over_ti, nu=nu)
    cache = build_linear_cache(grid, geometry, params, 1, hermite)
    rhs = jax.jit(
        lambda state: linear_rhs_cached(
            state, cache, params, terms=_TERMS, use_jit=False
        )[0]
    )
    return grid, rhs


def evolve(
    *, hermite: int, nu: float, te_over_ti: float, t_max: float, dt: float = 0.002
) -> tuple[np.ndarray, np.ndarray]:
    """RK4-evolve GKX's linear operator; return ``(t, Re g_0)`` for the mode."""

    grid, rhs = _slab_setup(hermite, nu, te_over_ti)
    z = np.asarray(grid.z)
    weight = jnp.asarray(np.exp(-1j * z))

    state = (
        jnp.zeros(
            (1, 1, hermite, grid.ky.size, grid.kx.size, grid.z.size),
            dtype=jnp.complex128,
        )
        .at[0, 0, 0, 1, 0, :]
        .set(jnp.asarray(np.exp(1j * z)))
    )

    def project(s: jnp.ndarray) -> float:
        return float(
            jnp.real(jnp.sum(jnp.asarray(s)[0, 0, 0, 1, 0, :] * weight) / z.size)
        )

    steps = int(round(t_max / dt))
    signal = np.empty(steps + 1)
    signal[0] = project(state)
    for index in range(steps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        signal[index + 1] = project(state)

    return np.arange(steps + 1) * dt, signal


def operator_matrix(hermite: int, nu: float, te_over_ti: float) -> np.ndarray:
    """Extract GKX's linear operator for this mode as a dense Hermite matrix.

    Applies ``linear_rhs_cached`` to each Hermite basis vector, so the spectrum
    in panel (b) belongs to the production operator rather than a model of it.
    """

    grid, rhs = _slab_setup(hermite, nu, te_over_ti)
    z = np.asarray(grid.z)
    profile = jnp.asarray(np.exp(1j * z))
    weight = jnp.asarray(np.exp(-1j * z))

    base = jnp.zeros(
        (1, 1, hermite, grid.ky.size, grid.kx.size, grid.z.size), dtype=jnp.complex128
    )
    matrix = np.zeros((hermite, hermite), dtype=complex)
    for column in range(hermite):
        response = rhs(base.at[0, 0, column, 1, 0, :].set(profile))
        matrix[:, column] = np.asarray(
            jnp.sum(jnp.asarray(response)[0, 0, :, 1, 0, :] * weight, axis=-1) / z.size
        )
    return matrix


def fit_standing_wave(
    times: np.ndarray,
    signal: np.ndarray,
    window: tuple[float, float],
    guess: tuple[float, float, float, float],
) -> tuple[float, float]:
    """Fit ``A exp(gamma t) cos(omega t + phi)`` and return ``(gamma, omega)``."""

    mask = (times >= window[0]) & (times <= window[1])

    def model(t: np.ndarray, amp: float, gamma: float, omega: float, phase: float):
        return amp * np.exp(gamma * t) * np.cos(omega * t + phase)

    popt, _ = curve_fit(model, times[mask], signal[mask], p0=guess, maxfev=200_000)
    return float(popt[1]), float(popt[2])


# --- from scripts/artifacts/build_recurrence_closure_figure.py (removed; see plan/log.md) ---
def _hypercollision_rate(hermite: int, *, f_hyper: float = 1.0) -> np.ndarray:
    """GX Appendix-B eq. (B12) hypercollision profile, applied for ``m > 2``."""

    order = hermite / 2.0
    m = np.arange(hermite, dtype=float)
    rate = (
        np.log(10.0)
        * f_hyper
        * (order + 0.5)
        / hermite ** (order + 0.5)
        * m ** (order + 0.5)
    )
    return np.where(m > 2, rate, 0.0)


def free_streaming_revival(
    hermite: int, closure: str, *, t_max: float | None = None, dt: float = 0.002
) -> tuple[np.ndarray, np.ndarray]:
    """Evolve the free-streaming Hermite hierarchy from ``g_0 = 1``.

    ``k_par v_ti = 1``, so the recurrence time is ``2 sqrt(N_m)`` directly.
    """

    limit = t_max if t_max is not None else 3.2 * np.sqrt(hermite)
    m = np.arange(hermite, dtype=float)
    up = np.sqrt(m + 1.0)
    down = np.sqrt(m)

    damping = np.zeros(hermite)
    if closure == "hypercollisions":
        damping = _hypercollision_rate(hermite)
    tail = 0.0
    if closure == "reflectionless":
        tail = hermite_closure_coefficient(hermite) * np.sqrt(hermite)

    def rhs(state: np.ndarray) -> np.ndarray:
        out = np.zeros_like(state)
        out[:-1] += -1j * up[:-1] * state[1:]
        out[1:] += -1j * down[1:] * state[:-1]
        out -= damping * state
        if tail:
            # -R sqrt(M+1) v |k_par| G_M, confined to the last moment.
            out[-1] -= tail * state[-1]
        return out

    state = np.zeros(hermite, dtype=complex)
    state[0] = 1.0
    steps = int(round(limit / dt))
    times = np.arange(steps + 1) * dt
    amplitude = np.empty(steps + 1)
    amplitude[0] = 1.0
    for index in range(steps):
        k1 = rhs(state)
        k2 = rhs(state + 0.5 * dt * k1)
        k3 = rhs(state + 0.5 * dt * k2)
        k4 = rhs(state + dt * k3)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        amplitude[index + 1] = abs(state[0])
    return times, amplitude


def measure_revival(hermite: int, closure: str) -> tuple[float, float]:
    """Peak ``|g_0|`` in the recurrence window, and the time it occurs."""

    times, amplitude = free_streaming_revival(hermite, closure)
    predicted = 2.0 * np.sqrt(hermite)
    window = (times > 0.6 * predicted) & (times < 1.9 * predicted)
    peak = float(amplitude[window].max())
    when = float(times[window][np.argmax(amplitude[window])])
    return peak, when


def resolved_window_error(hermite: int, closure: str) -> float:
    """Max error in ``g_0`` before recurrence, against a converged reference.

    This is the metric that makes the comparison fair. Revival amplitude alone
    rewards any strong damping; a closure that flattens the whole hierarchy
    scores perfectly on it. Hypercollisions act on a BAND of moments (m > 2),
    so they can suppress the revival while also perturbing resolved physics,
    whereas the reflectionless condition touches only m = M. Measuring the
    resolved window against a reference charges for that.
    """

    horizon = 2.0 * np.sqrt(hermite) + 1.0
    _, reference = free_streaming_revival(1024, "truncation", t_max=horizon)
    _, trial = free_streaming_revival(hermite, closure, t_max=horizon)
    count = min(reference.size, trial.size)
    return float(np.abs(trial[:count] - reference[:count]).max())


# --- from scripts/comparison/compare_gx_rhs_terms.py (removed; see plan/log.md) ---
REFERENCE_NU_HYPER_L = 0.0

REFERENCE_NU_HYPER_M = 1.0

REFERENCE_P_HYPER_L = 6.0

REFERENCE_P_HYPER_M = 20.0


def _reference_hypercollision_power(nhermite: int | None) -> float:
    if nhermite is None:
        return REFERENCE_P_HYPER_M
    return float(min(REFERENCE_P_HYPER_M, max(int(nhermite) // 2, 1)))


def _apply_reference_hypercollisions(
    params: LinearParams, *, nhermite: int | None = None
) -> LinearParams:
    return replace(
        params,
        nu_hyper=0.0,
        nu_hyper_l=REFERENCE_NU_HYPER_L,
        nu_hyper_m=REFERENCE_NU_HYPER_M,
        p_hyper_l=REFERENCE_P_HYPER_L,
        p_hyper_m=_reference_hypercollision_power(nhermite),
        hypercollisions_const=0.0,
        hypercollisions_kz=1.0,
    )


def _two_species_params(
    model,
    *,
    kpar_scale: float,
    omega_d_scale: float,
    omega_star_scale: float,
    rho_star: float,
    beta_override: float | None = None,
    fapar_override: float | None = None,
    apar_beta_scale: float | None = None,
    ampere_g0_scale: float | None = None,
    bpar_beta_scale: float | None = None,
    damp_ends_rate: float | None = None,
    damp_ends_widthfrac: float | None = None,
    nhermite: int | None = None,
) -> LinearParams:
    """Build ``LinearParams`` for a two-species kinetic model."""

    mass_ratio = float(model.mass_ratio)
    if mass_ratio <= 0.0:
        raise ValueError("mass_ratio must be > 0")
    Te_over_Ti = float(model.Te_over_Ti)
    if Te_over_Ti <= 0.0:
        raise ValueError("Te_over_Ti must be > 0")
    ion_fprim_raw = getattr(model, "fprim_i", None)
    ele_fprim_raw = getattr(model, "fprim_e", None)
    ion_fprim = float(model.fprim) if ion_fprim_raw is None else float(ion_fprim_raw)
    ele_fprim = float(model.fprim) if ele_fprim_raw is None else float(ele_fprim_raw)

    nu_i = float(getattr(model, "nu_i", 0.0))
    nu_e = float(getattr(model, "nu_e", 0.0))
    beta = float(getattr(model, "beta", 1.0e-5))
    if beta_override is not None:
        beta = float(beta_override)

    ion = Species(
        charge=1.0,
        mass=1.0,
        density=1.0,
        temperature=1.0,
        tprim=float(getattr(model, "tprim_i", model.tprim_e)),
        fprim=ion_fprim,
        nu=nu_i,
    )
    electron = Species(
        charge=-1.0,
        mass=1.0 / mass_ratio,
        density=1.0,
        temperature=Te_over_Ti,
        tprim=float(model.tprim_e),
        fprim=ele_fprim,
        nu=nu_e,
    )
    params = build_linear_params(
        [ion, electron],
        tau_e=0.0,
        kpar_scale=kpar_scale,
        omega_d_scale=omega_d_scale,
        omega_star_scale=omega_star_scale,
        rho_star=rho_star,
        beta=beta,
        fapar=1.0 if beta > 0.0 else 0.0,
        apar_beta_scale=0.5 if apar_beta_scale is None else float(apar_beta_scale),
        ampere_g0_scale=0.5 if ampere_g0_scale is None else float(ampere_g0_scale),
        bpar_beta_scale=0.5 if bpar_beta_scale is None else float(bpar_beta_scale),
    )
    params = _apply_reference_hypercollisions(params, nhermite=nhermite)
    if fapar_override is not None:
        params = replace(params, fapar=float(fapar_override))
    if damp_ends_rate is not None:
        params = replace(params, damp_ends_rate=float(damp_ends_rate))
    if damp_ends_widthfrac is not None:
        params = replace(params, damp_ends_widthfrac=float(damp_ends_widthfrac))
    return params


def _build_gaussian_profile(
    z: np.ndarray,
    *,
    kx: float,
    ky: float,
    s_hat: float,
    init_cfg: InitializationConfig,
) -> np.ndarray:
    if ky == 0.0:
        return np.zeros_like(z)
    theta0 = kx / (s_hat * ky)
    envelope = (
        init_cfg.gaussian_envelope_constant
        + init_cfg.gaussian_envelope_sine * np.sin(z - theta0)
    )
    width = init_cfg.gaussian_width
    if width <= 0.0:
        raise ValueError("gaussian_width must be > 0")
    return envelope * np.exp(-(((z - theta0) / width) ** 2))


def _build_initial_condition(
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    *,
    ky_index: int | Sequence[int] | np.ndarray,
    kx_index: int,
    Nl: int,
    Nm: int,
    init_cfg: InitializationConfig,
) -> jnp.ndarray:
    init_field = init_cfg.init_field.lower()
    field_map = {
        "density": (0, 0),
        "upar": (0, 1),
        "tpar": (0, 2),
        "tperp": (1, 0),
        "qpar": (0, 3),
        "qperp": (1, 1),
    }
    # Moment-normalized initializer amplitudes for init_field="all".
    all_scales = {
        "density": 1.0,
        "upar": 1.0,
        "tpar": 1.0 / np.sqrt(2.0),
        "tperp": 1.0,
        "qpar": 1.0 / np.sqrt(6.0),
        "qperp": 1.0,
    }
    if init_field != "all" and init_field not in field_map:
        raise ValueError(
            "init_field must be one of {'density','upar','tpar','tperp','qpar','qperp','all'}"
        )

    G0 = np.zeros((Nl, Nm, grid.ky.size, grid.kx.size, grid.z.size), dtype=np.complex64)
    amp = float(init_cfg.init_amp)
    ky_idx = np.atleast_1d(np.asarray(ky_index, dtype=int))
    for ky_i in ky_idx:
        if init_cfg.gaussian_init:
            profile = _build_gaussian_profile(
                np.asarray(grid.z),
                kx=float(grid.kx[kx_index]),
                ky=float(grid.ky[ky_i]),
                s_hat=geom.s_hat,
                init_cfg=init_cfg,
            )
            init_vals = amp * profile * (1.0 + 1.0j)
        else:
            init_vals = amp * (1.0 + 1.0j) * np.ones_like(grid.z)
        if grid.ky[ky_i] != 0.0:
            if init_field == "all":
                for field_name, (l_idx, m_idx) in field_map.items():
                    if l_idx < Nl and m_idx < Nm:
                        scale = all_scales.get(field_name, 1.0)
                        G0[l_idx, m_idx, ky_i, kx_index, :] = init_vals * scale
            else:
                l_idx, m_idx = field_map[init_field]
                if l_idx >= Nl or m_idx >= Nm:
                    raise ValueError("init_field moment exceeds (Nl, Nm) resolution")
                G0[l_idx, m_idx, ky_i, kx_index, :] = init_vals
    return jnp.asarray(G0)


# ---- Appendix C of Frei, Ernst & Ricci (2022): published six-moment tables ----
# Closed forms of the Coulomb, original-Sugama and improved-Sugama matrices
# (equations C4--C6, C9, C101--C105) at the fixed truncation (Nl, Nm) = (2, 4),
# the oracle the shipped Landau/Sugama operators are asserted against.

import hashlib  # noqa: E402
import io  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import lru_cache  # noqa: E402

from gkx.operators.collision import CollisionContext  # noqa: E402
from gkx.operators.linear.collisions import (  # noqa: E402
    _FieldPytree,
    apply_multispecies_collision_moment_matrix,
)
from gkx.operators.linear.dissipation import _species_collision_frequency  # noqa: E402

_COLLISION_MATRIX_DATA = "advanced_collision_six_moment.npy"
_COLLISION_MATRIX_METADATA = "advanced_collision_six_moment.json"
# ``(Nl, Nm) = (J+1, P+1)`` of the P=3, J=1 Appendix C truncation (Frei, Ernst
# & Ricci 2022); the transposed (4, 2) would pair coefficients with wrong moments.
DRIFT_KINETIC_MOMENT_LAYOUT: tuple[int, int] = (2, 4)


@lru_cache(maxsize=1)
def _collision_matrix_bundle() -> tuple[np.ndarray, dict[str, Any]]:
    data_root = Path(__file__).with_name("data")
    payload = (data_root / _COLLISION_MATRIX_DATA).read_bytes()
    metadata = json.loads(
        (data_root / _COLLISION_MATRIX_METADATA).read_text(encoding="utf-8")
    )
    digest = hashlib.sha256(payload).hexdigest()
    if digest != metadata.get("sha256"):
        raise ValueError("collision coefficient checksum does not match metadata")
    matrices = np.load(io.BytesIO(payload), allow_pickle=False)
    if list(matrices.shape) != metadata.get("shape"):
        raise ValueError("collision coefficient shape does not match metadata")
    if (metadata.get("Nl"), metadata.get("Nm")) != DRIFT_KINETIC_MOMENT_LAYOUT:
        raise ValueError("collision coefficient moment layout does not match metadata")
    return np.asarray(matrices), metadata


def load_collision_moment_matrix(model: str) -> np.ndarray:
    """Load a provenance-checked drift-kinetic collision moment matrix."""

    matrices, metadata = _collision_matrix_bundle()
    names = list(metadata["models"])
    key = model.strip().lower()
    if key not in names:
        raise ValueError(f"collision model must be one of {names}")
    return np.array(matrices[names.index(key)], copy=True)


def drift_kinetic_sugama_pair_matrices(
    mass_ratio: jnp.ndarray,
    temperature_ratio: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return normalized test/field matrices for one ordered species pair.

    This is Frei, Ernst & Ricci (2022), Appendix C, equations (C4)--(C5),
    with ``mass_ratio = m_a / m_b`` and ``temperature_ratio = T_a / T_b``.
    Multiplication by the directed collision frequency ``nu_ab`` is left to the
    caller. The matrices use the code's Hermite-major, signed-Laguerre ordering.
    """

    sigma = jnp.asarray(mass_ratio)
    tau = jnp.asarray(temperature_ratio, dtype=jnp.result_type(sigma, float))
    if sigma.ndim != 0 or tau.ndim != 0:
        raise ValueError("mass_ratio and temperature_ratio must be scalars")
    if not isinstance(sigma, jax.core.Tracer) and float(sigma) <= 0.0:
        raise ValueError("mass_ratio must be positive")
    if not isinstance(tau, jax.core.Tracer) and float(tau) <= 0.0:
        raise ValueError("temperature_ratio must be positive")
    dtype = jnp.result_type(sigma, tau)
    pi = jnp.asarray(jnp.pi, dtype=dtype)
    root_pi = jnp.sqrt(pi)
    total = sigma + tau
    test = jnp.zeros((8, 8), dtype=dtype)
    field = jnp.zeros((8, 8), dtype=dtype)
    mode_01, mode_10, mode_11, mode_20, mode_30 = 1, 2, 3, 4, 6

    test = test.at[mode_10, mode_10].set(
        -8.0 * (sigma + 1.0) / (3.0 * root_pi) * (tau / total) ** 1.5
    )
    test_10_30 = (
        4.0 / 5.0 * jnp.sqrt(6.0 / pi) * jnp.sqrt(sigma + 1.0) * tau**2 / total**2
    )
    test_10_11 = -8.0 * jnp.sqrt(sigma + 1.0) * tau**2 / (5.0 * root_pi * total**2)
    test = test.at[mode_10, mode_30].set(test_10_30)
    test = test.at[mode_30, mode_10].set(test_10_30)
    test = test.at[mode_10, mode_11].set(test_10_11)
    test = test.at[mode_11, mode_10].set(test_10_11)
    test = test.at[mode_20, mode_20].set(
        -16.0
        * jnp.sqrt(tau)
        * (5.0 * sigma**2 * (tau + 2.0) + 21.0 * sigma * tau + 6.0 * tau**2)
        / (45.0 * root_pi * total**2.5)
    )
    test_20_01 = (
        -16.0
        * jnp.sqrt(2.0 / pi)
        * jnp.sqrt(tau)
        * (-5.0 * sigma**2 * (tau - 1.0) + 3.0 * sigma * tau + 3.0 * tau**2)
        / (45.0 * total**2.5)
    )
    test = test.at[mode_20, mode_01].set(test_20_01)
    test = test.at[mode_01, mode_20].set(test_20_01)
    test = test.at[mode_01, mode_01].set(
        -16.0
        * jnp.sqrt(tau)
        * (5.0 * sigma**2 + 2.0 * (5.0 * sigma + 9.0) * sigma * tau + 3.0 * tau**2)
        / (45.0 * root_pi * total**2.5)
    )
    test = test.at[mode_30, mode_30].set(
        -4.0
        * jnp.sqrt(tau)
        * (70.0 * sigma**2 + 56.0 * sigma * tau + 31.0 * tau**2)
        / (35.0 * root_pi * total**2.5)
    )
    test_30_11 = (
        -4.0
        * jnp.sqrt(2.0 / (3.0 * pi))
        * tau**1.5
        * (28.0 * sigma + tau)
        / (35.0 * total**2.5)
    )
    test = test.at[mode_30, mode_11].set(test_30_11)
    test = test.at[mode_11, mode_30].set(test_30_11)
    test = test.at[mode_11, mode_11].set(
        -8.0
        * jnp.sqrt(tau)
        * (105.0 * sigma**2 + 98.0 * sigma * tau + 47.0 * tau**2)
        / (105.0 * root_pi * total**2.5)
    )

    field = field.at[mode_10, mode_10].set(
        8.0 * sigma * (sigma + 1.0) * tau / (3.0 * root_pi * jnp.sqrt(sigma * total**3))
    )
    field = field.at[mode_10, mode_30].set(
        -4.0
        * jnp.sqrt(6.0 / pi)
        * jnp.sqrt(sigma**3 * (sigma + 1.0))
        * tau
        / (5.0 * total**2)
    )
    field = field.at[mode_10, mode_11].set(
        8.0 * jnp.sqrt(sigma**3 * (sigma + 1.0)) * tau / (5.0 * root_pi * total**2)
    )
    field_20_01 = (
        -16.0
        * jnp.sqrt(2.0 / pi)
        * sigma
        * (sigma + 1.0)
        * tau**1.5
        / (9.0 * total**2.5)
    )
    field = field.at[mode_20, mode_20].set(
        16.0 * sigma * (sigma + 1.0) * tau**1.5 / (9.0 * root_pi * total**2.5)
    )
    field = field.at[mode_20, mode_01].set(field_20_01)
    field = field.at[mode_01, mode_20].set(field_20_01)
    field = field.at[mode_01, mode_01].set(
        32.0 * sigma * (sigma + 1.0) * tau**1.5 / (9.0 * root_pi * total**2.5)
    )
    field = field.at[mode_30, mode_10].set(
        -4.0
        * jnp.sqrt(6.0 / pi)
        * jnp.sqrt(sigma * (sigma + 1.0) * tau**3)
        / (5.0 * total**2)
    )
    field = field.at[mode_30, mode_30].set(
        36.0 * (sigma * tau) ** 1.5 / (25.0 * root_pi * total**2.5)
    )
    field_30_11 = (
        -12.0 * jnp.sqrt(6.0 / pi) * (sigma * tau) ** 1.5 / (25.0 * total**2.5)
    )
    field = field.at[mode_30, mode_11].set(field_30_11)
    field = field.at[mode_11, mode_10].set(
        8.0 * jnp.sqrt(sigma * (sigma + 1.0) * tau**3) / (5.0 * root_pi * total**2)
    )
    field = field.at[mode_11, mode_30].set(field_30_11)
    field = field.at[mode_11, mode_11].set(
        24.0 * (sigma * tau) ** 1.5 / (25.0 * root_pi * total**2.5)
    )

    laguerre_sign = jnp.asarray(
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=dtype
    )
    convention = laguerre_sign[:, None] * laguerre_sign[None, :]
    return convention * test, convention * field


def drift_kinetic_improved_sugama_pair_matrices(
    mass_ratio: jnp.ndarray,
    temperature_ratio: jnp.ndarray,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return the lowest-order improved-Sugama test and field matrices.

    The correction is Frei, Ernst & Ricci (2022), Appendix C, equations
    (101)--(102), added to the original-Sugama ordered-pair matrices. As for
    :func:`drift_kinetic_sugama_pair_matrices`, the directed frequency is not
    included and the result uses the code's signed-Laguerre convention.
    """

    original_test, original_field = drift_kinetic_sugama_pair_matrices(
        mass_ratio, temperature_ratio
    )
    sigma = jnp.asarray(mass_ratio)
    tau = jnp.asarray(temperature_ratio, dtype=original_test.dtype)
    pi = jnp.asarray(jnp.pi, dtype=original_test.dtype)
    root_pi = jnp.sqrt(pi)
    total = sigma + tau
    root_tau = jnp.sqrt(tau)
    ratio_root = jnp.sqrt((sigma + 1.0) * tau / total)
    test = jnp.zeros((8, 8), dtype=original_test.dtype)
    field = jnp.zeros((8, 8), dtype=original_test.dtype)
    mode_10, mode_11, mode_30 = 2, 3, 6

    test = test.at[mode_30, mode_10].set(
        4.0
        * tau**1.5
        * jnp.sqrt(6.0 / pi)
        * (tau * (-ratio_root + sigma + 1.0) - sigma * ratio_root)
        / (5.0 * total**2.5)
    )
    test = test.at[mode_11, mode_10].set(
        8.0
        * tau**1.5
        * (sigma * ratio_root + tau * (ratio_root - sigma - 1.0))
        / (5.0 * root_pi * total**2.5)
    )
    mixed_polynomial = (
        10.0 * sigma**2 * (tau - 1.0)
        + 3.0 * jnp.sqrt((sigma + 1.0) * tau**5 / total)
        + sigma * tau * (3.0 * ratio_root + tau - 4.0)
        - 3.0 * tau**2
    )
    test = test.at[mode_10, mode_30].set(
        -4.0
        * root_tau
        * jnp.sqrt(2.0 / (3.0 * pi))
        * mixed_polynomial
        / (5.0 * total**2.5)
    )
    diagonal_polynomial = (
        sigma
        * (tau - 1.0)
        * root_tau
        * (10.0 * sigma**2 - 2.0 * sigma * tau + 3.0 * tau**2)
    )
    test = test.at[mode_30, mode_30].set(
        -12.0 * diagonal_polynomial / (25.0 * root_pi * total**3.5)
    )
    test_11_30 = 4.0 * jnp.sqrt(6.0 / pi) * diagonal_polynomial / (25.0 * total**3.5)
    test = test.at[mode_11, mode_30].set(test_11_30)
    test = test.at[mode_10, mode_11].set(
        8.0 * root_tau * mixed_polynomial / (15.0 * root_pi * total**2.5)
    )
    test = test.at[mode_30, mode_11].set(test_11_30)
    test = test.at[mode_11, mode_11].set(
        -8.0 * diagonal_polynomial / (25.0 * root_pi * total**3.5)
    )

    root_total = jnp.sqrt(total)
    root_sigma_tau = jnp.sqrt(sigma * tau)
    root_sigma_plus_one = jnp.sqrt(sigma + 1.0)
    field = field.at[mode_30, mode_10].set(
        -4.0
        * jnp.sqrt(6.0 / pi)
        * sigma**1.5
        * tau
        * (-jnp.sqrt((sigma + 1.0) * total) + sigma + 1.0)
        / (5.0 * total**2.5)
    )
    field = field.at[mode_11, mode_10].set(
        8.0
        * sigma
        * root_sigma_tau
        * (
            -jnp.sqrt((sigma + 1.0) * tau**3)
            + sigma * (jnp.sqrt(tau * total) - jnp.sqrt((sigma + 1.0) * tau))
            + jnp.sqrt(tau * total)
        )
        / (5.0 * root_pi * total**3)
    )
    field = field.at[mode_10, mode_30].set(
        4.0
        * jnp.sqrt(6.0 / pi)
        * jnp.sqrt(sigma)
        * tau
        * (
            jnp.sqrt((sigma + 1.0) * tau**3)
            - tau * root_total
            + sigma
            * (
                -3.0 * tau * root_total
                + jnp.sqrt((sigma + 1.0) * tau)
                + 2.0 * root_total
            )
        )
        / (5.0 * total**3)
    )
    field_diagonal = sigma * (5.0 * tau - root_tau - 2.0) - (root_tau - 3.0) * tau
    field = field.at[mode_30, mode_30].set(
        36.0 * sigma**1.5 * tau * field_diagonal / (25.0 * root_pi * total**3.5)
    )
    field_11_30 = (
        12.0
        * jnp.sqrt(6.0 / pi)
        * sigma**1.5
        * tau
        * (sigma * (-5.0 * tau + root_tau + 2.0) + (root_tau - 3.0) * tau)
        / (25.0 * total**3.5)
    )
    field = field.at[mode_11, mode_30].set(field_11_30)
    field = field.at[mode_10, mode_11].set(
        -8.0
        * root_sigma_tau
        * (
            sigma
            * (
                -3.0 * jnp.sqrt(tau**3 * total)
                + root_sigma_plus_one * tau
                + 2.0 * jnp.sqrt(tau * total)
            )
            - jnp.sqrt(tau**3 * total)
            + root_sigma_plus_one * tau**2
        )
        / (5.0 * root_pi * total**3)
    )
    field = field.at[mode_30, mode_11].set(field_11_30)
    field = field.at[mode_11, mode_11].set(
        24.0 * sigma**1.5 * tau * field_diagonal / (25.0 * root_pi * total**3.5)
    )

    laguerre_sign = jnp.asarray(
        [1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0],
        dtype=original_test.dtype,
    )
    convention = laguerre_sign[:, None] * laguerre_sign[None, :]
    # Appendix C writes the driven moment as the superscript and the response
    # moment as the subscript, opposite to the row/column application contract.
    return original_test + convention * test.T, original_field + convention * field.T


def _assemble_drift_kinetic_sugama_matrix(
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
    pair_matrices: Callable[
        [jnp.ndarray, jnp.ndarray], tuple[jnp.ndarray, jnp.ndarray]
    ],
    pair_scale: jnp.ndarray | float = 1.0,
) -> jnp.ndarray:
    density_s = jnp.asarray(density)
    mass_s = jnp.asarray(mass, dtype=jnp.result_type(density_s, float))
    temperature_s = jnp.asarray(
        temperature, dtype=jnp.result_type(density_s, mass_s, float)
    )
    if density_s.ndim != 1 or mass_s.shape != density_s.shape:
        raise ValueError("density and mass must be one-dimensional with equal length")
    if temperature_s.shape != density_s.shape:
        raise ValueError("temperature must have the same shape as density")
    for value, name in (
        (density_s, "density"),
        (mass_s, "mass"),
        (temperature_s, "temperature"),
    ):
        if not isinstance(value, jax.core.Tracer) and np.any(np.asarray(value) <= 0.0):
            raise ValueError(f"{name} must be positive")

    ns = int(density_s.size)
    mass_ratio = mass_s[:, None] / mass_s[None, :]
    temperature_ratio = temperature_s[:, None] / temperature_s[None, :]
    pair_function = jax.vmap(pair_matrices)
    test, field = pair_function(mass_ratio.reshape(-1), temperature_ratio.reshape(-1))
    test = test.reshape(ns, ns, 8, 8)
    field = field.reshape(ns, ns, 8, 8)
    frequency = (
        pair_scale
        * density_s[None, :]
        / (jnp.sqrt(mass_s[:, None]) * temperature_s[:, None] ** 1.5)
    )
    matrix = frequency[..., None, None] * field
    diagonal = jnp.arange(ns)
    return matrix.at[diagonal, diagonal].add(
        jnp.sum(frequency[..., None, None] * test, axis=1)
    )


def assemble_drift_kinetic_sugama_matrix(
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
) -> jnp.ndarray:
    """Assemble the normalized original-Sugama operator for all species.

    The returned axes are ``(target species, source species, target moment,
    source moment)``. Collision frequencies use the dimensionless scaling
    ``nu_ab = n_b / (sqrt(m_a) T_a**(3/2))``; callers remain responsible for
    any common dimensional prefactor.
    """

    return _assemble_drift_kinetic_sugama_matrix(
        density, mass, temperature, drift_kinetic_sugama_pair_matrices
    )


def assemble_drift_kinetic_improved_sugama_matrix(
    density: jnp.ndarray,
    mass: jnp.ndarray,
    temperature: jnp.ndarray,
) -> jnp.ndarray:
    """Assemble the normalized lowest-order improved-Sugama species matrix."""

    return _assemble_drift_kinetic_sugama_matrix(
        density, mass, temperature, drift_kinetic_improved_sugama_pair_matrices
    )


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class DriftKineticMomentCollisionOperator(_FieldPytree):
    r"""Dense drift-kinetic collision matrix acting on gyrocenter moments.

    In the zero-Larmor-radius limit the particle perturbation satisfies
    :math:`f\simeq g`; the Hermite--Laguerre matrix therefore acts on the
    evolved gyrocenter distribution, not on the post-field Hamiltonian
    :math:`H=g+qF_M\phi/T`. See Frei, Ernst & Ricci (2022), equation (73).
    """

    matrix: jnp.ndarray

    @classmethod
    def from_species(
        cls,
        density: jnp.ndarray,
        mass: jnp.ndarray,
        temperature: jnp.ndarray,
    ) -> DriftKineticMomentCollisionOperator:
        """Build the ordered-pair matrix from physical species parameters."""

        return cls(assemble_drift_kinetic_sugama_matrix(density, mass, temperature))

    @classmethod
    def from_improved_species(
        cls,
        density: jnp.ndarray,
        mass: jnp.ndarray,
        temperature: jnp.ndarray,
    ) -> DriftKineticMomentCollisionOperator:
        """Build the lowest-order improved-Sugama matrix for all species."""

        return cls(
            assemble_drift_kinetic_improved_sugama_matrix(density, mass, temperature)
        )

    def apply(self, context: CollisionContext) -> jnp.ndarray:
        """Apply the drift-kinetic matrix to evolved gyrocenter moments."""

        return apply_multispecies_collision_moment_matrix(
            context.distribution, self.matrix
        )


def _drift_kinetic_six_moment_contribution(
    state: jnp.ndarray,
    *,
    nu: jnp.ndarray,
    weight: jnp.ndarray,
    thermal_coefficients: tuple[float, float, float],
    heat_coefficients: tuple[float, float, float],
) -> jnp.ndarray:
    value = jnp.asarray(state)
    if value.ndim not in {5, 6}:
        raise ValueError("collision state must have five or six dimensions")
    expanded = value[None, ...] if value.ndim == 5 else value
    if expanded.shape[1] < 2 or expanded.shape[2] < 4:
        raise ValueError("six-moment collision model requires Nl >= 2 and Nm >= 4")

    ns = int(expanded.shape[0])
    real_dtype = jnp.real(expanded).dtype
    rate = _species_collision_frequency(nu, ns=ns, dtype=real_dtype)
    rate = rate[(slice(None),) + (None,) * (expanded.ndim - 1)]
    inverse_sqrt_pi = 1.0 / jnp.sqrt(jnp.asarray(jnp.pi, dtype=real_dtype))
    thermal = jnp.asarray(thermal_coefficients, dtype=real_dtype) * inverse_sqrt_pi
    heat = jnp.asarray(heat_coefficients, dtype=real_dtype) * inverse_sqrt_pi

    result = jnp.zeros_like(expanded)
    result = result.at[:, 0, 2].set(
        thermal[0] * expanded[:, 0, 2] + thermal[1] * expanded[:, 1, 0]
    )
    result = result.at[:, 1, 0].set(
        thermal[1] * expanded[:, 0, 2] + thermal[2] * expanded[:, 1, 0]
    )
    result = result.at[:, 0, 3].set(
        heat[0] * expanded[:, 0, 3] + heat[1] * expanded[:, 1, 1]
    )
    result = result.at[:, 1, 1].set(
        heat[1] * expanded[:, 0, 3] + heat[2] * expanded[:, 1, 1]
    )
    result = jnp.asarray(weight, dtype=real_dtype) * rate * result
    return result[0] if value.ndim == 5 else result


def drift_kinetic_sugama_six_moment_contribution(
    state: jnp.ndarray,
    *,
    nu: jnp.ndarray,
    weight: jnp.ndarray = jnp.asarray(1.0),
) -> jnp.ndarray:
    """Apply Frei, Ernst & Ricci (2022), equations (C6a)--(C6f)."""

    sqrt_two = 2.0**0.5
    return _drift_kinetic_six_moment_contribution(
        state,
        nu=nu,
        weight=weight,
        thermal_coefficients=(-64 * sqrt_two / 45, 64 / 45, -32 * sqrt_two / 45),
        heat_coefficients=(
            -361.0 * sqrt_two / 175.0,
            208.0 / (175.0 * 3.0**0.5),
            -1187.0 * sqrt_two / 525.0,
        ),
    )


# --- Linear kinetic Alfven wave: Howes et al., ApJ 651, 590 (2006) ---
# Equations (41)-(46) and the matrix form (C15) (read from the page images of
# arXiv:astro-ph/0511812v2, pp. 6 and 20). Their variables, not GKX's:
#   v_th,s = sqrt(2 T_s / m_s), rho_s = v_th,s / |Omega_s|, alpha_s = k_perp^2 rho_s^2 / 2,
#   xi_s = omega / (|k_par| v_th,s), wbar = omega / (|k_par| v_A), beta_i = 8 pi n_i T_i / B^2,
#   hydrogen plasma, n_i = n_e, q_i = -q_e, time dependence exp(-i omega t).
# The relation depends on |k_par| only; the conversion to a GKX deck is in
# tests/validation/physics_gates/test_kinetic_alfven_wave.py.
def _kaw_coefficients(
    wbar: complex,
    kperp_rho_i: float,
    beta_i: float,
    ti_over_te: float,
    mass_ratio: float,
) -> tuple[complex, complex, complex, complex, complex, float]:
    """The coefficients A, B, C, D, E of Howes et al. (42)-(46) and alpha_i."""

    alpha_i = 0.5 * kperp_rho_i**2
    alpha_e = (
        alpha_i * mass_ratio / ti_over_te
    )  # rho_e^2 / rho_i^2 = (m_e T_e)/(m_i T_i)
    xi_i = wbar / math.sqrt(beta_i)
    xi_e = xi_i * math.sqrt(ti_over_te * mass_ratio)  # v_th,i / v_th,e
    g0i, g0e = ive(0, alpha_i), ive(0, alpha_e)
    g1i, g1e = g0i - ive(1, alpha_i), g0e - ive(1, alpha_e)
    zi = xi_i * plasma_dispersion(xi_i)
    ze = xi_e * plasma_dispersion(xi_e)
    a = 1 + g0i * zi + ti_over_te * (1 + g0e * ze)
    b = 1 - g0i + ti_over_te * (1 - g0e)
    c = g1i * zi - g1e * ze
    d = 2 * g1i * zi + 2 / ti_over_te * g1e * ze
    e = g1i - g1e
    return a, b, c, d, e, alpha_i


def kaw_matrix(
    wbar: complex,
    kperp_rho_i: float,
    beta_i: float,
    ti_over_te: float = 1.0,
    mass_ratio: float = 5.447e-4,
    *,
    apar: bool = True,
    bpar: bool = True,
) -> np.ndarray:
    """Matrix (C15) of Howes et al. restricted to the fields that are kept.

    Rows and columns are (phi, A_par, delta B_par); ``apar=False`` or
    ``bpar=False`` removes that row and column, so with both off the matrix is
    the 1x1 electrostatic quasineutrality ``A``.
    """

    a, b, c, d, e, alpha_i = _kaw_coefficients(
        wbar, kperp_rho_i, beta_i, ti_over_te, mass_ratio
    )
    full = np.array(
        [
            [a, a - b, c],
            [a - b, a - b - (alpha_i / wbar**2 if apar else 0.0), c + e],
            [c, c + e, d - 2 / beta_i],
        ],
        dtype=complex,
    )
    keep = [0] + [1] * apar + [2] * bpar
    return full[np.ix_(keep, keep)]


def kaw_determinant(wbar: complex, *args: Any, **kwargs: Any) -> complex:
    """Determinant of :func:`kaw_matrix`.

    Its zeros are the dispersion relation. Howes et al. (41) and (C16) are
    ``A`` times this determinant (checked in the tests), so (41) also vanishes
    where ``A = 0``, the electrostatic roots, which are not roots of the
    electromagnetic system (C15).
    """

    return complex(np.linalg.det(kaw_matrix(wbar, *args, **kwargs)))


def kaw_polish(wbar0: complex, *args: Any, **kwargs: Any) -> complex:
    """Secant iteration for a zero of :func:`kaw_determinant` starting at ``wbar0``."""

    x0, x1 = complex(wbar0), complex(wbar0) * (1 + 1e-4) + 1e-6j
    f0, f1 = kaw_determinant(x0, *args, **kwargs), kaw_determinant(x1, *args, **kwargs)
    for _ in range(80):
        if f1 == f0:
            return x1
        x2 = x1 - f1 * (x1 - x0) / (f1 - f0)
        x0, f0 = x1, f1
        x1, f1 = x2, kaw_determinant(x2, *args, **kwargs)
        if abs(x1 - x0) < 1e-12 * max(1.0, abs(x1)):
            return x1
    if abs(x1 - x0) < 1e-9:  # stalled at the rounding floor of the determinant
        return x1
    raise RuntimeError(f"kaw_polish did not converge from {wbar0}: last {x1}")


def kaw_alfven_root(
    kperp_rho_i: float,
    beta_i: float,
    ti_over_te: float = 1.0,
    mass_ratio: float = 5.447e-4,
    *,
    apar: bool = True,
    bpar: bool = True,
    start: float = 1e-2,
    max_step: float = 0.1,
) -> complex:
    """Alfven-branch root ``wbar = omega/(|k_par| v_A)`` with Re > 0, by continuation.

    The relation has several roots (the other Alfven sign, the slow-wave
    roots, electron-scale roots). The branch is the one that equals 1 at
    ``k_perp rho_i -> 0`` (Howes et al. 52); it is followed from ``start`` to
    ``kperp_rho_i`` in steps of 15 % and a step that moves the root by more than
    ``max_step`` (relative) raises, so the iteration cannot jump to another root.
    """

    ks = (
        [kperp_rho_i]
        if kperp_rho_i <= start
        else list(
            np.geomspace(
                start, kperp_rho_i, int(np.ceil(np.log(kperp_rho_i / start) / 0.14)) + 1
            )
        )
    )
    root = complex(1.0, 0.0)
    for k in ks:
        new = kaw_polish(root, k, beta_i, ti_over_te, mass_ratio, apar=apar, bpar=bpar)
        if new.real <= 0 or abs(new - root) > max_step * abs(root):
            raise RuntimeError(
                f"Alfven branch lost at k_perp rho_i={k}: {root} -> {new}"
            )
        root = new
    return root


def gyrokinetic_coulomb_field_part_fourier(nl: int, nm: int, bessel_argument: float):
    r"""Like-species field part of C(b) from the Landau kernel in Fourier space.

    For phi = exp(-i q.x) psi the field bilinear form is
    ``(1/(2 pi^2)) int d^3k conj(rho_i) rho_j / k^4`` with
    ``rho_j(k) = -k^2 g_j(k+q) - 2 k.grad g_j(k+q)`` and ``g_j`` the closed-form
    Fourier transform of ``F_M psi_j`` (the transform of ``|v - v'|`` is
    ``-8 pi/k^4``). Spherical coordinates about k = 0 with the axis along -q;
    the azimuthal rule is exact for the polynomial integrand. No GKX
    collision code is used; at B = 0 it gives the drift-kinetic field matrix.
    """

    from scipy.special import roots_legendre

    B = float(bessel_argument)

    def panels(edges):
        x, w = roots_legendre(16)
        lo, hi = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
        return ((hi - lo) / 2 * x + (hi + lo) / 2).ravel(), ((hi - lo) / 2 * w).ravel()

    r, wr = panels(np.linspace(0.0, B + 16.0, int(np.ceil(2 * (B + 16.0))) + 1))
    cone = min(np.pi, 6.0 / max(B, 1.0))
    edges = np.concatenate(
        [np.arange(0.0, cone, cone / 8), np.arange(cone, np.pi, cone / 4), [np.pi]]
    )
    theta, wtheta = panels(np.unique(edges))
    phi = 2 * np.pi * np.arange(48) / 48
    R, PHI = np.meshgrid(r, phi, indexing="ij")
    matrix = np.zeros((nl * nm, nl * nm), complex)
    for angle, weight in zip(theta, wtheta):
        kx = -R * np.cos(angle)
        ky, kz = R * np.sin(angle) * np.cos(PHI), R * np.sin(angle) * np.sin(PHI)
        cx, perp2 = kx + B, (kx + B) ** 2 + ky**2  # kappa = k + q, z parallel
        gauss = np.exp(-(perp2 + kz**2) / 4)
        rho = []
        for p in range(nm):
            a = 1 / math.sqrt(2.0**p * math.factorial(p))
            par = a * (-1j * kz) ** p
            dpar = a * p * (-1j) * (-1j * kz) ** (p - 1) if p else 0 * kz
            for j in range(nl):
                lag = (-perp2 / 4) ** j / math.factorial(j)
                dlag = (
                    -((-perp2 / 4) ** (j - 1)) / math.factorial(j - 1) / 2 if j else 0
                )
                value = par * lag
                grad = (
                    par * dlag * cx - cx * value / 2,
                    par * dlag * ky - ky * value / 2,
                    dpar * lag - kz * value / 2,
                )
                dot = kx * grad[0] + ky * grad[1] + kz * grad[2]
                rho.append(-(R**2) * value * gauss - 2 * dot * gauss)
        rho = np.stack(rho)
        w = wr[:, None] * (2 * np.pi / 48) * np.sin(angle) * weight / R**2
        matrix += np.einsum("iab,jab,ab->ij", rho.conj(), rho, w)
    return matrix.real / (2 * np.pi**2)


def gyrokinetic_coulomb_pair_field_part_fourier(
    nl: int,
    nm: int,
    bessel_a: float,
    bessel_b: float,
    mass_ratio: float,
    temperature_ratio: float,
    charge_sign: float,
):
    r"""Independent Fourier-space unlike-species field matrix ``C^F_{ab}(B_a, B_b)``.

    Evaluates ``<e^{-i q_a.x} psi_a, C^F_{ab}[F_{Mb} e^{-i q_b.x'} psi_b]>`` from
    the Landau Rosenbluth potentials in Fourier space (``-8 pi / k^4`` and
    ``4 pi / k^2``) with ``s = sqrt(mass_ratio / temperature_ratio)`` and
    ``q_a = B_a e_1``, ``q_b = charge_sign * B_b e_1``. Uses no GKX collision code.
    """

    import jax
    import jax.numpy as jnp
    from scipy.special import roots_legendre

    ba, bb = float(bessel_a), float(bessel_b)
    mu, tau, sig = float(mass_ratio), float(temperature_ratio), float(charge_sign)
    s = math.sqrt(mu / tau)

    def panels(edges):
        x, w = roots_legendre(16)
        lo, hi = np.asarray(edges[:-1])[:, None], np.asarray(edges[1:])[:, None]
        return ((hi - lo) / 2 * x + (hi + lo) / 2).ravel(), ((hi - lo) / 2 * w).ravel()

    kmax = max(ba, bb / s) + 16.0 / min(1.0, s)
    r, wr = panels(np.linspace(0.0, kmax, int(np.ceil(2 * kmax)) + 1))
    cone = min(np.pi, 6.0 / max(ba, bb / s, 1.0))
    edges = np.concatenate(
        [np.arange(0.0, cone, cone / 8), np.arange(cone, np.pi, cone / 4), [np.pi]]
    )
    theta, wtheta = panels(np.unique(edges))
    phi = 2 * np.pi * np.arange(48) / 48
    R, PHI = np.meshgrid(r, phi, indexing="ij")

    def g_species(cx, cy, cz):
        perp2 = cx**2 + cy**2
        gauss = jnp.exp(-(perp2 + cz**2) / 4.0)
        out = []
        for p in range(nm):
            a = 1.0 / math.sqrt(2.0**p * math.factorial(p))
            par = a * (-1j * cz) ** p
            for j in range(nl):
                lag = (-perp2 / 4.0) ** j / math.factorial(j)
                out.append(par * lag * gauss)
        return jnp.stack(out)

    def dir_derivs(kx, ky, kz):
        fn = lambda t: g_species(kx + ba + t * kx, ky + t * ky, kz + t * kz)  # noqa: E731
        g0, g1 = jax.jvp(fn, (0.0,), (1.0,))
        _, g2 = jax.jvp(lambda t: jax.jvp(fn, (t,), (1.0,))[1], (0.0,), (1.0,))
        return g0, g1, g2

    dir_derivs_jit = jax.jit(dir_derivs)
    gb_jit = jax.jit(lambda kx, ky, kz: g_species(s * kx + sig * bb, s * ky, s * kz))

    matrix = np.zeros((nl * nm, nl * nm), complex)
    for angle, weight in zip(theta, wtheta):
        kx = -R * np.cos(angle)
        ky, kz = R * np.sin(angle) * np.cos(PHI), R * np.sin(angle) * np.sin(PHI)
        ga, d1, d2 = (np.asarray(x) for x in dir_derivs_jit(kx, ky, kz))
        gb = np.asarray(gb_jit(kx, ky, kz))
        lhs = (
            (mu * R**2 - 2.0) * ga.conj()
            + 2.0 * (mu - 1.0) * d1.conj()
            - 4.0 * d2.conj() / R**2
        )
        w = wr[:, None] * (2 * np.pi / 48) * np.sin(angle) * weight
        matrix += np.einsum("iab,jab,ab->ij", lhs, gb, w)
    return matrix.real / (2 * np.pi**2)
