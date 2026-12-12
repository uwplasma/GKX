"""Config-driven runners for time integration."""

from __future__ import annotations

from typing import Any, cast

from gkx.config import TimeConfig
from gkx.geometry import FluxTubeGeometryLike
from gkx.core_grid import SpectralGrid, _gyrokinetic_moment_shape
from gkx.solvers.linear.integrators import integrate_linear
from gkx.operators.linear.cache_model import LinearCache
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import (
    BUILTIN_COLLISION_OPERATORS,
    LinearParams,
    LinearTerms,
    params_for_collision_operator,
)
from gkx.solvers.nonlinear.diagnostics import integrate_nonlinear
from gkx.parallel.state import resolve_state_sharding
from gkx.parallel.integrators import integrate_nonlinear_sharded
from gkx.solvers.time_explicit import _reject_unsupported_config_collision_operator
from gkx.terms.config import TermConfig


def _steps_from_time(cfg: TimeConfig) -> int:
    if cfg.dt <= 0.0:
        raise ValueError("TimeConfig.dt must be > 0")
    steps = int(round(cfg.t_max / cfg.dt))
    if steps < 1:
        raise ValueError("TimeConfig.t_max must be >= dt")
    return steps


def _resolve_config_collision_operator(
    time_cfg: TimeConfig, params: LinearParams, G0=None
):
    """Build the moment collision operator selected by ``TimeConfig``.

    Returns ``None`` for the operators the linear RHS applies from the cache
    (Lenard-Bernstein, Landau, Sugama, improved Sugama).
    ``"coulomb_finite_kperp"`` returns the tabulated operator that replaces
    that term.
    """

    import jax.numpy as jnp

    from gkx.operators.linear.collision_tables import collision_operator_from_config

    name = str(time_cfg.collision_operator).strip().lower()
    if name in BUILTIN_COLLISION_OPERATORS:
        return None
    # Single-species LinearParams carries scalar normalizations; the moment
    # operator is assembled from per-species vectors.
    density, mass, temperature = (
        jnp.atleast_1d(jnp.asarray(value))
        for value in (params.density, params.mass, params.temp)
    )
    sizes = {int(value.size) for value in (density, mass, temperature)}
    if len(sizes) != 1:
        raise ValueError(
            "collision_operator requires matching per-species density, mass, and "
            f"temperature; got sizes {sorted(sizes)}"
        )
    operator = collision_operator_from_config(
        name,
        density=density,
        mass=mass,
        temperature=temperature,
        # The moment matrices carry only the dimensionless pair scaling, so the
        # run's collisionality has to be applied on top; without it every
        # advanced operator would silently run at nu = 1.
        nu=params.nu,
        # Select the shipped table matching the run's moment count.
        moments=_moment_count(G0),
    )
    _check_moment_basis_matches_operator(operator, name, G0)
    return operator


def _moment_count(G0) -> int:
    """Return the run's Hermite-Laguerre moment count Nl*Nm."""

    shape = getattr(G0, "shape", None)
    if shape is None or len(shape) not in {5, 6}:
        return 8
    offset = 0 if len(shape) == 5 else 1
    return int(shape[offset]) * int(shape[offset + 1])


def _operator_moment_layout(operator) -> tuple[int, int] | None:
    """Return the ``(Nl, Nm) = (J+1, P+1)`` basis a finite-wavelength table acts on."""

    from gkx.operators.linear.collision_tables import (
        finite_wavelength_coulomb_metadata,
    )

    table = getattr(operator, "test_table", None)
    if table is None:
        return None
    meta = finite_wavelength_coulomb_metadata(int(table.shape[-1]))
    return meta["maximum_laguerre_order"] + 1, meta["maximum_hermite_order"] + 1


def _check_moment_basis_matches_operator(operator, name: str, G0) -> None:
    """Reject a moment basis the tabulated collision matrix cannot act on.

    The finite-wavelength Coulomb tables ship at fixed orders, so each applies
    to one ``(Nl, Nm)``. The tables are Hermite-major: a transposed basis with
    the right moment count runs silently on the wrong moments.
    """

    if operator is None or G0 is None:
        return
    shape = getattr(G0, "shape", None)
    if shape is None or len(shape) not in {5, 6}:
        return
    offset = 0 if len(shape) == 5 else 1
    nl, nm = int(shape[offset]), int(shape[offset + 1])
    layout = _operator_moment_layout(operator)
    if layout is None or (nl, nm) == layout:
        return
    expected_nl, expected_nm = layout
    raise ValueError(
        f"collision_operator={name!r} is tabulated on the "
        f"{expected_nl * expected_nm}-moment basis (Nl, Nm) = "
        f"({expected_nl}, {expected_nm}), but the run uses (Nl, Nm) = ({nl}, {nm}). "
        f"Set Nl={expected_nl}, Nm={expected_nm}, "
        'or select collision_operator = "lenard_bernstein".'
    )


def _validate_nonlinear_config_state_sharding(spec: str | None) -> None:
    """Keep config-level nonlinear sharding on release-gated state axes."""

    if spec is None:
        return
    key = str(spec).strip().lower()
    if key in {"", "none", "off", "false", "0"}:
        return
    if key not in {"auto", "ky", "kx"}:
        raise ValueError(
            "nonlinear TimeConfig.state_sharding currently supports only 'auto', 'ky', 'kx', or 'none'. "
            "Sharding along the z FFT axis is an exploratory domain-decomposition lane and is not a "
            "release-gated runtime path."
        )


def integrate_linear_from_config(
    G0,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    time_cfg: TimeConfig,
    *,
    cache: LinearCache | None = None,
    terms: LinearTerms | None = None,
    show_progress: bool | None = None,
    parallel: Any | None = None,
    return_solve_stats: bool = False,
) -> tuple:
    """Integrate the linear system using TimeConfig settings.

    ``return_solve_stats=True`` appends :func:`integrate_linear`'s implicit
    solve summary (``None`` for methods without an implicit solve).
    """

    steps = _steps_from_time(time_cfg)
    params = params_for_collision_operator(params, time_cfg.collision_operator)
    show_progress_use = bool(
        time_cfg.progress_bar if show_progress is None else show_progress
    )
    return integrate_linear(
        G0,
        grid,
        geom,
        params,
        dt=time_cfg.dt,
        steps=steps,
        method=time_cfg.method,
        cache=cache,
        implicit_restart=time_cfg.implicit_restart,
        implicit_preconditioner=time_cfg.implicit_preconditioner,
        checkpoint=time_cfg.checkpoint,
        sample_stride=time_cfg.sample_stride,
        terms=terms,
        show_progress=show_progress_use,
        parallel=parallel,
        collision_operator=_resolve_config_collision_operator(time_cfg, params, G0),
        return_solve_stats=return_solve_stats,
    )


def integrate_nonlinear_from_config(
    G0,
    grid: SpectralGrid,
    geom: FluxTubeGeometryLike,
    params: LinearParams,
    time_cfg: TimeConfig,
    *,
    cache: LinearCache | None = None,
    terms: TermConfig | None = None,
    show_progress: bool | None = None,
    return_solve_stats: bool = False,
) -> tuple:
    """Integrate the nonlinear system using TimeConfig settings.

    For a collision split, use the nonlinear diagnostic integrator.

    ``return_solve_stats=True`` appends the IMEX implicit solve summary
    (``None`` for explicit and sharded runs, which have no implicit solve).
    """

    if time_cfg.collision_split:
        raise ValueError(
            "collision_split = true requires nonlinear diagnostic integration. "
            "Enable [time] diagnostics in the run deck or use "
            "integrate_nonlinear_explicit_diagnostics."
        )
    steps = _steps_from_time(time_cfg)
    params = params_for_collision_operator(params, time_cfg.collision_operator)
    show_progress_use = bool(
        time_cfg.progress_bar if show_progress is None else show_progress
    )
    _validate_nonlinear_config_state_sharding(time_cfg.state_sharding)
    state_sharding = resolve_state_sharding(G0, time_cfg.state_sharding)
    if state_sharding is not None:
        _reject_unsupported_config_collision_operator(time_cfg, "sharded nonlinear")
        if cache is None:
            nl, nm = _gyrokinetic_moment_shape(G0)
            cache = build_linear_cache(grid, geom, params, nl, nm)
        sharded = cast(
            tuple,
            integrate_nonlinear_sharded(
                G0,
                cache,
                params,
                dt=time_cfg.dt,
                steps=steps,
                method=time_cfg.method,
                terms=terms,
                state_sharding=state_sharding,
                compressed_real_fft=time_cfg.compressed_real_fft,
                laguerre_mode=time_cfg.laguerre_nonlinear_mode,
                return_fields=True,
            ),
        )
        return (*sharded, None) if return_solve_stats else sharded
    return cast(
        tuple,
        integrate_nonlinear(
            G0,
            grid,
            geom,
            params,
            dt=time_cfg.dt,
            steps=steps,
            method=time_cfg.method,
            cache=cache,
            terms=terms,
            checkpoint=time_cfg.checkpoint,
            compressed_real_fft=time_cfg.compressed_real_fft,
            laguerre_mode=time_cfg.laguerre_nonlinear_mode,
            show_progress=show_progress_use,
            return_fields=True,
            collision_operator=_resolve_config_collision_operator(time_cfg, params, G0),
            return_solve_stats=return_solve_stats,
            implicit_restart=time_cfg.implicit_restart,
            implicit_preconditioner=time_cfg.implicit_preconditioner,
        ),
    )
