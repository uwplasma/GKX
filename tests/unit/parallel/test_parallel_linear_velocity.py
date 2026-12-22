"""Unit contracts: species-parallel linear route and the species x Hermite mesh."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gkx.solvers.linear.parallel_common as linear_parallel_common
from gkx.operators.linear.params import LinearParams, LinearTerms


def _electrostatic_slice_terms() -> LinearTerms:
    return LinearTerms(
        streaming=1.0,
        mirror=1.0,
        curvature=1.0,
        gradb=1.0,
        diamagnetic=1.0,
        collisions=0.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )


def test_resolve_parallel_devices_validates_explicit_and_requested_counts(
    monkeypatch,
) -> None:
    devices = [object(), object()]

    assert linear_parallel_common._resolve_parallel_devices(devices=devices) == devices
    assert (
        linear_parallel_common._resolve_parallel_devices(devices=devices, num_devices=2)
        == devices
    )
    with pytest.raises(ValueError, match="num_devices"):
        linear_parallel_common._resolve_parallel_devices(devices=devices, num_devices=1)
    with pytest.raises(ValueError, match="num_devices"):
        linear_parallel_common._resolve_parallel_devices(num_devices=0)
    monkeypatch.setattr(linear_parallel_common.jax, "devices", lambda: [object()])
    with pytest.raises(ValueError, match="only"):
        linear_parallel_common._resolve_parallel_devices(num_devices=2)
    with pytest.raises(ValueError, match="at least one"):
        linear_parallel_common._resolve_parallel_devices(devices=[])


# Ion, electron and a slow third species; fixtures pick species by index.
_SPECIES = dict(
    charge_sign=(1.0, -1.0, 1.0), density=(1.0, 1.0, 1.0),
    mass=(1.0, 1.0 / 1836.0, 4.0), temp=(1.0, 1.0, 1.0), vth=(1.0, 42.0, 0.5),
    rho=(1.0, 0.023, 2.0), fprim=(2.2, 2.2, 2.2), tprim=(6.9, 0.0, 3.0),
    tprim_e=(0.0, 6.9, 0.0), tz=(1.0, -1.0, 1.0),
)  # fmt: skip


def _species_params(order):
    return {key: jnp.asarray([v[i] for i in order]) for key, v in _SPECIES.items()}


def _complex_dtype():
    return jnp.complex128 if jax.config.x64_enabled else jnp.complex64


def _small_kinetic_electron_problem(*, linked: bool = False, order=(0, 1)):
    from gkx.config import CycloneBaseCase, GridConfig
    from gkx.geometry import SAlphaGeometry
    from gkx.core_grid import build_spectral_grid
    from gkx.operators.linear.cache_builder import build_linear_cache
    from gkx.operators.linear.params import LinearParams

    grid_config = (
        GridConfig(
            Nx=8,
            Ny=8,
            Nz=8,
            Lx=62.8,
            Ly=2.0 * np.pi,
            boundary="linked",
            y0=1.0,
        )
        if linked
        else GridConfig(Nx=1, Ny=4, Nz=8, Lx=6.0, Ly=6.0, boundary="periodic")
    )
    cfg = CycloneBaseCase(grid=grid_config)
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(**_species_params(order), tau_e=0.0, beta=0.0, fapar=0.0)
    cache = build_linear_cache(grid, geom, params, Nl=2, Nm=6)
    z = jnp.linspace(0.0, 2.0 * jnp.pi, grid.z.size, endpoint=False)
    shape = (len(order), 2, 6, grid.ky.size, grid.kx.size, grid.z.size)
    state = jnp.zeros(shape, dtype=_complex_dtype())
    ky = min(1, grid.ky.size - 1)
    for k, sp in enumerate(order):
        amplitude = (0.2, 0.07j, 0.05)[sp]
        state = state.at[k, 0, 0, ky, 0, :].set(amplitude * jnp.exp(1j * (sp + 1) * z))
    return state, cache, params, grid, geom


def test_species_pmap_trajectory_matches_serial_production_route() -> None:
    from gkx.operators.linear.rhs import linear_rhs_cached

    def assert_species_close(observed, expected, *, rtol=5e-5, atol=5e-6):
        for species_index in range(int(expected.shape[0])):
            np.testing.assert_allclose(
                np.asarray(observed[species_index]),
                np.asarray(expected[species_index]),
                rtol=rtol,
                atol=atol,
            )

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires two logical CPU devices or two accelerators")
    state, cache, params, grid, geom = _small_kinetic_electron_problem()
    terms = _electrostatic_slice_terms()

    parallel = SimpleNamespace(
        strategy="velocity", backend="auto", axis="species", num_devices=2
    )
    from gkx.solvers.linear.integrators import integrate_linear

    serial_state, serial_phi = integrate_linear(
        state,
        grid,
        geom,
        params,
        dt=1e-4,
        steps=9,
        method="rk2",
        cache=cache,
        terms=terms,
    )
    parallel_state, parallel_phi = integrate_linear(
        state,
        grid,
        geom,
        params,
        dt=1e-4,
        steps=9,
        method="rk2",
        cache=cache,
        terms=terms,
        parallel=parallel,
    )
    assert_species_close(parallel_state, serial_state)
    np.testing.assert_allclose(
        np.asarray(parallel_phi), np.asarray(serial_phi), rtol=5e-5, atol=5e-6
    )

    serial_rk2, serial_rk2_phi = integrate_linear(
        state,
        grid,
        geom,
        params,
        dt=1e-5,
        steps=6,
        method="rk2",
        cache=cache,
        terms=terms,
        sample_stride=3,
    )
    parallel_rk2, parallel_rk2_phi = integrate_linear(
        state,
        grid,
        geom,
        params,
        dt=1e-5,
        steps=6,
        method="rk2",
        cache=cache,
        terms=terms,
        sample_stride=3,
        parallel=parallel,
    )
    assert parallel_rk2_phi.shape[0] == 2
    assert_species_close(parallel_rk2, serial_rk2)
    np.testing.assert_allclose(
        np.asarray(parallel_rk2_phi), np.asarray(serial_rk2_phi), rtol=5e-5, atol=5e-6
    )
    collision_params = replace(params, nu=jnp.asarray([0.1, 0.2]))
    collision_terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=1.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )
    collision_serial_rhs, collision_serial_phi = linear_rhs_cached(
        state,
        cache,
        collision_params,
        terms=collision_terms,
        use_jit=False,
        use_custom_vjp=False,
        force_electrostatic_fields=True,
    )
    assert float(jnp.linalg.norm(collision_serial_rhs)) > 0.0
    assert float(jnp.linalg.norm(collision_serial_phi)) > 0.0
    collision_serial_state, _ = integrate_linear(
        state,
        grid,
        geom,
        collision_params,
        dt=1e-5,
        steps=3,
        method="rk2",
        cache=cache,
        terms=collision_terms,
    )
    collision_parallel_state, _ = integrate_linear(
        state,
        grid,
        geom,
        collision_params,
        dt=1e-5,
        steps=3,
        method="rk2",
        cache=cache,
        terms=collision_terms,
        parallel=parallel,
    )
    assert_species_close(collision_parallel_state, collision_serial_state)
    hyper_state = state.at[:, 1, 5, :, :, :].set(1.0e-3 + 2.0e-3j)
    hyper_params = replace(params, nu_hyper_l=0.03, nu_hyper_m=0.05)
    hyper_terms = replace(collision_terms, collisions=0.0, hypercollisions=1.0)
    hyper_rhs, _ = linear_rhs_cached(
        hyper_state,
        cache,
        hyper_params,
        terms=hyper_terms,
        use_jit=False,
        use_custom_vjp=False,
        force_electrostatic_fields=True,
    )
    assert float(jnp.linalg.norm(hyper_rhs)) > 0.0
    hyper_serial_state, _ = integrate_linear(
        hyper_state,
        grid,
        geom,
        hyper_params,
        dt=1e-5,
        steps=3,
        method="rk2",
        cache=cache,
        terms=hyper_terms,
    )
    hyper_parallel_state, _ = integrate_linear(
        hyper_state,
        grid,
        geom,
        hyper_params,
        dt=1e-5,
        steps=3,
        method="rk2",
        cache=cache,
        terms=hyper_terms,
        parallel=parallel,
    )
    assert_species_close(hyper_parallel_state, hyper_serial_state)
    with pytest.raises(NotImplementedError, match="species-parallel IMEX"):
        integrate_linear(
            state,
            grid,
            geom,
            params,
            dt=1e-5,
            steps=1,
            method="imex",
            cache=cache,
            terms=terms,
            parallel=parallel,
        )


@pytest.mark.parametrize("jit", [False, True])
def test_species_pmap_electromagnetic_trajectory_matches_serial(jit: bool) -> None:
    from gkx.solvers.linear.integrators import integrate_linear
    from gkx.operators.linear.params import linear_terms_to_term_config
    from gkx.terms.assembly import compute_fields_cached

    if len(jax.devices()) < 2:
        pytest.skip("requires two logical CPU devices or two accelerators")
    state, cache, params, grid, geom = _small_kinetic_electron_problem()
    state = state.astype(jnp.complex128 if jax.config.x64_enabled else jnp.complex64)
    rtol, atol = (1e-10, 1e-12) if jax.config.x64_enabled else (8e-5, 1e-7)
    ky = min(1, grid.ky.size - 1)
    state = state.at[:, 0, 1, ky, 0, :].set(0.03 + 0.02j)
    params = replace(params, beta=0.01, fapar=1.0)
    terms = replace(_electrostatic_slice_terms(), apar=1.0, bpar=1.0)
    fields = compute_fields_cached(
        state,
        cache,
        params,
        terms=linear_terms_to_term_config(terms),
        use_custom_vjp=False,
    )
    assert float(jnp.linalg.norm(fields.apar)) > 0.0
    assert float(jnp.linalg.norm(fields.bpar)) > 0.0

    integration = dict(
        dt=1e-6,
        steps=3,
        method="rk2",
        cache=cache,
        terms=terms,
    )
    serial_state, serial_phi = integrate_linear(
        state, grid, geom, params, **integration
    )
    parallel_state, parallel_phi = integrate_linear(
        state,
        grid,
        geom,
        params,
        parallel=SimpleNamespace(
            strategy="velocity", backend="auto", axis="species", num_devices=2
        ),
        **integration,
    )
    np.testing.assert_allclose(parallel_state, serial_state, rtol=8e-5, atol=8e-6)
    np.testing.assert_allclose(parallel_phi, serial_phi, rtol=8e-5, atol=8e-6)

    # Linear EM evolution implies d/ds J(s G0)|s=1 = 2 J(G0).
    derivatives = []
    for parallel in (
        None,
        SimpleNamespace(
            strategy="velocity", backend="auto", axis="species", num_devices=2
        ),
    ):

        def objective(scale):
            final, phi = integrate_linear(
                scale * state, grid, geom, params, parallel=parallel, **integration
            )
            return jnp.real(jnp.vdot(final, final) + jnp.vdot(phi, phi))

        differentiate = jax.value_and_grad(objective)
        value, derivative = (jax.jit(differentiate) if jit else differentiate)(1.0)
        assert float(value) > 1e-5
        np.testing.assert_allclose(derivative, 2 * value, rtol=rtol, atol=atol)
        derivatives.append(derivative)
    np.testing.assert_allclose(*derivatives, rtol=rtol, atol=atol)


def test_species_pmap_collision_preserves_long_wavelength_moments() -> None:
    from gkx.solvers.linear.integrators import integrate_linear
    from gkx.operators.linear.dissipation import _laguerre_temperature_coupling

    if len(jax.devices()) < 2:
        pytest.skip("requires two logical CPU devices or two accelerators")
    template, cache, params, grid, geom = _small_kinetic_electron_problem()
    rng = np.random.default_rng(20260712)
    state = jnp.zeros_like(template)
    kperp_zero_shape = state[:, :, :, 0, 0, :].shape
    values = rng.standard_normal(kperp_zero_shape) + 1j * rng.standard_normal(
        kperp_zero_shape
    )
    state = state.at[:, :, :, 0, 0, :].set(
        jnp.asarray(1.0e-3 * values, dtype=state.dtype)
    )
    params = replace(params, nu=jnp.asarray([0.1, 0.2]))
    terms = LinearTerms(
        streaming=0.0,
        mirror=0.0,
        curvature=0.0,
        gradb=0.0,
        diamagnetic=0.0,
        collisions=1.0,
        hypercollisions=0.0,
        hyperdiffusion=0.0,
        end_damping=0.0,
        apar=0.0,
        bpar=0.0,
    )

    def invariant_moments(value):
        density = jnp.sum(cache.Jl * value[:, :, 0, ...], axis=1)[:, 0, 0, :]
        momentum = jnp.sum(cache.Jl * value[:, :, 1, ...], axis=1)[:, 0, 0, :]
        _coefficients, temperature = _laguerre_temperature_coupling(
            value[:, :, 0, ...],
            value[:, :, 2, ...],
            cache.Jl,
        )
        return density, momentum, temperature[:, 0, 0, :]

    integration = dict(
        dt=1e-4,
        steps=5,
        method="rk2",
        cache=cache,
        terms=terms,
    )
    serial_state, _ = integrate_linear(state, grid, geom, params, **integration)
    parallel_state, _ = integrate_linear(
        state,
        grid,
        geom,
        params,
        parallel=SimpleNamespace(
            strategy="velocity", backend="auto", axis="species", num_devices=2
        ),
        **integration,
    )
    assert float(jnp.linalg.norm(serial_state - state)) > 0.0
    for expected, serial, parallel in zip(
        invariant_moments(state),
        invariant_moments(serial_state),
        invariant_moments(parallel_state),
        strict=True,
    ):
        np.testing.assert_allclose(
            np.asarray(serial), np.asarray(expected), rtol=2e-5, atol=2e-9
        )
        np.testing.assert_allclose(
            np.asarray(parallel), np.asarray(expected), rtol=2e-5, atol=2e-9
        )


def test_species_pmap_parameter_gradient_matches_centered_difference() -> None:
    from gkx.solvers.linear.integrators import integrate_linear

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("requires two logical CPU devices or two accelerators")
    state, cache, params, grid, geom = _small_kinetic_electron_problem()
    terms = _electrostatic_slice_terms()
    parallel = SimpleNamespace(
        strategy="velocity", backend="auto", axis="species", num_devices=2
    )
    prepared_state, prepared_cache, prepared_params = (
        linear_parallel_common.prepare_electrostatic_species_inputs(
            state,
            cache,
            params,
            devices=devices[:2],
            replicate_cache=False,
        )
    )

    def objective(ion_temperature_gradient):
        dynamic_params = replace(
            prepared_params,
            tprim=jnp.stack(
                (ion_temperature_gradient, jnp.zeros_like(ion_temperature_gradient))
            ),
        )
        final_state, _fields = integrate_linear(
            prepared_state,
            grid,
            geom,
            dynamic_params,
            dt=5.0e-4,
            steps=2,
            method="rk2",
            cache=prepared_cache,
            terms=terms,
            parallel=parallel,
        )
        mode = final_state[0, 0, 0, 1, 0, :]
        probe = jnp.exp(1j * jnp.linspace(0.0, 1.0, mode.size, dtype=mode.real.dtype))
        return jnp.real(jnp.vdot(probe, mode))

    point = jnp.asarray(6.9, dtype=jnp.float32)
    tangent = jax.grad(objective)(point)
    eps = jnp.asarray(5.0e-2, dtype=point.dtype)
    finite_difference = (objective(point + eps) - objective(point - eps)) / (2.0 * eps)

    assert float(jnp.abs(tangent)) > 1.0e-12
    np.testing.assert_allclose(
        np.asarray(tangent), np.asarray(finite_difference), rtol=1.0e-2, atol=1.0e-8
    )


def _species_hermite_problem(
    ns: int = 2,
    nl: int = 2,
    nm: int = 8,
    n: int = 4,
    *,
    beta=0.0,
    ky_layout="half",
    order=None,
):
    """Build a small species-Hermite nonlinear problem."""

    import numpy as np

    from gkx.config import CycloneBaseCase, GridConfig
    from gkx.core_grid import build_spectral_grid
    from gkx.operators.moments import fieldline_quadrature_weights
    from gkx.geometry import SAlphaGeometry
    from gkx.operators.linear.cache_builder import build_linear_cache

    cfg = CycloneBaseCase(
        grid=GridConfig(
            Nx=n, Ny=n, Nz=n, Lx=6.0, Ly=6.0, boundary="periodic", ky_layout=ky_layout
        )
    )
    grid = build_spectral_grid(cfg.grid)
    geom = SAlphaGeometry.from_config(cfg.geometry)
    params = LinearParams(
        beta=beta,
        fapar=float(beta != 0.0),
        tau_e=0.0,
        **_species_params(tuple(range(ns)) if order is None else order),
    )
    ns = len(params.vth)
    cache = build_linear_cache(grid, geom, params, Nl=nl, Nm=nm)
    rng = np.random.default_rng(0)
    shape = (ns, nl, nm, grid.ky.size, grid.kx.size, grid.z.size)
    state = 1e-3 * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    vol_fac, flux_fac = fieldline_quadrature_weights(geom, grid)
    return (
        jnp.asarray(state, dtype=_complex_dtype()),
        cache,
        params,
        grid,
        vol_fac,
        flux_fac,
    )


def test_species_hermite_plan_factors_species_first_with_exact_hermite_division():
    """Species are factored first and the Hermite remainder must divide exactly."""

    from gkx.parallel.velocity_plan import (
        build_species_hermite_mesh_plan,
        species_hermite_device_counts,
    )

    shape = (2, 4, 16, 8, 8, 8)
    assert build_species_hermite_mesh_plan(shape, num_devices=2).chunks["s"] == 2
    assert build_species_hermite_mesh_plan(shape, num_devices=2).chunks["m"] == 1
    four = build_species_hermite_mesh_plan(shape, num_devices=4)
    assert (four.chunks["s"], four.chunks["m"]) == (2, 2)
    assert four.hermite_ghost_depth == 2 and four.needs_hermite_exchange
    # Two devices and two species is the halo-free production configuration.
    assert (
        build_species_hermite_mesh_plan(shape, num_devices=2).hermite_ghost_depth == 0
    )
    with pytest.raises(ValueError, match="not exactly divisible"):
        build_species_hermite_mesh_plan(shape, num_devices=3)
    assert species_hermite_device_counts(2, 16) == (1, 2, 4, 8, 16)


def test_species_hermite_halo_is_one_exchange_per_direction():
    """A width-2 halo must not become one exchange per Hermite coupling."""

    import re

    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec

    from gkx.parallel.velocity_hermite import hermite_halo_extend

    devices = jax.devices()
    if len(devices) < 2:
        pytest.skip("needs two devices")
    mesh = Mesh(np.asarray(devices[:2]).reshape(1, 2), ("s", "m"))
    spec = PartitionSpec("s", None, "m", None, None, None)
    state = jnp.arange(1 * 2 * 8 * 2 * 2 * 2, dtype=jnp.float32).reshape(
        (1, 2, 8, 2, 2, 2)
    )
    mapped = jax.shard_map(
        lambda local: hermite_halo_extend(
            local, chunks=2, ghost_depth=2, axis_name="m"
        ),
        mesh=mesh,
        in_specs=spec,
        out_specs=spec,
        axis_names={"s", "m"},
    )
    text = (
        jax.jit(mapped)
        .lower(jax.device_put(state, NamedSharding(mesh, spec)))
        .compile()
        .as_text()
    )
    # Count instructions by opcode: the GPU lowers each exchange to an async
    # collective-permute-start/-done pair whose names and operands repeat the word.
    assert len(re.findall(r"\scollective-permute(?:-start)?\(", text)) == 2
    assert "all-to-all" not in text

    widened = np.asarray(jax.jit(mapped)(state))
    reference = np.asarray(state)
    # Shard 0 keeps a zero lower boundary and receives shard 1's first rows.
    assert np.array_equal(widened[:, :, :2], np.zeros_like(widened[:, :, :2]))
    assert np.array_equal(widened[:, :, 2:6], reference[:, :, :4])
    assert np.array_equal(widened[:, :, 6:8], reference[:, :, 4:6])


def test_species_hermite_keeps_the_bracket_in_its_own_kernel():
    """The nonlinear bracket must not be fused into the linear operator's add.

    Left alone, XLA folds every shifted copy of the slab that streaming, mirror,
    curvature and the diamagnetic drive contribute into the elementwise ``add``
    that joins them to the bracket, and emits one 29-operand ``kLoop`` fusion
    that re-reads the shard once per term. The cost model tips over on shard
    *shape*: on 2 x RTX A4000 (jax 0.11.1, grid ``(2, 8, 16, 64, 64, 32)``) that
    fusion costs 11.0 ms of a 98.4 ms step at two species and 37.4 ms of a
    75.8 ms step on the one-species shard a two-device mesh hands it. Measured
    two-device scaling was 1.30x with the fusion and 2.14x without, so this
    barrier is the whole difference between missing and passing the 1.90x gate.

    Pinned as structure rather than as a timing, because a timing assertion on
    shared hardware is a flake and this is the decision that has to survive.
    """

    import jax
    from jax.extend.core import Jaxpr

    from gkx.parallel.velocity_plan import build_species_hermite_mesh_plan
    from gkx.terms.config import TermConfig
    import gkx.parallel.integrators as integrators

    state, cache, params, _grid, _vol, _flux = _species_hermite_problem()
    terms = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)
    plan = build_species_hermite_mesh_plan(tuple(state.shape), num_devices=1)
    mesh, resolved, spec = integrators._resolve_species_hermite_placement(
        state, cache, params, plan=plan, devices=None, num_devices=1
    )
    local_step, leaves, specs, spec = integrators._species_hermite_mapped(
        state,
        cache,
        params,
        None,
        term_cfg=terms,
        plan=resolved,
        mesh=mesh,
        state_spec=spec,
        compressed_real_fft=True,
        laguerre_mode="grid",
        vol_fac=None,
        flux_fac=None,
    )
    mapped = jax.shard_map(
        lambda arg, *rest: local_step(arg, *rest)[0],
        mesh=mesh,
        in_specs=(spec,) + specs,
        out_specs=spec,
        axis_names={"s", "m"},
        check_vma=integrators._CHECK_VMA,
    )

    def equations(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for item in value if isinstance(value, (list, tuple)) else (value,):
                    inner = getattr(item, "jaxpr", item)
                    if isinstance(inner, Jaxpr):
                        yield from equations(inner)

    eqns = list(equations(jax.make_jaxpr(mapped)(state, *leaves).jaxpr))
    guarded = {
        id(var)
        for eqn in eqns
        if eqn.primitive.name == "optimization_barrier"
        for var in eqn.outvars
    }
    assert guarded, "the shard-local RHS lost its fusion barrier"
    # Which side of the sum the barrier guards is the whole result: guarding the
    # *returned* RHS instead measured slower than doing nothing at all
    # (148.6 ms/step on the one-device mesh against 98.4).
    assert any(
        eqn.primitive.name == "add" and any(id(var) in guarded for var in eqn.invars)
        for eqn in eqns
    ), "the barrier must guard the bracket the linear RHS is added to"


@pytest.mark.parametrize("num_devices", [2, 4])
@pytest.mark.parametrize("record_traces", [False, True])
@pytest.mark.parametrize("end_layer", [False, True])
def test_species_hermite_trajectory_and_fused_traces_match_serial(
    num_devices, record_traces, end_layer
):
    """Traces come out of the scan carry and still equal the serial trajectory."""

    import jax
    import numpy as np

    from gkx.operators.moments import (
        distribution_free_energy,
        electrostatic_field_energy,
    )
    from gkx.operators.fluxes import heat_flux_species, particle_flux_species
    from gkx.operators.nonlinear.projection import _make_hermitian_projector
    from gkx.parallel.integrators import integrate_nonlinear_species_hermite
    from gkx.parallel.velocity_plan import build_species_hermite_mesh_plan
    from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached
    from gkx.terms.config import TermConfig

    if len(jax.devices()) < num_devices:
        pytest.skip("needs the requested device count")
    if end_layer and record_traces:
        pytest.skip("the traces are checked without the end layer")
    state, cache, params, grid, vol_fac, flux_fac = _species_hermite_problem()
    if end_layer:  # the periodic box has no end layer; damp every point instead
        cache = replace(cache, damp_profile=jnp.ones_like(cache.damp_profile))
    terms = TermConfig(nonlinear=1.0, apar=0.0, bpar=0.0)
    steps, dt = 3, 1.0e-3
    project = _make_hermitian_projector(
        np.asarray(cache.ky), int(np.asarray(cache.kx).size)
    )
    dt_val = jnp.asarray(dt, dtype=jnp.real(state).dtype)

    def serial_step(carry, _unused):
        value = jnp.asarray(project(carry), dtype=state.dtype)
        k1, fields = nonlinear_rhs_cached(value, cache, params, terms)
        mid = jnp.asarray(project(value + 0.5 * dt_val * k1), dtype=state.dtype)
        k2, _f = nonlinear_rhs_cached(mid, cache, params, terms)
        head = value[:, :, :4, ...]
        zero = jnp.zeros_like(fields.phi)
        scalars = (
            distribution_free_energy(value, grid, params, vol_fac),
            electrostatic_field_energy(fields.phi, cache, params, vol_fac),
            jnp.sum(
                heat_flux_species(
                    head, fields.phi, zero, zero, cache, grid, params, flux_fac
                )
            ),
            jnp.sum(
                particle_flux_species(
                    head, fields.phi, zero, zero, cache, grid, params, flux_fac
                )
            ),
        )
        return jnp.asarray(project(value + dt_val * k2), dtype=state.dtype), scalars

    serial_final, serial_traces = jax.lax.scan(
        jax.jit(serial_step), state, xs=None, length=steps
    )
    plan = build_species_hermite_mesh_plan(tuple(state.shape), num_devices=num_devices)
    run = integrate_nonlinear_species_hermite(
        state,
        cache,
        params,
        dt=dt,
        steps=steps,
        terms=terms,
        grid=grid if record_traces else None,
        vol_fac=vol_fac if record_traces else None,
        flux_fac=flux_fac if record_traces else None,
        plan=plan,
        num_devices=num_devices,
    )
    assert run.mesh_shape == (2, num_devices // 2)
    state_error = float(
        np.max(np.abs(np.asarray(serial_final) - np.asarray(run.state)))
    )
    assert state_error < 5.0e-6
    if not record_traces:
        assert not run.traces
        return
    names = ("Wg_t", "Wphi_t", "heat_flux_t", "particle_flux_t")
    for name, reference in zip(names, serial_traces, strict=True):
        got = np.asarray(run.traces[name])
        assert got.shape == (steps,)
        assert np.max(np.abs(np.asarray(reference) - got)) < 5.0e-6
        # A trace that is identically zero would pass any tolerance.
        assert np.max(np.abs(got)) > 0.0


@pytest.mark.parametrize("ns", [1, 2])
@pytest.mark.parametrize("nm", [4, 8])
@pytest.mark.parametrize("ky_layout", ["half", "full"])
def test_magnetic_flutter_uses_cross_shard_hermite_neighbors(ns, nm, ky_layout):
    from gkx.parallel.integrators import _prepare_species_hermite_rhs
    from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached
    from gkx.terms.config import TermConfig

    count = 2 * ns
    if len(jax.devices()) < count:
        pytest.skip("requires the requested device count")
    state, cache, params, *_ = _species_hermite_problem(
        ns=ns, nm=nm, beta=0.01, ky_layout=ky_layout
    )
    dtype = jnp.complex128 if jax.config.x64_enabled else jnp.complex64
    state = state.astype(dtype) * 10.0
    terms = TermConfig(
        streaming=0,
        mirror=0,
        curvature=0,
        gradb=0,
        diamagnetic=0,
        collisions=0,
        hypercollisions=0,
        end_damping=0,
        nonlinear=1,
        apar=1,
        bpar=1,
    )
    rhs, _ = _prepare_species_hermite_rhs(
        state,
        cache,
        params,
        terms=terms,
        plan=None,
        devices=jax.devices()[:count],
    )

    @jax.jit
    def named(value):
        return rhs(value)[0]

    @jax.jit
    def serial(value):
        return nonlinear_rhs_cached(value, cache, params, terms, differentiable=True)[0]

    apar = jax.jit(
        lambda value: (
            nonlinear_rhs_cached(value, cache, params, terms, differentiable=True)[
                1
            ].apar
        )
    )(state)
    assert float(jnp.linalg.norm(apar)) > 0.0
    direction = jnp.flip(state, axis=2)
    cotangent = jnp.roll(state, 1, axis=-1)
    pairs = [
        (named(state), serial(state)),
        (
            jax.jvp(named, (state,), (direction,))[1],
            jax.jvp(serial, (state,), (direction,))[1],
        ),
        (
            jax.grad(lambda value: jnp.real(jnp.vdot(named(value), cotangent)))(state),
            jax.grad(lambda value: jnp.real(jnp.vdot(serial(value), cotangent)))(state),
        ),
    ]
    for observed, reference in pairs:
        scale = jnp.linalg.norm(reference)
        assert float(scale) > 0.0
        error = jnp.linalg.norm(observed - reference) / scale
        assert float(error) < (1e-9 if jax.config.x64_enabled else 5e-5)


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (2, 0, 1)])
def test_species_pmap_end_damping_uses_the_fastest_species_rate(order) -> None:
    from gkx.solvers.linear.integrators import integrate_linear

    if len(jax.devices()) < len(order):
        pytest.skip("requires one logical CPU device or accelerator per species")
    state, cache, params, grid, geom = _small_kinetic_electron_problem(
        linked=True, order=order
    )
    terms = replace(_electrostatic_slice_terms(), end_damping=1.0)
    run = dict(dt=1e-3, steps=3, method="rk2", cache=cache, terms=terms)
    undamped, _ = integrate_linear(
        state, grid, geom, params, **{**run, "terms": _electrostatic_slice_terms()}
    )
    serial, serial_phi = integrate_linear(state, grid, geom, params, **run)
    parallel = SimpleNamespace(
        strategy="velocity", backend="auto", axis="species", num_devices=len(order)
    )
    sharded, sharded_phi = integrate_linear(
        state, grid, geom, params, parallel=parallel, **run
    )
    # The ion layer is damped at the electron rate on every route.
    ion = order.index(0)
    assert float(jnp.max(jnp.abs(serial[ion] - undamped[ion]))) > 1e-8
    np.testing.assert_allclose(sharded, serial, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(sharded_phi, serial_phi, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("order", [(0, 1), (1, 0), (2, 0, 1)])
def test_species_hermite_mesh_end_damping_uses_the_fastest_species_rate(order):
    from gkx.parallel.integrators import _prepare_species_hermite_rhs
    from gkx.solvers.nonlinear.diagnostics import nonlinear_rhs_cached
    from gkx.terms.config import TermConfig

    if len(jax.devices()) < len(order):
        pytest.skip("requires one logical CPU device or accelerator per species")
    state, cache, params, *_ = _species_hermite_problem(order=order)
    cache = replace(cache, damp_profile=jnp.ones_like(cache.damp_profile))
    off = dict.fromkeys(("streaming", "mirror", "curvature", "gradb", "diamagnetic"))
    terms = TermConfig(
        **dict.fromkeys(off, 0.0), collisions=0.0, hypercollisions=0.0,
        end_damping=1.0, nonlinear=0.0, apar=0.0, bpar=0.0,
    )  # fmt: skip
    devices = jax.devices()[: len(order)]
    rhs, _ = _prepare_species_hermite_rhs(
        state, cache, params, terms=terms, plan=None, devices=devices
    )
    serial = nonlinear_rhs_cached(state, cache, params, terms)[0]
    assert float(jnp.max(jnp.abs(serial[order.index(0)]))) > 0.0
    np.testing.assert_allclose(jax.jit(lambda v: rhs(v)[0])(state), serial, rtol=1e-5)


@pytest.mark.parametrize(
    ("strategy", "axis"),
    [("velocity", "hermite"), ("velocity", "species_hermite"), ("state", "ky")],
)
def test_linear_solve_refuses_a_removed_route_by_name(strategy, axis) -> None:
    from gkx.solvers.linear.integrators import integrate_linear

    state, cache, params, grid, geom = _small_kinetic_electron_problem()
    parallel = SimpleNamespace(strategy=strategy, axis=axis, num_devices=2)
    with pytest.raises(NotImplementedError, match="no linear route.*scan --workers"):
        integrate_linear(
            state, grid, geom, params, dt=1e-3, steps=1, cache=cache, parallel=parallel
        )


def test_species_hermite_field_solve_reduces_and_hoists_static_sums() -> None:
    """Field moments reduce locally before psum and static denominators stay outside scan."""

    import re

    import numpy as np

    from gkx.parallel.integrators import (
        _EXECUTABLES,
        host_copy,
        integrate_nonlinear_species_hermite,
    )
    from gkx.parallel.velocity_plan import build_species_hermite_mesh_plan
    from gkx.terms.config import TermConfig

    if len(jax.devices()) < 4:
        pytest.skip("requires 4 devices")
    state, cache, params, grid, vol_fac, flux_fac = _species_hermite_problem(
        ns=2, nl=4, nm=8, n=4, beta=1.0e-3
    )
    terms = TermConfig(nonlinear=1.0, apar=1.0, bpar=1.0)
    plan = build_species_hermite_mesh_plan(tuple(state.shape), num_devices=4)
    _EXECUTABLES.clear()
    run = integrate_nonlinear_species_hermite(
        state,
        cache,
        params,
        dt=1.0e-3,
        steps=2,
        method="rk4",
        terms=terms,
        grid=grid,
        vol_fac=vol_fac,
        flux_fac=flux_fac,
        plan=plan,
        devices=jax.devices()[:4],
        num_devices=4,
    )
    hlo = next(iter(_EXECUTABLES.values())).as_text()
    spatial_elements = int(np.prod(state.shape[3:]))
    ar_pat = re.compile(
        r"=\s*((?:[a-z0-9]+\[[^\]]*\](?:\{[^}]*\})?|\([^)]*\)))\s+all-reduce(?!-start|-done)\b"
    )
    shape_pat = re.compile(r"[a-z0-9]+\[([^\]]*)\]")
    type_pat = re.compile(r"[a-z0-9]+\[[^\]]*\]")
    ar_sizes = []
    body_ar_types = []
    for line in hlo.splitlines():
        if "while/body" not in line:
            continue
        m = ar_pat.search(line)
        if not m:
            continue
        body_ar_types.extend(type_pat.findall(m.group(1)))
        for dims_str in shape_pat.findall(m.group(1)):
            dims = [int(d.strip()) for d in dims_str.split(",") if d.strip().isdigit()]
            ar_sizes.append(int(np.prod(dims)) if dims else 1)
    spatial_tag = ",".join(str(d) for d in state.shape[3:])
    static_body_ars = [
        t
        for t in body_ar_types
        if t in {f"f64[{spatial_tag}]", f"f32[{spatial_tag}]", "s32[]"}
    ]
    assert ar_sizes and max(ar_sizes) <= spatial_elements
    assert static_body_ars == []
    assert np.all(np.isfinite(host_copy(run.state)))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in run.traces.values())
