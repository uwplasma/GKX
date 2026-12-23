"""GKX programs that stop for ever on some JAX releases before 0.12.

SOLVAX works around the hangs for programs traced after its import. Each program
runs in its own process with a time limit and two XLA threads.
"""

import os
import subprocess
import sys
from pathlib import Path

import jax
import pytest

JAX = jax.__version_info__[:3]
ROOT = Path(__file__).parents[3]

# Implicit linear runs with the pr3-cm preconditioner, eight at once.
SOLVES = """
from concurrent.futures import ThreadPoolExecutor
import jax
import jax.numpy as jnp
from gkx.config import CycloneBaseCase, GridConfig
from gkx.core_grid import build_spectral_grid
from gkx.geometry import SAlphaGeometry
from gkx.operators.linear.cache_builder import build_linear_cache
from gkx.operators.linear.params import LinearParams
from gkx.solvers.linear.integrators import integrate_linear
case = CycloneBaseCase(
    grid=GridConfig(Nx=1, Ny=16, y0=10.0, ntheta=8, nperiod=2, Lx=62.8, boundary="linked"))
grid = build_spectral_grid(case.grid)
geom = SAlphaGeometry.from_config(case.geometry)
params = LinearParams(kpar_scale=float(geom.gradpar()))
cache = build_linear_cache(grid, geom, params, 2, 16)
b = jnp.zeros((1, 2, 16, grid.ky.size, 1, grid.z.size), complex).at[:, :, :, 1:3].set(1.0)
@jax.jit
def run(tprim):
    p = LinearParams(tprim=tprim, kpar_scale=params.kpar_scale)
    return integrate_linear(b, grid, geom, p, dt=0.5, steps=2, cache=cache, method="implicit",
                            implicit_preconditioner="pr3-cm")[0]
with ThreadPoolExecutor(8) as pool:
    list(pool.map(lambda i: run(2.5 + i / 100).block_until_ready(), range(48)))
"""
FFTS = """
import sys
from pathlib import Path
import gkx
deck = Path(sys.argv[1]).read_text().replace("Nx = 16\\nNy = 16", "Nx = 32\\nNy = 32")
Path("case.toml").write_text(deck)
gkx.solve(gkx.load("case.toml"), ky_target=0.3, Nl=2, Nm=4, steps=4)
"""


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(
            SOLVES,
            id="solves",
            marks=pytest.mark.skipif(
                not (0, 10) <= JAX < (0, 11, 1), reason="solves finish on this JAX"
            ),
        ),
        pytest.param(
            FFTS,
            id="ffts",
            marks=pytest.mark.skipif(
                not (0, 11, 1) <= JAX < (0, 12), reason="FFTs finish on this JAX"
            ),
        ),
    ],
)
def test_program_finishes_on_two_threads(program: str, tmp_path: Path) -> None:
    # conftest turns the FFT threads off through XLA_FLAGS, which would hide that hang.
    env = {name: value for name, value in os.environ.items() if name != "XLA_FLAGS"}
    env |= {"PYTHONPATH": str(ROOT / "src"), "JAX_PLATFORMS": "cpu", "PJRT_NPROC": "2"}
    deck = ROOT / "examples/03_nonlinear_tokamak/case.toml"
    subprocess.run(
        [sys.executable, "-c", program, str(deck)],
        cwd=tmp_path,
        env=env,
        check=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "module",
    [
        "callbacks",
        "geometry.numerics",
        "operators.linear.collisions",
        "operators.nonlinear.brackets",
        "solvers.linear.adaptive_propagator",
        "solvers.linear.krylov_algorithms",
        "solvers.linear.preconditioner",
    ],
)
def test_solvax_is_imported_with_the_module(module: str) -> None:
    code = f"import sys, gkx.{module}; assert 'solvax' in sys.modules"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run([sys.executable, "-c", code], env=env, check=True, timeout=120)
