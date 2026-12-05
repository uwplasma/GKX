"""GKX against reference values published by other codes, with no other code run.

GX ships its linear benchmark outputs in its repository (MIT licence). The Miller
geometry group of ``benchmarks/linear/ITG_cyclone/itg_miller_adiabatic_electrons_correct.out.nc``
(GX commit ``8c7cbc59``, bitbucket.org/gyrokinetics/gx) is the field-line geometry GX
solved the circular Miller Cyclone case on: rhoc = 0.5, R0 = R_geo = 2.77778, q = 1.4,
s_hat = 0.8, ntheta = 32, nperiod = 2 (96 points over theta in [-3 pi, 3 pi)). GKX's
Miller builder must give the same coefficients; on this geometry GKX's eigenvalues match the
growth rates of the same file to 5e-4 for k_y rho_i = 0.2 to 0.7 (docs/validation.rst).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]

# GX values (float32 in the file) at theta = -3 pi, -3 pi/2, -pi/2, 0 (indices 0, 24, 40, 48).
GX_MILLER_GEOMETRY = {
    "bmag_profile": (1.229753, 1.008734, 1.008734, 0.854574),
    "gds2_profile": (59.493164, 19.677504, 1.580387, 0.72549),
    "gds21_profile": (6.154133, 3.491525, 0.611279, 0.0),
    "gds22_profile": (0.652974, 0.652982, 0.652982, 0.652974),
    "cv_profile": (-0.398356, -1.500451, 0.301141, 0.33341),
    "cv0_profile": (0.0, -0.286732, 0.286732, 0.0),
    "jacobian_profile": (1.137435, 1.386654, 1.386654, 1.636796),
}
GX_MILLER_GRADPAR = 0.25790647
GX_SAMPLE_INDEX = (0, 24, 40, 48)


def test_miller_geometry_matches_the_gx_reference_output(tmp_path, monkeypatch) -> None:
    from gkx.workflows.runtime.startup import build_runtime_geometry
    from gkx.workflows.runtime.toml import load_runtime_from_toml

    monkeypatch.setenv("GKX_CACHE_DIR", str(tmp_path))
    cfg, _ = load_runtime_from_toml(
        ROOT / "examples/01_linear_tokamak/case_miller.toml"
    )
    cfg = dataclasses.replace(
        cfg, grid=dataclasses.replace(cfg.grid, ntheta=32, nperiod=2)
    )
    geom = build_runtime_geometry(cfg)

    theta = np.asarray(geom.theta, dtype=float)
    assert theta.size == 96
    assert theta[list(GX_SAMPLE_INDEX)] == pytest.approx(
        [-3 * np.pi, -1.5 * np.pi, -0.5 * np.pi, 0.0], abs=1e-6
    )
    assert float(geom.gradpar_value) == pytest.approx(GX_MILLER_GRADPAR, rel=1e-4)
    # GKX and GX differ by at most 2.1e-4 of each profile's maximum (measured over all
    # 96 points); the bound leaves room for float32.
    for name, reference in GX_MILLER_GEOMETRY.items():
        profile = np.asarray(getattr(geom, name), dtype=float)[list(GX_SAMPLE_INDEX)]
        scale = np.max(np.abs(np.asarray(getattr(geom, name), dtype=float)))
        assert np.max(np.abs(profile - np.asarray(reference))) <= 5e-4 * scale, name
    np.testing.assert_allclose(geom.gb_profile, geom.cv_profile)
