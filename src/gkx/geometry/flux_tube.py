"""Sampled and imported flux-tube geometry contracts.

``FluxTubeGeometryData`` is the solver-facing contract shared by analytic
geometry, imported NetCDF/eik files, and differentiable VMEC/Boozer bridges.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import threading
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from gkx.geometry.analytic import (
    MirrorGeometry,
    SAlphaGeometry,
    SlabGeometry,
    _SpectralGeometryMixin,
    _float_or_traced,
)


@jax.tree_util.register_pytree_node_class
@dataclass(frozen=True)
class FluxTubeGeometryData(_SpectralGeometryMixin):
    """Sampled flux-tube geometry contract for solver-ready metric profiles."""

    theta: jnp.ndarray
    gradpar_value: float
    bmag_profile: jnp.ndarray
    bgrad_profile: jnp.ndarray
    gds2_profile: jnp.ndarray
    gds21_profile: jnp.ndarray
    gds22_profile: jnp.ndarray
    cv_profile: jnp.ndarray
    gb_profile: jnp.ndarray
    cv0_profile: jnp.ndarray
    gb0_profile: jnp.ndarray
    jacobian_profile: jnp.ndarray
    grho_profile: jnp.ndarray
    q: float
    s_hat: float
    epsilon: float
    R0: float
    B0: float = 1.0
    alpha: float = 0.0
    drift_scale: float = 1.0
    kxfac: float = 1.0
    theta_scale: float = 1.0
    nfp: int = 1
    kperp2_bmag: bool = True
    bessel_bmag_power: float = 0.0
    source_model: str = "sampled"
    theta_closed_interval: bool = False
    cylindrical_R_profile: np.ndarray | None = None
    cylindrical_Z_profile: np.ndarray | None = None
    toroidal_angle_profile: np.ndarray | None = None

    def tree_flatten(self):
        children = (
            self.theta,
            self.gradpar_value,
            self.bmag_profile,
            self.bgrad_profile,
            self.gds2_profile,
            self.gds21_profile,
            self.gds22_profile,
            self.cv_profile,
            self.gb_profile,
            self.cv0_profile,
            self.gb0_profile,
            self.jacobian_profile,
            self.grho_profile,
            self.q,
            self.s_hat,
            self.epsilon,
            self.R0,
            self.B0,
            self.alpha,
            self.drift_scale,
            self.kxfac,
            self.theta_scale,
            self.nfp,
            self.bessel_bmag_power,
        )
        return children, {
            "source_model": self.source_model,
            "theta_closed_interval": self.theta_closed_interval,
            "kperp2_bmag": self.kperp2_bmag,
        }

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        values = list(children)
        values.insert(23, aux_data["kperp2_bmag"])
        return cls(
            *values,
            source_model=aux_data["source_model"],
            theta_closed_interval=aux_data["theta_closed_interval"],
        )

    def _theta_matches(self, theta: jnp.ndarray) -> jnp.ndarray:
        theta_arr = jnp.asarray(theta)
        if theta_arr.shape[-1] != self.theta.shape[0]:
            raise ValueError(
                "theta must have the same last dimension as the sampled geometry grid"
            )
        if isinstance(theta_arr, jax.core.Tracer) or isinstance(
            self.theta, jax.core.Tracer
        ):
            return theta_arr
        theta_line = (
            theta_arr
            if theta_arr.ndim == 1
            else theta_arr.reshape(-1, theta_arr.shape[-1])[0]
        )
        if isinstance(theta_line, jax.core.Tracer):
            return theta_arr
        ref = np.asarray(self.theta)  # tolerance scales with float32 rounding
        tol = max(1.0e-6, 16 * np.finfo(ref.dtype).eps * np.max(np.abs(ref)))
        if not np.allclose(np.asarray(theta_line), ref, rtol=0.0, atol=tol):
            raise ValueError("theta does not match the sampled geometry grid")
        return theta_arr

    def _broadcast_profile(
        self, theta: jnp.ndarray, profile: jnp.ndarray
    ) -> jnp.ndarray:
        theta_arr = self._theta_matches(theta)
        if theta_arr.ndim == 1:
            return profile
        shape = (1,) * (theta_arr.ndim - 1) + (profile.shape[0],)
        return jnp.broadcast_to(profile.reshape(shape), theta_arr.shape)

    def trim_terminal_theta_point(self) -> FluxTubeGeometryData:
        """Return a copy without the terminal theta sample.

        Imported `*.eik.nc` files commonly store a closed theta interval, while the
        spectral solver uses the matching open interval with the terminal point
        excluded. Trimming keeps the imported coefficients aligned with the
        runtime grid without changing the physical extent.
        """

        if self.theta.shape[0] < 2:
            raise ValueError(
                "Cannot trim the terminal point from a geometry grid with fewer than two samples"
            )
        return replace(
            self,
            theta=self.theta[:-1],
            bmag_profile=self.bmag_profile[:-1],
            bgrad_profile=self.bgrad_profile[:-1],
            gds2_profile=self.gds2_profile[:-1],
            gds21_profile=self.gds21_profile[:-1],
            gds22_profile=self.gds22_profile[:-1],
            cv_profile=self.cv_profile[:-1],
            gb_profile=self.gb_profile[:-1],
            cv0_profile=self.cv0_profile[:-1],
            gb0_profile=self.gb0_profile[:-1],
            jacobian_profile=self.jacobian_profile[:-1],
            grho_profile=self.grho_profile[:-1],
            cylindrical_R_profile=_trim_optional_profile(self.cylindrical_R_profile),
            cylindrical_Z_profile=_trim_optional_profile(self.cylindrical_Z_profile),
            toroidal_angle_profile=_trim_optional_profile(self.toroidal_angle_profile),
            theta_closed_interval=False,
        )

    def gradpar(self) -> float:
        return _float_or_traced(self.gradpar_value, "gradpar")

    def bmag(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._broadcast_profile(theta, self.bmag_profile)

    def bgrad(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._broadcast_profile(theta, self.bgrad_profile)

    def metric_coeffs(
        self, theta: jnp.ndarray
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return (
            self._broadcast_profile(theta, self.gds2_profile),
            self._broadcast_profile(theta, self.gds21_profile),
            self._broadcast_profile(theta, self.gds22_profile),
        )

    def drift_coeffs(
        self,
        theta: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        return (
            self._broadcast_profile(theta, self.cv_profile),
            self._broadcast_profile(theta, self.gb_profile),
            self._broadcast_profile(theta, self.cv0_profile),
            self._broadcast_profile(theta, self.gb0_profile),
        )

    def jacobian(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._broadcast_profile(theta, self.jacobian_profile)

    def grho(self, theta: jnp.ndarray) -> jnp.ndarray:
        return self._broadcast_profile(theta, self.grho_profile)


def sample_flux_tube_geometry(
    geom: SAlphaGeometry | SlabGeometry | MirrorGeometry, theta: jnp.ndarray
) -> FluxTubeGeometryData:
    """Sample an analytic geometry model onto a flux-tube theta grid."""

    theta_arr = jnp.asarray(theta)
    gds2, gds21, gds22 = geom.metric_coeffs(theta_arr)
    gds22_arr = gds22 if gds22.ndim else jnp.full_like(theta_arr, gds22)
    cv, gb, cv0, gb0 = geom.drift_coeffs(theta_arr)
    bmag = geom.bmag(theta_arr)
    gradpar = _float_or_traced(geom.gradpar(), "gradpar")
    jacobian = 1.0 / (jnp.abs(jnp.asarray(gradpar)) * bmag)
    return FluxTubeGeometryData(
        theta=theta_arr,
        gradpar_value=gradpar,
        bmag_profile=bmag,
        bgrad_profile=geom.bgrad(theta_arr),
        gds2_profile=gds2,
        gds21_profile=gds21,
        gds22_profile=gds22_arr,
        cv_profile=cv,
        gb_profile=gb,
        cv0_profile=cv0,
        gb0_profile=gb0,
        jacobian_profile=jacobian,
        grho_profile=jnp.ones_like(theta_arr),
        q=_float_or_traced(geom.q, "q"),
        s_hat=_float_or_traced(geom.s_hat, "s_hat"),
        epsilon=_float_or_traced(geom.epsilon, "epsilon"),
        R0=_float_or_traced(geom.R0, "R0"),
        B0=_float_or_traced(geom.B0, "B0"),
        alpha=_float_or_traced(geom.alpha, "alpha"),
        drift_scale=_float_or_traced(geom.drift_scale, "drift_scale"),
        kxfac=1.0,
        theta_scale=1.0,
        nfp=1,
        kperp2_bmag=bool(geom.kperp2_bmag),
        bessel_bmag_power=_float_or_traced(geom.bessel_bmag_power, "bessel_bmag_power"),
        source_model=getattr(
            geom,
            "source_model",
            "slab" if isinstance(geom, SlabGeometry) else "s-alpha",
        ),
        theta_closed_interval=False,
    )


def _periodic_spectral_derivative(values: np.ndarray, spacing: float) -> np.ndarray:
    """Return the periodic spectral derivative of a uniform 1D profile."""

    if values.ndim != 1:
        raise ValueError(
            "Periodic spectral derivatives require a one-dimensional profile"
        )
    if values.size < 2:
        return np.zeros_like(values)
    k = 2.0 * np.pi * np.fft.fftfreq(values.size, d=spacing)
    deriv_hat = 1j * k * np.fft.fft(values)
    return np.fft.ifft(deriv_hat).real.astype(values.dtype, copy=False)


def _is_c1_periodic_closed_profile(values: np.ndarray, spacing: float) -> bool:
    """Return whether a closed-interval profile is value- and slope-periodic."""

    scale = max(float(np.ptp(values)), 1.0e-12)
    if abs(float(values[-1] - values[0])) > 1.0e-6 * scale:
        return False
    if values.size < 6:
        return True
    slope_scale = max(float(np.max(np.abs(np.diff(values)))) / abs(spacing), 1.0e-12)
    d_left = (
        -25.0 * values[0]
        + 48.0 * values[1]
        - 36.0 * values[2]
        + 16.0 * values[3]
        - 3.0 * values[4]
    ) / (12.0 * spacing)
    d_right = (
        25.0 * values[-1]
        - 48.0 * values[-2]
        + 36.0 * values[-3]
        - 16.0 * values[-4]
        + 3.0 * values[-5]
    ) / (12.0 * spacing)
    return abs(float(d_right - d_left)) <= 2.0e-2 * slope_scale


def _bgrad_from_bmag(
    theta: np.ndarray, bmag: np.ndarray, gradpar_val: float, *, closed: bool
) -> np.ndarray:
    """Reconstruct the mirror term from ``bmag`` on the solver theta grid."""

    if theta.ndim != 1 or bmag.ndim != 1:
        raise ValueError(
            "Imported geometry bgrad reconstruction expects one-dimensional theta and bmag profiles"
        )
    if theta.shape != bmag.shape:
        raise ValueError(
            "theta and bmag must have the same shape for Imported geometry bgrad reconstruction"
        )
    if theta.size < 2:
        return np.zeros_like(bmag)
    if closed:
        spacing = float(theta[1] - theta[0])
        if theta.size >= 4 and not _is_c1_periodic_closed_profile(bmag, spacing):
            from scipy.interpolate import CubicSpline

            d_bmag = CubicSpline(theta, bmag, bc_type="not-a-knot").derivative()(theta)
            return float(gradpar_val) * d_bmag / np.clip(bmag, 1.0e-30, None)
        work_theta = theta[:-1]
        work_bmag = bmag[:-1]
    else:
        work_theta = theta
        work_bmag = bmag
    spacing = float(work_theta[1] - work_theta[0])
    d_bmag = _periodic_spectral_derivative(work_bmag, spacing)
    bgrad = float(gradpar_val) * d_bmag / np.clip(work_bmag, 1.0e-30, None)
    if closed:
        return np.concatenate([bgrad, bgrad[:1]])
    return bgrad


@dataclass(frozen=True)
class _ImportedGeometrySelection:
    geom_vars: Any
    theta: np.ndarray
    theta_closed_interval: bool
    is_grouped_output: bool


def _read_imported_scalar(
    variables: Any, *names: str, default: float | None = None
) -> float:
    for name in names:
        if name in variables:
            arr = np.asarray(variables[name][:], dtype=float)
            if arr.ndim == 0:
                return float(arr)
            if arr.ndim == 1 and np.allclose(arr, arr[0]):
                return float(arr[0])
            raise ValueError(
                f"Imported geometry variable '{name}' must be scalar or constant on theta"
            )
    if default is None:
        raise KeyError(names[0])
    return float(default)


def _read_imported_profile(variables: Any, *names: str) -> np.ndarray:
    for name in names:
        if name in variables:
            arr = np.asarray(variables[name][:], dtype=float)
            if arr.ndim != 1:
                raise ValueError(
                    f"Imported geometry variable '{name}' must be one-dimensional on theta"
                )
            return arr
    raise KeyError(names[0])


def _optional_imported_profile(variables: Any, *names: str) -> np.ndarray | None:
    try:
        return _read_imported_profile(variables, *names)
    except KeyError:
        return None


def _trim_optional_profile(profile: np.ndarray | None) -> np.ndarray | None:
    return None if profile is None else profile[:-1]


def _infer_root_theta_closed_interval(theta: np.ndarray, variables: Any) -> bool:
    """Infer whether a root-level ``*.eik.nc`` file includes terminal theta."""

    if theta.ndim != 1 or theta.size < 2:
        return False
    if "theta_closed_interval" in variables:
        return bool(
            int(round(float(np.asarray(variables["theta_closed_interval"][:]))))
        )
    if theta.size >= 3:
        diffs = np.diff(theta)
        dz = float(diffs[0])
        if dz > 0.0 and np.allclose(diffs, dz, rtol=1.0e-5, atol=1.0e-6):
            span = float(theta[-1] - theta[0])
            tol = min(1.0e-2 * dz, 1.0e-5 * max(span, 1.0))
            if (
                span > np.pi
                and abs(span - 2.0 * np.pi * round(span / (2.0 * np.pi))) <= tol
                and abs(float(theta[0] + theta[-1])) <= tol
            ):
                return True
            open_span = span + dz
            if (
                open_span > np.pi
                and abs(open_span - 2.0 * np.pi * round(open_span / (2.0 * np.pi)))
                <= tol
            ):
                return False
    profile_names = (
        "bmag",
        "gds2",
        "gds21",
        "gds22",
        "cvdrift",
        "gbdrift",
        "grho",
    )
    matches = 0
    checked = 0
    for name in profile_names:
        if name not in variables:
            continue
        arr = np.asarray(variables[name][:], dtype=float)
        if arr.ndim != 1 or arr.size != theta.size:
            continue
        checked += 1
        scale = max(float(np.nanmax(np.abs(arr))), 1.0)
        if abs(float(arr[-1] - arr[0])) <= max(1.0e-10, 1.0e-6 * scale):
            matches += 1
    if checked == 0:
        return False
    return matches >= max(1, checked // 2 + checked % 2)


def _select_imported_geometry_variables(root: Any) -> _ImportedGeometrySelection:
    """Select grouped-output or root-level imported-geometry variables."""

    is_grouped_output = "Geometry" in root.groups and "Grids" in root.groups
    if is_grouped_output:
        theta = _read_imported_profile(root.groups["Grids"].variables, "theta")
        return _ImportedGeometrySelection(
            geom_vars=root.groups["Geometry"].variables,
            theta=theta,
            theta_closed_interval=False,
            is_grouped_output=True,
        )
    theta = _read_imported_profile(root.variables, "theta")
    return _ImportedGeometrySelection(
        geom_vars=root.variables,
        theta=theta,
        theta_closed_interval=_infer_root_theta_closed_interval(
            np.asarray(theta, dtype=float), root.variables
        ),
        is_grouped_output=False,
    )


def _imported_bgrad(
    selection: _ImportedGeometrySelection,
    bmag: np.ndarray,
    gradpar_val: float,
) -> np.ndarray:
    if "bgrad" in selection.geom_vars:
        return _read_imported_profile(selection.geom_vars, "bgrad")
    return _bgrad_from_bmag(
        np.asarray(selection.theta, dtype=float),
        np.asarray(bmag, dtype=float),
        gradpar_val,
        closed=selection.theta_closed_interval,
    )


def _imported_drifts_and_jacobian(
    selection: _ImportedGeometrySelection,
    bmag: np.ndarray,
    *,
    drhodpsi: float,
    gradpar_val: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    geom_vars = selection.geom_vars
    if selection.is_grouped_output:
        return (
            _read_imported_profile(geom_vars, "cvdrift"),
            _read_imported_profile(geom_vars, "gbdrift"),
            _read_imported_profile(geom_vars, "cvdrift0"),
            _read_imported_profile(geom_vars, "gbdrift0"),
            _read_imported_profile(geom_vars, "jacobian", "jacob"),
        )
    # Root-level VMEC ``*.eik.nc`` files carry a pre-load drift normalization
    # and Jacobian that are converted at load time.
    jacobian = 1.0 / np.abs(
        float(drhodpsi) * float(gradpar_val) * np.asarray(bmag, dtype=float)
    )
    return (
        0.5 * _read_imported_profile(geom_vars, "cvdrift"),
        0.5 * _read_imported_profile(geom_vars, "gbdrift"),
        0.5 * _read_imported_profile(geom_vars, "cvdrift0"),
        0.5 * _read_imported_profile(geom_vars, "gbdrift0"),
        jacobian,
    )


def _pack_imported_geometry_data(
    selection: _ImportedGeometrySelection,
    *,
    gradpar_val: float,
    bmag: np.ndarray,
    bgrad: np.ndarray,
    cvdrift: np.ndarray,
    gbdrift: np.ndarray,
    cvdrift0: np.ndarray,
    gbdrift0: np.ndarray,
    jacobian: np.ndarray,
) -> FluxTubeGeometryData:
    geom_vars = selection.geom_vars
    rmaj = _read_imported_scalar(geom_vars, "rmaj", "Rmaj", default=1.0)
    aminor = _read_imported_scalar(geom_vars, "aminor", default=0.0)
    epsilon = aminor / rmaj if abs(rmaj) > 0.0 else 0.0
    q = _read_imported_scalar(geom_vars, "q", default=0.0)
    toroidal_angle = _optional_imported_profile(geom_vars, "zeta_plot")
    theta_pest = _optional_imported_profile(geom_vars, "theta_PEST")
    if toroidal_angle is None and theta_pest is not None:
        center = _read_imported_scalar(geom_vars, "zeta_center", default=0.0)
        toroidal_angle = center + q * theta_pest
    return FluxTubeGeometryData(
        theta=jnp.asarray(selection.theta),
        gradpar_value=gradpar_val,
        bmag_profile=jnp.asarray(bmag),
        bgrad_profile=jnp.asarray(bgrad),
        gds2_profile=jnp.asarray(_read_imported_profile(geom_vars, "gds2")),
        gds21_profile=jnp.asarray(_read_imported_profile(geom_vars, "gds21")),
        gds22_profile=jnp.asarray(_read_imported_profile(geom_vars, "gds22")),
        cv_profile=jnp.asarray(cvdrift),
        gb_profile=jnp.asarray(gbdrift),
        cv0_profile=jnp.asarray(cvdrift0),
        gb0_profile=jnp.asarray(gbdrift0),
        jacobian_profile=jnp.asarray(jacobian),
        grho_profile=jnp.asarray(_read_imported_profile(geom_vars, "grho")),
        q=q,
        s_hat=_read_imported_scalar(geom_vars, "shat", default=0.0),
        epsilon=float(epsilon),
        R0=float(rmaj),
        B0=1.0,
        alpha=_read_imported_scalar(geom_vars, "alpha", default=0.0),
        drift_scale=1.0,
        kxfac=_read_imported_scalar(geom_vars, "kxfac", default=1.0),
        theta_scale=_read_imported_scalar(
            geom_vars, "theta_scale", "scale", default=1.0
        ),
        nfp=int(round(_read_imported_scalar(geom_vars, "nfp", default=1.0))),
        kperp2_bmag=True,
        bessel_bmag_power=0.0,
        source_model="imported-netcdf",
        theta_closed_interval=selection.theta_closed_interval,
        cylindrical_R_profile=_optional_imported_profile(geom_vars, "Rplot"),
        cylindrical_Z_profile=_optional_imported_profile(geom_vars, "Zplot"),
        toroidal_angle_profile=toroidal_angle,
    )


# HDF5, under netCDF4, is not thread-safe: thread-pool scan workers that open
# geometry files at the same time crash the process. Geometry loading, wout
# probing and the Miller and VMEC eik generation (wout reads and DESC/GVEC
# conversion included) take this lock.
NETCDF_LOCK = threading.RLock()


def load_imported_geometry_netcdf(path: str | Path) -> FluxTubeGeometryData:
    """Load sampled flux-tube geometry from an imported NetCDF/eik file."""

    try:
        from netCDF4 import Dataset
    except ImportError as exc:  # pragma: no cover - optional import
        raise ImportError(
            "netCDF4 is required to load imported geometry NetCDF files"
        ) from exc

    with NETCDF_LOCK:
        return _load_imported_geometry(Dataset(Path(path), "r"))


def _load_imported_geometry(root: Any) -> FluxTubeGeometryData:
    try:
        selection = _select_imported_geometry_variables(root)
        geom_vars = selection.geom_vars
        gradpar_val = _read_imported_scalar(geom_vars, "gradpar")
        bmag = _read_imported_profile(geom_vars, "bmag")
        drhodpsi = _read_imported_scalar(geom_vars, "drhodpsi", default=1.0)
        bgrad = _imported_bgrad(selection, bmag, gradpar_val)
        cvdrift, gbdrift, cvdrift0, gbdrift0, jacobian = _imported_drifts_and_jacobian(
            selection,
            bmag,
            drhodpsi=drhodpsi,
            gradpar_val=gradpar_val,
        )
        return _pack_imported_geometry_data(
            selection,
            gradpar_val=gradpar_val,
            bmag=bmag,
            bgrad=bgrad,
            cvdrift=cvdrift,
            gbdrift=gbdrift,
            cvdrift0=cvdrift0,
            gbdrift0=gbdrift0,
            jacobian=jacobian,
        )
    finally:
        root.close()


def write_geometry_netcdf(geom: FluxTubeGeometryData, path: str | Path) -> Path:
    """Write sampled geometry as a file ``geometry.geometry_file`` can load.

    The grouped layout (``Grids/theta``, ``Geometry/*``) stores the profiles as
    the solver uses them, so ``load_imported_geometry_netcdf`` returns them
    unchanged; a deck then runs any sampled line, e.g. ``from_vmex_mirror``.
    """

    from netCDF4 import Dataset

    names = "bmag bgrad gds2 gds21 gds22 cv gb cv0 gb0 jacobian grho".split()
    files = {"cv": "cvdrift", "gb": "gbdrift", "cv0": "cvdrift0", "gb0": "gbdrift0"}
    scalars = {"gradpar": geom.gradpar(), "q": geom.q, "shat": geom.s_hat}
    scalars |= {"rmaj": geom.R0, "aminor": geom.epsilon * geom.R0, "nfp": geom.nfp}
    scalars |= {"alpha": geom.alpha, "kxfac": geom.kxfac, "scale": geom.theta_scale}
    with Dataset(Path(path), "w") as root:
        root.createDimension("z", np.asarray(geom.theta).size)
        theta = root.createGroup("Grids").createVariable("theta", "f8", ("z",))
        theta[:] = np.asarray(geom.theta)
        group = root.createGroup("Geometry")
        for name in names:
            variable = group.createVariable(files.get(name, name), "f8", ("z",))
            variable[:] = np.asarray(getattr(geom, f"{name}_profile"))
        for name, value in scalars.items():
            group.createVariable(name, "f8").assignValue(float(value))
    return Path(path)
