"""Published scalars that tests compare against, each with its citation.

Every value was read from the paper on the page named in ``citation`` (the PDF
page image, not extracted text). Values read from a figure are ``kind="figure"``
and carry the reading uncertainty; none are stored yet. A conversion to GKX
units is applied in the test, not here (see ``tests/data/PROVENANCE.md``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Published:
    """One published number: ``value`` +- ``uncertainty`` (None if not stated)."""

    value: float
    citation: str
    units: str
    kind: str = "table"  # "table", "equation", "text" or "figure"
    uncertainty: float | None = None


_GX24 = "Mandell et al., J. Plasma Phys. 90, 905900402 (2024)"
_GX24_UNITS = "Q_gB with v_ti = sqrt(T_i/m_i), L_r = a (GX/GKX convention)"


def _rows(table: int, page: int, rows, window: str, column: str, index: int):
    return {
        (nl, nm): Published(
            vals[index],
            f"{_GX24}, Table {table}, p. {page}, row (Nl, Nm) = ({nl}, {nm}), "
            f"{column}; Nx = 192, Ny = 64, Nz = 24; {window}",
            _GX24_UNITS,
            "table",
            vals[index + 1],
        )
        for (nl, nm), vals in rows.items()
    }


# (Nl, Nm) -> (Qi/QgB, +-)
_T1 = {
    (16, 32): (7.8, 0.8),
    (8, 16): (7.3, 0.9),
    (6, 12): (7.7, 0.8),
    (4, 8): (7.2, 0.8),
    (4, 6): (7.0, 0.9),
    (4, 4): (5.9, 0.7),
    (3, 8): (9.1, 0.8),
}
# (Nl, Nm) -> (Qi/QgB, +-, Qe/QgB, +-)
_T2 = {
    (16, 32): (27.8, 4.0, 8.4, 1.2),
    (8, 32): (29.4, 3.3, 8.8, 1.0),
    (4, 32): (24.8, 3.3, 7.8, 1.0),
    (8, 16): (25.1, 3.0, 7.6, 0.9),
    (4, 16): (23.6, 3.2, 7.3, 0.9),
    (8, 8): (18.6, 2.1, 6.4, 0.7),
    (4, 8): (16.2, 2.2, 5.7, 0.7),
}

#: Nonlinear Cyclone base case, Boltzmann electrons: ion heat flux, run to t = 1000 a/v_ti.
GX24_TABLE1_QI = _rows(1, 23, _T1, "run to t = 1000 a/v_ti", "Qi/QgB", 0)
#: Nonlinear Cyclone base case, kinetic electrons: ion heat flux, run to t = 600 a/v_ti.
GX24_TABLE2_QI = _rows(2, 24, _T2, "run to t = 600 a/v_ti", "Qi/QgB", 0)
#: Same table, electron heat flux.
GX24_TABLE2_QE = _rows(2, 24, _T2, "run to t = 600 a/v_ti", "Qe/QgB", 2)

_GJ22 = (
    "Gonzalez-Jerez et al., J. Plasma Phys. 88, 905880310 (2022), Sec. 5, p. 17, "
    "test 5 (ITG, bean flux tube), mean of Qi/QgB,i over t v_th,i/a in [1500, 1900]"
)
_GJ22_UNITS = "Q_gB,i = n_i T_i v_th,i (rho_i/a)^2 with v_th = sqrt(2T/m); convert x 2*sqrt(2) in the test"

#: stella value of the test-5 mean heat flux, GJ22 units (two decimals as printed).
GJ22_TEST5_STELLA_QI = Published(2.26, _GJ22 + ", stella", _GJ22_UNITS, "text")
#: GENE value of the test-5 mean heat flux, GJ22 units (two decimals as printed).
GJ22_TEST5_GENE_QI = Published(2.47, _GJ22 + ", GENE", _GJ22_UNITS, "text")
#: Averaging window of the test-5 means, t v_th,i / a.
GJ22_TEST5_WINDOW = (1500.0, 1900.0)

_XC06 = "Xiao and Catto, Phys. Plasmas 13, 102311 (2006), Eqs. (14)-(16), p. 102311-3"
_XC06_UNITS = "dimensionless; Theta = c1 eps^(3/2) + c2 eps^2 + c3 eps^(5/2) - c4 eps^(5/2) (k rho_p)^2"
#: Residual zonal level 1/(1 + q^2 Theta / eps^2), Theta from the four coefficients below.
XC06_THETA_C1 = Published(
    1.6, _XC06 + ", coefficient of eps^(3/2)", _XC06_UNITS, "equation"
)
XC06_THETA_C2 = Published(
    0.5, _XC06 + ", coefficient of eps^2 (printed 1/2)", _XC06_UNITS, "equation"
)
XC06_THETA_C3 = Published(
    0.36, _XC06 + ", coefficient of eps^(5/2)", _XC06_UNITS, "equation"
)
XC06_THETA_C4 = Published(
    2.44,
    _XC06 + ", coefficient of eps^(5/2) (k rho_p)^2 (subtracted)",
    _XC06_UNITS,
    "equation",
)

#: Collisional decay time of the poloidal flow, tau = 1.5 tau_ii eps (the "1.5").
HR99_DECAY_COEFFICIENT = Published(
    1.5,
    "Hinton and Rosenbluth, Plasma Phys. Control. Fusion 41, A653 (1999), Eq. (33) and the sentence below it",
    "dimensionless; tau in units of tau_ii times the inverse aspect ratio eps",
    "equation",
)


def theta_xc06(eps: float, k_rho_p: float) -> float:
    """Theta of Xiao and Catto (2006), Eq. (14), from the published coefficients."""
    return (
        XC06_THETA_C1.value * eps**1.5
        + XC06_THETA_C2.value * eps**2
        + XC06_THETA_C3.value * eps**2.5
        - XC06_THETA_C4.value * eps**2.5 * k_rho_p**2
    )


def all_published() -> dict[str, Published]:
    """Every constant above under a unique key, for tests that sweep them."""
    out: dict[str, Published] = {}
    for name in ("GX24_TABLE1_QI", "GX24_TABLE2_QI", "GX24_TABLE2_QE"):
        for key, p in globals()[name].items():
            out[f"{name}{key}"] = p
    for name, p in globals().items():
        if isinstance(p, Published):
            out[name] = p
    return out
