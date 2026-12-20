"""Deck-relative file overrides and field-line length checks for a runtime case."""

from __future__ import annotations

import dataclasses
import os
import warnings
from pathlib import Path
from typing import Any


def anchor_case_paths(case: Any, source_dir: str | None) -> Any:
    """Resolve relative file overrides against the deck directory."""

    if source_dir is None:
        return case

    def anchor(value: str | None) -> str | None:
        if not value:
            return value
        path = Path(os.path.expanduser(os.path.expandvars(value)))
        if "$" in str(path) or path.is_absolute():
            return value
        return str((Path(source_dir) / path).resolve())

    geometry, init = case.geometry, case.init
    return dataclasses.replace(
        case,
        geometry=dataclasses.replace(
            geometry,
            vmec_file=anchor(geometry.vmec_file),
            geometry_file=anchor(geometry.geometry_file),
        ),
        init=dataclasses.replace(init, init_file=anchor(init.init_file)),
    )


def field_line_errors(case: Any) -> list[str]:
    """Reject a VMEC deck whose ``nperiod`` disagrees with ``geometry.npol``."""

    npol, nperiod = case.geometry.npol, case.grid.nperiod
    if (
        case.geometry.model not in {"vmec", "desc", "gvec"}
        or npol is None
        or nperiod is None
    ):
        return []
    if 2 * nperiod - 1 == npol:
        return []
    return [
        f"grid.nperiod = {nperiod} is ignored for model = 'vmec'; the field-line "
        f"length is geometry.npol = {npol:g}: set geometry.npol and drop grid.nperiod"
    ]


def warn_short_field_line(case: Any) -> None:
    """Warn below npol = 3 (VMEC) or nperiod = 2 (analytic geometry), and on a VMEC
    line with fewer than 16 points per poloidal turn."""

    model, npol, nperiod = case.geometry.model, case.geometry.npol, case.grid.nperiod
    if model in {"vmec", "desc", "gvec"}:
        if npol is None and nperiod is not None:
            npol = 2 * nperiod - 1
        detail = None if npol is None or npol >= 3 else f"geometry.npol = {npol:g}"
        ntheta = case.grid.ntheta
        if npol and ntheta and ntheta < 16 * npol:
            warnings.warn(
                f"{ntheta} points over {npol:g} turns is {ntheta / npol:.0f} per turn; "
                f"use ntheta >= 48 npol = {48 * npol:.0f} for a converged run "
                "(grid.ntheta counts the points of the whole VMEC line)",
                RuntimeWarning,
                stacklevel=3,
            )
    elif model not in {"imported-netcdf", "mirror"}:  # a mirror cell is periodic
        detail = (
            None if nperiod is None or nperiod >= 2 else f"grid.nperiod = {nperiod}"
        )
    else:
        detail = None
    if detail:
        warnings.warn(
            f"short field line ({detail}): growth rates and fluxes are not converged "
            "below npol = 3 (VMEC) or nperiod = 2 (analytic); repeat at a longer "
            "line and compare",
            RuntimeWarning,
            stacklevel=3,
        )


class ResolutionWarning(RuntimeWarning):
    """A run whose velocity or field-line resolution is below the stated minimum.

    A subclass of ``RuntimeWarning``, so ``-W error::RuntimeWarning`` still sees it and
    ``-W "ignore::gkx.case_paths.ResolutionWarning"`` silences it alone.
    """


class MaskedHypercollisionWarning(RuntimeWarning):
    """``|k_z|`` hypercollisions requested at ``n_hermite <= 3``, where they damp no moment.

    Not a ``ResolutionWarning``: a run below the minimum still raises that one once.
    """


def resolution_shortfalls(
    *,
    Nl: int,
    Nm: int,
    Nz: int,
    moments: Any = None,
    nodal: bool = False,
) -> tuple[str, ...]:
    """Name every resolution key below its minimum, with the value and the reason.

    ``(Nl, Nm) = (2, 4)`` and ``Nz = 8`` are the smallest counts that keep the
    Laguerre and Hermite couplings of the ITG drive and the parallel streaming
    resolved; ``(1, 1)`` gives gamma ~ 0 where the converged value is 0.095, and
    ``Nz = 2`` moves it by about 6%. ``moments`` is ``LinearParams.moments`` (a
    species keeps its own counts); ``nodal`` skips the Laguerre minimum, because
    the Laguerre axis then holds mu-grid nodes and the coupling argument does not apply.
    """

    counts = [(Nl, Nm)] if not moments else [(a or Nl, b or Nm) for a, b, _ in moments]
    found = []
    for index, (nl, nm) in enumerate(counts):
        where = "[run]" if not moments else f"[[species]] {index + 1}"
        if nl < 2 and not nodal:
            found.append(
                f"{where} Nl = {nl} < 2 (the Laguerre coupling of ITG needs 2)"
            )
        if nm < 4:
            found.append(f"{where} Nm = {nm} < 4 (the Hermite coupling of ITG needs 4)")
    if Nz < 8:
        found.append(
            f"the field line has {Nz} points < 8 (grid.Nz, or ntheta * (2 nperiod - 1) "
            "when ntheta is set; fewer points shift gamma by several percent)"
        )
    return tuple(found)


def warn_resolution_shortfalls(found: tuple[str, ...], *, stacklevel: int = 2) -> None:
    """Emit one ``ResolutionWarning`` for the keys ``resolution_shortfalls`` named."""

    if found:
        warnings.warn(
            "resolution below the minimum: " + "; ".join(found) + "; growth rates and "
            "fluxes are not converged, repeat at a finer grid and compare",
            ResolutionWarning,
            stacklevel=stacklevel + 1,
        )


def warn_below_minimum_resolution(**counts: Any) -> None:
    """Warn once for a run at ``resolution_shortfalls(**counts)``; silent at or above."""

    warn_resolution_shortfalls(resolution_shortfalls(**counts), stacklevel=2)
