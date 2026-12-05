"""Butcher-tableau consistency of every shipped Runge-Kutta and additive IMEX scheme.

stella's RK6-4 weights did not sum to one (stella commit 1b362dc; its test 3e checks every
tableau). The conditions are those of an additive Runge-Kutta method (Kennedy and Carpenter,
Appl. Numer. Math. 44, 139 (2003), Sec. 2): shared nodes ``c = A_E 1 = A_I 1``; and for every
weight vector ``b`` and every stage matrix ``A`` of the pair, ``b.1 = 1``, ``b.c = 1/2``,
``b.c^2 = 1/3``, ``b.A c = 1/6`` (third order); the embedded weights are second order.
"""

from __future__ import annotations

import numpy as np
import pytest
from solvax.ode import RK4_2

from gkx.solvers.nonlinear.imex import ARS_TABLEAUX
from gkx.solvers.nonlinear.lawson import _HEUN3

# ARS(3,4,3) is shipped with the 10-digit coefficients of Ascher, Ruuth and Spiteri (1997).
TOL = {"imex-ars3": 1e-9, "imex-ark3": 1e-14}


def _square(rows, n):
    out = np.zeros((n, n))
    for i, row in enumerate(rows):
        out[i, : len(row)] = row
    return out


@pytest.mark.parametrize("scheme", sorted(ARS_TABLEAUX))
def test_imex_tableau_is_consistent_and_third_order(scheme):
    a_exp, a_imp, b_exp, b_imp, b_hat = ARS_TABLEAUX[scheme]
    ae, ai = np.array(a_exp, float), np.array(a_imp, float)
    tol = TOL[scheme]
    c = ai.sum(axis=1)
    assert np.allclose(ae.sum(axis=1), c, atol=tol, rtol=0)
    assert np.allclose(np.triu(ae), 0.0)  # explicit part is explicit
    assert np.allclose(np.triu(ai, 1), 0.0)  # implicit part is diagonally implicit
    for b in (np.array(b_exp, float), np.array(b_imp, float)):
        assert b.sum() == pytest.approx(1.0, abs=tol)
        assert b @ c == pytest.approx(0.5, abs=tol)
        assert b @ c**2 == pytest.approx(1 / 3, abs=tol)
        for a in (ae, ai):
            assert b @ a @ c == pytest.approx(1 / 6, abs=tol)
    if b_hat is not None:
        bh = np.array(b_hat, float)
        assert bh.sum() == pytest.approx(1.0, abs=tol)
        assert bh @ c == pytest.approx(0.5, abs=tol)
        assert abs(bh @ c**2 - 1 / 3) > 1e-3  # a genuine lower-order pair


@pytest.mark.parametrize(("pair", "order"), [(RK4_2, 4), (_HEUN3, 3)])
def test_explicit_tableau_is_consistent(pair, order):
    n = len(pair.b)
    a = _square(((),) + tuple(pair.a), n)
    b, c = np.array(pair.b), np.array(pair.c)
    assert np.allclose(a.sum(axis=1), c)
    conditions = [b.sum() - 1, b @ c - 1 / 2, b @ c**2 - 1 / 3, b @ a @ c - 1 / 6]
    if order == 4:
        conditions += [b @ c**3 - 1 / 4, (b * c) @ a @ c - 1 / 8,
                       b @ a @ c**2 - 1 / 12, b @ a @ a @ c - 1 / 24]  # fmt: skip
    assert np.allclose(conditions, 0.0, atol=1e-14)
    assert np.sum(pair.e) == pytest.approx(0.0, abs=1e-14)  # error weights b - b_hat
