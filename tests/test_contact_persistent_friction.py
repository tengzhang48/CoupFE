"""The friction state of DeformableBarrierContact2D is carried across steps.

A held contact keeps its friction force when the motion stops. Both laws carry their state (the
default "coulomb_kt" the committed force, "coulomb" the elastic slip); the option ``friction_persistent`` that once
selected this was removed and now raises, and so was the per-step mode it switched off (it forgot the force the
moment motion stopped)."""
from __future__ import annotations

import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D

DHAT = 0.04
CAP = 0.5 * 1.0e3 * (0.5 * DHAT) ** 2                 # mu*lam_n of the pressed secondary


def _held_friction_force(law_kw, n=5):
    """Hold a sub-cap tangential displacement of a pressed secondary for n steps; return |friction force| per step."""
    nodes = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.5 * DHAT]], dtype=float)   # edge 0-1, secondary 2
    op = DeformableBarrierContact2D(nodes, [2], [[0, 1]], dof_per_node=2, dhat=DHAT, kappa=1.0e3, mu=0.5,
                                    **law_kw)
    U = np.zeros(6)
    U[2 * 2] = 0.5 * CAP / 1.0e3                      # hold the secondary at a sub-cap (sticking) +x
    forces = []
    for _ in range(n):
        R = op.residual(U, None, 0.0, 0.0)
        fx = float(np.sum(R.values[R.gdofs == 2 * 2])) if len(R.gdofs) else 0.0   # secondary-x = friction
        forces.append(abs(fx))
        op.commit(U, None, 0.0, 0.0)                  # no motion between steps (displacement held)
    return np.array(forces)


@pytest.mark.parametrize("law_kw", [dict(friction_kt=1.0e3),
                                    dict(friction_law="coulomb", friction_eps=CAP / 1.0e3)])
def test_a_held_contact_keeps_its_friction_force(law_kw):
    f = _held_friction_force(law_kw)
    assert f[0] == pytest.approx(0.5 * CAP, rel=1e-9)  # k_t (or mu*lam_n/eps) times the held slip
    assert np.allclose(f, f[0], rtol=1e-12)            # held across every step


def test_friction_persistent_was_removed():
    for value in (True, False):
        with pytest.raises(ValueError, match="removed"):
            _held_friction_force(dict(friction_kt=1.0e3, friction_persistent=value))
