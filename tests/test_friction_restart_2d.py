"""A frictional run restarted from a checkpoint continues exactly.

A saved displacement field alone is not enough: a new contact operator committed at the restart state counts the whole
motion since the reference as one slip step. friction_state()/set_friction_state() carry the state across the restart.
"""
import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e9, 0.3, 1.0e-4
GAP1 = DHAT - (1.0 / KAPPA) ** 0.5
X = np.array([[0.999, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])     # node near the shared vertex at x = 1
EDGES = [[1, 2], [2, 3]]
PATH = ([0.3 * EPS * k for k in range(1, 4)]                            # stick
        + [0.9 * EPS + 0.4e-3 * k for k in range(1, 9)]                 # slide across the vertex
        + [0.9 * EPS + 3.2e-3 - 0.2 * EPS * k for k in range(1, 9)])    # reverse back through stick


LAWS = {"coulomb_kt": dict(friction_kt=MU * 1.0 / EPS),        # the default law
        "coulomb": dict(friction_law="coulomb", friction_eps=EPS)}


def _op(law="coulomb_kt"):
    kw = dict(dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU, **LAWS[law])
    op = DeformableBarrierContact2D(X, [0], EDGES, **kw)

    def fx(U):
        r = op.residual(U, None, 0.0, 1.0)
        return float(sum(v for d, v in zip(r.gdofs, r.values) if d == 0))
    return op, fx, lambda U: op.commit(U, None, 0.0, 1.0)


@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
def test_restart_with_the_friction_state_continues_exactly(law):
    k0 = 14                               # inside the reversal: true elastic slip 0.4 eps
    op1, fx1, commit1 = _op(law)
    U = np.zeros(8)
    commit1(U)
    forces, saved = [], None
    for k, x in enumerate(PATH, start=1):
        U[0] = x
        forces.append(fx1(U))
        commit1(U)
        if k == k0:
            saved, U_saved = op1.friction_state(), U.copy()
    op2, fx2, commit2 = _op(law)
    op2.set_friction_state(saved)
    U = U_saved.copy()
    again = []
    for x in PATH[k0:]:
        U[0] = x
        again.append(fx2(U))
        commit2(U)
    assert np.abs(np.array(again) - np.array(forces[k0:])).max() < 1e-12
    # the old restart (commit a new operator at the restart state) is wrong in the next step
    op3, fx3, commit3 = _op(law)
    commit3(U_saved)
    U = U_saved.copy()
    U[0] = PATH[k0]
    assert abs(fx3(U) - forces[k0]) > 0.1 * MU


def test_a_state_of_the_wrong_size_is_refused():
    op, _fx, _c = _op()
    st = op.friction_state()
    st["uel"] = np.zeros(3)
    with pytest.raises(ValueError, match="uel"):
        op.set_friction_state(st)
