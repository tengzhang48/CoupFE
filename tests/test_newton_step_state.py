"""Frozen contact snapshots survive failed Newton attempts and are replaced at commit."""
import numpy as np
import pytest

from coupfe.assembly.assemble import NewtonFailure, newton_solve
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import DeformableBarrierContact2D, DeformableContact2D
from coupfe.operators.contact3d import DeformableBarrierContact3D


class Spring:
    """k·u on the given DOFs, pulled by a constant force f (a smooth bulk stand-in)."""

    def __init__(self, dofs, k, f):
        self.d = np.asarray(dofs, int); self.k = float(k); self.f = np.asarray(f, float)

    def residual(self, U, state, t, dt):
        return Residual(self.d, self.k * np.asarray(U)[self.d] - self.f)

    def tangent(self, U, state, t, dt):
        return Tangent(self.d, self.d, np.full(len(self.d), self.k))

    def commit(self, U, state, t, dt):
        return state


def _scene():
    # primary edge (0)-(1) on y = 0, body below; secondary node 2 inside the barrier band
    X = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.05]])
    op = DeformableBarrierContact2D(X, [2], [[0, 1]], dof_per_node=2, comps=(0, 1),
                                    dhat=0.1, kappa=10.0, freeze_pairing=True)
    spring = Spring([4, 5], k=1.0, f=[0.0, -0.05])         # pushes node 2 toward the edge (within the barrier's capacity)
    bc = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}                   # edge nodes held
    return X, op, [spring, op], bc


@pytest.mark.parametrize("policy", ["raise", "return"])
def test_failed_solve_restores_the_step_start_pairing(policy):
    X, op, ops, bc = _scene()
    before = op.step_state()
    if policy == "raise":
        with pytest.raises(NewtonFailure):
            newton_solve(ops, np.zeros(6), None, 6, bc, maxit=1)
    else:
        *_, info = newton_solve(ops, np.zeros(6), None, 6, bc, maxit=1, on_failure="return",
                                return_info=True)
        assert not info.committed
    assert op.step_state() == before
    retried, _, _ = newton_solve(ops, np.zeros(6), None, 6, bc)
    _, _, clean_ops, _ = _scene()
    clean, _, _ = newton_solve(clean_ops, np.zeros(6), None, 6, bc)
    np.testing.assert_array_equal(retried.view(np.uint64), clean.view(np.uint64))


def test_converged_solve_commits_and_seeds_the_pairing():
    X, op, ops, bc = _scene()
    U, _, nit = newton_solve(ops, np.zeros(6), None, 6, bc, maxit=60, rtol=1e-12, atol=1e-12)
    assert op.step_state() == {0: [(0, 2, 0, 1)]}
    assert U[5] < 0.0 and X[2, 1] + U[5] > 0.0              # pushed toward the edge, not through


def test_step_state_copies_do_not_alias():
    X2 = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.05]])
    pen = DeformableContact2D(X2, [2], [[0, 1]], dof_per_node=2, freeze_pairing=True)
    pen._frozen = {2: 0}
    s = pen.step_state(); pen._frozen[2] = 7; pen.restore_step_state(s)
    assert pen._frozen == {2: 0}
    bar = DeformableBarrierContact2D(X2, [2], [[0, 1]], dof_per_node=2, dhat=0.1,
                                     freeze_pairing=True)
    bar._frozen_topo = {0: [(0, 2, 0, 1)]}
    s = bar.step_state(); bar._frozen_topo[0].append((9, 9, 9, 9)); bar.restore_step_state(s)
    assert bar._frozen_topo == {0: [(0, 2, 0, 1)]}
    bar._frozen_topo = None
    assert bar.step_state() == {0: [(0, 2, 0, 1)]}
    X3 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0.2, 0.2, 0.05]], float)
    b3 = DeformableBarrierContact3D(X3, [3], np.array([[0, 1, 2]]), np.array([[0, 1], [1, 2], [2, 0]]),
                                    dhat=0.1, kappa=10.0, freeze_pairing=True)
    b3._frozen_pairs = {3: 0}
    s = b3.step_state(); b3._frozen_pairs[3] = 5; b3.restore_step_state(s)
    assert b3._frozen_pairs == {3: 0}
