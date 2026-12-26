"""Contacts entering a concave seam during a solve keep their first feature."""

import numpy as np
import pytest

from coupfe import InertiaOperator, solve_dynamics
from coupfe.operators import contact3d
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import DeformableBarrierContact2D


class _DownwardLoad:
    def __init__(self, dim):
        self.dofs = np.array([dim - 1])

    def residual(self, U, state, t, dt):
        return Residual(self.dofs, np.ones(1))

    def tangent(self, U, state, t, dt):
        return Tangent(np.empty(0, int), np.empty(0, int), np.empty(0))

    def commit(self, U, state, t, dt):
        return state


@pytest.fixture(params=[(2, "numpy"), (3, "numpy"), (3, "numba")], ids=["2d", "3d-numpy", "3d-numba"])
def backend(request, monkeypatch):
    dim, kernels = request.param
    if kernels == "numba" and not contact3d._HAS_NUMBA:
        pytest.skip("Numba contact unavailable")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", kernels == "numba")
    return dim, DeformableBarrierContact2D if dim == 2 else contact3d.DeformableBarrierContact3D


def _valley(backend, x0, mu):
    dim, cls = backend
    if dim == 2:
        X = np.array([[x0, .35], [-1., .25], [0., 0.], [1., .25]])
        surface = ([[1, 2], [2, 3]],)
        policy = dict(freeze_pairing=True)
    else:
        X = np.array([[x0, 0., .35], [0., -1., 0.], [0., 1., 0.],
                      [-1., 0., .25], [1., 0., .25]])
        surface = ([[1, 2, 3], [1, 4, 2]], np.empty((0, 2), int))
        policy = dict(pairing="freeze")
    op = cls(X, [0], *surface, dof_per_node=dim, dhat=.2, kappa=100.,
             mu=mu, friction_kt=3., **policy)
    return X, op


@pytest.mark.parametrize("x0", [-.01, -1e-9, 0.], ids=["off-seam", "near-seam", "on-seam"])
@pytest.mark.parametrize("mu", [0., .3], ids=["frictionless", "frictional"])
def test_contact_entering_at_seam_converges_and_ignores_diagnostics(backend, x0, mu):
    dim = backend[0]

    def run(diagnostics):
        X, op = _valley(backend, x0, mu)
        ndof = X.size
        bc = {i: 0.0 for i in range(dim, ndof)}
        mass = np.zeros(ndof)
        mass[:dim] = 1.0
        ops = [InertiaOperator(mass, ndof, damping=4.), _DownwardLoad(dim), op]

        def evaluate(U):
            op.residual(U, None, 0., .1)
            op.tangent(U, None, 0., .1)

        U = np.zeros(ndof)
        trial = U.copy()
        trial[0] = .02 - x0
        trial[dim - 1] = .1 - X[0, -1]
        trajectory, iterations = [], []
        for _ in range(40):
            if diagnostics:
                # The trial is always in band on the right side, even when the
                # actual node is still outside the band or entering from the left.
                evaluate(trial)
                evaluate(U)
            U, info = solve_dynamics(ops, U, ndof, bc, dt=.1, n_steps=1, max_halvings=0, maxit=60)
            trajectory.append(U.copy())
            iterations.append(info["total_newton"])
        return np.asarray(trajectory), iterations

    clean, clean_iterations = run(False)
    queried, queried_iterations = run(True)
    assert .09 < .35 + clean[-1, dim - 1] < .12
    np.testing.assert_array_equal(clean.view(np.uint64), queried.view(np.uint64))
    assert clean_iterations == queried_iterations


@pytest.mark.parametrize("reset", ["next-solve", "failed-solve", "checkpoint"])
def test_step_entry_assignment_is_temporary(backend, reset):
    dim = backend[0]
    X, op = _valley(backend, 0., .3)
    checkpoint = op.friction_state()
    right = np.zeros(X.size)
    right[0], right[dim - 1] = .02, -.25
    left = right.copy()
    left[0] = -.02
    right_node = len(X) - 1
    left_node = 1 if dim == 2 else 3

    def assert_face(U, node):
        dofs = op.residual(U, None, 0., .1).gdofs
        assert np.any(np.asarray(dofs) // dim == node)

    snapshot = op.step_state()
    assert_face(right, right_node)
    assert_face(left, right_node)  # both features still have interior feet in band
    if reset == "failed-solve":
        op.restore_step_state(snapshot)
    elif reset == "checkpoint":
        op.set_friction_state(checkpoint)
    else:
        op.step_state()
    assert_face(left, left_node)
    if reset != "next-solve":
        assert_face(right, right_node)  # evaluations outside the solve stay live
        assert_face(left, left_node)
