"""Inter-step diagnostics must leave the trajectory bit for bit unchanged."""

import numpy as np
import pytest

from coupfe import InertiaOperator, solve_dynamics
from coupfe.operators import contact3d
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import DeformableBarrierContact2D


class _Load:
    def __init__(self, dof):
        self.dof = np.array([dof])

    def residual(self, U, state, t, dt):
        return Residual(self.dof, np.array([1.0]))

    def tangent(self, U, state, t, dt):
        return Tangent(np.empty(0, int), np.empty(0, int), np.empty(0))

    def commit(self, U, state, t, dt):
        return state


@pytest.mark.parametrize("backend,dim", [
    ("numpy", 2), ("numpy", 3), ("numba", 3),
])
@pytest.mark.parametrize("mu", [0.0, 0.3])
def test_diagnostics_between_steps_do_not_change_the_trajectory(monkeypatch, backend, dim, mu):
    # Both sides of this shallow valley have interior projections at x=±0.01.
    # Move the prescribed x across the seam while the normal DOF stays free.
    if dim == 2:
        X = np.array([[-.01, .1], [-1., .25], [0., 0.], [1., .25]])
        surface = ([[1, 2], [2, 3]],)
        policy = dict(freeze_pairing=True)
    else:
        X = np.array([[-.01, 0., .1], [0., -1., 0.], [0., 1., 0.],
                      [-1., 0., .25], [1., 0., .25]])
        surface = ([[1, 2, 3], [1, 4, 2]], np.empty((0, 2), int))
        policy = dict(pairing="freeze")
    ndof = X.size
    fixed = {i: 0.0 for i in range(ndof) if i != dim - 1}
    load = np.zeros(ndof)
    load[dim - 1] = -1.0
    contact_kw = dict(dof_per_node=dim, dhat=.2, kappa=100., mu=mu, friction_kt=3., **policy)

    if backend == "numba" and not contact3d._HAS_NUMBA:
        pytest.skip("Numba contact unavailable")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", backend == "numba")
    cls = DeformableBarrierContact2D if dim == 2 else contact3d.DeformableBarrierContact3D

    def build():
        op = cls(X, [0], *surface, **contact_kw)
        inertia = InertiaOperator(np.ones(ndof), ndof)

        def advance(U, bc):
            return solve_dynamics([inertia, _Load(dim - 1), op], U, ndof, bc,
                                  dt=.1, n_steps=1, max_halvings=0)

        def evaluate(U):
            op.residual(U, None, 0., .1)
            op.tangent(U, None, 0., .1)

        return advance, evaluate, np.zeros(ndof), np.asarray

    def run(diagnostics):
        advance, evaluate, U, to_host = build()
        trajectory, iterations = [], []
        for x in (0., .02, 0., .02):
            U, info = advance(U, fixed | {0: x})
            trajectory.append(to_host(U).copy())
            iterations.append(info["total_newton"])
            if diagnostics:
                evaluate(U)
        return np.asarray(trajectory), iterations

    plain, plain_iterations = run(False)
    queried, queried_iterations = run(True)
    assert np.ptp(plain[:, dim - 1]) > 1e-4
    np.testing.assert_array_equal(plain.view(np.uint64), queried.view(np.uint64))
    assert plain_iterations == queried_iterations
