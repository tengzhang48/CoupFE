"""Affine finite-element equilibria with contact forces known from the applied stress."""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from coupfe.assembly.assemble import assemble_residual, newton_solve
from coupfe.materials import NeoHookean, _build
from coupfe.mesh import KernelMeshView
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import MovingHalfSpace, RigidBarrierContact
from coupfe.operators.contact3d import DeformableBarrierContact3D
from coupfe.operators.element_group import ElementGroup
from coupfe.runtime.compiled_element import CompiledElement


pytestmark = pytest.mark.skipif(shutil.which("gfortran") is None, reason="requires gfortran")
G = 50.0
GAP0, GAP = 0.15, 0.1
MU = 0.3
STRETCH = (np.hypot(2, 1 / G) - 1 / G) / 2  # G*(stretch - 1/stretch) = -1 N/mm²
LAWS = ("coulomb_kt", "coulomb")
U_TOL, FORCE_TOL = 2e-10, 2e-9


class _DeadLoad:
    def __init__(self, load):
        self.load = load.ravel()
        self.gd = np.nonzero(self.load)[0]

    def residual(self, U, state, t, dt):
        return Residual(self.gd, -self.load[self.gd])

    def tangent(self, U, state, t, dt):
        empty = np.empty(0, dtype=int)
        return Tangent(empty, empty, np.empty(0))

    def commit(self, U, state, t, dt):
        return state


def _law_options(law):
    return dict(friction_kt=15.0) if law == "coulomb_kt" else dict(friction_law=law, friction_eps=0.02)


def _advance(group, contact, X, U, t, bottom_shift, shear):
    dim = X.shape[1]
    n_block = 2**dim
    n_bottom = n_block // 2
    F = np.eye(dim)
    F[:-1, -1] = shear
    F[-1, -1] = STRETCH
    # Analytical PK1 stress at lambda=0. Each bottom node supports 1 mm² of reference area
    # (unit depth in 2D). Each side node supports 1/2 of that area.
    P = G * (F - np.linalg.inv(F).T)
    applied = np.zeros_like(X)
    for axis in range(dim - 1):
        side = X[:n_block, axis]
        applied[:n_block] += 0.5 * side[:, None] * P[:, axis]

    exact = np.zeros_like(X)
    exact[:n_block] = np.r_[bottom_shift, GAP - GAP0] + (X[:n_block, -1:] - GAP0) * (F - np.eye(dim))[:, -1]
    fixed = dict(enumerate(exact[n_bottom:].ravel(), start=n_bottom * dim))
    U, _, nit = newton_solve([group, contact, _DeadLoad(applied)], U, None, U.size, fixed,
                             t=t, dt=1.0, rtol=1e-11, atol=1e-12, maxit=30)
    R, _ = assemble_residual([contact], U, None, t, 1.0, U.size)
    contact_force = R.reshape(X.shape)
    u_error = np.max(np.abs(U.reshape(X.shape) - exact))
    force_error = np.max(np.abs(contact_force[:n_bottom] - P[:, -1]))
    assert u_error <= U_TOL
    assert force_error <= FORCE_TOL
    return U, contact_force


@pytest.mark.parametrize("law", LAWS)
def test_quad4_block_slides_on_a_moving_conveyor(law):
    X = np.array([[-1, GAP0], [1, GAP0], [1, GAP0 + 1], [-1, GAP0 + 1]])
    view = KernelMeshView(X, np.arange(4)[None, :], dof_per_node=2)
    group = NeoHookean(G, 2 * G / 3).element_group(view, None, (0, 1))
    belt = MovingHalfSpace(lambda t: [0.1 * max(t - 1, 0), 0], [0, 1], max_acceleration=0.0)
    contact = RigidBarrierContact(X, [0, 1], belt, dof_per_node=2, dhat=0.2, kappa=100.0, mu=MU,
                                  **_law_options(law))
    U, _ = _advance(group, contact, X, np.zeros(X.size), 1, [0.0], [0.0])
    U0 = U.copy()
    U, R = _advance(group, contact, X, U, 2, [MU / G], [-MU / G])
    slip = (U - U0).reshape(X.shape)[:2, 0] - 0.1
    work = -R[:2, 0] @ slip
    assert work == pytest.approx(-0.0564, abs=FORCE_TOL, rel=0)


@pytest.mark.parametrize("law", LAWS)
def test_hex8_four_nodes_slide_at_cap_and_restart_before_reversal(law):
    plane = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    block = np.vstack([np.column_stack([plane, np.full(4, z)]) for z in (GAP0, GAP0 + 1)])
    X = np.vstack([block, [[-5, -5, 0], [7, -4, 0], [-3, 8, 0]]])
    view = KernelMeshView(block, np.arange(8)[None, :], dof_per_node=3)
    path = Path(__file__).resolve().parents[1] / "coupfe/runtime/elements/neo_hookean_hex8_fbar.for"
    element = CompiledElement(_build(path, "contact_equilibrium_hex8"), props=(G, 0.0), dof_per_node=3,
                              n_svars=0, mcrd=3, n_elem=1)
    group = ElementGroup.from_view(view, element, comps=(0, 1, 2))

    def make():
        return DeformableBarrierContact3D(X, np.arange(4), [[8, 9, 10]], np.empty((0, 2), dtype=int),
                                          dhat=0.2, kappa=100.0, mu=MU, **_law_options(law))

    direction = np.array([0.6, 0.8])
    shear = direction * MU / G
    contact = make()
    U, _ = _advance(group, contact, X, np.zeros(X.size), 1, [0, 0], [0, 0])
    U, _ = _advance(group, contact, X, U, 2, 0.08 * direction, shear)
    saved = pickle.dumps((U, contact.friction_state()), protocol=5)
    U, R = _advance(group, contact, X, U, 3, 0.16 * direction, shear)
    U, R_reverse = _advance(group, contact, X, U, 4, 0.09 * direction, -shear)

    resumed = make()
    Ur, checkpoint = pickle.loads(saved)
    resumed.set_friction_state(checkpoint)
    Ur, Rr = _advance(group, resumed, X, Ur, 3, 0.16 * direction, shear)
    Ur, Rr_reverse = _advance(group, resumed, X, Ur, 4, 0.09 * direction, -shear)
    np.testing.assert_array_equal(Rr, R)
    np.testing.assert_array_equal(Rr_reverse, R_reverse)
    np.testing.assert_array_equal(Ur, U)
    np.testing.assert_allclose(R_reverse.sum(axis=0), 0, atol=FORCE_TOL, rtol=0)
    # Record the finite-gap couple from the actual nodal contact forces.
    moment = np.cross(X + U.reshape(X.shape), -R_reverse).sum(axis=0)
