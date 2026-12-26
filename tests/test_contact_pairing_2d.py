"""Step-frozen 2D pairing: the default, the hand-over at an edge crossing, and restart."""

import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D


LAWS = {
    "coulomb_kt": dict(friction_kt=3.0),
    "coulomb": dict(friction_law="coulomb", friction_eps=0.1),
}
NODES = np.array([[0.98, 0.1], [0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
EDGES = [[1, 2], [2, 3]]


def _pairs(op, U):
    out = op.residual(U, None, 0.0, 1.0)
    return np.asarray(out.gdofs), np.asarray(out.values)


def _commit(op, U):
    op.commit(U, None, 0.0, 1.0)


@pytest.mark.parametrize("mu", [0.0, 0.3])
@pytest.mark.parametrize(
    "options, frozen_with_mu", [({}, True), ({"freeze_pairing": False}, False)])
def test_pairing_default_and_opt_out(mu, options, frozen_with_mu):
    op = DeformableBarrierContact2D(NODES, [0], EDGES, dof_per_node=2, mu=mu, friction_kt=3.0, **options)
    assert op.freeze_pairing is (mu > 0.0 and frozen_with_mu)


@pytest.mark.parametrize("law", LAWS)
def test_default_hands_off_at_crossing_and_transfers_stick_history(law):
    op = DeformableBarrierContact2D(NODES, [0], EDGES, dof_per_node=2, dhat=0.2, kappa=100.0, mu=0.3, **LAWS[law])
    u = np.zeros(NODES.size)
    u[0] = 0.015
    _, residual = _pairs(op, u)
    assert residual[:2] == pytest.approx([0.045, -1.0], abs=2e-13)
    _commit(op, u)

    # Freeze at the step start. The new edge is directly beneath the node
    # after crossing, so the gap is still 0.1 and the stick slope is still 3.
    _pairs(op, u)
    u[0] = 0.04
    dofs, residual = _pairs(op, u)
    np.testing.assert_array_equal(dofs // 2, [0, 0, 2, 2, 3, 3])
    assert residual[:2] == pytest.approx([3.0 * (0.015 + 0.025), -1.0], abs=2e-13)

    # A rejected crossing trial leaves the initial edge and stick state usable.
    u[0] = 0.015
    dofs, residual = _pairs(op, u)
    np.testing.assert_array_equal(dofs // 2, [0, 0, 1, 1, 2, 2])
    assert residual[:2] == pytest.approx([0.045, -1.0], abs=2e-13)
    u[0] = 0.04
    _commit(op, u)

    np.testing.assert_array_equal(op.friction_state()["ab_commit"], [[2, 3]])
    dofs, residual = _pairs(op, u)
    np.testing.assert_array_equal(dofs // 2, [0, 0, 2, 2, 3, 3])
    assert residual[:2] == pytest.approx([0.12, -1.0], abs=2e-13)
    u[0] += 0.015
    _, residual = _pairs(op, u)
    assert residual[:2] == pytest.approx([0.165, -1.0], abs=2e-13)


def test_restoring_a_checkpoint_discards_trial_pairing():
    X = np.array([[-0.04, 0.1], [-1., 0.5], [0., 0.], [1., 0.5]])
    options = dict(dof_per_node=2, dhat=0.2, kappa=100., mu=0.3, friction_kt=3.)
    resumed = DeformableBarrierContact2D(X, [0], EDGES, **options)
    state = DeformableBarrierContact2D(X, [0], EDGES, **options).friction_state()
    U = np.zeros(X.size)
    trial = U.copy()
    trial[0] = 0.08  # the other face is closest, but both have in-band interior projections
    _commit(resumed, trial)
    dofs, _ = _pairs(resumed, trial)
    np.testing.assert_array_equal(dofs[2:] // 2, [2, 2, 3, 3])
    resumed.set_friction_state(state)
    dofs, residual = _pairs(resumed, U)
    normal = np.array([0.5, 1.]) / np.sqrt(1.25)
    gap = 0.08 / np.sqrt(1.25)
    np.testing.assert_allclose(residual[:2], -100. * (0.2 - gap)**2 * normal, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(dofs[2:] // 2, [1, 1, 2, 2])
    # Both feet are in band at the trial geometry. A restart must retain
    # the committed left edge even though the right edge is closer.
    dofs, _ = _pairs(resumed, trial)
    np.testing.assert_array_equal(dofs[2:] // 2, [1, 1, 2, 2])
    resumed.restore_step_state(None)
    dofs, _ = _pairs(resumed, trial)
    np.testing.assert_array_equal(dofs[2:] // 2, [1, 1, 2, 2])


def test_invalid_checkpoint_leaves_the_committed_position_unchanged():
    op = DeformableBarrierContact2D(NODES, [0], EDGES, dof_per_node=2, dhat=0.2, mu=0.3, friction_kt=3.)
    state = op.friction_state()
    invalid = dict(state, x0=state["x0"] + 0.01, ft=np.array(["invalid"]))
    with pytest.raises((ValueError, TypeError)):
        op.set_friction_state(invalid)
    np.testing.assert_array_equal(op.friction_state()["x0"], state["x0"])
