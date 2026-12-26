"""The signed-gap check of the MPI example programs; no PETSc or MPI needed."""

import numpy as np
import pytest

from examples.mpi_smoke.gates import GapTrajectory


@pytest.mark.parametrize("nodes,feature", [
    ([[0., 0.], [1., 0.], [.25, 1e-4]], [[0, 1]]),
    ([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [.25, .25, 1e-4]], [[0, 1, 2]]),
])
def test_signed_penetration_anywhere_in_trajectory(nodes, feature):
    nodes = np.array(nodes)
    gaps = GapTrajectory(nodes, [len(nodes) - 1], np.array(feature))
    # Early committed state crosses just below the finite primary feature.
    U = np.zeros_like(nodes)
    U[-1, -1] = -2e-4
    gaps(1, U.ravel(), 0)
    # Final state is above it; final-state / unsigned checks would pass.
    gaps(2, np.zeros(nodes.size), 0)
    assert gaps.min_gap == pytest.approx(-1e-4)
    assert gaps.min_distance == pytest.approx(1e-4)
    assert not gaps.penetration_free(2)
    safe = GapTrajectory(nodes, [len(nodes) - 1], np.array(feature))
    safe(1, np.zeros(nodes.size), 0)
    assert safe.penetration_free(1)
    assert not safe.penetration_free(2)  # missing trajectory sample


def test_distant_edge_extension_does_not_count_as_penetration():
    # Node is above the nearby edge but below the line of a distant higher edge.
    nodes = np.array([[0., 0.], [1., 0.], [10., 1.], [11., 1.], [.5, .01]])
    gaps = GapTrajectory(nodes, [4], np.array([[0, 1], [2, 3]]))
    gaps(1, np.zeros(nodes.size), 0)
    assert gaps.min_gap == pytest.approx(.01)
    assert gaps.penetration_free(1)
