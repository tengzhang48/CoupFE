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


def signed_gap(nodes, features):
    nodes = np.array(nodes, dtype=float)
    gaps = GapTrajectory(nodes, [len(nodes) - 1], np.array(features))
    gaps(1, np.zeros(nodes.size), 0)
    return gaps


def test_node_inside_a_concave_corner_counts_as_penetrated():
    # below both edges, but beside the end of each of them
    corner = [[0., 0.], [1., 0.], [2., 1.]]
    gaps = signed_gap(corner + [[1.01, -.02]], [[0, 1], [1, 2]])
    assert gaps.min_gap == pytest.approx(-np.hypot(.01, .02))
    assert not gaps.penetration_free(1)
    assert signed_gap(corner + [[.98, .02]], [[0, 1], [1, 2]]).penetration_free(1)


def test_cube_corners_and_edges_have_an_inside_and_an_outside():
    nodes = [[x, y, z] for x in (0., 1.) for y in (0., 1.) for z in (0., 1.)]
    quads = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    faces = [[q[0], q[i], q[i + 1]] for q in quads for i in (1, 2)]
    rng = np.random.default_rng(1)
    for p in rng.uniform(-.4, 1.4, (60, 3)):
        outside = np.linalg.norm(p - np.clip(p, 0., 1.))
        expected = outside if outside > 0. else -min(p.min(), (1. - p).min())
        assert signed_gap(nodes + [list(p)], faces).min_gap == pytest.approx(expected)
    # the same cube seen from inside: a box whose inner corners are concave
    inner = [f[::-1] for f in faces]
    for p in ([-.1, -.1, -.1], [1.2, 1.1, .5], [.5, .5, -.1]):
        assert not signed_gap(nodes + [p], inner).penetration_free(1)
    assert signed_gap(nodes + [[.1, .2, .3]], inner).penetration_free(1)


def test_collapsed_features_and_bad_positions_fail_the_check():
    assert signed_gap([[0., 0.], [0., 0.], [.5, 1.]], [[0, 1]]).min_gap == -np.inf
    assert signed_gap([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.], [.5, 1., 1.]], [[0, 1, 2]]).min_gap == -np.inf
    assert not signed_gap([[0., 0.], [1., 0.], [np.nan, 1.]], [[0, 1]]).penetration_free(1)


def test_a_node_beside_an_open_surface_is_not_behind_it():
    gaps = signed_gap([[0., 0.], [1., 0.], [1.3, -.4]], [[0, 1]])
    assert gaps.min_gap == pytest.approx(.5)
    assert gaps.penetration_free(1)
