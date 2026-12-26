"""The 2D collision bound: very large steps, any length scale and collinear motion.

The bound must find a first crossing at any positive fraction of the step, however small, and must return 0 when no
step is safe. For example a node near the bottom of a 90 degree V can get a Newton step many orders of magnitude
larger than its gap.
"""
import math

import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D

DHAT, KAPPA = 1.0e-3, 1.0e9
X0 = np.array([-4.2e-7, 5.3e-7])                   # 0.67 um from the right face, near the V bottom
X = np.array([X0, [-1.0, 1.0], [0.0, 0.0], [1.0, 1.0]])
EDGES = [[1, 2], [2, 3]]


def _ops():
    kw = dict(dof_per_node=2, dhat=DHAT, kappa=KAPPA)
    return DeformableBarrierContact2D(X, [0], EDGES, **kw)


def _gaps(x):
    return (x[1] + x[0]) / math.sqrt(2.0), (x[1] - x[0]) / math.sqrt(2.0)


def test_a_huge_step_stops_before_the_face_it_would_cross():
    op = _ops()
    dU = np.zeros(8)
    dU[0:2] = [5.0e5, -5.0e5]                       # crosses the right face 9.5e-13 of the way
    a = float(op.max_step(np.zeros(8), dU))
    crossing = (X0[1] - X0[0]) / 2.0 / 5.0e5        # analytic fraction where the node meets the line y = x
    assert a == pytest.approx(0.9 * crossing, rel=1e-9)
    assert min(_gaps(X0 + a * dU[0:2])) > 0.0


def test_no_step_is_returned_when_every_halving_still_penetrates():
    op = _ops()
    U = np.zeros(8)
    U[1] = -2.0e-6                                  # the node starts 1.4 um inside the body
    dU = np.zeros(8)
    dU[0:2] = [5.0e5, -5.0e5]
    assert float(op.max_step(U, dU)) == 0.0


def test_an_ordinary_step_is_unchanged():
    op = _ops()
    U = np.zeros(8)
    U[1] = 1.0e-3                                   # well above the bottom
    dU = np.zeros(8)
    dU[1] = -0.5e-3                                 # moves down, stays outside both faces
    assert float(op.max_step(U, dU)) == 1.0


# ---------------------------------------------------------------- scale and the collinear case
def _bound_op(X, edges, sec, dhat):
    kw = dict(dof_per_node=2, dhat=dhat, kappa=1.0)
    return DeformableBarrierContact2D(X, sec, edges, **kw)


def test_quadratic_ccd_keeps_a_small_early_root():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1e-18]])
    dU = np.array([0.0, 0.0, 0.0, 1.0, -2.0, -0.5])
    op = _bound_op(X, [[0, 1]], [2], 0.1)
    # Cross product = 2α² - α + 1e-18. The first root lies on the edge.
    # At the second root, near α=0.5, the foot is on its extension.
    alpha = float(op.max_step(np.zeros(6), dU))
    assert alpha == pytest.approx(0.9e-18, rel=1e-12, abs=0.0)
    assert 2*alpha**2 - alpha + 1e-18 > 0.0


@pytest.mark.parametrize("scale", [1.0, 1e-6, 1e-7, 1e-8])
def test_the_bound_does_not_depend_on_the_length_scale(scale):
    """An edge rising through a moving node; e(a) x r(a) = 0.4 scale^2 (a - 0.2)(a - 0.8), both roots with
    the foot on the segment, so the bound is 0.9 * 0.2 at every scale."""
    X = scale * np.array([[0.0, 0.0], [1.0, 0.0], [0.65, 0.064]])
    dU = (scale * np.array([[0.0, 0.0], [0.0, 1.0], [-0.4, 0.25]])).ravel()
    op = _bound_op(X, [[0, 1]], [2], 0.1 * scale)
    assert float(op.max_step(np.zeros(6), dU)) == pytest.approx(0.9 * 0.2, abs=1e-12)


def test_a_node_moving_along_an_edge_line_stops_at_its_end():
    """A node moving from x = -1 to x = 2 on the line of the segment [0, 1] reaches its end at a = 1/3;
    the bound is 0.9/3 = 0.3. The collinearity polynomial is identically zero there."""
    X = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    dU = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 0.0])
    op = _bound_op(X, [[0, 1]], [2], 0.2)
    assert float(op.max_step(np.zeros(6), dU)) == pytest.approx(0.3, abs=1e-12)
    up = np.array([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.2]])                     # control: 0.2 above, parallel
    op2 = _bound_op(up, [[0, 1]], [2], 0.1)
    assert float(op2.max_step(np.zeros(6), dU)) == 1.0
