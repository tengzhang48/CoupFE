import numpy as np
import pytest

from coupfe.operators.contact import MovingHalfSpace, RigidBarrierContact


DHAT = 0.05
FLOOR = 1e-3 * DHAT
ETA = 0.9


def _bound(obstacle, start, increment, *, t=1.0, dt=1.0):
    op = RigidBarrierContact([start], [0], obstacle, dof_per_node=2, dhat=DHAT, eta=ETA)
    return op.max_step(np.zeros(2), np.asarray(increment), t=t, dt=dt)


def test_arbitrary_callback_without_a_bound_cannot_certify_a_sweep():
    # This 2 ms excursion lies strictly between the old 1/64 s samples.
    def position(t):
        s = (t - 0.372) / 0.001
        return [0, 0.3 * max(1 - s * s, 0.0)**3]

    wall = MovingHalfSpace(position, [0, 1])
    assert wall.gap([0, 0.1], 0.372) == pytest.approx(-0.2)
    with pytest.raises(ValueError, match="max_acceleration or max_speed"):
        _bound(wall, [0, 0.1], [0, 0])
    # A Newton increment at a fixed time needs only the wall position.
    assert _bound(wall, [0, 0.1], [0, 0], dt=None) == 1.0


def test_speed_bound_catches_a_short_piecewise_linear_excursion():
    center, width, height = 0.372, 0.001, 0.3
    wall = MovingHalfSpace(lambda t: [0, height * max(1 - abs(t - center) / width, 0.0)],
                           [0, 1], max_speed=height / width)
    first = center - width * (1 - (0.1 - FLOOR) / height)
    alpha = _bound(wall, [0, 0.1], [0, 0])
    assert 0.0 < alpha < first
    assert alpha == pytest.approx(ETA * first, abs=5e-7, rel=0)


def test_nonfinite_callback_positions_cannot_certify_a_sweep():
    wall = MovingHalfSpace(lambda t: [0, np.nan if t > 0.5 else 0.0], [0, 1], max_acceleration=1.0)
    with pytest.raises(ValueError, match="finite"):
        _bound(wall, [0, 0.1], [0, 0])


def test_returning_wall_limits_step_at_its_first_approach():
    wall = MovingHalfSpace(lambda t: [0, 0.8 * t * (1 - t)], [0, 1], max_acceleration=1.6)
    alpha = _bound(wall, [0, 0.1], [0, 0])
    first = (1 - np.sqrt(1 - 4 * (0.1 - FLOOR) / 0.8)) / 2
    closest = min(alpha, 0.5)
    min_gap = 0.1 - 0.8 * closest * (1 - closest)
    assert 0 < alpha < first
    assert min_gap > FLOOR


def test_wall_and_node_closing_have_a_positive_safe_step():
    wall = MovingHalfSpace(lambda t: [0, 0.16 * t], [0, 1], max_acceleration=0.0)
    alpha = _bound(wall, [0, 0.1], [0, -0.04])
    expected = ETA * (0.1 - FLOOR) / (0.16 + 0.04)
    assert alpha == pytest.approx(expected, abs=1e-12, rel=0)


def test_finite_moving_wall_cannot_sweep_past_a_penetrating_node():
    wall = MovingHalfSpace(lambda t: [t, 0.25], [0, 1], half_width=0.1, max_acceleration=0.0)
    alpha = _bound(wall, [0.43, 0.20], [0, 0])
    # The wall first covers x=0.43 at alpha=0.33, when the gap is already negative.
    assert alpha == pytest.approx(ETA * 0.33, abs=1e-12, rel=0)


def test_acceleration_bound_catches_incursion_between_samples():
    center, width, height = 0.372, 0.001, 0.3

    def position(t):
        s = (t - center) / width
        return [0, height * max(1 - s * s, 0.0)**3]

    # The bump's second derivative with respect to s has magnitude at most 6*height.
    wall = MovingHalfSpace(position, [0, 1], max_acceleration=6 * height / width**2)
    alpha = _bound(wall, [0, 0.1], [0, 0])
    first = center - width * np.sqrt(1 - ((0.1 - FLOOR) / height)**(1 / 3))
    assert 0 < alpha < first
    assert alpha == pytest.approx(ETA * first, abs=2e-7, rel=0)


def test_bounded_wall_refines_a_steep_approach():
    rate = 10000
    wall = MovingHalfSpace(lambda t: [0, -0.2 * np.expm1(-rate * t)], [0, 1], max_acceleration=0.2 * rate**2)
    alpha = _bound(wall, [0, 0.1], [0, 0])
    first = -np.log1p(-(0.1 - FLOOR) / 0.2) / rate
    gap = 0.1 + 0.2 * np.expm1(-rate * alpha)
    assert 0 < alpha < first
    assert gap > FLOOR
