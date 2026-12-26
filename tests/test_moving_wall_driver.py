"""Time-swept predictors and step-end Newton iterates have distinct gaps."""

import numpy as np
import pytest

from coupfe.assembly.assemble import newton_solve, solve_dynamics, solve_dynamics_adaptive
from coupfe.operators.contact import MovingHalfSpace, RigidBarrierContact
from coupfe.operators.inertia import InertiaOperator


class _GapProbe(RigidBarrierContact):
    def __init__(self, speed):
        wall = MovingHalfSpace(lambda t: [0, speed * t], [0, 1], max_acceleration=0.0)
        super().__init__([[0.0, 0.1]], [0], wall, dof_per_node=2, dhat=0.2, kappa=100.0)
        self.evaluations = []
        self.commits = []

    def _eval(self, x, U=None, state=None, t=None, dt=None, want_state=False):
        self.evaluations.append((t, float(self.obs.gap(x, t)[0])))
        return super()._eval(x, U, state, t, dt, want_state)

    def commit(self, U, state, t, dt):
        self.commits.append((t, U[1]))
        return super().commit(U, state, t, dt)


def _vertical_step(y_predict, t_end, dt, speed):
    # m/dt² * (y - y_predict) = κ * (dhat - (y - speed*t_end))², m = 1.
    compression_free = 0.2 - (0.1 + y_predict - speed * t_end)
    a = 1 / dt**2
    compression = 2 * a * compression_free / (a + np.sqrt(a*a + 400 * a * compression_free))
    return y_predict + compression_free - compression


@pytest.mark.parametrize("driver", ["fixed", "adaptive"])
def test_advancing_wall_cuts_the_time_step_before_newton(driver):
    op = _GapProbe(0.16)
    ops = [InertiaOperator(np.ones(2), 2), op]
    U0 = np.zeros(2)
    if driver == "fixed":
        U, info = solve_dynamics(ops, U0, 2, {}, dt=1.0, n_steps=1)
        assert info["sub_steps"] == 1
    else:
        U, info = solve_dynamics_adaptive(ops, U0, 2, {}, t_end=1.0, dt_init=1.0, growth=1.0)
        assert info["n_cuts"] == 1
    first = _vertical_step(0.0, 0.5, 0.5, 0.16)
    second = _vertical_step(2 * first, 1.0, 0.5, 0.16)
    assert min(gap for _, gap in op.evaluations) > 0.0, op.evaluations[0]
    np.testing.assert_allclose(op.commits, [(0.5, first), (1.0, second)], rtol=0, atol=2e-10)
    assert U[1] == pytest.approx(second, abs=2e-10, rel=0)


@pytest.mark.parametrize("speed, velocity", [(0.16, 0.16), (0.04, -0.25)])
def test_driver_uses_a_safe_predictor_or_stationary_fallback(speed, velocity):
    op = _GapProbe(speed)
    inertia = InertiaOperator(np.ones(2), 2, v0=np.array([0.0, velocity]))
    U, _ = solve_dynamics([inertia, op], np.zeros(2), 2, {}, dt=1.0, n_steps=1, max_halvings=0)
    assert min(gap for _, gap in op.evaluations) > 0.0, op.evaluations[0]
    assert U[1] == pytest.approx(_vertical_step(velocity, 1.0, 1.0, speed), abs=2e-10, rel=0)


def test_direct_newton_refuses_a_penetrating_start_without_evaluation():
    op = _GapProbe(0.16)
    U0 = np.zeros(2)
    U, _, nit, info = newton_solve([InertiaOperator(np.ones(2), 2), op], U0, None, 2, {},
                                  t=1.0, dt=1.0, on_failure="return", return_info=True)
    assert info.failure == "ccd_blocked" and not info.committed and nit == 0
    np.testing.assert_array_equal(U, U0)
    assert not op.evaluations and not op.commits
