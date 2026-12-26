"""What a failed Newton solve does, and how the step drivers react.

Commit only on convergence, never apply a non-finite or rejected step, report the status of the returned iterate, move
prescribed values under the collision bound, cut the adaptive step on non-convergence, and complete every fixed step
with sub-steps.
"""
import numpy as np
import pytest

from coupfe.assembly.assemble import (NewtonFailure, newton_solve,
                                      solve_dynamics, solve_dynamics_adaptive)
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.inertia import InertiaOperator


class Spring:
    """Residual k*(u - u_star) on every DOF; counts commits."""

    def __init__(self, k=1.0, u_star=1.0, cubic=0.0, tangent_sign=1.0,
                 nan_above_dt=None):
        self.k, self.u_star, self.cubic = k, u_star, cubic
        self.tangent_sign = tangent_sign
        self.nan_above_dt = nan_above_dt
        self.commits = 0

    def residual(self, u, state, t, dt):
        d = u - self.u_star
        r = self.k * d + self.cubic * d ** 3
        if self.nan_above_dt is not None and dt > self.nan_above_dt:
            r = r * np.nan
        return Residual(np.arange(u.size), r)

    def tangent(self, u, state, t, dt):
        d = u - self.u_star
        diag = self.tangent_sign * (self.k + 3.0 * self.cubic * d ** 2)
        n = u.size
        return Tangent(np.arange(n), np.arange(n), diag)

    def commit(self, u, state, t, dt):
        self.commits += 1
        return state


def test_failure_raises_and_commits_nothing():
    op = Spring(cubic=50.0)
    with pytest.raises(NewtonFailure) as exc:
        newton_solve([op], np.array([3.0]), None, 1, {}, maxit=1)
    assert exc.value.reason == "maxit"
    assert op.commits == 0
    assert not exc.value.info.committed


def test_return_policy_leaves_inertia_state_unchanged():
    inertia = InertiaOperator(np.ones(1), 1, u0=np.array([0.1]), v0=np.zeros(1))
    op = Spring(cubic=50.0)
    U, state, nit, info = newton_solve([inertia, op], np.array([0.1]), "s0", 1,
                                       {}, dt=0.5, maxit=1, return_info=True,
                                       on_failure="return")
    assert not info.converged and not info.committed
    assert state == "s0"
    assert inertia.u_prev[0] == 0.1 and op.commits == 0


def test_there_is_no_policy_that_commits_a_failed_solve():
    with pytest.raises(ValueError, match="on_failure"):
        newton_solve([Spring()], np.array([3.0]), None, 1, {}, on_failure="commit")


def test_the_message_names_the_tolerance_when_the_residual_sits_at_rounding_level():
    class Floor(Spring):
        def residual(self, u, state, t, dt):
            d = u - self.u_star
            return Residual(np.arange(u.size), np.where(np.abs(d) > 1e-9, d, 1e-9))

    with pytest.raises(NewtonFailure, match="raise atol") as exc:
        newton_solve([Floor()], np.array([3.0]), None, 1, {}, rtol=1e-12)
    assert exc.value.info.final_residual == pytest.approx(1e-9)
    with pytest.raises(NewtonFailure) as exc:
        newton_solve([Spring(cubic=50.0)], np.array([3.0]), None, 1, {}, maxit=1)
    assert "atol" not in str(exc.value)


def test_status_is_that_of_the_returned_iterate():
    # a linear problem is solved exactly by the single allowed update
    op = Spring(k=2.0)
    U, _, nit, info = newton_solve([op], np.array([5.0]), None, 1, {},
                                   maxit=1, return_info=True)
    assert info.converged and U[0] == pytest.approx(1.0)
    assert info.final_residual < 1e-12 and op.commits == 1


def test_rejected_line_search_step_is_not_applied():
    # wrong-sign tangent: every trial increases |R|
    op = Spring(tangent_sign=-1.0)
    U0 = np.array([2.0])
    with pytest.raises(NewtonFailure) as exc:
        newton_solve([op], U0, None, 1, {})
    assert exc.value.reason == "line_search"
    assert exc.value.U[0] == 2.0


def test_singular_tangent_never_returns_nan():
    op = Spring(tangent_sign=0.0)
    with pytest.raises(NewtonFailure) as exc:
        newton_solve([op], np.array([2.0]), None, 1, {})
    assert exc.value.reason in ("nonfinite", "linear_solve")
    assert np.all(np.isfinite(exc.value.U)) and exc.value.U[0] == 2.0


class PlatenBarrier:
    """DOF 0 = platen (prescribed), DOF 1 = body on a unit spring.

    Gap g = (1 + u1) - u0 with the log barrier of IPC (d_hat = 0.1); the
    collision bound lets a move shrink a gap to no less than 20 % of its
    value.
    """
    d_hat, kappa = 0.1, 1.0

    def _gap(self, u):
        return 1.0 + u[1] - u[0]

    def residual(self, u, state, t, dt):
        g = self._gap(u)
        db = 0.0
        if g < self.d_hat:
            db = self.kappa * (-2.0 * (g - self.d_hat) * np.log(g / self.d_hat)
                               - (g - self.d_hat) ** 2 / g)
        return Residual(np.array([0, 1]), np.array([-db, u[1] + db]))

    def tangent(self, u, state, t, dt):
        g = self._gap(u)
        d2 = 0.0
        if g < self.d_hat:
            d2 = self.kappa * (-2.0 * np.log(g / self.d_hat)
                               - 4.0 * (g - self.d_hat) / g
                               + (g - self.d_hat) ** 2 / g ** 2)
        rows = np.array([0, 0, 1, 1])
        cols = np.array([0, 1, 0, 1])
        return Tangent(rows, cols, np.array([d2, -d2, -d2, 1.0 + d2]))

    def max_step(self, u, du, t):
        g0 = self._gap(u)
        dg = du[1] - du[0]
        if dg >= 0.0:
            return 1.0
        return min(1.0, 0.8 * g0 / -dg)

    def commit(self, u, state, t, dt):
        return state


def test_prescribed_motion_moves_under_the_collision_bound():
    # the platen is prescribed past a body 1.0 away
    op = PlatenBarrier()
    U, _, nit, info = newton_solve([op], np.zeros(2), None, 2, {0: 1.2},
                                   atol=1e-10, maxit=400, return_info=True)
    assert info.converged
    assert U[0] == 1.2                       # target reached exactly
    assert op._gap(U) > 0.0                  # and never crossed
    R = op.residual(U, None, 1.0, 1.0).values
    assert abs(R[1]) < 1e-9


def test_prescribed_motion_blocked_is_reported():
    # the body is held too, so the platen can only creep toward it
    op = PlatenBarrier()
    with pytest.raises(NewtonFailure) as exc:
        newton_solve([op], np.zeros(2), None, 2, {0: 1.5, 1: 0.0}, atol=1e-10)
    assert exc.value.reason == "prescribed_blocked"
    assert op._gap(exc.value.U) > 0.0


def test_adaptive_driver_cuts_on_nonconvergence():
    inertia = InertiaOperator(np.ones(1), 1)
    op = Spring(nan_above_dt=0.3)
    U, info = solve_dynamics_adaptive([inertia, op], np.zeros(1), 1, {},
                                      t_end=1.0, dt_init=1.0, maxit=20)
    assert info["n_cuts"] >= 2
    assert info["t"] == pytest.approx(1.0)
    assert np.all(np.isfinite(U))


def test_fixed_step_driver_completes_dt_with_substeps():
    # a failed step is completed by sub-steps,
    # and the clock and the state match a run at the sub-step size.
    def run(dt, n_steps, max_halvings):
        inertia = InertiaOperator(np.ones(1), 1, v0=np.array([1.0]))
        op = Spring(k=4.0, u_star=0.0, nan_above_dt=0.3)
        return solve_dynamics([inertia, op], np.zeros(1), 1, {}, dt=dt,
                              n_steps=n_steps, max_halvings=max_halvings,
                              atol=1e-12)

    U_sub, info = run(1.0, 2, 3)
    U_ref, _ = run(0.25, 8, 0)
    assert info["t"] == pytest.approx(2.0)
    assert info["sub_steps"] == 2 * 3          # 1 -> 2 halves -> 4 quarters
    np.testing.assert_allclose(U_sub, U_ref, rtol=0, atol=1e-12)


def test_fixed_step_driver_raises_with_time_reached():
    inertia = InertiaOperator(np.ones(1), 1)
    op = Spring(nan_above_dt=0.01)
    with pytest.raises(NewtonFailure) as exc:
        solve_dynamics([inertia, op], np.zeros(1), 1, {}, dt=1.0, n_steps=1,
                       max_halvings=2)
    assert exc.value.t_reached == 0.0


def test_fixed_step_driver_time_offset():
    # with t0, a driver called once per step evaluates time-dependent BCs at the right time
    seen = []

    def bc(t):
        seen.append(t)
        return {}

    inertia = InertiaOperator(np.ones(1), 1)
    U, info = solve_dynamics([inertia, Spring()], np.zeros(1), 1, bc, dt=0.5,
                             n_steps=1, t0=2.0)
    assert seen == [2.5] and info["t"] == 2.5
