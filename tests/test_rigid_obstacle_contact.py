"""Known-answer tests of the rigid-obstacle contacts.

* a moving obstacle is evaluated at the time of the call in the residual, the tangent and the commit;
* friction measures the slip of the node relative to the obstacle's material point: a node carried along by a
  sliding floor has no slip, a held node under a sliding floor is dragged at the cap;
* the rigid barrier's stiffness is s = kappa (the mass term was removed); its default friction law is the
  fixed-stiffness return map ``"coulomb_kt"``; a new contact counts only the slip after it touched; the
  pressure-scaled law refuses eps <= 0; the collision floor scales with dhat and the bound is 0 when no step is safe.
"""
import numpy as np
import pytest

from coupfe.operators.contact import (HalfSpace, MovingHalfSpace, RigidBarrierContact, RigidContact,
                                      rigid_barrier_eval)

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e9, 0.3, 1.0e-4
GAP1 = DHAT - (1.0 / KAPPA) ** 0.5          # barrier gap with a normal force of 1 N
CAP = MU * 1.0
KT = MU * 1.0 / EPS                          # mu*lam_ref/eps with lam_ref = 1 N: the stick stiffness of the tests
FLOOR = HalfSpace([0.0, 0.0], [0.0, 1.0])


def _r(op, U, t=1.0, dt=1.0):
    """Dense residual of a one-node operator."""
    out = np.zeros(len(U))
    res = op.residual(np.asarray(U, dtype=float), None, t, dt)
    np.add.at(out, res.gdofs, res.values)
    return out


def _k(op, U, t=1.0, dt=1.0):
    K = np.zeros((len(U), len(U)))
    T = op.tangent(np.asarray(U, dtype=float), None, t, dt)
    np.add.at(K, (T.rows, T.cols), T.values)
    return K


def _sliding_floor(v):
    """The floor y = 0 (normal +y) whose material points move along x at speed v."""
    return MovingHalfSpace(lambda t: np.array([v * t, 0.0]), [0.0, 1.0])


def _barrier(X, obstacle, law="coulomb_kt", dim=2, **kw):
    fr = (dict(friction_kt=KT) if law == "coulomb_kt" else dict(friction_law="coulomb", friction_eps=EPS))
    return RigidBarrierContact(np.asarray(X, dtype=float), [0], obstacle, dof_per_node=dim, dhat=DHAT, kappa=KAPPA,
                               mu=MU, **fr, **kw)


# ------------------------------------------------------------------------------- moving obstacles
def test_a_moving_obstacle_is_evaluated_at_the_time_of_the_call():
    """A plate at y = 1 - t (normal -y) over a node at y = 0.45, d^ = 0.1, kappa = 1e3. At t = 0.5
    the gap is 0.05: force kappa (d^ - g)^2 = 2.5 N and stiffness 2 kappa (d^ - g) = 100 N/mm. The penalty
    contact: a node at y = 0.52 is 0.02 deep at t = 0.5, force 20 N."""
    plate = MovingHalfSpace(lambda t: np.array([0.0, 1.0 - t]), [0.0, -1.0])
    bar = RigidBarrierContact([[0.0, 0.45]], [0], plate, dof_per_node=2, dhat=0.1, kappa=1.0e3)
    assert _r(bar, np.zeros(2), t=0.5, dt=0.5) == pytest.approx([0.0, 2.5], abs=1e-12)
    assert _k(bar, np.zeros(2), t=0.5, dt=0.5)[1, 1] == pytest.approx(100.0, rel=1e-12)
    assert np.all(_r(bar, np.zeros(2), t=0.2, dt=0.2) == 0.0)        # gap 0.35 at t = 0.2: out of the band
    pen = RigidContact([[0.0, 0.52]], [0], plate, dof_per_node=2, k=1.0e3)
    assert _r(pen, np.zeros(2), t=0.5, dt=0.5) == pytest.approx([0.0, 20.0], abs=1e-12)


def test_a_moving_plane_needs_the_time():
    """A MovingHalfSpace has no stored point: evaluated without the time it raises, and a wrapper that overwrites
    ``p`` fails loudly instead of being ignored."""
    plate = MovingHalfSpace(lambda t: np.array([0.0, 1.0 - t]), [0.0, -1.0])
    assert plate.gap(np.array([[0.0, 0.45]]), 0.5) == pytest.approx([0.05])
    with pytest.raises(ValueError, match="time"):
        plate.gap(np.array([[0.0, 0.45]]))
    with pytest.raises(AttributeError, match="position"):
        plate.p = np.zeros(2)


@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
@pytest.mark.parametrize("n", [1, 4, 64])
def test_barrier_friction_measures_slip_relative_to_the_obstacle(law, n):
    """1 N normal force, mu = 0.3: a node carried along by a floor that slides 0.5 eps has no
    slip, so no friction; a held node under a floor that slides 10 eps is dragged at the cap, 0.30 N along the
    floor's motion. In n committed steps, n = 1, 4, 64."""
    carried = _barrier([[0.0, GAP1]], _sliding_floor(0.5 * EPS), law)
    held = _barrier([[0.0, GAP1]], _sliding_floor(10.0 * EPS), law)
    for i in range(1, n + 1):
        t = i / n
        U_c = np.array([0.5 * EPS * t, 0.0])
        rc, rh = _r(carried, U_c, t, 1.0 / n), _r(held, np.zeros(2), t, 1.0 / n)
        carried.commit(U_c, None, t, 1.0 / n)
        held.commit(np.zeros(2), None, t, 1.0 / n)
    assert rc[0] == pytest.approx(0.0, abs=1e-12)
    assert rh[0] == pytest.approx(-CAP, rel=1e-9)          # physical force -R_x = +0.3 N: dragged along the floor


@pytest.mark.parametrize("n", [1, 4])
def test_penalty_friction_measures_slip_relative_to_the_obstacle(n):
    """k = k_t = 1e3, 1e-3 deep (1 N): a node carried along by the floor by 5e-5 has no friction; a held node under
    a floor that slides 1e-3 is dragged at the cap 0.30 N."""
    kw = dict(dof_per_node=2, k=1.0e3, k_t=1.0e3, mu=MU)
    carried = RigidContact([[0.0, -1.0e-3]], [0], _sliding_floor(5.0e-5), **kw)
    held = RigidContact([[0.0, -1.0e-3]], [0], _sliding_floor(1.0e-3), **kw)
    for i in range(1, n + 1):
        t = i / n
        U_c = np.array([5.0e-5 * t, 0.0])
        rc, rh = _r(carried, U_c, t, 1.0 / n), _r(held, np.zeros(2), t, 1.0 / n)
        carried.commit(U_c, None, t, 1.0 / n)
        held.commit(np.zeros(2), None, t, 1.0 / n)
    assert rc[0] == pytest.approx(0.0, abs=1e-12)
    assert rh[0] == pytest.approx(-CAP, rel=1e-12)


# ----------------------------------------------------------------------------------- the barrier's stiffness
def test_the_mass_term_is_refused():
    """s = kappa + M/d^2 was removed: passing mass raises in the class and the
    kernel."""
    with pytest.raises(ValueError, match="mass"):
        RigidBarrierContact([[0.0, GAP1]], [0], FLOOR, dof_per_node=2, dhat=DHAT, kappa=KAPPA, mass=np.ones(1))
    with pytest.raises(ValueError, match="mass"):
        rigid_barrier_eval(np.array([[0.0, GAP1]]), FLOOR, dhat=DHAT, kappa=KAPPA, mass=np.ones(1))


# ------------------------------------------------------------------------------------- the friction laws
def test_the_default_law_is_coulomb_kt_and_needs_the_stick_stiffness():
    X = [[0.0, GAP1]]
    with pytest.raises(ValueError, match="friction_kt"):
        RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=MU)
    with pytest.raises(ValueError, match="friction_kt"):
        RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=MU, friction_eps=EPS)
    assert RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=MU, friction_kt=KT).friction_law == "coulomb_kt"
    assert RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=MU,
                               friction_law="coulomb").friction_law == "coulomb"
    with pytest.raises(ValueError):
        RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=MU, friction_law="coulomb", friction_kt=KT)
    RigidBarrierContact(X, [0], FLOOR, dof_per_node=2, mu=0.0)            # frictionless: no stick stiffness needed


def test_the_pressure_scaled_law_refuses_eps_le_0():
    """eps = 0 has no finite stick stiffness."""
    with pytest.raises(ValueError, match="eps"):
        RigidBarrierContact([[0.0, GAP1]], [0], FLOOR, dof_per_node=2, mu=MU, friction_law="coulomb", friction_eps=0.0)
    x0 = np.array([[0.0, GAP1]])
    with pytest.raises(ValueError, match="eps"):
        rigid_barrier_eval(x0 + [[1e-5, 0.0]], FLOOR, dhat=DHAT, kappa=KAPPA, mu=MU, eps=0.0, x0=x0,
                           uel_prev=np.zeros((1, 2)))


def _ramp(op, total, n):
    U = np.zeros(2)
    for i in range(n):
        U[0] = total * (i + 1) / n
        f = _r(op, U)[0]
        op.commit(U, None, 1.0, 1.0)
    return f, U


def test_coulomb_kt_is_step_independent_holds_and_reverses():
    """The fixed-stiffness law: force k_t * slip up to mu*lam_n, whatever the steps; a held state keeps its force;
    a reversal crosses the cone over 2 mu*lam_n/k_t."""
    for total, expected in ((0.5 * EPS, 0.5 * CAP), (2.0 * EPS, CAP)):
        for n in (1, 7, 300):
            f, _ = _ramp(_barrier([[0.0, GAP1]], FLOOR), total, n)
            assert f == pytest.approx(expected, rel=1e-9)
    op = _barrier([[0.0, GAP1]], FLOOR)
    f, U = _ramp(op, 3.0 * EPS, 30)
    for _ in range(20):
        op.commit(U, None, 1.0, 1.0)
    assert _r(op, U)[0] == pytest.approx(CAP, rel=1e-9)
    for back, expected in ((EPS, 0.0), (2.0 * EPS, -CAP), (2.5 * EPS, -CAP)):
        assert _r(op, U - [back, 0.0])[0] == pytest.approx(expected, abs=1e-9)


def _cycle_work(law, a=0.5 * EPS, lam_hi=4.0, n=10):
    """Tangential work of the contact force on the node over a closed stick cycle: shear by a at 1 N, raise the
    normal force to lam_hi at fixed shear, unshear, lower the normal force back (trapezoid rule, exact here)."""
    g_hi = DHAT - (lam_hi / KAPPA) ** 0.5
    path = ([(a * i / n, GAP1) for i in range(n + 1)] + [(a, GAP1 + (g_hi - GAP1) * i / n) for i in range(1, n + 1)]
            + [(a * (1 - i / n), g_hi) for i in range(1, n + 1)] + [(0.0, g_hi + (GAP1 - g_hi) * i / n)
                                                                  for i in range(1, n + 1)])
    op = _barrier([[0.0, GAP1]], FLOOR, law)
    w, f_prev, x_prev = 0.0, None, None
    for x, y in path:
        U = np.array([x, y - GAP1])
        f = -_r(op, U)[0]                              # physical tangential force on the node
        if f_prev is not None:
            w += 0.5 * (f + f_prev) * (x - x_prev)
        op.commit(U, None, 1.0, 1.0)
        f_prev, x_prev = f, x
    return w


def test_a_closed_stick_cycle_does_no_work_with_coulomb_kt():
    """With the fixed stick stiffness a closed stick cycle with a normal-load
    change does zero net work; the pressure-scaled law does mu (N_hi - N_lo) a^2 / (2 eps), the reason why
    "coulomb_kt" is the default."""
    a = 0.5 * EPS
    assert _cycle_work("coulomb_kt", a) == pytest.approx(0.0, abs=1e-15)
    assert _cycle_work("coulomb", a) == pytest.approx(MU * (4.0 - 1.0) * a * a / (2.0 * EPS), rel=1e-6)


@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
def test_coulomb_kt_tangent_matches_finite_differences(law):
    """The friction tangent along the floor (the normal force does not depend on x here): k_t in stick
    (mu lam_n/eps for the pressure-scaled law), 0 when sliding in 2D; in 3D sliding, the radial-return tangent
    (mu lam_n k_t / |f*|)(P - f^ f^) in the tangent plane."""
    for slip, sliding in ((0.4 * EPS, False), (3.0 * EPS, True)):
        op = _barrier([[0.0, GAP1]], FLOOR, law)
        U = np.array([slip, 0.0])
        h = 1e-9
        fd = (_r(op, U + [h, 0.0])[0] - _r(op, U - [h, 0.0])[0]) / (2 * h)
        assert _k(op, U)[0, 0] == pytest.approx(fd, rel=1e-6, abs=1e-6)
        assert _k(op, U)[0, 0] == pytest.approx(0.0 if sliding else KT, abs=1e-6)
    floor3 = HalfSpace([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    op = _barrier([[0.0, 0.0, GAP1]], floor3, law, dim=3)
    U = np.array([3.0 * EPS, 1.0 * EPS, 0.0])
    K = _k(op, U)
    for j in (0, 1):
        e = np.zeros(3)
        e[j] = 1e-9
        fd = (_r(op, U + e) - _r(op, U - e)) / 2e-9
        assert K[:2, j] == pytest.approx(fd[:2], rel=1e-5, abs=1e-6)


# --------------------------------------------------------------------------------------- the contact entry
@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
def test_a_new_barrier_contact_counts_only_the_slip_after_it_touched(law):
    """A node goes from gap 2 d^ to the 1 N gap along a straight line with 10 eps of sideways travel. The slip
    after it crossed d^ is the fraction w = (d^ - g1)/(2 d^ - g1) of the travel, whether the line is one step or two.
    A path that first moves sideways out of contact and then straight
    down has no slip (0 N)."""
    w = (DHAT - GAP1) / (2.0 * DHAT - GAP1)
    expected = KT * w * 10.0 * EPS                     # 0.092 N (= mu lam_n w 10 eps/eps for the pressure law)
    end = np.array([10.0 * EPS, GAP1 - 2.0 * DHAT])
    for n in (1, 2):
        op = _barrier([[0.0, 2.0 * DHAT]], FLOOR, law)
        for i in range(1, n + 1):
            f = _r(op, end * i / n)[0]
            op.commit(end * i / n, None, 1.0, 1.0)
        assert f == pytest.approx(expected, rel=1e-9)
    op = _barrier([[0.0, 2.0 * DHAT]], FLOOR, law)
    op.commit(np.array([10.0 * EPS, 0.0]), None, 1.0, 1.0)
    assert _r(op, end)[0] == pytest.approx(0.0, abs=1e-15)


def test_a_new_penalty_contact_counts_only_the_slip_after_it_touched():
    """The same rule for the penalty contact (band edge g = 0): from 1e-3 above the floor to 1e-3 deep (1 N) with
    2e-4 of sideways travel, half the travel comes after the touch: 1e-4 of slip, 0.1 N with k_t = 1e3,
    in one step or in three steps along the line."""
    end = np.array([2.0e-4, -2.0e-3])
    for n in (1, 3):
        op = RigidContact([[0.0, 1.0e-3]], [0], FLOOR, dof_per_node=2, k=1.0e3, k_t=1.0e3, mu=MU)
        for i in range(1, n + 1):
            f = _r(op, end * i / n)[0]
            op.commit(end * i / n, None, 1.0, 1.0)
        assert f == pytest.approx(0.1, rel=1e-9)


# ----------------------------------------------------------------------------------------- the collision bound
@pytest.mark.parametrize("dhat", [1.0, 1.0e-3, 1.0e-5])
def test_the_collision_floor_scales_with_dhat(dhat):
    """A node at gap 2 d^ approaching by 0.1 d^ may take the whole step at every scale."""
    op = RigidBarrierContact([[0.0, 2.0 * dhat]], [0], FLOOR, dof_per_node=2, dhat=dhat, kappa=1.0)
    assert op.max_step(np.zeros(2), np.array([0.0, -0.1 * dhat])) == 1.0


def test_the_collision_bound_is_zero_when_no_step_is_safe():
    """A node below the floor (1e-3 d^) that approaches gets 0, so the step fails openly;
    one that recedes may take the whole step."""
    op = RigidBarrierContact([[0.0, 1.0e-5]], [0], FLOOR, dof_per_node=2, dhat=0.1, kappa=1.0)
    assert op.max_step(np.zeros(2), np.array([0.0, -1.0e-6])) == 0.0
    assert op.max_step(np.zeros(2), np.array([0.0, 1.0e-6])) == 1.0
