"""Known-answer tests of the Coulomb friction law of the 2D contacts.

Two laws, both carried across steps. The default of the operator classes is ``"coulomb_kt"``: the tangential force
with a fixed stick stiffness k_t, returned to mu*lam_n. ``"coulomb"`` (by explicit name) is the pressure-scaled law:
an elastic slip per contact node capped at eps (radial return), force mu*lam_n*u/max(eps, |u|). A former per-step law
measured slip from the start of each step only, so its force depended on the step; it was removed, and these tests
check that every path to it raises.
"""
import math
import warnings

import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D, deformable_barrier_eval

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e9, 0.3, 1.0e-4
GAP1 = DHAT - (1.0 / KAPPA) ** 0.5           # gap with a normal force of 1 N
CAP = MU * 1.0
XA, XB = np.array([[-1.0, 0.0]]), np.array([[1.0, 0.0]])


def kernel_force(x, x0, uel, gap=GAP1):
    """Tangential force on the node and the committed elastic slip after a move x0 -> x (edge fixed)."""
    Xs, Xs0 = np.array([[x, gap]]), np.array([[x0, gap]])
    R, K, act, u = deformable_barrier_eval(Xs, XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=Xs0, Xa0=XA,
                                           Xb0=XB, uel_prev=uel, return_uel=True)
    return float(R[0, 0]), u


def ramp(total, n):
    x0, uel, f = 0.0, np.zeros(1), 0.0
    for i in range(n):
        x = total * (i + 1) / n
        f, uel = kernel_force(x, x0, uel)
        x0 = x
    return f


def test_force_does_not_depend_on_the_number_of_steps():
    for total, expected in ((0.5 * EPS, 0.5 * CAP), (2.0 * EPS, CAP)):
        forces = [ramp(total, n) for n in (1, 3, 512)]
        assert forces == pytest.approx([expected] * 3, rel=1e-9)


def test_the_removed_per_step_law_raises_everywhere():
    """No path to the per-step law is left."""
    from coupfe.operators.contact import HalfSpace, RigidBarrierContact, rigid_barrier_eval
    x, x0 = np.array([[0.5 * EPS, GAP1]]), np.array([[0.0, GAP1]])
    with pytest.raises(ValueError, match="removed"):
        deformable_barrier_eval(x, XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=x0, Xa0=XA, Xb0=XB)
    with pytest.raises(ValueError, match="removed"):
        deformable_barrier_eval(x, XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, Xs0=x0, Xa0=XA, Xb0=XB, friction_kt=1e3)
    with pytest.raises(ValueError, match="removed"):
        rigid_barrier_eval(x, HalfSpace([0.0, 0.0], [0.0, 1.0]), dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, x0=x0)
    for law in ("legacy_smoothed", "legacy_kt_per_step", "ppf"):
        with pytest.raises(ValueError, match="removed"):
            _single_node_contact(law)
    with pytest.raises(ValueError, match="removed"):
        _single_node_contact(friction_kt=1e3, friction_persistent=False)
    with pytest.raises(ValueError, match="removed"):
        RigidBarrierContact(np.zeros((1, 2)), [0], HalfSpace([0.0, 0.0], [0.0, 1.0]), dof_per_node=2, mu=MU,
                            friction_law="legacy_smoothed")


def test_reversal_crosses_the_cone_over_twice_the_elastic_slip():
    x0, uel = 0.0, np.zeros(1)
    for x in np.linspace(0, 3 * EPS, 31)[1:]:          # slide forward at the cap
        f, uel = kernel_force(x, x0, uel); x0 = x
    assert f == pytest.approx(CAP)
    for back, expected in ((EPS, 0.0), (2 * EPS, -CAP), (2.5 * EPS, -CAP)):
        f, _ = kernel_force(3 * EPS - back, x0, uel)
        assert f == pytest.approx(expected, abs=1e-9)


def _single_node_contact(law=None, **kw):
    """One node over two edges; the pressure-scaled law unless a law or friction_kt is given."""
    X = np.array([[0.0, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    if law is None and "friction_kt" not in kw:
        law = "coulomb"
    return DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                      friction_eps=EPS, friction_law=law, **kw), X


def _solve_x(op, U, F, x_guess):
    """Tangential equilibrium of node 0 (its y and the edge held): residual_x(U) = F, by bisection."""
    def rx(x):
        U2 = U.copy(); U2[0] = x
        r = op.residual(U2, None, 0.0, 1.0)
        return sum(v for d, v in zip(r.gdofs, r.values) if d == 0)
    lo, hi = x_guess - 4e-3, x_guess + 4e-3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if rx(mid) < F else (lo, mid)
    return 0.5 * (lo + hi)


def test_held_load_sticks_without_creep():
    op, X = _single_node_contact()
    U, xs = np.zeros(8), []
    for _ in range(40):
        U[0] = _solve_x(op, U, 0.5 * CAP, U[0])
        op.commit(U, None, 0.0, 1.0)
        xs.append(U[0])
    assert xs[0] == pytest.approx(0.5 * EPS, rel=1e-6) and xs[-1] == pytest.approx(xs[0], rel=1e-9)


def test_rigid_obstacle_contact_carries_its_slip():
    """RigidBarrierContact (node on a rigid half-space): same law, same known answers."""
    from coupfe.operators.contact import HalfSpace, RigidBarrierContact
    floor = HalfSpace([0.0, 0.0], [0.0, 1.0])
    for n in (1, 7, 300):                                 # a slip of 0.5 eps split into n committed steps
        op = RigidBarrierContact(np.array([[0.0, GAP1]]), [0], floor, dof_per_node=2, dhat=DHAT, kappa=KAPPA,
                                 mu=MU, friction_eps=EPS, friction_law="coulomb")
        U = np.zeros(2)
        for i in range(n):
            U[0] = 0.5 * EPS * (i + 1) / n
            f = op.residual(U, None, 0.0, 1.0).values[0]
            op.commit(U, None, 0.0, 1.0)
        assert f == pytest.approx(0.5 * CAP, rel=1e-9)
        for _ in range(20):                               # held: the force stays (no creep, no decay)
            op.commit(U, None, 0.0, 1.0)
        assert op.residual(U, None, 0.0, 1.0).values[0] == pytest.approx(0.5 * CAP, rel=1e-9)


def test_sliding_across_a_vertex_keeps_the_friction_force():
    op, X = _single_node_contact()
    U, forces = np.zeros(8), []
    for x in np.linspace(0.0, 2.0, 801)[1:]:            # slide from edge (1,2) onto edge (2,3)
        U[0] = x
        r = op.residual(U, None, 0.0, 1.0)
        forces.append(sum(v for d, v in zip(r.gdofs, r.values) if d == 0))
        op.commit(U, None, 0.0, 1.0)
    forces = np.array(forces)
    assert np.all(np.abs(forces[5:] - CAP) < 1e-6)


def test_the_defaults_are_the_classical_laws():
    """The default law is "coulomb_kt" and needs friction_kt; "coulomb" by name; the exact friction
    tangent is the default with friction; mass and friction_persistent were removed."""
    X = np.array([[0.0, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    kw = dict(dof_per_node=2, dhat=DHAT, kappa=KAPPA)
    with pytest.raises(ValueError, match="friction_kt"):
        DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], mu=MU, **kw)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        op = DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], mu=MU, friction_kt=3e3, **kw)
    assert op.friction_law == "coulomb_kt" and op.exact_friction_tangent
    op, _ = _single_node_contact()
    assert op.friction_law == "coulomb" and op.exact_friction_tangent
    assert not DeformableBarrierContact2D(X, [0], [[1, 2]], **kw).exact_friction_tangent     # mu = 0
    assert not _single_node_contact(exact_friction_tangent=False)[0].exact_friction_tangent
    with pytest.raises(ValueError, match="removed"):
        DeformableBarrierContact2D(X, [0], [[1, 2]], mass=np.ones(1), **kw)
    with pytest.raises(ValueError, match="removed"):
        _single_node_contact(friction_persistent=True)
    with pytest.raises(ValueError, match="does not use friction_kt"):
        _single_node_contact("coulomb", friction_kt=1e3)


def _random_pairs(rng, n, sliding):
    xs = np.c_[rng.uniform(-0.6, 0.6, n), DHAT - rng.uniform(2e-5, 6e-5, n)]
    xa = np.c_[-1.0 + rng.uniform(-0.1, 0.1, n), rng.uniform(-1e-5, 1e-5, n)]
    xb = np.c_[1.0 + rng.uniform(-0.1, 0.1, n), rng.uniform(-1e-5, 1e-5, n)]
    step = (3.0 if sliding else 0.3) * EPS
    xs0 = xs - np.c_[rng.uniform(-step, step, n), rng.uniform(-1e-6, 1e-6, n)]
    uel = rng.uniform(-0.5, 0.5, n) * EPS
    return xs, xa, xb, xs0, xa.copy(), xb.copy(), uel


@pytest.mark.parametrize("sliding", [False, True])
def test_exact_tangent_matches_finite_differences(sliding):
    rng = np.random.default_rng(3 + sliding)
    xs, xa, xb, xs0, xa0, xb0, uel = _random_pairs(rng, 6, sliding)
    kw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=xs0, Xa0=xa0, Xb0=xb0, uel_prev=uel)
    R, K, act = deformable_barrier_eval(xs, xa, xb, exact_friction_tangent=True, **kw)
    assert act.all()
    X6, h = np.c_[xs, xa, xb], 1e-9
    for j in range(6):
        Xp, Xm = X6.copy(), X6.copy()
        Xp[:, j] += h; Xm[:, j] -= h
        Rp = deformable_barrier_eval(Xp[:, 0:2], Xp[:, 2:4], Xp[:, 4:6], **kw)[0]
        Rm = deformable_barrier_eval(Xm[:, 0:2], Xm[:, 2:4], Xm[:, 4:6], **kw)[0]
        fd = (Rp - Rm) / (2 * h)
        scale = np.abs(K).max()
        assert np.abs(K[:, :, j] - fd).max() < 1e-5 * scale


def _incline(theta_deg, h, T):
    """A point mass on a rigid incline (gravity), backward Euler, Newton on its 2 DOFs with the kernel tangent.
    Returns the displacement along the slope after T (positive = downhill)."""
    th = math.radians(theta_deg)
    t_dn = np.array([math.cos(th), -math.sin(th)])      # downhill along the segment
    nrm = np.array([math.sin(th), math.cos(th)])
    xa, xb = -2.0 * t_dn[None], 2.0 * t_dn[None]
    m, g = 1.0e-3, 9810.0
    fg = np.array([0.0, -m * g])
    lam = m * g * math.cos(th)
    x = (DHAT - math.sqrt(lam / KAPPA)) * nrm           # normal equilibrium at rest
    v, uel, x_start = np.zeros(2), np.zeros(1), None
    x_start = x.copy()
    for _ in range(int(round(T / h))):
        xn, y = x.copy(), x.copy()
        for _it in range(50):
            R, K, _a = deformable_barrier_eval(y[None], xa, xb, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS,
                                               Xs0=xn[None], Xa0=xa, Xb0=xb, exact_friction_tangent=True,
                                               uel_prev=uel)
            res = m * (y - xn - h * v) / h ** 2 + R[0, 0:2] - fg
            Kt = m / h ** 2 * np.eye(2) + K[0, 0:2, 0:2]
            dy = np.linalg.solve(Kt, -res)
            y = y + dy
            if np.abs(dy).max() < 1e-13:
                break
        uel = deformable_barrier_eval(y[None], xa, xb, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=xn[None],
                                      Xa0=xa, Xb0=xb, uel_prev=uel, return_uel=True)[3]
        v, x = (y - xn) / h, y
    return float((x - x_start) @ t_dn)


def test_block_slides_down_a_steep_incline_at_the_coulomb_acceleration():
    T, th = 0.01, 30.0
    a = 9810.0 * (math.sin(math.radians(th)) - MU * math.cos(math.radians(th)))
    for h in (1.0e-3, 2.5e-4):
        s = _incline(th, h, T)
        # backward Euler shifts the displacement by O(h): s_BE = a T (T + h) / 2 for a constant force
        assert s == pytest.approx(0.5 * a * T * (T + h), rel=2e-3)


def test_block_on_a_shallow_incline_sticks_at_every_step_size():
    th, T = 10.0, 0.02
    elastic = math.tan(math.radians(th)) / MU * EPS       # the stick spring's offset, no creep
    for h in (1.0e-3, 2.5e-4, 6.25e-5):
        assert _incline(th, h, T) == pytest.approx(elastic, rel=2e-3)


def test_commit_with_no_pair_in_contact_resets_the_slip():
    """With every pair out of contact, commit must store zero slip, not the active mask."""
    op, X = _single_node_contact()
    U = np.zeros(8)
    U[0] = 0.5 * EPS
    op.commit(U, None, 0.0, 1.0)
    assert np.abs(op._uel).max() > 0
    U[1] = 1.0                                           # lift the node out of the band
    op.commit(U, None, 0.0, 1.0)
    assert op._uel.shape == (1,) and np.all(op._uel == 0.0)
    R, K, act, u = deformable_barrier_eval(np.array([[0.0, 1.0]]), XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS,
                                           Xs0=np.array([[0.0, 1.0]]), Xa0=XA, Xb0=XB, uel_prev=np.zeros(1),
                                           return_uel=True)
    assert not act.any() and u.shape == (1,)


# ---------------------------------------------------------------- objective slip
def _rot(th):
    return np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])


def test_rigid_rotation_gives_no_slip_and_rotates_a_preload():
    """A rigid rotation of the whole pair is not slip. With a
    carried preload the force keeps its size and turns with the edge."""
    xs0, xa0, xb0 = np.array([[0.0, GAP1]]), XA.copy(), XB.copy()
    for deg in (1.0, 10.0, 45.0):
        R = _rot(math.radians(deg))
        for u0 in (0.0, 0.5 * EPS):
            kw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, uel_prev=np.array([u0]), return_uel=True)
            out = deformable_barrier_eval(xs0 @ R.T, xa0 @ R.T, xb0 @ R.T, Xs0=xs0, Xa0=xa0, Xb0=xb0, **kw)
            Rr, u = out[0], out[3]
            R0 = deformable_barrier_eval(xs0 @ R.T, xa0 @ R.T, xb0 @ R.T, dhat=DHAT, kappa=KAPPA)[0]
            f = Rr[0, :2] - R0[0, :2]
            t = R @ np.array([1.0, 0.0])
            assert np.hypot(*f) == pytest.approx(MU * 1.0 * u0 / EPS, abs=1e-12)
            assert abs(f @ np.array([-t[1], t[0]])) < 1e-12        # along the rotated tangent
            assert u[0] == pytest.approx(u0, abs=1e-18)


def test_edge_stretch_with_the_node_riding_its_material_point_is_not_slip():
    xs0, xa0, xb0 = np.array([[0.25, GAP1]]), XA.copy(), XB.copy()
    xa, xb = 1.3 * xa0, 1.3 * xb0                                  # the edge stretches by 30 % about x = 0
    xs = np.array([[0.25 * 1.3, GAP1]])                            # the node stays over the same material point
    out = deformable_barrier_eval(xs, xa, xb, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=xs0, Xa0=xa0, Xb0=xb0,
                                  uel_prev=np.zeros(1), return_uel=True)
    R0 = deformable_barrier_eval(xs, xa, xb, dhat=DHAT, kappa=KAPPA)[0]
    assert abs(out[0][0, 0] - R0[0, 0]) < 1e-12 and abs(out[3][0]) < 1e-15


def _force_x(op, U):
    r = op.residual(U, None, 0.0, 1.0)
    return sum(v for d, v in zip(r.gdofs, r.values) if d == 0)


def test_a_new_contact_counts_only_the_slip_after_it_touched():
    """Tangential travel before contact is not slip. In the step that brings the node into the band, only the part
    after the gap crossed dhat counts: fraction 1 - tau, tau = (g0 - dhat)/(g0 - g)."""
    op, X = _single_node_contact()
    U = np.zeros(8)
    U[1] = 0.5                                                      # start far above the edge
    op.commit(U, None, 0.0, 1.0)
    U[0], U[1] = 0.4, 0.0                                           # one step: travel 0.4 mm sideways and land
    g0, g = 0.5 + GAP1, GAP1
    w = 1.0 - (g0 - DHAT) / (g0 - g)
    assert _force_x(op, U) == pytest.approx(CAP * min(1.0, w * 0.4 / EPS), rel=1e-9)
    op.commit(U, None, 0.0, 1.0)
    u_entry = min(EPS, w * 0.4)
    U[0] += 0.5 * EPS                                               # then slide 0.5 eps on the edge
    assert _force_x(op, U) == pytest.approx(CAP * min(1.0, (u_entry + 0.5 * EPS) / EPS), rel=1e-9)


def test_entering_from_the_band_edge_keeps_the_whole_step():
    """A node just outside the band (g0 = dhat (1 + 1e-9)) that lands and slides 0.6 eps in the same step gets the
    friction of the whole step's slip, as if it had been in contact: the first version gave 0 here."""
    X = np.array([[0.0, DHAT * (1.0 + 1e-9)], [-1.0, 0.0], [1.0, 0.0]])
    kw = dict(dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU, friction_eps=EPS, friction_law="coulomb")
    U = np.zeros(6)
    U[0], U[1] = 0.6 * EPS, GAP1 - X[0, 1]
    op = DeformableBarrierContact2D(X, [0], [[1, 2]], **kw)
    op.commit(np.zeros(6), None, 0.0, 1.0)
    fx = _force_x(op, U)
    assert fx == pytest.approx(0.6 * CAP, rel=1e-6)


def test_an_unrelated_edge_resets_the_slip():
    """Crossing onto another body (an edge sharing no node) starts a new contact: the carried slip of the old edge
    is dropped, and only the slip relative to the new edge counts. Edge A ends at x = 1, edge B (another body)
    starts 1e-6 mm further; the node, preloaded to +0.5 eps on A, crosses with a travel of 0.4 eps."""
    x0 = 1.0 - 0.2 * EPS
    X = np.array([[x0, GAP1], [-1.0, 0.0], [1.0, 0.0], [1.0 + 1e-6, 0.0], [3.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0], [[1, 2], [3, 4]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_eps=EPS, friction_law="coulomb")
    U = np.zeros(10)
    op.commit(U, None, 0.0, 1.0)
    U[0] = -0.5 * EPS                                               # preload on A: the node slid 0.5 eps back
    op.commit(U, None, 0.0, 1.0)
    assert op._uel[0] == pytest.approx(-0.5 * EPS)
    U[0] = -0.5 * EPS + 0.4 * EPS + 0.4 * EPS                       # cross onto B: x = 1 + 0.1 eps
    assert X[0, 0] + U[0] > 1.0 + 1e-6
    f = _force_x(op, U)
    assert f == pytest.approx(0.8 * CAP, rel=1e-6)                  # 0.8 eps of travel relative to B, no carry
    op.commit(U, None, 0.0, 1.0)
    assert op._uel[0] == pytest.approx(0.8 * EPS, rel=1e-6)


def test_crossing_a_vertex_with_a_sub_yield_preload_keeps_the_force():
    """Preload half the cap on edge (1, 2) close to the shared node 2, then cross onto edge (2, 3) in increments far
    below eps while still sticking (total elastic slip 0.7 eps). The force must rise smoothly, with no drop when the
    pairing changes."""
    x0 = 1.0 - 0.6 * EPS
    X = np.array([[x0, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_eps=EPS, friction_law="coulomb")
    U = np.zeros(8)
    U[0] = 0.5 * EPS
    op.commit(U, None, 0.0, 1.0)
    forces, xs = [], []
    for k in range(1, 11):                                          # 10 steps of 0.02 eps: x passes 1.0 at k = 5
        U[0] = 0.5 * EPS + 0.02 * EPS * k
        forces.append(_force_x(op, U))
        xs.append(x0 + U[0])
        op.commit(U, None, 0.0, 1.0)
    assert xs[0] < 1.0 < xs[-1]
    assert forces == pytest.approx([CAP * (0.5 + 0.02 * k) for k in range(1, 11)], rel=1e-6)


def test_stick_force_follows_the_normal_force_at_fixed_elastic_slip():
    """The stick stiffness of the pressure-scaled law is mu*lam_n/eps: at a fixed
    elastic slip the friction force is proportional to the normal force."""
    out = []
    for lam in (1.0, 2.0):
        gap = DHAT - (lam / KAPPA) ** 0.5
        R, _K, _a = deformable_barrier_eval(np.array([[0.0, gap]]), XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS,
                                            Xs0=np.array([[0.0, gap]]), Xa0=XA, Xb0=XB, uel_prev=np.array([0.5 * EPS]))
        R0 = deformable_barrier_eval(np.array([[0.0, gap]]), XA, XB, dhat=DHAT, kappa=KAPPA)[0]
        out.append(R[0, 0] - R0[0, 0])
    assert out == pytest.approx([0.5 * MU * 1.0, 0.5 * MU * 2.0], rel=1e-9)


# ---------------------------------------------------------------- the fixed-k_t default
KT = CAP / EPS                                   # k_t = mu*lam_ref/eps for lam_ref = 1 N: the same stick slope


def _kt_force(x, x0, ft, gap=GAP1, exact=False):
    """Tangential residual on the node (= the friction force, sign of the slip) and the committed force."""
    Xs, Xs0 = np.array([[x, gap]]), np.array([[x0, gap]])
    R, _K, _a, f = deformable_barrier_eval(Xs, XA, XB, dhat=DHAT, kappa=KAPPA, mu=MU, Xs0=Xs0, Xa0=XA, Xb0=XB,
                                           friction_kt=KT, ft_prev=np.atleast_1d(ft), return_ft=True,
                                           exact_friction_tangent=exact)
    R0 = deformable_barrier_eval(Xs, XA, XB, dhat=DHAT, kappa=KAPPA)[0]
    return float(R[0, 0] - R0[0, 0]), f


def test_kt_closed_stick_cycle_with_a_normal_force_change_does_no_work():
    """Shear by a at 1 N, raise the normal force to 4 N at fixed shear, unshear, lower to 1 N. The fixed-k_t
    law does no net work. Under the pressure-scaled law the external agent gets back mu*(N_hi - N_lo)*a^2/(2 eps) (the
    contact creates that energy; its documented property). ``work`` = the work done by the external agent."""
    a = 0.5 * EPS
    g_lo, g_hi = GAP1, DHAT - (4.0 / KAPPA) ** 0.5
    path = [(0.0, g_lo), (a, g_lo), (a, g_hi), (0.0, g_hi), (0.0, g_lo)]
    for law, expected in (("coulomb_kt", 0.0), ("coulomb", -MU * 3.0 * a * a / (2.0 * EPS))):
        x0, g0, state, work = 0.0, g_lo, np.zeros(1), 0.0
        for x, g in path[1:]:
            Xs, Xs0 = np.array([[x, g]]), np.array([[x0, g0]])
            kw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=Xs0, Xa0=XA, Xb0=XB)
            kw.update(dict(friction_kt=KT, ft_prev=state, return_ft=True) if law == "coulomb_kt"
                      else dict(uel_prev=state, return_uel=True))
            R, _K, _a, state_new = deformable_barrier_eval(Xs, XA, XB, **kw)
            R0 = deformable_barrier_eval(Xs, XA, XB, dhat=DHAT, kappa=KAPPA)[0]
            q_end = float(R[0, 0] - R0[0, 0])
            Rs, _K, _a, _s = deformable_barrier_eval(Xs0, XA, XB, **{**kw, "Xs0": Xs0})
            q_start = float(Rs[0, 0] - deformable_barrier_eval(Xs0, XA, XB, dhat=DHAT, kappa=KAPPA)[0][0, 0])
            work += 0.5 * (q_start + q_end) * (x - x0)            # the stick force is linear in x on each leg
            x0, g0, state = x, g, state_new
        assert work == pytest.approx(expected, abs=1e-15)


def test_kt_held_load_and_step_independence():
    """Half the cap held: the slip is F/k_t in the first step and does not creep; a proportional slip gives the same
    force in 1 to 4096 steps (stick and sliding)."""
    f, ft = _kt_force(0.5 * CAP / KT, 0.0, 0.0)
    assert f == pytest.approx(0.5 * CAP, rel=1e-12)
    for _ in range(5):
        f2, ft = _kt_force(0.5 * CAP / KT, 0.5 * CAP / KT, ft)
        assert f2 == pytest.approx(0.5 * CAP, rel=1e-12)
    for total in (0.5 * EPS, 2.0 * EPS):
        out = []
        for n in (1, 4, 64, 4096):
            x0, ft = 0.0, np.zeros(1)
            for i in range(n):
                x = total * (i + 1) / n
                f, ft = _kt_force(x, x0, ft)
                x0 = x
            out.append(f)
        assert out == pytest.approx([CAP * min(1.0, total / EPS)] * 4, rel=1e-12)


def test_kt_crossing_a_vertex_with_a_sub_yield_preload_keeps_the_force():
    x0 = 1.0 - 0.6 * EPS
    X = np.array([[x0, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_kt=KT)
    U = np.zeros(8)
    U[0] = 0.5 * EPS
    op.commit(U, None, 0.0, 1.0)
    forces = []
    for k in range(1, 11):
        U[0] = 0.5 * EPS + 0.02 * EPS * k
        forces.append(_force_x(op, U))
        op.commit(U, None, 0.0, 1.0)
    assert forces == pytest.approx([CAP * (0.5 + 0.02 * k) for k in range(1, 11)], rel=1e-6)


@pytest.mark.parametrize("sliding", [False, True])
@pytest.mark.parametrize("theta", [False, True])
def test_kt_exact_tangent_matches_finite_differences(sliding, theta):
    rng = np.random.default_rng(7 + sliding)
    xs, xa, xb, xs0, xa0, xb0, _uel = _random_pairs(rng, 6, sliding)
    ft = rng.uniform(-0.5, 0.5, 6) * CAP
    tab = rng.uniform(-0.01, 0.01, (6, 2)) if theta else None
    kw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, Xs0=xs0, Xa0=xa0, Xb0=xb0, friction_kt=KT, ft_prev=ft, theta_ab=tab)
    R, K, act = deformable_barrier_eval(xs, xa, xb, exact_friction_tangent=True, **kw)
    assert act.all()
    X6, h = np.c_[xs, xa, xb], 1e-9
    for j in range(6):
        Xp, Xm = X6.copy(), X6.copy()
        Xp[:, j] += h; Xm[:, j] -= h
        fd = (deformable_barrier_eval(Xp[:, 0:2], Xp[:, 2:4], Xp[:, 4:6], **kw)[0]
              - deformable_barrier_eval(Xm[:, 0:2], Xm[:, 2:4], Xm[:, 4:6], **kw)[0]) / (2 * h)
        assert np.abs(K[:, :, j] - fd).max() < 1e-5 * np.abs(K).max()


@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
def test_slip_at_a_shared_vertex_does_not_depend_on_the_edge(law):
    """Nodal rotations: two edges that rotate differently over the step and
    end collinear. A node at their shared vertex gets the same slip from either edge (the nodal rotation at the vertex),
    where each edge's own rotation would differ by g*(theta_A - theta_B)."""
    X = np.array([[1.0, GAP1], [-1.0, 0.002], [1.0, 0.0], [3.0, -0.003]])     # start: the two edges tilted
    kw = dict(dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU, exact_friction_tangent=False)
    kw.update(dict(friction_kt=KT) if law == "coulomb_kt" else dict(friction_law="coulomb", friction_eps=EPS))
    op = DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], **kw)
    U = np.zeros(8)
    op.commit(U, None, 0.0, 1.0)
    V = U.copy()
    V[3], V[7] = -0.002, 0.003                                                 # end: both edges along x
    th = op._nodal_rotations(V)
    xs, xs0 = (X[0] + V[0:2])[None], X[0][None]
    out = {}
    for a, b in ((1, 2), (2, 3)):
        xa, xb = (X[a] + V[2 * a:2 * a + 2])[None], (X[b] + V[2 * b:2 * b + 2])[None]
        for name, tab in (("nodal", th[[a, b]][None]), ("own", None)):
            ekw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=xs0, Xa0=X[a][None], Xb0=X[b][None],
                       theta_ab=tab)
            ekw.update(dict(friction_kt=1.0, ft_prev=np.zeros(1), return_ft=True))   # k_t = 1: state = slip
            out[(a, name)] = float(deformable_barrier_eval(xs, xa, xb, **ekw)[3][0])
    assert abs(out[(1, "nodal")] - out[(2, "nodal")]) < 1e-18
    assert abs(out[(1, "own")] - out[(2, "own")]) > 1e-7                     # g*(theta_A - theta_B) ~ 4.8e-7 mm


def test_the_start_contacts_do_not_touch_the_frozen_pairing():
    """The search for the contacts at the start must leave no row in the pairing of the step. A node outside the band at the first evaluation must be unclassified until it enters the band; then it carries
    the full normal force on its own edge."""
    X = np.array([[0.5, 0.5], [9.5, GAP1], [0.0, 0.0], [1.0, 0.0], [9.0, 0.0], [10.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0, 1], [[2, 3], [4, 5]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_kt=KT, freeze_pairing=True)
    U = np.zeros(12)
    r = op.residual(U, None, 0.0, 1.0)                                           # node 0 far above: no row
    assert not any(d in (0, 1) for d in r.gdofs)
    U[1] = GAP1 - 0.5                                                            # node 0 lands on edge (2, 3)
    r = op.residual(U, None, 0.0, 1.0)
    R = np.zeros(12); np.add.at(R, r.gdofs, r.values)
    assert R[1] == pytest.approx(-1.0, rel=1e-9)                                 # 1 N on node 0
    assert abs(R[5] + R[7] - 1.0) < 1e-9                                         # all reacted on edge (2, 3)


def test_a_checkpoint_before_the_first_evaluation_keeps_the_start_contacts():
    """A checkpoint saved by a new operator must include the contacts of the reference configuration."""
    X = np.array([[0.999, GAP1], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0]])
    mk = lambda: DeformableBarrierContact2D(X, [0], [[1, 2], [2, 3]], dof_per_node=2, dhat=DHAT,  # noqa: E731
                                            kappa=KAPPA, mu=MU, friction_kt=KT)
    U = np.zeros(8)
    U[0] = 0.0011                                                                # slide onto the next edge
    ref = _force_x(mk(), U)
    restored = mk()
    restored.set_friction_state(mk().friction_state())
    assert _force_x(restored, U) == pytest.approx(ref, rel=1e-12)
    assert ref == pytest.approx(CAP, rel=1e-9)                                   # in contact from the start
