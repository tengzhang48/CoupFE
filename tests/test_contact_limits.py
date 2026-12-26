"""Limits of the contact operators: starts behind a wall or in touch, collapsed edges, steps and numbers that are
not finite, checkpoints of another law, and settings that would switch contact off without a message."""

import numpy as np
import pytest

from coupfe.assembly import assemble as drivers
from coupfe.assembly.assemble import newton_solve, solve_dynamics_adaptive, tangent_predictor
from coupfe.assembly.distributed import _check_contact_spec
from coupfe.operators import contact3d
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import (
    DeformableBarrierContact2D,
    HalfSpace,
    MovingHalfSpace,
    RigidBarrierContact,
    deformable_barrier_eval,
)
from coupfe.operators.contact3d import DeformableBarrierContact3D, accd_toi, tri_barrier_eval
from coupfe.operators.contact_search import candidate_pairs
from coupfe.operators.contact_semismooth import SemismoothFrictionSolver, solve_friction_semismooth

EDGE = np.array([[0.5, 0.04], [0.0, 0.0], [1.0, 0.0]])
FACE = np.array([[0.2, 0.2, 0.05], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def edge_contact(X=EDGE, edges=((1, 2),), **kw):
    return DeformableBarrierContact2D(X, [0], edges, dof_per_node=2, **kw)


def face_contact(X=FACE, edges=(), **kw):
    return DeformableBarrierContact3D(X, [0], [(1, 2, 3)], np.reshape(edges, (-1, 2)), dof_per_node=3, **kw)


def wall_contact(y, wall=None, **kw):
    wall = HalfSpace([0.0, 0.0], [0.0, 1.0]) if wall is None else wall
    return RigidBarrierContact(np.array([[0.0, y]]), [0], wall, dof_per_node=2, dhat=0.05, **kw)


# ------------------------------------------------------------------ friction
def test_carried_force_flips_on_the_same_edge_listed_the_other_way():
    op = edge_contact(edges=((1, 2), (2, 1)), mu=0.3, friction_kt=10.0)
    op._ab_commit[0] = (1, 2)
    op._init_contact_edges_pending = False
    for (a, b), sign in (((1, 2), 1.0), ((2, 1), -1.0)):
        gd = np.array([[0, 1, 2 * a, 2 * a + 1, 2 * b, 2 * b + 1]])
        force, fresh = op._carried((gd,) + (None,) * 7 + (np.array([0]),), np.array([2.0]))
        assert force[0] == sign * 2.0 and not fresh[0]


@pytest.mark.parametrize("law", ["coulomb_kt", "coulomb"])
def test_gauss_newton_tangent_of_a_new_contact_has_the_entry_weight(law):
    """In stick the friction force is linear in the tangential motion of the node, so the approximate tangent
    must give its slope."""
    dhat, y0, y = 0.05, 0.1, 0.0495
    state = (dict(friction_kt=100.0, ft_prev=np.zeros(1)) if law == "coulomb_kt"
             else dict(eps=1.0, uel_prev=np.zeros(1)))

    def evaluate(x):
        return deformable_barrier_eval(
            np.array([[x, y]]), EDGE[1:2], EDGE[2:3], dhat=dhat, kappa=1e9, mu=0.5, Xs0=np.array([[0.5, y0]]),
            Xa0=EDGE[1:2], Xb0=EDGE[2:3], fresh=np.array([True]), **state)

    h = 1e-6
    slope = (evaluate(0.5 + h)[0][0, 0] - evaluate(0.5 - h)[0][0, 0]) / (2 * h)
    assert evaluate(0.5)[1][0, 0, 0] == pytest.approx(slope, rel=1e-6)
    if law == "coulomb_kt":
        assert slope == pytest.approx(100.0 * (dhat - y) / (y0 - y))


def test_a_node_that_starts_behind_the_edge_is_not_entering_from_outside():
    def slope(y0):
        def force(x):
            return deformable_barrier_eval(
                np.array([[x, 0.04]]), EDGE[1:2], EDGE[2:3], dhat=0.05, kappa=1e9, mu=0.5,
                Xs0=np.array([[0.5, y0]]), Xa0=EDGE[1:2], Xb0=EDGE[2:3], fresh=np.array([True]),
                friction_kt=100.0, ft_prev=np.zeros(1))[0][0, 0]
        return (force(0.501) - force(0.499)) / 0.002

    assert slope(-0.1) == pytest.approx(100.0)                      # the whole step counts
    assert slope(0.1) == pytest.approx(100.0 * 0.01 / 0.06)         # the part after entry


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("exact", [False, True])
def test_stick_without_normal_force_is_finite_in_3d(compiled, exact, monkeypatch):
    if compiled and not contact3d._HAS_NUMBA:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", compiled)
    for kappa in (0.0, 1e-320):
        op = face_contact(dhat=0.06, kappa=kappa, mu=0.3, friction_kt=1.0, exact_friction_tangent=exact)
        assert np.all(np.isfinite(op.residual(np.zeros(12), None, 0, 0).values))
        assert np.all(np.isfinite(op.tangent(np.zeros(12), None, 0, 0).values))


def test_raw_2d_kernel_refuses_a_state_of_the_wrong_shape_or_law():
    points = dict(dhat=0.05, kappa=1.0, mu=0.3, Xs0=EDGE[:1], Xa0=EDGE[1:2], Xb0=EDGE[2:3])
    X = (EDGE[:1], EDGE[1:2], EDGE[2:3])
    with pytest.raises(ValueError, match="shape"):
        deformable_barrier_eval(*X, friction_kt=1.0, ft_prev=np.zeros((1, 2)), **points)
    with pytest.raises(ValueError, match="return_ft"):
        deformable_barrier_eval(*X, friction_kt=1.0, ft_prev=np.zeros(1), return_uel=True, **points)
    with pytest.raises(ValueError, match="return_uel"):
        deformable_barrier_eval(*X, uel_prev=np.zeros(1), return_ft=True, **points)
    with pytest.raises(ValueError, match="Xa0"):
        deformable_barrier_eval(*X, friction_kt=1.0, ft_prev=np.zeros(1), **dict(points, Xa0=None))


def test_raw_3d_kernel_checks_the_stencil_before_the_compiled_code():
    numba_kernels = pytest.importorskip("coupfe.operators.contact3d_numba")
    P, A, B, C = (FACE[i:i + 1] for i in range(4))
    X0 = FACE[None]
    call = dict(friction_kt=5.0, ft_prev=np.zeros((1, 3)))

    def compiled(points, X0):
        return numba_kernels.tri_barrier_eval_nb(*points, 0.06, 10.0, np.zeros(1), 0.3, 0.0, X0, False, True, **call)

    for bad in (None, X0[:, :3], np.zeros((2, 4, 3))):
        with pytest.raises(ValueError, match="X0"):
            compiled((P, A, B, C), bad)
    with pytest.raises(ValueError, match="shape"):
        compiled((P, A[:, :2], B, C), X0)
    moved = P + [[1e-3, 0.0, 0.0]]
    reference = tri_barrier_eval(moved, A, B, C, dhat=0.06, kappa=10.0, mu=0.3, X0=X0, **call)
    as_lists = compiled([p.tolist() for p in (moved, A, B, C)], X0.astype(np.float32).astype(float).tolist())
    np.testing.assert_allclose(as_lists[0], reference[0], atol=1e-7)


# ------------------------------------------------------------------ collision bound
def test_wall_with_a_speed_bound_does_not_block_a_node_below_the_gap_floor():
    """At rest or moving away, the sweep must allow the step; moving into the wall it must not."""
    y = 2.5e-5                                                      # half of the floor 1e-3 dhat
    up, down = np.array([0.0, 1e-3]), np.array([0.0, -1e-3])
    rest = MovingHalfSpace(lambda t: np.zeros(2), [0.0, 1.0], max_speed=1e-3)
    away = MovingHalfSpace(lambda t: np.array([0.0, -1e-3 * t]), [0.0, 1.0], max_speed=1e-3)
    for wall in (rest, away):
        assert wall_contact(y, wall).max_step(np.zeros(2), np.zeros(2), 1e-3, 1e-3) == 1.0
        assert wall_contact(y, wall).max_step(np.zeros(2), up, 1e-3, 1e-3) == 1.0
    alpha = wall_contact(y, rest).max_step(np.zeros(2), down, 1e-3, 1e-3)
    assert 0.0 < alpha * 1e-3 < 0.51 * y                            # keeps half of the gap


@pytest.mark.parametrize("moving", [False, True])
def test_nodes_that_passed_through_a_shell_do_not_block_the_step(moving):
    shell = (MovingHalfSpace(lambda t: np.zeros(2), [0.0, 1.0], thickness=0.05, max_speed=0.0) if moving
             else HalfSpace([0.0, 0.0], [0.0, 1.0], thickness=0.05))
    passed, facing = wall_contact(-0.1, shell), wall_contact(0.04, shell)
    down = np.array([0.0, -1.0])
    for time in ((1.0,), (1.0, 1.0)) if moving else ((), (1.0,), (1.0, 1.0)):
        assert passed.max_step(np.zeros(2), down, *time) == 1.0
        assert facing.max_step(np.zeros(2), down, *time) < 0.04
    assert passed.is_separated(np.zeros(2), 1.0)
    assert not wall_contact(-0.01, shell).is_separated(np.zeros(2), 1.0)


@pytest.mark.parametrize("make,n", [(edge_contact, 6), (face_contact, 12), (lambda: wall_contact(0.04), 2)])
def test_a_step_that_is_not_finite_is_not_allowed(make, n):
    for bad in (np.nan, np.inf):
        step = np.zeros(n)
        step[1] = bad
        assert make().max_step(np.zeros(n), step) == 0.0
    assert make().max_step(np.zeros(n), np.zeros(n)) == 1.0


@pytest.mark.parametrize("compiled", [False, True])
def test_a_pair_that_starts_in_touch_cannot_move_through(compiled, monkeypatch):
    if compiled and not contact3d._HAS_NUMBA:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", compiled)
    touching = FACE.copy()
    touching[0, 2] = 0.0
    step = np.zeros(12)
    step[2] = -1.0
    assert face_contact(touching, dhat=0.05).max_step(np.zeros(12), step) == 0.0
    assert face_contact(touching, dhat=0.05).max_step(np.zeros(12), np.zeros(12)) == 1.0
    crossed = np.array([[0.2, 0.2, 0.0], [0.8, 0.2, 0.0], [0.5, 0.0, 0.0], [0.5, 0.6, 0.0]])
    edges = DeformableBarrierContact3D(crossed, [], np.zeros((0, 3), int), [(0, 1), (2, 3)], dhat=0.05)
    step = np.zeros(12)
    step[[2, 5]] = -1.0
    assert edges.max_step(np.zeros(12), step) == 0.0


@pytest.mark.parametrize("compiled", [False, True])
def test_rounding_of_a_touching_pair_does_not_open_a_way_through(compiled, monkeypatch):
    if compiled and not contact3d._HAS_NUMBA:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", compiled)
    rng = np.random.default_rng(5)
    for _ in range(100):
        X = rng.normal(size=(4, 3))
        w = rng.dirichlet(np.ones(3))
        X[0] = w @ X[1:]                                            # on the face, up to rounding
        step = np.zeros((4, 3))
        step[0] = rng.normal(size=3)
        assert face_contact(X, dhat=0.05).max_step(np.zeros(12), step.ravel()) == 0.0


def test_time_of_impact_inside_the_offset_is_zero():
    x0 = np.array([[0.0, 0.0, 0.01], [0.0, 0.0, 0.0]])
    dx = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]])

    def squared(x):
        return float(((x[0] - x[1]) ** 2).sum())

    assert accd_toi(x0, dx, squared, offset=0.02) == 0.0
    assert 0.0 < accd_toi(x0, dx, squared, offset=0.005) < 0.005


def test_collapsed_edge_at_a_corner_gives_no_normal():
    X = np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    op = edge_contact(X, edges=((1, 2), (2, 3)))
    with np.errstate(all="raise"):
        assert op._node_normal(np.zeros(8), 2) is None


def test_search_keeps_a_vertex_at_the_edge_of_the_band():
    rng = np.random.default_rng(3)
    dhat = 0.05
    for shift in rng.uniform(-50.0, 50.0, 200):
        x = np.array([[shift, dhat * (1 - 1e-15)], [shift - 0.5, 0.0], [shift + 0.5, 0.0]])
        turned = x[:, ::-1]
        for pos in (x, turned):
            assert 0 in candidate_pairs(pos, [0], [(1, 2)], dhat)
    with pytest.raises(ValueError, match="2D"):
        candidate_pairs(FACE, [0], [(1, 2)], dhat)
    with pytest.raises(ValueError, match="dhat"):
        candidate_pairs(EDGE, [0], [(1, 2)], np.nan)


# ------------------------------------------------------------------ settings and checkpoints
@pytest.mark.parametrize("make", [edge_contact, face_contact, lambda **kw: wall_contact(0.04, **kw)])
@pytest.mark.parametrize("bad", [
    dict(kappa=-1.0), dict(kappa=np.nan), dict(mu=-0.3), dict(mu=np.nan), dict(mu=0.3, friction_kt=np.inf),
    dict(mu=0.3, friction_kt=-1.0), dict(mu=0.3, friction_law="coulomb", friction_eps=0.0),
    dict(mu=0.3, friction_law="coulomb", friction_eps=np.inf)])
def test_settings_that_would_change_contact_silently_raise(make, bad):
    with pytest.raises(ValueError, match="kappa|mu|friction"):
        make(**bad)


@pytest.mark.parametrize("make", [edge_contact, face_contact])
def test_band_must_be_positive(make):
    for dhat in (0.0, -0.05, np.nan, np.inf):
        with pytest.raises(ValueError, match="dhat"):
            make(dhat=dhat)


def test_surface_and_obstacle_settings_are_checked():
    with pytest.raises(ValueError, match="eta"):
        edge_contact(eta=1.5)
    with pytest.raises(ValueError, match="more than once"):
        face_contact(edges=[(1, 2), (2, 1)])
    with pytest.raises(ValueError, match="node index"):
        face_contact(edges=[(1, 4)])
    for bad in (dict(constraint_tol=1.0), dict(thickness=-1.0), dict(half_width=0.0)):
        with pytest.raises(ValueError, match=next(iter(bad))):
            HalfSpace([0.0, 0.0], [0.0, 1.0], **bad)
    with pytest.raises(ValueError, match="normal"):
        HalfSpace([0.0, 0.0], [0.0, 0.0])
    with pytest.raises(ValueError, match="half_width"):
        HalfSpace([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], half_width=1.0)


def test_elastic_stiffness_needs_the_normalized_barrier():
    """The contact force of the same problem in metres and in millimetres is the same."""
    class Spring:
        def __init__(self, k):
            self.k = k

        def tangent(self, U, state, t, dt):
            return Tangent(np.array([1]), np.array([1]), np.array([self.k]))

    with pytest.raises(ValueError, match="ppf_norm"):
        wall_contact(0.02, elastic_op=Spring(1.0))
    force = []
    for length, k in ((1.0, 3.0), (1000.0, 3.0e-3)):
        op = RigidBarrierContact(np.array([[0.0, 0.02 * length]]), [0], HalfSpace([0.0, 0.0], [0.0, 1.0]),
                                 dof_per_node=2, dhat=0.05 * length, kappa=k, ppf_norm=True, elastic_op=Spring(k))
        force.append(op.residual(np.zeros(2), None, 1.0, 1.0).values[1])
    assert force[0] < 0.0 and force[0] == pytest.approx(force[1])


@pytest.mark.parametrize("make", [edge_contact, face_contact])
def test_checkpoint_of_the_other_law_or_with_nan_is_refused(make):
    kt = make(mu=0.3, friction_kt=5.0)
    state = kt.friction_state()
    with pytest.raises(ValueError, match="law"):
        make(mu=0.3, friction_law="coulomb").set_friction_state(state)
    before = kt.friction_state()
    bad = dict(state, x0=state["x0"].copy())
    bad["x0"].flat[0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        kt.set_friction_state(bad)
    np.testing.assert_array_equal(kt.friction_state()["x0"], before["x0"])


def test_2d_checkpoint_with_an_unknown_node_is_refused():
    op = edge_contact(mu=0.3, friction_kt=5.0)
    state = op.friction_state()
    with pytest.raises(ValueError, match="node index"):
        op.set_friction_state(dict(state, ab_commit=np.array([[1, 7]])))


def test_semismooth_solver_needs_the_reaction_of_fixed_normal_dofs():
    import scipy.sparse as sp

    K = sp.csr_matrix(np.diag([2.0, 2.0]))
    good = dict(fixed_dofs=[1], contact_tan_dofs=[0], normal_dofs=[1], mu=0.3)
    f = np.array([0.1, 0.0])
    assert solve_friction_semismooth(K, f, fixed_vals=[0.0], **good).converged
    for bad, word in ((dict(normal_dofs=[0]), "fixed_dofs"), (dict(mu=-0.3), "mu"), (dict(r=0.0), "r "),
                      (dict(normal_dofs=[]), "same contact nodes")):
        with pytest.raises(ValueError, match=word):
            solve_friction_semismooth(K, f, fixed_vals=[0.0], **dict(good, **bad))
        with pytest.raises(ValueError, match=word):
            SemismoothFrictionSolver(K, **dict(good, **bad))


@pytest.mark.parametrize("kind,extra,word", [
    ("barrier", {"all_primitive": True}, "all_primitive"), ("barrier", {"friction_persistent": True}, "persistent"),
    ("barrier", {"kapa": 3.0}, "kapa"), ("barier", {}, "kind"), ("penalty", {"mu": 0.3}, "mu"),
    ("penalty", {"dhat": 0.1}, "dhat"), ("barrier", {"mass": 1.0}, "mass"), ("barrier 3D", {"eta": 0.5}, "eta")])
def test_distributed_contact_settings_are_not_ignored(kind, extra, word):
    with pytest.raises(ValueError, match=word):
        _check_contact_spec(dict(extra, kind=kind, nodes_ref=0, edges=0), kind)


def test_distributed_contact_settings_that_the_operators_take():
    _check_contact_spec(dict(kind="penalty", nodes_ref=0, secondary=0, edges=0, k=1.0, mu=0.0), "penalty")
    _check_contact_spec(dict(nodes_ref=0, secondary=0, edges=0, mu=0.3, friction_kt=1.0, body_id=0, mass=None), "barrier")


# ------------------------------------------------------------------ solvers
class Platen:
    """Two DOFs: a driven platen u0 and a body u1 on a spring that pulls it to 1. The gap 1 + u1 - u0 must
    stay above 1e-4."""

    def residual(self, U, state, t, dt):
        return Residual(np.array([0, 1]), np.array([0.0, U[1] - 1.0]))

    def tangent(self, U, state, t, dt):
        return Tangent(np.array([0, 1]), np.array([0, 1]), np.array([1e-9, 1.0]))

    def max_step(self, U, dU):
        margin, closing = 1.0 + U[1] - U[0] - 1e-4, dU[0] - dU[1]
        return 1.0 if closing <= 0.0 or margin >= closing else max(margin / closing, 0.0)

    def commit(self, U, state, t, dt):
        return state


def test_prescribed_motion_is_tried_again_after_the_body_has_moved_away():
    U, _, _, info = newton_solve([Platen()], np.array([0.9999, 0.0]), None, 2, {0: 1.2}, return_info=True,
                                 on_failure="return")
    assert info.converged, info.failure
    np.testing.assert_allclose(U, [1.2, 1.0])
    _, _, _, info = newton_solve([Platen()], np.array([0.9999, 0.0]), None, 2, {0: 2.5}, return_info=True,
                                 on_failure="return")
    assert info.failure == "prescribed_blocked"


def test_predictor_stays_in_front_of_a_contact_surface():
    U = tangent_predictor([wall_contact(0.5)], np.zeros(2), None, 2, {0: 0.0, 1: -1.0})
    assert -0.5 < U[1] < 0.0


@pytest.mark.parametrize("error", [RuntimeError("singular"), None])
def test_predictor_without_a_linear_solution_starts_as_without_it(error, monkeypatch):
    def broken(K, r):
        if error is not None:
            raise error
        return np.full(len(r), np.nan)

    monkeypatch.setattr(drivers, "linear_solve", broken)
    U = tangent_predictor([Platen()], np.array([0.1, 0.2]), None, 2, {0: 0.3})
    np.testing.assert_array_equal(U, [0.1, 0.2])
    _, _, _, info = newton_solve([Platen()], np.array([0.1, 0.2]), None, 2, {0: 0.3}, predictor="tangent",
                                 on_failure="return", return_info=True)
    assert info.failure in ("linear_solve", "nonfinite") and not info.committed


@pytest.mark.parametrize("order", [(0.5, np.nan), (np.nan, 0.5)])
def test_a_collision_bound_that_is_not_a_number_blocks_the_step(order):
    class Bound(Platen):
        def __init__(self, value):
            self.value = value

        def max_step(self, U, dU):
            return self.value

    assert drivers._step_bound([Bound(v) for v in order], np.zeros(2), np.ones(2), 1.0) == 0.0


def test_affine_solve_refuses_a_start_behind_a_moving_wall():
    """The wall has passed the node. A strong spring would pull it to the other side in one step."""
    from coupfe.constraints import ConstraintRelation

    class Spring:
        def residual(self, U, state, t, dt):
            return Residual(np.arange(2), 1e6 * (U - 1.5))

        def tangent(self, U, state, t, dt):
            return Tangent(np.arange(2), np.arange(2), np.full(2, 1e6))

    wall = MovingHalfSpace(lambda t: np.array([0.0, t]), [0.0, 1.0], max_acceleration=0.0)
    op = wall_contact(0.5, wall)
    relation = ConstraintRelation(0, (1,), (1.0,))
    _, _, _, info = newton_solve([op, Spring()], np.zeros(2), None, 2, {}, constraints=[relation], t=1.0, return_info=True,
                                 on_failure="return")
    assert info.failure == "ccd_blocked"


def test_adaptive_dynamics_does_not_ignore_on_failure():
    with pytest.raises(ValueError, match="on_failure"):
        solve_dynamics_adaptive([Platen()], np.zeros(2), 2, {}, t_end=1.0, dt_init=1.0, on_failure="return")
