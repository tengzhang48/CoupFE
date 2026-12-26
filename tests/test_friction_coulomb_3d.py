"""Known-answer tests of the Coulomb friction law of the 3D contact (vertex-face and edge-edge; numpy and numba
kernels, and the operator on both).

The law: the force mu*lam_n*u*/max(eps', |u*|) on the trial elastic slip u* = P(r - Q(r0 - u_prev)), with Q the
rotation of the face (vertex-face) or of the edge pair (edge-edge) over the step; the state is committed per pair
and returned radially to |u| <= eps'; a pair new in contact, or on a feature neither the same as nor adjacent to
the committed one, is fresh (only the slip after it touched counts).  Two laws: "coulomb_kt", the default
(eps' = mu*lam_n/k_t, the force carried with the fixed stick stiffness k_t), and "coulomb" by explicit name
(eps' = eps, the elastic slip carried).  The operator scenes run both laws with k_t = KT = mu*lam_ref/eps for
lam_ref = 1 N, so at their normal force of 1 N the two laws give the same numbers; where the normal force differs
(the normal-load cycle, the path parity) the laws differ, and the tests say how.
"""
import math

import numpy as np
import pytest

from coupfe.operators import contact3d as c3
from coupfe.operators.contact3d import DeformableBarrierContact3D, edge_edge_barrier_eval, tri_barrier_eval

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e9, 0.3, 1.0e-4
GAP1 = DHAT - (1.0 / KAPPA) ** 0.5            # gap with a normal force of 1 N
GAP2 = DHAT - (2.0 / KAPPA) ** 0.5            # gap with a normal force of 2 N
CAP = MU * 1.0
KT = CAP / EPS                                # k_t = mu*lam_ref/eps with lam_ref = 1 N: the laws agree at 1 N
TA, TB, TC = np.array([-5.0, -5.0, 0.0]), np.array([5.0, -5.0, 0.0]), np.array([0.0, 5.0, 0.0])
DEVS = ["numpy", "numba"]
LAWS = ["coulomb_kt", "coulomb"]


def _st(u, law):
    """The carried state of a kernel call for an elastic slip ``u``: the force KT*u for the fixed-stiffness law."""
    return u if law == "coulomb" else KT * np.asarray(u)


def _rot(axis, deg):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    t = math.radians(deg)
    K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K


# ------------------------------------------------------------------------------------------------ kernels
def _kernel(kind, dev, X, X0, uel, *, mu=MU, fresh=None, exact=False, exact_n=False, return_uel=False, kt=None):
    """One call of the vertex-face ("vf") or edge-edge ("ee") kernel of ``dev`` on stencils X/X0 (n,4,3).  With
    ``kt`` the fixed-stiffness law: ``uel`` is then the carried force and ``return_uel`` returns the committed
    force (the kernels' ``ft_prev``/``return_ft``), on every back end."""
    X = np.asarray(X, float)
    n = X.shape[0]
    cols = [np.ascontiguousarray(X[:, k]) for k in range(4)]
    X0 = np.ascontiguousarray(np.asarray(X0, float))
    fric = mu > 0.0
    if not fric:
        law_kw = {}
    elif kt is not None:
        law_kw = dict(friction_kt=kt, ft_prev=uel, return_ft=return_uel)
    else:
        law_kw = dict(uel_prev=uel, return_uel=return_uel)
    if dev == "numpy":
        f = tri_barrier_eval if kind == "vf" else edge_edge_barrier_eval
        return f(*cols, dhat=DHAT, kappa=KAPPA, mu=mu, eps=EPS, X0=X0 if fric else None, fresh=fresh,
                 exact_tangent=exact_n, exact_friction_tangent=exact, **law_kw)
    nb = pytest.importorskip("coupfe.operators.contact3d_numba")
    kw = dict(fresh=fresh, **law_kw) if fric else {}
    f = nb.tri_barrier_eval_nb if kind == "vf" else nb.edge_edge_barrier_eval_nb
    return f(*cols, DHAT, KAPPA, np.zeros(n), mu, EPS, X0, False, fric, exact_n, exact_friction_tangent=exact, **kw)


def _friction(kind, dev, X, X0, uel, **kw):
    """Friction force on the secondary (the vertex of a vertex-face pair, edge P of an edge pair) (n,3), as it
    enters the residual: R(mu) - R(0) on node 0 (vf) or nodes 0 + 1 (ee)."""
    Rf = _kernel(kind, dev, X, X0, uel, **kw)[0]
    R0 = _kernel(kind, dev, X, X0, uel, mu=0.0)[0]
    d = Rf - R0
    return d[:, 0:3] if kind == "vf" else d[:, 0:3] + d[:, 3:6]


def _vf_stencil(x=0.2, y=0.1, gap=GAP1):
    return np.array([[x, y, gap], TA, TB, TC])


def _ee_stencil(x=0.1, gap=GAP1):
    return np.array([[x, -1.0, gap], [x, 1.0, gap], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])


def _stencil(kind, **kw):
    return _vf_stencil(**kw) if kind == "vf" else _ee_stencil(**kw)


def _shift_secondary(kind, X, d):
    """Move the secondary side (vertex, or both nodes of edge P) of stencil X by d."""
    X = X.copy()
    X[0] += d
    if kind == "ee":
        X[1] += d
    return X


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_force_does_not_depend_on_the_number_of_steps(kind, dev, law):
    kt = KT if law == "coulomb_kt" else None
    for total, expected in ((0.5 * EPS, 0.5 * CAP), (2.0 * EPS, CAP)):
        out = []
        for nsteps in (1, 3, 512):
            X0, uel = _stencil(kind), np.zeros((1, 3))
            for i in range(nsteps):
                X = _shift_secondary(kind, _stencil(kind), [total * (i + 1) / nsteps, 0.0, 0.0])
                f = _friction(kind, dev, X[None], X0[None], uel, kt=kt)[0]
                uel = _kernel(kind, dev, X[None], X0[None], uel, return_uel=True, kt=kt)[3]
                X0 = X
            out.append(f[0])
        assert out == pytest.approx([expected] * 3, rel=1e-9)


def test_reversal_crosses_the_cone_over_twice_the_elastic_slip():
    X0, uel = _vf_stencil(), np.zeros((1, 3))
    for x in np.linspace(0, 3 * EPS, 31)[1:]:
        X = _vf_stencil(0.2 + x)
        f = _friction("vf", "numpy", X[None], X0[None], uel)[0]
        uel = _kernel("vf", "numpy", X[None], X0[None], uel, return_uel=True)[3]
        X0 = X
    assert f[0] == pytest.approx(CAP)
    for back, expected in ((EPS, 0.0), (2 * EPS, -CAP), (2.5 * EPS, -CAP)):
        f = _friction("vf", "numpy", _vf_stencil(0.2 + 3 * EPS - back)[None], X0[None], uel)[0]
        assert f[0] == pytest.approx(expected, abs=1e-9)


# ------------------------------------------------------------------------------------------- objectivity
@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_rigid_rotation_of_both_bodies_gives_no_friction(kind, dev):
    """Rotating the whole pair rigidly (both bodies) from a state without slip must give no friction."""
    X0 = _stencil(kind)
    for deg in (0.1, 1.0, 10.0, 60.0):
        X = X0 @ _rot([1.0, 0.3, 0.2], deg).T + np.array([0.3, -0.2, 0.7])
        q = _friction(kind, dev, X[None], X0[None], np.zeros((1, 3)))[0]
        assert np.abs(q).max() <= 1e-10


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_preload_turns_with_a_rigid_rotation(kind, dev):
    """A carried elastic slip (0.5 eps, force 0.15 N) turns with the pair: after a rigid rotation of both bodies the
    force is R times the force before (a spin of 90 degrees about the normal and a general rotation of 35 degrees).
    Before: the force kept its old direction (projection without rotation)."""
    X0 = _stencil(kind)
    uel = np.array([[0.5 * EPS, 0.0, 0.0]])
    q0 = _friction(kind, dev, X0[None], X0[None], uel)[0]
    assert q0 == pytest.approx([0.5 * CAP, 0.0, 0.0], abs=1e-12)
    cpt = np.array([X0[0, 0], 0.1 if kind == "vf" else 0.0, 0.0])
    for axis, deg in (([0.0, 0.0, 1.0], 90.0), ([1.0, 0.3, 0.2], 35.0)):
        R = _rot(axis, deg)
        X = (X0 - cpt) @ R.T + cpt
        q1 = _friction(kind, dev, X[None], X0[None], uel)[0]
        assert np.abs(q1 - R @ q0).max() <= 1e-9 * CAP


def _sliding_state(kind, rng, slip_scale):
    """A pair mid-step: the face/edges rotated by a small angle over the step, the secondary slid by
    slip_scale*eps, a carried slip of 0.6 eps."""
    X = _stencil(kind, **({"x": 0.3, "y": -0.2} if kind == "vf" else {"x": 0.2}))
    R0 = _rot(rng.standard_normal(3), 0.5)
    c = X.mean(0)
    X0 = (X - c) @ R0.T + c
    X0 = _shift_secondary(kind, X0, -slip_scale * EPS * np.array([0.8, 0.6, 0.0]))
    uel = np.array([[0.36, -0.48, 0.0]]) * EPS
    return X, X0, uel


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
@pytest.mark.parametrize("slip_scale", [0.2, 3.0])           # stick, sliding
def test_superposed_rigid_motion_turns_the_force_of_a_preloaded_pair(kind, dev, slip_scale, law):
    """Objectivity of the whole law: a rigid motion superposed on the current configuration of a preloaded pair,
    in stick or sliding, turns the friction force with it and keeps its size (u*' = R u* exactly, since the
    feature rotation becomes R Q); both laws."""
    rng = np.random.default_rng(3)
    X, X0, uel = _sliding_state(kind, rng, slip_scale)
    kt = KT if law == "coulomb_kt" else None
    uel = _st(uel, law)
    q = _friction(kind, dev, X[None], X0[None], uel, kt=kt)[0]
    assert np.linalg.norm(q) > 0.1 * CAP
    for axis, deg in (([0.0, 0.0, 1.0], 90.0), ([1.0, -0.4, 0.3], 50.0), ([0.2, 1.0, 0.0], 170.0)):
        R = _rot(axis, deg)
        Xr = X @ R.T + np.array([1.0, 2.0, -3.0])
        qr = _friction(kind, dev, Xr[None], X0[None], uel, kt=kt)[0]
        assert np.abs(qr - R @ q).max() <= 1e-9 * CAP
        assert abs(np.linalg.norm(qr) - np.linalg.norm(q)) <= 1e-9 * CAP


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_a_flip_by_half_a_turn_turns_the_force_without_nan(kind, dev):
    """A rare case: the whole preloaded pair turned by exactly 180 degrees about an in-plane axis (the normal
    reverses, n = -n0, where the smallest rotation between the normals is not unique and its formula divides by
    zero).  The force is R times the force before, finite."""
    X0 = _stencil(kind)
    uel = np.array([[0.3 * EPS, 0.4 * EPS, 0.0]])
    q0 = _friction(kind, dev, X0[None], X0[None], uel)[0]
    cpt = np.array([X0[0, 0], 0.1 if kind == "vf" else 0.0, 0.0])
    for axis in ([1.0, 0.0, 0.0], [0.6, 0.8, 0.0]):
        R = _rot(axis, 180.0)
        X = (X0 - cpt) @ R.T + cpt
        q1 = _friction(kind, dev, X[None], X0[None], uel)[0]
        assert np.all(np.isfinite(q1))
        assert np.abs(q1 - R @ q0).max() <= 1e-9 * CAP


@pytest.mark.parametrize("dev", DEVS)
def test_the_slip_does_not_depend_on_which_face_at_a_shared_edge_is_paired(dev):
    """Two faces of a surface that bends into a ridge during the step share the edge under a vertex, which then
    has the same closest point on either face (on aligned meshes "closest" pairing switches between them from one
    Newton iteration to the next).  With the nodal rotations interpolated at the contact (what the operators pass)
    the friction force is the same for either face; with each face's own rotation it would differ by the
    difference of the two faces' rotations times the gap, and Newton would stall on aligned meshes."""
    X0n = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])                          # shared edge 0-2 (the diagonal)
    Xn = X0n.copy()
    Xn[1, 2] -= 0.02                                                   # the surface bends into a ridge
    Xn[3, 2] -= 0.01
    P = np.array([0.2, 0.2, GAP1])                                     # over the shared edge
    P0 = P - np.array([0.4 * EPS, 0.1 * EPS, 2e-4])
    Qn = c3.surface_nodal_rotations(Xn, X0n, faces)
    out = {}
    for name, use_qn in (("nodal", True), ("own face", False)):
        q = []
        for f in faces:
            X = np.vstack([P, Xn[f]])[None]
            X0 = np.vstack([P0, X0n[f]])[None]
            kw = dict(Qn=Qn[f][None]) if use_qn else {}
            Rf = _kernel_qn("vf", dev, X, X0, np.zeros((1, 3)), **kw)
            R0 = _kernel("vf", dev, X, X0, None, mu=0.0)[0]
            q.append((Rf - R0)[0, 0:3])
        out[name] = np.abs(q[0] - q[1]).max()
    assert out["nodal"] <= 1e-9 * CAP
    assert out["own face"] >= 0.05 * CAP


def _kernel_qn(kind, dev, X, X0, uel, Qn=None):
    """Friction residual of a vertex-face kernel call with the nodal rotations ``Qn`` (n,3,3,3)."""
    cols = [np.ascontiguousarray(X[:, k]) for k in range(4)]
    n = X.shape[0]
    if dev == "numpy":
        return tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, X0=X0, uel_prev=uel, Qn=Qn)[0]
    nb = pytest.importorskip("coupfe.operators.contact3d_numba")
    return nb.tri_barrier_eval_nb(*cols, DHAT, KAPPA, np.zeros(n), MU, EPS, np.ascontiguousarray(X0), False, True,
                                  uel_prev=uel, Qn=Qn)[0]


# ------------------------------------------------------------------------------------- bound and cycle
@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_friction_force_never_exceeds_the_cone(kind, dev, law):
    """|q| <= mu*lam_n in random states (positions on every closest-feature branch, rotated step starts, slips up
    to 5 eps, carried slips up to 1.5 eps or the matching forces, fresh pairs; lam_n from 0.4 to 900 N, so the
    fixed-stiffness law's onset slip mu*lam_n/k_t varies), and the forces sum to zero over each stencil."""
    rng = np.random.default_rng(23)
    n = 400
    if kind == "vf":
        P = np.c_[rng.uniform(-7, 7, n), rng.uniform(-7, 7, n), DHAT * rng.uniform(0.05, 0.98, n)]
        X = np.stack([P, np.repeat(TA[None], n, 0), np.repeat(TB[None], n, 0), np.repeat(TC[None], n, 0)], 1)
    else:
        P0 = np.c_[rng.uniform(-1.5, 1.5, n), -np.ones(n), DHAT * rng.uniform(0.05, 0.98, n)]
        P1 = P0 + np.c_[rng.uniform(-1, 1, n), 2 * np.ones(n), rng.uniform(-1e-4, 1e-4, n)]
        X = np.stack([P0, P1, np.repeat([[-1.0, 0.0, 0.0]], n, 0), np.repeat([[1.0, 0.0, 0.0]], n, 0)], 1)
    X0 = np.empty_like(X)
    for i in range(n):
        c = X[i].mean(0)
        X0[i] = _shift_secondary(kind, (X[i] - c) @ _rot(rng.standard_normal(3), 2.0).T + c,
                                 np.r_[rng.uniform(-5, 5, 2) * EPS, 0.0])
    uel = _st(np.c_[rng.uniform(-1.5, 1.5, (n, 2)) * EPS / math.sqrt(2), np.zeros(n)], law)
    fresh = rng.uniform(size=n) < 0.15
    R, _K, act = _kernel(kind, dev, X, X0, uel, fresh=fresh, kt=KT if law == "coulomb_kt" else None)
    R0 = _kernel(kind, dev, X, X0, uel, mu=0.0)[0]
    lam_n = np.linalg.norm(R0[:, 0:3] if kind == "vf" else R0[:, 0:3] + R0[:, 3:6], axis=1)
    d = R - R0
    q = np.linalg.norm(d[:, 0:3] if kind == "vf" else d[:, 0:3] + d[:, 3:6], axis=1)
    assert act.sum() > 100
    assert np.all(q <= MU * lam_n * (1.0 + 1e-12) + 1e-300)
    assert np.abs(d.reshape(n, 4, 3).sum(axis=1)).max() <= 1e-12 * max(MU * lam_n.max(), 1.0)  # action-reaction


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("h_over_eps", [1.0, 0.25, 1.0 / 16.0, 0.3])
def test_dissipation_over_a_closed_cycle(h_over_eps, law):
    """Work of the friction force over a closed collinear cycle +A -> -A -> +A (after the loading 0 -> +A):
    4 mu N (A - eps'), the area of the friction loop (eps' = mu N/k_t = eps here for both laws).
    Trapezoidal rule on the converged states; exact when the two kinks (at +-(A - 2 eps')) fall on step points,
    else within (mu N/eps') h^2/4 (two kinks)."""
    A = 3.0 * EPS
    h = h_over_eps * EPS
    op = _op(law=law)
    U = np.zeros(15)
    path = list(np.arange(0.0, A + 0.5 * h, h))
    k = int(round(A / h))
    if abs(k * h - A) > 1e-15:                       # not commensurate: plain grid through the turning points
        path = list(np.linspace(0.0, A, int(math.ceil(A / h)) + 1))
        down = list(np.linspace(A, -A, int(math.ceil(2 * A / h)) + 1))
    else:
        down = list(np.linspace(A, -A, 2 * k + 1))
    cyc = path + down[1:] + down[::-1][1:]
    xs, fs = [], []
    for x in cyc:
        U[0] = x
        fs.append(_force(op, U)[0])
        xs.append(x)
        op.commit(U, None, 0.0, 1.0)
    i0 = len(path) - 1                                # the cycle starts at x = +A
    xc, fc = np.array(xs[i0:]), np.array(fs[i0:])
    W = float(np.sum(0.5 * (fc[1:] + fc[:-1]) * np.diff(xc)))
    exact = 4.0 * CAP * (A - EPS)
    bound = 2.0 * (CAP / EPS) * h * h / 8.0 + 1e-12 * exact
    aligned = abs((A - 2 * EPS) / h - round((A - 2 * EPS) / h)) < 1e-9 and abs(A / h - round(A / h)) < 1e-9
    assert abs(W - exact) <= (1e-11 * exact if aligned else bound)


# -------------------------------------------------------------------------------------- operator scenes
def _square_scene():
    """One secondary vertex (node 0) above a 10 x 10 square of two triangles sharing the diagonal (1, 3)."""
    X = np.array([[0.0, 0.0, GAP1], [-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]])
    faces = np.array([[1, 2, 3], [1, 3, 4]])
    return X, faces


def _law_kw(law):
    """Operator keywords of a friction law: the default "coulomb_kt" with k_t = KT, or "coulomb" by name."""
    if law == "coulomb_kt":
        return dict(friction_kt=KT)
    return dict(friction_law="coulomb", friction_eps=EPS)


def _op(X=None, faces=None, verts=(0,), edges=None, law="coulomb_kt", **kw):
    if X is None:
        X, faces = _square_scene()
    edges = np.zeros((0, 2), int) if edges is None else edges
    return DeformableBarrierContact3D(X, list(verts), faces, edges, dhat=DHAT, kappa=KAPPA, mu=MU,
                                      **_law_kw(law), **kw)


def _vf_slip(op):
    """The committed vertex-face elastic slip (n_vert,3) of either law (the fixed-stiffness law
    carries the force; its elastic slip is force/k_t)."""
    st = np.asarray(op._vf_state())
    return st / op.friction_kt if op.friction_law == "coulomb_kt" else st


def _force(op, U, dofs=range(3)):
    """Contact force (residual) on the given dofs."""
    r = op.residual(U, None, 0.0, 1.0)
    return np.array([sum(v for g, v in zip(r.gdofs, r.values) if g == d) for d in dofs])


@pytest.fixture
def numpy_cpu(monkeypatch):
    """Run the operator on the numpy kernels (the numba ones are the default when numba is present)."""
    monkeypatch.setattr(c3, "_HAS_NUMBA", False)


ALL_OPS = ["numba", "numpy"]


def _op_for(which, request, **kw):
    if which == "numpy":
        request.getfixturevalue("numpy_cpu")
    return _op(**kw)


def _hold(op, F=0.5 * CAP, steps=30):
    U, xs = np.zeros(15), []
    for _ in range(steps):
        lo, hi = U[0] - 4e-3, U[0] + 4e-3
        for _ in range(120):
            U[0] = 0.5 * (lo + hi)
            lo, hi = (U[0], hi) if _force(op, U)[0] < F else (lo, U[0])
        op.commit(U, None, 0.0, 1.0)
        xs.append(U[0])
    return xs


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_held_load_sticks_without_creep(which, law, request):
    op = _op_for(which, request, law=law)
    xs = _hold(op)
    assert xs[0] == pytest.approx(0.5 * EPS, rel=1e-5)      # the elastic offset eps*F/cap, every route
    assert xs[-1] == pytest.approx(xs[0], rel=1e-7)          # no creep


DV = np.array([-1.0, 1.0, 0.0]) / math.sqrt(2.0)              # across the diagonal (1, 3)
TV = np.array([1.0, 1.0, 0.0]) / math.sqrt(2.0)               # along it


def _crossing_scene():
    """The square of two triangles sharing the diagonal plus an unrelated triangle far away; the secondary vertex
    starts in contact 0.01 eps from the diagonal, on face 0."""
    X, faces = _square_scene()
    X = np.vstack([X, [[20.0, -5.0, 0.0], [30.0, -5.0, 0.0], [25.0, 5.0, 0.0]]])
    X[0] -= 0.01 * EPS * DV
    return X, np.vstack([faces, [[5, 6, 7]]])


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_crossing_a_shared_edge_keeps_a_sub_yield_preload(which, law, request):
    """Slide along the diagonal 0.01 eps from it (in contact from the start: friction in the first step), back
    off to a sub-yield preload of 0.5 eps along it, then cross onto the neighbouring face with an increment of
    0.02 eps.  The force right after the crossing is cap*(0.5 t + 0.02 d) (history kept); with the history lost it
    would be 0 (fresh) or cap*0.02 d."""
    X, faces = _crossing_scene()
    op = _op_for(which, request, X=X, faces=faces, law=law)
    U = np.zeros(24)
    U[0:3] = 3.0 * EPS * TV
    f1 = _force(op, U); op.commit(U, None, 0.0, 1.0)
    U[0:3] = 2.5 * EPS * TV
    f2 = _force(op, U); op.commit(U, None, 0.0, 1.0)
    U[0:3] = 2.5 * EPS * TV + 0.02 * EPS * DV
    f3 = _force(op, U)
    assert f1 @ TV == pytest.approx(CAP, rel=1e-9)
    assert f2 @ TV == pytest.approx(0.5 * CAP, rel=1e-9)
    assert f3 @ TV == pytest.approx(0.5 * CAP, rel=1e-6)
    assert f3 @ DV == pytest.approx(0.02 * CAP, rel=1e-6)
    op.commit(U, None, 0.0, 1.0)
    face = int(op._face_commit[0])
    assert face == 1


def _two_parallel_faces():
    """Face A (z = 0, normal up) and an unrelated face B above it (z = H), the vertex in contact with A."""
    H = 3.0e-3
    X = np.array([[0.2, 0.1, GAP1], [-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [0.0, 5.0, 0.0],
                  [-5.0, -5.0, H], [0.0, 5.0, H], [5.0, -5.0, H]])
    return X, np.array([[1, 2, 3], [4, 5, 6]]), H


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_history_does_not_jump_to_an_unrelated_face(which, law, request):
    """A vertex preloaded on face A moves, with no tangential motion, onto the unrelated face B in one step: it
    starts fresh there (no friction in that step).  Before: the per-vertex history moved with it (0.15 N)."""
    X, faces, H = _two_parallel_faces()
    op = _op_for(which, request, X=X, faces=faces, law=law)
    U = np.zeros(21)
    U[0] = 0.5 * EPS
    f = _force(op, U); op.commit(U, None, 0.0, 1.0)
    assert f[0] == pytest.approx(0.5 * CAP, rel=1e-9)
    U[2] = (H - GAP1) - GAP1                          # now GAP1 below face B, 2 mm from face A
    f = _force(op, U)
    assert np.abs(f[0:2]).max() <= 1e-12
    op.commit(U, None, 0.0, 1.0)
    assert int(op._face_commit[0]) == 1
    assert np.abs(_vf_slip(op)).max() <= 1e-12 * EPS
    f = _force(op, U)                            # next step on B: nothing carried
    assert np.abs(f[0:2]).max() <= 1e-12


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_lift_off_resets_and_the_next_landing_is_fresh(which, law, request):
    """Preload, lift off in one step (commit out of the band: state and face reset, also on route "ipc", whose
    commit now checks the end-of-step gap), land again with 2.5 eps of tangential travel: the landing pair starts
    without the old slip and counts only the part of the step after its gap crossed dhat, w = 1 - tau,
    tau = (g0 - dhat)/(g0 - g) = 0.984 here; then 0.4 eps more."""
    op = _op_for(which, request, law=law)
    U = np.zeros(15)
    U[0] = 0.5 * EPS
    _force(op, U); op.commit(U, None, 0.0, 1.0)
    U[2] = 2.0 * DHAT                                  # lifted
    _force(op, U); op.commit(U, None, 0.0, 1.0)
    assert int(op._face_commit[0]) == -1
    assert np.abs(_vf_slip(op)).max() == 0.0
    U[2] = 0.0
    U[0] = 3.0 * EPS                                   # landing with tangential travel
    g0, g = GAP1 + 2.0 * DHAT, GAP1
    w = 1.0 - (g0 - DHAT) / (g0 - g)
    f = _force(op, U)
    assert f[0] == pytest.approx(w * 2.5 * CAP, rel=1e-9)      # only the slip after touching
    op.commit(U, None, 0.0, 1.0)
    st = _vf_slip(op)
    assert st[0] == pytest.approx([w * 2.5 * EPS, 0.0, 0.0], abs=1e-12 * EPS)
    U[0] = 3.4 * EPS
    f = _force(op, U)
    assert f[0] == pytest.approx((w * 2.5 + 0.4) * CAP, rel=1e-9)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_contact_entering_mid_step_counts_only_the_slip_after_touching(which, law, request):
    """A vertex approaching obliquely from out of the band (gap 1.5 dhat) enters contact during a step with 3 eps
    of tangential travel: only the part after its gap crossed dhat counts, w = 1 - (g0 - dhat)/(g0 - g) = 0.0595
    (motion linear in the step), force 3 w cap = 0.178 cap; then 0.4 eps more."""
    X, faces = _square_scene()
    X[0, 2] = 1.5 * DHAT                               # out of the band in the reference configuration
    op = _op_for(which, request, X=X, faces=faces, law=law)
    U = np.zeros(15)
    U[0], U[2] = 3.0 * EPS, GAP1 - 1.5 * DHAT
    w = 1.0 - (1.5 * DHAT - DHAT) / (1.5 * DHAT - GAP1)
    f = _force(op, U)
    assert f[0] == pytest.approx(3.0 * w * CAP, rel=1e-9)
    op.commit(U, None, 0.0, 1.0)
    U[0] = 3.4 * EPS
    f = _force(op, U)
    assert f[0] == pytest.approx((3.0 * w + 0.4) * CAP, rel=1e-9)


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
@pytest.mark.parametrize("g0_over_dhat", [1.2, 3.0])
def test_entry_step_friction_is_the_fraction_after_touching_times_the_cap(kind, dev, g0_over_dhat):
    """A node sliding at constant tangential velocity (eps per step) enters the band during the step: the entry
    step's friction is (1 - tau) times the cap, tau = (g0 - dhat)/(g0 - g) the fraction of the step before the gap
    crossed dhat; the committed slip is (1 - tau) eps.  The rule counting none of the entry step gave 0 (one step
    of friction lost per entry; a rolling disk got about 0.8 mu N)."""
    X = _stencil(kind)                                  # gap GAP1, normal +z
    g0 = g0_over_dhat * DHAT
    X0 = _shift_secondary(kind, X, [-EPS, 0.0, g0 - GAP1])
    tau = (g0 - DHAT) / (g0 - GAP1)
    q = _friction(kind, dev, X[None], X0[None], np.zeros((1, 3)), fresh=np.array([True]))[0]
    assert q == pytest.approx([(1.0 - tau) * CAP, 0.0, 0.0], abs=1e-12)
    u = _kernel(kind, dev, X[None], X0[None], np.zeros((1, 3)), fresh=np.array([True]), return_uel=True)[3][0]
    assert u == pytest.approx([(1.0 - tau) * EPS, 0.0, 0.0], abs=1e-12 * EPS)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_normal_load_cycle_at_fixed_slip(which, law, request):
    """At a fixed tangential position in stick (elastic slip 0.5 eps at 1 N), doubling the normal load: the
    default fixed-stiffness law keeps the force (k_t u, the stick force does not follow the load); the
    pressure-scaled law "coulomb" doubles it and halving the load back restores it (its stick stiffness
    mu*lam_n/eps)."""
    op = _op_for(which, request, law=law)
    U = np.zeros(15)
    U[0] = 0.5 * EPS
    op.commit(U, None, 0.0, 1.0)
    f1 = _force(op, U)[0]
    U[2] = GAP2 - GAP1                                 # press: 2 N
    _force(op, U); op.commit(U, None, 0.0, 1.0)
    f2 = _force(op, U)[0]
    U[2] = 0.0                                         # release: 1 N
    _force(op, U); op.commit(U, None, 0.0, 1.0)
    f3 = _force(op, U)[0]
    assert f1 == pytest.approx(0.5 * CAP, rel=1e-9)
    assert f2 == pytest.approx(0.5 * CAP if law == "coulomb_kt" else 1.0 * CAP, rel=1e-6)
    assert f3 == pytest.approx(0.5 * CAP, rel=1e-6)


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_unloading_after_sliding_has_the_stick_stiffness(which, law, request):
    """After sliding (elastic slip eps'), a reversal by 0.01 eps lowers the force by 0.01 cap: the unloading
    stiffness is the stick stiffness (k_t = mu*lam_n/eps here).  The removed C1 mollifier gave 1e-4 cap (zero
    initial unloading stiffness)."""
    op = _op_for(which, request, law=law)
    U = np.zeros(15)
    U[0] = 3.0 * EPS
    _force(op, U); op.commit(U, None, 0.0, 1.0)
    U[0] = 2.99 * EPS
    assert _force(op, U)[0] == pytest.approx(0.99 * CAP, rel=1e-9)


@pytest.mark.parametrize("dev", DEVS)
def test_non_collinear_reversal_returns_radially(dev):
    """Slide along x to the cap, step 0.5 eps along y (radial return: force cap*u^ with u* = eps x + 0.5 eps y,
    committed eps u^), then back 1.2 eps along x (stick: force (cap/eps) u*).  Known answers from the radial return;
    the sliding Gauss-Newton tangent has stiffness (mu lam_n/|u*|)(P - u^ u^) across the slip and none along it."""
    X0, uel = _vf_stencil(), np.zeros((1, 3))
    X1 = _vf_stencil(0.2 + 3 * EPS)
    uel = _kernel("vf", dev, X1[None], X0[None], uel, return_uel=True)[3]
    assert uel[0] == pytest.approx([EPS, 0.0, 0.0], abs=1e-12 * EPS)
    X2 = _vf_stencil(0.2 + 3 * EPS, 0.1 + 0.5 * EPS)
    q2 = _friction("vf", dev, X2[None], X1[None], uel)[0]
    us = np.array([EPS, 0.5 * EPS, 0.0])
    assert q2 == pytest.approx(CAP * us / np.linalg.norm(us), abs=1e-12)
    R, K, _a, uel2 = _kernel("vf", dev, X2[None], X1[None], uel, return_uel=True)
    assert uel2[0] == pytest.approx(EPS * us / np.linalg.norm(us), abs=1e-12 * EPS)
    uh = us / np.linalg.norm(us)
    Kt = K[0, 0:3, 0:3] - _kernel("vf", dev, X2[None], X1[None], uel, mu=0.0)[1][0, 0:3, 0:3]
    expect = (CAP / np.linalg.norm(us)) * (np.diag([1.0, 1.0, 0.0]) - np.outer(uh, uh))
    assert np.abs(Kt - expect).max() <= 1e-9 * np.abs(expect).max()
    X3 = _vf_stencil(0.2 + 1.8 * EPS, 0.1 + 0.5 * EPS)
    q3 = _friction("vf", dev, X3[None], X2[None], uel2)[0]
    u3 = uel2[0] - np.array([1.2 * EPS, 0.0, 0.0])
    assert np.linalg.norm(u3) < EPS
    assert q3 == pytest.approx((CAP / EPS) * u3, abs=1e-12)


# ------------------------------------------------------------------------------------------- edge pairs
def _ee_chain_scene(order, x=0.5):
    """Edge P (y-direction, nodes 0-1, at z = GAP1 above x) crossing a chain of two collinear x-edges (nodes
    2-3-4, shared node 3 at x = 1).  ``order`` lists the edge indices of (P, first chain edge, second chain
    edge)."""
    X = np.array([[x, -1.0, GAP1], [x, 1.0, GAP1], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    edges = np.zeros((3, 2), int)
    edges[order[0]] = [0, 1]
    edges[order[1]] = [2, 3]
    edges[order[2]] = [3, 4]
    return X, edges


def _ee_state(op):
    """{(i, j): [elastic slip, normal]} of the committed edge pairs (the fixed-stiffness law carries the force;
    its elastic slip is force/k_t)."""
    sc = np.r_[np.full(3, 1.0 / op.friction_kt), np.ones(3)] if op.friction_law == "coulomb_kt" else np.ones(6)
    return {k: v * sc for k, v in op._ee_state().items()}


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
@pytest.mark.parametrize("order", [(2, 0, 1), (1, 0, 2)])
def test_ee_sliding_across_a_shared_node_keeps_every_pair_sliding(which, order, law, request):
    """Edge P slides along the chain across the shared node in steps of 0.2 eps.  Within sqrt(dhat^2 - gap^2)
    = 2.5 eps of the node both edge pairs are in the band (the edge-edge multiplicity of the normal force); the
    pair that enters takes over the committed state of its neighbour (sign flipped with order (1, 0, 2), where the
    key's first edge changes).

    Near the node one pair is point-edge (the shared node against P).  There the slip increment is zero: P's
    translation past the node only tilts the contact normal, and the edge-pair rotation counts the tilt as a
    rotation of the pair (a finite-gap property of the objective slip of edge pairs, O(dhat)).  So:

    * "coulomb": every active pair commits |u| = eps at every step; on the point-edge branch only through the
      transfer (a fresh entry would commit 0 and keep it);
    * "coulomb_kt": a point-edge pair keeps the transferred force, capped at its cap at entry (nonzero, inside
      the cone while its lam_n grows); on the interior branch (here and at the step before) the force grows by
      k_t times the 0.2 eps increment until it reaches the cap mu*lam_n: |u_k| = min(|u_k-1| + 0.2 eps,
      mu*lam_n/k_t) in slip units."""
    X, edges = _ee_chain_scene(order, x=1.0 - 5.0 * EPS)
    op = _op_for(which, request, X=X, faces=np.zeros((0, 3), int), verts=(), edges=edges, law=law)
    U = np.zeros(15)
    seen = set()
    last = {}                                           # key -> (|u|, interior?) at the previous step
    n_interior = 0
    for k in range(1, 61):
        U[[0, 3]] = 0.2 * EPS * k
        _force(op, U, range(6))
        op.commit(U, None, 0.0, 1.0)
        st = _ee_state(op)
        assert st, k
        pos = X + U.reshape(-1, 3)
        now = {}
        for key, v in st.items():
            seen.add(key)
            ei, ej = edges[key[0]], edges[key[1]]
            stencil = [pos[ei[0]], pos[ei[1]], pos[ej[0]], pos[ej[1]]]
            R0 = edge_edge_barrier_eval(*(x[None] for x in stencil), dhat=DHAT, kappa=KAPPA)[0]
            lam_n = np.linalg.norm(R0[0, 0:3] + R0[0, 3:6])
            u = np.linalg.norm(v[0:3])
            interior = c3.ee_branch(*stencil)[0] == c3._EE_INTERIOR
            now[key] = (u, interior)
            if k < 5:                                   # the build-up from rest (0.2 eps per step)
                continue
            if law == "coulomb":
                assert u == pytest.approx(EPS, rel=1e-9), (k, key)
            elif interior and key in last and last[key][1]:
                n_interior += 1
                assert u == pytest.approx(min(last[key][0] + 0.2 * EPS, MU * lam_n / KT), rel=1e-9), (k, key)
            else:
                assert 0.0 < u <= MU * lam_n / KT * (1.0 + 1e-12), (k, key)
        last = now
    assert len(seen) == 2                               # both pairs were in contact, in turn and together
    assert law == "coulomb" or n_interior > 20


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
@pytest.mark.parametrize("order", [(2, 0, 1), (1, 0, 2)])
def test_ee_transfer_takes_the_neighbours_slip_with_its_sign_and_normal(which, order, law, request):
    """A committed state on pair (P, first chain edge) only; P now over the second chain edge, away from the
    node, with no motion over the step: the new pair carries the state (slip 0.5 eps along y, force 0.5 cap),
    flipped when its key's first edge is the other edge, and starts the edge-pair rotation from the committed
    normal (a normal recomputed from the new pair's step-start geometry would tilt it by up to 90 degrees)."""
    X, edges = _ee_chain_scene(order, x=1.0 + 5.0 * EPS)
    op = _op_for(which, request, X=X, faces=np.zeros((0, 3), int), verts=(), edges=edges, law=law)
    p, a = order[0], order[1]
    key = (min(p, a), max(p, a))
    u = np.array([0.0, 0.5 * EPS, 0.0]) * (1.0 if p < a else -1.0)     # slip of the key's first edge
    nz = np.array([0.0, 0.0, 1.0]) * (1.0 if p < a else -1.0)          # unit(p_first - p_second)
    st = _st(u, law)                                                    # the carried state of the law
    op._ref_pending = False
    if law == "coulomb_kt":
        op._ft_ee = {key: np.r_[st, nz]}
    else:
        op._uel_ee = {key: np.r_[st, nz]}
    f = _force(op, np.zeros(15), range(6))
    assert f[1] + f[4] == pytest.approx(0.5 * CAP, rel=1e-9)
    assert abs(f[0] + f[3]) <= 1e-12


# --------------------------------------------------------------------------- tangents (finite differences)
def _feature_case(kind, branch):
    if kind == "vf":
        P = {"interior": [0.3, -0.2, GAP1], "edge": [0.4, -5.0 - 0.4 * DHAT, GAP1 * 0.6],
             "vertex": [-5.0 - 0.3 * DHAT, -5.0 - 0.3 * DHAT, 0.5 * DHAT]}[branch]
        return np.array([P, TA + [1e-5, -2e-5, 1e-5], TB + [-2e-5, 1e-5, 3e-5], TC + [1e-5, 2e-5, -1e-5]])
    if branch == "interior":
        return np.array([[0.1, -1.0, GAP1], [0.13, 1.0, GAP1 + 1e-5], [-1.0, 0.02, 0.0], [1.0, -0.01, 1e-5]])
    if branch == "pe":                                  # node 0 of edge P over the interior of edge Q
        return np.array([[0.2, 0.0, GAP1], [0.25, 1.0, 0.5], [-1.0, 0.0, 0.0], [1.0, 0.0, 1e-5]])
    return np.array([[1.0 + 0.3 * DHAT, 0.0, 0.5 * DHAT], [2.0, 1.0, 0.5], [-1.0, 0.0, 0.0], [1.0, 0.0, 1e-6]])


def _with_slip(kind, X, X0, target, kt=None):
    """The carried state that puts the trial elastic slip exactly at ``target`` (3,) ⊥ n."""
    if kind == "vf":
        w = c3.point_triangle_coeff_unclassified(X[0], X[1], X[2], X[3])
        c = np.array([1.0, -w[0], -w[1], -w[2]])
        Q = c3.face_rotation(X[1:4], X0[1:4])
    else:
        a0, a1, b0, b1 = c3.edge_edge_coeff_unclassified(X[0], X[1], X[2], X[3])
        c = np.array([a0, a1, -b0, -b1])
    r = c @ X
    n = r / np.linalg.norm(r)
    if kind == "ee":
        n0 = c3.ee_step_start_normal(X0)
        Q = c3.edge_pair_rotation(n, n0, X, X0)
    w0 = c3.objective_slip(c, X, X0, n, Q, np.zeros(3))
    t = target - (target @ n) * n
    up = Q.T @ (t - w0)
    return (up if kt is None else kt * up), n


@pytest.mark.parametrize("law", ["coulomb", "kt"])
@pytest.mark.parametrize("regime", ["stick", "slip", "cap-below", "cap-above", "fresh", "entering-stick",
                                    "entering-slip"])
@pytest.mark.parametrize("case", [("vf", "interior"), ("vf", "edge"), ("vf", "vertex"), ("ee", "interior"),
                                  ("ee", "pe"), ("ee", "vv")])
def test_exact_tangent_matches_finite_differences(case, regime, law):
    """The complex-step tangent (exact_friction_tangent) against central differences of the residual, on every
    closest-feature branch, in stick, sliding, 0.1 % on either side of the cap, for a fresh pair already in the
    band at the step start (entry weight 1) and for fresh pairs entering during the step (step-start gap above
    dhat: the entry weight is a function of the current gap, differentiated), with the face/edges rotating over
    the step, for both laws (numpy oracle)."""
    kind, branch = case
    X = _feature_case(kind, branch)
    rng = np.random.default_rng(hash((kind, branch)) % 2 ** 32)
    c = X.mean(0)
    X0 = (X - c) @ _rot(rng.standard_normal(3), 0.4).T + c
    if regime.startswith("entering"):
        _u, n = _with_slip(kind, X, X0, np.zeros(3))
        t = np.cross(n, [0.3, 0.5, 0.8])
        t /= np.linalg.norm(t)
        g0_target = 1.6 * DHAT
        X0 = _shift_secondary(kind, X0, n * DHAT)       # out of the band at the step start
        g0 = (c3.vf_step_start_gap if kind == "vf" else c3.ee_step_start_gap)(X0)
        R0 = _kernel(kind, "numpy", X[None], X0[None], None, mu=0.0)[0]
        gap = DHAT - math.sqrt(np.linalg.norm(R0[0, 0:3] if kind == "vf" else R0[0, 0:3] + R0[0, 3:6]) / KAPPA)
        w = c3.entry_weight(g0, gap, DHAT)
        assert 0.0 < w < 1.0 and g0 > DHAT, (g0_target, g0, w)
        X0 = _shift_secondary(kind, X0, -t * (0.5 if regime == "entering-stick" else 3.0) * EPS / w)
    kt = CAP / EPS if law == "kt" else None
    mag = {"stick": 0.5, "slip": 3.0, "cap-below": 0.999, "cap-above": 1.001, "fresh": 0.5,
           "entering-stick": 0.5, "entering-slip": 0.5}[regime]
    target = rng.standard_normal(3)
    _u, n = _with_slip(kind, X, X0, np.zeros(3))
    target -= (target @ n) * n
    # the kt law: eps' = mu lam_n/k_t with this pair's lam_n
    if kind == "vf":
        lam_n = np.linalg.norm(tri_barrier_eval(*(X[None, k] for k in range(4)), dhat=DHAT, kappa=KAPPA)[0][0, 0:3])
    else:
        R0 = edge_edge_barrier_eval(*(X[None, k] for k in range(4)), dhat=DHAT, kappa=KAPPA)[0]
        lam_n = np.linalg.norm(R0[0, 0:3] + R0[0, 3:6])
    eps_p = EPS if kt is None else MU * lam_n / kt
    target *= mag * eps_p / np.linalg.norm(target)
    carried, _n = _with_slip(kind, X, X0, target, kt)
    fresh = np.array([regime == "fresh" or regime.startswith("entering")])
    kw = dict(uel=carried[None], fresh=fresh, exact=True, kt=kt)
    R, K, act = _kernel(kind, "numpy", X[None], X0[None], **kw)
    assert act[0]
    h = 1e-9
    err = 0.0
    for j in range(12):
        Xp, Xm = X.copy().ravel(), X.copy().ravel()
        Xp[j] += h
        Xm[j] -= h
        Rp = _kernel(kind, "numpy", Xp.reshape(1, 4, 3), X0[None], **kw)[0]
        Rm = _kernel(kind, "numpy", Xm.reshape(1, 4, 3), X0[None], **kw)[0]
        err = max(err, np.abs(K[0, :, j] - (Rp - Rm)[0] / (2 * h)).max())
    assert err <= 2e-6 * np.abs(K).max()


@pytest.mark.parametrize("dev", DEVS)
def test_gauss_newton_tangent_has_no_stiffness_along_the_slip_when_sliding(dev):
    """On a flat face the normal force does not change with a tangential move of the vertex, so the vertex's
    tangential 2x2 block of the Gauss-Newton tangent must equal the exact one: (mu lam_n/|u|)(P - u^u^) when
    sliding."""
    X = _vf_stencil()
    X0 = _vf_stencil(0.2 - 3e-4, 0.1 - 1e-4)
    uel = np.array([[4e-5, 2e-5, 0.0]])
    Ke = _kernel("vf", "numpy", X[None], X0[None], uel, exact=True)[1]
    K = _kernel("vf", dev, X[None], X0[None], uel)[1]
    assert np.allclose(K[0, 0:2, 0:2], Ke[0, 0:2, 0:2], rtol=1e-6, atol=1e-9 * np.abs(Ke).max())
    u = (X[0] - X0[0] + uel[0])[0:2]
    uh = u / np.linalg.norm(u)
    assert abs(uh @ K[0, 0:2, 0:2] @ uh) < 1e-9 * np.abs(K).max()


# ------------------------------------------------------------------------------------ backend parity
def _random_pairs(kind, rng, n):
    if kind == "vf":
        P = np.c_[rng.uniform(-6.5, 6.5, n), rng.uniform(-6.5, 6.5, n), DHAT * rng.uniform(0.05, 0.98, n)]
        X = np.stack([P, TA + rng.uniform(-1e-5, 1e-5, (n, 3)), TB + rng.uniform(-1e-5, 1e-5, (n, 3)),
                      TC + rng.uniform(-1e-5, 1e-5, (n, 3))], 1)
    else:
        P0 = np.c_[rng.uniform(-1.4, 1.4, n), -np.ones(n), DHAT * rng.uniform(0.05, 0.98, n)]
        P1 = P0 + np.c_[rng.uniform(-0.6, 0.6, n), 2 * np.ones(n), rng.uniform(-1e-5, 1e-5, n)]
        Q0 = np.c_[-np.ones(n), rng.uniform(-0.3, 0.3, n), np.zeros(n)]
        Q1 = Q0 + np.c_[2 * np.ones(n), rng.uniform(-0.6, 0.6, n), rng.uniform(-1e-5, 1e-5, n)]
        X = np.stack([P0, P1, Q0, Q1], 1)
    X0 = np.empty_like(X)
    for i in range(n):
        c = X[i].mean(0)
        X0[i] = _shift_secondary(kind, (X[i] - c) @ _rot(rng.standard_normal(3), 1.0).T + c,
                                 np.r_[rng.uniform(-3, 3, 2) * EPS, 0.0])
    uel = np.c_[rng.uniform(-0.6, 0.6, (n, 2)) * EPS, np.zeros(n)]
    fresh = rng.uniform(size=n) < 0.3
    enter = fresh & (rng.uniform(size=n) < 0.5)        # fresh pairs out of the band at the step start
    for i in np.nonzero(enter)[0]:
        X0[i] = _shift_secondary(kind, X0[i], [0.0, 0.0, DHAT])
    return X, X0, uel, fresh


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_numba_kernels_match_numpy(kind, law):
    """numba against numpy on random pairs (every branch, stick and slip, fresh pairs), both laws: R, the
    committed state (elastic slip, or force for the fixed-stiffness law), and K for the Gauss-Newton, exact normal
    and exact friction tangents (none skipped). The limits allow for rounding, as in test_contact_rules_3d.py."""
    X, X0, uel, fresh = _random_pairs(kind, np.random.default_rng(17), 80)
    kt = KT if law == "coulomb_kt" else None
    uel = _st(uel, law)
    scale_state = CAP if kt is not None else EPS
    for exact, exact_n in ((False, False), (False, True), (True, False), (True, True)):
        kw = dict(fresh=fresh, exact=exact, exact_n=exact_n, return_uel=True, kt=kt)
        Rn, Kn, an, un = _kernel(kind, "numpy", X, X0, uel, **kw)
        Rd, Kd, ad, ud = _kernel(kind, "numba", X, X0, uel, **kw)
        assert an.sum() > 20 and np.array_equal(an, ad)
        assert np.abs(Rn - Rd).max() <= 1e-9 * np.abs(Rn).max()
        assert np.abs(un - ud).max() <= 1e-9 * scale_state
        assert np.abs(Kn - Kd).max() <= 1e-9 * np.abs(Kn).max()


def _parity_scene():
    """A floor of 2 x 2 squares (8 triangles, z = 0) and a small secondary triangle (nodes 0-2) just above it:
    vertex-face pairs at its vertices, edge-edge pairs between its edges and the floor edges."""
    g = np.linspace(-2.0, 2.0, 3)
    floor = np.array([[x, y, 0.0] for y in g for x in g])
    faces = []
    for j in range(2):
        for i in range(2):
            a, b, c, d = 3 * j + i, 3 * j + i + 1, 3 * (j + 1) + i + 1, 3 * (j + 1) + i
            faces += [[a + 3, b + 3, c + 3], [a + 3, c + 3, d + 3]]
    tri = np.array([[-0.71, -0.43, GAP1], [0.62, -0.38, 0.9 * GAP1], [0.05, 0.77, 0.95 * GAP1]])
    X = np.vstack([tri, floor])
    fe = set()
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            fe.add((min(a, b), max(a, b)))
    edges = np.array(sorted(fe) + [[0, 1], [1, 2], [0, 2]])
    return X, np.array(faces), edges


def _parity_path():
    """Per step: (translation, rotation about z in degrees, lift) of the secondary triangle about its centroid."""
    steps = []
    for k in range(6):
        steps.append(([0.2 * (k + 1), 0.05 * k, 0.0], 0.0, 0.0))        # slide across floor edges
    steps.append(([1.2, 0.25, 0.0], 15.0, 0.0))                        # a rigid rotation about the normal
    steps.append(([1.25, 0.25, 0.0], 15.0, 2.5 * DHAT))                # lift off
    steps.append(([1.3, 0.3, 0.0], 15.0, 0.0))                         # land (fresh)
    steps.append(([1.3 + 3 * EPS, 0.3, 0.0], 15.0, 0.0))               # slip after landing
    steps.append(([1.3 + 2 * EPS, 0.3, 0.0], 15.0, 0.0))               # reversal
    return steps


def _path_forces(op, X):
    tri0 = X[0:3]
    cen = tri0.mean(0)
    out = []
    for t, deg, lift in _parity_path():
        U = np.zeros(X.size)
        R = _rot([0.0, 0.0, 1.0], deg)
        new = (tri0 - cen) @ R.T + cen + np.asarray(t) + np.array([0.0, 0.0, lift])
        U[0:9] = (new - tri0).ravel()
        out.append(_force(op, U, range(X.size)))
        op.commit(U, None, 0.0, 1.0)
    return np.array(out)


@pytest.mark.parametrize("law", LAWS)
def test_numba_and_numpy_operators_agree_along_a_path_with_re_pairing_entry_and_lift_off(law, request):
    """The operator on the numba kernels against the operator on the numpy kernels, along a path of 11 committed steps of a secondary triangle over a meshed floor: sliding across floor edges (vertex
    and edge pairs re-pair), a rigid rotation, lift-off, landing (fresh) and a reversal.  Every nodal force at
    every step, both laws (the normal forces differ from 1 N here, so the two laws give different forces)."""
    X, faces, edges = _parity_scene()
    ref = _path_forces(_op(X=X, faces=faces, verts=(0, 1, 2), edges=edges, law=law), X)
    op = _op_for("numpy", request, X=X, faces=faces, verts=(0, 1, 2), edges=edges, law=law)
    got = _path_forces(op, X)
    scale = np.abs(ref).max()
    assert np.abs(got - ref).max() <= 1e-9 * scale
    assert np.abs(ref[:, 0:9]).max() > 0.5 and np.abs(ref[-1]).max() > 0.0


# ------------------------------------------------------------------------------------------ incline
def _incline(theta_deg, h, T):
    """A point mass on a rigid inclined triangle (gravity), backward Euler, Newton on its 3 dofs with the exact
    kernel tangent and the carried slip. Returns the displacement along the slope after T (+ = downhill)."""
    th = math.radians(theta_deg)
    t_dn = np.array([math.cos(th), 0.0, -math.sin(th)])
    nrm = np.array([math.sin(th), 0.0, math.cos(th)])
    e2 = np.array([0.0, 1.0, 0.0])
    tri = [(-20 * t_dn - 20 * e2)[None], (20 * t_dn - 20 * e2)[None], (0 * t_dn + 20 * e2)[None]]
    m, g = 1.0e-3, 9810.0
    fg = np.array([0.0, 0.0, -m * g])
    lam = m * g * math.cos(th)
    x = (DHAT - math.sqrt(lam / KAPPA)) * nrm
    x_start, v, uel = x.copy(), np.zeros(3), np.zeros((1, 3))
    for _ in range(int(round(T / h))):
        xn, y = x.copy(), x.copy()
        X0 = np.stack([xn[None], tri[0], tri[1], tri[2]], axis=1)
        for _it in range(60):
            R, K, _a = tri_barrier_eval(y[None], *tri, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, X0=X0,
                                        uel_prev=uel, exact_friction_tangent=True)
            res = m * (y - xn - h * v) / h ** 2 + R[0, 0:3] - fg
            dy = np.linalg.solve(m / h ** 2 * np.eye(3) + K[0, 0:3, 0:3], -res)
            y = y + dy
            if np.abs(dy).max() < 1e-13:
                break
        uel = tri_barrier_eval(y[None], *tri, dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, X0=X0, uel_prev=uel,
                               return_uel=True)[3]
        v, x = (y - xn) / h, y
    return float((x - x_start) @ t_dn)


def test_point_mass_slides_down_a_steep_incline_at_the_coulomb_acceleration():
    T, th = 0.01, 30.0
    a = 9810.0 * (math.sin(math.radians(th)) - MU * math.cos(math.radians(th)))
    for h in (1.0e-3, 2.5e-4):
        assert _incline(th, h, T) == pytest.approx(0.5 * a * T * (T + h), rel=2e-3)


def test_point_mass_on_a_shallow_incline_sticks_at_every_step_size():
    th, T = 10.0, 0.02
    elastic = math.tan(math.radians(th)) / MU * EPS
    for h in (1.0e-3, 2.5e-4, 6.25e-5):
        assert _incline(th, h, T) == pytest.approx(elastic, rel=2e-3)


# ---------------------------------------------------------------------------------- removed options
def test_removed_laws_and_unsafe_calls_raise():
    X = _vf_stencil()
    cols = [X[None, k] for k in range(4)]
    E = np.zeros((0, 2), int)
    with pytest.raises(ValueError, match="per-step"):
        DeformableBarrierContact3D(X, [0], [[1, 2, 3]], E, mu=MU, friction_law="legacy_smoothed")
    for persistent in (False, True):                            # removed: every law carries its state
        with pytest.raises(ValueError, match="friction_persistent"):
            _op(friction_persistent=persistent)
    with pytest.raises(ValueError, match="C1"):
        _op(friction_c1=True)
    with pytest.raises(ValueError, match="must be > 0"):
        DeformableBarrierContact3D(X, [0], [[1, 2, 3]], E, mu=MU, friction_law="coulomb", friction_eps=0.0)
    with pytest.raises(ValueError, match="friction_kt"):       # the default law needs its stick stiffness
        DeformableBarrierContact3D(X, [0], [[1, 2, 3]], E, mu=MU, friction_eps=EPS)
    with pytest.raises(ValueError, match="per-step"):            # no carried slip
        tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X[None])
    with pytest.raises(ValueError, match="mu > 0 needs X0"):    # friction silently dropped
        tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU)
    with pytest.raises(ValueError, match="C1"):
        tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X[None], uel_prev=np.zeros((1, 3)),
                         friction_c1=True)
    with pytest.raises(ValueError, match="must be > 0"):
        tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, eps=0.0, X0=X[None], uel_prev=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="per-step"):
        edge_edge_barrier_eval(*(_ee_stencil()[None, k] for k in range(4)), dhat=DHAT, kappa=KAPPA, mu=MU,
                               X0=_ee_stencil()[None])
    with pytest.raises(ValueError, match="per-step"):            # the fixed-stiffness law needs its force
        tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X[None], friction_kt=1e3)
    op = _op()
    assert op.friction_law == "coulomb_kt" and op.friction_kt == KT and not hasattr(op, "friction_persistent")
    assert _op(law="coulomb").friction_law == "coulomb"


def test_raw_numba_kernels_refuse_an_accidental_per_step_call():
    nb = pytest.importorskip("coupfe.operators.contact3d_numba")
    X = _vf_stencil()[None]
    cols = [X[:, k] for k in range(4)]
    args = (DHAT, KAPPA, np.zeros(1), MU, EPS, X, False, True)
    with pytest.raises(ValueError, match="uel_prev"):
        nb.tri_barrier_eval_nb(*cols, *args)
    with pytest.raises(ValueError, match="uel_prev"):
        nb.edge_edge_barrier_eval_nb(*cols, *args)
    with pytest.raises(TypeError):                               # no positional slot after exact_friction_tangent
        nb.tri_barrier_eval_nb(*cols, *args, False, False, False)
    with pytest.raises(ValueError, match="C1"):
        nb.tri_barrier_eval_nb(*cols, *args, uel_prev=np.zeros((1, 3)), friction_c1=True)
    with pytest.raises(ValueError, match="silently"):
        nb.tri_barrier_eval_nb(*cols, DHAT, KAPPA, np.zeros(1), MU, EPS, X, False, False)
    with pytest.raises(ValueError, match="must be > 0"):
        nb.tri_barrier_eval_nb(*cols, DHAT, KAPPA, np.zeros(1), MU, 0.0, X, False, True, uel_prev=np.zeros((1, 3)))


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("which", ALL_OPS)
def test_commit_out_of_contact_resets_the_slip(which, law, request):
    op = _op_for(which, request, law=law)
    U = np.zeros(15)
    U[0] = 0.5 * EPS
    op.commit(U, None, 0.0, 1.0)
    state = (lambda: _vf_slip(op))
    assert np.abs(state()).max() > 0
    U[2] = 1.0                                        # lift the vertex out of the band
    op.commit(U, None, 0.0, 1.0)
    assert np.all(state() == 0.0)
    assert int(op._face_commit[0]) == -1
