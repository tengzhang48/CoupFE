"""The 3D contact rules: the friction laws, the removed options and what the raw kernels require.

1. The default friction law is the fixed stick stiffness "coulomb_kt": the force is carried with a fixed k_t and
   returned to |q| <= mu*lam_n. mu > 0 without friction_kt raises. The pressure-scaled law "coulomb" is available by
   name. A closed stick cycle with a change of the normal load does no net work with the default law; the
   pressure-scaled law does (1/2)(mu/eps)*dN*A^2 <= mu*dN*eps/2.
2. The barrier mass term s = kappa + M/gap^2 is removed: passing a mass raises.
3. friction_persistent is removed.
4. The raw kernels need eps for the pressure-scaled law.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from coupfe.operators import contact3d as c3
from coupfe.operators.contact3d import DeformableBarrierContact3D, edge_edge_barrier_eval, tri_barrier_eval

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e9, 0.3, 1.0e-4
GAP1 = DHAT - (1.0 / KAPPA) ** 0.5            # the gap at a normal force of 1 N
GAP2 = DHAT - (2.0 / KAPPA) ** 0.5            # ... of 2 N
CAP = MU * 1.0
KT = MU * 1.0 / EPS                           # k_t = mu*lam_ref/eps with lam_ref = 1 N
E0 = np.zeros((0, 2), int)
TA, TB, TC = np.array([-5.0, -5.0, 0.0]), np.array([5.0, -5.0, 0.0]), np.array([0.0, 5.0, 0.0])


def _square_scene():
    """One secondary vertex (node 0) above a 10 x 10 square of two triangles."""
    X = np.array([[0.0, 0.0, GAP1], [-5.0, -5.0, 0.0], [5.0, -5.0, 0.0], [5.0, 5.0, 0.0], [-5.0, 5.0, 0.0]])
    return X, np.array([[1, 2, 3], [1, 3, 4]])


def _make(which, monkeypatch, **kw):
    """The operator on the square scene with the ``which`` ("numba" or "numpy") kernels."""
    X, faces = _square_scene()
    if which == "numpy":
        monkeypatch.setattr(c3, "_HAS_NUMBA", False)
    return DeformableBarrierContact3D(X, [0], faces, E0, dhat=DHAT, kappa=KAPPA, **kw)


def _force(op, U, dofs=(0, 1, 2)):
    """Residual (internal force) of the operator on the given dofs."""
    r = op.residual(U, None, 0.0, 1.0)
    return np.array([sum(v for g, v in zip(r.gdofs, r.values) if g == d) for d in dofs])


# ------------------------------------------------------------------------------- 1. the default law
def test_friction_without_friction_kt_raises_and_names_both_ways_out(monkeypatch):
    with pytest.raises(ValueError) as err:
        _make("numba", monkeypatch, mu=MU, friction_eps=EPS)
    msg = str(err.value)
    assert "friction_kt" in msg and "mu*lam_ref/eps" in msg and "friction_law='coulomb'" in msg
    op = _make("numba", monkeypatch, mu=0.0)              # frictionless: nothing to choose
    assert op.mu == 0.0


def test_the_default_law_is_the_fixed_stick_stiffness_and_coulomb_stays_by_name(monkeypatch):
    op = _make("numba", monkeypatch, mu=MU, friction_kt=KT)
    assert op.friction_law == "coulomb_kt" and op.friction_kt == KT
    op = _make("numba", monkeypatch, mu=MU, friction_eps=EPS, friction_law="coulomb")
    assert op.friction_law == "coulomb" and op.friction_kt is None
    with pytest.raises(ValueError, match="friction_kt"):
        _make("numba", monkeypatch, mu=MU, friction_kt=KT, friction_law="coulomb")
    with pytest.raises(ValueError, match="must be > 0"):
        _make("numba", monkeypatch, mu=MU, friction_kt=-1.0)


def _closed_cycle_work(op, A):
    """Work of the contact force on the vertex over the closed path (0, N1) -> (A, N1) -> (A, N2) -> (0, N2) ->
    (0, N1): tangential stick at the low load, press to 2 N, back at the high load, release (one committed step
    each).  Trapezoidal rule on the converged states: exact here (the friction force is linear in the tangential
    position at a fixed load, and the normal work of the press and the release cancel)."""
    states = [(0.0, 0.0), (A, 0.0), (A, GAP2 - GAP1), (0.0, GAP2 - GAP1), (0.0, 0.0)]
    U = np.zeros(15)
    F = []
    for ux, uz in states:
        U[0], U[2] = ux, uz
        F.append(-_force(op, U, dofs=(0, 2)))           # the contact force on the vertex is -R
        op.commit(U, None, 0.0, 1.0)
    F, x = np.array(F), np.array(states)
    return float(np.sum(0.5 * (F[1:] + F[:-1]) * np.diff(x, axis=0))), F


@pytest.mark.parametrize("which", ["numba", "numpy"])
def test_a_closed_stick_cycle_with_a_normal_load_change_does_no_work_with_the_default_law(which, monkeypatch):
    A = 0.5 * EPS
    op = _make(which, monkeypatch, mu=MU, friction_kt=KT)
    W, F = _closed_cycle_work(op, A)
    assert F[1, 0] == pytest.approx(-KT * A, rel=1e-9)        # stick at 1 N
    assert F[2, 0] == pytest.approx(-KT * A, rel=1e-9)        # pressed to 2 N: the force does not follow the load
    assert abs(F[2, 1] - 2.0) <= 1e-6 and abs(F[1, 1] - 1.0) <= 1e-6
    assert abs(W) <= 1e-12 * CAP * A


@pytest.mark.parametrize("which", ["numba", "numpy"])
def test_the_pressure_scaled_law_does_the_documented_work_in_that_cycle(which, monkeypatch):
    """(1/2)(mu/eps)(N2 - N1)A^2, at most mu*(N2 - N1)*eps/2 (at A = eps); the energy property stated in the
    docstrings of the "coulomb" law."""
    A = 0.5 * EPS
    op = _make(which, monkeypatch, mu=MU, friction_eps=EPS, friction_law="coulomb")
    W, _F = _closed_cycle_work(op, A)
    prediction = 0.5 * (MU / EPS) * (2.0 - 1.0) * A * A
    assert W == pytest.approx(prediction, rel=1e-6)
    assert W <= MU * (2.0 - 1.0) * EPS / 2.0


def _random_pairs(kind, n, seed):
    """Random stencils on every closest-feature branch, gaps over the band (lam_n from 0.4 to 900 N, so the slip
    at the onset of sliding mu*lam_n/k_t varies and both stick and sliding occur), step starts rotated by 1 degree
    with tangential slips of up to 1.4 eps, carried forces of up to 1.4 cap (at 1 N), 30 % fresh pairs (half of
    them out of the band at the step start)."""
    rng = np.random.default_rng(seed)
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
        a = rng.standard_normal(3)
        a /= np.linalg.norm(a)
        t = math.radians(1.0)
        K = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
        R = np.eye(3) + math.sin(t) * K + (1.0 - math.cos(t)) * K @ K
        X0[i] = (X[i] - c) @ R.T + c
        d = np.r_[rng.uniform(-1.0, 1.0, 2) * EPS, 0.0]      # slid since the step start (secondary side)
        X0[i, 0] -= d
        if kind == "ee":
            X0[i, 1] -= d
    ft = np.c_[rng.uniform(-1.0, 1.0, (n, 2)) * CAP, np.zeros(n)]
    fresh = rng.uniform(size=n) < 0.3
    for i in np.nonzero(fresh & (rng.uniform(size=n) < 0.5))[0]:
        X0[i, 0, 2] += DHAT
        if kind == "ee":
            X0[i, 1, 2] += DHAT
    return X, X0, ft, fresh


def _kt_call(kind, dev, X, X0, ft, fresh, exact_n, exact):
    cols = [np.ascontiguousarray(X[:, k]) for k in range(4)]
    X0 = np.ascontiguousarray(X0)
    n = X.shape[0]
    if dev == "numpy":
        f = tri_barrier_eval if kind == "vf" else edge_edge_barrier_eval
        return f(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X0, friction_kt=KT, ft_prev=ft, fresh=fresh,
                 exact_tangent=exact_n, exact_friction_tangent=exact, return_ft=True)
    nb = pytest.importorskip("coupfe.operators.contact3d_numba")
    f = nb.tri_barrier_eval_nb if kind == "vf" else nb.edge_edge_barrier_eval_nb
    return f(*cols, DHAT, KAPPA, np.zeros(n), MU, EPS, X0, False, True, exact_n,
             exact_friction_tangent=exact, friction_kt=KT, ft_prev=ft, fresh=fresh, return_ft=True)


@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_the_fixed_stiffness_law_on_numba_matches_numpy(kind):
    """R, K (Gauss-Newton, exact normal, exact friction) and the committed force of the fixed-stiffness law
    against the numpy kernels, on random pairs at different normal forces, in stick and sliding, fresh pairs
    included. The limits allow for rounding: the stiff barrier turns 1e-14 in a position into 1e-11 of the force,
    and the last bits differ between processors."""
    X, X0, ft, fresh = _random_pairs(kind, 120, 11)
    for exact, exact_n in ((False, False), (False, True), (True, False)):
        Rn, Kn, an, fn = _kt_call(kind, "numpy", X, X0, ft, fresh, exact_n, exact)
        Rd, Kd, ad, fd = _kt_call(kind, "numba", X, X0, ft, fresh, exact_n, exact)
        assert an.sum() > 30 and np.array_equal(an, ad)
        assert np.abs(Rn - Rd).max() <= 1e-9 * np.abs(Rn).max()
        assert np.abs(fn - fd).max() <= 1e-9 * CAP
        assert np.abs(Kn - Kd).max() <= 1e-9 * np.abs(Kn).max()
        R0 = _kt_call(kind, "numpy", X, X0, np.zeros_like(ft), fresh, exact_n, exact)[0]
        lam = np.linalg.norm(R0[:, 0:3] if kind == "vf" else R0[:, 0:3] + R0[:, 3:6], axis=1)
        q = np.linalg.norm(fd, axis=1)
        assert np.all(q[ad] <= MU * lam[ad] * (1.0 + 1e-12))  # the committed force is inside the cone


# --------------------------------------------------------------------------------------- 2. mass
def _vf():
    return [np.array([[0.2, 0.1, GAP1]]), TA[None], TB[None], TC[None]]


def _ee():
    return [np.array([[0.1, -1.0, GAP1]]), np.array([[0.1, 1.0, GAP1]]), np.array([[-1.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0]])]


@pytest.mark.parametrize("dev", ["numpy", "numba"])
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_passing_a_barrier_mass_raises_on_every_kernel(kind, dev):
    cols = _vf() if kind == "vf" else _ee()
    with pytest.raises(ValueError, match="removed.*s = kappa"):
        if dev == "numpy":
            (tri_barrier_eval if kind == "vf" else edge_edge_barrier_eval)(*cols, dhat=DHAT, kappa=KAPPA,
                                                                            mass=np.ones(1))
        else:
            nb = pytest.importorskip("coupfe.operators.contact3d_numba")
            f = nb.tri_barrier_eval_nb if kind == "vf" else nb.edge_edge_barrier_eval_nb
            f(*cols, DHAT, KAPPA, np.ones(1), 0.0, EPS, np.zeros((1, 4, 3)), True, False)


def test_passing_a_barrier_mass_raises_in_the_operators(monkeypatch):
    with pytest.raises(ValueError, match="removed.*s = kappa"):
        _make("numba", monkeypatch, mass=[1.0])


@pytest.mark.parametrize("dev", ["numpy", "numba"])
def test_the_barrier_force_is_kappa_times_the_overlap_squared(dev):
    """s = kappa: lam_n = kappa (dhat - gap)^2, here 1 N, on every kernel."""
    cols = _vf()
    if dev == "numpy":
        R = tri_barrier_eval(*cols, dhat=DHAT, kappa=KAPPA)[0]
    else:
        nb = pytest.importorskip("coupfe.operators.contact3d_numba")
        R = nb.tri_barrier_eval_nb(*cols, DHAT, KAPPA, np.zeros(1), 0.0, EPS, np.zeros((1, 4, 3)), False, False)[0]
    assert R[0, 2] == pytest.approx(-1.0, rel=1e-9)


# ---------------------------------------------------------------------------- 3. removed options
def test_friction_persistent_is_removed():
    X, faces = _square_scene()
    for value in (True, False):
        with pytest.raises(ValueError, match="friction_persistent"):
            DeformableBarrierContact3D(X, [0], faces, E0, mu=MU, friction_kt=KT, friction_persistent=value)


# -------------------------------------------------------------------------- 4. eps on the raw kernels
@pytest.mark.parametrize("kind", ["vf", "ee"])
def test_the_pressure_scaled_law_needs_eps_and_the_default_law_does_not(kind):
    cols = _vf() if kind == "vf" else _ee()
    X0 = np.stack(cols, axis=1)
    z = np.zeros((1, 3))
    f = tri_barrier_eval if kind == "vf" else edge_edge_barrier_eval
    with pytest.raises(ValueError, match="eps"):
        f(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X0, uel_prev=z)
    R = f(*cols, dhat=DHAT, kappa=KAPPA, mu=MU, X0=X0, friction_kt=KT, ft_prev=z)[0]
    assert np.all(np.isfinite(R)) and abs(R[0, 2] if kind == "vf" else R[0, 2] + R[0, 5]) > 0.5
