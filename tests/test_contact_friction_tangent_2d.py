"""Exact friction tangent of DeformableBarrierContact2D (``exact_friction_tangent=True``).

The option changes the tangent, not the friction force. The exact tangent is the default of the operator classes
with friction. Checked here:
  * the residual is bit-for-bit the same with the option on or off;
  * the exact tangent matches a central finite difference of the residual in stick and slip, on the
    edge and past either end, for both the pressure-scaled and fixed-stiffness Coulomb laws;
  * control: the Gauss-Newton tangent does NOT match the finite difference in slip (so the gate can fail);
  * the operator passes the option to the kernel;
  * Newton on a pressed, sliding node: same converged state, far fewer iterations.
"""

import numpy as np
import pytest

from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import DeformableBarrierContact2D, deformable_barrier_eval

DHAT, KAPPA, MU, EPS = 1.0e-3, 1.0e8, 0.3, 1.0e-4


def _pairs(seed=1):
    """12 node-edge pairs in the band: 10 with the foot on the edge, one past each end; the first six
    slide (slip 2-11 x eps this step), the last six stick (slip below eps)."""
    rng = np.random.default_rng(seed)
    n = 12
    Xa = rng.normal(0.0, 1e-3, (n, 2))
    Xb = Xa + np.c_[0.08 + rng.normal(0.0, 1e-3, n), rng.normal(0.0, 2e-3, n)]
    xi = np.r_[rng.uniform(0.1, 0.9, 10), -0.002, 1.002]   # past-end nodes 0.16 um beyond the end: in the band
    gap = rng.uniform(0.2e-3, 0.9e-3, n)
    e = Xb - Xa
    t = e / np.linalg.norm(e, axis=1)[:, None]
    nrm = np.c_[-t[:, 1], t[:, 0]]
    Xs = Xa + xi[:, None] * e + gap[:, None] * nrm
    slip = np.r_[rng.uniform(2e-4, 1.1e-3, 6), rng.uniform(1e-6, 0.5e-4, 6)] * rng.choice([-1, 1], n)
    Xs0 = Xs - slip[:, None] * t
    Xa0 = Xa + rng.normal(0.0, 2e-6, (n, 2))
    Xb0 = Xb + rng.normal(0.0, 2e-6, (n, 2))
    mass = rng.uniform(1e-9, 1e-8, n)
    return Xs, Xa, Xb, Xs0, Xa0, Xb0, mass, slip


def _law_kw(law, n):
    # k_t = 1e6 N/mm puts the elastic limit mu*lam_n/k_t (at most 1.9e-5 mm here) below the slips of the sliding
    # pairs (2e-4 mm and up), so the "sliding" pairs of _pairs slide under both laws
    return (dict(friction_kt=1.0e6, ft_prev=np.zeros(n)) if law == "coulomb_kt"
            else dict(uel_prev=np.zeros(n)))


def _eval(X6, X06, k, exact, law):
    return deformable_barrier_eval(X6[None, 0:2], X6[None, 2:4], X6[None, 4:6], dhat=DHAT, kappa=KAPPA,
                                   mu=MU, eps=EPS, Xs0=X06[None, 0:2], Xa0=X06[None, 2:4], Xb0=X06[None, 4:6],
                                   exact_friction_tangent=exact, **_law_kw(law, 1))


@pytest.mark.parametrize("law", ["coulomb", "coulomb_kt"])
def test_residual_unchanged_and_tangent_matches_fd(law):
    Xs, Xa, Xb, Xs0, Xa0, Xb0, _mass, slip = _pairs()
    m = law
    kw = dict(dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS, Xs0=Xs0, Xa0=Xa0, Xb0=Xb0, **_law_kw(law, len(Xs0)))
    R0, K0, a0 = deformable_barrier_eval(Xs, Xa, Xb, **kw)
    R1, K1, a1 = deformable_barrier_eval(Xs, Xa, Xb, exact_friction_tangent=True, **kw)
    assert a0.all() and np.array_equal(a0, a1)
    assert np.array_equal(R0, R1)                                   # residual bit for bit
    X6 = np.concatenate([Xs, Xa, Xb], 1)
    X06 = np.concatenate([Xs0, Xa0, Xb0], 1)
    h = 1e-9
    err_exact, err_shipped = [], []
    for k in range(len(Xs)):
        Kfd = np.column_stack([(_eval(X6[k] + h * e, X06[k], k, False, m)[0][0]
                                - _eval(X6[k] - h * e, X06[k], k, False, m)[0][0]) / (2 * h)
                               for e in np.eye(6)])
        err_exact.append(np.linalg.norm(K1[k] - Kfd) / np.linalg.norm(Kfd))
        err_shipped.append(np.linalg.norm(K0[k] - Kfd) / np.linalg.norm(Kfd))
    err_exact, err_shipped = np.array(err_exact), np.array(err_shipped)
    assert err_exact.max() < 1e-6, err_exact
    sliding = np.abs(slip) > 1.5 * EPS
    assert err_shipped[sliding].min() > 1e-3, err_shipped              # control: Gauss-Newton is off in slip


def test_the_mass_term_is_refused():
    """The inertial stiffening s = kappa + M/d^2 was removed (not dimensionally consistent)."""
    Xs, Xa, Xb, Xs0, Xa0, Xb0, mass, _s = _pairs()
    with pytest.raises(ValueError, match="removed"):
        deformable_barrier_eval(Xs, Xa, Xb, dhat=DHAT, kappa=KAPPA, mass=mass)


class _Spring:
    """Linear springs to fixed anchors on chosen DOFs (stands in for the bodies' stiffness)."""

    def __init__(self, dofs, k, anchor):
        self.d = np.asarray(dofs, int); self.k = np.asarray(k, float); self.a = np.asarray(anchor, float)

    def residual(self, U, state, t, dt):
        return Residual(self.d, self.k * (U[self.d] - self.a))

    def tangent(self, U, state, t, dt):
        return Tangent(self.d, self.d, self.k)

    def commit(self, U, state, t, dt):
        return state


def _sliding_node(exact):
    """A node pressed onto a fixed edge by a spring and dragged sideways by a second spring far past
    the Coulomb cap, so it slides; one Newton solve. Returns (U, iterations)."""
    from coupfe.assembly.assemble import newton_solve
    X = np.array([[0.5, 0.0005], [0.0, 0.0], [1.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0], [[1, 2]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_eps=EPS, friction_law="coulomb", exact_friction_tangent=exact)
    # press: spring pulling the node 0.6 um below the edge line (normal force ~ kappa (dhat - gap)^2);
    # drag: a soft spring anchored 40 um sideways (2 N against a ~0.9 N cap), so the node slides ~20 um
    ops = [op, _Spring([1], [2.0e3], [-0.0011]), _Spring([0], [50.0], [0.04])]
    fixed = {2: 0.0, 3: 0.0, 4: 0.0, 5: 0.0}
    U, _s, nit, info = newton_solve(ops, np.zeros(6), None, 6, fixed, rtol=1e-12, atol=1e-10, maxit=200,
                                    on_failure="return", return_info=True)
    assert info.converged
    return U, nit


def test_operator_passes_option_and_newton_converges_faster():
    X = np.array([[0.5, 0.0005], [0.0, 0.0], [1.0, 0.0]])
    op = DeformableBarrierContact2D(X, [0], [[1, 2]], dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=MU,
                                    friction_eps=EPS, friction_law="coulomb", exact_friction_tangent=True)
    U = np.array([0.0003, -0.0001, 0.0, 0.0, 0.0, 0.0])
    T = op.tangent(U, None, 0.0, 1.0)
    p = op._pairs(U)
    _R, K, act = deformable_barrier_eval(p[1], p[2], p[3], dhat=DHAT, kappa=KAPPA, mu=MU, eps=EPS,
                                         Xs0=p[5], Xa0=p[6], Xb0=p[7], exact_friction_tangent=True,
                                         uel_prev=op._uel[p[8]], theta_ab=p[4])
    assert np.allclose(T.values, K[act].ravel())
    U_gn, n_gn = _sliding_node(False)
    U_ex, n_ex = _sliding_node(True)
    slip = U_ex[0]
    assert slip > 10 * EPS                                         # it slides
    assert np.abs(U_ex - U_gn).max() < 1e-9                         # same converged state
    assert n_ex < n_gn and n_ex <= 12, (n_ex, n_gn)
