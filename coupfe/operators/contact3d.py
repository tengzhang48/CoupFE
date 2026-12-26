"""Three-dimensional deformable-contact primitives and the 3D contact operator.

The implementation includes point-triangle (vertex-face) and edge-edge
closest-feature geometry, cubic-barrier contributions, and additive continuous
collision detection. These algorithms were adapted from the Apache-2.0
`ppf-contact-solver` sources (`contact/distance.hpp`, `contact/accd.hpp`) and
modified for NumPy/CoupFE; the edge-edge pair uses the exact closest points,
also for nearly parallel edges.

Barrier per pair: the cubic barrier on the closest-point distance ``d`` between the
closest points on the two features, with barrier stiffness ``kappa`` (passing ``mass``
raises, :data:`MASS_REMOVED_MSG`). The collision bound, rather than the unsigned
distance energy alone, is the feasibility mechanism. Friction is the classical
Coulomb law with a state carried across steps. Upstream provenance and
license details are recorded in ``NOTICE``.
"""

from __future__ import annotations

import numpy as np

try:                                                     # numba LBVH broad-phase (grid = fallback)
    from coupfe.operators.bvh_numba import build_bvh, query_csr
    _HAS_BVH = True
except Exception:
    _HAS_BVH = False

try:                                                     # numba self-contact incident-exclusion + ee pairs
    from coupfe.operators.contact3d_numba import vf_drop_incident_nb, ee_pairs_nb
    _HAS_INCIDENT = True
except Exception:
    _HAS_INCIDENT = False


# ---------------------------------------------------------------------------- distance coefficients
# Point-edge and point-triangle formulas from ppf-contact-solver (Apache-2.0).

def point_edge_coeff(p, e0, e1):
    """Closest-point weights (w0, w1) of ``p`` on the line of segment ``e0-e1`` (unclamped t; the callers
    clamp). Port of ``point_edge_distance_coeff``."""
    r = e1 - e0
    d = float(r @ r)
    if d > 0.0:
        t = float(r @ (p - e0)) / d
        return np.array([1.0 - t, t])
    return np.array([0.5, 0.5])


def point_triangle_coeff(p, t0, t1, t2):
    """Barycentric weights of the closest point of ``p`` on the triangle plane; degenerate-triangle
    fallback to the longest edge. Port of ``point_triangle_distance_coeff``."""
    r0 = t1 - t0
    r1 = t2 - t0
    n = np.cross(r0, r1)
    det = float(n @ n)
    if det > 0.0:
        q = p - t0
        u = np.cross(q, r1) @ n / det
        v = np.cross(r0, q) @ n / det
        return np.array([1.0 - u - v, u, v])
    e0, e1, e2 = t1 - t0, t2 - t1, t0 - t2     # degenerate → longest edge
    l0, l1, l2 = float(e0 @ e0), float(e1 @ e1), float(e2 @ e2)
    if l0 >= l1 and l0 >= l2:
        w = point_edge_coeff(p, t0, t1); return np.array([w[0], w[1], 0.0])
    if l1 >= l2:
        w = point_edge_coeff(p, t1, t2); return np.array([0.0, w[0], w[1]])
    w = point_edge_coeff(p, t2, t0); return np.array([w[1], 0.0, w[0]])


def _pt_closest_feature(p, t0, t1, t2):
    """Weights and frozen branch of the exact closest feature.

    Outside the face, minimize over ALL three closed segments.  Choosing the
    edge opposite the first negative plane weight fails on obtuse triangles.
    Strict comparisons give the same deterministic AB, BC, CA tie order in
    numpy and numba.  Degenerate triangles use the boundary only.
    """
    r0, r1 = t1 - t0, t2 - t0
    n = np.cross(r0, r1)
    c = point_triangle_coeff(p, t0, t1, t2)
    if n @ n > 0.0 and c.min() >= 0.0 and c.max() <= 1.0:
        return c, 0, -1, -1
    pts = (t0, t1, t2)
    best_d = np.inf
    best = None
    for i, j in ((0, 1), (1, 2), (2, 0)):
        e = pts[j] - pts[i]
        l2 = float(e @ e)
        t = min(1.0, max(0.0, float(e @ (p - pts[i])) / l2)) if l2 > 0.0 else 0.0
        delta = (p - pts[i]) - t * e
        d2 = float(delta @ delta)
        if d2 < best_d:
            w = np.zeros(3)
            w[i], w[j] = 1.0 - t, t
            if t <= 0.0:
                best = (w, 2, i, -1)
            elif t >= 1.0:
                best = (w, 2, j, -1)
            else:
                best = (w, 1, i, j)
            best_d = d2
    return best


def point_triangle_coeff_unclassified(p, t0, t1, t2):
    """Exact closest-point barycentric weights, including edges and vertices."""
    return _pt_closest_feature(p, t0, t1, t2)[0]


# ------------------------------------------------------- exact vertex-face normal tangent
# The default tangent ``2sg·qqᵀ`` freezes the closest-point weights ``w`` and the
# normal ``n``.  But `skills/contact.md` rule 2 says to freeze the DISCRETE
# decision and complex-step the smooth branch — and w, n are *smooth functions
# of X* once the branch (which feature: face interior / which edge / which
# vertex) is fixed.  Freezing them too drops ``−s g²·∇²d``: zero in the vertex
# block on the interior branch (d is LINEAR in P there), O(1) on a clamped
# edge/corner branch, where it makes the exact Hessian INDEFINITE.
_VF_INTERIOR, _VF_EDGE, _VF_VERT = 0, 1, 2


def vf_branch(p, t0, t1, t2):
    """Closest-feature decision shared with the distance and friction code."""
    _w, kind, i, j = _pt_closest_feature(p, t0, t1, t2)
    return kind, (() if kind == _VF_INTERIOR else (i, j) if kind == _VF_EDGE else (i,))


def _vf_weights_on_branch(X, branch):
    """Closest-point weights on the FROZEN branch — analytic (complex-safe) in
    ``X`` (12,).  At the real iterate these reproduce
    ``point_triangle_coeff_unclassified`` exactly; unlike it, they carry
    derivatives."""
    p = X[0:3]
    t = (X[3:6], X[6:9], X[9:12])
    kind, idx = branch
    w = np.zeros(3, dtype=X.dtype)
    if kind == _VF_VERT:
        w[idx[0]] = 1.0
        return w
    if kind == _VF_EDGE:
        i, j = idx
        e = t[j] - t[i]
        s_ = (e @ (p - t[i])) / (e @ e)
        w[i] = 1.0 - s_
        w[j] = s_
        return w
    r0, r1 = t[1] - t[0], t[2] - t[0]
    n = np.cross(r0, r1)
    q = p - t[0]
    det = n @ n                                      # analytic, no conjugation
    u = np.cross(q, r1) @ n / det
    v = np.cross(r0, q) @ n / det
    return np.array([1.0 - u - v, u, v], dtype=X.dtype)


def _vf_normal_residual(X, branch, dhat, kappa):
    """The barrier NORMAL residual as an analytic function of ``X`` on the
    frozen branch (complex-safe: ``√(Σv²)``, never ``abs``/``norm``)."""
    p = X[0:3]
    t = (X[3:6], X[6:9], X[9:12])
    w = _vf_weights_on_branch(X, branch)
    gv = p - (w[0] * t[0] + w[1] * t[1] + w[2] * t[2])
    d = np.sqrt(gv @ gv)
    n = gv / d
    g = dhat - d
    grad = np.concatenate([n, -w[0] * n, -w[1] * n, -w[2] * n])
    return -(kappa * g * g) * grad


def _vf_full_residual(X, branch, dhat, kappa, mu, eps, X0, carried, slip, kt=None, g0=None, Qn=None):
    """Normal + Coulomb-friction residual of one vertex-face pair on the frozen branch, complex-safe.

    Two discrete decisions are frozen: the closest-feature branch (as for the normal part) and the stick/slip
    regime (``slip=True``: the force is mu*lam_n*u/|u|; ``False``: mu*lam_n*u/eps', with eps' = eps for the law
    "coulomb", or mu*lam_n/kt for the fixed-stiffness law "coulomb_kt", whose stick force is then k_t u).  lam_n,
    n, the weights w, the surface rotation Q and the elastic slip u = P(r - Q(r0 - u_prev)) all carry derivatives
    (see :func:`objective_slip`); ``X0`` (the step-start stencil) and ``carried`` (the elastic slip carried from
    the last commit, or the force for ``kt``) are step constants.  ``g0`` (a fresh pair: the step-start gap of the
    same pair) applies the entry weight :func:`entry_weight` (a function of the current gap, differentiated) with
    zero carried state.  ``Qn`` (3,3,3), the nodal rotations of the face nodes, gives Q = sum_b w_b(X) Qn_b (their
    dependence on positions is not differentiated); without it Q is the face's own rotation.  At a real ``X`` it
    equals the residual of :func:`tri_barrier_eval`."""
    p = X[0:3]
    t = (X[3:6], X[6:9], X[9:12])
    w = _vf_weights_on_branch(X, branch)
    gv = p - (w[0] * t[0] + w[1] * t[1] + w[2] * t[2])
    d = np.sqrt(gv @ gv)
    n = gv / d
    g = dhat - d
    grad = np.concatenate([n, -w[0] * n, -w[1] * n, -w[2] * n])
    lam_n = kappa * g * g
    c = np.concatenate([np.ones(1, dtype=X.dtype), -w])
    nodes = X.reshape(4, 3)
    X0 = np.asarray(X0, dtype=float)
    if Qn is None:
        Q = face_rotation(nodes[1:4], X0[1:4])
    else:
        Q = w[0] * Qn[0] + w[1] * Qn[1] + w[2] * Qn[2]
    w_e = 1.0 if g0 is None else entry_weight(g0, d, dhat)
    if g0 is not None:
        carried = np.zeros(3)
    return -lam_n * grad + _friction_residual_cs(c, nodes, X0, n, Q, lam_n, mu, eps, carried, slip, kt, w_e)


def vf_exact_full_tangent(X, branch, dhat, kappa, mu, eps, X0, carried, slip, kt=None, g0=None, Qn=None, h=1e-30):
    """Exact ``∂(R_normal + R_friction)/∂X`` (12,12) by complex step of :func:`_vf_full_residual` (frozen branch,
    frozen stick/slip regime).  UNSYMMETRIC by nature (friction is non-conservative; the lam_n(X) coupling is
    one-directional); the solver treats K as general."""
    J = np.zeros((12, 12))
    for j in range(12):
        Xc = np.asarray(X, dtype=complex).copy()
        Xc[j] += 1j * h
        J[:, j] = np.imag(_vf_full_residual(Xc, branch, dhat, kappa, mu, eps, X0, carried, slip, kt, g0, Qn)) / h
    return J


def vf_exact_normal_tangent(X, branch, dhat, kappa, h=1e-30):
    """Exact ``∂R_normal/∂X`` (12,12) by COMPLEX-STEP of the frozen branch — no
    subtraction error, no hand-derived per-branch Hessians.  Symmetric to
    machine precision (it is an energy Hessian) and INDEFINITE on the clamped
    branch (that is correct, not a bug: the residual-norm line search needs a
    CONSISTENT tangent, not a positive-definite one)."""
    J = np.zeros((12, 12))
    for j in range(12):
        Xc = np.asarray(X, dtype=complex).copy()
        Xc[j] += 1j * h
        J[:, j] = np.imag(_vf_normal_residual(Xc, branch, dhat, kappa)) / h
    return J


# ---------------------------------------------------------------------------- Coulomb friction
# The classical Coulomb law with the friction state carried
# across steps per pair and returned radially to the cone.  For a pair with signed weights c (vertex-face
# [1, -w0, -w1, -w2]; edge-edge [a0, a1, -b0, -b1], so sum_b c_b = 0) and current/step-start stencils x_b/X0_b:
#
#     r  = sum_b c_b x_b                  the gap vector (n = r/|r|, P = I - n n),
#     r0 = sum_b c_b X0_b                 the same material points at the step start (the CURRENT weights),
#     u* = w P (r - Q (r0 - u_prev))      the trial elastic slip (w = 1 except for a fresh pair, below),
#     q  = mu lam_n u* / max(eps', |u*|)  node b receives c_b q in the residual (the friction force on the
#                                         secondary side is -q, against u*),
#     u_new = u* if |u*| <= eps', else eps' u*/|u*|   (committed at the end of the step).
#
# Two laws differ only in eps', the elastic slip at the onset of sliding:
#   "coulomb_kt" (the default; friction_kt required): eps' = mu lam_n / k_t, so
#       the stick force is k_t u* with a FIXED stiffness and the carried state is the force f = k_t u.  The stick
#       force does not follow the normal force: a closed stick cycle does no net work, also when the normal force
#       changes, and the sliding force is exactly mu lam_n.
#   "coulomb" (pressure-scaled, by explicit name; friction_eps): eps' = eps, the stick stiffness mu lam_n/eps follows
#       the normal force and the carried state is the elastic slip u.  A closed stick cycle in which the normal
#       force changes by dN does net work (1/2)(mu/eps) dN A^2 <= mu dN eps / 2 per cycle (A <= eps the tangential
#       amplitude).
#
# Q is the rotation of the surface at the contact over the step: for a vertex-face pair the interpolation
# sum_b w_b Qn_b of the face nodes' rotations (:func:`surface_nodal_rotations`; continuous across faces), or the
# face's own rotation in a kernel call without them (:func:`face_rotation`); for an edge pair the tilt of its
# contact normal (committed -> current) with the spin of its two edges (:func:`edge_pair_rotation`).  With it the
# slip increment is objective: a rigid motion of both bodies gives no slip, and the carried state (a global vector
# at the committed configuration) turns with the surface.  A pair that was not in contact at the last commit, or
# that is on a feature neither the same as nor adjacent to the committed one, is FRESH: zero carried state and
# w = :func:`entry_weight` (the fraction of the step after its gap crossed dhat, from the step-start gap of the same
# pair), so the travel before contact is not slip and the slip after it is.  Removed in December 2026: the per-step
# law (slip from each step's start, no memory of sticking), the projection P u_prev without the rotation Q (rigid
# rotations produced friction), the C1 mollifier (zero unloading stiffness at reversal) and the barrier mass term.
C1_REMOVED_MSG = (
    "friction_c1 (the C1 friction mollifier) is not available: with the carried elastic slip its unloading "
    "stiffness at reversal from sliding is zero, a wrong model; every route uses the radial return")
# The messages are the 2D operators' (one wording for 2D and 3D).
from coupfe.operators.contact import (KT_REQUIRED_MSG, MASS_REMOVED_MSG, REMOVED_FRICTION_MSG,  # noqa: E402,F401
                                      _check_barrier_inputs)
FRICTION_PERSISTENT_REMOVED_MSG = ("friction_persistent was removed in December 2026: both friction laws carry their "
                                   "state across steps; choose the law with friction_law")


def check_friction_eps(eps):
    """``eps`` (the elastic slip at the onset of sliding of the law "coulomb") must be a positive number."""
    if eps is None or not 0.0 < float(eps) < np.inf:
        raise ValueError(f"friction eps (the elastic slip at the onset of sliding of the pressure-scaled law "
                         f"'coulomb', which requires it) must be > 0 and finite, got {eps!r}")


def friction_law_choice(mu, friction_law, friction_kt, friction_eps):
    """The friction law of the 3D operators (the 2D twin is ``contact._friction_law_choice``):
    ``"coulomb_kt"`` (the default; with friction it needs ``friction_kt > 0``) or ``"coulomb"`` (the
    pressure-scaled law, by explicit name, with ``friction_eps > 0`` and without ``friction_kt``).  The removed
    laws' names raise.  Returns ``(law, k_t or None)``."""
    law = "coulomb_kt" if friction_law is None else friction_law
    if law not in ("coulomb", "coulomb_kt"):           # the removed laws' names included
        raise ValueError(f"friction_law {law!r}: only 'coulomb_kt' (the default) and 'coulomb' exist; "
                         + REMOVED_FRICTION_MSG)
    kt = None if friction_kt is None else float(friction_kt)
    if law == "coulomb":
        if kt is not None:
            raise ValueError("friction_law 'coulomb' does not use friction_kt (that is the law 'coulomb_kt')")
        if mu > 0.0:
            check_friction_eps(friction_eps)
    elif kt is not None and not 0.0 < kt < np.inf:
        raise ValueError("friction_kt (the fixed stick stiffness, force/length) must be > 0 and finite")
    elif mu > 0.0 and kt is None:
        raise ValueError(KT_REQUIRED_MSG)
    return law, kt


def _cross3(a, b, xp=np):
    return xp.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
                     a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def _dot3(a, b):
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _vf_projection_in_face(p, corners, xp):
    """Test whether the orthogonal projection falls on the triangle."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    ab, ac, ap = b - a, c - a, p - a
    normal = _cross3(ab, ac, xp)
    det = _dot3(normal, normal)
    scale = xp.where(det > 0.0, det, 1.0)
    u = _dot3(_cross3(ap, ac, xp), normal) / scale
    v = _dot3(_cross3(ab, ap, xp), normal) / scale
    return (det > 0.0) & (u >= 0.0) & (v >= 0.0) & (1.0 - u - v >= 0.0)


def _vf_frozen_handoff(pos, verts, faces, frozen, frozen_gap, closest, closest_gap, dhat, tie_rtol, xp=np):
    """Use the closest face when the frozen face no longer covers the contact.

    An out-of-band face gives way to an active face. While both are in the
    band, hand off when the orthogonal foot leaves the frozen triangle and
    is on the closer triangle. Keep the initial face through numerical ties
    and between two clamped projections.
    """
    active = (frozen >= 0) & (closest_gap < dhat)
    handoff = active & (frozen_gap >= dhat)
    check = xp.flatnonzero(active & (frozen_gap < dhat)
                          & (closest_gap * (1.0 + tie_rtol) < frozen_gap))
    if check.size:
        p = pos[verts[check]]
        on_frozen = _vf_projection_in_face(p, pos[faces[frozen[check]]], xp)
        on_closest = _vf_projection_in_face(p, pos[faces[closest[check]]], xp)
        handoff[check] = ~on_frozen & on_closest
    return handoff


def _skew3(v, xp=np):
    z = 0.0 * v[..., 0]
    return xp.stack([xp.stack([z, -v[..., 2], v[..., 1]], axis=-1),
                     xp.stack([v[..., 2], z, -v[..., 0]], axis=-1),
                     xp.stack([-v[..., 1], v[..., 0], z], axis=-1)], axis=-2)


def _unit3(a, xp=np):
    return a / xp.sqrt(_dot3(a, a))[..., None]


def feature_rotation(n, n0, E, E0, xp=np):
    """Rotation ``Q`` (…,3,3) of a contact feature over the step: ``Q = R_s R_t`` with

    * For ``n0·n >= 0``, ``R_t = c I + [v]x + v v^T/(1 + c)``, ``v = n0 x n``, ``c = n0·n`` maps the
      step-start unit normal ``n0`` to the current one ``n``. For ``n0·n < 0``, first turn ``n0`` to ``-n0``
      about a fixed perpendicular axis, then use the same formula from ``-n0`` to ``n``. This keeps the
      denominator at least one and maps the normals even at an exact half-turn.
    * ``R_s = cos(t) I + sin(t) [n]x + (1 - cos(t)) n n^T``: the spin about ``n`` with ``cos(t) = C/h``,
      ``sin(t) = S/h``, ``h = sqrt(S^2 + C^2)``, ``C = sum_k p0_k·p_k``, ``S = sum_k n·(p0_k x p_k)``, where
      ``p_k = P E_k`` are the current edge vectors projected on the current tangent plane and
      ``p0_k = R_t (I - n0 n0) E0_k`` the step-start ones projected on theirs and tilted into the current plane:
      the least-squares (Kabsch) angle that aligns the edges.  ``cos(t) = 1, sin(t) = 0`` if ``h = 0``.

    ``E``/``E0`` (…,k,3) are edge vectors (a zero edge adds nothing). The spin completes either tilt to the
    same best-aligned rotation when ``h > 0``. Exact for rigid motion, independent of edge order, and
    complex-step safe (``n0`` and ``E0`` are step constants). ``xp`` is the array module."""
    v = _cross3(n0, n, xp)
    c = _dot3(n0, n)
    eye = xp.eye(3)
    flip = xp.real(c) < 0.0
    c = xp.where(flip, -c, c)
    v = xp.where(flip[..., None], -v, v)
    Rt = (c[..., None, None] * eye + _skew3(v, xp)
          + v[..., :, None] * v[..., None, :] / (1.0 + c)[..., None, None])
    if bool(xp.any(flip)):
        n0r = xp.real(n0)
        e = (xp.arange(3) == xp.argmin(xp.abs(n0r), axis=-1)[..., None]).astype(float)
        a = _unit3(_cross3(n0r, e, xp), xp)
        Rh = 2.0 * a[..., :, None] * a[..., None, :] - eye
        Rt = xp.where(flip[..., None, None], Rt @ Rh, Rt)
    P0 = E0 - _dot3(E0, n0[..., None, :])[..., None] * n0[..., None, :]
    p0 = (Rt[..., None, :, :] @ P0[..., :, :, None])[..., 0]
    p = E - _dot3(E, n[..., None, :])[..., None] * n[..., None, :]
    C = _dot3(p0, p).sum(axis=-1)
    S = _dot3(n[..., None, :], _cross3(p0, p, xp)).sum(axis=-1)
    h = xp.sqrt(S * S + C * C)
    ok = xp.real(h) > 1e-300
    hs = xp.where(ok, h, 1.0)
    cs = xp.where(ok, C / hs, 1.0)
    sn = xp.where(ok, S / hs, 0.0)
    Rs = (cs[..., None, None] * eye + sn[..., None, None] * _skew3(n, xp)
          + (1.0 - cs)[..., None, None] * n[..., :, None] * n[..., None, :])
    return Rs @ Rt


def face_rotation(T, T0, xp=np):
    """:func:`feature_rotation` of a triangle: rows of ``T``/``T0`` (…,3,3) are its current/step-start nodes
    (A, B, C); the normals are unit((B - A) x (C - A)), the edges B - A, C - B, A - C.  A degenerate (zero-area)
    face, now or at the step start, gets the identity (it has no frame)."""
    E = xp.stack([T[..., 1, :] - T[..., 0, :], T[..., 2, :] - T[..., 1, :], T[..., 0, :] - T[..., 2, :]], axis=-2)
    E0 = xp.stack([T0[..., 1, :] - T0[..., 0, :], T0[..., 2, :] - T0[..., 1, :], T0[..., 0, :] - T0[..., 2, :]],
                  axis=-2)
    m = _cross3(E[..., 0, :], -E[..., 2, :], xp)
    m0 = _cross3(E0[..., 0, :], -E0[..., 2, :], xp)
    ml, m0l = xp.sqrt(_dot3(m, m)), xp.sqrt(_dot3(m0, m0))
    ok = (xp.real(ml) > 0.0) & (xp.real(m0l) > 0.0)
    unit = xp.asarray([0.0, 0.0, 1.0])
    n = xp.where(ok[..., None], m / xp.where(ok, ml, 1.0)[..., None], unit)
    n0 = xp.where(ok[..., None], m0 / xp.where(ok, m0l, 1.0)[..., None], unit)
    Q = feature_rotation(n, n0, E, E0, xp)
    return xp.where(ok[..., None, None], Q, xp.eye(3))


def node_face_table(faces, n_nodes):
    """Incident faces of each node, (n_nodes, max valence), padded with -1, in increasing face order (host
    numpy): the fixed summation order of :func:`surface_nodal_rotations`."""
    F = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if F.shape[0] == 0:
        return np.full((int(n_nodes), 1), -1, dtype=np.int64)
    node = F.ravel()
    fid = np.repeat(np.arange(F.shape[0], dtype=np.int64), 3)
    order = np.lexsort((fid, node))
    node, fid = node[order], fid[order]
    cnt = np.bincount(node, minlength=int(n_nodes))
    start = np.zeros(int(n_nodes) + 1, dtype=np.int64)
    np.cumsum(cnt, out=start[1:])
    table = np.full((int(n_nodes), max(int(cnt.max()), 1)), -1, dtype=np.int64)
    table[node, np.arange(node.size) - start[node]] = fid
    return table


def surface_nodal_rotations(pos, pos0, faces, xp=np, node_faces=None):
    """Rotation of a triangulated surface at each node over the step (n_nodes, 3, 3): the orthonormalized
    (polar, by SVD, det +1) area-weighted mean of the incident faces' :func:`face_rotation`; the identity at nodes
    on no (non-degenerate) face.  Interpolated with the contact weights (``Qn`` of :func:`tri_barrier_eval`) it
    gives a surface rotation that is continuous across faces: a vertex at a shared edge or node gets the same
    rotation from either face.  Exact for a rigid motion (every face and node rotation is then that rotation).
    ``node_faces`` is :func:`node_face_table` (built here if absent); the sums run over it in a fixed order, so
    the result is reproducible bit for bit (atomic scatter-adds were not)."""
    n_nodes = int(pos.shape[0])
    Qn = xp.broadcast_to(xp.eye(3), (n_nodes, 3, 3)).copy()
    if faces.shape[0] == 0:
        return Qn
    if node_faces is None:
        host = faces if isinstance(faces, np.ndarray) else faces.get()
        node_faces = xp.asarray(node_face_table(host, n_nodes))
    Qf = face_rotation(pos[faces], pos0[faces], xp).reshape(-1, 9)
    m = _cross3(pos[faces[:, 1]] - pos[faces[:, 0]], pos[faces[:, 2]] - pos[faces[:, 0]], xp)
    area = 0.5 * xp.sqrt(_dot3(m, m))
    acc = xp.zeros((n_nodes, 9))
    wsum = xp.zeros(n_nodes)
    for k in range(int(node_faces.shape[1])):
        fk = node_faces[:, k]
        ok = fk >= 0
        fs = xp.where(ok, fk, 0)
        wk = xp.where(ok, area[fs], 0.0)
        acc += wk[:, None] * Qf[fs]
        wsum += wk
    sel = xp.nonzero(wsum > 0.0)[0]
    if sel.size:
        Us, _s, Vt = xp.linalg.svd(acc[sel].reshape(-1, 3, 3))
        det = xp.linalg.det(Us @ Vt)
        Us[..., :, 2] *= xp.where(det < 0.0, -1.0, 1.0)[:, None]      # a proper rotation
        Qn[sel] = Us @ Vt
    return Qn


def edge_pair_rotation(n, n0, X, X0, xp=np):
    """:func:`feature_rotation` of an edge pair: ``n``/``n0`` the current/step-start contact normals (unit gap
    vectors at the closest points of each configuration), the edges ``x1 - x0`` and ``x3 - x2`` of the stencils
    ``X``/``X0`` (…,4,3) = [ea0, ea1, eb0, eb1]."""
    E = xp.stack([X[..., 1, :] - X[..., 0, :], X[..., 3, :] - X[..., 2, :]], axis=-2)
    E0 = xp.stack([X0[..., 1, :] - X0[..., 0, :], X0[..., 3, :] - X0[..., 2, :]], axis=-2)
    return feature_rotation(n, n0, E, E0, xp)


def ee_step_start_normal(X0):
    """Contact normal of an edge pair at the step start: unit(pa0 - pb0) with the closest points of the step-start
    stencil ``X0`` (4,3) (a step constant of :func:`edge_pair_rotation`); None if the edges touch there."""
    X0 = np.asarray(X0, dtype=float)
    a0, a1, b0, b1 = edge_edge_coeff_unclassified(X0[0], X0[1], X0[2], X0[3])
    r = (a0 * X0[0] + a1 * X0[1]) - (b0 * X0[2] + b1 * X0[3])
    d = float(np.sqrt(r @ r))
    return None if d == 0.0 else r / d


def entry_weight(g0, gap, dhat):
    """First-order fraction of the step after a fresh pair crosses ``dhat``.

    Interpolate the endpoint gaps to get ``1 - tau`` with ``tau = (g0 - dhat)/(g0 - gap)`` clipped
    to [0, 1] when the step-start gap ``g0`` of the same pair exceeds ``dhat``. Otherwise use 1.
    Scaling the whole-step slip approximates the slip after entry. On a curved path the error in one
    step can be as large as the friction force itself, and a rotating edge can give the wrong slip
    sign. The approximation converges as the step shrinks. Use small steps through contact entry.
    Complex-safe in ``gap``, with clipping decided on the real part.
    """
    if not float(np.real(g0)) > dhat:
        return 1.0
    den = g0 - gap
    tau = (g0 - dhat) / (den if np.real(den) > 0.0 else 1.0)
    if np.real(tau) < 0.0:
        return 1.0
    if np.real(tau) > 1.0:
        return 0.0
    return 1.0 - tau


def vf_step_start_gap(X0):
    """Gap of a vertex-face stencil ``X0`` (4,3) = [P, A, B, C] at the step start (closest-point distance)."""
    w = point_triangle_coeff_unclassified(X0[0], X0[1], X0[2], X0[3])
    r = X0[0] - (w[0] * X0[1] + w[1] * X0[2] + w[2] * X0[3])
    return float(np.sqrt(r @ r))


def ee_step_start_gap(X0):
    """Gap of an edge-edge stencil ``X0`` (4,3) at the step start (closest-point distance)."""
    a0, a1, b0, b1 = edge_edge_coeff_unclassified(X0[0], X0[1], X0[2], X0[3])
    r = (a0 * X0[0] + a1 * X0[1]) - (b0 * X0[2] + b1 * X0[3])
    return float(np.sqrt(r @ r))


def objective_slip(c, X, X0, n, Q, u_prev, xp=np):
    """The trial elastic slip ``u* = P (r - Q (r0 - u_prev))`` with ``r = sum_b c_b X_b``,
    ``r0 = sum_b c_b X0_b`` and ``P = I - n n`` (…,3); see the section comment above."""
    r = (c[..., :, None] * X).sum(axis=-2)
    r0 = (c[..., :, None] * X0).sum(axis=-2) - u_prev
    d = r - (Q @ r0[..., :, None])[..., 0]
    return d - _dot3(d, n)[..., None] * n


def _friction_residual_cs(c, nodes, X0, n, Q, lam_n, mu, eps, carried, slip, kt, w_e=1.0):
    """Friction part of the frozen-regime residual (complex-safe): c_b * mu lam_n u*/den for node b, den = |u*|
    when sliding, else eps (or mu lam_n/kt for the fixed-stiffness law, whose ``carried`` state is the force);
    ``w_e`` the entry weight of a fresh pair (its trial slip is w_e P(r - Q r0))."""
    carried = np.asarray(carried, dtype=float)
    up, eps_p = (carried, eps) if kt is None else (carried / kt, mu * lam_n / kt)
    u = w_e * objective_slip(c, nodes, X0, n, Q, up)
    # stick with the fixed stiffness: the force is kt u (also where lam_n is zero)
    lam = mu * lam_n / (np.sqrt(u @ u) if slip else eps_p) if (slip or kt is None) else kt
    return (c[:, None] * (lam * u)[None, :]).reshape(-1)


def _coulomb_update(u, lam_n, mu, eps, kt):
    """Radial return of one pair at the trial elastic slip ``u`` (3,).  Returns ``(lam, beta, slide, state)``:
    the force is ``lam u`` with ``lam = mu lam_n/max(eps', |u|)``; ``beta`` is the coefficient of ``-u^ u^`` in
    ``d(lam u)/du`` (``lam`` when sliding, else 0); ``state`` is the committed elastic slip (``u``, or
    ``eps' u/|u|`` when sliding) or, for the fixed-stiffness law, the committed force ``kt`` times it.
    ``eps' = eps``, or ``mu lam_n/kt``."""
    ut = float(np.sqrt(u @ u))
    eps_p = eps if kt is None else mu * lam_n / kt
    slide = ut > eps_p
    lam = mu * lam_n / max(eps_p, ut) if (slide or kt is None) else kt
    u_new = (eps_p / ut) * u if slide else u
    return lam, (lam if slide else 0.0), slide, (u_new if kt is None else kt * u_new)


def _friction_tangent_gn(c, n, lam, beta, u):
    """Gauss-Newton friction tangent of one pair, ``(c c^T) ⊗ (lam P - beta u^ u^)`` (12,12): exact in the slip
    with lam_n, n, the weights and Q frozen.  Symmetric PSD: ``(mu lam_n/eps') P`` in stick (``k_t P`` for the
    fixed-stiffness law), ``(mu lam_n/|u|)(P - u^ u^)`` when sliding.  The callers multiply it by the entry weight
    w of a fresh pair (its slip is w P(...), so du/dx_b = w c_b P)."""
    M = lam * (np.eye(3) - np.outer(n, n))
    if beta > 0.0:
        uh = u / np.sqrt(u @ u)
        M = M - beta * np.outer(uh, uh)
    return np.kron(np.outer(c, c), M)


def _friction_inputs(n_pair, mu, eps, X0, friction_kt, ft_prev, uel_prev, fresh, friction_c1, return_ft=False,
                     return_uel=False):
    """Validated friction inputs of a kernel call: None without friction (``mu == 0``), else ``(X0 (n,4,3),
    carried (n,3), fresh (n,) bool)``.  The law follows ``friction_kt`` (as the 2D kernel): given, the
    fixed-stiffness law "coulomb_kt" with the carried force ``ft_prev`` (``return_ft``); absent, the
    pressure-scaled law "coulomb" with the carried elastic slip ``uel_prev`` (``return_uel``) and ``eps``.  Calls
    that would drop a requested friction silently, pass the state of the other law, or run the removed laws,
    raise."""
    if friction_c1:
        raise ValueError(C1_REMOVED_MSG)
    if friction_kt is None and (ft_prev is not None or return_ft):
        raise ValueError("ft_prev/return_ft are the carried force of the fixed-stiffness law: pass friction_kt")
    if friction_kt is not None and (uel_prev is not None or return_uel):
        raise ValueError("the fixed-stiffness law (friction_kt) carries the force ft_prev (return_ft), not the "
                         "elastic slip uel_prev (return_uel)")
    if not mu > 0.0:
        return None
    if X0 is None:
        raise ValueError("mu > 0 needs X0, the step-start stencil, with the carried friction state (calls without "
                         "it used to drop friction silently): " + REMOVED_FRICTION_MSG)
    if friction_kt is None:
        if uel_prev is None:
            raise ValueError("pass the carried elastic slip uel_prev (zeros at first contact): " + REMOVED_FRICTION_MSG)
        check_friction_eps(eps)
        carried = np.asarray(uel_prev, dtype=float).reshape(n_pair, 3)
    else:
        if ft_prev is None:
            raise ValueError("the fixed-stiffness law needs the carried force ft_prev (zeros at first contact): "
                             + REMOVED_FRICTION_MSG)
        if not float(friction_kt) > 0.0:
            raise ValueError("friction_kt (the fixed stick stiffness, force/length) must be > 0")
        carried = np.asarray(ft_prev, dtype=float).reshape(n_pair, 3)
    fr = np.zeros(n_pair, dtype=bool) if fresh is None else np.asarray(fresh, dtype=bool).reshape(n_pair)
    return np.asarray(X0, dtype=float).reshape(n_pair, 4, 3), carried, fr


# ---------------------------------------------------------------------------- point-triangle barrier
def tri_barrier_eval(P, A, B, C, *, dhat, kappa, mass=None, mu=0.0, eps=None, X0=None,
                     friction_kt=None, ft_prev=None, return_ft=False,
                     exact_tangent=False, exact_friction_tangent=False,
                     friction_c1=False, uel_prev=None, return_uel=False, fresh=None, Qn=None):
    """Point-triangle **cubic barrier** (vertex P vs deformable face A,B,C), per-pair over ``n_pair``.

    Gap = closest-point distance ``|P − (w·triangle)|`` via the *robust* ported weights ``w`` (handles
    face/edge/vertex contact). Active where ``0 < gap < d̂``. Residual = ``−κ(d̂−gap)²·[n, −w₀n, −w₁n, −w₂n]``
    over ``X=[P,A,B,C]`` (action-reaction: Σforce=0); PSD tangent ``2κg·gradᵀgrad`` (``n``, ``w`` frozen,
    ``g = d̂ − gap``), or the consistent frozen-branch tangent with ``exact_tangent``.  The barrier stiffness is
    ``κ``: the inertial stiffening ``s = κ + M/gap²`` was removed (not dimensionally consistent);
    passing ``mass`` raises (:data:`MASS_REMOVED_MSG`).  Penetration-free is the CCD's job, not a signed gap.

    Args ``P,A,B,C`` ``(n_pair,3)``. Returns ``(R, K, active)`` with ``R`` ``(n_pair,12)``, ``K``
    ``(n_pair,12,12)``, ``active`` ``(n_pair,)``.

    Friction (``mu > 0``; the Coulomb law of the section comment above): ``X0`` (n_pair,4,3) is the step-start
    stencil and ``fresh`` (n_pair,) marks new contacts with zero carried state. The first-order
    :func:`entry_weight` approximates post-entry slip. Use small steps through contact entry.
    The law follows ``friction_kt``, as in the 2D kernel:

    * ``friction_kt`` given ("coulomb_kt", the default law of the operators): the force
      ``ft_prev`` (n_pair,3) carried from the last commit (zeros at first contact), the stick force ``k_t u*``,
      returned to ``|q| <= mu lam_n``; ``return_ft`` appends the committed force.  ``eps`` is not used.  The
      stick force does not follow the normal force, so a closed stick cycle does no net work.
    * otherwise ("coulomb", pressure-scaled): the elastic slip ``uel_prev`` (n_pair,3) and ``eps`` (required, the
      elastic slip at the onset of sliding), ``q = mu lam_n u*/max(eps, |u*|)``; ``return_uel`` appends the
      committed elastic slip.  A closed stick cycle in which the normal force changes by dN does net work, at
      most ``mu dN eps/2``.

    The committed state is zero for fresh and inactive pairs.  ``exact_friction_tangent`` replaces K of each
    friction pair with the complex-step tangent of its full residual (:func:`vf_exact_full_tangent`).  ``Qn``
    (n_pair,3,3,3) are the rotations over the step of the face's three nodes (:func:`surface_nodal_rotations`,
    passed by the operator); the surface rotation at the contact is then Q = sum_b w_b Qn_b, continuous across
    faces (a vertex at a shared edge or node gets the same Q from either face, so Newton does not
    stall where "closest" pairing switches faces on aligned meshes).  Without ``Qn``, Q is the
    face's own rotation (:func:`face_rotation`).  A friction call without the carried state, with the state of
    the other law, or with the removed C1 mollifier, raises.
    """
    if mass is not None:
        raise ValueError(MASS_REMOVED_MSG)
    P = np.asarray(P, dtype=float); A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float); C = np.asarray(C, dtype=float)
    n_pair = P.shape[0]
    R = np.zeros((n_pair, 12))
    K = np.zeros((n_pair, 12, 12))
    active = np.zeros(n_pair, dtype=bool)
    fric = _friction_inputs(n_pair, mu, eps, X0, friction_kt, ft_prev, uel_prev, fresh, friction_c1, return_ft,
                            return_uel)
    commit = np.zeros((n_pair, 3)) if (return_ft or return_uel) else None
    Qn = None if Qn is None else np.asarray(Qn, dtype=float).reshape(n_pair, 3, 3, 3)
    for i in range(n_pair):
        w = point_triangle_coeff_unclassified(P[i], A[i], B[i], C[i])
        closest = w[0] * A[i] + w[1] * B[i] + w[2] * C[i]
        gap_vec = P[i] - closest
        gap = float(np.sqrt(gap_vec @ gap_vec))
        if gap >= dhat or gap == 0.0:
            continue
        active[i] = True
        n = gap_vec / gap                                  # closest→P (separating) direction
        g = dhat - gap
        grad = np.concatenate([n, -w[0] * n, -w[1] * n, -w[2] * n])    # ∂gap/∂X (frozen w, n)
        R[i] = -(kappa * g * g) * grad
        X12 = np.concatenate([P[i], A[i], B[i], C[i]])
        # Rank-1 part of ∂R/∂X (n, w frozen).  The dropped piece is the distance CURVATURE −κ g²·∇²d:
        # zero in the vertex block on the interior branch, O(1) on the clamped edge/corner branch.
        if exact_tangent:
            # The CONSISTENT normal tangent — freeze only the discrete
            # branch, differentiate through w(X), n(X).  Indefinite on the
            # clamped branch BY DESIGN (an energy Hessian there is); the
            # residual-norm line search needs consistency, not definiteness.
            K[i] = vf_exact_normal_tangent(X12, vf_branch(P[i], A[i], B[i], C[i]), dhat, kappa)
        else:
            K[i] = (2.0 * kappa * g) * np.outer(grad, grad)  # PSD rank-1
        if fric is None:
            continue
        X0s, carried, fresh_ = fric
        c = np.array([1.0, -w[0], -w[1], -w[2]])
        cur = np.array([P[i], A[i], B[i], C[i]])
        Qi = None if Qn is None else Qn[i]
        Q = face_rotation(cur[1:4], X0s[i, 1:4]) if Qi is None else w[0] * Qi[0] + w[1] * Qi[1] + w[2] * Qi[2]
        # a fresh pair (new contact): zero carried state, and only the part of this step after it touched counts
        g0 = vf_step_start_gap(X0s[i]) if fresh_[i] else None
        w_e = 1.0 if g0 is None else entry_weight(g0, gap, dhat)
        ci = np.zeros(3) if fresh_[i] else carried[i]
        up = ci if friction_kt is None else ci / friction_kt
        u = w_e * objective_slip(c, cur, X0s[i], n, Q, up)
        lam_n = kappa * g * g
        lam, beta, slide, state = _coulomb_update(u, lam_n, mu, eps, friction_kt)
        R[i] += np.kron(c, lam * u)
        if exact_friction_tangent:
            # The FULL consistent tangent (normal + friction complex-stepped together on the frozen
            # branch and the frozen stick/slip regime) REPLACES K for this pair; R stays the residual above (the
            # frozen residual equals it at the iterate)
            K[i] = vf_exact_full_tangent(X12, vf_branch(P[i], A[i], B[i], C[i]), dhat, kappa, mu, eps,
                                         X0s[i], ci, slide, friction_kt, g0, Qi)
        else:
            K[i] += w_e * _friction_tangent_gn(c, n, lam, beta, u)
        if commit is not None:
            commit[i] = state
    if commit is not None:
        return R, K, active, commit
    return R, K, active


# ---------------------------------------------------------------------------- edge-edge coefficients
# The closest points are either in both interiors, an endpoint and the other
# edge's interior, or two endpoints. Parallel lines have no unique interior
# pair. Use an endpoint projection for their residual and frozen-branch tangent.
_EE_INTERIOR, _EE_PE, _EE_VV = 0, 1, 2
_EE_PARALLEL_SIN2 = (32 * np.finfo(float).eps)**2


def _ee_line_system(r0, r1, rhs):
    """Numerators and denominator of the closest parameters on the two lines.

    Cross products avoid subtracting nearly equal products in the Gram determinant.
    The same formula works for the complex-step tangent.
    """
    normal = np.cross(r0, r1)
    return np.cross(rhs, r1) @ normal, np.cross(rhs, r0) @ normal, normal @ normal


def edge_edge_coeff(ea0, ea1, eb0, eb1):
    """Unclamped closest-point weights on the two supporting lines."""
    r0, r1 = ea1 - ea0, eb1 - eb0
    s, t, det = _ee_line_system(r0, r1, eb0 - ea0)
    if det <= _EE_PARALLEL_SIN2 * (r0 @ r0) * (r1 @ r1):
        return np.r_[1.0, 0.0, point_edge_coeff(ea0, eb0, eb1)]
    s, t = s / det, t / det
    return np.array([1.0 - s, s, 1.0 - t, t])


def _ee_closest(ea0, ea1, eb0, eb1):
    """Closest weights and feature branch of the finite segments."""
    r0, r1 = ea1 - ea0, eb1 - eb0
    s, t, det = _ee_line_system(r0, r1, eb0 - ea0)
    if det > _EE_PARALLEL_SIN2 * (r0 @ r0) * (r1 @ r1):
        s, t = s / det, t / det
        if 0.0 < s < 1.0 and 0.0 < t < 1.0:
            return np.array([1.0 - s, s, 1.0 - t, t]), (_EE_INTERIOR, ())

    pts = (ea0, ea1, eb0, eb1)
    best_distance = np.inf
    for point, edge0, edge1 in ((0, 2, 3), (1, 2, 3), (2, 0, 1), (3, 0, 1)):
        edge = pts[edge1] - pts[edge0]
        delta = pts[point] - pts[edge0]
        length2 = edge @ edge
        ratio = np.clip((delta @ edge) / length2, 0.0, 1.0) if length2 > 0.0 else 0.0
        gap = delta - ratio * edge
        distance = gap @ gap
        if distance < best_distance:
            best_distance = distance
            weights = np.zeros(4)
            weights[point] = 1.0
            weights[edge0], weights[edge1] = 1.0 - ratio, ratio
            if 0.0 < ratio < 1.0:
                branch = (_EE_PE, (point, edge0, edge1))
            else:
                branch = (_EE_VV, (point, edge1 if ratio == 1.0 else edge0))
    return weights, branch


def edge_edge_coeff_unclassified(ea0, ea1, eb0, eb1):
    """Closest-point weights (a0, a1, b0, b1) on the finite segments."""
    return _ee_closest(ea0, ea1, eb0, eb1)[0]


def ee_branch(ea0, ea1, eb0, eb1):
    """Closest-feature branch at the real iterate."""
    return _ee_closest(ea0, ea1, eb0, eb1)[1]


def _ee_weights_on_branch(X, branch):
    """Signed closest-point weights (a0, a1, b0, b1) on the FROZEN branch —
    analytic (complex-safe) in ``X`` (12,) = [ea0, ea1, eb0, eb1]."""
    pts = (X[0:3], X[3:6], X[6:9], X[9:12])
    kind, idx = branch
    w = np.zeros(4, dtype=X.dtype)
    if kind == _EE_VV:
        w[idx[0]] = 1.0
        w[idx[1]] = 1.0
        return w
    if kind == _EE_PE:
        pi, ei, ej = idx
        e = pts[ej] - pts[ei]
        s_ = (e @ (pts[pi] - pts[ei])) / (e @ e)
        w[pi] = 1.0
        w[ei] = 1.0 - s_
        w[ej] = s_
        return w
    s, t, det = _ee_line_system(pts[1] - pts[0], pts[3] - pts[2], pts[2] - pts[0])
    x0, x1 = s / det, t / det
    return np.array([1.0 - x0, x0, 1.0 - x1, x1], dtype=X.dtype)


def _ee_normal_residual(X, branch, dhat, kappa):
    """The EE barrier NORMAL residual as an analytic function of ``X`` on the
    frozen branch (complex-safe: ``√(Σv²)``, never ``abs``/``norm``)."""
    w = _ee_weights_on_branch(X, branch)
    a0, a1, b0, b1 = w[0], w[1], w[2], w[3]
    gv = (a0 * X[0:3] + a1 * X[3:6]) - (b0 * X[6:9] + b1 * X[9:12])
    d = np.sqrt(gv @ gv)
    n = gv / d
    g = dhat - d
    grad = np.concatenate([a0 * n, a1 * n, -b0 * n, -b1 * n])
    return -(kappa * g * g) * grad


def ee_exact_normal_tangent(X, branch, dhat, kappa, h=1e-30):
    """Exact ``∂R_normal/∂X`` (12,12) by COMPLEX-STEP of the frozen branch —
    the EE twin of :func:`vf_exact_normal_tangent`.  Symmetric (energy
    Hessian), indefinite on clamped branches by design."""
    J = np.zeros((12, 12))
    for j in range(12):
        Xc = np.asarray(X, dtype=complex).copy()
        Xc[j] += 1j * h
        J[:, j] = np.imag(_ee_normal_residual(Xc, branch, dhat, kappa)) / h
    return J


def _ee_full_residual(X, branch, dhat, kappa, mu, eps, X0, n0, carried, slip, kt=None, g0=None):
    """Normal + Coulomb-friction residual of one edge pair on the frozen branch, complex-safe: the edge-edge twin
    of :func:`_vf_full_residual` (both laws), with the edge-pair rotation (``n0``, the step-start contact normal,
    is a step constant)."""
    w = _ee_weights_on_branch(X, branch)
    a0, a1, b0, b1 = w[0], w[1], w[2], w[3]
    gv = (a0 * X[0:3] + a1 * X[3:6]) - (b0 * X[6:9] + b1 * X[9:12])
    d = np.sqrt(gv @ gv)
    n = gv / d
    g = dhat - d
    grad = np.concatenate([a0 * n, a1 * n, -b0 * n, -b1 * n])
    lam_n = kappa * g * g
    c = np.array([a0, a1, -b0, -b1])
    nodes = X.reshape(4, 3)
    X0 = np.asarray(X0, dtype=float)
    Q = edge_pair_rotation(n, np.asarray(n0, dtype=float), nodes, X0)
    w_e = 1.0 if g0 is None else entry_weight(g0, d, dhat)
    if g0 is not None:
        carried = np.zeros(3)
    return -lam_n * grad + _friction_residual_cs(c, nodes, X0, n, Q, lam_n, mu, eps, carried, slip, kt, w_e)


def ee_exact_full_tangent(X, branch, dhat, kappa, mu, eps, X0, n0, carried, slip, kt=None, g0=None, h=1e-30):
    """Exact ``∂(R_normal + R_friction)/∂X`` (12,12) of an edge pair by complex step of :func:`_ee_full_residual`
    (frozen branch and stick/slip regime).  Unsymmetric."""
    J = np.zeros((12, 12))
    for j in range(12):
        Xc = np.asarray(X, dtype=complex).copy()
        Xc[j] += 1j * h
        J[:, j] = np.imag(_ee_full_residual(Xc, branch, dhat, kappa, mu, eps, X0, n0, carried, slip, kt, g0)) / h
    return J


def edge_edge_barrier_eval(P0, P1, Q0, Q1, *, dhat, kappa, mass=None, mu=0.0, eps=None, X0=None,
                           exact_tangent=False, exact_friction_tangent=False, friction_c1=False,
                           friction_kt=None, ft_prev=None, return_ft=False,
                           uel_prev=None, return_uel=False, fresh=None, n0_prev=None, return_normal=False):
    """Edge-edge cubic barrier (segment P0-P1 vs Q0-Q1), per-pair. Gap = closest-point distance via
    the robust ported weights; residual ``−κ(d̂−gap)²·[a0 n, a1 n, −b0 n, −b1 n]`` over
    ``X=[P0,P1,Q0,Q1]`` (action-reaction), PSD tangent — or the CONSISTENT frozen-branch
    complex-step Jacobian with ``exact_tangent=True`` .  Passing ``mass`` raises (removed,
    :data:`MASS_REMOVED_MSG`).

    Friction as the vertex-face kernel (both laws, chosen by ``friction_kt``; the friction section above), with
    the edge-pair rotation: ``X0`` is the step-start stencil and ``fresh`` marks new contacts.
    The first-order :func:`entry_weight` approximates post-entry slip. Use small steps through contact entry.
    The carried state of edge P relative to edge Q (zeros at first contact) is the force ``ft_prev`` with ``friction_kt``
    ("coulomb_kt"), else the elastic slip ``uel_prev`` with ``eps`` ("coulomb"); ``return_ft``/``return_uel``
    append the committed state; ``exact_friction_tangent`` the complex-step tangent of the full residual
    (:func:`ee_exact_full_tangent`).  ``n0_prev`` (n_pair,3) is the contact normal committed with the carried
    state (the tilt of :func:`edge_pair_rotation` starts from it; for a pair that carries the state of an adjacent
    pair, the step-start geometry of the new pair does not give it); where it is absent or zero, the step-start
    normal of ``X0`` is used (:func:`ee_step_start_normal`).  ``return_normal`` appends the current contact normals
    (n_pair,3), zero for inactive pairs."""
    if mass is not None:
        raise ValueError(MASS_REMOVED_MSG)
    P0 = np.asarray(P0, float); P1 = np.asarray(P1, float)
    Q0 = np.asarray(Q0, float); Q1 = np.asarray(Q1, float)
    n_pair = P0.shape[0]
    R = np.zeros((n_pair, 12))
    K = np.zeros((n_pair, 12, 12))
    active = np.zeros(n_pair, dtype=bool)
    fric = _friction_inputs(n_pair, mu, eps, X0, friction_kt, ft_prev, uel_prev, fresh, friction_c1, return_ft,
                            return_uel)
    commit = np.zeros((n_pair, 3)) if (return_ft or return_uel) else None
    normals = np.zeros((n_pair, 3)) if return_normal else None
    n0p = None if n0_prev is None else np.asarray(n0_prev, dtype=float).reshape(n_pair, 3)
    for i in range(n_pair):
        (a0, a1, b0, b1), branch = _ee_closest(P0[i], P1[i], Q0[i], Q1[i])
        gap_vec = (a0 * P0[i] + a1 * P1[i]) - (b0 * Q0[i] + b1 * Q1[i])
        gap = float(np.sqrt(gap_vec @ gap_vec))
        if gap >= dhat or gap == 0.0:
            continue
        active[i] = True
        n = gap_vec / gap
        if normals is not None:
            normals[i] = n
        g = dhat - gap
        grad = np.concatenate([a0 * n, a1 * n, -b0 * n, -b1 * n])
        R[i] = -(kappa * g * g) * grad
        X12 = np.concatenate([P0[i], P1[i], Q0[i], Q1[i]])
        if exact_tangent:
            # consistent frozen-branch tangent (see the vertex-face kernel above)
            K[i] = ee_exact_normal_tangent(X12, branch, dhat, kappa)
        else:
            K[i] = (2.0 * kappa * g) * np.outer(grad, grad)  # PSD rank-1 (n, weights frozen)
        if fric is None:
            continue
        X0s, carried, fresh_ = fric
        c = np.array([a0, a1, -b0, -b1])
        cur = np.array([P0[i], P1[i], Q0[i], Q1[i]])
        if n0p is not None and float(n0p[i] @ n0p[i]) > 0.0:
            n0 = n0p[i]
        else:
            n0 = ee_step_start_normal(X0s[i])
            n0 = n if n0 is None else n0
        Q = edge_pair_rotation(n, n0, cur, X0s[i])
        # a fresh pair (new contact): zero carried state, and only the part of this step after it touched counts
        g0 = ee_step_start_gap(X0s[i]) if fresh_[i] else None
        w_e = 1.0 if g0 is None else entry_weight(g0, gap, dhat)
        ci = np.zeros(3) if fresh_[i] else carried[i]
        up = ci if friction_kt is None else ci / friction_kt
        u = w_e * objective_slip(c, cur, X0s[i], n, Q, up)
        lam_n = kappa * g * g
        lam, beta, slide, state = _coulomb_update(u, lam_n, mu, eps, friction_kt)
        R[i] += np.kron(c, lam * u)
        if exact_friction_tangent:
            K[i] = ee_exact_full_tangent(X12, branch, dhat, kappa, mu, eps,
                                         X0s[i], n0, ci, slide, friction_kt, g0)
        else:
            K[i] += w_e * _friction_tangent_gn(c, n, lam, beta, u)
        if commit is not None:
            commit[i] = state
    out = (R, K, active) + ((commit,) if commit is not None else ()) + ((normals,) if normals is not None else ())
    return out


# ---------------------------------------------------------------------------- ACCD (additive CCD)
# Port of ppf-contact-solver/crates/.../contact/accd.hpp (Apache-2.0). Conservative advancement:
# returns the time-of-impact (max safe fraction of the step) that keeps features apart.

def _centerize(pts):
    """Subtract the centroid (translation-invariance / float precision); pts (C, 3)."""
    return pts - pts.mean(axis=0)


def _max_relative_u(u):
    """Max pairwise relative speed ‖u_i − u_j‖ over the C points; u (C, 3)."""
    m = 0.0
    C = len(u)
    for i in range(C):
        for j in range(i + 1, C):
            d = u[i] - u[j]
            m = max(m, float(d @ d))
    return float(np.sqrt(m))


# Two features in touch have a computed distance of about 1e-16 of their size instead of 0. Below this share of
# the size a distance is rounding, and a step from there could end on the other side.
TOUCH_RTOL = 1e-13


def accd_toi(x0, dx, sq_dist, *, offset=0.0, max_t=1.0, reduction=0.2, max_iter=100):
    """Additive-CCD time-of-impact for points ``x0`` (C,3) moving by ``dx`` over [0,max_t], keeping
    ``sqrt(sq_dist) > offset``. ``sq_dist(x)`` = squared closest-feature distance. Port of
    ``accd::ccd_helper`` (conservative advancement; returns ``max_t`` if never within reach).
    A pair that starts at or inside ``offset``, up to rounding, returns 0 if it moves: the distance has
    no sign, so the outward direction is unknown."""
    u_max = _max_relative_u(dx)
    if u_max == 0.0:
        return max_t
    toi = 0.0
    if not np.sqrt(sq_dist(x0)) - offset > TOUCH_RTOL * float(np.abs(x0).max()):
        return toi
    eps = reduction * (np.sqrt(sq_dist(x0)) - offset)
    target = eps + offset
    eps_sqr = eps * eps
    inv = 1.0 / u_max
    for _ in range(max_iter):
        d2 = sq_dist(x0 + toi * dx)
        d_minus_target = (d2 - target * target) / (np.sqrt(d2) + target)
        if (max_t - toi) * u_max < d_minus_target - eps:
            return max_t
        if toi > 0.0 and d_minus_target * d_minus_target < eps_sqr:
            break
        toi_next = toi + d_minus_target * inv
        if toi_next == toi:
            break
        toi = toi_next
        if toi > max_t:
            return max_t
    return toi


def _pt_sq(x):                                             # x (4,3) = [P, t0, t1, t2]
    P, t0, t1, t2 = x
    c = point_triangle_coeff_unclassified(P, t0, t1, t2)
    y = c[0] * (t0 - P) + c[1] * (t1 - P) + c[2] * (t2 - P)
    return float(y @ y)


def _ee_sq(x):                                             # x (4,3) = [p0, p1, q0, q1]
    p0, p1, q0, q1 = x
    c = edge_edge_coeff_unclassified(p0, p1, q0, q1)
    d = (c[0] * p0 + c[1] * p1) - (c[2] * q0 + c[3] * q1)
    return float(d @ d)


def point_triangle_toi(p0, p1, t00, t01, t02, t10, t11, t12, **kw):
    """ACCD time-of-impact for vertex p (p0→p1) vs triangle (t0*,t1*,t2* : 0→1 positions)."""
    x0 = _centerize(np.array([p0, t00, t01, t02], dtype=float))
    dx = _centerize(np.array([p1 - p0, t10 - t00, t11 - t01, t12 - t02], dtype=float))
    return accd_toi(x0, dx, _pt_sq, **kw)


def edge_edge_toi(a00, a01, b00, b01, a10, a11, b10, b11, **kw):
    """ACCD time-of-impact for edge (a00-a01)→(a10-a11) vs edge (b00-b01)→(b10-b11)."""
    x0 = _centerize(np.array([a00, a01, b00, b01], dtype=float))
    dx = _centerize(np.array([a10 - a00, a11 - a01, b10 - b00, b11 - b01], dtype=float))
    return accd_toi(x0, dx, _ee_sq, **kw)


def _grid_bin(los, his, cell):
    """Bin axis-aligned boxes ``[los, his]`` (each ``(n, 3)``) into integer 3D cells of size
    ``cell``; returns ``{(i,j,k): [box indices]}``."""
    grid = {}
    cl = np.floor(los / cell).astype(np.int64)
    ch = np.floor(his / cell).astype(np.int64)
    for e in range(len(los)):
        for i in range(int(cl[e, 0]), int(ch[e, 0]) + 1):
            for j in range(int(cl[e, 1]), int(ch[e, 1]) + 1):
                for k in range(int(cl[e, 2]), int(ch[e, 2]) + 1):
                    grid.setdefault((i, j, k), []).append(e)
    return grid


def vertex_face_candidates(positions, vertices, faces, dhat, *, cell=None, self_contact=False):
    """Per vertex → candidate face indices (superset of faces within ``d̂``). ``faces`` ``(n_f, 3)``
    node ids. Each face's (AABB + d̂) is binned; a vertex queries its own cell, then a **point-to-AABB
    distance prune** drops cell co-occupants whose AABB is provably > ``d̂`` away (tight superset: since
    ``dist(v, AABB) ≤ dist(v, face) < d̂`` for any face truly within ``d̂``, the prune never drops a real
    contact — it only removes the grid's coarse-cell false positives).

    ``self_contact=True`` (one body's surface against itself): drop candidates where the vertex is a node
    of the face (incident-exclusion — gap ≡ 0; numba kernel). Faces in the vertex's 1-ring that do NOT
    contain it sit ≥ one element-height away, so for ``d̂`` < mesh size this is the complete exclusion."""
    pos = np.asarray(positions, dtype=float)
    faces = np.asarray(faces, dtype=int)
    vertices = np.asarray(vertices, dtype=int)
    if len(faces) == 0 or len(vertices) == 0:
        return {}
    xf = pos[faces]                                        # (n_f, 3, 3)
    fmin = xf.min(1); fmax = xf.max(1)                     # raw face AABBs (n_f, 3)
    pv = pos[vertices]
    d2 = dhat * dhat
    out = {}
    if _HAS_BVH:                                           # LBVH query (non-uniform-robust) + AABB prune
        bv = build_bvh(fmin, fmax, 8)
        cand, ptr = query_csr(pv - dhat, pv + dhat, fmin, fmax, *bv)
        if not cand.size:
            return out
        # VECTORIZED point-to-AABB prune over ALL candidates at once (no per-vertex Python loop):
        vrep = np.repeat(np.arange(len(vertices)), np.diff(ptr))     # owning vertex per candidate
        vp = pv[vrep]
        clamped = np.minimum(np.maximum(vp, fmin[cand]), fmax[cand])
        keep = np.sum((vp - clamped) ** 2, axis=1) < d2             # dist(v, faceAABB)² < d̂²
        kv = vrep[keep]; kf = cand[keep]
        if self_contact and kv.size:                                # drop incident (vertex ∈ face) pairs
            vid = vertices[kv].astype(np.int64)
            if _HAS_INCIDENT:
                ok = vf_drop_incident_nb(vid, kf.astype(np.int64), faces)
            else:
                ok = ~(faces[kf] == vid[:, None]).any(axis=1)
            kv = kv[ok]; kf = kf[ok]
        if kv.size:                                                 # group surviving faces by vertex
            uniq, starts = np.unique(kv, return_index=True)
            ends = np.append(starts[1:], kv.size)
            for u, s, e in zip(uniq, starts, ends):
                out[int(vertices[u])] = np.sort(kf[s:e])
        return out
    if cell is None:                                       # uniform-grid fallback (no numba)
        cell = float(max((fmax - fmin).max(), dhat))
    cell = max(cell, 1e-30)
    grid = _grid_bin(fmin - dhat, fmax + dhat, cell)
    vc = np.floor(pv / cell).astype(np.int64)
    for vi in range(len(vertices)):
        c = grid.get((int(vc[vi, 0]), int(vc[vi, 1]), int(vc[vi, 2])))
        if not c:
            continue
        c = np.fromiter(set(c), dtype=np.int64)
        clamped = np.minimum(np.maximum(pv[vi], fmin[c]), fmax[c])
        keep = np.sum((pv[vi] - clamped) ** 2, axis=1) < d2
        c = c[keep]
        if self_contact and len(c):                                 # drop incident (vertex ∈ face) faces
            c = c[~(faces[c] == int(vertices[vi])).any(axis=1)]
        if len(c):
            out[int(vertices[vi])] = np.sort(c)
    return out


def edge_edge_candidates(positions, edges, dhat, *, cell=None, exclude_shared=True):
    """Candidate edge-index pairs ``(i, j)`` with ``i < j`` (superset of edge pairs within ``d̂``),
    excluding edges that share a node. ``edges`` ``(n_e, 2)`` node ids."""
    pos = np.asarray(positions, dtype=float)
    edges = np.asarray(edges, dtype=int)
    if len(edges) == 0:
        return []
    xe = pos[edges]                                        # (n_e, 2, 3)
    emin = xe.min(1); emax = xe.max(1)                     # raw edge AABBs (n_e, 3)
    d2 = dhat * dhat
    pairs = set()

    def _consider(i, j):                                   # i<j, shared-vertex exclusion, AABB prune
        if exclude_shared and (set(edges[i].tolist()) & set(edges[j].tolist())):
            return
        gap = np.maximum(0.0, np.maximum(emin[i] - emax[j], emin[j] - emax[i]))
        if float(gap @ gap) < d2:                          # AABB-to-AABB dist ≤ edge-edge dist → superset
            pairs.add((i, j))

    if _HAS_BVH:                                           # LBVH query per edge (its d̂-expanded box)
        bv = build_bvh(emin, emax, 8)
        cand, ptr = query_csr(emin - dhat, emax + dhat, emin, emax, *bv)
        if _HAS_INCIDENT:                                   # numba pair filter (the Python loop is the bottleneck)
            oi, oj = ee_pairs_nb(cand.astype(np.int64), ptr.astype(np.int64), edges,
                                 emin, emax, dhat, bool(exclude_shared))
            return list(zip(oi.tolist(), oj.tolist()))
        for i in range(len(edges)):                         # numpy/python oracle (numba absent)
            for k in range(ptr[i], ptr[i + 1]):
                j = int(cand[k])
                if j > i:
                    _consider(i, j)
        return sorted(pairs)
    if cell is None:                                       # uniform-grid fallback (no numba)
        cell = float(max((emax - emin).max(), dhat))
    cell = max(cell, 1e-30)
    grid = _grid_bin(emin - dhat, emax + dhat, cell)
    for c in grid.values():
        cs = sorted(set(c))
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                _consider(cs[a], cs[b])
    return sorted(pairs)


def _ee_exclusion_mask(excluded, n_edges):
    """Normalize an explicit edge-index list or boolean mask (never infer it)."""
    mask = np.zeros(n_edges, dtype=bool)
    if excluded is None:
        return mask
    value = np.asarray(excluded)
    if value.ndim != 1:
        raise ValueError("ee_excluded_edges must be a 1D mask or edge-index list")
    if value.dtype.kind == "b":
        if value.shape != mask.shape:
            raise ValueError("ee_excluded_edges mask must have one entry per edge")
        return value.copy()
    if value.size:
        if value.dtype.kind not in "iu" or np.any(value < 0) or np.any(value >= n_edges):
            raise ValueError("ee_excluded_edges contains invalid edge indices")
        mask[value] = True
    return mask


def fixed_surface_ee_excluded_edges(nodes_ref, faces, edges, fixed_nodes, *, coplanar_tol=1.0e-10):
    """Boolean mask of interior coplanar edges of an explicitly FIXED surface.

    Indices refer to the supplied full edge array.  Both incident triangles
    must consist entirely of ``fixed_nodes``; boundary, nonmanifold and
    degenerate-face edges are retained.  Coplanarity compares the sine of the
    angle between reference unit normals, independent of face orientation.
    Shared edge nodes then guarantee a common plane.  The tolerance is fixed
    and dimensionless.  Compute once from reference geometry and pass as
    ``ee_excluded_edges``; do not use this on a deforming surface or recompute
    it during Newton iterations.  Faces and all edges remain available to CCD.
    """
    if not np.isfinite(coplanar_tol) or not 0.0 <= coplanar_tol < 1.0:
        raise ValueError("coplanar_tol must be finite and in [0, 1)")
    pos = np.asarray(nodes_ref, dtype=float)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    fixed = np.zeros(len(pos), dtype=bool)
    fixed[np.asarray(fixed_nodes, dtype=int)] = True
    # Only faces with two fixed nodes can touch a candidate fixed edge.
    # Include faces with a nonfixed third node to preserve their incidence.
    # A large mesh then builds adjacency for its fixed surface only.
    faces = faces[np.count_nonzero(fixed[faces], axis=1) >= 2]
    face_fixed = fixed[faces].all(axis=1)
    normals = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]],
                       pos[faces[:, 2]] - pos[faces[:, 0]])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0.0
    normals[valid] /= lengths[valid, None]
    incidence = {}
    for fi, tri in enumerate(faces):
        for i, j in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[i]), int(tri[j]))))
            incidence.setdefault(key, []).append(fi)
    mask = np.zeros(len(edges), dtype=bool)
    for ei in np.flatnonzero(fixed[edges].all(axis=1)):
        adj = incidence.get(tuple(sorted(map(int, edges[ei]))), ())
        if len(adj) == 2:
            a, b = adj
            if face_fixed[a] and face_fixed[b] and valid[a] and valid[b]:
                mask[ei] = np.linalg.norm(np.cross(normals[a], normals[b])) <= coplanar_tol
    return mask


# ---------------------------------------------------------------------------- 3D operator
from coupfe.operators.base import Residual, Tangent      # noqa: E402

try:                                                     # numba production kernels (numpy = oracle)
    from coupfe.operators.contact3d_numba import (tri_barrier_eval_nb, closest_faces_nb,
                                                  gaps_against_faces_nb,
                                                  edge_edge_barrier_eval_nb, min_toi_vf_nb, min_toi_ee_nb)
    _HAS_NUMBA = True
except Exception:                                        # numba absent → numpy per-pair fallback
    _HAS_NUMBA = False


def edge_neighbour_csr(edges):
    """CSR ``(ptr, idx)`` of the edges sharing a node with each edge, the edge itself included (sorted per row)."""
    E = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    ne = E.shape[0]
    if ne == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int64)
    nodes = E.ravel()
    eid = np.repeat(np.arange(ne, dtype=np.int64), 2)
    order = np.argsort(nodes, kind="stable")
    ns, es = nodes[order], eid[order]
    nn = int(nodes.max()) + 1
    nptr = np.zeros(nn + 1, dtype=np.int64)
    np.cumsum(np.bincount(ns, minlength=nn), out=nptr[1:])
    deg = nptr[nodes + 1] - nptr[nodes]                  # incident edges of each (edge, end node)
    rows = np.repeat(eid, deg)
    offs = np.arange(int(deg.sum()), dtype=np.int64) - np.repeat(np.cumsum(deg) - deg, deg)
    nbr = es[np.repeat(nptr[nodes], deg) + offs]
    key = np.unique(rows * ne + nbr)
    ptr = np.zeros(ne + 1, dtype=np.int64)
    np.cumsum(np.bincount(key // ne, minlength=ne), out=ptr[1:])
    return ptr, key % ne


def ee_carry_lookup(state, i, j, nbrs):
    """The committed friction state an edge pair (i, j), i < j, carries: its own if (i, j) was in
    contact at the last commit; else that of a committed pair (i2, j2) with i2 the same as or sharing a node with
    i, and j2 with j (``nbrs[e]``: the edges sharing a node with e, e included): the most edges in common first,
    then the smaller key (min(i2, j2), max(i2, j2)), then the same order.  Two new pairs next to the same
    committed pair both start from its state.  The force of each stays below its own Coulomb limit ``mu lam_n``,
    but in a stuck contact the sum can exceed the committed force until the contact has moved by about the
    elastic slip.  The state is the slip (or force) of
    the first edge of the committed key relative to the second, so its sign flips when i2 > j2.  None: the pair
    starts fresh."""
    v = state.get((i, j))
    if v is not None:
        return v
    best = None
    for i2 in nbrs[i]:
        for j2 in nbrs[j]:
            i2, j2 = int(i2), int(j2)
            if i2 == j2:
                continue
            key = (i2, j2) if i2 < j2 else (j2, i2)
            if key not in state:
                continue
            cand = (-(int(i2 == i) + int(j2 == j)), key, 0 if i2 < j2 else 1)
            if best is None or cand < best:
                best = cand
    if best is None:
        return None
    return (1.0 if best[2] == 0 else -1.0) * state[best[1]]


def _copy_friction_state(st, law, x_shape, n_vertices, n_faces, n_edges):
    """Validate and copy a host checkpoint before either operator changes its committed state."""
    if st["law"] != law:
        raise ValueError(f"friction state uses law {st['law']!r}, expected {law!r}")
    keys = np.array(st["ee_keys"], dtype=np.int64)
    if keys.ndim != 1:
        raise ValueError("friction state 'ee_keys' must be a one-dimensional array")
    fields = (("x0", x_shape, float), ("vf", (n_vertices, 3), float),
              ("face_commit", (n_vertices,), np.int64), ("ee_vals", (len(keys), 6), float))
    arrays = []
    for name, shape, dtype in fields:
        array = np.array(st[name], dtype=dtype)
        if not np.all(np.isfinite(np.asarray(st[name], dtype=float))):
            raise ValueError(f"friction state '{name}' contains a number that is not finite")
        if array.shape != shape:
            raise ValueError(f"friction state '{name}' has shape {array.shape}, expected {shape}")
        arrays.append(array)
    x0, vf, face, vals = arrays
    if np.any((face < -1) | (face >= n_faces)):
        raise ValueError("friction state 'face_commit' contains an invalid face index")
    if keys.size:
        if keys[0] < 0 or keys[-1] >= n_edges**2 or np.any(keys[1:] <= keys[:-1]):
            raise ValueError("friction state 'ee_keys' must contain valid, sorted, unique edge-pair keys")
        i, j = np.divmod(keys, n_edges)
        if np.any(i >= j):
            raise ValueError("friction state 'ee_keys' must encode pairs with the smaller edge first")
    return x0, vf, face, keys, vals


class DeformableBarrierContact3D:
    """Penetration-free deformable–deformable contact in 3D (Stage 5) — the analog of
    :class:`~coupfe.operators.contact.DeformableBarrierContact2D`. Composes the two ported 3D
    primitives over the broad phase: **vertex-face** (closest face per surface vertex) +
    **edge-edge** (all active non-adjacent edge pairs), each a cubic barrier (PSD tangent), and a
    **CCD** ``max_step`` via ACCD (the min time-of-impact over all candidate pairs).  The barrier stiffness is
    ``κ``: the inertial stiffening ``s = κ + M/gap²`` was removed (not dimensionally consistent);
    passing ``mass`` raises (:data:`MASS_REMOVED_MSG`).

    ``ee_excluded_edges`` is an optional boolean mask or edge-index list that
    removes pairs involving those edges from normal force and friction only.
    All faces and the full edge set remain in CCD.  No automatic filtering is
    applied to deforming bodies; see :func:`fixed_surface_ee_excluded_edges`.

    **Friction (``mu > 0``; the classical Coulomb law):**
    each active vertex-face / edge-edge pair adds the force ``c_b q`` on its node b, ``q = μ λ_n u*/max(ε', |u*|)``
    (``λ_n`` = the barrier normal force), on the trial elastic slip ``u* = P(r − Q(r0 − u_prev))`` of the
    friction section above (objective: ``Q`` is the rotation of the face, or of the edge pair, over the step),
    committed at the end of the step as ``u*`` or ``ε' u*/|u*|`` (radial return; ``ε'`` = the elastic slip at the
    onset of sliding).  Two laws (``friction_law``, as in the 2D operator):

    * ``"coulomb_kt"`` (the default): the force is carried with the fixed
      stick stiffness ``friction_kt`` (required with ``mu > 0``; e.g. ``μ λ_ref/ε`` for a reference normal force
      ``λ_ref``), ``ε' = μ λ_n/k_t``, stick force ``k_t u*``, returned to ``|q| ≤ μ λ_n``.  Conservative in stick
      (a closed stick cycle does no net work, also when the normal force changes); exact Coulomb ratio when
      sliding.  ``friction_eps`` is not used.
    * ``"coulomb"`` (pressure-scaled, by explicit name): ``ε' = friction_eps``, stick stiffness ``μ λ_n/ε``,
      carried elastic slip.  The stick force follows the normal force, so a closed stick cycle in which the
      normal force changes by ``ΔN`` does net work, at most ``μ ΔN ε/2`` per cycle.

    State: per surface vertex for vertex-face pairs, with the face it was committed on; per edge pair for
    edge-edge pairs (the force for "coulomb_kt", the elastic slip for "coulomb").  A pair carries the committed
    state only on the same feature or an adjacent one (a face sharing a node with the committed face; an edge pair
    whose edges are the same as or share a node with the committed pair's). A fresh pair starts with zero carried
    state and a first-order estimate of the slip after entry (:func:`entry_weight`). Pairs already in the band in
    the reference configuration are in contact from the start. Both laws run on the numba kernels (the numpy kernels are the oracle and the
    fallback).  Gauss-Newton tangent ``w (c cᵀ) ⊗ (λ P − β ûûᵀ)`` (``w`` the entry weight, 1 for a carried pair)
    or, with ``exact_friction_tangent``, the complex-step tangent of the full residual (both pair kinds, both
    laws).  The per-step law, the C1 mollifier and ``friction_persistent`` were removed (their options raise).
    ``mu=0`` is byte-identical/stateless (frictionless).

    **Multiplicity.** The vertex-face term picks ONE face per vertex, but the EDGE-EDGE term
    evaluates ALL eligible pairs, so several edge pairs can act at a shared endpoint and add up
    there. ppf classifies its deformable pairs and counts them instead. Edge-edge candidates use
    ``i<j`` and exclude shared vertices. See ``skills/contact.md``. Faces/edges are the contact
    surface; the broad phase is the grid.

    **Vertex-face pairing.** With ``mu > 0``, the default ``pairing="freeze"`` assigns in-band
    faces from the last committed geometry (initially the reference geometry). When the
    foot leaves the triangle, a closer face with an unclamped foot can take over. An out-of-band
    frozen face also gives way to an active face. New contacts freeze on their first in-band
    evaluation during a Newton attempt. This keeps a stable pairing at a concave
    crease where both faces can have interior feet. Explicit frictionless freezing holds its
    assigned face through commit. Set ``pairing="closest"`` (the frictionless default) to choose
    the closest face at each evaluation. Edge-edge interactions evaluate all eligible pairs.
    """

    def __init__(self, nodes_ref, vertices, faces, edges, *, dof_per_node=3, comps=None,
                 dhat=0.05, kappa=1.0e2, mass=None, mu=0.0, friction_eps=1.0e-4,
                 owns_edge_pair=None, self_contact=False, friction_kt=None, friction_persistent=None,
                 exact_tangent=False, freeze_pairing=None, pairing=None,
                 exact_friction_tangent=False,
                 friction_c1=False, ee_excluded_edges=None, friction_law=None):
        # With friction, use the step-start face while it covers the contact.
        # An explicit pairing takes precedence over the legacy Boolean alias.
        if pairing is None:
            if freeze_pairing is None:
                freeze_pairing = float(mu) > 0.0
            pairing = "freeze" if freeze_pairing else "closest"
        if pairing not in ("closest", "freeze"):
            raise ValueError(f"unknown pairing policy {pairing!r}")
        self.pairing = pairing
        self.freeze_pairing = pairing != "closest"   # legacy readers/dispatch
        # exact_tangent: use the CONSISTENT normal tangent (freeze only the closest-FEATURE decision;
        # differentiate through w(X), n(X) by complex step) instead of the Gauss-Newton rank-1
        # approximation. It is INDEFINITE on clamped edge/corner branches; that is correct for a
        # residual-norm line search, which needs consistency, not definiteness.
        self.exact_tangent = bool(exact_tangent)
        # exact_friction_tangent: the FULL consistent tangent (normal + Coulomb friction complex-stepped
        # together on the frozen branch and the frozen stick/slip regime) replaces K for friction pairs.
        # UNSYMMETRIC by nature. Vertex-face AND edge-edge pairs, both friction laws.
        self.exact_friction_tangent = bool(exact_friction_tangent)
        if friction_c1:
            raise ValueError(C1_REMOVED_MSG)
        if mass is not None:                                 # removed: not dimensionally consistent
            raise ValueError(MASS_REMOVED_MSG)
        if friction_persistent is not None:
            raise ValueError(FRICTION_PERSISTENT_REMOVED_MSG)
        self.X = np.asarray(nodes_ref, dtype=float)
        self.vertices = np.asarray(vertices, dtype=int)
        self.faces = np.asarray(faces, dtype=int).reshape(-1, 3)
        self.edges = np.asarray(edges, dtype=int).reshape(-1, 2)
        for name, ids in (("vertices", self.vertices), ("faces", self.faces), ("edges", self.edges)):
            if ids.size and (ids.min() < 0 or ids.max() >= len(self.X)):
                raise ValueError(f"{name} contains a node index outside the {len(self.X)} nodes of nodes_ref")
        pairs = np.sort(self.edges, axis=1)
        if len(np.unique(pairs, axis=0)) != len(pairs):
            raise ValueError("edges lists an edge more than once (an edge shared by two faces belongs in the list "
                             "once): its contact force would be counted twice")
        # Force/friction exclusions only; keep the full edge array for CCD.
        self.ee_excluded_edges = _ee_exclusion_mask(ee_excluded_edges, len(self.edges))
        # self_contact: one body's surface against ITSELF — exclude incident vertex-face pairs (the
        # vertex's own faces, gap≡0) and shared-vertex edge-edge pairs. Friction rides unchanged.
        self.self_contact = bool(self_contact)
        self.dpn = int(dof_per_node)
        self.comps = (np.arange(3) if comps is None else np.asarray(comps, dtype=int))
        self.dhat = float(dhat)
        self.kappa = float(kappa)
        self.mu = float(mu)
        self.friction_eps = float(friction_eps)
        _check_barrier_inputs(self.dhat, self.kappa, self.mu)
        # FRICTION LAW (friction_law_choice): "coulomb_kt" (the default; the force carried with the fixed stick
        # stiffness friction_kt, required with mu > 0) or "coulomb" by explicit name (the elastic slip carried and
        # returned to |u| <= friction_eps; pressure-scaled stick stiffness).  The removed laws' names raise.
        self.friction_law, self.friction_kt = friction_law_choice(self.mu, friction_law, friction_kt,
                                                                  self.friction_eps)
        # committed friction state: the elastic slip ("coulomb") or the force ("coulomb_kt") of each surface
        # vertex's vertex-face pair with the face it was committed on (-1 = not in contact), and of each edge
        # pair (i, j), i < j, in contact at the last commit with its contact normal (dict key -> (6,) =
        # [state, normal]; the normal starts the tilt of the edge-pair rotation in the next step)
        self._ft = np.zeros((len(self.vertices), 3))
        self._vpos = {int(v): i for i, v in enumerate(self.vertices)}   # vertex id → index into the VF state
        self._uel_v = np.zeros((len(self.vertices), 3))
        self._face_commit = np.full(len(self.vertices), -1, dtype=np.int64)
        self._uel_ee = {}
        self._ft_ee = {}
        ptr, nbr = edge_neighbour_csr(self.edges)
        self._edge_nbrs = [nbr[ptr[e]:ptr[e + 1]] for e in range(len(self.edges))]
        self._node_faces = node_face_table(self.faces, len(self.X))     # for the nodal rotations
        self._involved = np.unique(np.concatenate([self.vertices.ravel(), self.faces.ravel(), self.edges.ravel()]))
        self._ref_pending = self.mu > 0.0                    # record the reference contacts at first use
        # Distributed edge-edge ownership: an optional predicate `node_id -> bool` on the FIRST node
        # of the first edge of each pair, so a pair is processed by exactly one rank (vertex-face is
        # partitioned by passing owned `vertices`; edge-edge needs this since it has no "secondary").
        # Default None = process every pair (serial / single-rank). Applied in _contributions AND
        # max_step so the CCD bound's per-rank min reduces to the correct global min.
        self._owns_edge_pair = owns_edge_pair
        # Step-start positions for friction and frozen-pairing checkpoints.
        self._x0 = self.X.copy()
        self._frozen_pairs = self._frozen_at(self.X)
        self._solve_frozen = None

    def _positions_all(self, U):
        U = np.asarray(U, dtype=float)
        return self.X + U.reshape(len(self.X), self.dpn)[:, self.comps]

    def _gd(self, nodes):
        return (np.asarray(nodes, dtype=int)[:, None] * self.dpn + self.comps).ravel()

    def _closest_face(self, pos, v, fis):
        best = None
        for fi in fis:
            f = self.faces[fi]
            w = point_triangle_coeff_unclassified(pos[v], pos[f[0]], pos[f[1]], pos[f[2]])
            gap = float(np.linalg.norm(pos[v] - (w[0]*pos[f[0]] + w[1]*pos[f[1]] + w[2]*pos[f[2]])))
            if best is None or gap < best[0]:
                best = (gap, fi)
        return best                                       # (gap, face_idx) or None

    # Freeze-on-entry tie rule: on aligned meshes the entering argmin sits on
    # an EXACT tie (up to 6 faces equidistant to ~1e-12), so rounding in the
    # numba or numpy operation order would decide WHICH face freezes, and two
    # equally valid frozen trajectories would drift apart.
    # Deterministic rule: among faces within this RELATIVE band of the min
    # gap, the LOWEST face index freezes — backend-independent wherever gap
    # differences exceed ulp scale (exact ties always; the ambiguity moves
    # from gap-difference ~0 to ~rtol, which generic scenes never populate).
    _ENTRY_TIE_RTOL = 1e-9

    def _entry_face(self, pos, v, fis):
        """Closest face for FREEZE-ON-ENTRY under the deterministic tie rule.
        Returns ``(min_gap, face_idx)`` or ``None``."""
        gaps = []
        for fi in fis:
            f = self.faces[fi]
            w = point_triangle_coeff_unclassified(
                pos[v], pos[f[0]], pos[f[1]], pos[f[2]])
            cl = w[0] * pos[f[0]] + w[1] * pos[f[1]] + w[2] * pos[f[2]]
            gaps.append((float(np.linalg.norm(pos[v] - cl)), int(fi)))
        if not gaps:
            return None
        gmin = min(g for g, _ in gaps)
        band = gmin * (1.0 + self._ENTRY_TIE_RTOL)
        return gmin, min(fi for g, fi in gaps if g <= band)

    def _paired_face(self, pos, v, fis, frozen, admit):
        """Gap and effective face for freeze pairing on the NumPy path."""
        fidx = frozen.get(v)
        if fidx is None:
            if not admit:
                return self._closest_face(pos, v, fis)
            best = self._entry_face(pos, v, fis)
            if best is None or best[0] >= self.dhat:
                return None
            fidx = frozen[v] = best[1]

        corners = pos[self.faces[fidx]]
        w, kind, _, _ = _pt_closest_feature(pos[v], *corners)
        delta = pos[v] - (w[0] * corners[0] + w[1] * corners[1] + w[2] * corners[2])
        gap = float(np.sqrt(delta @ delta))
        if self.mu > 0.0 and (gap >= self.dhat or kind != _VF_INTERIOR):
            best = self._closest_face(pos, v, fis)
            if best is not None and best[0] < self.dhat:
                if gap >= self.dhat:
                    return best
                if (best[0] * (1.0 + self._ENTRY_TIE_RTOL) < gap
                        and vf_branch(pos[v], *pos[self.faces[best[1]]])[0] == _VF_INTERIOR):
                    return best
        return gap, fidx

    def _frozen_at(self, pos):
        """Freeze the nearest in-band faces at the accepted geometry."""
        if self.pairing != "freeze":
            return None
        cand = vertex_face_candidates(pos, self.vertices, self.faces, self.dhat,
                                      self_contact=self.self_contact)
        frozen = {}
        for v, fis in cand.items():
            best = self._entry_face(pos, v, fis)
            if best is not None and best[0] < self.dhat:
                frozen[v] = best[1]
        return frozen

    def _vf_state(self):
        """The committed vertex-face state: the force ("coulomb_kt") or the elastic slip ("coulomb")."""
        return self._ft if self.friction_law == "coulomb_kt" else self._uel_v

    def _ee_state(self):
        return self._ft_ee if self.friction_law == "coulomb_kt" else self._uel_ee

    def _carry_vf(self, vidx, faces_cur):
        """Carried friction state of vertex-face pairs: ``(carried (n,3), fresh (n,) bool)`` for the
        surface vertices ``vidx`` (indices into ``self.vertices``) paired with faces ``faces_cur``.  A vertex keeps
        the state it committed on the same face or on a face sharing a node with it; out of contact at the last
        commit, or on an unrelated face, it starts fresh."""
        vidx = np.asarray(vidx, dtype=np.int64)
        faces_cur = np.asarray(faces_cur, dtype=np.int64)
        fc = self._face_commit[vidx]
        known = fc >= 0
        share = (self.faces[faces_cur][:, :, None] == self.faces[np.where(known, fc, 0)][:, None, :]).any(axis=(1, 2))
        ok = known & share
        return np.where(ok[:, None], self._vf_state()[vidx], 0.0), ~ok

    def _carry_ee(self, pairs):
        """Carried friction state of edge pairs ``pairs`` [(i, j), i < j]: ``(carried (n,6), fresh
        (n,) bool)``, the committed [state, contact normal], see :func:`ee_carry_lookup`."""
        state = self._ee_state()
        carried = np.zeros((len(pairs), 6))
        fresh = np.zeros(len(pairs), dtype=bool)
        for m, (i, j) in enumerate(pairs):
            v = ee_carry_lookup(state, int(i), int(j), self._edge_nbrs)
            if v is None:
                fresh[m] = True
            else:
                carried[m] = v
        return carried, fresh

    def _record_reference_contacts(self):
        """Pairs already in the band in the reference configuration are in contact from the start (zero state,
        not fresh): bodies that start touching have friction from the first step (as the 2D
        operator).  The pairing of the reference evaluation is not kept."""
        self._ref_pending = False
        _out, st = self._contributions(np.zeros(len(self.X) * self.dpn),
                                       want_state=True, use_frozen=False)
        self._face_commit = st["face"]
        if self.friction_law == "coulomb_kt":
            self._ft_ee = dict(st["ee"])                  # zero state (no motion yet), with the contact normals
        else:
            self._uel_ee = dict(st["ee"])

    def _law_kw(self, carried, want_state):
        """Kernel keywords of the friction law with the carried state ``carried`` (n,3): the force and
        ``friction_kt`` ("coulomb_kt"), or the elastic slip ("coulomb"); the same names on the numpy and numba
        kernels."""
        if self.friction_law == "coulomb_kt":
            return dict(friction_kt=self.friction_kt, ft_prev=carried, return_ft=want_state)
        return dict(uel_prev=carried, return_uel=want_state)

    def _contributions(self, U, want_state=False, *, use_frozen=True):
        """Yield (global dofs (12,), R (12,), K (12,12)) for every active vertex-face + edge-edge pair.
        Vertex-face and edge-edge run on the **numba** kernels (broad phase → batched closest face + barrier),
        both friction laws; the numpy per-pair kernels are the fallback (and the reference the numba kernels are tested
        against).  ``want_state`` (commit only) additionally returns the committed friction state at ``U``:
        ``{"vf": (n_vert,3), "face": (n_vert,) committed face or -1, "ee": {(i, j): (6,) = [state, contact
        normal]}}`` (the state is the force for "coulomb_kt", the elastic slip for "coulomb"; zero/absent out of
        contact).  The vertex-face pairs get the surface rotation interpolated from the nodal rotations of the
        faces (:func:`surface_nodal_rotations`)."""
        if self._ref_pending:
            self._record_reference_contacts()
        pos = self._positions_all(U)
        fr = self.mu > 0.0
        out = []
        nv = len(self.vertices)
        new_vf = np.zeros((nv, 3)) if want_state else None
        new_face = np.full(nv, -1, dtype=np.int64) if want_state else None
        Qnodes = (surface_nodal_rotations(pos, self._x0, self.faces, node_faces=self._node_faces)
                  if (fr and len(self.faces)) else None)
        new_ee = {} if want_state else None
        cand = vertex_face_candidates(pos, self.vertices, self.faces, self.dhat,
                                      self_contact=self.self_contact)
        frozen = None
        use_frozen = use_frozen and self.pairing == "freeze"
        admit = use_frozen and self._solve_frozen is not None
        if use_frozen:
            frozen = self._solve_frozen if admit else self._frozen_pairs
        # The numba narrow phase covers both pairings, the exact tangents and
        # both friction laws. A behavioral flag must never be SILENTLY dropped
        # by this dispatcher.
        if (cand and _HAS_NUMBA
                and self.pairing in ("closest", "freeze")):
            verts = np.fromiter(cand.keys(), dtype=np.int64, count=len(cand))
            cand_ptr = np.zeros(len(verts) + 1, dtype=np.int64)
            flats = []
            for idx in range(len(verts)):
                fl = cand[int(verts[idx])]
                cand_ptr[idx + 1] = cand_ptr[idx] + len(fl)
                flats.append(fl)
            cand_flat = np.concatenate(flats).astype(np.int64)
            best_f, best_g = closest_faces_nb(pos, verts, self.faces, cand_flat, cand_ptr, self.dhat)
            if frozen or admit:
                assigned = np.fromiter((frozen.get(v, -1) for v in verts),
                                       dtype=np.int64, count=len(verts))
                if admit:
                    for vi in np.flatnonzero((assigned < 0) & (best_g < self.dhat)):
                        # Use the same lowest-index tie rule as the NumPy entry search.
                        fis = cand_flat[cand_ptr[vi]:cand_ptr[vi + 1]]
                        gaps = gaps_against_faces_nb(
                            pos, np.full(len(fis), verts[vi], dtype=np.int64), fis, self.faces)
                        band = best_g[vi] * (1.0 + self._ENTRY_TIE_RTOL)
                        assigned[vi] = frozen[int(verts[vi])] = int(fis[gaps <= band].min())
                frozen_gap = gaps_against_faces_nb(pos, verts, assigned, self.faces)
                keep = assigned >= 0
                if fr:
                    handoff = _vf_frozen_handoff(pos, verts, self.faces, assigned, frozen_gap,
                                                 best_f, best_g, self.dhat, self._ENTRY_TIE_RTOL)
                    keep &= ~handoff
                best_f[keep] = assigned[keep]
                best_g[keep] = frozen_gap[keep]
            act = best_g < self.dhat
            if np.any(act):
                av = verts[act]
                fa = best_f[act]
                f0 = self.faces[fa, 0]; f1 = self.faces[fa, 1]; f2 = self.faces[fa, 2]
                nomass = np.zeros(len(av))                  # the kernel's removed mass slot (has_mass=False)
                vidx = np.fromiter((self._vpos[int(v)] for v in av), dtype=np.int64, count=len(av))
                if fr:
                    X0 = np.stack([self._x0[av], self._x0[f0], self._x0[f1], self._x0[f2]], axis=1)
                    carried, fresh = self._carry_vf(vidx, fa)
                    R, K, active, ucom = tri_barrier_eval_nb(
                        pos[av], pos[f0], pos[f1], pos[f2], self.dhat, self.kappa, nomass, self.mu,
                        self.friction_eps, X0, False, True, self.exact_tangent, self.exact_friction_tangent,
                        fresh=fresh, Qn=Qnodes[self.faces[fa]], **self._law_kw(carried, True))
                else:
                    R, K, active = tri_barrier_eval_nb(
                        pos[av], pos[f0], pos[f1], pos[f2], self.dhat, self.kappa, nomass, 0.0,
                        self.friction_eps, np.zeros((len(av), 4, 3)), False, False, self.exact_tangent,
                        self.exact_friction_tangent)
                for m in range(len(av)):
                    if active[m]:
                        out.append((self._gd([int(av[m]), int(f0[m]), int(f1[m]), int(f2[m])]), R[m], K[m]))
                        if want_state and fr:
                            new_vf[vidx[m]] = ucom[m]
                            new_face[vidx[m]] = fa[m]
        elif cand:                                            # numpy path (no numba)
            for v, fis in cand.items():
                bf = (self._paired_face(pos, int(v), fis, frozen, admit) if frozen is not None
                      else self._closest_face(pos, v, fis))
                if bf is None or bf[0] >= self.dhat:
                    continue
                fidx = int(bf[1])
                f = self.faces[fidx]
                vi = self._vpos[int(v)]
                kw = {}
                if fr:
                    carried, fresh = self._carry_vf([vi], [fidx])
                    kw = dict(X0=self._x0[[v, f[0], f[1], f[2]]][None], fresh=fresh, Qn=Qnodes[f][None],
                              **self._law_kw(carried, want_state))
                res = tri_barrier_eval(pos[v][None], pos[f[0]][None], pos[f[1]][None], pos[f[2]][None],
                                       dhat=self.dhat, kappa=self.kappa, mu=self.mu,
                                       eps=self.friction_eps, exact_tangent=self.exact_tangent,
                                       exact_friction_tangent=self.exact_friction_tangent, **kw)
                R, K, a = res[0], res[1], res[2]
                if a[0]:
                    out.append((self._gd([v, f[0], f[1], f[2]]), R[0], K[0]))
                    if want_state and fr:
                        new_vf[vi] = res[3][0]
                        new_face[vi] = fidx
        ee = [(int(i), int(j)) for i, j in edge_edge_candidates(pos, self.edges, self.dhat)
              if not (self.ee_excluded_edges[i] or self.ee_excluded_edges[j])
              and (self._owns_edge_pair is None or self._owns_edge_pair(int(self.edges[i][0])))]
        if ee and _HAS_NUMBA:                              # batched numba edge-edge barrier + friction
            ei = self.edges[[i for i, _ in ee]]; ej = self.edges[[j for _, j in ee]]
            P0 = pos[ei[:, 0]]; P1 = pos[ei[:, 1]]; Q0 = pos[ej[:, 0]]; Q1 = pos[ej[:, 1]]
            nomass = np.zeros(len(ee))                     # the kernel's removed mass slot (has_mass=False)
            if fr:
                X0 = np.stack([self._x0[ei[:, 0]], self._x0[ei[:, 1]],
                               self._x0[ej[:, 0]], self._x0[ej[:, 1]]], axis=1)
                carried, fresh = self._carry_ee(ee)
                R, K, act, ucom, ncur = edge_edge_barrier_eval_nb(
                    P0, P1, Q0, Q1, self.dhat, self.kappa, nomass, self.mu, self.friction_eps, X0, False, True,
                    self.exact_tangent, exact_friction_tangent=self.exact_friction_tangent,
                    n0_prev=carried[:, 3:6], fresh=fresh, return_normal=True,
                    **self._law_kw(carried[:, 0:3], True))
            else:
                R, K, act = edge_edge_barrier_eval_nb(
                    P0, P1, Q0, Q1, self.dhat, self.kappa, nomass, 0.0, self.friction_eps,
                    np.zeros((len(ee), 4, 3)), False, False, self.exact_tangent)
            for m in range(len(ee)):
                if act[m]:
                    out.append((self._gd([int(ei[m, 0]), int(ei[m, 1]), int(ej[m, 0]), int(ej[m, 1])]),
                                R[m], K[m]))
                    if want_state and fr:
                        new_ee[ee[m]] = np.concatenate([ucom[m], ncur[m]])
        elif ee:                                           # numpy fallback (per pair; no numba)
            for i, j in ee:
                ei, ej = self.edges[i], self.edges[j]
                kw = {}
                if fr:
                    carried, fresh = self._carry_ee([(i, j)])
                    kw = dict(X0=self._x0[[ei[0], ei[1], ej[0], ej[1]]][None], fresh=fresh,
                              n0_prev=carried[:, 3:6], return_normal=want_state,
                              **self._law_kw(carried[:, 0:3], want_state))
                res = edge_edge_barrier_eval(pos[ei[0]][None], pos[ei[1]][None], pos[ej[0]][None],
                                             pos[ej[1]][None], dhat=self.dhat, kappa=self.kappa,
                                             mu=self.mu, eps=self.friction_eps,
                                             exact_tangent=self.exact_tangent,
                                             exact_friction_tangent=self.exact_friction_tangent, **kw)
                R, K, act = res[0], res[1], res[2]
                if act[0]:
                    out.append((self._gd([ei[0], ei[1], ej[0], ej[1]]), R[0], K[0]))
                    if want_state and fr:
                        new_ee[(i, j)] = np.concatenate([res[3][0], res[4][0]])
        if want_state:
            return out, {"vf": new_vf, "face": new_face, "ee": new_ee}
        return out

    def residual(self, U, state, t, dt) -> Residual:
        rows, vals = [], []
        for gd, R, _K in self._contributions(U):
            rows.append(gd); vals.append(R)
        if not rows:
            return Residual(np.array([], dtype=int), np.array([]))
        return Residual(np.concatenate(rows), np.concatenate(vals))

    def tangent(self, U, state, t, dt) -> Tangent:
        Ri, Ci, Vi = [], [], []
        for gd, _R, K in self._contributions(U):
            Ri.append(np.repeat(gd, 12)); Ci.append(np.tile(gd, 12)); Vi.append(K.ravel())
        if not Ri:
            return Tangent(np.array([], dtype=int), np.array([], dtype=int), np.array([]))
        return Tangent(np.concatenate(Ri), np.concatenate(Ci), np.concatenate(Vi))

    def commit(self, U, state, t, dt):
        pos = self._positions_all(U) if self.mu > 0.0 or self.pairing == "freeze" else None
        frozen = self._frozen_at(pos)
        if self.mu > 0.0:                                 # advance the friction state (before the reference)
            _out, st = self._contributions(U, want_state=True)
            if self.friction_law == "coulomb_kt":
                self._ft, self._ft_ee = st["vf"], st["ee"]     # carried force of the fixed-stiffness law
            else:
                self._uel_v, self._uel_ee = st["vf"], st["ee"]  # carried elastic slip
            self._face_commit = st["face"]                # the face of each vertex in contact (-1: none)
        if pos is not None:
            self._x0 = pos
        self._frozen_pairs = frozen
        self._solve_frozen = None
        return state

    def step_state(self):
        """Open a Newton attempt and snapshot the committed seed for retries."""
        seed = self._frozen_pairs
        if seed is None:
            return None
        snapshot = seed.copy()
        self._solve_frozen = seed.copy()
        return snapshot

    def restore_step_state(self, state):
        self._frozen_pairs = self._frozen_at(self._x0) if state is None else dict(state)
        self._solve_frozen = None

    def friction_state(self):
        """Copy the committed friction state to a dictionary of host arrays for restart.

        ``x0`` holds the last committed positions. ``vf`` holds the force or elastic slip of each
        surface vertex (according to ``law``), with its face in ``face_commit``. ``ee_keys`` holds
        sorted edge-pair keys ``i * n_edges + j`` for ``i < j``, with six columns in ``ee_vals`` for
        the force or slip followed by the contact normal. The reference contacts are recorded first
        if this is the first call on the operator. Save the simulation displacement separately.
        """
        if self._ref_pending:
            self._record_reference_contacts()
        ee = self._ee_state()
        pairs = sorted(ee)
        keys = np.array([i * len(self.edges) + j for i, j in pairs], dtype=np.int64)
        vals = np.array([ee[pair] for pair in pairs], dtype=float).reshape(-1, 6)
        return dict(law=self.friction_law, x0=self._x0.copy(), vf=self._vf_state().copy(),
                    face_commit=self._face_commit.copy(), ee_keys=keys, ee_vals=vals)

    def set_friction_state(self, st):
        """Restore a committed checkpoint on an operator with the same contact mesh and settings."""
        x0, vf, face, keys, vals = _copy_friction_state(
            st, self.friction_law, self._x0.shape, len(self.vertices), len(self.faces), len(self.edges))
        frozen = self._frozen_at(x0)
        ee = {divmod(int(key), len(self.edges)): value for key, value in zip(keys, vals)}
        if self.friction_law == "coulomb_kt":
            self._ft, self._ft_ee = vf, ee
        else:
            self._uel_v, self._uel_ee = vf, ee
        self._x0, self._face_commit = x0, face
        self._ref_pending = False
        self._frozen_pairs = frozen
        self._solve_frozen = None

    def max_step(self, U, dU):
        """CCD: min ACCD time-of-impact over all candidate vertex-face + edge-edge pairs.

        The broad-phase band is **``dhat + 2·reach``** (``reach`` = max per-node displacement over the
        step), NOT ``dhat`` — CCD must catch a face a node could *sweep* through, even if it is farther
        than ``dhat`` at the current config (each of the two primitives can close up to ``reach``). The
        barrier broad-phase uses ``dhat`` (current-config); only this swept query needs the larger band.
        (A loose grid used to mask this; the tightened AABB prune makes the band explicit.)

        A step or a position that is not finite gives 0, and so does a pair that starts touching (gap 0
        up to rounding) and moves: the bound needs a positive gap to start from."""
        pos = self._positions_all(U)
        dU = np.asarray(dU, dtype=float)
        disp = dU.reshape(len(self.X), self.dpn)[:, self.comps]
        if not (np.all(np.isfinite(disp[self._involved])) and np.all(np.isfinite(pos[self._involved]))):
            return 0.0
        pos1 = pos + disp
        reach = float(np.sqrt((disp * disp).sum(1)).max()) if len(disp) else 0.0
        band = self.dhat + 2.0 * reach
        toi = 1.0
        vf_v, vf_f = [], []                                # (vertex, face) candidate pairs
        for v, fis in vertex_face_candidates(pos, self.vertices, self.faces, band,
                                             self_contact=self.self_contact).items():
            for fi in fis:
                vf_v.append(v); vf_f.append(fi)
        ee = [(i, j) for i, j in edge_edge_candidates(pos, self.edges, band)
              if self._owns_edge_pair is None or self._owns_edge_pair(int(self.edges[i][0]))]
        if _HAS_NUMBA:                                      # batched numba ACCD over the candidate pairs
            if vf_v:
                vv = np.asarray(vf_v, dtype=np.int64); ff = self.faces[np.asarray(vf_f, dtype=np.int64)]
                toi = min(toi, float(min_toi_vf_nb(pos[vv], pos1[vv], pos[ff[:, 0]], pos1[ff[:, 0]],
                                                   pos[ff[:, 1]], pos1[ff[:, 1]], pos[ff[:, 2]], pos1[ff[:, 2]],
                                                   0.0, 1.0, 0.2, 100)))
            if ee:
                ei = self.edges[[i for i, _ in ee]]; ej = self.edges[[j for _, j in ee]]
                toi = min(toi, float(min_toi_ee_nb(pos[ei[:, 0]], pos1[ei[:, 0]], pos[ei[:, 1]], pos1[ei[:, 1]],
                                                   pos[ej[:, 0]], pos1[ej[:, 0]], pos[ej[:, 1]], pos1[ej[:, 1]],
                                                   0.0, 1.0, 0.2, 100)))
        else:                                              # numpy fallback (per pair)
            for v, fi in zip(vf_v, vf_f):
                f = self.faces[fi]
                toi = min(toi, point_triangle_toi(pos[v], pos1[v], pos[f[0]], pos[f[1]], pos[f[2]],
                                                  pos1[f[0]], pos1[f[1]], pos1[f[2]]))
            for i, j in ee:
                ei, ej = self.edges[i], self.edges[j]
                toi = min(toi, edge_edge_toi(pos[ei[0]], pos[ei[1]], pos[ej[0]], pos[ej[1]],
                                             pos1[ei[0]], pos1[ei[1]], pos1[ej[0]], pos1[ej[1]]))
        return max(toi, 0.0)
