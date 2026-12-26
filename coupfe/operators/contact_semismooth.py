"""Semismooth-Newton DUAL-MULTIPLIER Coulomb friction (Alart-Curnier), with a Schur-condensed interface.

This is the *exact-stick* friction solver: the tangential friction force at each contact node is a
**Lagrange multiplier** ``p`` and stick is the **constraint** ``v_t = 0`` (not a stiff spring), so stick
is exactly zero-slip — no ``k_t`` and hence no ``k̃_t = k_t L/E`` conditioning knob (the wall the
return-map/penalty forms hit). Unlike the *global* Coulomb demo in ``examples/exact_stick_friction``, this
resolves **per-node partial slip** (a stick zone and a slip zone coexisting), which a naive
switch-and-resolve cannot do at a bonded stress-concentration without cascading.

The normal DOFs are prescribed. Their compressive reactions set the Coulomb cap.
Unknowns ``(u, p)``:

    equilibrium :  K u = f_ext + Sᵀ p          (S u = v_t, the per-node tangential slip; p its conjugate force)
    Alart-Curnier:  C_i = p_i − proj_[−μN_i, μN_i]( p_i − r v_t,i ) = 0

The generalized (semismooth) Jacobian per node uses ``y = p − r v_t``.

    stick  (|y| ≤ μN, μN > 0):  ∂C/∂u =  r S,  ∂C/∂p = 0  →  v_t = 0, p free (the reaction)
    slip   (|y| >  μN):  ∂C/∂u = -sign(y) μ ∂N/∂u,      ∂C/∂p = 1
    zero cap:           ∂C/∂u =  0,                     ∂C/∂p = 1

The Newton step solves the saddle-point ``[[K, −Sᵀ], [A_cu, A_cp]] (du, dp) = −(R_u, C)``. A line search
requires a decrease of the residual norm. The augmentation ``r`` scales the projection residual.

``schur=True`` condenses the non-contact (interior) DOFs out of ``K`` first, leaving a small interface
system in ``(contact tangential DOFs, multipliers)`` — the Schur-complement form for scale; it returns the
same solution as the direct augmented solve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class FrictionResult:
    U: np.ndarray            # full displacement vector
    p: np.ndarray            # per-contact-node tangential friction multiplier (signed force)
    stick: np.ndarray        # bool mask, True where the node sticks (v_t = 0)
    N: np.ndarray            # per-node compressive normal reaction of U
    iters: int
    residual: float
    converged: bool


def _check_inputs(fixed_dofs, normal_dofs, contact_tan_dofs, mu, r):
    if len(normal_dofs) != len(contact_tan_dofs):
        raise ValueError("normal_dofs and contact_tan_dofs must name the same contact nodes, in the same order")
    if not np.all(np.isin(normal_dofs, fixed_dofs)):
        raise ValueError("every normal DOF must be among fixed_dofs: its reaction is the contact force (a free DOF "
                         "has none, so the friction would vanish)")
    if not 0.0 <= mu < np.inf:
        raise ValueError(f"mu must be finite and >= 0, got {mu!r}")
    if not 0.0 < r < np.inf:
        raise ValueError(f"r (the scale of the slip in the stick test) must be > 0 and finite, got {r!r}")


def _coulomb_projection(p, vt, reaction, mu, r):
    cap = mu * np.maximum(reaction, 0.0)
    y = p - r * vt
    stick = (cap > 0.0) & (np.abs(y) <= cap)
    cone = (cap > 0.0) & ~stick
    cap_slope = np.where(cone, np.sign(y) * mu, 0.0)
    return p - np.clip(y, -cap, cap), stick, cap_slope


def solve_friction_semismooth(K, f_ext, *, fixed_dofs, fixed_vals, contact_tan_dofs,
                              normal_dofs, mu, r=None, schur=False, maxit=80, tol=1e-10):
    """Solve a linear-elastic body in frictional contact via the dual-multiplier semismooth Newton.

    **One load step from the reference**: the slip is the total tangential
    displacement ``v_t = U[contact_tan_dofs]`` measured from the reference state, so stick means zero
    total slip.  That is the Coulomb answer for a single proportional load step from an unloaded,
    unslipped state, and not for a loading path: after a slide, an unload sticks where the node stands,
    which this function cannot know.  For paths use :class:`SemismoothFrictionSolver` with ``vt_ref``.

    K, f_ext           : assembled bulk stiffness (csr) and external force.
    fixed_dofs/vals    : Dirichlet DOFs and their prescribed values.
    contact_tan_dofs   : the DOFs whose displacement is the per-node tangential slip v_t (friction acts here).
    normal_dofs        : the DOFs whose compressive reaction gives the per-node normal force N.
    mu, r              : friction coefficient; AC augmentation (default ~ mean free-block stiffness).
    schur              : condense the interior DOFs to a small interface system (same answer).
    """
    if schur:
        try:
            solver = SemismoothFrictionSolver(K, fixed_dofs=fixed_dofs, contact_tan_dofs=contact_tan_dofs,
                                             normal_dofs=normal_dofs, mu=mu, r=r)
        except RuntimeError:  # a stick constraint in the augmented system can stabilize a free bulk mode
            pass
        else:
            return solver.solve(f_ext, fixed_vals, maxit=maxit, tol=tol)

    ndof = K.shape[0]
    fixed_dofs = np.asarray(fixed_dofs, dtype=int)
    ctan = np.asarray(contact_tan_dofs, dtype=int)
    ndofn = np.asarray(normal_dofs, dtype=int)
    nc = len(ctan)
    free = np.setdiff1d(np.arange(ndof), fixed_dofs)
    pos = {d: i for i, d in enumerate(free)}
    # S (nc, n_free): picks the contact tangential DOFs out of the free vector
    S = sp.csr_matrix((np.ones(nc), (np.arange(nc), [pos[d] for d in ctan])), shape=(nc, len(free)))
    Kff = K[np.ix_(free, free)].tocsc()
    Knf = K[np.ix_(ndofn, free)]
    if r is None:
        r = float(Kff.diagonal().mean())
    _check_inputs(fixed_dofs, ndofn, ctan, mu, r)

    U = np.zeros(ndof)
    U[fixed_dofs] = fixed_vals
    p = np.zeros(nc)

    def equations(displacement, multiplier):
        R = K @ displacement - f_ext
        reaction = R[ndofn]
        C, stick, cap_slope = _coulomb_projection(multiplier, displacement[ctan], reaction, mu, r)
        Ru = R[free] - S.T @ multiplier
        return np.concatenate([Ru, C]), reaction, stick, cap_slope

    it = 0
    residual, reaction, stick, cap_slope = equations(U, p)
    while True:
        res = float(np.linalg.norm(residual))
        if res <= tol or it >= maxit:
            break

        Acu = sp.diags(r * stick) @ S - sp.diags(cap_slope) @ Knf
        Acp = sp.diags((~stick).astype(float))
        J = sp.bmat([[Kff, -S.T], [Acu, Acp]], format="csc")
        try:
            delta = spla.splu(J).solve(-residual)
        except RuntimeError:  # singular active-set Jacobian
            break
        dU = np.zeros(ndof)
        dU[free] = delta[:len(free)]
        dp = delta[len(free):]
        a = 1.0
        for _ in range(25):
            Ut, pt = U + a * dU, p + a * dp
            trial = equations(Ut, pt)
            if np.linalg.norm(trial[0]) < res:
                break
            a *= 0.5
        else:
            break
        U, p = Ut, pt
        residual, reaction, stick, cap_slope = trial
        it += 1

    return FrictionResult(U, p, stick, np.maximum(reaction, 0.0), it, res, res <= tol)


class SemismoothFrictionSolver:
    """Efficient, reusable dual-multiplier friction solver for SMALL-SLIDING / SMALL-STRAIN contact.

    The bulk stiffness ``K`` is constant (small strain), so factor it ONCE and pre-build the interface
    compliance ``G = S Kff⁻¹ Sᵀ`` (``nc×nc``, ``nc`` = contact tangential dofs) + the recovery map
    ``Kff⁻¹ Sᵀ``. Then the contact is fully **condensed to the interface**: with ``u_free = ufree0 +
    (Kff⁻¹Sᵀ) p`` the equilibrium is satisfied *by construction*, the slip is ``v_t = v_t0 + G p``, and
    the semismooth Newton runs on the multipliers ``p`` ALONE — every inner iteration is solve-free
    (``O(nc²)`` dense), no bulk back-substitution. The expensive factorization is paid once in
    ``__init__`` and amortized across load steps. Same formulation as :func:`solve_friction_semismooth`
    (semismooth AC Jacobian: stick rows ``r·G``, slip rows ``I - sign(y) μ H``, with ``H`` the sensitivity
    of the normal reactions to ``p``); a damped step
    (backtracking on ``‖C‖``) adds robustness. This maps directly onto a PETSc FieldSplit/Schur solve for
    the distributed case — the factorization here is the serial stand-in for the amortized bulk solve.

    **Loading paths need ``vt_ref``**. Without it the slip is the
    total tangential displacement from the reference, as in :func:`solve_friction_semismooth`: stick means
    zero total slip, so after a slide to 0.5 an unload returns the node towards 0 instead of leaving it there.  Pass ``vt_ref`` = the committed tangential displacement of the contact DOFs (``U[ctan]``
    of the last converged step): the slip is then measured from it and a stuck node stays where it is,
    the classical incremental Coulomb law.  ``p0``
    only warm-starts the Newton iteration and does not move the reference. The normal DOFs are fixed
    (bilateral) here too. One-sided contact is the caller's active set.
    """

    def __init__(self, K, *, fixed_dofs, contact_tan_dofs, normal_dofs, mu, r=None):
        self.ndof = K.shape[0]
        self.fixed = np.asarray(fixed_dofs, dtype=int)
        self.ctan = np.asarray(contact_tan_dofs, dtype=int)
        self.ndofn = np.asarray(normal_dofs, dtype=int)
        self.mu = float(mu)
        self.free = np.setdiff1d(np.arange(self.ndof), self.fixed)
        pos = {d: i for i, d in enumerate(self.free)}
        ci = np.array([pos[d] for d in self.ctan], dtype=int)
        self.nc = len(ci)
        Kff = K[np.ix_(self.free, self.free)].tocsc()
        self.r = float(Kff.diagonal().mean()) if r is None else float(r)
        _check_inputs(self.fixed, self.ndofn, self.ctan, self.mu, self.r)
        self.lu = spla.splu(Kff)                                       # bulk factorization — ONCE
        self.Kfc = K[np.ix_(self.free, self.fixed)]
        self.S = sp.csr_matrix((np.ones(self.nc), (np.arange(self.nc), ci)),
                               shape=(self.nc, len(self.free)))
        self.Kinv_ST = self.lu.solve(self.S.T.toarray())              # nfree×nc recovery map (nc backsolves)
        self.G = self.S @ self.Kinv_ST                                # nc×nc interface compliance
        self.Knf = K[np.ix_(self.ndofn, self.free)]                   # normal-reaction blocks (for N)
        self.Knc = K[np.ix_(self.ndofn, self.fixed)]
        self.H = self.Knf @ self.Kinv_ST
        self._eye = np.eye(self.nc)

    def solve(self, f_ext, fixed_vals, *, p0=None, vt_ref=None, maxit=80, tol=1e-10, damping=True):
        """One load step. Reuses the factorization.

        ``vt_ref``: the committed tangential displacement of the contact DOFs; the slip is
        measured from it (needed along a loading path, see the class docstring). ``p0`` warm-starts the
        multipliers from the previous step; it does not move the slip reference."""
        Ufix = np.asarray(fixed_vals, dtype=float)
        f_ext = np.asarray(f_ext, dtype=float)
        ufree0 = self.lu.solve(f_ext[self.free] - self.Kfc @ Ufix)    # the only per-step bulk solve
        vt0 = self.S @ ufree0
        if vt_ref is not None:                                        # slip from the committed state
            vt0 = vt0 - np.asarray(vt_ref, dtype=float)
        nf = self.Knc @ Ufix - f_ext[self.ndofn]
        N0 = self.Knf @ ufree0 + nf
        p = np.zeros(self.nc) if p0 is None else np.array(p0, dtype=float)

        def aux(p):                                                   # dense interface matvecs only
            return _coulomb_projection(p, vt0 + self.G @ p, N0 + self.H @ p, self.mu, self.r)

        it = 0
        while it < maxit:
            C, stick, cap_slope = aux(p)
            res = float(np.linalg.norm(C))
            if res <= tol:
                break
            Jp = np.where(stick[:, None], self.r * self.G, self._eye - cap_slope[:, None] * self.H)
            try:
                dp = np.linalg.solve(Jp, -C)
            except np.linalg.LinAlgError:
                break
            if damping:
                a = 1.0
                for _ in range(25):
                    Cn, _, _ = aux(p + a * dp)
                    if np.linalg.norm(Cn) < res:
                        break
                    a *= 0.5
                else:
                    break
                p += a * dp
            else:
                p += dp
            it += 1

        U = np.zeros(self.ndof)
        U[self.fixed] = Ufix
        U[self.free] = ufree0 + self.Kinv_ST @ p
        reaction = self.Knf @ U[self.free] + nf
        vt = U[self.ctan] if vt_ref is None else U[self.ctan] - np.asarray(vt_ref, dtype=float)
        C, stick, _ = _coulomb_projection(p, vt, reaction, self.mu, self.r)
        res = float(np.linalg.norm(C))
        return FrictionResult(U, p, stick, np.maximum(reaction, 0.0), it, res, res <= tol)
