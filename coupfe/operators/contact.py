"""Rigid-obstacle contact as a CoupFE operator (Stage 1) — vectorized.

Contact is a **separate** `(residual, tangent, commit)` operator, not part of any
element — so the bulk stays reference/total-Lagrangian while contact lives in the
**current** configuration (gap/normal are spatial). A rigid analytical obstacle exposes
a signed `gap(x)` (>0 separated, <0 penetration) and an outward `normal(x)` (out of the
obstacle, into the body). Penalty contact adds the energy `Π_c = ½ k g²` for `g < 0`; its
residual is the gradient `∂Π_c/∂u = k g n` (signs unambiguous because they come from the
energy). The tangent is the **complex-step** of that gradient with the **active set frozen
from the real iterate** (the `g < 0` switch is the only non-smooth part), so the curved-
obstacle geometric term `g ∂n/∂u` is captured automatically.

**No Python node-loop:** gap/normal/force and the complex-step tangent are evaluated for
all contact nodes at once (the obstacle ops use `axis=-1`, so they take a single point or
an `(n, dim)` batch). The tangent costs `dim` vectorized complex evaluations, not one per
node. Irregular search and narrow-phase work use separate broad-phase and
compiled helpers; see `skills/contact.md`.

The barrier, closest-feature geometry and collision-bound portions include
modified NumPy adaptations of concepts and routines from Apache-2.0-licensed
``ppf-contact-solver``. Upstream provenance and licensing are recorded in the
repository ``NOTICE`` file.
"""

from __future__ import annotations


import numpy as np
import scipy.sparse as sp

from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact_search import candidate_pairs

# The per-step friction law measured the slip from the start of each step and carried no state. It had no memory of
# sticking, and its force depended on the step size, so it was removed in December 2026.
REMOVED_FRICTION_MSG = ("the per-step friction law was removed in December 2026 (no memory of sticking; its force "
                        "depended on the step size). Pass the committed state (uel_prev, or ft_prev with friction_kt; "
                        "zeros at first contact) or use the operator classes.")
# The inertial barrier stiffening s = kappa + M/d^2 (M = the node's lumped mass) was removed in December 2026:
# M/d^2 times (dhat - d)^2 is a mass, not a force, so the same contact gave different forces in different units.
MASS_REMOVED_MSG = ("mass (the barrier stiffening s = kappa + M/d^2) was removed in December 2026: it is not "
                    "dimensionally consistent; the barrier stiffness is s = kappa. Size kappa to the load.")
# The default friction law is the fixed-stiffness return map: conservative in stick, exact Coulomb ratio when
# sliding. It needs the stick stiffness k_t.
KT_REQUIRED_MSG = ("friction (mu > 0) needs friction_kt, the fixed stick stiffness (force/length) of the default law "
                   "'coulomb_kt', e.g. mu*lam_ref/eps for a reference normal force lam_ref and an elastic slip eps "
                   "at the onset of sliding; or friction_law='coulomb' for the pressure-scaled law")


def _check_barrier_inputs(dhat, kappa, mu, eta=0.9):
    """The numbers of a barrier contact, checked where the operator is built. A NaN or a wrong sign would
    otherwise switch contact, friction or the collision bound off without a message."""
    if not 0.0 < dhat < np.inf:
        raise ValueError(f"dhat (the contact band) must be > 0 and finite, got {dhat!r}")
    if not 0.0 <= kappa < np.inf:
        raise ValueError(f"kappa (the barrier stiffness) must be finite and >= 0, got {kappa!r}")
    if not 0.0 <= mu < np.inf:
        raise ValueError(f"mu (the friction coefficient) must be finite and >= 0, got {mu!r}")
    if not 0.0 < eta <= 1.0:
        raise ValueError(f"eta (the share of the way to a collision) must be in (0, 1], got {eta!r}")


def _friction_law_choice(mu, friction_law, friction_kt, friction_eps):
    """The friction law of the 2D and rigid operators: ``"coulomb_kt"`` (the default; with friction
    it needs ``friction_kt > 0``) or ``"coulomb"`` (the pressure-scaled law, by explicit name, with
    ``friction_eps > 0`` and without ``friction_kt``). Returns ``(law, k_t or None)``."""
    law = "coulomb_kt" if friction_law is None else friction_law
    if law not in ("coulomb", "coulomb_kt"):
        raise ValueError(f"friction_law {law!r}: only 'coulomb_kt' (the default) and 'coulomb' exist; "
                         + REMOVED_FRICTION_MSG)
    kt = None if friction_kt is None else float(friction_kt)
    if law == "coulomb" and kt is not None:
        raise ValueError("friction_law 'coulomb' does not use friction_kt (that is the law 'coulomb_kt')")
    if kt is not None and not 0.0 < kt < np.inf:
        raise ValueError("friction_kt (the fixed stick stiffness, force/length) must be > 0 and finite")
    if mu > 0.0:
        if law == "coulomb_kt" and kt is None:
            raise ValueError(KT_REQUIRED_MSG)
        if law == "coulomb" and not 0.0 < friction_eps < np.inf:
            raise ValueError("friction_eps (the elastic slip at the onset of sliding) must be > 0 and finite")
    return law, kt


def _check_obstacle(n, half_width, thickness, constraint_tol):
    """Settings shared by the rigid obstacles (``n`` None for a sphere)."""
    if half_width is not None and (len(n) != 2 or not half_width > 0.0):
        raise ValueError("half_width describes a strip in 2D: it needs a 2D normal and a value > 0")
    if thickness is not None and not thickness >= 0.0:
        raise ValueError(f"thickness must be >= 0, got {thickness!r}")
    if not 0.0 <= constraint_tol < 1.0:
        raise ValueError(f"constraint_tol (a share of dhat) must be in [0, 1), got {constraint_tol!r}")


class HalfSpace:
    """Rigid half-space through ``point`` with outward unit ``normal`` (body on the
    +normal side). ``gap = (x - point)·n``; flat, so the tangent is ``k n⊗n``.

    ``half_width`` (2D only) turns the infinite half-space into a finite strip centered
    at ``point`` and extending ``±half_width`` along the in-plane tangent. Nodes whose
    projection falls outside the strip return ``+inf`` gap and are ignored. This matches
    Abaqus-style analytical rigid surfaces of finite extent.

    ``kinematic=True`` marks a prescribed-motion obstacle. The barrier evaluates the gap
    with a ppf-style floor ``max(gap, constraint_tol*dhat)`` so the moving wall cannot
    generate an unbounded repulsive force as it pushes into a node.

    ``thickness > 0`` enables pass-through: nodes that have penetrated deeper than
    ``thickness`` are ignored (the obstacle is treated as a thin shell).

    The obstacle interface: ``gap(x, t)``, ``normal(x, t)`` and
    ``material_displacement(x, t0, t)``, the displacement over ``[t0, t]`` of the obstacle's
    material point at ``x``, which friction subtracts from the node's motion (zero here: the
    obstacle is fixed). The contact operators pass the time of the call.
    """

    def __init__(self, point, normal, *, half_width=None, kinematic=False,
                 thickness=None, constraint_tol=0.01):
        self.p = np.asarray(point, dtype=float)
        n = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(n)
        if n.ndim != 1 or not 0.0 < norm < np.inf:
            raise ValueError("a HalfSpace needs a finite nonzero normal vector")
        self.n = n / norm
        self.half_width = (None if half_width is None else float(half_width))
        self.kinematic = bool(kinematic)
        self.thickness = (None if thickness is None else float(thickness))
        self.constraint_tol = float(constraint_tol)
        _check_obstacle(self.n, self.half_width, self.thickness, self.constraint_tol)
        if self.half_width is not None:
            # 2D tangent perpendicular to the normal (either sign works for projection).
            self._t = np.array([-self.n[1], self.n[0]], dtype=float)

    def _in_strip(self, x, p):
        if self.half_width is None:
            return None
        proj = np.tensordot(np.asarray(x) - p, self._t, axes=([-1], [0]))
        return np.abs(proj) <= self.half_width

    def gap(self, x, t=None):
        # t is accepted so time-dependent obstacles can share the interface; ignored here.
        d = np.tensordot(np.asarray(x) - self.p, self.n, axes=([-1], [0]))
        in_strip = self._in_strip(x, self.p)
        if in_strip is not None:
            d = np.where(in_strip, d, np.inf)
        return d

    def normal(self, x, t=None):
        return np.broadcast_to(self.n, np.shape(x))

    def material_displacement(self, x, t0, t):
        """Displacement over ``[t0, t]`` of the obstacle's material point at ``x``: 0 (fixed)."""
        return np.zeros(np.shape(x))

    def _sweep_floor(self, relative, floor):
        gap = relative @ self.n
        if self.half_width is not None:
            gap = np.where(np.abs(relative @ self._t) <= self.half_width, gap, np.inf)
        return np.minimum(gap, floor)

    def _chord_toi(self, start, end, floor, slack=0.0):
        """Earliest possible floor crossing in a segment, or inf if clear.

        In local time ``s ∈ [0, 1]`` each projection can differ from its chord by at most
        ``slack * s``. Over the possible strip overlap, test the lower bound on the normal gap.
        With zero slack this is the exact crossing along the linear motion.
        """
        delta = end - start
        enter = np.zeros(len(start))
        leave = np.ones(len(start))
        if self.half_width is not None:
            side = start @ self._t
            travel = delta @ self._t
            for offset, speed in ((side, travel), (-side, -travel)):
                # The strip can cover the point only where offset + speed*s <= width + slack*s.
                rate = speed - slack
                margin = self.half_width - offset
                crossing = np.divide(margin, rate, out=np.zeros_like(margin), where=rate != 0.0)
                enter = np.where(rate < 0.0, np.maximum(enter, crossing), enter)
                leave = np.where(rate > 0.0, np.minimum(leave, crossing), leave)
                leave = np.where((rate == 0.0) & (margin < 0.0), -1.0, leave)
        overlaps = enter <= leave
        gap = start[overlaps] @ self.n
        slope = delta[overlaps] @ self.n - slack
        entry, exit = enter[overlaps], leave[overlaps]
        floor = floor[overlaps]
        hit_at_entry = gap + slope * entry < floor
        hit_after_entry = (~hit_at_entry) & (gap + slope * exit < floor)
        hit = np.where(hit_at_entry, entry, np.inf)
        hit[hit_after_entry] = (floor[hit_after_entry] - gap[hit_after_entry]) / slope[hit_after_entry]
        return float(hit.min(initial=np.inf))


class Sphere:
    """Rigid sphere of radius ``R`` about ``center``. ``inside=False``: body outside a
    solid sphere (``gap = |x-c| - R``). ``inside=True``: body inside a spherical cavity.

    ``kinematic=True`` and ``thickness`` follow the same convention as :class:`HalfSpace`.
    """

    def __init__(self, center, R, inside=False, *, kinematic=False, thickness=None,
                 constraint_tol=0.01):
        self.c = np.asarray(center, dtype=float)
        self.R = float(R)
        self.inside = bool(inside)
        self.kinematic = bool(kinematic)
        self.thickness = (None if thickness is None else float(thickness))
        self.constraint_tol = float(constraint_tol)

    def _dr(self, x):
        d = np.asarray(x) - self.c
        r = np.sqrt(np.sum(d * d, axis=-1, keepdims=True))   # complex-safe
        return d, r

    def gap(self, x, t=None):
        # t accepted for a uniform time-aware obstacle interface; ignored here.
        _, r = self._dr(x)
        r = r[..., 0]
        return (self.R - r) if self.inside else (r - self.R)

    def normal(self, x, t=None):
        d, r = self._dr(x)
        nrm = d / r
        return -nrm if self.inside else nrm

    def material_displacement(self, x, t0, t):
        """Displacement over ``[t0, t]`` of the obstacle's material point at ``x``: 0 (fixed)."""
        return np.zeros(np.shape(x))


class MovingHalfSpace(HalfSpace):
    """Half-space that translates rigidly in time.

    ``position(t)`` is the trajectory of a material point of the plane; the normal is fixed.
    Every evaluation takes the time: :class:`RigidBarrierContact` and :class:`RigidContact` pass
    the time of the call to the residual, tangent, commit and collision bound, and friction
    measures the node's slip relative to the plane's motion (``material_displacement``), so a
    plane that slides along itself drags the nodes in contact.

    There is no stored point: an evaluation without the time raises, and so does assigning ``p``
    (a wrapper that moves the plate by overwriting ``p`` must give a trajectory instead).

    ``half_width`` is forwarded to :class:`HalfSpace` to model a finite-width moving plate.

    A sweep over physical time requires ``max_acceleration`` (an upper bound on the norm of
    the trajectory's acceleration) or ``max_speed`` (a Lipschitz bound for position, also suitable
    for piecewise-linear motion). Each bound must hold over the whole swept interval. Use
    ``max_acceleration=0`` for affine motion and ``max_speed=0`` for stationary motion. A speed alone
    does not tell whether the wall comes closer or moves away. With ``max_speed`` only, the sweep
    therefore lets a node lose up to half of its gap when that half lies below the gap floor.
    Instantaneous evaluations and fixed-time Newton increments only need ``position(t)``.
    """

    def __init__(self, position, normal, *, half_width=None, kinematic=False,
                 thickness=None, constraint_tol=0.01, max_acceleration=None, max_speed=None):
        self._position_fn = position
        n = np.asarray(normal, dtype=float)
        norm = np.linalg.norm(n)
        if n.ndim != 1 or not 0.0 < norm < np.inf:
            raise ValueError("a MovingHalfSpace needs a finite nonzero normal vector")
        self.n = n / norm
        self.position(0.0)
        self.half_width = (None if half_width is None else float(half_width))
        self.kinematic = bool(kinematic)
        self.thickness = (None if thickness is None else float(thickness))
        self.constraint_tol = float(constraint_tol)
        _check_obstacle(self.n, self.half_width, self.thickness, self.constraint_tol)
        for name, value in (("max_acceleration", max_acceleration), ("max_speed", max_speed)):
            value = None if value is None else float(value)
            if value is not None and not 0.0 <= value < np.inf:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)
        if self.half_width is not None:
            self._t = np.array([-self.n[1], self.n[0]], dtype=float)

    @property
    def p(self):
        raise AttributeError("a MovingHalfSpace has no fixed point: use position(t)")

    @p.setter
    def p(self, value):
        raise AttributeError("a MovingHalfSpace has no fixed point to overwrite: give its trajectory as "
                             "position(t) (the operators evaluate it at the time of each call)")

    def position(self, t):
        if t is None:
            raise ValueError("a MovingHalfSpace needs the time (gap(x, t), normal(x, t))")
        point = np.asarray(self._position_fn(t), dtype=float)
        if point.shape != self.n.shape or not np.all(np.isfinite(point)):
            raise ValueError("MovingHalfSpace.position(t) must return a finite point matching its normal")
        return point

    def gap(self, x, t=None):
        p = self.position(t)
        d = np.tensordot(np.asarray(x) - p, self.n, axes=([-1], [0]))
        in_strip = self._in_strip(x, p)
        if in_strip is not None:
            d = np.where(in_strip, d, np.inf)
        return d

    def normal(self, x, t=None):
        self.position(t)                                  # the time is required here too
        return np.broadcast_to(self.n, np.shape(x))

    def material_displacement(self, x, t0, t):
        """Displacement over ``[t0, t]`` of the plane's material points (a rigid translation)."""
        return np.broadcast_to(self.position(t) - self.position(t0), np.shape(x)).copy()

    def _swept_fraction(self, x, dx, t, dt, gap_floor, eta):
        acceleration, speed = self.max_acceleration, self.max_speed
        if acceleration is None and speed is None:
            raise ValueError("a MovingHalfSpace sweep requires max_acceleration or max_speed")
        if not (np.isfinite(t) and np.isfinite(t - dt) and 0.0 < dt < np.inf):
            raise ValueError("a MovingHalfSpace sweep requires a finite time interval with dt > 0")

        def relative(a):
            pos = (x - self.position(t - (1.0 - a) * dt)) + a * dx
            if not np.all(np.isfinite(pos)):
                raise ValueError("a MovingHalfSpace sweep requires finite node positions")
            return pos

        start = relative(0.0)
        floor = self._sweep_floor(start, gap_floor)
        if np.any(floor <= 0.0):
            return 0.0
        if acceleration is None and speed > 0.0:          # no direction known: see the class docstring
            floor = np.minimum(floor, 0.5 * self._sweep_floor(start, np.inf))
        # For a segment of duration h, acceleration gives chord error <= A*h²*s(1-s)/2.
        # Speed gives <= 2*V*h*s(1-s) by bounding the distances to both endpoints.
        # Drop (1-s) to keep the enclosure linear in local time s.
        time_tol = 1.0 if acceleration == 0.0 or speed == 0.0 else 2.0**-22
        intervals = [(0.0, start, 1.0, relative(1.0))]
        while intervals:
            lo, x_lo, hi, x_hi = intervals.pop()
            width = hi - lo
            duration = width * dt
            slack = min(np.inf if acceleration is None else 0.5 * acceleration * duration * duration,
                        np.inf if speed is None else 2.0 * (speed * duration))
            if not np.isfinite(slack):
                return eta * lo
            hit = self._chord_toi(x_lo, x_hi, floor, slack)
            if np.isinf(hit):
                continue
            if width <= time_tol:
                return eta * (lo + hit * width)
            mid = 0.5 * (lo + hi)
            x_mid = relative(mid)
            intervals.extend(((mid, x_mid, hi, x_hi), (lo, x_lo, mid, x_mid)))
        return 1.0


def _commit_time(t_commit, t, dt):
    """Time of the committed friction state of a rigid-obstacle contact: the time of its last commit; before the
    first commit, the start ``t - dt`` of the step being solved (``t`` when no step size is given)."""
    if t_commit is not None:
        return t_commit
    if t is None or dt is None:
        return t
    return t - dt


def _obstacle_motion(obstacle, x0, t0, t):
    """The displacement over ``[t0, t]`` of the obstacle's material point at ``x0`` (zeros for a fixed obstacle),
    which friction subtracts from the node's motion."""
    f = getattr(obstacle, "material_displacement", None)
    if f is None:
        raise TypeError(f"{type(obstacle).__name__} has no material_displacement(x, t0, t): friction needs the "
                        "obstacle's motion (zeros for a fixed obstacle)")
    return np.asarray(f(x0, t0, t), dtype=float)


def _rigid_entry_weight(g0, g, edge):
    """The share of the step after a node crossed the contact edge (the gap ``edge``: 0 for the penalty contact,
    ``dhat`` for the barrier), with ``g0`` the gap at the last commit and ``g`` the current gap
    (the rule of the 2D deformable contact). A node outside the edge at the last commit (``g0 >= edge``) is
    a new contact, ``fresh``: ``w = 1 - (g0 - edge)/(g0 - g)`` (motion linear within the step); a node that was in
    contact has ``w = 1``; a node that was outside a finite strip (``g0`` infinite) counts no slip in its entry step.
    Returns ``(w, fresh)``; ``w`` is complex-safe in ``g``."""
    g0 = np.real(np.asarray(g0, dtype=float))
    finite = np.isfinite(g0)
    fresh = ~finite | (g0 >= edge)
    g0f = np.where(finite, g0, edge)
    den = g0f - g
    tau = np.where(fresh & finite, (g0f - edge) / np.where(np.real(den) > 0.0, den, 1.0), 0.0)
    tau = np.where(np.real(tau) < 0.0, 0.0, np.where(np.real(tau) > 1.0, 1.0, tau))
    return np.where(finite, 1.0 - tau, 0.0), fresh


def rigid_penalty_eval(x, obstacle, *, k, mu=0.0, k_t=None, x_prev, ft, t=None, t_prev=None):
    """The frictional rigid-penalty contact kernel — the contact analog of
    ``CompiledElement.element_rk_batch``: one call over all nodes returns everything.

    Given current positions ``x`` (n, dim), the obstacle, the penalty/friction params, and
    the committed friction state (``x_prev`` the positions and ``ft`` the tangential forces at
    the last commit, at time ``t_prev``), returns ``(R, K, ft_new, active)``:
      - ``R`` (n, dim) — per-node residual force (``k g n`` + friction), 0 where inactive;
      - ``K`` (n, dim, dim) — per-node complex-step tangent (consistent, possibly non-sym);
      - ``ft_new`` (n, dim) — the new committed tangential force (for ``commit``);
      - ``active`` (n,) bool — the frozen active set (``g < 0``).
    Active set + stick/slip set are frozen from the **real** ``x`` (the only non-smooth
    switches); within each branch the force is analytic so complex step is exact. Reused by
    both the serial ``RigidContact`` operator and the distributed solver (node-local).

    Time and relative slip: the obstacle is evaluated at ``t``,
    and the slip increment is the node's motion relative to the obstacle's material point,
    ``P[(x - x_prev) - m]`` with ``m`` = ``obstacle.material_displacement(x_prev, t_prev, t)``
    (so a node carried by a sliding floor feels no friction, and a held node on it does). A node not in contact at the last commit (``g(x_prev, t_prev) >= 0``)
    starts with no carried force and counts only the part of its entry step after it touched
    (:func:`_rigid_entry_weight`). The tangent includes the derivative of that weight.
    """
    x = np.asarray(x, dtype=float)
    n_cn, dim = x.shape
    kt = float(k if k_t is None else k_t)
    g = np.real(obstacle.gap(x, t))
    active = g < 0.0
    R = np.zeros((n_cn, dim))
    K = np.zeros((n_cn, dim, dim))
    ft_new = np.zeros((n_cn, dim))
    if not active.any():
        return R, K, ft_new, active
    xa = x[active]

    # stick/slip frozen from the real active positions
    if mu > 0.0:
        xpa = np.asarray(x_prev, dtype=float)[active]
        dob = _obstacle_motion(obstacle, xpa, t_prev, t)           # the obstacle's motion since the commit
        g0a = np.real(obstacle.gap(xpa, t_prev))                  # gap at the commit (>= 0: a new contact)
        w_r, fresh = _rigid_entry_weight(g0a, g[active], 0.0)
        fpa = np.where(fresh[:, None], 0.0, np.asarray(ft, dtype=float)[active])
        n = np.real(obstacle.normal(xa, t))
        ds = w_r[:, None] * (xa - xpa - dob)
        ds = ds - np.sum(ds * n, axis=-1)[..., None] * n
        ftp = fpa - np.sum(fpa * n, axis=-1)[..., None] * n
        ft_trial = ftp + kt * ds
        cap0 = mu * k * (-g[active])
        slip = np.sqrt(np.sum(ft_trial ** 2, axis=-1)) > cap0
    else:
        slip = np.zeros(len(xa), dtype=bool)

    def nt(xx):                                       # (na,dim) -> (f_normal, f_tangential)
        gg = obstacle.gap(xx, t)
        nn = obstacle.normal(xx, t)
        fn = k * gg[..., None] * nn
        if mu <= 0.0:
            return fn, np.zeros_like(fn)
        w = _rigid_entry_weight(g0a, gg, 0.0)[0]
        d = w[:, None] * (xx - xpa - dob)
        d = d - np.sum(d * nn, axis=-1)[..., None] * nn           # P_t (relative slip since the commit)
        ftp_ = fpa - np.sum(fpa * nn, axis=-1)[..., None] * nn    # committed ft → tangent plane
        ftr = ftp_ + kt * d
        cap = mu * k * (-gg)                          # μ|f_n|
        nrm = np.sqrt(np.sum(ftr ** 2, axis=-1))                 # complex-step-safe |·|
        fts = ftr.copy()
        if slip.any():                               # slip: return to the Coulomb cone
            fts[slip] = (cap[slip] / nrm[slip])[..., None] * ftr[slip]
        return fn, fts

    fn, fts = nt(xa)
    R[active] = fn + fts
    ft_new[active] = fts
    Ka = np.empty((len(xa), dim, dim))
    h = 1e-30
    for j in range(dim):                              # dim complex evals, all active nodes
        xp = xa.astype(complex)
        xp[:, j] += 1j * h
        fnp, ftsp = nt(xp)
        Ka[:, :, j] = (fnp + ftsp).imag / h
    K[active] = Ka
    return R, K, ft_new, active


class RigidContact:
    """Penalty contact of a set of nodes against a rigid obstacle.

    Frictionless by default (``mu=0``); set ``mu>0`` for **incremental penalty-Coulomb
    friction**. The normal residual is the penalty gradient ``k g n`` (active where ``g<0``,
    frozen from the real iterate). Friction adds a tangential force from an elastic *stick*
    spring of stiffness ``k_t`` (default ``k``), return-mapped to the Coulomb cone
    ``|f_t| ≤ μ|f_n|`` — the friction analogue of plastic return-mapping, so it is **stateful**:
    the committed tangential force, the node positions and the time at the last commit are
    per-node state, updated in ``commit``. The stick spring is stretched by the node's slip
    since the last commit, relative to the obstacle's material point; a node that was not
    in contact at the last commit starts with no force and counts only the slip after it touched.

    A moving obstacle (``MovingHalfSpace``) is evaluated at the time ``t`` of every call
    (residual, tangent, commit). Limits: the obstacle moves by rigid translation only (its
    ``material_displacement``); the carried force is projected, not rotated, onto the current
    tangent plane (``O(θ²)`` on a curved obstacle).

    Complex-step gives the consistent tangent with **both** the active set *and* the
    stick/slip set frozen from the real iterate; friction's normal-tangential coupling makes
    that tangent non-symmetric, which the solvers handle. The state is held internally (like
    ``CompiledElement.svars``) so it survives load steps and distributes node-locally (each
    rank owns its contact nodes' state). The math lives in :func:`rigid_penalty_eval`.
    """

    def __init__(self, nodes_ref, contact_nodes, obstacle, *, dof_per_node,
                 comps=None, k=1.0e3, mu=0.0, k_t=None):
        self.X = np.asarray(nodes_ref, dtype=float)
        self.cn = np.asarray(contact_nodes, dtype=int)
        self.obs = obstacle
        self.dpn = int(dof_per_node)
        self.comps = (np.arange(self.X.shape[1]) if comps is None
                      else np.asarray(comps, dtype=int))
        self.k = float(k)
        self.mu = float(mu)
        self.kt = float(k if k_t is None else k_t)
        self.dim = len(self.comps)
        # (n_cn, dim) global-DOF map for the contact nodes' displacement components
        self.gd = self.cn[:, None] * self.dpn + self.comps[None, :]
        # friction state (committed): positions, time and tangential force per node at the last commit
        self._x_prev = self.X[self.cn].copy()
        self._t_prev = None                           # None before the first commit (then t - dt of the call)
        self._ft = np.zeros((len(self.cn), self.dim))

    def _positions(self, U):
        return self.X[self.cn] + np.asarray(U, dtype=float)[self.gd]   # (n_cn, dim)

    def _eval(self, x, t, dt):
        return rigid_penalty_eval(x, self.obs, k=self.k, mu=self.mu, k_t=self.kt,
                                  x_prev=self._x_prev, ft=self._ft, t=t,
                                  t_prev=_commit_time(self._t_prev, t, dt))

    def residual(self, U, state, t, dt) -> Residual:
        R, _K, _ft, active = self._eval(self._positions(U), t, dt)
        if not active.any():
            return Residual(np.array([], dtype=int), np.array([]))
        return Residual(self.gd[active].ravel(), R[active].ravel())

    def tangent(self, U, state, t, dt) -> Tangent:
        _R, K, _ft, active = self._eval(self._positions(U), t, dt)
        if not active.any():
            return Tangent(np.array([], dtype=int), np.array([], dtype=int), np.array([]))
        gda, Ka = self.gd[active], K[active]          # (na, dim), (na, dim, dim)
        na = gda.shape[0]
        rows = np.broadcast_to(gda[:, :, None], (na, self.dim, self.dim))
        cols = np.broadcast_to(gda[:, None, :], (na, self.dim, self.dim))
        return Tangent(rows.ravel(), cols.ravel(), Ka.ravel())

    def commit(self, U, state, t, dt):
        if self.mu <= 0.0:
            return state                              # frictionless: stateless
        x = self._positions(U)
        _R, _K, ft_new, _active = self._eval(x, t, dt)
        self._ft = ft_new                             # inactive nodes reset (separation)
        self._x_prev = x                              # advance the stick anchor
        self._t_prev = t                              # and the obstacle's state with it
        return state


def rigid_barrier_eval(x, obstacle, *, dhat, kappa, mu=0.0, eps=1.0e-4, x0=None, ppf_norm=False,
                       stiff_k=None, kinematic=False, constraint_tol=0.01, thickness=None,
                       uel_prev=None, return_uel=False, friction_kt=None, ft_prev=None, return_ft=False,
                       t=None, t0=None, mass=None):
    """Cubic-barrier rigid contact kernel (Stage 4): a bounded force; the collision bound keeps nodes out.

    Barrier energy per node ``B(d) = (s/3)(d̂-d)³`` on the *active* band ``d < d̂`` (``d`` =
    signed gap, >0 separated), 0 beyond ``d̂``, with **stiffness** ``s = κ``. Cubic (not the IPC
    log-barrier) on purpose: bounded stiffness, C² (C¹ force), polynomial → **no NaN** even at
    ``d ≤ 0``. The force ``B'(d) n = -s(d̂-d)² n`` is bounded by ``κd̂²`` at ``d = 0`` (its
    capacity): non-penetration is enforced by the collision bound
    (:meth:`RigidBarrierContact.max_step`), not by an energy that grows without bound.

    **No mass term.** The stiffening ``s = κ + M/d²`` (``M`` the node's lumped mass) was removed:
    ``M/d²`` is not a stiffness, so the same contact gave different forces in different unit
    systems. Passing ``mass`` raises. Size ``κ`` to the load (capacity ``κd̂²``), or use
    ``ppf_norm`` / ``stiff_k``.

    **ppf-normalized barrier (``ppf_norm=True``).** The reference ppf-contact-solver separates
    barrier *shape* from contact *stiffness*: the cubic shape is normalized by ``2/d̂``, so the
    activation distance no longer sets the force magnitude. The force becomes
    ``- (2/d̂)·s·(d̂-d)² n`` and the barrier energy ``(2·s/(3·d̂))·(d̂-d)³``. This makes ``κ`` a
    material stiffness (force/length) rather than a shape coefficient.

    **Pre-computed stiffness (``stiff_k``).** A per-contact-node ``stiff_k`` array replaces ``κ``.
    This lets :class:`RigidBarrierContact` add the normal-direction elastic stiffness
    ``nᵀ K_elast n`` of the bulk (``elastic_op``) to ``κ``.

    **Kinematic obstacles (``kinematic=True``).** For prescribed-motion walls (the CoupFE
    equivalent of ppf's ``kinematic`` floor/sphere flag), the effective gap used in the barrier
    is floored at ``constraint_tol * dhat``. This keeps the repulsive force bounded when the
    obstacle pushes into a node and prevents the solve from sticking to a moving wall.

    **Pass-through (``thickness``).** A finite thickness turns the obstacle into a shell: nodes
    that have penetrated deeper than ``thickness`` are ignored, allowing the body to pass
    through rather than being trapped by a deep-penetration barrier force.

    **Time (``t``, ``t0``).** The obstacle is evaluated at ``t``, the time of the call; ``t0`` is
    the time of the committed friction state.

    **Friction (``mu > 0`` and ``x0`` given; classical Coulomb with the state carried across
    steps).** ``λ_n = s(d̂-d)²`` from the barrier, ``n`` the obstacle normal at ``x``,
    ``P = I - n⊗n``. The slip increment is the node's motion relative to the obstacle,
    ``Δ = (x - x0) - m``: ``x0`` the positions at the last commit (time ``t0``) and
    ``m = obstacle.material_displacement(x0, t0, t)`` the obstacle's motion since then. A node outside the band at the last commit (``gap(x0, t0) >= d̂``) is a
    new contact: it carries no state and counts only the part of its entry step after the gap
    crossed ``d̂``, ``Δ ← wΔ`` with ``w = 1 - (g0 - d̂)/(g0 - d)`` (motion linear within the step;
    :func:`_rigid_entry_weight`).

    * ``friction_kt`` given (the law ``"coulomb_kt"``, the default of :class:`RigidBarrierContact`):
      the committed force ``ft_prev`` (re-framed onto the tangent plane, ``P·ft_prev``) plus
      ``k_t·P·Δ``, returned to ``|f| ≤ μλ_n``. Tangent ``k_t w P`` in stick and
      ``(μλ_n k_t w/|f*|)(P - f̂⊗f̂)`` when sliding. ``return_ft`` gives the new committed force.
    * ``friction_kt`` None (the pressure-scaled law ``"coulomb"``): the elastic slip
      ``u* = P·(uel_prev + Δ)``, force ``λ u*`` with ``λ = μλ_n/max(ε, |u*|)`` (stick spring
      ``μλ_n/ε``; ``ε > 0`` is required). Tangent ``λ w P`` in
      stick, ``λ w (P - û⊗û)`` when sliding. ``return_uel`` gives the new committed slip (capped
      at ``ε``).

    The friction tangents freeze ``λ_n``, ``n`` and ``w`` (Gauss-Newton; symmetric PSD). The
    per-step law (slip from ``x0`` only, no carried state) was removed: its force depended on the
    step size; a call without the carried state raises.

    Returns ``(R, K, active)``, and the committed friction state as a fourth value when
    ``return_uel`` or ``return_ft`` is set: residual, tangent (complex step of the barrier force
    plus the friction tangent), frozen active mask.
    """
    if mass is not None:
        raise ValueError(MASS_REMOVED_MSG)
    x = np.asarray(x, dtype=float)
    n_cn, dim = x.shape
    friction = mu > 0.0 and x0 is not None
    if friction:                                       # checked before any early return
        if friction_kt is None:                        # the pressure-scaled law ("coulomb")
            if uel_prev is None:
                raise ValueError(REMOVED_FRICTION_MSG)
            if not eps > 0.0:
                raise ValueError("eps (the elastic slip at the onset of sliding) must be > 0")
            if return_ft:
                raise ValueError("return_ft is the state of the fixed-stiffness law (friction_kt); "
                                 "the pressure-scaled law returns its elastic slip (return_uel)")
        else:                                          # the fixed-stiffness law ("coulomb_kt")
            if ft_prev is None:
                raise ValueError(REMOVED_FRICTION_MSG)
            if not friction_kt > 0.0:
                raise ValueError("friction_kt (the fixed stick stiffness) must be > 0")
            if return_uel:
                raise ValueError("return_uel is the state of the pressure-scaled law; with friction_kt "
                                 "the committed state is the force (return_ft)")
    want_state = bool(return_uel or return_ft)
    d = np.real(obstacle.gap(x, t))
    active = d < dhat                                  # incl. penetration: cubic stays finite
    if thickness is not None:
        active = active & (d > -float(thickness))      # shell pass-through
    R = np.zeros((n_cn, dim))
    K = np.zeros((n_cn, dim, dim))
    state_commit = np.zeros((n_cn, dim)) if want_state else None
    if not active.any():
        return (R, K, active, state_commit) if want_state else (R, K, active)
    xa = x[active]
    shape = (2.0 / dhat) if ppf_norm else 1.0          # ppf geometry-normalized cubic
    s_a = kappa if stiff_k is None else np.asarray(stiff_k, dtype=float)[active]

    # Effective gap for force/stiffness: kinematic obstacles are floored to avoid sticking.
    d_eff = d[active].copy()
    if kinematic:
        d_eff = np.maximum(d_eff, float(constraint_tol) * dhat)

    def force(xx):                                    # B'(d) n = -shape·s·(d̂-d)² n, analytic
        dd = obstacle.gap(xx, t)
        nn = obstacle.normal(xx, t)
        if kinematic:
            # Freeze the kinematic floor from the real iterate; keeps complex step smooth.
            dd = np.where(np.real(dd) < float(constraint_tol) * dhat,
                          float(constraint_tol) * dhat, dd)
        g = dhat - dd                                 # > 0 in the active band
        return (-shape * s_a * g * g)[..., None] * nn

    R[active] = force(xa)
    Ka = np.empty((len(xa), dim, dim))
    h = 1e-30
    for j in range(dim):
        xp = xa.astype(complex)
        xp[:, j] += 1j * h
        Ka[:, :, j] = force(xp).imag / h

    if friction:                                      # Coulomb, state carried across steps
        na = np.real(obstacle.normal(xa, t))          # frozen normal
        ga = dhat - d_eff
        lam_n = shape * s_a * ga * ga                 # |f_n| from the barrier (frozen)
        x0a = np.asarray(x0, dtype=float)[active]
        # slip increment relative to the obstacle's material point, weighted at contact entry
        w, fresh = _rigid_entry_weight(np.real(obstacle.gap(x0a, t0)), d[active], dhat)
        dxa = w[:, None] * ((xa - x0a) - _obstacle_motion(obstacle, x0a, t0, t))
        eye = np.eye(dim)
        P = eye[None, ...] - na[:, :, None] * na[:, None, :]       # I - n⊗n

        def tangential(v):
            return v - np.sum(v * na, axis=-1)[..., None] * na

        if friction_kt is None:                       # "coulomb": elastic slip, capped at eps
            ua = np.where(fresh[:, None], 0.0, np.asarray(uel_prev, dtype=float)[active])
            pdx = tangential(ua + dxa)                # elastic slip trial, re-framed
            ut = np.sqrt(np.sum(pdx * pdx, axis=-1))
            lam = mu * lam_n / np.maximum(eps, ut)
            R[active] += lam[..., None] * pdx                      # R_t = λ u (|R_t| <= μλ_n)
            uh = pdx / np.maximum(ut, 1e-300)[:, None]
            Pt = np.where((ut > eps)[:, None, None], P - uh[:, :, None] * uh[:, None, :], P)  # sliding: none along u
            Ka += (lam * w)[:, None, None] * Pt
            if return_uel:
                state_commit[active] = np.where((ut <= eps)[:, None], pdx,
                                                (eps / np.maximum(ut, 1e-300))[:, None] * pdx)
        else:                                         # "coulomb_kt": force carried, fixed stiffness k_t
            fa = np.where(fresh[:, None], 0.0, np.asarray(ft_prev, dtype=float)[active])
            ftr = tangential(fa) + friction_kt * tangential(dxa)   # trial force, re-framed
            nf = np.sqrt(np.sum(ftr * ftr, axis=-1))
            cap = mu * lam_n
            stick = nf <= cap
            f = np.where(stick[:, None], ftr, (cap / np.maximum(nf, 1e-300))[:, None] * ftr)
            R[active] += f                                         # radial return to |f| <= μλ_n
            fh = ftr / np.maximum(nf, 1e-300)[:, None]
            coef = np.where(stick, friction_kt * w, cap * friction_kt * w / np.maximum(nf, 1e-300))
            Pt = np.where(stick[:, None, None], P, P - fh[:, :, None] * fh[:, None, :])
            Ka += coef[:, None, None] * Pt
            if return_ft:
                state_commit[active] = f

    K[active] = Ka
    return (R, K, active, state_commit) if want_state else (R, K, active)


class RigidBarrierContact:
    """Penetration-free penalty-free contact against a rigid obstacle (IPC-style, Stage 4).

    Uses the cubic barrier :func:`rigid_barrier_eval` (a bounded force ``s(d̂-d)²``, at most
    ``κd̂²`` at ``d = 0``) plus a **collision bound** (:meth:`max_step`) for the Newton line search
    from a separated iterate (gap > 0). For a predictor spanning physical time, a moving half-space
    requires a trajectory bound to enclose the sweep (see :class:`MovingHalfSpace`).

    ``dhat`` = barrier activation distance (forces appear within it); ``kappa`` = barrier
    stiffness ``s``; ``eta`` = the fraction of the current gap a step may close.

    ``mass`` raises: the stiffening ``s = κ + M/d²`` was removed (not
    dimensionally consistent, :func:`rigid_barrier_eval`). Size ``kappa`` to the load
    (capacity ``κd̂²`` per node), or use ``ppf_norm`` / ``elastic_op``.

    ``ppf_norm=True`` switches to the geometry-normalized cubic barrier used by the reference
    ppf-contact-solver: the barrier shape carries a ``2/dhat`` factor, so ``kappa`` becomes a
    true contact stiffness (force/length) and the activation distance no longer sets the force
    magnitude.

    ``elastic_op`` (operator or list, optional) estimates the normal-direction elastic stiffness
    ``nᵀ K_elast n`` at each active contact node from the bulk tangent(s) and adds it to ``κ``.
    Pass the same bulk operator(s) you give to the driver (e.g. an
    :class:`~coupfe.operators.element_group.ElementGroup`). ``ndof`` is the global system size;
    if omitted it is inferred from the contact-node DOF map.

    **Friction** (``mu > 0``): classical Coulomb with the state carried across steps, the API of :class:`DeformableBarrierContact2D`:

    * ``friction_law="coulomb_kt"`` (the default): the committed
      tangential force with the fixed stick stiffness ``friction_kt`` (force/length, required with
      friction; e.g. ``mu*lam_ref/eps`` for a reference normal force ``lam_ref`` and an elastic slip
      ``eps`` at the onset of sliding), returned to ``|f_t| <= mu*lam_n``. Conservative in stick,
      exact Coulomb ratio when sliding.
    * ``friction_law="coulomb"`` (by explicit name): the pressure-scaled law, elastic slip capped at
      ``friction_eps`` (> 0) with stick stiffness ``mu*lam_n/eps``; a closed stick cycle with a
      normal-force change does net work, at most ``mu*ΔN*eps/2`` per cycle. ``friction_eps`` is
      used by this law only.

    Both measure the node's slip relative to the obstacle's material point (its
    ``material_displacement`` since the last commit), and a node that was out of the band at the
    last commit starts with no carried state and counts only the part of its entry step after it
    touched. :meth:`commit` advances the state: the positions, the time, and the force or elastic
    slip of every contact node.

    **Time.** The obstacle is evaluated at the time ``t`` of every call (residual, tangent,
    commit, :meth:`max_step`), so a :class:`MovingHalfSpace` moves in the equations.
    """

    def __init__(self, nodes_ref, contact_nodes, obstacle, *, dof_per_node, comps=None,
                 dhat=0.05, kappa=1.0e2, eta=0.9, mass=None, mu=0.0, friction_eps=1.0e-4,
                 ppf_norm=False, elastic_op=None, ndof=None, friction_law=None, friction_kt=None):
        if mass is not None:
            raise ValueError(MASS_REMOVED_MSG)
        self.mu = float(mu)
        self.friction_eps = float(friction_eps)
        self.friction_law, self.friction_kt = _friction_law_choice(self.mu, friction_law, friction_kt,
                                                                   self.friction_eps)
        _check_barrier_inputs(float(dhat), float(kappa), self.mu, float(eta))
        if elastic_op is not None and not ppf_norm:
            raise ValueError("elastic_op needs ppf_norm=True: it adds a stiffness (force/length) to kappa, which "
                             "has these units only in the normalized barrier")
        self.X = np.asarray(nodes_ref, dtype=float)
        self.cn = np.asarray(contact_nodes, dtype=int)
        self.obs = obstacle
        self.dpn = int(dof_per_node)
        self.comps = (np.arange(self.X.shape[1]) if comps is None
                      else np.asarray(comps, dtype=int))
        self.dhat = float(dhat)
        self.kappa = float(kappa)
        self.eta = float(eta)
        self.ppf_norm = bool(ppf_norm)
        self.elastic_op = elastic_op
        self.dim = len(self.comps)
        self.gd = self.cn[:, None] * self.dpn + self.comps[None, :]
        self.ndof = (ndof if ndof is not None
                     else int(self.gd.max(initial=-1)) + 1)
        # friction state at the last commit (mu = 0: unused): the contact-node positions (the slip origin), the
        # time (the obstacle's state then; None before the first commit), and per node the force ("coulomb_kt")
        # or the elastic slip ("coulomb")
        self._x0 = self.X[self.cn].copy()
        self._t0 = None
        self._ft = np.zeros((len(self.cn), self.dim))
        self._uel = np.zeros((len(self.cn), self.dim))

    def _positions(self, U):
        return self.X[self.cn] + np.asarray(U, dtype=float)[self.gd]

    def _elastic_normal_stiffness(self, U, state, t, dt, active, normals):
        """Per-active-node estimate of ``nᵀ K_elast n`` from the supplied bulk operator(s)."""
        ops = (self.elastic_op if isinstance(self.elastic_op, (list, tuple))
               else [self.elastic_op])
        rows, cols, vals = [], [], []
        for op in ops:
            T = op.tangent(U, state, t, dt)
            if len(T.values) == 0:
                continue
            rows.append(np.asarray(T.rows, dtype=int))
            cols.append(np.asarray(T.cols, dtype=int))
            vals.append(np.asarray(T.values, dtype=float))
        if not rows:
            return np.zeros(active.sum())
        rows = np.concatenate(rows)
        cols = np.concatenate(cols)
        vals = np.concatenate(vals)
        n = int(max(rows.max(), cols.max(), self.ndof - 1)) + 1
        K = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
        gd_a = self.gd[active]
        na = gd_a.shape[0]
        K_dir = np.zeros(na)
        for a in range(na):
            gd = gd_a[a]
            block = K[gd[:, None], gd].toarray()
            K_dir[a] = float(normals[a] @ block @ normals[a])
        # Positive part only — an indefinite bulk tangent should not destabilize contact.
        return np.maximum(K_dir, 0.0)

    def _eval(self, x, U=None, state=None, t=None, dt=None, want_state=False):
        fr = self.mu > 0.0
        kt_law = fr and self.friction_law == "coulomb_kt"
        stiff_k = None
        if self.elastic_op is not None and U is not None:
            d = np.real(self.obs.gap(x, t))
            active = (d < self.dhat) & self._facing(d)
            if active.any():
                normals = np.real(self.obs.normal(x[active], t))
                K_el = self._elastic_normal_stiffness(U, state, t, dt, active, normals)
                stiff_k = np.zeros(len(x))
                stiff_k[active] = self.kappa + K_el
        return rigid_barrier_eval(
            x, self.obs, dhat=self.dhat, kappa=self.kappa, mu=self.mu, eps=self.friction_eps,
            x0=(self._x0 if fr else None), ppf_norm=self.ppf_norm, stiff_k=stiff_k,
            kinematic=getattr(self.obs, 'kinematic', False),
            constraint_tol=getattr(self.obs, 'constraint_tol', 0.01),
            thickness=getattr(self.obs, 'thickness', None),
            uel_prev=(self._uel if fr and not kt_law else None), return_uel=(want_state and fr and not kt_law),
            friction_kt=(self.friction_kt if kt_law else None), ft_prev=(self._ft if kt_law else None),
            return_ft=(want_state and kt_law), t=t, t0=_commit_time(self._t0, t, dt))

    def residual(self, U, state, t, dt) -> Residual:
        R, _K, active = self._eval(self._positions(U), U, state, t, dt)
        if not active.any():
            return Residual(np.array([], dtype=int), np.array([]))
        return Residual(self.gd[active].ravel(), R[active].ravel())

    def tangent(self, U, state, t, dt) -> Tangent:
        _R, K, active = self._eval(self._positions(U), U, state, t, dt)
        if not active.any():
            return Tangent(np.array([], dtype=int), np.array([], dtype=int), np.array([]))
        gda, Ka = self.gd[active], K[active]
        na = gda.shape[0]
        rows = np.broadcast_to(gda[:, :, None], (na, self.dim, self.dim))
        cols = np.broadcast_to(gda[:, None, :], (na, self.dim, self.dim))
        return Tangent(rows.ravel(), cols.ravel(), Ka.ravel())

    def commit(self, U, state, t, dt):
        if self.mu > 0.0:                             # commit the friction state, then move the slip origin
            x = self._positions(U)
            committed = self._eval(x, U, state, t, dt, want_state=True)[3]
            if self.friction_law == "coulomb_kt":
                self._ft = committed
            else:
                self._uel = committed
            self._x0 = x
            self._t0 = t                              # the obstacle's state at the commit
        return state                                  # otherwise stateless

    def _facing(self, d):
        """Nodes that the obstacle acts on: all, or for a shell those not deeper than its ``thickness``."""
        thickness = getattr(self.obs, 'thickness', None)
        return np.ones(np.shape(d), dtype=bool) if thickness is None else d > -float(thickness)

    def is_separated(self, U, t):
        """Whether all barrier nodes have strictly positive physical gaps at time ``t`` (nodes that passed
        through a shell with ``thickness`` left out)."""
        d = np.real(self.obs.gap(self._positions(U), t))
        return bool(np.all((d > 0.0) | ~self._facing(d)))

    def max_step(self, U, dU, t=None, dt=None):
        """Bound the fraction of ``U + α dU`` before reaching the gap floor.

        The floor is ``1e-3·dhat`` (at least ``constraint_tol·dhat`` for a kinematic obstacle).
        A node already below the floor may move away. With ``t`` and ``dt``, sweep a translating
        half-space along ``t - dt + α dt`` using its :class:`MovingHalfSpace` trajectory settings.
        Without ``dt``, hold the obstacle at ``t``. ``eta`` backs off from a detected crossing.
        Nodes that passed through a shell (``thickness``) are free. A non-finite step gives 0.
        """
        x = self._positions(U)
        dx = np.asarray(dU, dtype=float)[self.gd]         # (n_cn, dim) contact-node increment
        if not (np.all(np.isfinite(dx)) and np.all(np.isfinite(x))):
            return 0.0
        if getattr(self.obs, 'thickness', None) is not None:
            start_time = t if (t is None or dt is None) else t - dt
            facing = self._facing(np.real(self.obs.gap(x, start_time)))
            x, dx = x[facing], dx[facing]
            if len(x) == 0:
                return 1.0
        gap_floor = 1.0e-3 * self.dhat
        if getattr(self.obs, 'kinematic', False):
            gap_floor = max(gap_floor, getattr(self.obs, 'constraint_tol', 0.01) * self.dhat)
        if isinstance(self.obs, MovingHalfSpace) and t is not None and dt not in (None, 0.0):
            return self.obs._swept_fraction(x, dx, t, dt, gap_floor, self.eta)
        if isinstance(self.obs, HalfSpace) and (isinstance(self.obs, MovingHalfSpace)
                                               or self.obs.half_width is not None):
            p = self.obs.position(t) if isinstance(self.obs, MovingHalfSpace) else self.obs.p
            start = x - p
            floor = self.obs._sweep_floor(start, gap_floor)
            if np.all(floor > 0.0):
                hit = self.obs._chord_toi(start, start + dx, floor)
                return self.eta * hit if np.isfinite(hit) else 1.0

        def time_at(a):                                   # α along the step [t - dt, t], or t
            return t if (t is None or dt is None) else t - dt + a * dt

        d0 = np.real(self.obs.gap(x, t))
        s = np.sum(dx * np.real(self.obs.normal(x, t)), axis=-1)   # d(gap)/dα, linear estimate
        alpha = 1.0
        approaching = s < 0.0
        if approaching.any():
            margin = np.maximum(d0[approaching] - gap_floor, 0.0)
            cand = -self.eta * margin / s[approaching]
            alpha = min(alpha, float(cand.min()))
        g_start = np.real(self.obs.gap(x, time_at(0.0)))
        for _ in range(30):                               # safety: the TRUE gaps at the end of the step
            g_a = np.real(self.obs.gap(x + alpha * dx, time_at(alpha)))
            if np.all((g_a > gap_floor) | ((g_a >= g_start) & (g_a > 0.0))):
                return alpha
            alpha *= 0.5
        return 0.0                                        # no safe step along dU


class DeformableContact2D:
    """Node-to-segment penalty contact in 2D — secondary nodes vs primary linear edges.

    Each secondary node projects to its closest primary edge; if the signed gap ``g < 0``
    (penetration) a penalty force ``k|g|`` along the edge normal pushes the secondary out,
    distributed **equal-and-opposite** to the two edge nodes by the shape functions
    ``(1-ξ, ξ)``. The primary surface DEFORMS — the edge nodes are DOFs, so the contact
    couples the 3 nodes (6 DOFs). Small-sliding (normal & projection frozen *per iteration*,
    re-evaluated each Newton step): the ``(residual, tangent)`` pair is consistent for the
    frozen energy — ``R = k g d``, ``K = k d⊗d`` (rank-1 PSD), ``d = [n, -(1-ξ)n, -ξn]``.

    Scope: the large-sliding **consistent** tangent (differentiating ``n``/``ξ``) is not
    implemented; frictionless. The closest-edge search uses the uniform-hash broad phase
    :func:`candidate_pairs` and scans its candidates. Edge orientation: the normal is the +90°
    rotation of ``node0→node1``, so the body lies on the −n side (a secondary on the +n side
    separates).
    """

    def __init__(self, nodes_ref, secondary_nodes, primary_edges, *, dof_per_node,
                 comps=None, k=1.0e3, search_band=None, freeze_pairing=False):
        self.X = np.asarray(nodes_ref, dtype=float)
        self.sec = np.asarray(secondary_nodes, dtype=int)
        self.edges = np.asarray(primary_edges, dtype=int)
        self.dpn = int(dof_per_node)
        self.comps = (np.arange(2) if comps is None else np.asarray(comps, dtype=int))
        self.k = float(k)
        self.search_band = search_band                 # broad-phase band (None ⇒ max edge length)
        # PAIRING FREEZE (opt-in, as DeformableBarrierContact2D): a penetrating node's edge
        # is fixed at the step start or on first penetration in the solve. Re-selecting every
        # iterate let a node above a shared edge node flip edges; after deformation the two
        # normals differ, the force direction jumps, and the line search stalls (the serial
        # reference of examples/mpi_smoke/distributed_deformable_solve.py: |R| 4e-10 against a
        # 3.1e-10 target; with the freeze every increment converges).
        self.freeze_pairing = bool(freeze_pairing)
        self._solve_frozen = None
        self._frozen = self._frozen_at(np.zeros(len(self.X) * self.dpn))

    def _x(self, U, n):
        return self.X[n] + np.asarray(U, dtype=float)[n * self.dpn + self.comps]

    def _positions_all(self, U):
        U = np.asarray(U, dtype=float)
        return self.X + U.reshape(len(self.X), self.dpn)[:, self.comps]

    def _candidates(self, U):
        if not len(self.sec) or not len(self.edges):
            return {}
        pos = self._positions_all(U)
        if self.search_band is None:
            xe = pos[self.edges]
            band = float(np.sqrt(((xe[:, 1] - xe[:, 0]) ** 2).sum(-1)).max())
        else:
            band = self.search_band
        return candidate_pairs(pos, self.sec, self.edges, band, exclude_incident=False)

    def _closest(self, U, xs, edge_idxs=None):
        """Closest primary edge to secondary point ``xs`` → (a, b, ξ, gap, normal). ``edge_idxs``
        (broad-phase candidates) restricts the scan; ``None`` scans all edges."""
        best = None
        idxs = range(len(self.edges)) if edge_idxs is None else edge_idxs
        for ei in idxs:
            a, b = int(self.edges[ei][0]), int(self.edges[ei][1])
            x0, x1 = self._x(U, a), self._x(U, b)
            e = x1 - x0
            L2 = float(e @ e)
            if L2 <= 0.0:
                continue
            xi = min(1.0, max(0.0, float((xs - x0) @ e) / L2))
            xm = x0 + xi * e
            nrm = np.array([-e[1], e[0]]) / np.sqrt(L2)        # +90° of node0→node1
            g = float((xs - xm) @ nrm)
            dist = abs(g) if 0.0 < xi < 1.0 else float(np.linalg.norm(xs - xm))
            if best is None or dist < best[0]:
                best = (dist, a, b, xi, g, nrm)
        return None if best is None else best[1:]

    def _active(self, U, *, frozen=True):
        """Active (penetrating) secondary→edge pairs, via the broad phase (O(N))."""
        admissions, assigned = None, {}
        if frozen:
            admissions = self._solve_frozen
            assigned = self._frozen if admissions is None else admissions
        cands = self._candidates(U)
        out = []
        for s in self.sec:
            s = int(s)
            if s in assigned:
                c = self._closest(U, self._x(U, s), edge_idxs=[assigned[s]])
            else:
                ce = cands.get(s)
                if ce is None:
                    continue
                c = self._closest(U, self._x(U, s), edge_idxs=ce)
            if c is not None and c[3] < 0.0:           # g < 0: penetration (c = a,b,xi,g,nrm)
                if admissions is not None and s not in admissions:
                    admissions[s] = self._edge_index(c[0], c[1])
                out.append((s,) + c)
        return out

    def _frozen_at(self, U):
        if not self.freeze_pairing:
            return {}
        return {s: self._edge_index(a, b) for s, a, b, *_ in self._active(U, frozen=False)}

    def _edge_index(self, a, b):
        if getattr(self, "_eidx", None) is None:
            self._eidx = {(int(p), int(q)): i for i, (p, q) in enumerate(self.edges)}
        return self._eidx[(int(a), int(b))]

    def residual(self, U, state, t, dt) -> Residual:
        rows, vals = [], []
        for s, a, b, xi, g, nrm in self._active(U):
            rows += [s * self.dpn + self.comps, a * self.dpn + self.comps,
                     b * self.dpn + self.comps]
            vals += [self.k * g * nrm, -self.k * g * (1 - xi) * nrm,
                     -self.k * g * xi * nrm]
        if not rows:
            return Residual(np.array([], dtype=int), np.array([]))
        return Residual(np.concatenate(rows), np.concatenate(vals))

    def tangent(self, U, state, t, dt) -> Tangent:
        R, C, V = [], [], []
        for s, a, b, xi, g, nrm in self._active(U):
            gd = np.concatenate([s * self.dpn + self.comps, a * self.dpn + self.comps,
                                 b * self.dpn + self.comps])
            d = np.concatenate([nrm, -(1 - xi) * nrm, -xi * nrm])   # ∂g/∂u (frozen n,ξ)
            Ke = self.k * np.outer(d, d)                            # rank-1 PSD
            for i, gi in enumerate(gd):
                for j, gj in enumerate(gd):
                    R.append(gi); C.append(gj); V.append(Ke[i, j])
        return Tangent(np.array(R, dtype=int), np.array(C, dtype=int), np.array(V))

    def commit(self, U, state, t, dt):
        self._frozen = self._frozen_at(U)
        self._solve_frozen = None
        return state

    def step_state(self):
        """Open a Newton attempt and snapshot the committed seed for retries."""
        snapshot = self._frozen.copy()
        self._solve_frozen = self._frozen.copy() if self.freeze_pairing else None
        return snapshot

    def restore_step_state(self, state):
        self._frozen = dict(state)
        self._solve_frozen = None


# ---------------------------------------------------------------------------
# Deformable–deformable barrier contact (2D, node-to-segment) — the modern,
# penetration-free version of DeformableContact2D. Both sides are DOFs: the
# secondary node *and* the two primary-edge nodes get equal-and-opposite barrier
# forces, so two deformable bodies (or a body against itself) cannot interpenetrate.
# ---------------------------------------------------------------------------

def _seg_kinematics(xs, xa, xb):
    """Node-to-line kinematics in 2D, **complex-safe** (no abs/min/max on the value path).

    Returns the *signed* gap ``d`` of point ``xs`` to the infinite line through ``xa→xb``
    (``d>0`` on the +n side, where ``n`` = +90° of ``xa→xb``; the primary body lies on −n,
    matching :class:`DeformableContact2D`), the foot parameter ``xi`` (``∈[0,1]`` ⇔ the foot
    is on the segment), and the unit normal ``n``. Note ``d`` is the distance to the *line*
    and is independent of ``xi`` — the perpendicular distance to a line does not depend on
    where along it the foot falls; ``xi`` only gates the active region and the reaction split.
    """
    e = xb - xa
    r = xs - xa
    L2 = e[..., 0] ** 2 + e[..., 1] ** 2
    L = np.sqrt(L2)
    cross = e[..., 0] * r[..., 1] - e[..., 1] * r[..., 0]     # e × r
    d = cross / L
    xi = (r[..., 0] * e[..., 0] + r[..., 1] * e[..., 1]) / L2
    n = np.stack([-e[..., 1], e[..., 0]], axis=-1) / L[..., None]
    return d, xi, n, e, r, L, L2


def _seg_grad_d(xs, xa, xb):
    """Analytic ``∂d/∂[xs, xa, xb]`` (shape ``(..., 6)``), **complex-safe**.

    Derived from ``d = (eₓ r_y − e_y rₓ)/L`` (``e = xb−xa``, ``r = xs−xa``). The three
    nodal gradients sum to **zero** (translation invariance — a rigid shift leaves the gap
    unchanged), which is what makes the assembled barrier force action-reaction by
    construction. ``∂d/∂xs = n`` exactly, so the secondary force reduces to the rigid-obstacle
    kernel; the ``xa``/``xb`` terms carry the normal-rotation (consistent) geometry.
    """
    d, _xi, n, e, r, L, L2 = _seg_kinematics(xs, xa, xb)
    ex, ey = e[..., 0], e[..., 1]
    rx, ry = r[..., 0], r[..., 1]
    ddxs = n                                                  # [-ey, ex]/L
    ddxa = np.stack([ey - ry, rx - ex], axis=-1) / L[..., None] + (d / L2)[..., None] * e
    ddxb = np.stack([ry, -rx], axis=-1) / L[..., None] - (d / L2)[..., None] * e
    return np.concatenate([ddxs, ddxa, ddxb], axis=-1)       # (..., 6)


def _wrap_angle(a):
    """Angle wrapped to (-pi, pi] (real)."""
    return np.arctan2(np.sin(a), np.cos(a))


def _foot_rotation(theta_ab, xi):
    """Rotation angle at the foot: the nodal angles ``theta_ab[:, 0]`` (node a) and ``theta_ab[:, 1]`` (node b),
    real and frozen, interpolated with ξ (which may be complex) along the wrapped difference."""
    return theta_ab[:, 0] + xi * _wrap_angle(theta_ab[:, 1] - theta_ab[:, 0])


def _objective_slip(xs, xa, xb, xs0, xa0, xb0, xi, n, theta=None):
    """Objective tangential slip increment of a node-to-segment pair over a step.

    The node's position relative to the material point of the edge it faces (the foot at ``xi``) is compared
    with the same relative position at the step start, rotated by the rotation over the step, so a rigid motion
    of the whole pair gives zero slip (the earlier form ``(xs - xs0) - (foot - foot0)`` counted the rotation of
    the gap vector as slip). The rotation is ``theta`` when given (the operator classes pass the nodal rotations
    interpolated at the foot, :func:`_foot_rotation`, so a node passing a vertex sees no jump between the two
    edges' rotations) and the edge's own rotation otherwise. Returns the signed increment along the current
    tangent ``t`` (``n`` rotated by -90 degrees) and ``t``. Complex-safe."""
    foot = xa + xi[..., None] * (xb - xa)
    foot0 = xa0 + xi[..., None] * (xb0 - xa0)
    if theta is None:
        e, e0 = xb - xa, xb0 - xa0
        norm = np.sqrt((e[..., 0] ** 2 + e[..., 1] ** 2) * (e0[..., 0] ** 2 + e0[..., 1] ** 2))
        c = (e0[..., 0] * e[..., 0] + e0[..., 1] * e[..., 1]) / norm
        sn = (e0[..., 0] * e[..., 1] - e0[..., 1] * e[..., 0]) / norm
    else:
        c, sn = np.cos(theta), np.sin(theta)
    r0 = xs0 - foot0
    rr0 = np.stack([c * r0[..., 0] - sn * r0[..., 1], sn * r0[..., 0] + c * r0[..., 1]], axis=-1)
    d = (xs - foot) - rr0
    t = np.stack([n[..., 1], -n[..., 0]], axis=-1)
    return d[..., 0] * t[..., 0] + d[..., 1] * t[..., 1], t


def _entry_weight(xs0, xa0, xb0, br, gap, dhat):
    """First-order fraction of the step after a fresh pair crosses ``dhat``.

    Interpolate the endpoint gaps to get ``1 - tau`` with ``tau = (g0 - dhat)/(g0 - g)``
    clipped to [0, 1] when the step-start segment gap ``g0`` exceeds ``dhat``. Otherwise use 1.
    Scaling the whole-step slip by this fraction approximates the slip accumulated after entry.
    On a curved path the error in one step can be as large as the friction force itself, and a
    rotating edge can give the wrong slip sign. The approximation converges as the step shrinks.
    Use small steps through contact entry. ``g0`` is signed where the foot lies inside the segment: a
    node that starts behind the edge is not entering from outside. Complex-safe in ``gap``.
    """
    e0 = xb0 - xa0                                      # g0: step-start distance to the SEGMENT (real)
    L2 = e0[:, 0] ** 2 + e0[:, 1] ** 2
    xi0 = np.clip(((xs0 - xa0) * e0).sum(axis=1) / np.where(L2 > 0.0, L2, 1.0), 0.0, 1.0)
    r0 = xs0 - (xa0 + xi0[:, None] * e0)
    g0 = np.sqrt(r0[:, 0] ** 2 + r0[:, 1] ** 2)
    behind = (xi0 > 0.0) & (xi0 < 1.0) & (e0[:, 0] * r0[:, 1] - e0[:, 1] * r0[:, 0] < 0.0)
    g0 = np.where(behind, -g0, g0)
    den = g0 - gap
    tau = np.where(np.real(g0) > dhat, (g0 - dhat) / np.where(np.real(den) > 0.0, den, 1.0), 0.0)
    tau = np.where(np.real(tau) < 0.0, 0.0, np.where(np.real(tau) > 1.0, 1.0, tau))
    return 1.0 - tau


def _friction_pair_cs(X6, X06, br, dhat, kappa, fresh, theta_ab=None):
    """Normal force, objective slip increment (entry-weighted for fresh pairs), tangent and foot weight of each
    pair as functions of ``X6`` (complex-safe; branch and freshness frozen), shared by the complex-step friction
    forces of both laws. With ``theta_ab`` (the nodal rotations of the operator classes) the rotation at the foot
    is interpolated with the live ξ while the nodal angles stay frozen: the exact tangent then omits their
    dependence on the node positions (as 3D does with its face rotations)."""
    xs, xa, xb = X6[:, 0:2], X6[:, 2:4], X6[:, 4:6]
    xs0, xa0, xb0 = X06[:, 0:2], X06[:, 2:4], X06[:, 4:6]
    d, xi, n_line, _e, _r, _L, _L2 = _seg_kinematics(xs, xa, xb)
    on = (br == 0)
    rp = xs - np.where((br == 1)[:, None], xa, xb)
    dp = np.sqrt(rp[:, 0] ** 2 + rp[:, 1] ** 2)
    un = rp / np.where(np.real(dp) > 0.0, dp, 1.0)[:, None]
    nrm = np.where(on[:, None], n_line, un)
    gap = np.where(on, d, dp)
    xic = np.where(on, xi, np.where(br == 1, 0.0, 1.0))
    g = dhat - gap
    lam_n = kappa * g * g
    theta = None if theta_ab is None else _foot_rotation(theta_ab, xic)
    ds, t = _objective_slip(xs, xa, xb, xs0, xa0, xb0, xic, nrm, theta=theta)
    ds = np.where(fresh, _entry_weight(xs0, xa0, xb0, br, gap, dhat) * ds, ds)
    return lam_n, ds, t, xic


def _coulomb_friction_force_cs(X6, X06, br, dhat, kappa, mu, eps, ua, fresh, slide, theta_ab=None):
    """The pressure-scaled ("coulomb") friction residual of :func:`deformable_barrier_eval` on the 6 pair DOFs,
    complex-safe with ``λ_n``, ``n`` and ξ as functions of ``X6`` (for the exact tangent); branch, freshness and
    the stick/slip regime are frozen. At a real ``X6`` it equals the friction residual of the kernel."""
    lam_n, ds, t, xic = _friction_pair_cs(X6, X06, br, dhat, kappa, fresh, theta_ab)
    us = ua + ds
    lam = mu * lam_n / np.where(slide, np.sqrt(us * us), eps)
    f = (lam * us)[:, None] * t
    return np.concatenate([f, -(1.0 - xic)[:, None] * f, -xic[:, None] * f], axis=1)


def _kt_friction_force_cs(X6, X06, br, dhat, kappa, mu, kt, fp, fresh, stick, sgn, theta_ab=None):
    """The fixed-stiffness ("coulomb_kt") friction residual on the 6 pair DOFs, complex-safe in ``X6`` (for the
    exact tangent): ``fp + k_t Δs`` in stick, ``μλ_n·sgn`` when sliding, with the regime and the sliding sign
    ``sgn`` frozen at the real iterate. At a real ``X6`` it equals the friction residual of the kernel."""
    lam_n, ds, t, xic = _friction_pair_cs(X6, X06, br, dhat, kappa, fresh, theta_ab)
    ft = np.where(stick, fp + kt * ds, mu * lam_n * sgn)
    f = ft[:, None] * t
    return np.concatenate([f, -(1.0 - xic)[:, None] * f, -xic[:, None] * f], axis=1)


def deformable_barrier_eval(Xs, Xa, Xb, *, dhat, kappa, mass=None,
                            mu=0.0, eps=1.0e-4, Xs0=None, Xa0=None, Xb0=None, friction_kt=None,
                            ft_prev=None, return_ft=False, exact_friction_tangent=False,
                            uel_prev=None, return_uel=False, fresh=None, theta_ab=None):
    """Node-to-segment **cubic barrier** kernel (deformable primary + secondary), vectorized.

    The "obstacle" is a *deformable* linear edge, so the barrier energy ``B(d) = (κ/3)(d̂−d)³``
    (``d`` = gap, >0 separated) couples all **three** nodes. The residual is the energy gradient
    ``∂B/∂X = −κ(d̂−d)² ∂d/∂X`` over the 6 DOFs ``X = [xs, xa, xb]`` — built from the analytic,
    action-reaction :func:`_seg_grad_d`: the force on the secondary node is ``+λ_n n`` with
    ``λ_n = κ(d̂−d)²`` and the residual is its negative. The 6×6 tangent is the **complex-step** of
    that force (the *consistent* tangent: it includes the normal-rotation geometry, not just the
    rank-1 ``n⊗n`` term), with the feature pair and the active set **frozen** from the real iterate
    (the only non-smooth parts). The inertial stiffening ``s = κ + M/d²`` was removed: it
    was not dimensionally consistent; passing ``mass`` raises.

    Active band: gap < d̂. With the foot on the segment (``0 ≤ ξ ≤ 1``) the gap is the signed
    line gap ``d``; penetration (``d < 0``) stays active and finite (cubic), giving a strong
    recovery force. With the foot off the segment the gap is the distance to the nearer end node
    (point-point; normal from that node to ``xs``), which equals ``d`` at the end for a separated
    node. Switching such a pair off instead would leave a dead zone at convex corners, switch a
    frozen node's force off when it passes an edge end, and leave a ~1e-8 zero-force interval
    just past a flat junction (a rounding tie keeps the old edge). The branch (on the edge, past ``xa``, past
    ``xb``) is frozen from the real iterate; the complex-step tangent is consistent within it.
    Non-penetration is the job of the CCD step bound, not this energy.

    **Friction (``mu > 0`` with the step-start positions ``Xs0/Xa0/Xb0``; classical Coulomb).**
    The slip increment is objective: ``Δs = t·[(x_s − x_f) − R_e(x_s0 − x_f0)]`` (``t`` = the edge
    direction, ``x_f`` the foot at the current ξ, ``x_f0`` the same material point at the step start,
    ``R_e`` the edge's rotation over the step), which is ``(ξ − ξ_0)L_0`` on an edge and zero for a
    rigid motion of the pair. A pair marked ``fresh`` has zero carried state. The first-order
    entry rule (:func:`_entry_weight`) scales the whole-step slip to approximate the slip after
    crossing d̂. On curved paths this estimate has a one-step force error,
    and a rotating edge can give the wrong slip sign. The approximation converges as the step
    shrinks, so use small steps through contact entry. The force on the secondary node is
    ``λ_n n − q t`` and the residual ``−Jᵀ(λ_n n − q t)``, ``J = [I, −(1−ξ)I, −ξI]``.

    * ``friction_kt`` given (``"coulomb_kt"``, the default law of the operator classes): trial force ``q* = ft_prev + k_t Δs`` returned to ``|q| ≤ μλ_n``;
      ``return_ft`` gives the committed force. In stick the force does not change with the normal
      force, so a closed stick cycle does no net work; the Coulomb ratio is exact when sliding.
    * otherwise (``"coulomb"``, pressure-scaled, by explicit name in the classes): elastic slip
      ``u* = uel_prev + Δs``, ``q = μλ_n u*/max(ε, |u*|)``, committed ``clamp(u*, ±ε)``
      (``return_uel``). Its stick stiffness ``μλ_n/ε`` follows the normal force, so a closed stick
      cycle in which the normal force changes does net work, at most ``μΔN·ε/2`` per cycle.

    Gauss-Newton tangent: the stick spring along ``t`` (``k_t`` or ``μλ_n/ε``), none along ``t`` when
    sliding. A call with friction but without the carried state raises (the per-step law was removed).

    ``theta_ab`` (optional, ``(n_pair, 2)``): the rotation over the step of the edge's two nodes
    (the operator classes pass the circular mean of the rotations of the edges meeting at each node). The slip
    then uses the angle interpolated at the foot instead of the edge's own rotation, so a node that changes
    edge at a vertex sees no jump of order ``g·(θ_A − θ_B)``. For a rigid motion every nodal angle equals the
    edge's, so the slip is the same. The exact tangent holds the nodal angles frozen.

    **``exact_friction_tangent=True``** (both laws; the default of the operator classes with
    friction): the 6×6 tangent of the friction
    force is its complex step with ``λ_n``, ``n`` and ξ live (the branch, freshness, stick/slip regime
    and sliding sign frozen at the real iterate, as for the barrier). The Gauss-Newton tangent drops
    ``∂λ_n/∂X`` and the rotation of ``t``, so Newton converges only linearly once contacts slide (about
    200 iterations per sliding step against 5 in a capstan benchmark). The exact tangent is
    **unsymmetric**: use a direct solver. The residual is the same for both tangents.

    Args: ``Xs, Xa, Xb`` shape ``(n_pair, 2)`` (secondary, edge node 0, edge node 1). Returns
    ``(R, K, active)`` with ``R`` ``(n_pair, 6)``, ``K`` ``(n_pair, 6, 6)``, ``active`` ``(n_pair,)``,
    plus the committed state when ``return_ft`` or ``return_uel``.
    """
    if mass is not None:
        raise ValueError(MASS_REMOVED_MSG)
    Xs = np.asarray(Xs, dtype=float)
    Xa = np.asarray(Xa, dtype=float)
    Xb = np.asarray(Xb, dtype=float)
    n_pair = Xs.shape[0]
    if mu > 0.0 and Xs0 is not None:                          # checked before any early return
        if friction_kt is not None and not friction_kt > 0.0:
            raise ValueError("friction_kt (the fixed stick stiffness, force/length) must be > 0")
        if (friction_kt is None and uel_prev is None) or (friction_kt is not None and ft_prev is None):
            raise ValueError(REMOVED_FRICTION_MSG)
        if friction_kt is None and not eps > 0.0:
            raise ValueError("eps (the elastic slip at the onset of sliding) must be > 0")
        if return_uel if friction_kt is not None else return_ft:
            raise ValueError("the committed state is the force (return_ft) with friction_kt and the elastic slip "
                             "(return_uel) without it")
        if Xa0 is None or Xb0 is None:
            raise ValueError("friction needs the step-start positions Xs0, Xa0 and Xb0")
        name, carried = ("uel_prev", uel_prev) if friction_kt is None else ("ft_prev", ft_prev)
        if np.shape(carried) != (n_pair,):
            raise ValueError(f"{name} has shape {np.shape(carried)}, expected ({n_pair},): one number per pair, along "
                             "the edge")
    R = np.zeros((n_pair, 6))
    K = np.zeros((n_pair, 6, 6))
    d, xi, n_all, _e, _r, _L, _L2 = _seg_kinematics(Xs, Xa, Xb)
    branch = np.where(xi < 0.0, 1, np.where(xi > 1.0, 2, 0))  # 0 on the edge, 1 past xa, 2 past xb
    rp = np.where((branch == 1)[:, None], Xs - Xa, Xs - Xb)   # end node → secondary
    dp = np.sqrt(np.sum(rp * rp, axis=-1))
    gap = np.where(branch == 0, d, dp)
    active = (gap < dhat) & ((branch == 0) | (dp > 0.0))      # dp = 0: no normal (as 3D)
    if not active.any():
        # a requested committed state must be returned here too (zero: no pair in contact)
        if return_ft or return_uel:
            return R, K, active, np.zeros(Xs.shape[0])
        return R, K, active
    X6 = np.concatenate([Xs, Xa, Xb], axis=-1)[active]        # (n_act, 6)
    br = branch[active]

    def force(X):                                             # ∂B/∂X = −κ(d̂−gap)² ∂gap/∂X
        xs, xa, xb = X[..., 0:2], X[..., 2:4], X[..., 4:6]
        dl, _xi, _nn, _ee, _rr, _LL, _LL2 = _seg_kinematics(xs, xa, xb)
        gl = _seg_grad_d(xs, xa, xb)                          # line-gap gradient (branch 0)
        past_a = (br == 1)[:, None]
        rr = xs - np.where(past_a, xa, xb)                    # point-point (branches 1, 2)
        dpp = np.sqrt(rr[..., 0] ** 2 + rr[..., 1] ** 2)
        u = rr / np.where(np.real(dpp) > 0.0, dpp, 1.0)[..., None]
        z = np.zeros_like(u)
        gp = np.where(past_a, np.concatenate([u, -u, z], axis=-1),
                      np.concatenate([u, z, -u], axis=-1))
        dd = np.where(br == 0, dl, dpp)
        gd = np.where((br == 0)[:, None], gl, gp)
        g = dhat - dd
        return (-(kappa * g * g))[..., None] * gd

    R[active] = force(X6)
    Ka = np.empty((X6.shape[0], 6, 6))
    h = 1e-30
    for j in range(6):
        Xp = X6.astype(complex)
        Xp[:, j] += 1j * h
        Ka[:, :, j] = force(Xp).imag / h

    ft_commit = (np.zeros(np.asarray(Xs).shape[0]) if return_ft else None)   # committed force (scalar along t)
    uel_commit = (np.zeros(np.asarray(Xs).shape[0]) if return_uel else None)  # committed elastic slip (along t)
    if mu > 0.0 and Xs0 is not None:                          # classical Coulomb friction (carried state)
        un = rp / np.where(dp > 0.0, dp, 1.0)[:, None]       # point-point normal
        na = np.real(np.where((branch == 0)[:, None], n_all, un)[active])   # frozen contact normal
        # foot on the edge: xi on the edge branch, the end node otherwise (= clip(xi, 0, 1) for the live
        # branch, bitwise; with a given branch it follows the branch, as _coulomb_friction_force_cs)
        xia = np.where(br == 0, xi[active], np.where(br == 1, 0.0, 1.0))
        ga = dhat - gap[active]
        lam_n = kappa * ga * ga                              # |f_n| from the barrier (frozen)
        xsa, xaa, xba = Xs[active], Xa[active], Xb[active]
        xs0, xa0, xb0 = (np.asarray(Xs0)[active], np.asarray(Xa0)[active],
                         np.asarray(Xb0)[active])
        fr_a = (np.zeros(len(xsa), dtype=bool) if fresh is None else np.asarray(fresh, dtype=bool)[active])
        th_a = None if theta_ab is None else np.asarray(theta_ab, dtype=float).reshape(-1, 2)[active]
        ds, tvec = _objective_slip(xsa, xaa, xba, xs0, xa0, xb0, xia, na,
                                   theta=None if th_a is None else _foot_rotation(th_a, xia))
        # a new contact starts with no carried slip and counts only the part of this step after it touched
        we = np.where(fr_a, _entry_weight(xs0, xa0, xb0, br, gap[active], dhat), 1.0)
        ds = we * ds
        # J = [I, -(1-ξ)I, -ξI] (n_act, 2, 6); P = t⊗t (the 2D tangent projector)
        n_act = xsa.shape[0]
        eye = np.eye(2)
        I_b = np.broadcast_to(eye, (n_act, 2, 2))
        J = np.concatenate([I_b, -(1.0 - xia)[:, None, None] * I_b,
                            -xia[:, None, None] * I_b], axis=2)    # (n_act, 2, 6)
        JPJ = np.einsum('pki,pk,pl,plj->pij', J, tvec, tvec, J)
        X06 = np.concatenate([xs0, xa0, xb0], axis=-1)
        hcs = 1e-30
        if friction_kt is None:
            # "coulomb" (pressure-scaled): elastic slip u (a scalar along the edge tangent t, which rotates with
            # the edge), carried across steps and capped at ε: q = μλ_n u*/max(ε, |u*|), u* = u_n + Δs.
            ua = np.where(fr_a, 0.0, np.asarray(uel_prev, dtype=float).reshape(-1)[active])
            us = ua + ds
            uabs = np.abs(us)
            slide = uabs > eps
            lam = mu * lam_n / np.maximum(eps, uabs)
            R[active] += np.einsum('pki,pk->pi', J, (lam * us)[:, None] * tvec)
            if exact_friction_tangent:
                for j in range(6):
                    Xp = X6.astype(complex)
                    Xp[:, j] += 1j * hcs
                    Ka[:, :, j] += _coulomb_friction_force_cs(Xp, X06, br, dhat, kappa, mu, eps,
                                                              ua, fr_a, slide, th_a).imag / hcs
            else:                                        # stick: the spring on t; sliding: no stiffness along t
                Ka += np.where(slide, 0.0, we * lam)[:, None, None] * JPJ
            if return_uel:                                # the new committed elastic slip (capped at ε)
                uel_commit[active] = np.where(slide, eps * np.sign(us), us)
        else:
            # "coulomb_kt" (fixed stiffness, the default of the classes): the committed force (a scalar along t)
            # plus k_t·Δs, returned to |f| <= μλ_n. Same objective increment and entry weight as above.
            cap = mu * lam_n
            fp = np.where(fr_a, 0.0, np.asarray(ft_prev, dtype=float).reshape(-1)[active])
            ftr = fp + friction_kt * ds
            stick = np.abs(ftr) <= cap
            sgn = np.sign(ftr)
            ft = np.where(stick, ftr, cap * sgn)
            R[active] += np.einsum('pki,pk->pi', J, ft[:, None] * tvec)
            if exact_friction_tangent:
                for j in range(6):
                    Xp = X6.astype(complex)
                    Xp[:, j] += 1j * hcs
                    Ka[:, :, j] += _kt_friction_force_cs(Xp, X06, br, dhat, kappa, mu, friction_kt, fp, fr_a,
                                                         stick, sgn, th_a).imag / hcs
            else:                                        # stick: k_t along t; sliding: none along t
                Ka += np.where(stick, we * friction_kt, 0.0)[:, None, None] * JPJ
            if return_ft:
                ft_commit[active] = ft                        # the new committed friction force

    K[active] = Ka
    if return_ft:
        return R, K, active, ft_commit
    if return_uel:
        return R, K, active, uel_commit
    return R, K, active


def _cross2(u, v):
    """2D scalar cross product ``uₓ v_y − u_y vₓ`` (broadcasts on the last axis)."""
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _quadratic_roots(a, b, c, tiny):
    """Real roots of ``a α² + b α + c`` with the zero tests relative to ``tiny``."""
    if abs(a) <= tiny:
        return [-c / b] if abs(b) > tiny else []
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return []
    # Compute the larger root without cancellation, then recover the smaller
    # one from the product of roots. An early collision can be near zero.
    q = -0.5 * (b + np.copysign(np.sqrt(disc), b))
    return [q / a, c / q] if q != 0.0 else [0.0]


def _collinear_touch_roots(e0, de, r0, dr, tiny):
    """For a node moving on the line of a (moving) edge: the step fractions α at which it reaches an end of the
    segment, i.e. where ``r(α)·e(α) = 0`` (at ``a``) or ``r(α)·e(α) = e(α)·e(α)`` (at ``b``), with ``r = r0 + α dr``
    and ``e = e0 + α de``. A node already on the segment (gap 0) gives no root; the
    end-state check of ``max_step`` then decides."""
    L2 = float(e0 @ e0)
    if L2 > 0.0 and 0.0 <= float(r0 @ e0) / L2 <= 1.0:
        return []
    p0, p1, p2 = float(r0 @ e0), float(r0 @ de + dr @ e0), float(dr @ de)
    q0, q1, q2 = float(e0 @ e0), float(2.0 * (e0 @ de)), float(de @ de)
    return _quadratic_roots(p2, p1, p0, tiny) + _quadratic_roots(p2 - q2, p1 - q1, p0 - q0, tiny)


class DeformableBarrierContact2D:
    """**Node-to-segment** cubic-barrier contact between **deformable** bodies (2D, Stage 4).

    ACCURATE NAME (do not call this "ppf"): this is the *node-to-segment* contact model — each
    secondary node pairs with its **single closest edge**. It borrows ppf/IPC's cubic **barrier
    energy** (:func:`deformable_barrier_eval`), but the *pairing* is the classical node-to-segment
    scheme, NOT ppf's all-primitive barrier. The closest-edge choice can flip at a vertex and stall
    Newton. A node pressed against two faces that meet at a vertex feels one face at a time.

    The opt-in *all-primitive* mode (every nearby edge summed) was removed in December 2026: it
    doubled the force above every node, and the node-to-segment force is continuous at edge ends.

    The deformable analogue of :class:`RigidBarrierContact`: secondary nodes vs primary linear
    edges, the cubic barrier on the signed gap, plus a **point-edge CCD** step bound
    (:meth:`max_step`). Both bodies deform — the edge nodes are DOFs and feel the reaction. For two
    bodies, compose two of these (A-nodes vs B-edges *and* B-nodes vs A-edges); for several bodies pass
    ``body_id`` (a node then never pairs with an edge of its own body, so this gives no self-contact; 2D
    self-contact has no supported operator). Consistent (complex-step) tangent.

    ``dhat`` barrier band, ``kappa`` barrier stiffness (``λ_n = κ(d̂−d)²``; the mass stiffening was
    removed, passing ``mass`` raises), ``eta`` CCD safety fraction. The closest-edge
    search uses the uniform-hash broad phase :func:`candidate_pairs` (band d̂) and scans its
    candidates.

    Friction (``mu > 0``), classical Coulomb with the state carried across steps:

    * ``friction_law="coulomb_kt"`` (the default): the committed
      tangential force with the fixed stick stiffness ``friction_kt`` (force/length, required), returned to
      ``|q| ≤ μλ_n``. Conservative in stick, exact Coulomb ratio when sliding.
    * ``friction_law="coulomb"`` (by explicit name): the pressure-scaled law, elastic slip capped at
      ``friction_eps`` with stick stiffness ``μλ_n/ε``; a closed stick cycle with a normal-force
      change does net work, at most ``μΔN·ε/2`` per cycle.

    Both measure the objective slip relative to the material point of the edge. A new contact starts
    with zero carried state and a first-order estimate of its post-entry slip. The state transfers to
    an edge that shares a node (sign flipped when it runs the other way) and drops on an unrelated
    edge. Secondaries inside the band in the reference configuration count as in contact
    from the start. ``exact_friction_tangent`` (default: True with friction) gives the complex-step, unsymmetric tangent (direct solver); ``False`` the Gauss-Newton one.
    It is exact on the pair's six DOFs but holds the nodal rotations frozen, so it omits how the rotation at
    a shared node depends on the far node of the neighbouring edge. Newton reaches the same solution; the
    omitted term only slows it.
    :meth:`friction_state` / :meth:`set_friction_state` save and restore the state for restarts.

    ``freeze_pairing`` defaults to True with ``mu > 0`` and False otherwise. An in-band node
    takes its edge from the last committed geometry (initially the reference geometry).
    A frictional row can hand off to the current closest edge when its projection leaves
    the assigned segment or the gap leaves the band. Nodes entering during a Newton attempt
    freeze on their first in-band evaluation. Explicit frictionless freezing holds the
    assigned edge until commit.
    ``freeze_pairing=False`` selects the closest edge at each evaluation.

    The step bound counts a crossing of an edge's line only when the foot at the root lies on the
    segment: beyond a convex corner or a free end the line extension lies in free space. A path
    aimed at a corner node is caught by the end-state halvings of :meth:`max_step`.
    """

    def __init__(self, nodes_ref, secondary_nodes, primary_edges, *, dof_per_node,
                 comps=None, dhat=0.05, kappa=1.0e2, eta=0.9, mass=None,
                 mu=0.0, friction_eps=1.0e-4, friction_kt=None, friction_persistent=None,
                 body_id=None, freeze_pairing=None, exact_friction_tangent=None,
                 friction_law=None):
        if mass is not None:
            raise ValueError(MASS_REMOVED_MSG)
        if friction_persistent is not None:
            raise ValueError("friction_persistent was removed in December 2026: both friction laws carry their "
                             "state across steps; choose the law with friction_law")
        self.X = np.asarray(nodes_ref, dtype=float)
        self.sec = np.asarray(secondary_nodes, dtype=int)
        self.edges = np.asarray(primary_edges, dtype=int).reshape(-1, 2)
        # Per-node body id for MULTI-BODY / self-contact use: a node must not contact
        # any edge of its OWN body, not just its incident (1-ring) edges. Without it,
        # the closest non-incident edge can be a NON-ADJACENT edge of the same body,
        # whose signed line gap is negative (the node is on the body's interior side)
        # ⇒ the barrier reads a deep penetration ⇒ a spurious force at the rest state.
        # None ⇒ two-body mode (only incident exclusion).
        self.body = (None if body_id is None else np.asarray(body_id, dtype=int))
        self.dpn = int(dof_per_node)
        self.comps = (np.arange(2) if comps is None else np.asarray(comps, dtype=int))
        self.dhat = float(dhat)
        self.kappa = float(kappa)
        self.eta = float(eta)
        self.mass = None                                      # the mass stiffening was removed
        self.mu = float(mu)
        self.friction_eps = float(friction_eps)
        self.friction_law, self.friction_kt = _friction_law_choice(self.mu, friction_law, friction_kt,
                                                                   self.friction_eps)
        _check_barrier_inputs(self.dhat, self.kappa, self.mu, self.eta)
        # exact friction tangent: the default with friction (unsymmetric → direct solver);
        # False = the Gauss-Newton friction tangent. See deformable_barrier_eval.
        self.exact_friction_tangent = (self.mu > 0.0 if exact_friction_tangent is None
                                       else bool(exact_friction_tangent))
        # Keep the step-start edge when its projection is still valid. This
        # holds one side of a valley where both edges can have interior feet.
        self.freeze_pairing = (self.mu > 0.0 if freeze_pairing is None else bool(freeze_pairing))
        self._ft = np.zeros(len(self.sec))             # "coulomb_kt": committed force (scalar along t)
        self._uel = np.zeros(len(self.sec))            # "coulomb": committed elastic slip (scalar along t)
        self._ab_commit = np.full((len(self.sec), 2), -1, dtype=int)   # edge of each secondary at commit
        self._init_contact_edges_pending = True        # the reference contacts are recorded at first use
        # Step-start positions for friction and frozen-pairing checkpoints.
        self._x0 = self.X.copy()
        self._involved = np.unique(np.concatenate([self.sec, self.edges.ravel()]))
        self._frozen_topo = self._frozen_at(self.X)
        self._solve_frozen = None

    def _x(self, U, n):
        return self.X[n] + np.asarray(U, dtype=float)[n * self.dpn + self.comps]

    def _closest_edge(self, pos, v, edge_idxs=None):
        """Closest primary edge (by point-*segment* distance) to secondary ``xs`` (node id ``v``),
        excluding edges incident to ``v``. The broad phase supplies all edges within ``dhat``.
        For a candidate farther away, check the full surface before using its sign."""
        xs = pos[v]
        best = None
        idxs = range(len(self.edges)) if edge_idxs is None else edge_idxs
        same_body = (None if self.body is None else int(self.body[v]))
        for ei in idxs:
            a, b = self.edges[ei]
            if v == a or v == b:
                continue
            if same_body is not None and int(self.body[a]) == same_body:
                continue                                      # same-body: never self-contact
            x0, x1 = pos[a], pos[b]
            e = x1 - x0
            L2 = float(e @ e)
            if not L2 > 0.0:
                continue                                      # a collapsed edge is no contact feature
            xi = min(1.0, max(0.0, float((xs - x0) @ e) / L2))
            xm = x0 + xi * e
            dist = float(np.linalg.norm(xs - xm))
            if best is None or dist < best[0]:
                best = (dist, int(a), int(b))
        if (best is not None and best[0] > self.dhat and edge_idxs is not None
                and len(edge_idxs) < len(self.edges)):
            # The hash captured a box, but failed to certify the nearest
            # segment. Use the true nearest feature before signing the gap.
            edges = self.edges
            eligible = (edges[:, 0] != v) & (edges[:, 1] != v)
            if same_body is not None:
                eligible &= self.body[edges[:, 0]] != same_body
            edges = edges[eligible]
            ends = pos[edges]
            e = ends[:, 1] - ends[:, 0]
            L2 = (e * e).sum(1)
            keep = L2 > 0.0                                   # collapsed edges are no contact feature
            if not keep.any():
                return None
            edges, ends, e, L2 = edges[keep], ends[keep], e[keep], L2[keep]
            r = xs - ends[:, 0]
            foot = np.clip((r * e).sum(1) / L2, 0.0, 1.0)
            offsets = r - foot[:, None] * e
            return tuple(edges[np.argmin((offsets * offsets).sum(1))])
        return None if best is None else (best[1], best[2])

    def _positions_all(self, U):
        """Spatial positions of every node (n_node, dim) at displacement ``U``."""
        U = np.asarray(U, dtype=float)
        return self.X + U.reshape(len(self.X), self.dpn)[:, self.comps]

    def _nodal_rotations(self, U):
        """Rotation over the step (from the slip origin ``_x0`` to ``U``) of every node, as an angle: the circular
        mean of ``atan2(e0 × e, e0 · e)`` over the primary edges meeting at it (collapsed edges left
        out, 0 for a node on no edge). For a rigid motion every node gets the common angle."""
        x = self._positions_all(U)
        a, b = self.edges[:, 0], self.edges[:, 1]
        e, e0 = x[b] - x[a], self._x0[b] - self._x0[a]
        ok = ((e * e).sum(1) > 0.0) & ((e0 * e0).sum(1) > 0.0)
        th = np.arctan2(e0[:, 0] * e[:, 1] - e0[:, 1] * e[:, 0], (e0 * e).sum(1))
        S, C = np.zeros(len(self.X)), np.zeros(len(self.X))
        for idx in (a, b):
            np.add.at(S, idx[ok], np.sin(th[ok]))
            np.add.at(C, idx[ok], np.cos(th[ok]))
        return np.where((S != 0.0) | (C != 0.0), np.arctan2(S, C), 0.0)

    def _pair_topology(self, pos, *, use_step_pairing=True):
        """Node-to-edge rows ``(sec_index, v, a, b)`` in secondary order."""
        keep = {}
        admissions = None
        if use_step_pairing and self.freeze_pairing:
            admissions = self._solve_frozen
            keep = self._frozen_seed() if admissions is None else admissions
        if self.mu > 0.0:
            keep = {i: pairs for i, pairs in keep.items()
                    if self._in_band(pos, *pairs[0][1:], interior_only=True)}
        todo = [i for i in range(len(self.sec)) if i not in keep]
        cands = (candidate_pairs(pos, self.sec[todo], self.edges, self.dhat)
                 if todo else {})
        topo = []
        for i, v in enumerate(self.sec):
            if i in keep:
                topo.extend(keep[i])
                continue
            v = int(v)
            ce = cands.get(v)
            if ce is None:                                    # no edge within d̂ → inactive
                continue
            c = self._closest_edge(pos, v, edge_idxs=ce)
            if c is not None:
                row = (i, v, int(c[0]), int(c[1]))
                if admissions is not None and i not in admissions and self._in_band(pos, *row[1:]):
                    admissions[i] = [row]
                topo.append(row)
        return topo

    def _frozen_at(self, pos):
        if not self.freeze_pairing:
            return None
        return {p[0]: [p] for p in self._pair_topology(pos, use_step_pairing=False)
                if self._in_band(pos, *p[1:], signed=False)}

    def _frozen_seed(self):
        # Some callers clear the private map before retrying.
        if self._frozen_topo is None:
            self._frozen_topo = self._frozen_at(self._x0)
        return self._frozen_topo

    def _in_band(self, pos, v, a, b, *, interior_only=False, signed=True):
        """Test the signed segment gap, or the endpoint gap when allowed."""
        xs, xa, xb = pos[v], pos[a], pos[b]
        if np.array_equal(xa, xb):
            return False
        d, xi, *_ = _seg_kinematics(xs, xa, xb)
        if 0.0 <= xi <= 1.0:
            return (d if signed else abs(d)) < self.dhat
        return not interior_only and np.linalg.norm(xs - (xa if xi < 0.0 else xb)) < self.dhat

    def _pairs(self, U, *, use_step_pairing=True):
        """Per secondary node → (gdofs, Xs, Xa, Xb, theta_ab, Xs0, Xa0, Xb0, sec_index) for its closest edge.
        The ``*0`` arrays are the step-start positions (friction reference).

        **Broad phase (band = d̂):** the spatial-hash candidates include every edge within d̂
        (clamped point-segment distance) of a vertex, so for a node on the outside of the
        surface the closest-edge scan over the candidates gives the brute-force active set, in
        O(N) instead of O(N²). A pair is active when its gap is < d̂: the signed line gap with
        the foot on the edge, the distance to the nearer end node otherwise
        (:func:`deformable_barrier_eval`). A node penetrated deeper than d̂ is outside the
        candidate guarantee (the CCD step bound is what keeps nodes from getting there)."""
        pos = self._positions_all(U)
        topo = self._pair_topology(pos, use_step_pairing=use_step_pairing)
        gd, Xs, Xa, Xb, Xs0, Xa0, Xb0, seci = [], [], [], [], [], [], [], []
        for (i, v, a, b) in topo:
            gd.append(np.concatenate([v * self.dpn + self.comps,
                                      a * self.dpn + self.comps,
                                      b * self.dpn + self.comps]))
            Xs.append(pos[v]); Xa.append(pos[a]); Xb.append(pos[b])
            Xs0.append(self._x0[v]); Xa0.append(self._x0[a]); Xb0.append(self._x0[b])
            seci.append(i)                                    # the secondary index (carried friction state)
        if not gd:
            return None
        # 5th slot: the nodal rotations over the step at the
        # two edge nodes of each pair, for the friction slip (None without friction)
        theta_ab = None
        if self.mu > 0.0:
            th = self._nodal_rotations(U)
            ab = np.array([(a, b) for (_i, _v, a, b) in topo], dtype=int)
            theta_ab = th[ab]
        return (np.array(gd, dtype=int), np.array(Xs), np.array(Xa), np.array(Xb), theta_ab,
                np.array(Xs0), np.array(Xa0), np.array(Xb0), np.array(seci, dtype=int))

    def _pair_nodes(self, gd):
        c0 = int(self.comps[0])
        return (gd[:, 2] - c0) // self.dpn, (gd[:, 4] - c0) // self.dpn

    def _carried(self, p, state):
        """Carried friction state and freshness relative to the last commit.

        A secondary keeps its state on the committed edge or an adjacent edge, with a sign
        flip for an opposite orientation. A fresh contact starts from zero carried state
        and its slip is weighted by the time after entry.
        """
        gd, seci = p[0], p[8]
        a, b = self._pair_nodes(gd)
        prev = self._ab_commit[seci]
        same = (prev[:, 0] == a) & (prev[:, 1] == b)
        opposite = (prev[:, 0] == b) & (prev[:, 1] == a)      # the same edge, listed the other way
        reversed_ = ((prev[:, 0] == a) | (prev[:, 1] == b) | opposite) & ~same
        chained = (prev[:, 1] == a) | (prev[:, 0] == b)
        fresh = (prev[:, 0] < 0) | ~(same | reversed_ | chained)
        return state[seci] * np.where(reversed_, -1.0, 1.0), fresh

    def _record_reference_contacts(self):
        """Secondaries already in the band in the reference configuration are in contact from the start (zero
        carried state, not fresh): bodies that start touching have friction from the first step.

        The search runs with live pairing, so the frozen pairing of the step is neither read nor changed.
        Collapsed edges (zero length, e.g. a reference configuration with every node at the origin) are skipped by
        the closest-edge search."""
        self._init_contact_edges_pending = False
        if self.mu <= 0.0 or len(self.sec) == 0:
            return
        p = self._pairs(np.zeros(len(self.X) * self.dpn), use_step_pairing=False)
        if p is None:
            return
        _R, _K, act = deformable_barrier_eval(p[1], p[2], p[3], dhat=self.dhat, kappa=self.kappa)
        a, b = self._pair_nodes(p[0])
        self._ab_commit[p[8][act]] = np.stack([a[act], b[act]], axis=1)

    def _eval(self, p, want_ft=False):
        if self._init_contact_edges_pending:
            self._record_reference_contacts()
        gd, Xs, Xa, Xb, theta_ab, Xs0, Xa0, Xb0, seci = p
        fr = self.mu > 0.0
        coulomb = fr and self.friction_law == "coulomb"
        kt = fr and self.friction_law == "coulomb_kt"
        val, fresh = (self._carried(p, self._uel if coulomb else self._ft) if fr else (None, None))
        return deformable_barrier_eval(
            Xs, Xa, Xb, dhat=self.dhat, kappa=self.kappa, ft_prev=(val if kt else None),
            return_ft=(want_ft and kt), uel_prev=(val if coulomb else None),
            return_uel=(want_ft and coulomb), fresh=fresh,
            mu=self.mu, eps=self.friction_eps, friction_kt=self.friction_kt,
            exact_friction_tangent=self.exact_friction_tangent, theta_ab=theta_ab,
            Xs0=(Xs0 if fr else None), Xa0=(Xa0 if fr else None), Xb0=(Xb0 if fr else None))

    def residual(self, U, state, t, dt) -> Residual:
        p = self._pairs(U)
        if p is None:
            return Residual(np.array([], dtype=int), np.array([]))
        R, _K, active = self._eval(p)
        if not active.any():
            return Residual(np.array([], dtype=int), np.array([]))
        return Residual(p[0][active].ravel(), R[active].ravel())

    def tangent(self, U, state, t, dt) -> Tangent:
        p = self._pairs(U)
        if p is None:
            return Tangent(np.array([], dtype=int), np.array([], dtype=int), np.array([]))
        _R, K, active = self._eval(p)
        if not active.any():
            return Tangent(np.array([], dtype=int), np.array([], dtype=int), np.array([]))
        gda, Ka = p[0][active], K[active]
        na = gda.shape[0]
        rows = np.broadcast_to(gda[:, :, None], (na, 6, 6))
        cols = np.broadcast_to(gda[:, None, :], (na, 6, 6))
        return Tangent(rows.ravel(), cols.ravel(), Ka.ravel())

    def commit(self, U, state, t, dt):
        pos = self._positions_all(U) if self.mu > 0.0 or self.freeze_pairing else None
        frozen = self._frozen_at(pos)
        if self.mu > 0.0:                                     # advance the friction state
            # commit the friction state (elastic slip, or force for coulomb_kt) and each secondary's edge;
            # secondaries out of contact get zero and no edge (they start fresh next time)
            if self._init_contact_edges_pending:
                self._record_reference_contacts()
            p = self._pairs(U)
            new_state = np.zeros(len(self.sec))
            new_ab = np.full((len(self.sec), 2), -1, dtype=int)
            if p is not None:
                _R, _K, active, committed = self._eval(p, want_ft=True)
                seci = p[8]
                a, b = self._pair_nodes(p[0])
                new_state[seci] = committed
                new_ab[seci[active]] = np.stack([a[active], b[active]], axis=1)
            if self.friction_law == "coulomb":
                self._uel = new_state
            else:
                self._ft = new_state
            self._ab_commit = new_ab
        if pos is not None:
            self._x0[self._involved] = pos[self._involved]
        self._frozen_topo = frozen
        self._solve_frozen = None
        return state

    def step_state(self):
        """Open a Newton attempt and snapshot its pairing seed."""
        if not self.freeze_pairing:
            return None
        seed = self._frozen_seed()
        snapshot = {k: list(v) for k, v in seed.items()}
        self._solve_frozen = seed.copy()
        return snapshot

    def restore_step_state(self, state):
        self._solve_frozen = None
        self._frozen_topo = (None if state is None else {k: list(v) for k, v in state.items()})

    def friction_state(self):
        """The friction state carried between steps, for checkpoints: the friction ``law``, the slip origin ``x0``
        (positions at the last commit), the carried elastic slip ``uel`` or force ``ft``, and the edge of each
        secondary at the last commit. A restart of a frictional run restores it with :meth:`set_friction_state`;
        committing a new operator at the restart state instead counts the whole motion since the reference as one
        slip step. The contacts of the reference configuration are recorded first if no evaluation has done it yet."""
        if self._init_contact_edges_pending:
            self._record_reference_contacts()
        return dict(law=self.friction_law, x0=self._x0.copy(), uel=self._uel.copy(), ft=self._ft.copy(),
                    ab_commit=self._ab_commit.copy())

    def set_friction_state(self, st):
        """Restore a committed checkpoint and seed the pairing from its positions. The checkpoint must come from
        the same friction law and the same mesh, and contain finite numbers."""
        if st["law"] != self.friction_law:
            raise ValueError(f"friction state uses law {st['law']!r}, expected {self.friction_law!r}")
        restored = []
        for key, cur in (("x0", self._x0), ("uel", self._uel), ("ft", self._ft), ("ab_commit", self._ab_commit)):
            value = np.array(st[key], dtype=cur.dtype)
            if value.shape != cur.shape:
                raise ValueError(f"friction state '{key}' has shape {value.shape}, expected {cur.shape}")
            if not np.all(np.isfinite(np.asarray(st[key], dtype=float))):
                raise ValueError(f"friction state '{key}' contains a number that is not finite")
            if key == "ab_commit" and np.any((value < -1) | (value >= len(self.X))):
                raise ValueError("friction state 'ab_commit' contains an invalid node index")
            restored.append(value)
        frozen = self._frozen_at(restored[0])
        self._x0, self._uel, self._ft, self._ab_commit = restored
        self._init_contact_edges_pending = False
        self._frozen_topo = frozen
        self._solve_frozen = None

    def max_step(self, U, dU):
        """Point-edge CCD: largest ``α∈(0,1]`` so no secondary crosses *any* nearby edge along
        ``U+α dU``. The secondary is colinear with the (moving) edge when ``e(α) × r(α) = 0``,
        a quadratic ``Aα²+Bα+C`` (``e``, ``r`` linear in α). Take the smallest root in ``(0,1]``
        whose foot is on the segment, cap by ``eta``; then a bisection safety net re-checks the
        *true* signed gap stays positive (covers the rotating-normal geometry).

        **Broad phase, band = d̂ + 2·reach.** Unlike the active-set search (band d̂), CCD must catch
        an edge the secondary could *cross this step*, so the candidate band includes the per-step
        reach (``reach`` = max nodal displacement; relative approach ≤ 2·reach). Each secondary is
        CCD-checked against *all* its candidate edges (not just the closest — a correctness upgrade),
        and the safety net reuses the same candidate set (valid since nodes move ≤ reach for α≤1).
        A step or a position that is not finite gives 0."""
        dU = np.asarray(dU, dtype=float)
        if len(self._involved):
            du_inv = dU[self._involved[:, None] * self.dpn + self.comps[None, :]]
            if not (np.all(np.isfinite(du_inv)) and np.all(np.isfinite(self._positions_all(U)[self._involved]))):
                return 0.0
            reach = float(np.max(np.sqrt(np.sum(du_inv * du_inv, axis=-1))))
        else:
            reach = 0.0
        cands = candidate_pairs(self._positions_all(U), self.sec, self.edges,
                                self.dhat + 2.0 * reach)
        alpha = 1.0
        for v in self.sec:
            v = int(v)
            ce = cands.get(v)
            if ce is None:
                continue
            xs = self._x(U, v)
            dxs = dU[v * self.dpn + self.comps]
            for ei in ce:
                a, b = int(self.edges[ei][0]), int(self.edges[ei][1])
                if self.body is not None and self.body[v] == self.body[a]:
                    continue
                xa, xb = self._x(U, a), self._x(U, b)
                dxa = dU[a * self.dpn + self.comps]
                dxb = dU[b * self.dpn + self.comps]
                e0, de = xb - xa, dxb - dxa
                r0, dr = xs - xa, dxs - dxa
                root = self._first_crossing(_cross2(de, dr),
                                            _cross2(e0, dr) + _cross2(de, r0),
                                            _cross2(e0, r0), e0, de, r0, dr)
                if root is not None:
                    alpha = min(alpha, self.eta * root)
        for _ in range(30):                          # safety net: keep the TRUE gap > 0
            if not self._any_penetration(U + alpha * dU, cands):
                break
            alpha *= 0.5
        else:
            # still behind the surface after 30 halvings: no safe step along dU
            alpha = 0.0
        return max(alpha, 0.0)

    @staticmethod
    def _first_crossing(A, B, C, e0, de, r0, dr):
        """Smallest ``α∈(0,1]`` root of ``Aα²+Bα+C=0`` whose foot parameter
        ξ(α)∈[0, 1] (up to rounding).

        The zero tests are relative to the size of the cross products, ``S = (|e0|+|de|)(|r0|+|dr|)``, so the
        bound does not depend on the length scale. When all
        three coefficients vanish the node moves on the edge's own line, and the first touch is where it reaches an
        end of the segment."""
        S = (float(np.hypot(*e0)) + float(np.hypot(*de))) * (float(np.hypot(*r0)) + float(np.hypot(*dr)))
        tiny = 1e-12 * S
        if abs(A) <= tiny and abs(B) <= tiny and abs(C) <= tiny:
            roots = _collinear_touch_roots(e0, de, r0, dr, tiny)
        else:
            roots = _quadratic_roots(A, B, C, tiny)
        best = None
        for a in roots:
            # any crossing after the start counts: the current gap is positive, so a tiny root is a real crossing
            # of a large step; an exact zero root, a node on the edge's own line, stays excluded
            if a <= 0.0 or a > 1.0:
                continue
            e = e0 + a * de
            r = r0 + a * dr
            L2 = float(e @ e)
            if L2 <= 0.0:
                continue
            xi = float(r @ e) / L2
            # the margin keeps rounding from placing a crossing at a corner outside both of its edges
            if -1e-12 <= xi <= 1.0 + 1e-12 and (best is None or a < best):
                best = a
        return best

    def _any_penetration(self, U, cands):
        """True if any secondary is behind the primary surface at its closest feature: behind
        its closest edge when the closest point lies on that edge (d ≤ 0), or behind the summed
        outward normals of the two edges meeting at the closest node. A free end of an open
        surface (one edge) or a junction of three or more edges cannot be told inside from
        outside this way and counts as not penetrated.
        Reuses the broad-phase candidate set ``cands`` (the safety-net check, O(N)).
        Checking only the closest edge's line gap with the foot on the edge would miss a node
        inside a concave (L-shaped) corner, whose closest point is the corner node."""
        pos = self._positions_all(U)
        for v in self.sec:
            v = int(v)
            ce = cands.get(v)
            if ce is None:
                continue
            xs = pos[v]
            c = self._closest_edge(pos, v, edge_idxs=ce)
            if c is None:
                continue
            a, b = c
            d, xi, *_ = _seg_kinematics(xs, pos[a], pos[b])
            if 0.0 <= xi <= 1.0:
                if d <= 0.0:
                    return True
                continue
            corner = a if xi < 0.0 else b
            nv = self._node_normal(U, corner)
            if nv is not None and float((xs - pos[corner]) @ nv) <= 0.0:
                return True
        return False

    def _node_normal(self, U, node):
        """Sum of the outward unit normals of the two primary edges meeting at ``node``, or None
        unless exactly two meet there (a free end, or a junction where the sum is no test) and both have a
        length."""
        if getattr(self, "_node_edges", None) is None:     # node → incident edges, built once
            ne = {}
            for ei, (a, b) in enumerate(self.edges):
                ne.setdefault(int(a), []).append(ei)
                ne.setdefault(int(b), []).append(ei)
            self._node_edges = ne
        inc = self._node_edges.get(int(node), [])
        if len(inc) != 2:
            return None
        nsum = np.zeros(2)
        for ei in inc:
            e = self._x(U, int(self.edges[ei][1])) - self._x(U, int(self.edges[ei][0]))
            length = np.linalg.norm(e)
            if length == 0.0:                              # a collapsed edge has no side
                return None
            nsum += np.array([-e[1], e[0]]) / length
        return nsum
