"""Compose serial operators into a global system and solve it with Newton.

The driver consumes the :class:`~coupfe.operators.base.Operator` contract, so
bulk element groups, contact, and loads can share the assembly path. Exact
affine constraints are applied through a separate algebraic transform. Linear
solves route through :func:`coupfe.assembly.factored.linear_solve`; distributed
drivers use their own PETSc assembly interfaces and have a narrower capability
boundary.
"""

from __future__ import annotations

import functools
import inspect
from dataclasses import dataclass
from typing import Any, Iterable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from coupfe.operators.base import Operator
from coupfe.operators.contact import MovingHalfSpace, RigidBarrierContact

from .factored import linear_solve


NEWTON_FAILURE_REASONS = (
    "maxit",               # iteration budget used up
    "line_search",         # no trial step was acceptable
    "ccd_blocked",         # no safe warm start or Newton increment
    "prescribed_blocked",  # prescribed motion could not reach its target without crossing a contact surface
    "nonfinite",           # non-finite residual or Newton direction
    "linear_solve",        # the linear solver raised or failed
)


@dataclass(frozen=True)
class NewtonSolveInfo:
    """Newton diagnostics: returned with ``return_info=True`` and attached to :class:`NewtonFailure`."""

    iterations: int
    converged: bool
    initial_residual: float
    final_residual: float
    failure: str | None = None    # one of NEWTON_FAILURE_REASONS, None when converged
    committed: bool = False       # whether the operators' state was committed


class NewtonFailure(RuntimeError):
    """Newton stopped without converging, and nothing was committed.

    ``reason`` is one of :data:`NEWTON_FAILURE_REASONS`; ``U`` is the last accepted (finite)
    iterate; ``info`` the :class:`NewtonSolveInfo`. A step driver catches this, keeps its
    step-start state (no operator was committed) and retries with a smaller step.
    """

    def __init__(self, reason, U, info):
        message = (f"Newton failed ({reason}) after {info.iterations} iterations: "
                   f"|R| {info.final_residual:.3e}, |R0| {info.initial_residual:.3e}")
        if reason in ("maxit", "line_search") and info.final_residual < 1e-6 * info.initial_residual:
            message += ("; if |R| has settled at the rounding level of the internal forces (common for "
                        "nearly incompressible or very stiff terms), raise atol above that level; "
                        "docs/convergence.md tells how to check this first")
        super().__init__(message)
        self.reason = reason
        self.U = U
        self.info = info


@functools.lru_cache(maxsize=None)
def _positional_capacity(fn):
    """How many positional arguments ``fn`` takes (``inf`` with ``*args``)."""
    n = 0
    for p in inspect.signature(fn).parameters.values():
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            return float("inf")
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            n += 1
    return n


def _call_max_step(op, U, dU, t, dt=None):
    """Call an operator's optional ``max_step`` with time and optional step size.

    The extended signature ``max_step(U, dU, t, dt)`` lets an operator CCD-bound a
    predictor jump that spans a physical time interval (e.g. a moving obstacle).  The
    Newton line search uses ``dt=None`` because the correction is evaluated at the fixed
    step end time ``t``.  The call is chosen from the method's signature: ``(U, dU, t, dt)``
    when ``dt`` is given and the method takes four positional arguments, else ``(U, dU, t)``
    when it takes three, else ``(U, dU)``; an error raised inside a bound is never swallowed.
    """
    ms = getattr(op, "max_step", None)
    if ms is None:
        return 1.0
    fn = getattr(ms, "__func__", ms)
    n = _positional_capacity(fn) - (1 if hasattr(ms, "__self__") else 0)
    if dt is not None and n >= 4:
        return float(ms(U, dU, t, dt))
    if n >= 3:
        return float(ms(U, dU, t))
    return float(ms(U, dU))


def _moving_barriers(operators):
    return [op for op in operators
            if isinstance(op, RigidBarrierContact) and isinstance(op.obs, MovingHalfSpace)]


def _blocked_start(U0):
    return NewtonFailure("ccd_blocked", U0, NewtonSolveInfo(
        iterations=0, converged=False, initial_residual=0.0, final_residual=np.inf, failure="ccd_blocked"))


def _step_bound(operators, U, dU, t, dt=None):
    """The tightest collision bound of all operators along ``dU``, in ``[0, 1]``. A bound that is not a
    number allows no step."""
    bounds = [_call_max_step(op, U, dU, t, dt) for op in operators]
    if np.any(np.isnan(bounds)):
        return 0.0
    return float(np.clip(min(bounds, default=1.0), 0.0, 1.0))


def assemble_residual(operators: Iterable[Operator], U, state, t, dt, ndof):
    """Sum every operator's residual contribution into the global vector."""
    R = np.zeros(ndof, dtype=U.dtype)
    trials = []
    for op in operators:
        c = op.residual(U, state, t, dt)
        np.add.at(R, c.gdofs, c.values)
        trials.append(c.state_trial)
    return R, trials


def assemble_tangent(operators: Iterable[Operator], U, state, t, dt, ndof):
    """Sum every operator's COO tangent into the global sparse matrix."""
    rows, cols, vals = [], [], []
    for op in operators:
        T = op.tangent(U, state, t, dt)
        rows.append(np.asarray(T.rows))
        cols.append(np.asarray(T.cols))
        vals.append(np.asarray(T.values))
    K = sp.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(ndof, ndof),
    ).tocsr()
    return K


def _apply_dirichlet(K, R, con):
    """Identity-row Dirichlet: constrained rows become e_g, R already zeroed."""
    K = K.tocsr()
    if len(con) == 0:
        return K, R
    keep = np.ones(K.shape[0])
    keep[con] = 0.0
    unit = np.zeros(K.shape[0])
    unit[con] = 1.0
    K = (sp.diags(keep) @ K + sp.diags(unit)).tocsr()
    K.eliminate_zeros()
    return K, R


def tangent_predictor(operators, U, state, ndof, dirichlet, *, t=1.0, dt=1.0):
    """Linearize a prescribed-value increment about the accepted state ``U``.

    Returns ``U + dU`` where ``dU`` carries the Dirichlet increment on the
    constrained DOFs and solves ``K(U) dU = -R(U)`` on the free DOFs. Starting
    Newton here avoids evaluating the residual at a state where only the
    prescribed nodes have moved; for quadratic elements that "jumped" state
    curves element edges next to the loaded boundary and can put the first
    iterate outside Newton's basin even for small increments.

    The increment follows the operators' collision bound: when a contact surface is in the way,
    the whole of it is scaled back. Without a usable linear solution ``U`` is returned, so the solve
    then starts as it does without a predictor.
    """
    U = np.asarray(U, dtype=float)
    con = np.array(sorted(dirichlet), dtype=int)
    delta = np.zeros(ndof)
    delta[con] = np.array([dirichlet[g] for g in con], dtype=float) - U[con]
    R, _ = assemble_residual(operators, U, state, t, dt, ndof)
    K = assemble_tangent(operators, U, state, t, dt, ndof)
    rhs = -(R + K @ delta)
    rhs[con] = 0.0
    K, rhs = _apply_dirichlet(K, rhs, con)
    try:
        dU = np.asarray(linear_solve(K, rhs)).reshape(-1)
    except MemoryError:
        raise
    except Exception:
        return U.copy()
    dU[con] = delta[con]
    if not np.all(np.isfinite(dU)):
        return U.copy()
    alpha = _step_bound(operators, U, dU, t)
    return U + (dU if alpha >= 1.0 else alpha * dU)


def _newton_solve_affine(
    operators,
    U0,
    state,
    ndof,
    dirichlet,
    constraints,
    *,
    t,
    dt,
    rtol,
    maxit,
    atol=1e-14,
    line_search="residual",
):
    """Newton-solve in the exact affine space ``U = P q + offset``.

    Operators continue to assemble and commit in full space.  Only the global
    residual, tangent, and Newton increment cross the mesh-agnostic transform.
    The prescribed values and offsets are inserted at the start, without a collision bound.
    Returns ``(U, iterations, failure, R0, rn)``.
    """

    from coupfe.constraints import compile_affine_constraints

    transform = compile_affine_constraints(
        ndof,
        constraints,
        dirichlet=dirichlet,
    )
    q = transform.reduce_guess(np.asarray(U0, dtype=float))
    U = transform.lift(q)
    if any(not op.is_separated(U, t) for op in _moving_barriers(operators)):
        raise _blocked_start(U0)

    def residual_norm(V):
        R_full, _ = assemble_residual(operators, V, state, t, dt, ndof)
        R = transform.restrict_residual(R_full)
        return R, float(np.linalg.norm(R))

    R0 = None
    for nit in range(1, maxit + 1):
        R, rn = residual_norm(U)
        if not np.isfinite(rn):
            return U, nit, "nonfinite", R0, rn
        if R0 is None:
            R0 = max(rn, 1e-300)
        if rn < rtol * R0 or rn < atol:
            return U, nit, None, R0, rn

        K_full = assemble_tangent(operators, U, state, t, dt, ndof)
        K = transform.reduce_tangent(K_full)
        try:
            dq = np.asarray(linear_solve(K, -R)).reshape(-1)
        except MemoryError:
            raise
        except Exception:
            return U, nit, "linear_solve", R0, rn
        if dq.shape != (transform.reduced_ndof,) or not np.all(np.isfinite(dq)):
            return U, nit, "nonfinite", R0, rn
        dU = transform.project_increment(dq)

        # Preserve the established time-aware CCD/max-step path.  Constraint
        # reduction changes coordinates, so each operator must see the lifted
        # full-space increment rather than dq.
        alpha = _step_bound(operators, U, dU, t)
        if alpha <= 0.0:
            return U, nit, "ccd_blocked", R0, rn

        for _ in range(26):
            trial_q = q + alpha * dq
            trial_U = transform.lift(trial_q)
            _Rt, rt = residual_norm(trial_U)
            if np.isfinite(rt) and (rt < rn or line_search == "admissible"):
                break
            alpha *= 0.5
        else:
            return U, nit, "line_search", R0, rn
        q, U = trial_q, trial_U

    _R, rn = residual_norm(U)                          # the status of the iterate actually returned
    if R0 is None:
        R0 = max(rn, 1e-300)
    return U, maxit, None if (rn < rtol * R0 or rn < atol) else "maxit", R0, rn


def _newton_solve_dirichlet(
    operators,
    U0,
    state,
    ndof,
    dirichlet,
    *,
    t,
    dt,
    rtol,
    maxit,
    atol=1e-14,
    line_search="residual",
):
    """Newton loop with Dirichlet elimination; returns ``(U, iterations, failure, R0, rn)``."""
    U = np.asarray(U0, dtype=float).copy()
    con = np.array(sorted(dirichlet), dtype=int)
    bc = np.array([dirichlet[g] for g in con], dtype=float)
    is_con = np.zeros(ndof, dtype=bool)
    is_con[con] = True

    def residual_norm(V):
        R, _ = assemble_residual(operators, V, state, t, dt, ndof)
        R[is_con] = 0.0
        return R, float(np.linalg.norm(R))

    def move_prescribed(V):
        """Move the constrained DOFs toward ``bc`` under the collision bound."""
        dV = np.zeros_like(V)
        dV[con] = bc - V[con]
        if not np.any(dV[con]):
            return V, True, 1.0
        a = _step_bound(operators, V, dV, t)
        if a >= 1.0:
            V = V.copy()
            V[con] = bc
            return V, True, 1.0
        return V + a * dV, False, a

    # Prescribed values move at the start, and again each time the free DOFs reach
    # equilibrium short of them (load stepping inside the solve).
    U, bc_met, _ = move_prescribed(U)
    if any(not op.is_separated(U, t) for op in _moving_barriers(operators)):
        raise _blocked_start(U0)

    R0 = None
    for nit in range(1, maxit + 1):
        R, rn = residual_norm(U)
        if not np.isfinite(rn):
            return U, nit, "nonfinite", R0, rn
        if R0 is None:
            R0 = max(rn, 1e-300)
        if rn < rtol * R0 or rn < atol:
            if bc_met:
                return U, nit, None, R0, rn
            # try from this equilibrium: the free DOFs may have cleared the way since the last move
            V, bc_met, bc_frac = move_prescribed(U)
            if not bc_met and bc_frac <= 1e-12:
                return U, nit, "prescribed_blocked", R0, rn
            U = V
            continue
        K = assemble_tangent(operators, U, state, t, dt, ndof)
        K, R = _apply_dirichlet(K, R, con)
        try:
            dU = np.asarray(linear_solve(K, -R)).reshape(-1)
        except MemoryError:
            raise
        except Exception:
            return U, nit, "linear_solve", R0, rn
        if not np.all(np.isfinite(dU)):
            return U, nit, "nonfinite", R0, rn
        # Step bound (CCD): an operator may cap the step length — e.g. barrier contact,
        # so the line search never steps a node through the obstacle. Start at the tightest
        # bound across operators, then backtrack.
        alpha = _step_bound(operators, U, dU, t)
        if alpha <= 0.0:
            return U, nit, "ccd_blocked", R0, rn
        # Backtracking line search: a full finite-strain Newton step from a
        # distorted state (e.g. a prescribed boundary displacement while the
        # interior is still zero) can overshoot into element inversion.
        # Guarded neo-Hookean kernels return NaN for det(F) <= 0. Damp alpha
        # until the residual is finite and (for the default "residual"
        # search) decreasing. A rejected step is never applied.
        for _ in range(26):
            _Rt, rt = residual_norm(U + alpha * dU)
            if np.isfinite(rt) and (rt < rn or line_search == "admissible"):
                break
            alpha *= 0.5
        else:
            return U, nit, "line_search", R0, rn
        U = U + alpha * dU

    _R, rn = residual_norm(U)                          # the status of the iterate actually returned
    if R0 is None:
        R0 = max(rn, 1e-300)
    if not np.isfinite(rn):
        failure = "nonfinite"
    else:
        failure = None if bc_met and (rn < rtol * R0 or rn < atol) else "maxit"
    return U, maxit, failure, R0, rn


def _save_step_states(operators):
    """``[(op, op.step_state())]`` for every operator that keeps per-step state."""
    return [(op, op.step_state()) for op in operators if hasattr(op, "step_state")]


def _restore_step_states(saved):
    for op, st in saved:
        op.restore_step_state(st)


def newton_solve(operators, U0, state, ndof, dirichlet, *, t=1.0, dt=1.0,
                 rtol=1e-9, maxit=60, constraints=None, atol=1e-14,
                 line_search="residual", predictor=None, on_failure="raise",
                 return_info=False):
    """Newton solve composing any operators, with Dirichlet elimination.

    Parameters
    ----------
    operators : list of Operator
    U0 : initial guess (ndof,)
    state : committed state (any object the operators understand)
    dirichlet : dict {global_dof: value}
    constraints : iterable of ConstraintRelation, optional
        Exact scalar affine relations at the current load/time.  Dirichlet and
        affine equations are compiled into ``U=Pq+offset`` and the nonlinear
        solve runs in ``q``.  Applications remain responsible for constructing
        relations from their mesh/domain semantics.
    atol : float
        Absolute residual-norm tolerance, used together with ``rtol * R0``.
    line_search : {"residual", "admissible"}
        ``"residual"`` (default) halves the step until the residual norm is
        finite and decreases. ``"admissible"`` keeps the full (step-bounded)
        Newton step unless the trial residual is non-finite, for example an
        inverted element. Nearly incompressible solids often need it: their
        first correction of an increment can raise the residual norm by orders
        of magnitude before quadratic convergence, and a residual-decrease
        search then stalls.
    predictor : {None, "tangent"}
        ``"tangent"`` starts from :func:`tangent_predictor` instead of
        ``U0`` with the prescribed values inserted (under the same
        collision bound). Not available with ``constraints``.
    on_failure : {"raise", "return"}
        What happens when Newton stops without converging. ``"raise"``
        (default) raises :class:`NewtonFailure`. ``"return"`` returns the last
        accepted iterate; the caller must then check ``info.converged``.
        Operators are committed only on convergence, in both cases.
    return_info : bool
        Append a :class:`NewtonSolveInfo` to the returned tuple.

    Returns ``(U, new_state, n_iters)``, with ``info`` as a fourth value for
    ``return_info=True``.

    A non-finite direction, a failed line search or a zero collision bound
    stops the loop without applying the step. Prescribed values move under the
    operators' collision bound (``max_step``): the constrained DOFs move as far
    toward their targets as the bound allows, and the solve converges only once
    they are there. (With ``constraints`` they are inserted at the start.) A
    moving rigid barrier needs a positive gap at the Newton start at ``t``.

    Operators may define ``step_state()`` and ``restore_step_state(state)``.
    The first opens a Newton attempt (for example, it freezes contacts that
    enter during the solve) and returns the state to restore if the solve ends
    uncommitted, so a retry starts from the step start.
    """
    if line_search not in ("residual", "admissible"):
        raise ValueError("line_search must be 'residual' or 'admissible'")
    if predictor not in (None, "tangent"):
        raise ValueError("predictor must be None or 'tangent'")
    if predictor is not None and constraints is not None:
        raise ValueError("the tangent predictor is not available with affine constraints")
    if on_failure not in ("raise", "return"):
        raise ValueError("on_failure must be 'raise' or 'return'")
    if not (np.isfinite(atol) and atol >= 0.0):
        raise ValueError("atol must be finite and non-negative")
    kw = dict(t=t, dt=dt, rtol=rtol, maxit=maxit, atol=atol, line_search=line_search)
    saved = _save_step_states(operators)
    committed = False
    try:
        if predictor == "tangent":
            U0 = tangent_predictor(operators, U0, state, ndof, dirichlet, t=t, dt=dt)
        if constraints is not None:
            U, nit, failure, R0, rn = _newton_solve_affine(
                operators, U0, state, ndof, dirichlet, constraints, **kw)
        else:
            U, nit, failure, R0, rn = _newton_solve_dirichlet(
                operators, U0, state, ndof, dirichlet, **kw)
        new_state = state
        if failure is None:
            new_state = [op.commit(U, state, t, dt) for op in operators]
            committed = True
    except NewtonFailure as exc:                       # a blocked start
        if on_failure == "raise":
            raise
        U, new_state, nit, info = exc.U, state, 0, exc.info
        return (U, new_state, nit, info) if return_info else (U, new_state, nit)
    finally:
        if not committed:
            _restore_step_states(saved)
    info = NewtonSolveInfo(
        iterations=int(nit), converged=failure is None,
        initial_residual=float(0.0 if R0 is None else R0), final_residual=float(rn),
        failure=failure, committed=committed)
    if failure is not None and on_failure == "raise":
        raise NewtonFailure(failure, U, info)
    return (U, new_state, nit, info) if return_info else (U, new_state, nit)


def solve_increments(
    operators,
    U0,
    ndof,
    dirichlet,
    *,
    n_steps=4,
    constraints=None,
    **newton_kw,
):
    """Ramp the Dirichlet BCs over ``n_steps`` load increments, warm-started.

    A finite-strain load applied in a single Newton solve from a zero interior
    usually falls outside Newton's basin (the first tangent can be indefinite → the
    step overshoots → an element inverts → a guarded kernel returns NaN). Incremental
    loading with warm-start is the standard remedy. Returns ``(U, total_iters)``.

    A static ``constraints`` iterable describes target relations: their affine
    offsets are ramped with the same load fraction while coefficients remain
    fixed.  For a non-proportional schedule, pass a callable ``fraction ->
    relations``; its returned offsets are used as current values.

    This passes ``state=None`` each increment and is therefore intended for
    history-free operators (for example, hyperelastic operators). It does not
    carry path-dependent state between increments. An increment that does not
    converge raises :class:`NewtonFailure`.
    """
    if newton_kw.get("on_failure", "raise") != "raise":
        raise ValueError("solve_increments takes on_failure='raise'")
    U = np.asarray(U0, dtype=float).copy()
    total = 0
    target_constraints = (
        None
        if constraints is None or callable(constraints)
        else tuple(constraints)
    )
    if target_constraints is not None:
        from coupfe.constraints import ConstraintRelation

        if not all(
            isinstance(relation, ConstraintRelation)
            for relation in target_constraints
        ):
            raise TypeError(
                "constraints must contain ConstraintRelation objects"
            )
    for k in range(1, n_steps + 1):
        fraction = k / n_steps
        dk = {g: v * fraction for g, v in dirichlet.items()}
        if callable(constraints):
            current_constraints = constraints(fraction)
        elif target_constraints is None:
            current_constraints = None
        else:
            current_constraints = tuple(
                relation.scaled_offset(fraction)
                for relation in target_constraints
            )
        U, _, nit = newton_solve(
            operators,
            U,
            None,
            ndof,
            dk,
            constraints=current_constraints,
            **newton_kw,
        )[:3]
        total += nit
    return U, total


def _be_step(operators, U_prev, ndof, dirichlet, t, dt, newton_kw):
    """One backward-Euler step ending at ``t``: CCD-bounded inertial predictor, then Newton.
    Raises :class:`NewtonFailure` with nothing committed. Returns ``(U, iterations, info)``."""
    bc = dirichlet(t) if callable(dirichlet) else dict(dirichlet)
    # warm-start from the inertial predictor of any inertia operator present
    U_pred = U_prev
    for op in operators:
        if hasattr(op, "predictor"):
            U_pred = np.asarray(op.predictor(dt), dtype=float)
            break
    # CCD-bound the PREDICTOR jump too — not just the Newton increment. A fast inertial
    # predictor û = u_prev + dt·v_prev can teleport a node straight through a barrier band
    # (dt·v > gap) before Newton ever runs; bounding it from the last accepted state with
    # the same max_step keeps the warm start penetration-free. (No-op when separated → α=1.)
    dU_pred = U_pred - U_prev
    alpha = _step_bound(operators, U_prev, dU_pred, t, dt)
    dU_try = alpha * dU_pred
    moving = _moving_barriers(operators)
    if moving and alpha < 1.0:
        # The bound scales displacement and elapsed time together. The scaled displacement
        # must be swept again over the full physical step before Newton can use it with the
        # wall at t.
        if any(op.max_step(U_prev, dU_try, t, dt) < 1.0 for op in moving):
            dU_try = np.zeros_like(dU_try)
            if any(op.max_step(U_prev, dU_try, t, dt) < 1.0 for op in moving):
                raise _blocked_start(U_prev)
    kw = dict(newton_kw, on_failure="raise", return_info=True)
    U, _, nit, info = newton_solve(operators, U_prev + dU_try, None, ndof, bc, t=t, dt=dt, **kw)
    return U, nit, info


def solve_dynamics(
    operators,
    U0,
    ndof,
    dirichlet,
    *,
    dt,
    n_steps,
    t0=0.0,
    max_halvings=3,
    constraints=None,
    **newton_kw,
):
    """Implicit **backward-Euler** dynamics. ``operators`` must include an
    :class:`~coupfe.operators.inertia.InertiaOperator` (its ``commit`` advances velocity); the
    element/contact/load operators compose unchanged. ``dirichlet`` is a dict (static BCs) or a
    callable ``t -> {dof: value}`` (time-varying). Returns ``(U, info)``.

    Each step Newton-solves ``M/dt²(u−û) + F_int(u) + F_contact(u) − F_ext = 0`` for ``u``,
    warm-started from the inertial predictor ``û``. Backward-Euler is dissipative *on purpose*:
    its numerical damping regularizes non-smooth contact, and — with the load held — it doubles
    as **dynamic relaxation** to a quasistatic equilibrium.

    Time runs from ``t0`` (pass the current time when calling once per step). A step with a
    blocked predictor or a failed Newton is retried as two half steps, recursively up to
    ``max_halvings`` levels, so every step still covers its full ``dt``; a failed attempt
    commits nothing. When the smallest sub-step also fails, :class:`NewtonFailure` is raised
    with ``t_reached`` and ``U_reached`` attached (the state committed up to that time).
    ``info["sub_steps"]`` counts the halvings and ``info["step_info"]`` holds a
    :class:`NewtonSolveInfo` for every accepted (sub-)step.

    Exact affine constraints are deliberately unsupported here: a correct
    dynamics path must project the inertial predictor, velocity/history, and
    any time-varying affine offset consistently.
    """
    if constraints is not None:
        raise NotImplementedError(
            "affine constraints are not supported by solve_dynamics; "
            "a constraint-projected inertial/state update is required"
        )
    if newton_kw.get("on_failure", "raise") != "raise":
        raise ValueError("solve_dynamics takes on_failure='raise'")

    U = np.asarray(U0, dtype=float).copy()
    stats = {"total_newton": 0, "sub_steps": 0, "step_info": []}

    def advance(U, t_start, h, depth):
        try:
            U, nit, info = _be_step(operators, U, ndof, dirichlet, t_start + h, h, newton_kw)
            stats["total_newton"] += nit
            stats["step_info"].append(info)
            return U
        except NewtonFailure as exc:
            if depth >= max_halvings:
                exc.t_reached, exc.U_reached = t_start, U
                raise
        stats["sub_steps"] += 1
        U = advance(U, t_start, 0.5 * h, depth + 1)
        return advance(U, t_start + 0.5 * h, 0.5 * h, depth + 1)

    for step in range(n_steps):
        U = advance(U, t0 + step * dt, dt, 0)
    return U, {"steps": n_steps, "t": t0 + n_steps * dt, **stats}


def solve_dynamics_adaptive(operators, U0, ndof, dirichlet, *, t_end, dt_init,
                            dt_min=None, dt_max=None, growth=1.2, cut=0.5,
                            maxit=None, constraints=None, **newton_kw):
    """Adaptive-timestep implicit backward-Euler dynamics.

    Same operator contract as :func:`solve_dynamics`, but the step size is chosen
    on the fly: it is **cut** when Newton does not converge (or the CCD bound
    collapses) and **grown** when convergence is easy. This is the dynamics
    analogue of the quasistatic adaptive load stepping in
    ``examples/ring_compress/reproduce.py``, and it is the key to making hard
    contact/impact stable without hand-tuning ``dt``.

    Parameters
    ----------
    t_end : float
        Target physical time. The solver steps until ``t >= t_end``.
    dt_init : float
        Initial attempted step size.
    dt_min : float, optional
        Minimum allowable step; abort if a step would shrink below this.
        Default ``dt_init / 1e6``.
    dt_max : float, optional
        Largest allowable step. Default ``dt_init``.
    growth : float
        Multiplier on a successful step.
    cut : float
        Multiplier on a failed step.
    maxit : int, optional
        Newton-iteration threshold for step acceptance (defaults to the
        ``maxit`` passed in ``newton_kw``).

    Returns
    -------
    (U, info)
        ``info`` contains ``steps``, ``t``, ``total_newton``, ``n_cuts``,
        ``n_grows``, ``dt_init``, ``dt_min``, ``dt_max``.
    """
    if constraints is not None:
        raise NotImplementedError(
            "affine constraints are not supported by "
            "solve_dynamics_adaptive; a constraint-projected "
            "inertial/state update is required"
        )
    if newton_kw.get("on_failure", "raise") != "raise":
        raise ValueError("solve_dynamics_adaptive takes on_failure='raise'")

    U = np.asarray(U0, dtype=float).copy()
    if dt_min is None:
        dt_min = dt_init / 1.0e6
    if dt_max is None:
        dt_max = dt_init
    if maxit is None:
        maxit = newton_kw.get("maxit", 60)
    t = 0.0
    step = 0
    total = 0
    n_cuts = 0
    n_grows = 0
    dt = float(dt_init)
    dt_min = float(dt_min)
    dt_max = float(dt_max)

    while t < t_end - 1e-14:
        dt_try = min(dt, t_end - t)
        step += 1
        t_try = t + dt_try
        # A failed Newton commits nothing (the operators keep the step-start
        # state), so the retry below needs no rollback.
        try:
            U_new, nit, _ = _be_step(operators, U, ndof, dirichlet, t_try, dt_try,
                                     dict(newton_kw, maxit=maxit))
            failed = not np.all(np.isfinite(U_new))
        except (RuntimeError, ArithmeticError, np.linalg.LinAlgError):
            # NewtonFailure, or an operator refusing the step size
            failed = True

        if failed:
            dt *= cut
            n_cuts += 1
            if dt < dt_min:
                raise RuntimeError(
                    f"adaptive dynamics: step collapsed below dt_min={dt_min} "
                    f"at t={t:.6g}"
                )
            step -= 1
            continue

        # accept step
        U = U_new
        t = min(t_try, t_end)
        total += nit
        if dt * growth <= dt_max and dt_try == dt:
            dt *= growth
            n_grows += 1
        else:
            dt = min(dt, dt_max)

    return U, {
        "steps": step,
        "t": t,
        "total_newton": total,
        "n_cuts": n_cuts,
        "n_grows": n_grows,
        "dt_init": dt_init,
        "dt_min": dt_min,
        "dt_max": dt_max,
    }
