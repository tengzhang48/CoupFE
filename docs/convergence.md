# When a solve does not converge

`newton_solve` and the dynamics drivers raise `NewtonFailure` when Newton stops
without converging. Nothing is accepted: displacements, contact pairs, friction,
and velocities keep the values of the step start. The residual in the message
belongs to the rejected attempt. It is not a load on the model.

Find out **where and why** the solve stopped before changing a setting. More
iterations or a smaller step can hide an error in the model or in the code.

## Read the reason first

| `reason` | What happened | Look at this first |
|---|---|---|
| `line_search` | No fraction of the Newton step reduced the residual. | Is the residual close to its limit (rounding), or does a contact switch between two features (pairing)? |
| `maxit` | The iterations ran out. | Does the residual fall slowly, jump up and down, or stay constant? |
| `ccd_blocked` | The collision bound allows no motion. | Is a gap already zero or negative? Is the barrier too weak for the load? |
| `prescribed_blocked` | A prescribed node cannot reach its target without crossing a surface. | The boundary conditions and the first contact position. |
| `nonfinite` | The residual or the Newton direction is not a finite number. | Inverted elements and material limits. |
| `linear_solve` | The linear solver failed. | Rigid-body motion, missing supports, or parts that contact alone should hold. |

## Find the place

The node with the largest force error and the contact that limits the motion can
be in different parts of the model. Check both:

```python
import numpy as np
from coupfe import NewtonFailure, newton_solve
from coupfe.assembly.assemble import assemble_residual

try:
    U, state, iterations = newton_solve(operators, U0, state, ndof, dirichlet, t=t, dt=dt)
except NewtonFailure as err:
    print(err.reason, err.info)
    R, _ = assemble_residual(operators, err.U, state, t, dt, ndof)
    R[list(dirichlet)] = 0.0                       # reactions are not errors
    for dof in np.argsort(-np.abs(R))[:6]:
        print("node", dof // dim, "component", dof % dim, "residual", R[dof])
```

For contact, also print the gap and the paired edge or face of that node, and the
value of `operator.max_step(U, dU)` for each contact operator. A bound far below
one names the contact that restricts the step.

## Common causes

**The load has no equilibrium.** Compare the load with the stiffness first. A
soft block with `rho g L / G` of order one deforms strongly under its own weight
and may collapse, and no solver setting changes that.

**The barrier is too weak.** One contact carries at most `kappa * dhat**2`. Above
that force the gap closes and the collision bound goes to zero. Choose `kappa` so
that the largest nodal force stays well below this value. A `kappa` far above the
stiffness of the bodies makes the system badly conditioned instead.

**A contact switches between two features.** With aligned meshes, a node can sit
exactly above the corner between two edges or faces. If its partner is chosen
again at every iteration, the force direction switches and Newton cycles without
progress. The residual then stays far above the rounding level while the
collision bound is one. Use `freeze_pairing=True` (2-D and 3-D), or
`pairing="freeze"` in 3-D. This is the default with friction.

The two blocks in `examples/mpi_smoke/distributed_dynamics_barrier.py` show it.
When the edge is chosen at every iteration, the serial solve stops in step 28
with `line_search` at `|R| = 6.3e-5`. The largest errors are equal and opposite, at
a contact node and at the vertex below it, and the collision bound is one. Moving
the nodes by `1e-9` changes the edge of that contact node and of no other. With
frozen pairs all 30 steps converge.

**The limit is below the rounding error.** The solve stops when
`|R| < rtol * |R0|` or `|R| < atol`. If the internal forces are large and cancel,
the residual cannot fall below their rounding error. It then settles at a constant
small value. In the axisymmetric inflation example with a bulk-to-shear ratio of
`1e4`, it settles at `2e-11`, so the default `atol` of `1e-14` cannot be met. A step that
starts in equilibrium has the same problem, because `|R0|` is already small. Set
`atol` a little above the level at which the residual settles, and keep it far
below the forces that matter. Do not raise it to accept a residual that is still
falling or that jumps.

**Friction converges slowly while contacts slide.** The approximate friction
tangent leaves out how the friction limit follows the normal force. Use
`exact_friction_tangent=True` with a direct solver for unsymmetric matrices. This is
the default for 2-D deformable barrier contact.

**A nearly incompressible solid stops at the first iteration of an increment.**
The first correction can raise the residual before Newton converges. Use
`line_search="admissible"`, and `predictor="tangent"` for prescribed
displacements.

**Barrier contact in a purely static solve.** The barrier has a negative
stiffness contribution in some directions. Use `solve_dynamics` with a large time
step, then hold the load until the motion has stopped.

**The step is too large.** `solve_dynamics` divides a failed step in halves, up to
`max_halvings` times, and `solve_dynamics_adaptive` changes its step. A smaller
step helps when contacts open and close quickly. If the solve still fails while
the step goes to zero, the cause is not the step: check the contact geometry, the
boundary conditions, and the tangent.

## Restart safely

- Start again from the last accepted state: displacement, velocity, prescribed
  motion, and the friction state (`friction_state`, `set_friction_state`).
  Displacement alone loses the motion and the friction history.
- Never continue from the iterate of a failed solve.
- Change one setting at a time and repeat the same step.
- Do not switch off the collision bound. The next accepted step could start with
  one body inside another.

## Check the recovered result

A converged step satisfies the equations of that step. It does not prove that the
answer is right.

1. Check that every signed gap is positive and that the contact forces balance the
   loads and the inertia.
2. Repeat from the same state with a smaller time step and compare the forces.
3. Repeat from an earlier state. Small differences can grow, and a force drop that
   disappears with another time step is not a result.
4. Repeat with another `kappa`, `dhat`, and `friction_kt`.

See also [`theory/contact_dynamics.md`](theory/contact_dynamics.md) for the
contact and friction laws, [`api.md`](api.md) for the arguments, and
[`../skills/contact.md`](../skills/contact.md) for the implementation rules.
