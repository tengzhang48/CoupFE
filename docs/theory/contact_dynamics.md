# Theory: contact, friction, and implicit dynamics

This page summarizes the formulations implemented in CoupFE. The operational
guide is [`../../skills/contact.md`](../../skills/contact.md), the exact support
boundary is [`../capabilities.md`](../capabilities.md), and upstream adaptation
credits are recorded in [`../../NOTICE`](../../NOTICE).

Notation: `u` is the global displacement vector, `R(u)` is the assembled
residual, and `K = ∂R/∂u` is its tangent. CoupFE uses an energy-gradient
sign convention, so physical force is `-R`. For a rigid obstacle, `g(x)` is the
signed gap (`g > 0` when separated) and `n = ∂g/∂x` is the outward normal.

## Operator and tangent boundary

Bulk elements, contact, inertia, and loads compose through the same
`(residual, tangent, commit)` operator interface. Their tangents need not be
constructed the same way.

For an analytic residual, complex step can provide

```text
K_ij = Im(R_i(u + i h e_j)) / h.
```

It avoids subtraction cancellation when the entire perturbed path preserves
the imaginary component. Absolute values, real casts, branch changes, search,
and active-set decisions require special treatment. Contact code may instead
use an explicit analytic, Gauss–Newton, or semismooth tangent. When complex step
is used on a piecewise-smooth contact branch, select the discrete branch from
the real iterate and hold it fixed during differentiation.

## Penalty normal contact

For penetration `g < 0`, a quadratic penalty energy is

```text
Pi_c = 1/2 k g^2,
R_c  = k g n,
K_c  = k n ⊗ n + k g ∂n/∂u.
```

The active set is selected from the real iterate. Penalty contact is simple and
allows a small penetration whose size depends on stiffness, load, mesh, and
conditioning. It is not an exact constraint.

## Incremental penalty–Coulomb friction

The return-map path uses a tangential stick spring and a Coulomb cap. With
`P_t = I - n ⊗ n` and tangential increment `Delta s`,

```text
f_t^trial = P_t f_t^committed + k_t Delta s,
cap       = mu |f_n|.
```

The update is

```text
stick: |f_t^trial| <= cap  ->  f_t = f_t^trial
slip:  |f_t^trial| >  cap  ->  f_t = cap f_t^trial / |f_t^trial|.
```

The stick/slip branch is frozen while its tangent is evaluated. The resulting
tangent can be nonsymmetric because normal and tangential responses are
coupled. The committed tangential force is path-dependent state. Re-pairing a
finite-sliding contact therefore also requires an explicit rule for rotating or
transferring that state.

The interface separates evaluation and commit. The serial and distributed
drivers commit only after a converged solve; a custom driver must do the same.

## Coulomb friction on the barrier

The barrier contacts (rigid, 2-D and 3-D) use the same classical law: an elastic
stick that is carried from step to step and returned to the Coulomb cone. With
`lambda_n` the barrier's normal force, `P = I - n ⊗ n`, `ds` the slip of the
step, and `Q` the rotation of the surface over the step, two laws are available.
The default, `"coulomb_kt"`, carries the tangential force `q`:

```text
q_trial = P (Q q_committed + k_t ds)
stick: |q_trial| <= mu lambda_n  ->  q = q_trial
slip:  |q_trial| >  mu lambda_n  ->  q = mu lambda_n q_trial / |q_trial|.
```

The law `"coulomb"` carries the elastic slip `u` instead. Its stick stiffness
follows the normal force, so a stuck contact changes its force when `lambda_n`
changes:

```text
u_trial = P (Q u_committed + ds)
stick: |u_trial| <= eps  ->  u = u_trial
slip:  |u_trial| >  eps  ->  u = eps u_trial / |u_trial|
q = (mu lambda_n / eps) u.
```

| `friction_law` | Stick stiffness | Carried state | Property |
|---|---|---|---|
| `"coulomb_kt"` (default) | the fixed value `k_t = friction_kt` | tangential force | a closed stick cycle does no net work, also when the normal force changes |
| `"coulomb"` | `mu lambda_n / eps`, with `eps = friction_eps` | elastic slip | the slip at the onset of sliding is always `friction_eps`; a stick cycle in which the normal force changes by `dN` can create up to `mu dN friction_eps / 2` |

The default law requires `friction_kt` with `mu > 0`; the law `"coulomb"` does not
take it. A useful starting value is
`mu * lam_ref / eps`, with `lam_ref` a typical normal force of one contact and
`eps` an elastic slip that is small compared with the sliding of interest.

Four details decide whether the force is right:

- **The state is committed with the step.** The force depends on the path, not on
  the number of steps. A held contact keeps its force when the motion stops.
- **The slip between deformable bodies is objective.** `Q` comes from the nodal
  rotations at the contact point (2-D, and vertex–face in 3-D) or from the pair of
  edges (edge–edge). A rigid rotation of both bodies produces no slip and turns the
  carried force with the surface. Nodal rotations are averaged linearly, so `Q`
  is a rotation only up to the square of their difference: for nodes that turn by
  5 degrees to either side, lengths are 0.4 % too short. A rigid obstacle does not
  turn: there the carried state is projected onto the new tangent plane.
- **A new contact starts at the touch.** In the step in which the gap goes from
  `g0 > dhat` to `g < dhat`, only the fraction `(dhat - g)/(g0 - g)` of the
  tangential motion counts as slip. This is a first-order estimate. On a curved path
  its error in that step can be as large as the friction force. A node that comes from
  the side onto a rigid strip (`half_width`) counts no slip in its first step.
  Use small steps when a contact starts.
- **State crosses to the neighbour.** When a node slides from one edge or face to
  an adjacent one, the carried state goes with it. After lift-off, or on a
  surface that is not adjacent, the contact is new. In 3-D, two new edge pairs next to
  the same earlier pair both start from its force. Each stays within its own Coulomb
  limit, but their sum can be too large until the contact has moved by about its
  elastic slip.

The exact derivative of this law is not symmetric while a contact slides,
because the friction force follows the normal force. With `"coulomb"`, and where the
surface turns, it is not symmetric in stick either. The 2-D deformable contact
uses it by default, and the 3-D contact offers it as
`exact_friction_tangent=True`; both leave out how the nodal rotations depend on the
displacements. The 3-D default and the rigid barrier use a symmetric Gauss–Newton
approximation. These choices change the Newton path but not the converged force.

An earlier per-step smoothed law measured slip from the start of each step and
carried no state. A held contact then lost its force, and the force depended on
the step size. It was removed.

The cubic barrier and the collision geometry are adapted from
ppf-contact-solver, whose Apache-2.0 source lineage is identified in
[`NOTICE`](../../NOTICE). The corresponding software and method-paper
citations, including Ryoichi Ando's cubic-barrier paper (DOI
[`10.1145/3687908`](https://doi.org/10.1145/3687908)) and Li et al.'s
Incremental Potential Contact paper (DOI
[`10.1145/3386569.3392425`](https://doi.org/10.1145/3386569.3392425)), are in
[`CREDITS.md`](../../CREDITS.md). CoupFE adapts selected algorithms rather than
claiming backend identity.

## Pairing within a step

A node near a concave corner can be equally close to two faces. If the closest
face is chosen again at every Newton iteration, the contact force can switch
between two directions and Newton can cycle. With friction the default is
therefore frozen pairing (`pairing="freeze"` in 3-D, `freeze_pairing=True` in
2-D): a node keeps its feature for the whole solve, and a node that enters
during the solve keeps the first feature it meets. Pairs are chosen again at the
commit. With friction, a node that has left the range of its feature takes the
closest one at once. Edge–edge pairs in 3-D are not frozen: every pair in the band
acts.

Without friction the default is live pairing; choose frozen pairing when aligned
meshes make Newton cycle. A frozen pair without friction stays until the commit, also
when the node has slid past the end of its feature. Keep the sliding per step below the
element size, and compare with live pairing. The collision bound always checks
every feature.

## Cubic barrier and collision bound

Inside an activation band `d < dhat`, the cubic energy used by the barrier path
is

```text
B(d)   = kappa/3 (dhat - d)^3,
B'(d)  = -kappa (dhat - d)^2,
B''(d) = 2 kappa (dhat - d).
```

Unlike a logarithmic barrier, this polynomial energy remains finite at zero
distance. One contact can carry at most `kappa dhat^2`. For the rigid barrier with
`ppf_norm=True` the energy is multiplied by `2/dhat`, `kappa` is a stiffness, and the
limit is `2 kappa dhat`; only this form takes `elastic_op`, which adds the stiffness of the
body to `kappa`. Choose `kappa` so that
the expected nodal force is well below this capacity; beyond it the gap
collapses, the collision bound returns zero and the step fails. The energy alone
does not enforce nonpenetration.

Feasibility comes from `max_step(u, du)`, which limits an approaching update.
For a flat obstacle, a linear estimate is

```text
g(alpha) = g0 + alpha (Delta x . n),
alpha <= eta [-g0 / (Delta x . n)]
```

when `Delta x . n < 0`, with safety factor `eta < 1`. Curved and deformable
features use additional closest-feature and conservative-advancement checks. The
bound is relative to the size of the motion and to `dhat`, so it does not depend
on the length unit. When no positive step is safe it returns zero, and the solve
reports `ccd_blocked`.

A moving rigid wall (`MovingHalfSpace`) is evaluated at the time of each call,
and its friction uses the slip relative to the wall. Over a time step the
collision bound has to cover the wall's whole motion between two times. Sampling
a user function can miss a short excursion, so the wall needs a bound on its
trajectory: `max_speed` or `max_acceleration`. Without one, a time-swept bound
raises. A speed does not tell whether the wall comes closer or moves away, so
`max_acceleration` gives the better bound for a wall that moves smoothly.

A collision-bound claim requires all of the following:

- the starting configuration is feasible, with a positive gap at every pair (in
  3-D a pair that starts in touch allows no motion);
- every relevant candidate pair is included;
- the bound covers predictors, moving obstacles, and Newton corrections; and
- the chosen driver honors the returned global minimum.

If any condition is absent, the barrier should not be described as an
unconditional nonpenetration guarantee. Bulk element inversion is a separate
feasibility problem.

## Implicit dynamics and relaxation

The backward-Euler driver solves, per step,

```text
R(u) = M/dt^2 (u - u_hat)
     + F_int(u) + F_contact(u) - F_ext = 0,
u_hat = u_prev + dt v_prev,
v     = (u - u_prev) / dt.
```

Optional mass-proportional damping adds a term proportional to
`M (u - u_prev) / dt`. Inertia and damping can regularize difficult contact
transitions, which is why the shipped deformable-barrier demonstrations use
implicit dynamics. This is an implementation choice and not a theorem that a
quasistatic contact solve cannot work.

Dynamic relaxation is a claim about a protocol, not just an integrator. Ramp
the load relative to a computed structural timescale, hold it, and sample only
after kinetic energy, inertial/damping forces, the static residual, and the
quantity of interest satisfy stated tolerances. Repeat with a smaller time step
or slower ramp before calling the state quasistatic.

A Newton solve that does not converge raises `NewtonFailure` and commits nothing:
contact, friction, and inertia keep the state of the step start.
`solve_dynamics` then divides the step in halves (up to `max_halvings` times),
and `solve_dynamics_adaptive` cuts its step.

## Three-dimensional deformable contact

Three-dimensional surface contact uses two primitive families:

- vertex–face, based on point–triangle closest distance; and
- edge–edge, for contacts not represented by a vertex–face pair.

Closest-point weights map each primitive contribution to its nodal stencil. The
cubic-barrier residual uses the closest-distance gradient, while additive
continuous collision detection supplies a safe-step estimate. These geometry
and collision algorithms were adapted from ppf-contact-solver and modified for
CoupFE; see `NOTICE`.

The broad phase constructs conservative AABB candidates. An optional numba
LBVH implementation is available, with a uniform-grid fallback. NumPy and
numba implementations require explicit parity tests before an equivalence or
performance claim.

`DeformableBarrierContact3D` combines vertex–face and edge–edge contributions,
both with the friction law above. Exact vertex/edge coincidences
can be represented by more than one primitive stream and may double-count a
contribution; this is a documented limitation rather than a general
deduplication guarantee. The distance has no sign. The collision bound, not the
force, keeps a node on its side.

## Evidence boundary

Primitive derivative tests, serial/numba agreement, and serial/rank agreement
check implementation properties. They do not independently validate a contact
model or external benchmark. Use the analytic and example-specific evidence in
[`../../examples/REFERENCES.md`](../../examples/REFERENCES.md), and keep penalty,
barrier, and semismooth claims separate.
