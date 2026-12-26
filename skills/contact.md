# CoupFE contact and dynamics guide

Use this guide when changing contact operators, search, collision bounds,
friction state, or implicit dynamics. The mathematical background is in
[`docs/theory/contact_dynamics.md`](../docs/theory/contact_dynamics.md); the
authoritative implementation boundary is
[`docs/capabilities.md`](../docs/capabilities.md).

Contact examples are intentionally prominent in the public tree because they
exercise geometry, nonlinear solution, state, search, and solver integration
together. A passing example qualifies only the formulation and scale it states.

## Choose the formulation explicitly

| Need | Current path | Important boundary |
|---|---|---|
| Simple rigid contact | `RigidContact` penalty operator | Penetration is controlled by stiffness, not eliminated as a constraint. |
| Rigid barrier contact | `RigidBarrierContact` plus `max_step` | Requires a feasible start and a driver that honors the collision bound. |
| 2-D deformable penalty contact | `DeformableContact2D` | Pairing, orientation, and surface exclusions remain model responsibilities. |
| 2-D or 3-D deformable barrier contact | `DeformableBarrierContact2D` / `DeformableBarrierContact3D` | One contact carries at most `kappa * dhat**2`. Current end-to-end demonstrations use implicit dynamics; broad self-contact support is partial. |
| Coulomb friction on a barrier | `mu` and `friction_kt` (default law) | Stick is elastic with stiffness `friction_kt`, not exact. Start from `mu * lam_ref / eps`. |
| The same with a stiffness that follows the normal force | `friction_law="coulomb"` and `friction_eps` | A stick cycle with a changing normal force can create a little energy. |
| Moving rigid wall | `MovingHalfSpace` with `max_speed` or `max_acceleration` | The bound must be true for the whole motion. |
| Exact-stick research study | `SemismoothFrictionSolver` and the exact-stick examples | Small-scale, linear-bulk or lagged-normal scope; not the general distributed contact path. |

Penalty, barrier, and semismooth formulations are not
interchangeable. State the model used before comparing iteration counts,
penetration, slip, or reactions.

## Operator rules

1. Define the sign convention once. CoupFE assembles an energy-gradient-style
   residual; physical force is its negative. Derive normal signs from the
   stated gap and energy rather than intuition.
2. Separate discrete and smooth work. Determine active pairs, closest features,
   and stick/slip branches from the real iterate, then differentiate only the
   selected smooth branch.
3. Do not mutate committed friction state during residual, tangent, line-search,
   or complex-step evaluations. Commit after the caller accepts the step.
4. Treat state transfer across re-pairing as a physical operation. Turn the
   carried force with the surface, and test dissipation and reversal memory.
5. Expose `max_step(U, dU, ...)` for a barrier path. The bound must cover every
   motion applied before residual evaluation, including an inertial predictor
   or moving obstacle.

`newton_solve` and the dynamics drivers commit only a converged step. An operator
that keeps data for one solve, such as frozen pairs, should provide
`step_state()` and `restore_step_state(state)`, so that a failed attempt leaves
nothing behind.

## Search and geometry

Test broad phase and narrow phase separately.

- A broad phase must return a conservative superset of nearby candidates. Test
  it against brute force on small randomized and degenerate surfaces.
- A narrow phase must cover face interiors, edges, vertices, parallel or nearly
  parallel features, and zero-length/zero-area defensive cases.
- Self-contact needs incident-feature and same-body exclusions appropriate to
  the model. Excluding too much misses contact; excluding too little can add
  self-forces from adjacent primitives.
- Surface orientation affects signed gaps, normal direction, and reaction
  signs. Include reversed-orientation broken controls.
- Do not use Euclidean closest-point distance as a nonpenetration gate: it is
  unsigned and becomes positive again after a vertex crosses a face. Orient the
  deformed normal consistently with the reference facet, evaluate the signed
  normal separation, and include a synthetic below-face broken control.
- Live pairing can make Newton cycle at a concave corner, where two faces are
  equally close. Pairs are therefore frozen within a solve by default when there
  is friction. Consider the same without friction for aligned meshes. Frozen
  pairing changes the force evaluation only; the collision bound checks every
  feature.
- Give each separate body its own `body_id` in 2-D. Otherwise a node can pair
  with a non-adjacent edge of its own body.

The optional numba and LBVH implementations are accelerators, not separate
oracles. Keep a readable NumPy reference where practical and add parity tests
over representative and degenerate geometry before making an equivalence
claim.

## Collision bounds and feasibility

A barrier energy alone does not prove nonpenetration. The collision bound is
the feasibility mechanism, and it assumes the current configuration is already
valid. Test at least:

- a clearly separated pair, where the full step is allowed;
- an approaching pair, where the bound is strictly between zero and one;
- a receding pair;
- a curved or multi-feature case whose linear estimate needs a safety check;
- a distributed case where the limiting pair is not owned by rank zero; and
- an invalid starting gap, which should be diagnosed rather than silently
  presented as protected by CCD.

Bulk feasibility is separate. A collision-safe step can still invert an
element; finite-strain applications may need a determinant or strain bound as
well.

When a contact solve stops, use the reason table in
[`../docs/convergence.md`](../docs/convergence.md).

## Friction state and tangents

Test both laws in stick and in slip. The checks that find real errors are:

- the force after a given path does not depend on the number of steps;
- a held contact keeps its force when the motion stops;
- a rigid rotation of both bodies gives no slip and turns the carried force;
- a node that crosses to the next edge or face keeps its force;
- a contact that enters during a step counts only the slip after the touch (to first
  order: the error must go down with the step);
- with `"coulomb_kt"` a closed stick cycle does no net work, also when the normal force
  changes (with `"coulomb"` it can create up to `mu dN friction_eps / 2`), and a sliding cycle
  dissipates `4 mu N (A - s)` for amplitude `A` and elastic slip `s`; and
- the tangent matches finite differences in stick and in slip. The exact tangent
  is not symmetric during sliding.

`tests/test_friction_coulomb_2d.py` and `tests/test_friction_coulomb_3d.py`
contain these checks.

For a global Coulomb-cap claim, recover the tangential reaction from the
assembled interface result and compare that independent quantity with
``mu * total_normal_reaction``. Nodal weights used to distribute a global cap
must have the intended signed resultant; checking a function that simply
returns the target ``mu * P`` is circular. Also check force·slip work so an
absolute-value magnitude gate cannot conceal reversed friction.

Semismooth exact-stick examples are useful for studying stick/slip onset and
frozen-active-set derivatives. Their small-interface results should not be
generalized to large three-dimensional contact without a different scalable
interface solver.

## Dynamics and dynamic relaxation

The implicit backward-Euler path can regularize difficult contact transitions
and dissipate transients. That does not make every final frame quasistatic.

A dynamic-relaxation claim needs a staged load protocol:

1. ramp the load slowly relative to a computed structural timescale;
2. hold the load;
3. monitor kinetic energy, static residual, contact feasibility, and reaction;
4. repeat with a smaller time step or slower ramp; and
5. report the convergence criteria with the result.

Reject a state that merely looks settled. Damping and inertia must be small on
the stated force or energy scale at the sampling point.

## Distributed contact

Rigid analytical contact is node-local and can be assigned by DOF ownership.
Deformable contact couples surface entities across ranks; the current path
replicates surface positions, assigns each candidate pair to one owner,
assembles with global indices, and reduces the collision bound globally.

Every collective must be called on all ranks, even when one rank has no local
contact entity. Qualify the surface assembly, global minimum reduction, and
solution separately. The public MPI programs are rerunnable diagnostics; there
is no retained final-revision multi-rank record in this release.

See [`skills/distributed.md`](distributed.md) for environment and evidence
requirements.

## Analytic contact benchmarks

Match the continuum model before tuning the contact algorithm:

1. Write the implemented constitutive law and derive its infinitesimal tangent.
   Map `E` and `nu` to the coefficients that the kernel actually consumes;
   never infer physical bulk modulus from a property name alone.
2. Match dimensionality, indenter/body compliance, geometry, friction,
   boundary conditions, and the load definition used by the analytic oracle.
3. Resolve the expected contact patch with several elements and vary both mesh
   and domain size. A finite fixed block is not an elastic half-space merely
   because its force is near one Hertz point.
4. Vary penalty or barrier parameters separately from mesh/domain changes, and
   retain penetration, free-DOF residual, and action/reaction balance.
5. Define the observable before solving. Total reaction may be meaningful while
   the radius of every nominally active node remains quantized and unstable.
   Use a reaction-aware footprint extractor only after documenting its threshold
   and refinement behavior.

For a solver-backed figure, use the actual solved coordinates and fields. State
the deformation scale. Discrete nodal reactions may be shown as markers, but do
not label them as pressure, traction, or stress without a documented recovery
method and a convergence check for that recovered quantity.

## Validation ladder

Build contact evidence from small independent checks before an end-to-end
collision:

1. gap, closest-point, normal, and derivative checks;
2. residual/tangent consistency on a frozen branch;
3. action/reaction balance and orientation controls;
4. collision-bound checks;
5. analytic or independently derived limits such as Hertz or capstan relations,
   after matching the implemented material tangent and boundary assumptions;
6. mesh, domain, penalty, time-step, and extractor trends where they matter; and
7. an end-to-end example with explicit convergence and feasibility gates.

The public contact entries and their evidence are indexed in
[`examples/README.md`](../examples/README.md) and
[`examples/REFERENCES.md`](../examples/REFERENCES.md). Do not convert a
qualitative external comparison into a validation claim without the exact
model, data authority, run record, and extractor.

## Performance

Profile broad phase, narrow phase, element assembly, and linear solve
separately. Vectorized NumPy is often suitable for uniform node-local work;
compiled loops help branch-heavy feature geometry; sparse factorization can
still dominate both. Record hardware, software, solver settings, convergence,
and the input with any performance number.

The geometry, barrier, and friction work derived from ppf-contact-solver is credited
in [`NOTICE`](../NOTICE). Preserve that provenance when moving or translating
the relevant algorithms.
