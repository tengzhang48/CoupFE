# CoupFE capability status

This matrix describes the current public source. It distinguishes a shipped
implementation from a qualified use case and avoids inferring distributed
coverage from serial coverage.

Legend: **yes** = implemented with public tests or a clearly scoped public
example; **partial** = implementation exists with a stated limitation;
**no** = not implemented in the current public API.

> The serial public suite exercises the shipped source. MPI programs are
> included under `examples/mpi_smoke/`, but this release does not publish a
> retained final-revision multi-rank qualification record. No retained
> large-scale benchmark or release-grade scaling record is published.

## Solve and state

| Capability | Serial | Distributed (MPI) |
|---|---|---|
| Operator composition and sparse assembly | **yes** | **partial** — dedicated distributed drivers, not the generic serial `Operator` loop |
| Load-stepped Newton with line search | **yes** | **partial** — history-free, single-field driver |
| Implicit backward-Euler dynamics | **yes** | **partial** — node-local inertia plus the documented force/contact hooks |
| Path-dependent element state and accepted-step commit | **partial** — `newton_solve` and the dynamics drivers commit only after convergence and raise `NewtonFailure` otherwise; `solve_increments` is history-free | **partial** — contact state is committed only after convergence; no element state |
| Coupled/multifield forms | **partial** — public codegen examples and a FieldSplit helper; evidence is formulation-specific | **partial** — preconditioning utility exists, but the generic distributed driver is single-field |
| Exact affine reduction `U = Pq + U0` | **yes** for quasistatic `newton_solve` and `solve_increments` | **no** |
| Affine constraints in fixed/adaptive dynamics | **no** — rejected explicitly | **no** |
| Sparse linear-solver policy | **partial** — automatic selection covers direct backends; Krylov/FieldSplit paths are explicit opt-ins | **partial** — solver choices depend on the PETSc build and driver |

## Contact

| Capability | Serial | Distributed (MPI) |
|---|---|---|
| Rigid penalty contact | **yes**, 2-D and 3-D obstacles | **partial** — node-local rigid path in `solve_distributed` |
| Return-map Coulomb friction on rigid penalty contact | **yes** | **partial** — node-local rigid path |
| Rigid cubic barrier and collision step bound | **yes**, including walls that move with a stated speed or acceleration bound | **no** |
| Deformable 2-D penalty contact | **yes** | **partial** — deformable specification in the quasistatic driver |
| Deformable 2-D cubic barrier | **yes** | **partial** — dynamics path with surface replication |
| Deformable 3-D vertex-face and edge-edge barrier contact | **yes**; public 3-D block examples are tested | **partial** — cross-rank implementation exists, without a retained final-revision MPI record |
| Coulomb friction with a carried state on barrier contact | **yes**, rigid, 2-D and 3-D; fixed or pressure-scaled stick stiffness | **partial** — deformable dynamics path, 2-D and 3-D |
| Restart of a frictional run (`friction_state`, `set_friction_state`) | **yes** for the deformable 2-D and 3-D barrier contacts | **no** |
| Semismooth exact-stick friction | **partial** — small-scale linear-bulk research solver with lagged normal data | **no** general distributed solver |
| Self-contact | **partial** — 2-D penalty and a focused 3-D barrier operator; no qualified public 3-D end-to-end workflow | **no** |
| Broad phase | **yes** — spatial hash in 2-D and optional numba LBVH/grid paths in 3-D | **partial** — replicated-surface strategy |
| GPU contact | **no** | **no** |

The contact implementations cover different mathematical models. A passing
penalty, barrier, or semismooth example does not qualify the other
families. The barrier contacts hold a stick with a finite stick stiffness;
exact-stick studies are intentionally separate from that path.

## Native elements and external source export

Native compiled elements are the element path used by CoupFE solves. The UEL
and UMAT entries below describe source emitted for external Abaqus/Standard
interfaces. CoupFE retains a narrow in-process UEL adapter for focused
normal-static implementation-parity checks; it does not provide a general
Abaqus procedure host and does not host or call UMATs.

| Capability | Status |
|---|---|
| Python declaration to native compiled-element source | **yes**, with narrower geometry coverage than the Abaqus/Standard UEL source-export generator |
| Native compiled-element execution | **yes** through the documented f2py ABI used by serial and scoped distributed callers |
| Native residual-only evaluation | **yes** — standard and F-bar generators emit an R-only twin; runtime and serial/distributed callers expose explicit joint/split selection |
| Abaqus/Standard UEL source export | **yes** for the element/formulation combinations exposed by `coupfe.codegen` |
| In-process UEL compatibility adapter | **partial** — one normal-static joint-call path for focused parity checks; it does not emulate Abaqus procedure sequencing |
| Abaqus/Standard UMAT source export | **yes**; four public material-point/source-generation examples cover Neo-Hookean, Ogden, small-strain J2, and standard-linear-solid viscoelasticity |
| CoupFE UMAT hosting or invocation | **no** |
| Deterministic regeneration and generated-source compilation | **yes** for the examples whose tests state that scope |
| Named state schema and tensor history | **yes** in the compiled-element/codegen path |
| F-bar generation | **partial** — implemented for supported native and external source targets; no general no-locking or inversion-robustness claim |
| Element-local condensed pressure | **partial**, shipped as research examples rather than a default formulation |
| Mixed and coupled paper-form declarations | **partial**, with example-specific implementation checks rather than broad model validation |
| Native geometry families | **partial** — the native standalone ABI is primarily Quad4-oriented; the axisymmetric configurations add Quad8/Quad8R/Tri3/Tri6 native kernels |
| Abaqus/Standard UEL source-export geometry families | **partial** — public examples exercise Quad4, Quad8/Quad8R, Tet4, Hex8, and selected mixed layouts; coverage differs by formulation |

Neo-Hookean kernels return all-NaN residuals and tangents for `J <= 0`
at any Gauss point (or `Jbar <= 0` for F-bar). Inverted elements are outside
the material domain; Newton must backtrack or reduce the load increment.

Native/Abaqus-interface export parity, reference assembly, and tangent
consistency establish implementation properties. They do not independently
validate a constitutive model, benchmark interpretation, or parameter set.

## Axisymmetric elements and boundary operators

| Capability | Serial | Distributed (MPI) |
|---|---|---|
| Generated axisymmetric elements (`coupfe.codegen`, native backend) | **yes** — `quad4_axi`, `quad8_axi`, `quad8r_axi`, `tri3_axi`, `tri6_axi` configurations: hoop stretch `F_tt = 1 + u_r/r`, ring weight `2 pi r` and hoop residual/tangent terms for the `standard` route (including mixed u–p WeakForms with continuous corner pressure, e.g. Quad8/Quad4 and Tri6/Tri3) and `fbar_mechanics` on `quad4_axi`. Gated by patch, tangent, uniaxial, thick-shell inflation and broken-control tests; see `examples/axisymmetric_locking` | **partial** — the generated kernels are ordinary native elements; no retained distributed axisymmetric run |
| Axisymmetric Abaqus UEL export and `local_pressure` | **no** — rejected explicitly | **no** |
| Plane Tri3/Tri6 configurations (`tri3`, `tri6`) | **partial** — generated from the same templates; exercised only through the axisymmetric tests | **no** |
| Mixed per-node DOF layouts in `ElementGroup` | **yes** — explicit `dof_map` (`mixed_dof_map` builds the corner/mid-side layout) | **no** |
| Axisymmetric cavity pressure (`AxisymmetricCavity`) | **yes** — one global pressure unknown acting as a consistent follower load; prescribed (pressure control) or closed by a barotropic fluid law (`FluidLaw`, volume control) | **no** |
| Axisymmetric frictionless contact (`AxisymmetricContact`) | **partial** — node-to-segment with ring-area-weighted penalty and augmented-Lagrangian (Uzawa) multipliers updated by the caller; optional frozen pairing with hysteretic re-pairing; one pass per operator. It passes the contact patch test for conforming interfaces only; no friction | **no** |
| Newton globalization for nearly incompressible solids | **yes** — opt-in `line_search="admissible"` and `predictor="tangent"` on `newton_solve` (and `tangent_predictor`); defaults are unchanged | **no** |

## Mesh and interoperability

| Capability | Status |
|---|---|
| Neutral in-memory mesh bridge | **yes** — `KernelMeshView` carries one homogeneous fixed-width cell block, named node/element sets, and geometry classification |
| Structured Quad4 generation and uniform refinement | **yes** |
| Analytic re-embedding | **partial** — `Circle`, `Sphere`, and `Plane` are the supplied geometry backends |
| Positive-Jacobian check | **partial** — current check is for supported 2-D geometry, not a general 3-D quality metric |
| Deterministic owned/ghost partitioning | **yes** for regular meshes |
| General graph partitioning or adaptive refinement | **no** |
| General Gmsh, CAD, DMPlex, `meshio`, VTU, XDMF, Exodus, or CGNS adapter | **no** in core |
| General Abaqus `.inp` importer | **no**; examples contain only narrow, explicitly scoped readers/scaffolds |
| Mixed cell blocks and facet topology in `KernelMeshView` | **no** |

Applications own authoritative geometry, mesh-tool integration, physical
labels, periodic matching, file-format semantics, and external-solver job
integration and execution. Core consumes the compact array contracts after that
translation.

## Evidence and maturity limits

- Examples labeled **READY** are supported only for the role stated in
  [`examples/REFERENCES.md`](../examples/REFERENCES.md).
- Examples labeled **RESEARCH** demonstrate an implemented path but are not a
  general validation or production-support claim.
- External-solver parity is claimed only when the input, environment, result,
  and redistribution authority are documented. Several workflows therefore
  require user-supplied data and make no bundled comparison claim.
- There is no retained large-scale benchmark, hardware-qualified scaling
  record, GPU backend, or broad real-device validation suite.
- CoupFE is early-stage research software; external adoption has not yet been
  documented by this project.

High-level future priorities are in [`roadmap.md`](roadmap.md). They are not
current capabilities.
