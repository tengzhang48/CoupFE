"""Two blocks with matching interface meshes, pressed and slid: Newton converges and the interface reaches the
Coulomb cap.

With matching meshes every contact node sits on a vertex of the other surface and keeps passing vertices while it
slides, so its pairing switches between the two edges at each vertex. The slip uses the nodal rotations interpolated
at the foot, so it does not jump there. This fixture checks that the default pairing converges and reaches the
Coulomb cap at every recorded step in gross sliding, including vertex crossings.
"""
import numpy as np
import pytest

try:
    from coupfe import InertiaOperator, NeoHookean, solve_dynamics
    from coupfe.materials import _build
    from coupfe.mesh import KernelMeshView
    from coupfe.model import _structured_quad_mesh
    from coupfe.operators.contact import DeformableBarrierContact2D, deformable_barrier_eval
    from coupfe.operators.element_group import ElementGroup
    from coupfe.operators.inertia import lumped_mass
    from coupfe.runtime.compiled_element import CompiledElement
    _HAVE = True
except Exception:                                     # pragma: no cover
    _HAVE = False

MU, DHAT, KAPPA = 0.3, 0.01, 1.0e5
NX, NY, H = 8, 2, 0.25                                # 8 elements across: interface nodes every 0.125


def _aligned_blocks(gap0=0.006):
    nb, eb = _structured_quad_mesh(NX, NY, 1.0, H)
    nt, et = _structured_quad_mesh(NX, NY, 1.0, H)
    nt = nt + np.array([0.0, H + gap0])               # same x positions: the interface nodes face vertices
    nodes = np.vstack([nb, nt])
    elems = np.vstack([eb, et + len(nb)])
    tol = 1e-9
    rows = {name: np.nonzero(np.abs(nodes[:, 1] - y) < tol)[0]
            for name, y in (("b_bot", 0.0), ("b_top", H), ("t_bot", H + gap0), ("t_top", 2 * H + gap0))}
    return nodes, elems, rows


def _edges(nodes, ids, body_below):
    order = ids[np.argsort(nodes[ids, 0])]
    e = np.c_[order[:-1], order[1:]]                  # +x: the body on -n = below
    return e if body_below else e[:, ::-1]


@pytest.mark.skipif(not _HAVE, reason="imports unavailable")
def test_aligned_blocks_slide_with_newton_converging_and_friction_at_the_cap():
    nodes, elems, rows = _aligned_blocks()
    view = KernelMeshView(nodes, elems, dof_per_node=2)
    try:
        mat = NeoHookean(40.0, 100.0)
        elem = CompiledElement(_build(mat._for, mat._module), props=mat.props, dof_per_node=2, n_svars=0,
                               mcrd=2, n_elem=view.n_elem)
    except Exception:
        pytest.skip("neo-Hookean kernel toolchain unavailable")
    grp = ElementGroup.from_view(view, elem, comps=(0, 1))
    M = lumped_mass(nodes, elems, density=1.0e-6, dof_per_node=2, comps=(0, 1))   # quasi-static (dt = 1)
    inertia = InertiaOperator(M, view.ndof)
    lam_ref = 0.5                                      # about the normal force per interface node, N
    kt = MU * lam_ref / 1.0e-4                         # k_t = mu*lam_ref/eps, eps = 1e-4 (the default law)
    kw = dict(dof_per_node=2, comps=(0, 1), dhat=DHAT, kappa=KAPPA, mu=MU, friction_kt=kt)
    c1 = DeformableBarrierContact2D(nodes, rows["t_bot"], _edges(nodes, rows["b_top"], True), **kw)
    c2 = DeformableBarrierContact2D(nodes, rows["b_top"], _edges(nodes, rows["t_bot"], False), **kw)
    press, slide, n_press, n_slide = 0.004, 0.3125, 10, 25          # slide 2.5 node spacings

    def bc(t):
        out = {int(d): 0.0 for nd in rows["b_bot"] for d in (2 * nd, 2 * nd + 1)}
        dy = -press * min(1.0, t / n_press)
        dx = slide * min(1.0, max(0.0, (t - n_press) / n_slide))
        for nd in rows["t_top"]:
            out[int(2 * nd)], out[int(2 * nd + 1)] = dx, dy
        return out

    U = np.zeros(view.ndof)
    newton, ratios = [], []
    for k in range(1, n_press + n_slide + 1):
        U, info = solve_dynamics([grp, inertia, c1, c2], U, view.ndof, bc, dt=1.0, n_steps=1, t0=k - 1.0,
                                 max_halvings=0, rtol=1e-9, atol=1e-10, maxit=40)
        newton.append(info["total_newton"])
        if k > n_press + 4:                            # gross sliding: the contact force on the top block
            R = np.zeros(view.ndof)
            N = np.zeros(view.ndof)
            for c in (c1, c2):                         # both passes act on the top block's bottom row
                r = c.residual(U, None, 0.0, 1.0)
                np.add.at(R, r.gdofs, r.values)
                p = c._pairs(U)
                if p is not None:
                    rn, _, _ = deformable_barrier_eval(*p[1:4], dhat=DHAT, kappa=KAPPA)
                    np.add.at(N, p[0], rn)
            total = R.reshape(-1, 2)[rows["t_bot"]].sum(axis=0)
            normal = N.reshape(-1, 2)[rows["t_bot"]].sum(axis=0)
            fx, fy = total
            ratios.append(abs(fx) / abs(fy))
            # Inclined normals contribute to fx, especially at vertex crossings.
            load = np.linalg.norm(normal)
            assert load > 0.0, f"step {k}: no normal force"
            assert np.linalg.norm(total - normal) / load == pytest.approx(MU, rel=0.03), f"step {k}"
    assert max(newton) <= 15, newton                   # every step converged (maxit 40)
    # Keep the original global reaction check as well as the resolved Coulomb check above.
    assert np.mean(ratios) == pytest.approx(MU, rel=0.03), ratios
