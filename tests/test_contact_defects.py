"""Edge-edge pairs at the ridges of a fixed surface, and vertex-face distances of obtuse triangles."""

import itertools

import numpy as np
import pytest

from coupfe.operators import contact3d as c3


def triangle_reference(p, tri):
    """Independent constrained least-squares reference over all simplex faces.

    Enumerate vertices, segments and the face; SVD solves each affine problem,
    rather than reusing the production projection or feature classifier.
    """
    candidates = []
    for size in (1, 2, 3):
        for ids in itertools.combinations(range(3), size):
            base = tri[ids[0]]
            if size == 1:
                candidates.append(base)
                continue
            basis = (tri[list(ids[1:])] - base).T
            weights, _, rank, _ = np.linalg.lstsq(basis, p - base, rcond=None)
            if rank < size - 1:
                continue
            bary = np.r_[1.0 - weights.sum(), weights]
            if bary.min() >= 0.0:
                candidates.append(base + basis @ weights)
    return min(candidates, key=lambda q: np.linalg.norm(p - q))


def triangle_cases():
    rng = np.random.default_rng(290_1026)
    yield np.array([.5, -1., 0.]), np.array([[0., 0., 0.], [1., 0., 0.], [2., .1, 0.]])
    for i in range(450):
        tri = rng.normal(size=(3, 3))
        if i % 3 == 0:                   # deliberately obtuse / near-degenerate
            tri[2] = tri[0] + 2.0 * (tri[1] - tri[0]) + 10.**(-1 - i % 12) * rng.normal(size=3)
        if i % 31 == 0:
            tri[2] = tri[1]              # repeated vertices
        if i % 73 == 0:
            tri[:] = tri[0]             # collapsed triangle
        yield rng.normal(size=3), tri
    # Interior projections onto very thin triangles (including below Gram precision).
    for height in (1.e-4, 1.e-8, 1.e-12, 0.):
        tri = np.array([[0., 0., 0.], [1., 0., 0.], [2., height, 0.]])
        yield np.array([.7, .2 * height, .3]), tri


@pytest.mark.parametrize('backend', ['numpy', 'numba'])
def test_point_triangle_exact_randomized(backend):
    coeff = c3.point_triangle_coeff_unclassified
    if backend == 'numba':
        pytest.importorskip('numba')
        from coupfe.operators.contact3d_numba import _pt_coeff_unclassified
        coeff = _pt_coeff_unclassified
    for p, tri in triangle_cases():
        w = np.asarray(coeff(p, *tri))
        assert np.isfinite(w).all() and w.min() >= 0.
        np.testing.assert_allclose(w.sum(), 1., atol=2.e-15)
        ref = triangle_reference(p, tri)
        np.testing.assert_allclose(np.linalg.norm(p - w @ tri), np.linalg.norm(p - ref),
                                   rtol=2.e-11, atol=2.e-12)
        # The exact tangent must freeze the very same feature as the residual.
        branch = c3.vf_branch(p, *tri)
        wb = c3._vf_weights_on_branch(np.r_[p, tri.ravel()], branch)
        np.testing.assert_allclose(wb @ tri, w @ tri, rtol=2.e-10, atol=2.e-11)
        if backend == 'numba':
            from coupfe.operators.contact3d_numba import _vf_branch_nb
            kind, i, j = _vf_branch_nb(p, *tri)
            other = kind, (() if kind == 0 else (i, j) if kind == 1 else (i,))
            if other != branch:
                # With repeated vertices two features hold the same closest point, and the last bit of the
                # distance decides. It differs between processors. Both features must then be equally close.
                assert min(np.linalg.norm(tri[a] - tri[b]) for a, b in ((0, 1), (1, 2), (2, 0))) < 1.e-11
                wo = c3._vf_weights_on_branch(np.r_[p, tri.ravel()], other)
                np.testing.assert_allclose(np.linalg.norm(p - wo @ tri), np.linalg.norm(p - w @ tri), rtol=1.e-14)


def test_obtuse_counterexample():
    p, tri = next(triangle_cases())
    w = c3.point_triangle_coeff_unclassified(p, *tri)
    np.testing.assert_array_equal(w, [.5, .5, 0.])
    assert np.linalg.norm(p - w @ tri) == 1.
    assert c3.vf_branch(p, *tri) == (c3._VF_EDGE, (0, 1))


@pytest.mark.parametrize('friction', [False, True])
def test_obtuse_exact_tangent_matches_residual_fd(friction):
    p, tri = next(triangle_cases())
    x = np.r_[p, tri.ravel()]
    x0 = (x + np.tile([.03, 0., .01], 4)).reshape(1, 4, 3)
    x0[0, 0, 0] += .02
    def evaluate(y):
        y = y.reshape(4, 3)
        return c3.tri_barrier_eval(*(t[None] for t in y), dhat=2., kappa=3.,
                                  exact_tangent=True, exact_friction_tangent=friction,
                                  mu=.3 if friction else 0., eps=.01, X0=x0,
                                  # one evaluation from zero carried slip
                                  uel_prev=(np.zeros((1, 3)) if friction else None))
    r, k, active = evaluate(x)
    assert active[0]
    # h = 1e-7: with the face rotation in the friction slip the residual's third
    # derivatives on this thin triangle (height 0.1) are large; the FD error falls 100x per 10x smaller h
    # (4.9e-2, 4.9e-4, 4.9e-6 at h = 1e-5, 1e-6, 1e-7 on an entry of 922), so the tangent is exact
    h = 1.e-7
    fd = np.column_stack([(evaluate(x + h * e)[0][0] - evaluate(x - h * e)[0][0]) / (2*h)
                          for e in np.eye(12)])
    np.testing.assert_allclose(k[0], fd, rtol=2.e-7, atol=2.e-8)


def flat_grid(n=3):
    nodes = np.array([[x, y, 0.] for y in range(n) for x in range(n)])
    faces = []
    for y in range(n-1):
        for x in range(n-1):
            a = y*n+x
            faces.extend([[a, a+1, a+n+1], [a, a+n+1, a+n]])
    faces = np.array(faces)
    edges = np.unique(np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1), axis=0)
    return nodes, faces, edges


def test_fixed_coplanar_grid_keeps_boundary_and_deforming_nodes():
    nodes, faces, edges = flat_grid(4)
    mask = c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(len(nodes)))
    counts = {tuple(e): 0 for e in edges}
    for tri in faces:
        for i, j in ((0, 1), (1, 2), (2, 0)):
            counts[tuple(sorted((tri[i], tri[j])))] += 1
    np.testing.assert_array_equal(mask, [counts[tuple(e)] == 2 for e in edges])
    assert (~mask).sum() == 12
    assert mask.sum() == 21
    assert not c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, []).any()
    # Reversed winding still identifies the same flat interior edges.
    faces[::2] = faces[::2, ::-1]
    np.testing.assert_array_equal(mask, c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(16)))
    # A fold is a real geometric edge and must survive.
    nodes[0, 2] = .1
    folded = c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(16))
    diag = np.flatnonzero((edges == [0, 5]).all(axis=1))[0]
    assert mask[diag] and not folded[diag]


def test_helper_retains_nonmanifold_and_degenerate_edges():
    nodes = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [.5, 0., 0.]])
    edges = np.array([[0, 1]])
    for faces in ([[0, 1, 2], [1, 0, 3], [0, 1, 4]], [[0, 1, 2], [0, 1, 4]]):
        assert not c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(5))[0]


def ridge_scene():
    # Hub 4 above the square diagonal, with three incident raised edges.
    nodes = np.array([[-2., -2., 0.], [2., -2., 0.], [2., 2., 0.], [-2., 2., 0.],
                      [0., 0., .1], [.3, 0., .6], [0., .3, .6], [-.3, 0., .6]])
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [4, 5], [4, 6], [4, 7]])
    mask = c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(4))
    return nodes, faces, edges, mask


def cpu_ridge_operator(excluded=None, **kwargs):
    nodes, faces, edges, _mask = ridge_scene()
    return c3.DeformableBarrierContact3D(nodes, [4, 5, 6, 7], faces, edges,
                                        dhat=.2, kappa=3., exact_tangent=True,
                                        ee_excluded_edges=excluded, **kwargs)


def test_ridge_curvature_is_removed_and_ccd_retained():
    nodes, _, _, mask = ridge_scene()
    u = np.zeros(nodes.size)
    v = u.copy(); v[12:15] = np.array([-1., 1., 0.]) / np.sqrt(2.)
    raw, filtered = cpu_ridge_operator(), cpu_ridge_operator(mask)
    def curvature(op):
        return sum(v[gd] @ k @ v[gd] for gd, _r, k in op._contributions(u))
    assert curvature(raw) == pytest.approx(-.9)
    assert curvature(filtered) == pytest.approx(0., abs=1.e-14)  # plane value
    for op, expected in ((raw, -.9), (filtered, 0.)):
        def residual(t):
            return sum(v[gd] @ r for gd, r, _k in op._contributions(t*v))
        assert (residual(1.e-6) - residual(-1.e-6)) / 2.e-6 == pytest.approx(expected, abs=1.e-8)
    du = u.copy(); du[14] = -.2
    assert 0. < raw.max_step(u, du) < 1.
    assert filtered.max_step(u, du) == raw.max_step(u, du)


@pytest.mark.parametrize('excluded', [None, [], np.zeros(8, dtype=bool)])
def test_empty_exclusion_bitwise_compatible(excluded):
    ref, op = cpu_ridge_operator(mu=.3, friction_kt=10.), cpu_ridge_operator(excluded, mu=.3, friction_kt=10.)
    u = np.zeros(24); u[12] = .01
    left, right = ref._contributions(u), op._contributions(u)
    assert len(left) == len(right)
    for a, b in zip(left, right):
        for x, y in zip(a, b):
            assert x.dtype == y.dtype and x.tobytes() == y.tobytes()


def test_exclusion_indices_match_mask():
    mask = ridge_scene()[3]
    u = np.zeros(24)
    a = cpu_ridge_operator(mask)._contributions(u)
    b = cpu_ridge_operator(np.flatnonzero(mask))._contributions(u)
    for x, y in zip(a, b):
        for xx, yy in zip(x, y):
            np.testing.assert_array_equal(xx, yy)


@pytest.mark.parametrize('bad', [[-1], [8], [1.5], [[1]], np.zeros(7, dtype=bool)])
def test_invalid_exclusion_rejected(bad):
    with pytest.raises(ValueError, match='ee_excluded_edges'):
        cpu_ridge_operator(bad)


@pytest.mark.parametrize('law', ['coulomb', 'coulomb_kt'])
def test_edge_exclusion_removes_friction_and_survives_commit(law):
    # both friction laws carry their state; "coulomb_kt" is the default law, "coulomb" is chosen by name
    nodes, faces, edges, mask = ridge_scene()
    kwargs = dict(dhat=.2, kappa=3., mu=.3, self_contact=True,
                  **(dict(friction_kt=10.) if law == 'coulomb_kt' else dict(friction_law='coulomb')))
    filtered = c3.DeformableBarrierContact3D(nodes, [4, 5, 6, 7], faces, edges,
                                             ee_excluded_edges=mask, **kwargs)
    vf_only = c3.DeformableBarrierContact3D(nodes, [4, 5, 6, 7], faces,
                                            np.empty((0, 2), dtype=int), **kwargs)
    u = np.zeros(nodes.size)
    for dx in (.005, .01):
        u[12] = dx
        a, b = filtered._contributions(u), vf_only._contributions(u)
        assert len(a) == len(b) == 1
        for aa, bb in zip(a[0], b[0]):
            np.testing.assert_array_equal(aa, bb)
        filtered.commit(u, None, 0., 1.)
        vf_only.commit(u, None, 0., 1.)


def test_entry_face_and_collision_bound():
    p, tri = next(triangle_cases())
    other = np.array([[-2., -2., 1.05], [3., -2., 1.05], [.5, 3., 1.05]])
    nodes = np.vstack([p, tri, other])
    faces = np.array([[1, 2, 3], [4, 5, 6]])
    op = c3.DeformableBarrierContact3D(nodes, [0], faces, np.empty((0, 2), dtype=int), dhat=2.)
    assert op._closest_face(nodes, 0, [1, 0]) == (1., 0)
    assert op._entry_face(nodes, 0, [1, 0]) == (1., 0)
    # The swept point reaches AB at t=.5; ACCD must stop safely before it.
    p1 = p + np.array([0., 2., 0.])
    assert 0. < c3.point_triangle_toi(p, p1, *tri, *tri) < .5


def test_corrected_numba_tangent_and_ccd():
    pytest.importorskip('numba')
    from coupfe.operators.contact3d_numba import tri_barrier_eval_nb, point_triangle_toi_nb
    p, tri = next(triangle_cases())
    x = np.vstack([p, tri])[None]
    x0 = x + np.array([.03, 0., .01]); x0[:, 0, 0] += .02
    for friction in (False, True):
        mu = .3 if friction else 0.
        ref = c3.tri_barrier_eval(*(x[:, i] for i in range(4)), dhat=2., kappa=3.,
                                  mu=mu, eps=.01, X0=x0, exact_tangent=True,
                                  uel_prev=(np.zeros((x.shape[0], 3)) if friction else None),
                                  exact_friction_tangent=friction)
        got = tri_barrier_eval_nb(*(x[:, i] for i in range(4)), 2., 3., np.zeros(1),
                                  mu, .01, x0, False, friction, True, friction,
                                  **(dict(uel_prev=np.zeros((1, 3))) if friction else {}))
        for a, b in zip(ref, got):
            np.testing.assert_allclose(a, b, rtol=2.e-12, atol=2.e-12)
    p1 = p + np.array([0., 2., 0.])
    ref = c3.point_triangle_toi(p, p1, *tri, *tri)
    # numba helper takes start and end stencils in the same order as numpy.
    got = point_triangle_toi_nb(p, p1, *tri, *tri, 0., 1., .2, 100)
    assert got == pytest.approx(ref, rel=1.e-12)


def test_boundary_ee_contact_is_retained_with_reordered_edges():
    nodes, faces, edges, _ = ridge_scene()
    nodes[4] = [0., -2., .1]
    nodes[5:] = nodes[4] + np.array([[.3, 0., .5], [0., .3, .5], [-.3, 0., .5]])
    # Put the fixed edges last, testing exclusion on either member of a pair.
    edges = edges[::-1].copy()
    mask = c3.fixed_surface_ee_excluded_edges(nodes, faces, edges, np.arange(4))
    op = c3.DeformableBarrierContact3D(nodes, [4], faces, edges, dhat=.2,
                                       ee_excluded_edges=mask)
    pairs = op._contributions(np.zeros(nodes.size))
    assert len(pairs) == 4                     # VF plus three real boundary EE terms
    for gd, _r, _k in pairs[1:]:
        assert set(gd[::3] // 3) & {0, 1} == {0, 1}
