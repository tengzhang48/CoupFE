"""Gross sliding of a six-node block face over a triangulated block."""

import numpy as np
import pytest

from coupfe.operators import contact3d


DHAT, GAP, KAPPA, MU = 0.01, 0.004, 1.0e5, 0.3
LOAD = KAPPA * (DHAT - GAP) ** 2
LAWS = [pytest.param(dict(friction_kt=1500.0), id="fixed-stiffness"),
        pytest.param(dict(friction_law="coulomb", friction_eps=1e-4), id="pressure-scaled")]


@pytest.fixture(params=["numpy", "numba"], autouse=True)
def kernels(request, monkeypatch):
    if request.param == "numba" and not contact3d._HAS_NUMBA:
        pytest.skip("Numba contact unavailable")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", request.param == "numba")


def _contact(nodes, secondary, faces, **options):
    return contact3d.DeformableBarrierContact3D(nodes, secondary, faces, np.empty((0, 2), dtype=int), **options)


def _residual(op, U):
    out = op.residual(U, None, 0.0, 1.0)
    return np.asarray(out.gdofs), np.asarray(out.values)


def _commit(op, U):
    op.commit(U, None, 0.0, 1.0)


def _blocks():
    surface = np.array([[x, y, 0.0] for y in np.arange(3) * 0.125 for x in np.arange(6) * 0.125])
    faces = []
    for j in range(2):
        for i in range(5):
            a = j * 6 + i
            faces.extend([[a, a + 1, a + 7], [a, a + 7, a + 6]])
    slider = np.array([[x, y, 0.008] for y in (0.032, 0.157) for x in (0.102, 0.227, 0.352)])
    nodes = np.vstack([surface, surface - [0, 0, 0.25], slider, slider + [0, 0, 0.125]])
    return nodes, 2 * len(surface) + np.arange(len(slider)), np.array(faces)


@pytest.mark.parametrize("law", LAWS)
def test_default_block_keeps_traction_and_history_at_face_crossings(law):
    nodes, secondary, faces = _blocks()
    op = _contact(nodes, secondary, faces, dhat=DHAT, kappa=KAPPA, mu=MU, **law)
    u = np.zeros_like(nodes)
    slider = slice(secondary[0], None)
    u[slider, 2] = GAP - 0.008
    _commit(op, u.ravel())

    def reactions():
        dofs, values = _residual(op, u.ravel())
        assembled = np.zeros(u.size)
        np.add.at(assembled, dofs, values)
        return assembled.reshape(-1, 3)[secondary]

    expected_force = np.tile([MU * LOAD, 0.0, -LOAD], (secondary.size, 1))
    # The first x-boundary crossing is still in range of the old face.
    # The diagonal crossing at 0.095 and the next x crossing are beyond that band's reach.
    for slide, first_face in [(0.006, 0), (0.029, 3), (0.050, 3), (0.095, 2),
                              (0.117, 2), (0.160, 5), (0.175, 5)]:
        reactions()  # evaluate at the step start, freezing the first in-band face
        u[slider, 0] = slide
        np.testing.assert_allclose(reactions(), expected_force, atol=1e-11, rtol=0.0)
        _commit(op, u.ravel())
        expected_faces = np.r_[first_face + 2 * np.arange(3), first_face + 10 + 2 * np.arange(3)]
        np.testing.assert_array_equal(op.friction_state()["face_commit"], expected_faces)
        np.testing.assert_allclose(reactions(), expected_force, atol=1e-11, rtol=0.0)

    u[slider, 2] += DHAT  # lift clear of both faces
    np.testing.assert_array_equal(reactions(), np.zeros_like(expected_force))
    _commit(op, u.ravel())
    np.testing.assert_array_equal(op.friction_state()["face_commit"], np.full(secondary.size, -1))


def test_default_keeps_in_band_face_between_two_clamped_projections():
    nodes = np.array([[-0.004, -0.05, 0.0], [-0.004, 0.05, 0.0], [-0.02, 0.0, 0.0],
                      [0.004, -0.05, 0.0], [0.004, 0.05, 0.0], [0.02, 0.0, 0.0],
                      [-0.001, 0.0, GAP]])
    op = _contact(nodes, [6], [[0, 1, 2], [3, 4, 5]], dhat=DHAT, kappa=KAPPA, mu=MU, friction_kt=1500.0)
    u = np.zeros(nodes.size)

    def active_nodes():
        dofs, _ = _residual(op, u)
        return set(dofs // 3)

    assert active_nodes() == {0, 1, 2, 6}
    u[6 * 3] = 0.002
    # The right edge is closer, but both projections are clamped and the old
    # face is still in range. Keep one stencil through the competing edge contacts.
    assert active_nodes() == {0, 1, 2, 6}
    u[6 * 3] = 0.015
    assert active_nodes() == {3, 4, 5, 6}
