"""3D contact: restart, rigid rotation and the face-rotation derivative against exact answers."""
import pickle

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from coupfe.operators import contact3d


BACKENDS = ("numpy", "numba")
LAWS = ("coulomb_kt", "coulomb")
KT = 15.0
TOL = 2e-10


@pytest.fixture
def make_pair(monkeypatch, backend, kind, law):
    if kind == "vf":
        X = np.array([[0.21, 0.17, 0.1], [-0.8, -0.7, 0], [1.1, -0.5, 0], [-0.3, 1.2, 0]])
        vertices, faces, edges, sec = [0], [[1, 2, 3]], [], slice(0, 1)
    else:
        X = np.array([[-0.85, 0.13, 0.1], [0.85, 0.13, 0.1], [0.18, -0.9, 0], [0.18, 0.9, 0]])
        vertices, faces, edges, sec = [], [], [[0, 1], [2, 3]], slice(0, 2)
    faces = np.asarray(faces, dtype=int).reshape(-1, 3)
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    options = dict(dhat=0.2, kappa=100.0, mu=0.3, friction_law=law)
    if law == "coulomb_kt":
        options.update(friction_kt=KT)
    else:
        options.update(friction_eps=0.02)
    if backend == "numba" and not contact3d._HAS_NUMBA:
        pytest.skip("Numba contact unavailable")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", backend == "numba")

    def make():
        return contact3d.DeformableBarrierContact3D(X, vertices, faces, edges, **options)

    def commit(op, U):
        op.commit(U, None, 0.0, 1.0)

    def force(op, U):
        out = op.residual(U, None, 0.0, 1.0)
        R = np.zeros(X.size)
        np.add.at(R, out.gdofs, out.values)
        return R.reshape(X.shape)

    return X, sec, make, force, commit


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
@pytest.mark.parametrize("law", LAWS)
def test_restart_before_first_evaluation_after_slip_and_after_lift_off(make_pair, backend, kind):
    X, sec, make, force, commit = make_pair
    offsets = ([0, 0, 0], [0.05, 0, 0], [0.045, 0, 0], [0.045, 0, 0], [0.071, 0.04, 0.15],
               [0.071, 0.04, 0], [0.065, 0.049, 0])
    expected = [[0, 0, -1], [0.3, 0, -1], [0.225, 0, -1], [0.225, 0, -1], [0, 0, 0],
                [0, 0, -1], [-0.09, 0.135, -1]]
    increments = np.zeros((len(offsets), *X.shape))
    increments[:, sec, :] = np.asarray(offsets)[:, None, :]
    history = increments.reshape(len(offsets), -1)
    source = make()

    def checkpoint(future):
        saved = np.zeros(X.size) if future == 0 else history[future - 1]
        state = source.friction_state()
        if future == 0:
            if kind == "vf":
                assert state["face_commit"][0] == 0
            else:
                assert state["ee_keys"].size == 1
        if future == 5:
            assert np.all(state["face_commit"] == -1) and state["ee_keys"].size == 0
        return pickle.dumps((saved, state), protocol=5)

    snapshots = {0: checkpoint(0)}
    uninterrupted = []
    for i, U in enumerate(history):
        uninterrupted.append(force(source, U))
        commit(source, U)
        if i in (2, 4):
            snapshots[i + 1] = checkpoint(i + 1)
    uninterrupted = np.asarray(uninterrupted)
    analytic_err = np.max(np.abs(uninterrupted[:, sec].sum(axis=1) - expected))
    assert analytic_err < TOL
    for future, snapshot in snapshots.items():
        saved_u, saved_state = pickle.loads(snapshot)
        np.testing.assert_array_equal(saved_u, np.zeros(X.size) if future == 0 else history[future - 1])
        restored = make()
        restored.set_friction_state(saved_state)
        resumed = []
        for U in history[future:]:
            resumed.append(force(restored, U))
            commit(restored, U)
        restart_err = np.max(np.abs(resumed - uninterrupted[future:]))
        np.testing.assert_array_equal(resumed, uninterrupted[future:])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("kind", ["vf", "ee"])
@pytest.mark.parametrize("law", LAWS)
def test_rigid_rotation_preserves_preload_through_a_half_turn(make_pair):
    X, sec, make, force, commit = make_pair
    preload = np.zeros_like(X)
    preload[sec] = [0.007, 0.005, 0]
    axis = np.array([1.0, 0.37, 0.0])
    axis /= np.linalg.norm(axis)
    for angle in [179.99, 179.99996, 180.0, 180.00004, 180.01]:
        op = make()
        before = force(op, preload.ravel())
        commit(op, preload.ravel())
        Q = Rotation.from_rotvec(np.deg2rad(angle) * axis).as_matrix()
        turned = ((X + preload) @ Q.T + [0.23, -0.46, 0.81] - X).ravel()
        error = np.max(np.abs(force(op, turned) - before @ Q.T))
        assert error < TOL


@pytest.mark.parametrize("backend", BACKENDS)
def test_face_rotation_has_the_rigid_angle_derivative_at_a_half_turn(backend):
    T0 = np.array([[0, 0, 0], [1, 0.2, 0], [0.1, 1, 0]])
    orient = Rotation.from_rotvec([0.4, -0.31, 0.28])
    T0 = orient.apply(T0)
    axis = orient.apply(np.array([0.8, 0.6, 0]))
    Q = Rotation.from_rotvec(np.pi * axis).as_matrix()
    T = T0 @ Q.T
    h = 1e-30
    trial = T + 1j * h * np.cross(axis, T)
    if backend == "numpy":
        actual = contact3d.face_rotation(trial, T0)
    else:
        _face_rot_nb = pytest.importorskip("coupfe.operators.contact3d_numba")._face_rot_nb

        actual = np.asarray(_face_rot_nb(*trial.ravel(), *T0.ravel())).reshape(3, 3)
    derivative = np.cross(axis, Q.T).T
    error = np.max(np.abs(actual.imag / h - derivative))
    assert error <= 2e-12


@pytest.mark.parametrize("backend", ["numpy"])
@pytest.mark.parametrize("kind", ["ee"])
@pytest.mark.parametrize("law", ["coulomb_kt"])
def test_checkpoint_copies_arrays_and_checks_edge_state_shape(make_pair):
    X, sec, make, force, commit = make_pair
    source, target = make(), make()
    slide = np.zeros_like(X)
    slide[sec] = [0.05, 0, 0]
    U = slide.ravel()
    commit(source, U)
    snapshot = source.friction_state()
    result = force(source, U)
    target.set_friction_state(snapshot)
    snapshot["ee_vals"][:] = 0
    np.testing.assert_array_equal(force(source, U), result)
    np.testing.assert_array_equal(force(target, U), result)
    snapshot["ee_vals"] = np.empty((1, 3))
    with pytest.raises(ValueError, match="ee_vals"):
        target.set_friction_state(snapshot)
    np.testing.assert_array_equal(force(target, U), result)
