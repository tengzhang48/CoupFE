"""Contact equilibria with known answers, and restart from a checkpoint."""

import pickle
import shutil
from pathlib import Path

import numpy as np
import pytest

from coupfe.assembly.assemble import assemble_residual, newton_solve
from coupfe.materials import NeoHookean, _build
from coupfe.mesh import KernelMeshView
from coupfe.operators.base import Residual, Tangent
from coupfe.operators.contact import DeformableBarrierContact2D
from coupfe.operators import contact3d
from coupfe.operators.element_group import ElementGroup
from coupfe.runtime.compiled_element import CompiledElement


G = 50.0
GAP0, GAP, DHAT, KAPPA = 0.15, 0.10, 0.20, 100.0
U_TOL, F_TOL = 2e-10, 2e-9
HERTZ_STEPS = 4


needs_fortran = pytest.mark.skipif(shutil.which("gfortran") is None, reason="solid elements require gfortran")


def _stretch(normal_stress):
    # PK1 normal stress with Lamé lambda = 0 is G * (stretch - 1/stretch).
    scaled = normal_stress / G
    return (np.hypot(2.0, scaled) + scaled) / 2.0


def _solve(groups, contacts, U, bc, *, force=None, **newton_kw):
    options = dict(rtol=1e-11, atol=1e-12, maxit=35)
    options.update(newton_kw)
    loads = [] if force is None else [_NodalLoad(force)]
    return newton_solve([*groups, *loads, *contacts], U, None, U.size, bc, **options)[0]


def _contact_residual(op, U):
    return assemble_residual([op], U, None, 1.0, 1.0, U.size)[0]


def _quad4_group(material, X, elements):
    return material.element_group(KernelMeshView(X, elements, dof_per_node=2), None, (0, 1))


def _parabolic_block_mesh(half_width, height, radius, nx, ny, grading=4.0):
    """Quad4 block with the bottom y = x^2/(2R); the nodes are graded toward x = 0."""
    xs = half_width * np.sinh(grading * np.linspace(-1.0, 1.0, nx + 1)) / np.sinh(grading)
    base = xs * xs / (2.0 * radius)
    X = np.vstack([np.column_stack([xs, base + height * eta]) for eta in np.linspace(0.0, 1.0, ny + 1)])
    a = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)).ravel()
    return X, np.column_stack([a, a + 1, a + nx + 2, a + nx + 1])


def _hertz(load, radius, E, nu):
    """Half-width and peak pressure of a cylinder on a rigid plane."""
    width = np.sqrt(4.0 * load * radius * (1.0 - nu * nu) / (np.pi * E))
    return width, 2.0 * load / (np.pi * width)


class _NodalLoad:
    def __init__(self, force):
        self.force = np.asarray(force).ravel()
        self.dofs = np.flatnonzero(self.force)

    def residual(self, U, state, t, dt):
        return Residual(self.dofs, -self.force[self.dofs])

    def tangent(self, U, state, t, dt):
        empty = np.empty(0, dtype=int)
        return Tangent(empty, empty, np.empty(0))

    def commit(self, U, state, t, dt):
        return state


class _ShearSprings:
    def __init__(self, dofs, stiffness, head):
        self.dofs, self.stiffness, self.head = dofs, stiffness, head

    def residual(self, U, state, t, dt):
        return Residual(self.dofs, self.stiffness * (U[self.dofs] - self.head))

    def tangent(self, U, state, t, dt):
        return Tangent(self.dofs, self.dofs, np.full(len(self.dofs), self.stiffness))

    def commit(self, U, state, t, dt):
        return state


@needs_fortran
def test_hertz_line_contact_through_deformable_barrier_2d():
    E, nu, radius, width, depth = 1000.0, 0.3, 100.0, 40.0, 35.0
    nx, ny = 96, 32
    band = 0.002
    X, elements = _parabolic_block_mesh(width, depth, radius, nx, ny)
    X[:, 1] += 1.5 * band
    group = _quad4_group(NeoHookean(E / (2 * (1 + nu)), E / (3 * (1 - 2 * nu))), X, elements)
    nodes = np.vstack([X, [[-width-1, 0.0], [width+1, 0.0]]])
    bottom = np.arange(nx + 1)
    top = np.arange(ny * (nx + 1), len(X))
    op = DeformableBarrierContact2D(nodes, bottom, [[len(X), len(X) + 1]], dof_per_node=2, dhat=band, kappa=4e6)
    U = np.zeros(nodes.size)
    for indentation in np.linspace(0.0, 0.16, HERTZ_STEPS + 1)[1:]:
        bc = {int(2*i+1): -indentation for i in top}
        bc[2*int(top[nx//2])] = 0.0
        bc.update({j: 0.0 for j in range(X.size, nodes.size)})
        U = _solve([group], [op], U, bc, rtol=1e-9, atol=1e-8, maxit=60)
    vertical = _contact_residual(op, U)[1::2]
    force = -vertical[bottom]
    load = force.sum()
    assert load > 0.0 and np.min((nodes + U.reshape(-1, 2))[bottom, 1]) > 0.0
    assert vertical[-2:].sum() == pytest.approx(load, rel=0, abs=F_TOL)
    bulk = assemble_residual([group], U, None, 1.0, 1.0, U.size)[0]
    assert bulk[2*top+1].sum() == pytest.approx(-load, rel=0, abs=5e-7)
    abscissa = nodes[bottom, 0] + U[2*bottom]
    dx = np.diff(abscissa)
    pressure = force / (0.5 * (np.r_[0.0, dx] + np.r_[dx, 0.0]))
    ref_width, ref_peak = _hertz(load, radius, E, nu)
    # second moment of the semi-elliptical pressure: P a^2 / 4; and the pressure at the centre
    assert np.sqrt(4.0 * (force @ abscissa**2) / load) == pytest.approx(ref_width, rel=0.04)
    assert np.interp(0.0, abscissa, pressure) == pytest.approx(ref_peak, rel=0.04)
    inside = np.abs(abscissa) < 0.8 * ref_width
    semi_ellipse = ref_peak * np.sqrt(1.0 - (abscissa[inside] / ref_width)**2)
    assert np.count_nonzero(inside) > 10
    np.testing.assert_allclose(pressure[inside], semi_ellipse, rtol=0, atol=0.05 * ref_peak)


def test_2d_partial_slip_and_restart_across_an_edge():
    X = np.array([[-0.02, GAP0], [0.5, GAP0], [-1., 0.], [0., 0.], [1., 0.]])
    normal = np.array([0.5, 2.0])
    mu, kt, spring = 0.4, 20.0, 10.0
    cap = mu * normal
    force = np.zeros(X.size)
    xd, yd = np.array([0, 2]), np.array([1, 3])
    force[yd] = -normal
    fixed = dict.fromkeys(range(4, X.size), 0.0)
    heads = (0.0, 0.02, 0.06, 0.06, 0.09, 0.035, -0.04)
    edges = np.array([[2, 3], [3, 4]])

    def make_contact():
        return DeformableBarrierContact2D(X, [0, 1], edges, dof_per_node=2, dhat=DHAT, kappa=KAPPA, mu=mu, friction_kt=kt)

    def advance(op, U, head):
        U = _solve([_ShearSprings(xd, spring, head)], [op], U, fixed, force=force)
        return U, _contact_residual(op, U)

    op = make_contact()
    U, plastic = np.zeros(X.size), np.zeros(2)
    path = []
    for step, head in enumerate(heads):
        q = np.clip((spring*kt / (spring+kt)) * (head - plastic), -cap, cap)
        displacement = head - q / spring
        plastic = displacement - q / kt
        U, R = advance(op, U, head)
        np.testing.assert_allclose(U[xd], displacement, rtol=0, atol=U_TOL)
        np.testing.assert_allclose(X[:2, 1] + U[yd], DHAT - np.sqrt(normal/KAPPA), rtol=0, atol=U_TOL)
        np.testing.assert_allclose(R[xd], q, rtol=0, atol=F_TOL)
        np.testing.assert_allclose(R[yd], -normal, rtol=0, atol=F_TOL)
        if step == 2:
            assert R[0] == pytest.approx(cap[0], abs=F_TOL, rel=0) and R[2] < cap[1]
            state = op.friction_state()
            np.testing.assert_array_equal(state["ab_commit"][0], edges[1])
            checkpoint = pickle.dumps((U, state), protocol=5)
        path.append((U.copy(), R))

    resumed = make_contact()
    U, state = pickle.loads(checkpoint)
    resumed.set_friction_state(state)
    for step in range(3, len(heads)):
        U, R = advance(resumed, U, heads[step])
        np.testing.assert_array_equal(U, path[step][0])
        np.testing.assert_array_equal(R, path[step][1])
    _, R_without_history = advance(make_contact(), path[4][0], heads[5])
    assert R_without_history[0] == pytest.approx(cap[0], abs=F_TOL, rel=0)
    assert path[5][1][0] == pytest.approx(-1/6, abs=F_TOL, rel=0)


@needs_fortran
def test_2d_compatible_two_passes_share_the_known_normal_reaction():
    X = np.array([[-1., 0.], [1., 0.], [1., 1.], [-1., 1.],
                  [-1., 1.+GAP0], [1., 1.+GAP0], [1., 2.+GAP0], [-1., 2.+GAP0]])
    group = _quad4_group(NeoHookean(G, 2*G/3), X, np.arange(8).reshape(2, 4))
    extension = _stretch(-1.0) - 1.0
    exact_y = np.r_[0., 0., extension, extension, np.repeat(extension+GAP-GAP0, 2),
                    np.repeat(2*extension+GAP-GAP0, 2)]
    bc = dict.fromkeys(range(0, X.size, 2), 0.0)  # supports maintain horizontal alignment
    bc.update({2*i+1: exact_y[i] for i in (0, 1, 6, 7)})

    def contact(sec, edge, stiffness):
        return DeformableBarrierContact2D(X, sec, [edge], dof_per_node=2, dhat=DHAT, kappa=stiffness)

    up, down = contact([4, 5], [3, 2], KAPPA/2), contact([2, 3], [5, 4], KAPPA/2)
    two = _solve([group], [up, down], np.zeros(X.size), bc)
    one = _solve([group], [contact([4, 5], [3, 2], KAPPA)], np.zeros(X.size), bc)
    expected = np.array([0., 0., 1., 1., -1., -1., 0., 0.])
    np.testing.assert_allclose(two[1::2], exact_y, rtol=0, atol=U_TOL)
    np.testing.assert_allclose(one, two, rtol=0, atol=U_TOL)
    for op in (up, down):
        np.testing.assert_allclose(_contact_residual(op, two)[1::2], expected/2, rtol=0, atol=F_TOL)


def _block_data(X, shear_force, area_per_node):
    traction = shear_force / area_per_node
    F = np.eye(3)
    F[:2, 2] = traction[:2] / G
    F[2, 2] = _stretch(traction[2])
    P = G * (F - np.linalg.inv(F).T)
    side_length = np.ptp(X[:, 0])
    normals = np.sign(X[:, :2] - X[:, :2].mean(axis=0))
    side_load = (side_length / 4) * normals @ P[:, :2].T
    return F[:, 2] - np.array([0., 0., 1.]), side_load


@needs_fortran
def test_3d_deformable_blocks_cap_work_and_restart(monkeypatch):
    corners = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]])
    lower = np.vstack([np.column_stack([6*corners, np.full(4, z)]) for z in (-1., 0.)])
    upper = np.vstack([np.column_stack([0.5+2*corners, np.full(4, z)]) for z in (GAP0, 1.+GAP0)])
    X = np.vstack([lower, upper])
    elements = np.arange(16).reshape(2, 8)
    pytest.importorskip("numba")
    path = Path(__file__).resolve().parents[1] / "coupfe/runtime/elements/neo_hookean_hex8_fbar.for"
    element = CompiledElement(_build(path, "contact_operator_solves_hex8"), props=(G, 0.0),
                              dof_per_node=3, n_svars=0, mcrd=3, n_elem=2)
    group = ElementGroup.from_view(KernelMeshView(X, elements, dof_per_node=3), element, comps=(0, 1, 2))
    cap, kt = 0.3, 15.0
    direction = np.array([0.6, 0.8])

    def make_contact():
        return contact3d.DeformableBarrierContact3D(X, np.arange(8, 12), [[4, 5, 7], [5, 6, 7]], np.empty((0, 2), dtype=int),
                           dhat=DHAT, kappa=KAPPA, mu=cap, friction_kt=kt, exact_friction_tangent=True)

    def advance(op, U, shift, q):
        reaction = np.r_[q*direction, -1.0]  # upper interface, 1 mm² per node
        lower_gradient, lower_load = _block_data(lower, reaction, 9.0)
        upper_gradient, upper_load = _block_data(upper, reaction, 1.0)
        # All four upper feet are inside the first lower triangle, including after sliding.
        feet = (upper[:4, :2] + shift*direction) / 6.0
        weights = np.column_stack([1.0-feet.sum(axis=1), feet[:, 0], np.zeros(4), feet[:, 1]])
        assert np.all(weights[:, [0, 1, 3]] > 0.0)
        expected_R = np.zeros_like(X)
        expected_R[8:12] = reaction
        expected_R[4:8] = -weights.sum(axis=0)[:, None] * reaction
        # Apply the side tractions and the difference between the lower
        # block's uniform top traction and the actual distributed contact load.
        lower_load[4:8] += reaction + expected_R[4:8]
        external = np.r_[lower_load.ravel(), upper_load.ravel()]
        exact = np.zeros_like(X)
        exact[4:8] = lower_gradient
        exact[8:12] = lower_gradient + np.r_[shift*direction, GAP-GAP0]
        exact[12:] = exact[8:12] + upper_gradient
        bc = dict.fromkeys(range(12), 0.0)
        bc.update(enumerate(exact[12:].ravel(), start=36))
        U = _solve([group], [op], U, bc, force=external)
        R = _contact_residual(op, U)
        np.testing.assert_allclose(U, exact.ravel(), rtol=0, atol=U_TOL)
        np.testing.assert_allclose(R, expected_R.ravel(), rtol=0, atol=F_TOL)
        return U, R

    shifts = (0.0, 0.06, 0.12, 0.035, -0.025)
    answers = []
    for backend in ("numpy", "numba"):
        monkeypatch.setattr(contact3d, "_HAS_NUMBA", backend == "numba")
        op, U, q, last_shift = make_contact(), np.zeros(X.size), 0.0, 0.0
        history = []
        for step, shift in enumerate(shifts):
            old_U, old_q = U, q
            delta = shift - last_shift
            q = float(np.clip(old_q + kt * delta, -cap, cap))
            work_probe = make_contact()
            work_probe.set_friction_state(op.friction_state())
            U, R = advance(op, U, shift, q)
            history.append((U, R, q))
            if step == 2:
                checkpoint = pickle.dumps((U, op.friction_state()), protocol=5)
            if delta:
                # Work along the solved displacement increment. Split at
                # the predicted stick-to-slide transition for exact quadrature.
                transition = np.clip((np.copysign(cap, delta) - old_q) / (kt * delta), 0., 1.)
                fractions = np.array([0., transition, 1.])
                dU = U - old_U
                power = np.array([_contact_residual(work_probe, old_U + a*dU) @ dU for a in fractions])
                work = (0.5 * (power[:-1] + power[1:])) @ np.diff(fractions)
                elastic = 4.0 * (q*q - old_q*old_q) / (2*kt)
                dissipated = 4.0 * cap * abs(delta - (q-old_q)/kt)
                assert work == pytest.approx(elastic + dissipated, rel=0, abs=F_TOL)
            last_shift = shift
        resumed = make_contact()
        U, state = pickle.loads(checkpoint)
        resumed.set_friction_state(state)
        for step in range(3, len(shifts)):
            U, R = advance(resumed, U, shifts[step], history[step][2])
            np.testing.assert_array_equal(U, history[step][0])
            np.testing.assert_array_equal(R, history[step][1])
        answers.append(history)
    for numpy_step, numba_step in zip(*answers):
        np.testing.assert_allclose(numpy_step[0], numba_step[0], rtol=0, atol=U_TOL)
        np.testing.assert_allclose(numpy_step[1], numba_step[1], rtol=0, atol=F_TOL)
    bare_reversal = _contact_residual(make_contact(), answers[-1][3][0]).reshape(-1, 3)
    np.testing.assert_allclose(bare_reversal[8:12, :2] @ direction, cap, rtol=0, atol=F_TOL)
