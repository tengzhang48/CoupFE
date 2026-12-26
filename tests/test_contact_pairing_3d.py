"""A 3D vertex-face switch at a concave crease can stall frictional Newton solves."""

import numpy as np
import pytest

from coupfe.assembly.assemble import newton_solve
from coupfe.operators import contact3d
from coupfe.operators.base import Residual, Tangent


SLOPE, Z0, Z1 = 0.005, 0.02, 0.02855
DHAT, KAPPA, MU, KT = 0.04, 2000.0, 0.4, 1143.0
COS = 1.0 / np.hypot(1.0, SLOPE)
LOAD = KAPPA * (DHAT - Z1 * COS) ** 2
X = np.array([[0.0, 0.0, Z0], [0.0, -1.0, 0.0], [0.0, 1.0, 0.0],
              [-1.0, 0.0, SLOPE], [1.0, 0.0, SLOPE]])
FACES = [[1, 2, 3], [1, 4, 2]]
EDGES = np.empty((0, 2), dtype=int)
FREE = np.array([0, 2])
FIXED = {i: 0.0 for i in range(X.size) if i not in FREE}
LAWS = {
    "coulomb_kt": dict(mu=MU, friction_kt=KT),
    "coulomb": dict(mu=MU, friction_law="coulomb", friction_eps=MU * LOAD / KT),
    "frictionless": dict(mu=0.0),
}


class ValleySpring:
    stiffness = np.array([100.0, 200.0])
    # The tangential bias lets the frictionless solve cross the crease.
    # With friction, both face-specific roots lie outside their live regions.
    target = np.array([0.01 / stiffness[0], Z1 - Z0 - LOAD * COS / stiffness[1]])

    def residual(self, u, state, time, dt):
        return Residual(FREE, self.stiffness * (u[FREE] - self.target))

    def tangent(self, u, state, time, dt):
        return Tangent(FREE, FREE, self.stiffness)

    def commit(self, u, state, time, dt):
        return state


def _cpu_contact(law, *, exact=True, **options):
    return contact3d.DeformableBarrierContact3D(
        X, [0], FACES, EDGES, dhat=DHAT, kappa=KAPPA,
        exact_tangent=exact, exact_friction_tangent=exact, **LAWS[law], **options)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("exact", [False, True])
@pytest.mark.parametrize("law", LAWS)
def test_step_frozen_face_resolves_the_3d_valley_stall(monkeypatch, backend, exact, law):
    if backend == "numba" and not contact3d._HAS_NUMBA:
        pytest.skip("Numba contact unavailable")
    monkeypatch.setattr(contact3d, "_HAS_NUMBA", backend == "numba")

    def solve(op):
        return newton_solve([op, ValleySpring()], np.zeros(X.size), None, X.size, FIXED,
                            return_info=True, on_failure="return", rtol=1e-9, atol=1e-12)

    u, _, nit, info = solve(_cpu_contact(law, exact=exact))
    assert info.converged and nit <= 8 and info.final_residual < 1e-9
    if law == "frictionless":
        assert u[0] == pytest.approx(8.68883e-5, abs=2e-10)
    else:
        assert u[0] == pytest.approx(4.8411e-5, abs=5e-10)
        _, _, _, live = solve(_cpu_contact(law, exact=exact, pairing="closest"))
        assert not live.converged and 0.039 < live.final_residual < 0.041


def test_explicit_3d_pairing_overrides_the_default_and_alias():
    assert _cpu_contact("coulomb_kt", freeze_pairing=False).pairing == "closest"
    assert _cpu_contact("frictionless", freeze_pairing=True).pairing == "freeze"
    assert _cpu_contact("coulomb_kt", freeze_pairing=True, pairing="closest").pairing == "closest"


