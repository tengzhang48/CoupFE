"""3D exact-stick return map with the carried friction state (DeformableBarrierContact3D).

The fixed-stiffness return map (``friction_kt``) carries the committed tangential force per surface vertex across
steps, re-framed with the surface at re-pairing, mirroring the 2D operator.  It is the default law
("coulomb_kt"); the pressure-scaled law is ``friction_law="coulomb"``. Both carry their state, so the option
``friction_persistent`` was removed (it raises)."""
from __future__ import annotations

import numpy as np
import pytest

from coupfe.operators.contact3d import DeformableBarrierContact3D


def _held_force_3d(law, hold_scale, n=5, kt=1.0e3, eps=1.0e-4, **extra):
    """Press vertex 3 onto face (0,1,2), hold it at ``hold_scale·(cap/k_t)`` tangential, n steps; return
    |friction force| per step (the vertex-3 x reaction).  ``law="coulomb"``: the pressure-scaled law, whose stick
    stiffness is cap/eps (choose eps = cap/kt for the same hold)."""
    dhat = 0.04
    nodes = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0.3, 0.3, 0.5 * dhat]], dtype=float)
    kw = dict(friction_kt=kt) if law == "coulomb_kt" else dict(friction_law="coulomb", friction_eps=eps)
    op = DeformableBarrierContact3D(nodes, np.array([3]), np.array([[0, 1, 2]]), np.zeros((0, 2), int),
                                    dof_per_node=3, dhat=dhat, kappa=1.0e3, mu=0.5, **kw, **extra)
    cap = 0.5 * 1.0e3 * (0.5 * dhat) ** 2                  # μ·λ_n
    U = np.zeros(12); U[3 * 3 + 0] = hold_scale * cap / 1.0e3   # hold vertex-3 in +x
    f = []
    for _ in range(n):
        R = op.residual(U, None, 0.0, 0.0)
        fx = float(np.sum(R.values[R.gdofs == 3 * 3 + 0])) if len(R.gdofs) else 0.0
        f.append(abs(fx))
        op.commit(U, None, 0.0, 0.0)
    return np.array(f), cap


def test_the_default_law_holds_and_friction_persistent_is_removed_3d():
    fp, cap = _held_force_3d("coulomb_kt", hold_scale=0.5)        # sub-cap → sticks
    assert fp[0] > 1e-3
    assert np.all(fp > 0.95 * fp[0])                              # the carried force holds across every step
    fc, _ = _held_force_3d("coulomb", hold_scale=0.5, eps=cap / 1.0e3)
    assert np.allclose(fc, fp, rtol=1e-9)                         # the pressure-scaled law holds the same here
    for persistent in (True, False):                              # every law carries its state: option removed
        with pytest.raises(ValueError, match="friction_persistent"):
            _held_force_3d("coulomb_kt", hold_scale=0.5, friction_persistent=persistent)


def test_returnmap_respects_the_cone_3d():
    """A super-cap held displacement saturates the friction force at the exact cone μλ_n (slip)."""
    fp, cap = _held_force_3d("coulomb_kt", hold_scale=3.0)       # super-cap → slips, force = μλ_n
    assert abs(fp[0] - cap) < 1e-9
