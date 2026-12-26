"""Contact stays active while the secondary traverses a multi-edge surface."""
from __future__ import annotations

import numpy as np
import pytest

from coupfe.operators.contact import DeformableBarrierContact2D


@pytest.mark.parametrize("pairing", [pytest.param({}, id="default"),
                                     pytest.param({"freeze_pairing": False}, id="live")])
def test_operator_repairs_across_a_multi_edge_slide(pairing):
    M = 5                                                  # a 5-edge primary polyline along x at y=0
    nodes = np.array([[i, 0.0] for i in range(M + 1)] + [[0.0, 0.03]], dtype=float)
    edges = np.array([[i, i + 1] for i in range(M)], dtype=int)
    sec = np.array([M + 1])                                # the secondary node, in the contact band above
    op = DeformableBarrierContact2D(nodes, sec, edges, dof_per_node=2, dhat=0.05,
                                    kappa=1.0e3, mu=0.3, friction_kt=1.0e3, **pairing)
    active_edge = []
    for xs in np.linspace(0.3, M - 0.3, 40):              # slide the secondary across all edges
        U = np.zeros(nodes.size)
        U[sec[0] * 2] = xs - nodes[sec[0], 0]
        p = op._pairs(U)
        assert p is not None and op._eval(p)[2].all(), f"contact lost at x={xs}"
        active_edge.append(int(p[0][0][2] // 2))           # primary edge start-node
    active_edge = np.array(active_edge)
    assert np.count_nonzero(np.diff(active_edge)) >= 3     # the active edge migrates (re-pairing)
    assert np.all(np.diff(active_edge) >= 0)               # it walks monotonically across the edges
