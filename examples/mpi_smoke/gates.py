"""Signed-gap check shared by the contact programs in this directory (no MPI needed)."""

import numpy as np


def _normal(x):
    """Unnormalized outward normal of an edge (2, 2) or a triangle (3, 3); zero when it has collapsed."""
    e = x[1] - x[0]
    return np.array([-e[1], e[0]]) if len(x) == 2 else np.cross(e, x[2] - x[0])


def _closest(p, x):
    """``(weights, inside)`` of the point of an edge or triangle ``x`` closest to ``p``; ``inside`` tells
    whether ``p`` projects onto the (closed) edge or triangle."""
    if len(x) == 2:
        e = x[1] - x[0]
        xi = float((p - x[0]) @ e / (e @ e))
        s = min(max(xi, 0.0), 1.0)
        return np.array([1.0 - s, s]), 0.0 <= xi <= 1.0
    from coupfe.operators.contact3d import point_triangle_coeff_unclassified
    w = np.asarray(point_triangle_coeff_unclassified(p, *x))
    uv = np.linalg.lstsq(np.column_stack([x[1] - x[0], x[2] - x[0]]), p - x[0], rcond=None)[0]
    return w, bool(min(uv) >= 0.0 and sum(uv) <= 1.0)


class GapTrajectory:
    """Track all committed states against ALL outward-oriented primary features.

    ``min_gap`` is the smallest signed distance of a secondary node to the primary surface: the
    distance to the closest edge or triangle, negative behind it. Where the closest point is a
    corner node or an edge between two triangles, the normals of all features that meet there
    decide the side, so a node inside a concave corner counts as penetrated. Beyond the rim of
    an open surface there is no inside, and the distance is positive. A collapsed feature gives
    ``-inf``. ``min_distance`` is the smallest distance without a sign and measures contact
    engagement. Connectivity must orient the primary normals outward (left-to-right edges in 2D,
    counterclockwise triangles viewed from outside in 3D).
    """

    def __init__(self, nodes, secondary, features):
        self.nodes = np.asarray(nodes)
        self.secondary = secondary
        self.features = [tuple(int(n) for n in feature) for feature in features]
        self.min_gap = np.inf
        self.min_distance = np.inf
        self.steps = 0
        self._at_node = {}
        for i, feature in enumerate(self.features):
            for n in feature:
                self._at_node.setdefault(n, []).append(i)

    def _side(self, pos, nodes):
        """Normal at a corner node or at an edge between triangles, given by its node ids, or None on the
        rim of an open surface. Around a corner node the triangles count by their angle there."""
        around = [i for i in self._at_node[nodes[0]] if set(nodes) <= set(self.features[i])]
        if pos.shape[1] == 2 or len(nodes) == 2:
            closed = len(around) == 2
        else:                                             # every edge at the node must join two triangles
            ends = [n for i in around for n in self.features[i] if n != nodes[0]]
            closed = all(ends.count(n) == 2 for n in ends)
        if not closed:
            return None
        total = np.zeros(pos.shape[1])
        for i in around:
            normal = _normal(pos[list(self.features[i])])
            weight = 1.0
            if pos.shape[1] == 3 and len(nodes) == 1:
                a, b = (pos[n] - pos[nodes[0]] for n in self.features[i] if n != nodes[0])
                weight = np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)
            total += weight * normal / np.linalg.norm(normal)
        return total

    def _signed_distance(self, pos, p):
        best = None
        for feature in self.features:
            x = pos[list(feature)]
            w, inside = _closest(p, x)
            delta = p - w @ x
            distance = float(np.linalg.norm(delta))
            if best is None or distance < best[0]:
                best = (distance, delta, w, inside, feature)
        distance, delta, w, inside, feature = best
        if inside:
            normal = _normal(pos[list(feature)])
        else:
            normal = self._side(pos, [n for n, wn in zip(feature, w) if wn > 1e-12])
        behind = normal is not None and float(delta @ normal) <= 0.0
        return -distance if behind else distance

    def __call__(self, step, U, rank):
        if rank != 0:
            return
        pos = self.nodes + U.reshape(self.nodes.shape)
        self.steps += 1
        if not (np.all(np.isfinite(pos))
                and all(np.linalg.norm(_normal(pos[list(f)])) > 0.0 for f in self.features)):
            self.min_gap = -np.inf
            return
        for v in self.secondary:
            gap = self._signed_distance(pos, pos[v])
            self.min_gap = min(self.min_gap, gap)
            self.min_distance = min(self.min_distance, abs(gap))

    def penetration_free(self, planned):
        """All planned steps were seen, and every signed distance was positive and finite."""
        return self.steps == planned and 0.0 < self.min_gap < np.inf
