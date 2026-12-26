"""Signed-gap check shared by the contact programs in this directory (no MPI needed)."""

import numpy as np


class GapTrajectory:
    """Track all committed states against ALL outward-oriented primary features.

    ``min_gap`` is the signed normal gap only where the normal projection lies
    inside a finite edge/triangle. Remote line/plane extensions cannot establish
    penetration. ``min_distance`` independently measures contact engagement.
    Connectivity must orient the primary normals outward (left-to-right edges
    in 2D, counterclockwise triangles viewed from outside in 3D).
    """

    def __init__(self, nodes, secondary, features):
        self.nodes = np.asarray(nodes)
        self.secondary = secondary
        self.features = features
        self.min_gap = np.inf
        self.min_distance = np.inf
        self.steps = 0

    def __call__(self, step, U, rank):
        if rank != 0:
            return
        pos = self.nodes + U.reshape(self.nodes.shape)
        for v in self.secondary:
            for feature in self.features:
                x = pos[feature]
                e = x[1] - x[0]
                delta = pos[v] - x[0]
                if pos.shape[1] == 2:
                    xi = float(delta @ e / (e @ e))
                    q = x[0] + np.clip(xi, 0, 1) * e
                    normal = np.array([-e[1], e[0]])
                    inside = 0 <= xi <= 1
                else:
                    from coupfe.operators.contact3d import point_triangle_coeff_unclassified
                    w = point_triangle_coeff_unclassified(pos[v], *x)
                    q = w @ x
                    normal = np.cross(e, x[2] - x[0])
                    uv = np.linalg.lstsq(np.column_stack([e, x[2] - x[0]]), delta,
                                         rcond=None)[0]
                    inside = min(uv) >= 0 and sum(uv) <= 1
                self.min_distance = min(self.min_distance, float(np.linalg.norm(pos[v] - q)))
                if inside:
                    gap = float(delta @ normal / np.linalg.norm(normal))
                    self.min_gap = min(self.min_gap, gap)
        self.steps += 1

    def penetration_free(self, planned):
        return self.steps == planned and self.min_gap > 0.0
