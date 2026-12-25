"""Step 2.4: tear-relevant strain. For every tetrahedron, the largest stretch strain
is averaged with its neighbours, because the value in one tetrahedron depends on mesh size."""
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from tools import config


def principal(F):
    """Largest principal Green-Lagrange strain of every deformation F, shape [n, 3, 3]."""
    return np.linalg.eigvalsh((np.swapaxes(F, -1, -2) @ F - np.eye(3)) / 2)[..., -1]


class Average:
    """Volume-weighted mean over all tetrahedra whose rest centre is within the radius."""

    def __init__(self, body, radius_mm=None):
        if radius_mm is None:
            radius_mm = config.load(config.SOLVER)["strain_radius_mm"]
        self.body, self.radius = body, radius_mm
        tree = cKDTree(body.points[body.tets].mean(1))
        near = tree.query_ball_point(tree.data, radius_mm)
        rows = np.repeat(np.arange(len(near)), [len(n) for n in near])
        cols = np.concatenate([np.sort(n) for n in near]).astype(int)
        weight = sp.csr_matrix((body.volume[cols], (rows, cols)), shape=(len(near), len(near)))
        self.weight = sp.diags(1 / np.asarray(weight.sum(1)).ravel()) @ weight

    def __call__(self, x):
        """Averaged strain of every tetrahedron for point positions x, shape [M]."""
        return self.weight @ principal(self.body.F(x))
