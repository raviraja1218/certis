"""Step 2.2: energy, force and stiffness matrix of a whole mesh. Units: N and mm."""
import numpy as np
import scipy.sparse as sp

from sim import materials, mesh


class Body:
    def __init__(self, points, tets, material):
        self.points, self.tets, self.material = points, tets, material
        self.volume = mesh.volumes(points, tets)
        edges = np.swapaxes(points[tets[:, 1:]] - points[tets[:, :1]], 1, 2)
        inner = np.linalg.inv(edges)
        self.gradient = np.concatenate([-inner.sum(1, keepdims=True), inner], 1)
        self.dof = (3 * tets[:, :, None] + np.arange(3)).reshape(len(tets), 12)
        self.rows = np.repeat(self.dof, 12, 1).ravel()
        self.cols = np.tile(self.dof, (1, 12)).ravel()

    def F(self, x):
        """Deformation of every tetrahedron, for point positions x of shape [N, 3]."""
        return np.einsum("nai,naj->nij", x[self.tets], self.gradient)

    def energy(self, x):
        return float(self.volume @ materials.energy(self.material, self.F(x)))

    def force(self, x):
        """Derivative of energy by x: the force needed to hold each point, shape [N, 3]."""
        P = materials.stress(self.material, self.F(x))
        local = self.volume[:, None, None] * np.einsum("nij,naj->nai", P, self.gradient)
        return np.bincount(self.dof.ravel(), local.ravel(), minlength=x.size).reshape(x.shape)

    def element_stiffness(self, x):
        A = materials.tangent(self.material, self.F(x))
        half = np.einsum("nijkl,nbl->nijbk", A, self.gradient, optimize=True)
        full = np.einsum("naj,nijbk->naibk", self.gradient, half, optimize=True)
        return self.volume[:, None, None] * full.reshape(-1, 12, 12)

    def stiffness(self, x):
        """Derivative of force by x, a sparse matrix of shape [3N, 3N]."""
        return sp.csc_matrix((self.element_stiffness(x).ravel(), (self.rows, self.cols)),
                             shape=(x.size, x.size))
