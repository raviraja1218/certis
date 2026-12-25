"""Step 3.4: small tissue models for the risk test. Both find the shape from known inputs alone,
by searching for the lowest elastic energy among the shapes that the model can make."""
import numpy as np
import torch

from sim import materials, mesh
from sim.body import Body

SPRING = 200.0  # grip spring, as a multiple of the shear modulus, per mm


class Shapes:
    """Main shapes and extra shapes of the training runs, plus the numbers used for scaling."""

    def __init__(self, moves, tissue, linear, extra):
        """moves: [runs, T, 3N] mm. tissue: [runs, 3] Poisson ratio, thickness, grip place."""
        flat = moves.reshape(-1, moves.shape[-1])
        _, _, V = np.linalg.svd(flat, full_matrices=False)
        self.main, self.extra = V[:linear].T, V[linear:linear + extra].T
        self.z, self.h = flat @ self.main, flat @ self.extra
        self.z_scale, self.h_scale = self.z.std(0), float(self.h.std(0).max())
        self.mean, self.spread = tissue.mean(0), tissue.std(0)
        self.tissue = np.repeat((tissue - self.mean) / self.spread, moves.shape[1], 0)


def train_correction(shapes, layers, seed, steps=6000, batch=512):
    """Network that predicts the extra shapes from the main shapes and the tissue."""
    torch.manual_seed(seed)
    sizes, parts = [shapes.main.shape[1] + 3, *layers], []
    for a, b in zip(sizes, sizes[1:]):
        parts += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    net = torch.nn.Sequential(*parts, torch.nn.Linear(sizes[-1], shapes.extra.shape[1])).double()
    x = torch.tensor(np.c_[shapes.z / shapes.z_scale, shapes.tissue])
    y = torch.tensor(shapes.h / shapes.h_scale)
    optimizer = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for _ in range(steps):
        pick = torch.randint(len(x), (batch,))
        loss = ((net(x[pick]) - y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    return net


class ReducedModel:
    """net = None gives the linear model. Every run is treated as Neo-Hookean tissue."""

    def __init__(self, shapes, net, case):
        self.shapes, self.net = shapes, net
        points, tets = mesh.flap(case["thickness_mm"])
        self.points = points
        self.body = Body(points, tets, materials.make("neo_hookean", case["shear_kpa"], case["poisson"]))
        self.grip = mesh.grip(points, (80.0, case["grip_y_mm"]))
        self.dof = (3 * self.grip[:, None] + np.arange(3)).ravel()
        tissue = np.array([case["poisson"], case["thickness_mm"], case["grip_y_mm"]])
        self.tissue = torch.tensor((tissue - shapes.mean) / shapes.spread)
        self.spring = SPRING * self.body.material.mu
        self.z = np.zeros(shapes.main.shape[1])

    def _extra(self, z):
        scaled = z / torch.tensor(self.shapes.z_scale)
        rest = self.net(torch.cat([torch.zeros_like(scaled), self.tissue]))
        return (self.net(torch.cat([scaled, self.tissue])) - rest) * self.shapes.h_scale

    def move(self, z):
        u = self.shapes.main @ z
        if self.net is not None:
            with torch.no_grad():
                u = u + self.shapes.extra @ self._extra(torch.tensor(z)).numpy()
        return u

    def slope(self, z):
        if self.net is None:
            return self.shapes.main
        return self.shapes.main + self.shapes.extra @ torch.autograd.functional.jacobian(self._extra, torch.tensor(z)).numpy()

    def solve(self, target, most=40):
        """Shape for one gripper position. Starts from the shape of the last call."""
        goal = np.tile(np.asarray(target, float), len(self.grip))

        def energy(z):
            u = self.move(z)
            return self.body.energy(self.points + u.reshape(-1, 3)) + self.spring / 2 * ((u[self.dof] - goal) ** 2).sum()

        now = energy(self.z)
        for _ in range(most):
            u, J = self.move(self.z), self.slope(self.z)
            x = self.points + u.reshape(-1, 3)
            force = self.body.force(x).ravel()
            force[self.dof] += self.spring * (u[self.dof] - goal)
            K = J.T @ (self.body.stiffness(x) @ J) + self.spring * J[self.dof].T @ J[self.dof]
            size, turn = np.linalg.eigh((K + K.T) / 2)
            step = -turn @ ((turn.T @ (J.T @ force)) / np.maximum(np.abs(size), 1e-6 * np.abs(size).max()))
            part, new = 1.0, energy(self.z + step)
            while part > 1e-4 and not new < now:
                part /= 2
                new = energy(self.z + part * step)
            if not new < now:
                break
            gain, self.z, now = now - new, self.z + part * step, new
            if gain < 1e-9 * abs(now):
                break
        u = self.move(self.z)
        u[self.dof] = goal
        return self.points + u.reshape(-1, 3)
