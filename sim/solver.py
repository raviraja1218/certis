"""Step 2.3: Newton solver. The gripper moves in small steps, and after every step
the free points settle where no net force acts on them."""
import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla

from sim import mesh
from tools import config


@dataclass
class Run:
    x: np.ndarray           # positions, [T, N, 3] mm. Step 0 is the rest shape
    target: np.ndarray      # gripper movement, [T, 3] mm
    force: np.ndarray       # force of the gripper on the tissue, [T, 3] N
    converged: np.ndarray   # [T]
    residual: np.ndarray    # largest leftover force / force scale, [T]
    iterations: np.ndarray  # Newton iterations, [T]
    halvings: np.ndarray    # how often the gripper step was halved, [T]
    seconds: np.ndarray     # [T]


class Solver:
    def __init__(self, body, grip_points, settings=None, hold=None):
        """hold: optional [N, 3] mask of fixed directions. The default clamps the edge and the grip."""
        self.body, self.grip = body, np.asarray(grip_points)
        self.settings = settings or config.load(config.SOLVER)
        self.scale = body.material.mu * self.settings["force_scale_area_mm2"]
        fixed = np.zeros(body.points.shape, bool)
        fixed[mesh.clamped(body.points)] = True
        fixed[self.grip] = True
        self.fixed = fixed if hold is None else np.asarray(hold, bool)
        self.free = np.flatnonzero(~self.fixed.ravel())
        number = np.full(body.points.size, -1)
        number[self.free] = np.arange(len(self.free))
        rows, cols = number[body.rows], number[body.cols]
        self.keep = (rows >= 0) & (cols >= 0)
        self.rows, self.cols = rows[self.keep], cols[self.keep]

    def _solve(self, local, right, shift=0.0):
        n = len(self.free)
        K = sp.csc_matrix((local.ravel()[self.keep], (self.rows, self.cols)), shape=(n, n))
        if shift:
            K = (K + sp.eye(n) * shift * K.diagonal().mean()).tocsc()
        factor = sla.splu(K, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                          options={"SymmetricMode": True})
        return factor.solve(right)

    def _downhill(self, local, force):
        """Newton direction. A small stiffness is added if the plain one points uphill."""
        for shift in (0.0, 1e-3, 1e-2, 1e-1, 1.0):
            try:
                move = self._solve(local, -force, shift)
            except RuntimeError:
                continue
            if np.isfinite(move).all() and move @ force < 0:
                return move
        return -force / self.body.material.mu

    def _settle(self, x, grip_move):
        """Move the gripper once and let the tissue settle. Returns x, ok, residual, iterations."""
        s, body = self.settings, self.body
        guess = np.zeros(x.shape)
        guess[self.grip] = grip_move
        local = body.element_stiffness(x)
        pulled = np.einsum("nij,nj->ni", local, guess.ravel()[body.dof])
        right = body.force(x).ravel() + np.bincount(body.dof.ravel(), pulled.ravel(), minlength=x.size)
        guess = guess.ravel()
        try:
            guess[self.free] = self._solve(local, -right[self.free])
        except RuntimeError:
            return x, False, np.inf, 0
        x = x + guess.reshape(x.shape)
        energy = body.energy(x)
        if not np.isfinite(energy):
            return x, False, np.inf, 0
        for iteration in range(s["newton_max_iterations"] + 1):
            force = body.force(x).ravel()[self.free]
            residual = np.abs(force).max() / self.scale
            if residual <= s["newton_relative_tolerance"]:
                return x, True, residual, iteration
            if iteration == s["newton_max_iterations"]:
                break
            move = np.zeros(x.size)
            move[self.free] = self._downhill(body.element_stiffness(x), force)
            move, slope = move.reshape(x.shape), move[self.free] @ force
            part = 1.0
            for _ in range(s["line_search_max_halvings"] + 1):
                new = body.energy(x + part * move)
                if new <= energy + 1e-4 * part * slope + 1e-13 * abs(energy):
                    break
                part *= s["line_search_shrink"]
            else:
                break
            x, energy = x + part * move, new
        return x, False, residual, iteration

    def step(self, x, move, allow_halving=True):
        """One gripper step from any settled shape x. Closed-loop control uses this directly.
        Returns the new shape, whether it converged, the residual, iterations and halvings."""
        for halvings in range(self.settings["step_max_halvings"] + 1 if allow_halving else 1):
            new, ok, used = x, True, 0
            for _ in range(2**halvings):
                new, ok, residual, count = self._settle(new, np.asarray(move, float) / 2**halvings)
                used += count
                if not ok:
                    break
            if ok:
                break
        return new, ok, residual, used, halvings

    def run(self, path, allow_halving=True):
        """path: gripper movement at every step, [T, 3] mm, starting with zero."""
        path = np.asarray(path, float)
        if np.abs(path[0]).max() > 0:
            raise ValueError("the path must start at zero")
        steps, body = len(path), self.body
        out = Run(np.repeat(body.points[None], steps, 0), path, np.zeros((steps, 3)),
                  np.zeros(steps, bool), np.full(steps, np.nan), np.zeros(steps, int),
                  np.zeros(steps, int), np.zeros(steps))
        out.converged[0], out.residual[0] = True, 0.0
        x = body.points.copy()
        for t in range(1, steps):
            start = time.perf_counter()
            new, ok, residual, used, halvings = self.step(x, path[t] - path[t - 1], allow_halving)
            out.residual[t], out.iterations[t], out.halvings[t] = residual, used, halvings
            out.seconds[t] = time.perf_counter() - start
            if not ok:
                break
            x = new
            x[self.grip] = np.where(self.fixed[self.grip], body.points[self.grip] + path[t], x[self.grip])
            out.x[t], out.converged[t] = x, True
            out.force[t] = body.force(x)[self.grip].sum(0)
        return out


def curved_path(end_mm, bend_mm=0.0, steps=None):
    """Gripper path from zero to end_mm that swings sideways by bend_mm half way."""
    if steps is None:
        steps = config.load(config.SOLVER)["gripper_steps"]
    t = np.linspace(0, 1, steps + 1)[:, None]
    path = t * np.asarray(end_mm, float) + bend_mm * np.sin(np.pi * t) * np.array([0.0, 1.0, 0.0])
    path[0] = 0.0
    return path
