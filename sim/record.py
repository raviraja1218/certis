"""Step 2.5: one complete simulated run: tissue, tear rule, camera points and force sensor.
All later data comes from record(). Array names and shapes follow the contract."""
import numpy as np
import scipy.sparse as sp

from sim import materials, mesh
from sim.body import Body
from sim.solver import Solver
from sim.strain import Average
from tools import config

CAMERA, FORCE = 1, 2  # separate random streams, so that noise never changes the tissue


def camera_points(points, tets):
    """64 marked points in an 8 x 8 grid on the top surface, as weights of shape [64, N]."""
    side = round(config.contract()["arrays"]["camera_points"] ** 0.5)
    size, faces = points.max(0), mesh.surface(tets)
    top = faces[(points[faces][:, :, 2] == size[2]).all(1)]
    corner = points[top][:, :, :2]
    edges = np.swapaxes(corner[:, 1:] - corner[:, :1], 1, 2)
    grid = (np.arange(side) + 0.5) / side
    rows, cols, weights = [], [], []
    for i, spot in enumerate(np.array([(a * size[0], b * size[1]) for a in grid for b in grid])):
        part = np.linalg.solve(edges, (spot - corner[:, 0])[:, :, None])[:, :, 0]
        share = np.column_stack([1 - part.sum(1), part])
        best = share.min(1).argmax()
        rows += [i] * 3
        cols += list(top[best])
        weights += list(share[best])
    return sp.csr_matrix((weights, (rows, cols)), shape=(side**2, len(points)))


def add_noise(values, size, seed, stream):
    return values + np.random.default_rng([seed, stream]).normal(0.0, size, values.shape)


def tear(strain, band, limit):
    """Largest averaged strain in the band at every step, and the first step above the limit (-1: none)."""
    worst = strain[:, band].max(1)
    above = np.flatnonzero(worst > limit)
    return worst, int(above[0]) if len(above) else -1


def record(case, path):
    """case: seed, law, shear_kpa, poisson, thickness_mm, band_width_mm, grip_y_mm, tear_strain,
    camera_noise_mm and force_noise_n. path: gripper movement [T, 3] mm, starting with zero.
    Steps that did not converge are filled with NaN."""
    points, tets = mesh.flap(case["thickness_mm"])
    body = Body(points, tets, materials.make(case["law"], case["shear_kpa"], case["poisson"]))
    solver = Solver(body, mesh.grip(points, (80.0, case["grip_y_mm"])))
    run = solver.run(path)
    average, camera = Average(body), camera_points(points, tets)
    strain = np.array([average(x) for x in run.x])
    seen = np.array([camera @ x for x in run.x])
    band = mesh.band(points, tets, case["band_width_mm"])
    outside = np.setdiff1d(np.arange(len(tets)), band)
    worst, tear_step = tear(np.where(run.converged[:, None], strain, 0.0), band, case["tear_strain"])
    arrays = {
        "displacement_mm": run.x - points,
        "strain_averaged": strain,
        "gripper_target_mm": run.target,
        "force_true_n": run.force,
        "force_measured_n": add_noise(run.force, case["force_noise_n"], case["seed"], FORCE),
        "camera_measured_mm": add_noise(seen, case["camera_noise_mm"], case["seed"], CAMERA),
        "band_strain": worst,
        "outside_strain": strain[:, outside].max(1),
        "residual": run.residual,
    }
    for name, values in arrays.items():
        if name != "gripper_target_mm":
            values[~run.converged] = np.nan
    arrays = {name: values.astype(np.float32) for name, values in arrays.items()}
    arrays["converged"] = run.converged
    return {**arrays, "tear_step": tear_step, "halvings": run.halvings, "seconds": run.seconds}


def check_shapes(result):
    """Compare every array with the contract. Returns the names of wrong ones."""
    contract, settings = config.contract(), config.load(config.SOLVER)
    size = {"T": settings["gripper_steps"] + 1, "N": contract["mesh"]["points"],
            "M": contract["mesh"]["tetrahedra"], "C": contract["arrays"]["camera_points"]}
    wrong = []
    for name, shape in contract["arrays"]["shapes"].items():
        wanted = tuple(size.get(s, s) for s in shape)
        kind = np.bool_ if name == "converged" else np.dtype(contract["precision"]["storage"])
        if result[name].shape != wanted or result[name].dtype != kind:
            wrong.append(name)
    return wrong
