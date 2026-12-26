"""Step 6.2: the fast model as a robot would use it. Stiffness and Poisson ratio are not given. They are estimated
at every gripper step from the noisy force and camera points up to that step. Every prediction comes with
its warning signals, and none of them needs the true shape."""
import numpy as np

from certify.residual import PhysicsCheck
from data import generate
from model import base, encoder, fast
from sim import materials, mesh
from sim.record import camera_points

WINDOW = 4                     # the force is averaged over the last 4 gripper steps
MODEL_FORCE_ERROR = 0.03       # typical force error of the fast model on normal tissue, as a share of the force
POISSON_LIMITS = (0.38, 0.49)  # an estimate outside is moved to the limit
KNOWN = ("thickness_mm", "band_width_mm", "grip_y_mm")  # all that the robot is told about the tissue
FORCE_NOISE_N = encoder.SETTINGS["force_noise_n"]       # the noise that the robot expects from its force sensor
SIGNALS = ("near_band", "network_spread", "material_spread", "noise_spread", "force_mismatch")


class LiveModel(fast.FastModel):
    """Fast model whose Poisson ratio can change between steps. The shear modulus is 1 kPa: it does not change the
    predicted shape, and the predicted force is multiplied by the estimated value afterwards."""

    def __init__(self, known):
        super().__init__({**{k: known[k] for k in KNOWN}, "shear_kpa": 1.0, "poisson": 0.45})
        self.check = PhysicsCheck(self.body, self.grip, known["band_width_mm"])
        self.band = mesh.band(self.points, self.body.tets, known["band_width_mm"])
        self.strain = fast.BandStrain(self.body, self.band)

    def set_poisson(self, poisson):
        self.lam = self.check.lam = materials.make("neo_hookean", 1.0, poisson).lam
        self.tissue = self.tissue.copy()
        self.tissue[base.TISSUE.index("poisson")] = (poisson - self.shapes.mean[0]) / self.shapes.spread[0]
        self.rest = 0.0
        self.rest = self.extra(np.zeros(self.r), slope=False)[0]

    def shape(self, z, h, target):
        u = self.shapes.main @ z + self.shapes.extra @ h
        u[self.dof] = np.tile(target, len(self.grip))
        return self.points + u.reshape(-1, 3)

    def grip_force(self, z, h, target):
        """Force of the gripper for a shear modulus of 1 kPa: the pull of the grip springs, [3] N."""
        off = np.tile(target, len(self.grip)) - self.grip_main @ z - self.grip_extra @ h
        return self.spring * off.reshape(-1, 3).sum(0)

    def each_extra(self, z):
        """Extra shapes of every single network, not averaged."""
        nets, rest, found = self.nets, self.rest, []
        for net in nets:
            self.nets, self.rest = [net], 0.0
            found.append(self.extra(z, slope=False)[0] - self.extra(np.zeros(self.r), slope=False)[0])
        self.nets, self.rest = nets, rest
        return found


def mismatch(felt, unit_force, shear_kpa):
    """Average measured force minus average predicted force over the last steps, divided by the size that
    sensor noise and the model itself would explain. About 1 is normal."""
    felt, predicted = felt.mean(0), shear_kpa * unit_force.mean(0)
    usual = np.sqrt(3 * FORCE_NOISE_N**2 / len(unit_force) + (MODEL_FORCE_ERROR * np.linalg.norm(felt))**2)
    return float(np.linalg.norm(felt - predicted) / usual)


def sensors(case):
    """What the robot has in one saved run: measured force, movement of the camera points and gripper movement."""
    with np.load(generate.folder_of(case["split"]) / f"run_{case['seed']}.npz") as data:
        felt, camera, target = data["force_measured_n"], data["camera_measured_mm"], data["gripper_target_mm"]
    points, tets = mesh.flap(case["thickness_mm"])
    return felt, camera - (camera_points(points, tets) @ points).astype(np.float32), target


def watch(known, felt, seen, target, steps):
    """Go through one run as the robot would. Returns one row for every wanted step: the predicted strain of
    the band and the warning signals. Data after a step is never used for that step."""
    model, given = LiveModel(known), np.array([[known[k] for k in encoder.KNOWN]], np.float32)
    forces, rows = [], []
    for t in range(1, max(steps) + 1):
        goal = target[t].astype(float)
        data = (felt[None], seen[None], target[None], given, t)
        found = {k: float(v[0]) for k, v in encoder.estimate(*data).items()}
        poisson = float(np.clip(found["poisson"], *POISSON_LIMITS))
        model.set_poisson(poisson)
        z, h = model.solve(goal)
        forces.append(model.grip_force(z, h, goal))
        if t not in steps:
            continue
        x, last = model.shape(z, h, goal), slice(max(1, t - WINDOW + 1), t + 1)
        strain = model.strain(x)
        row = {"step": t, "strain": strain, "x": x, **found, "near_band": model.check(x)["near_band"],
               "force_mismatch": mismatch(felt[last], np.array(forces[-WINDOW:]), found["shear_kpa"])}
        single = np.array([model.strain(model.shape(z, one, goal)) for one in model.each_extra(z)])
        row["network_spread"] = float(single.std(0, ddof=1).max())
        between = float(encoder.estimate(*data, each=True)[1].std(ddof=1))
        model.set_poisson(poisson - 0.01)
        slope = float(np.abs(model.strain(model.shape(*model.solve(goal), goal)) - strain).max()) / 0.01
        row["material_spread"] = slope * between
        row["noise_spread"] = slope * np.sqrt(max(found["poisson_uncertainty"]**2 - between**2, 0.0))
        model.last = z
        rows.append(row)
    return rows
