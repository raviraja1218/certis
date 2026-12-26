"""Step 5.3: the fast tissue model. The physics is the same as in step 5.2, but the energy is computed on about
300 chosen tetrahedra instead of 4,320, and a small network predicts where the search starts.
Usage: python -m model.fast [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from data import make_v1  # sets one thread per process before torch is loaded
from data.cases import path_of
import torch

from model import base, correction
from model.reduced import SPRING
from sim import materials, mesh
from sim.body import Body
from sim.solver import Solver
from sim.strain import Average, principal
from tools import config

ELEMENTS, STEPPER = base.MODEL / "elements.npz", base.MODEL / "stepper.pt"
COUNT = 300
START = {"layers": [64, 64], "steps": 12000, "batch": 512, "learning_rate": 2e-3, "seed": 0}
# Rules for this step, written before the official run. The speed target itself is in the contract.
MOST_LOSS = 1.25       # strain error at most 25% higher than in step 5.2
DRIFT_MM = 0.1         # step 40 reached in 40 steps or directly: the shapes differ by less than this
TIMED_RUNS = 10


def silu(a):
    s = 1 / (1 + np.exp(-a))
    return a * s, s * (1 + a * (1 - s))


def layers(net):
    return [(m.weight.detach().double().numpy().copy(), m.bias.detach().double().numpy().copy())
            for m in net if isinstance(m, torch.nn.Linear)]


@lru_cache
def parts():
    """Everything that is loaded once: shapes, networks, chosen tetrahedra."""
    shapes, nets = correction.load_model()
    return shapes, [layers(n) for n in nets]


@lru_cache
def start_network():
    saved = torch.load(STEPPER, weights_only=True)
    net = correction.network(3 + len(base.TISSUE), saved["settings"]["layers"], len(saved["main_scale"]))
    net.load_state_dict(saved["weights"])
    return layers(net), saved["move_scale"].numpy(), saved["main_scale"].numpy()


@lru_cache
def chosen():
    with np.load(ELEMENTS) as data:
        return data["elements"], data["weights"]


class FastModel:
    """Tissue of one patient case. predict() gives the shape for a gripper position."""

    def __init__(self, case, elements=None):
        self.shapes, self.nets = parts()
        elements, weights = chosen() if elements is None else elements
        self.points, tets = mesh.flap(case["thickness_mm"])
        self.body = body = Body(self.points, tets, materials.make("neo_hookean", case["shear_kpa"], case["poisson"]))
        self.mu, self.lam, self.r = body.material.mu, body.material.lam, self.shapes.main.shape[1]
        self.tissue = (np.array([case[k] for k in base.TISSUE]) - self.shapes.mean) / self.shapes.spread
        self.grip = mesh.grip(self.points, (80.0, case["grip_y_mm"]))
        self.dof = (3 * self.grip[:, None] + np.arange(3)).ravel()
        self.spring = SPRING * self.mu
        self.grip_main, self.grip_extra = self.shapes.main[self.dof], self.shapes.extra[self.dof]
        gradient, corner = body.gradient[elements], tets[elements]
        bend = lambda U: np.einsum("naim,naj->nijm", U.reshape(-1, 3, U.shape[1])[corner], gradient).reshape(9 * len(corner), -1)
        self.F_main, self.F_extra = bend(self.shapes.main), bend(self.shapes.extra)
        self.weight = weights * body.volume[elements]
        self.rest = 0.0
        self.rest = self.extra(np.zeros(self.r), slope=False)[0]
        self.last, self.searches = np.zeros(self.r), 0

    def extra(self, z, slope=True):
        """Extra shapes from the average of the networks, and their derivative by z."""
        x, value, turn = np.r_[z / self.shapes.z_scale, self.tissue], 0.0, 0.0
        for (A, a), (B, b), (C, c) in self.nets:
            p, dp = silu(A @ x + a)
            q, dq = silu(B @ p + b)
            value = value + C @ q + c
            if slope:
                turn = turn + C @ (dq[:, None] * (B @ (dp[:, None] * A[:, :self.r])))
        scale = self.shapes.h_scale / len(self.nets)
        return value * scale - self.rest, turn * scale / self.shapes.z_scale if slope else None

    def deform(self, z, h):
        """Deformation F, its cofactors and its volume change J in every chosen tetrahedron."""
        F = (self.F_main @ z + self.F_extra @ h).reshape(-1, 9) + np.eye(3).ravel()
        a, b, c, d, e, f, g, i, j = F.T
        C = np.stack([e * j - f * i, f * g - d * j, d * i - e * g, c * i - b * j, a * j - c * g, b * g - a * i,
                      b * f - c * e, c * d - a * f, a * e - b * d], 1)
        return F, C, a * C[:, 0] + b * C[:, 1] + c * C[:, 2]

    def energy(self, z, h, goal):
        F, _, J = self.deform(z, h)
        if (J <= 0).any():
            return np.inf
        log, off = np.log(J), self.grip_main @ z + self.grip_extra @ h - goal
        return self.weight @ (self.mu / 2 * ((F**2).sum(1) - 3 - 2 * log) + self.lam / 2 * log**2) + self.spring / 2 * off @ off

    def forces(self, z, h, turn):
        """Force of every chosen tetrahedron on z, [n, r], and the pieces that the stiffness needs."""
        F, C, J = self.deform(z, h)
        H, log = C / J[:, None], np.log(J)
        D = (self.F_main + self.F_extra @ turn).reshape(-1, 9, self.r)
        P = self.mu * (F - H) + (self.lam * log)[:, None] * H
        return self.weight[:, None] * (P[:, None] @ D)[:, 0], D, H, log

    def stiffness(self, D, H, log):
        """Stiffness for the main shapes, summed over the chosen tetrahedra."""
        flat, along = D.reshape(-1, self.r), (H[:, None] @ D)[:, 0]
        turned = (np.swapaxes(H.reshape(-1, 3, 3), 1, 2) @ D.reshape(-1, 3, 3 * self.r)).reshape(-1, 3, 3, self.r)
        K = self.mu * (flat.T * np.repeat(self.weight, 9)) @ flat + self.lam * (along.T * self.weight) @ along
        return K + (turned.reshape(-1, self.r).T * np.repeat(self.weight * (self.mu - self.lam * log), 9)) \
            @ np.swapaxes(turned, 1, 2).reshape(-1, self.r)

    def guess(self, target):
        net, move_scale, main_scale = start_network()
        def run(move):
            x = np.r_[move / move_scale, self.tissue]
            for A, a in net[:-1]:
                x = silu(A @ x + a)[0]
            return net[-1][0] @ x + net[-1][1]
        return (run(target) - run(np.zeros(3))) * main_scale

    def solve(self, target, most=20, start=True):
        """Main shapes with the lowest energy. Starts from the last shape or from the predicted one, whichever is better."""
        target = np.asarray(target, float)
        goal, z = np.tile(target, len(self.grip)), self.last
        h, turn = self.extra(z)
        energy = self.energy(z, h, goal)
        if start:
            z_new = self.guess(target)
            h_new, turn_new = self.extra(z_new)
            energy_new = self.energy(z_new, h_new, goal)
            if energy_new < energy:
                z, h, turn, energy = z_new, h_new, turn_new, energy_new
        self.searches = 0
        for _ in range(most):
            self.searches += 1
            force, D, H, log = self.forces(z, h, turn)
            grip, off = self.grip_main + self.grip_extra @ turn, self.grip_main @ z + self.grip_extra @ h - goal
            g = force.sum(0) + self.spring * grip.T @ off
            K = self.stiffness(D, H, log) + self.spring * grip.T @ grip
            size, axes = np.linalg.eigh((K + K.T) / 2)
            step = -axes @ ((axes.T @ g) / np.maximum(np.abs(size), 1e-6 * size[-1]))
            part = 1.0
            while part > 1e-4:
                z_new = z + part * step
                h_new, turn_new = self.extra(z_new)
                energy_new = self.energy(z_new, h_new, goal)
                if energy_new < energy:
                    break
                part /= 2
            else:
                break
            gain, z, h, turn, energy = energy - energy_new, z_new, h_new, turn_new, energy_new
            if gain < 1e-7 * abs(energy):
                break
        self.last = z
        return z, h

    def predict(self, target, start=True):
        z, h = self.solve(target, start=start)
        u = self.shapes.main @ z + self.shapes.extra @ h
        u[self.dof] = np.tile(np.asarray(target, float), len(self.grip))
        return self.points + u.reshape(-1, 3)


class BandStrain:
    """Averaged strain in the attachment band only, equal to sim.strain.Average there."""

    def __init__(self, body, band):
        weight = Average(body).weight.tocsr()[band]
        self.near = np.unique(weight.indices)
        self.weight, self.corner, self.gradient = weight[:, self.near], body.tets[self.near], body.gradient[self.near]

    def __call__(self, x):
        return self.weight @ principal(np.swapaxes(x[self.corner], 1, 2) @ self.gradient)


# ---------------------------------------------------------------- learning

def example_forces(job):
    """Force of all 4,320 tetrahedra on the main shapes, at one step of one training run."""
    case, step = job
    model = FastModel(case, (np.arange(4320), np.ones(4320)))
    z = model.shapes.main.T @ base.load(case, "displacement_mm")[0][step].ravel().astype(float)
    h, turn = model.extra(z)
    force = model.forces(z, h, turn)[0]
    return (force / np.linalg.norm(force.sum(0))).T


def pick_elements(examples, count):
    """Few tetrahedra with positive weights that give the same total force as all of them (greedy search)."""
    M, b, total = 0, 0, 0.0
    for G in examples:
        y = G.sum(1)
        M, b, total = M + G.T @ G, b + G.T @ y, total + y @ y
    x, inside = np.zeros(len(b)), []
    while len(inside) < count:
        gain = b - M @ x
        gain[inside] = -np.inf
        inside.append(int(gain.argmax()))
        while True:
            A = M[np.ix_(inside, inside)]
            new = np.linalg.solve(A + 1e-12 * np.trace(A) / len(inside) * np.eye(len(inside)), b[inside])
            if new.min() > 0:
                break
            old, bad = x[inside], new <= 0
            old = old + (old[bad] / np.maximum(old[bad] - new[bad], 1e-300)).min() * (new - old)
            keep = (old > 1e-12) & ~(bad & (old <= 1e-12))
            x[:] = 0
            inside = [e for e, k in zip(inside, keep) if k]
            x[inside] = old[keep]
        x[:] = 0
        x[inside] = new
    order = np.argsort(inside)
    return np.array(inside)[order], new[order], float(np.sqrt(max(total - 2 * b @ x + x @ M @ x, 0) / total))


def train_start():
    """Small network: gripper position and tissue to main shapes."""
    shapes, _ = parts()
    cases = base.cases_of("train")
    z = np.concatenate([base.load(c, "displacement_mm")[0].reshape(-1, 3600).astype(float) @ shapes.main for c in cases])
    moves = np.concatenate([path_of(c) for c in cases])
    tissue = np.repeat((np.array([[c[k] for k in base.TISSUE] for c in cases]) - shapes.mean) / shapes.spread, len(z) // len(cases), 0)
    move_scale, main_scale = moves.std(0), z.std(0)
    x = torch.tensor(np.c_[moves / move_scale, tissue], dtype=torch.float32)
    y = torch.tensor(z / main_scale, dtype=torch.float32)
    torch.manual_seed(START["seed"])
    net = correction.network(x.shape[1], START["layers"], y.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), START["learning_rate"], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, START["steps"])
    for _ in range(START["steps"]):
        pick = torch.randint(len(x), (START["batch"],))
        loss = ((net(x[pick]) - y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    torch.save({"weights": net.state_dict(), "settings": START, "move_scale": torch.tensor(move_scale),
                "main_scale": torch.tensor(main_scale)}, STEPPER)


# ---------------------------------------------------------------- testing

def test_run(case):
    """Errors over all 40 steps, and the difference between walking to step 40 and jumping there."""
    moved, strain, target = base.load(case, "displacement_mm", "strain_averaged", "gripper_target_mm")
    model = FastModel(case)
    average, band = Average(model.body), mesh.band(model.points, model.body.tets, case["band_width_mm"])
    rows, searches = [], []
    for t in range(1, len(target)):
        x = model.predict(target[t])
        searches.append(model.searches)
        rows.append(base.errors(x, model.points, moved[t].astype(float), strain[t], average, band))
    jump = FastModel(case).predict(target[-1])
    worst = {k: max(rows[t - 1][k] for t in base.PLAN["steps"]) for k in rows[0]}
    return {"seed": case["seed"], **worst, "shape_share": worst["shape_mm"] / float(np.linalg.norm(moved, axis=2).max()),
            "drift_mm": float(np.linalg.norm(x - jump, axis=1).max()), "searches": float(np.mean(searches)),
            "strain_by_step": [r["strain"] for r in rows]}


def measure_speed(cases):
    """Milliseconds per gripper step, one after the other in one process: solver and fast model on the same runs."""
    slow, fast, setup = [], [], []
    for number, case in enumerate(cases, 1):
        path = path_of(case)
        begin = time.perf_counter()
        model = FastModel(case)
        band = BandStrain(model.body, mesh.band(model.points, model.body.tets, case["band_width_mm"]))
        setup.append(time.perf_counter() - begin)
        for target in path[1:]:
            begin = time.perf_counter()
            band(model.predict(target))
            fast.append(time.perf_counter() - begin)
        slow += list(Solver(model.body, model.grip).run(path).seconds[1:])
        print(f"timed run {number} of {len(cases)}", flush=True)
    ms = lambda values, q: float(1000 * np.percentile(values, q))
    return {"solver_ms": ms(slow, 50), "model_ms": ms(fast, 50), "model_ms_p95": ms(fast, 95), "setup_ms": ms(setup, 50),
            "speedup": ms(slow, 50) / ms(fast, 50), "steps_timed": len(fast)}


def picture(rows, speed, accuracy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.1), layout="constrained")
    bars = left.barh(["fast model", "solver"], [speed["model_ms"], speed["solver_ms"]], color=["#0f8a7e", "#9aa4af"], height=0.5)
    left.bar_label(bars, [f"{speed['model_ms']:.1f} ms", f"{speed['solver_ms']:.0f} ms"], padding=4)
    left.set(xlabel="Time for one gripper step, median", xlim=(0, 1.15 * speed["solver_ms"]))
    steps, errors = np.arange(1, 41), np.array([r["strain_by_step"] for r in rows])
    right.fill_between(steps, *np.percentile(errors, [10, 90], axis=0), color="#cfeae6", label="10% to 90% of runs")
    right.plot(steps, np.median(errors, 0), color="#0f8a7e", label="median")
    right.set(xlabel="Gripper step", ylabel="Strain error in the band", ylim=(0, None), xlim=(1, 40))
    right.legend(frameon=False, loc="upper left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(base.OUT / "speed.png", dpi=130)
    plt.close(fig)


def main(workers):
    begin = time.time()
    make_v1.stay_awake()
    minutes = lambda: f"{(time.time() - begin) / 60:.1f} min"
    cases = base.cases_of("train")
    steps = np.random.default_rng(START["seed"]).integers(3, 41, len(cases))
    print(f"choosing {COUNT} of 4320 tetrahedra from {len(cases)} training examples", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        elements, weights, misfit = pick_elements(pool.map(example_forces, zip(cases, map(int, steps)), chunksize=8), COUNT)
    np.savez(ELEMENTS, elements=elements, weights=weights)
    print(f"force error of the choice {100 * misfit:.1f}%   {minutes()}", flush=True)
    train_start()
    print(f"start predictor trained   {minutes()}", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = list(pool.map(test_run, base.cases_of("val"), chunksize=4))
    print(f"tested on {len(rows)} validation runs   {minutes()}. Now the speed, please leave the Mac alone", flush=True)
    speed = measure_speed(base.cases_of("val")[:TIMED_RUNS])

    accuracy = correction.summary(rows)
    before = json.loads((base.OUT / "correction.json").read_text())["models"]["average"]
    linear = json.loads((base.OUT / "base.json").read_text())["counts"]["24"]["predicted"]
    drift = max(r["drift_mm"] for r in rows)
    checks = {"fast enough": config.meets("speedup", speed["speedup"]), "no drift": drift < DRIFT_MM,
              "accuracy kept": accuracy["strain_error"] <= MOST_LOSS * before["strain_error"]}
    (base.OUT / "speed.json").write_text(json.dumps({
        "passed": all(checks.values()), "checks": checks, **speed, "elements": COUNT, "force_error_of_choice": misfit,
        "drift_mm": drift, "accuracy": accuracy, "gain_over_24_shapes": 1 - accuracy["strain_error"] / linear["strain_error"],
        "searches_per_step": float(np.mean([r["searches"] for r in rows])), "runs": rows}, indent=1))
    picture(rows, speed, accuracy)

    print(f"\n{'model':22}{'shape error':>12}{'strain error':>14}{'worst 5%':>10}")
    for name, r in (("step 5.2, all 4320", before), (f"fast, {COUNT}", accuracy)):
        print(f"{name:22}{100 * r['shape_error']:11.2f}%{r['strain_error']:14.4f}{r['strain_error_p95']:10.4f}")
    print(f"\nsolver            {speed['solver_ms']:7.1f} ms per step")
    print(f"fast model        {speed['model_ms']:7.1f} ms per step, 95% under {speed['model_ms_p95']:.1f} ms")
    print(f"speed-up          {speed['speedup']:7.1f} times (target at least 10)")
    print(f"largest drift     {drift:7.4f} mm (limit {DRIFT_MM} mm)")
    print(f"new tissue setup  {speed['setup_ms']:7.0f} ms, once per case\n")
    for name, good in checks.items():
        print(f"{'yes' if good else 'NO':4} {name}")
    print("STEP 5.3 PASSED" if all(checks.values()) else "STEP 5.3 MISSED A TARGET: send me this result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
