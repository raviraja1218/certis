"""Step 6.1: the physics check. A shape at rest has no net force on its free points. A predicted shape that is
wrong has leftover forces, and they can be computed without knowing the true shape.
This is new and faster code, so it is compared with the solver.
Usage: python -m certify.residual [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import scipy.sparse as sp

from data import make_v1  # sets one thread per process before torch is loaded
from data.cases import path_of
from model import base, fast
from sim import mesh
from sim.solver import Solver
from tools import config

OUT = config.ROOT / "results" / "phase6"
PLAN = config.load(OUT / "plan.yaml")
NEAR_MM = 6.0
SMALL = 1e-6  # below this residual the plain difference is used, see plan.yaml
COMPARED_RUNS, COMPARED_STEPS, ROUNDS = 10, (1, 10, 20, 30, 40), (0, 1, 2)


class PhysicsCheck:
    """Leftover forces of any shape of one tissue. The tissue is assumed to be Neo-Hookean, as in the fast model."""

    def __init__(self, body, grip, band_width_mm):
        if body.material.law != "neo_hookean":
            raise ValueError("the physics check assumes Neo-Hookean tissue")
        self.tets, self.gradient, self.volume = body.tets, body.gradient, body.volume
        self.mu, self.lam = body.material.mu, body.material.lam
        self.scale = self.mu * config.load(config.SOLVER)["force_scale_area_mm2"]
        self.free = body.points[:, 0] > 0
        self.free[grip] = False
        self.near = self.free & (body.points[:, 0] <= band_width_mm + NEAR_MM)
        count = self.tets.size
        self.gather = sp.csr_matrix((np.ones(count), (self.tets.ravel(), np.arange(count))), shape=(len(body.points), count))
        self.soft = self.mu * self.gather @ (self.volume[:, None] * (self.gradient**2).sum(2)).ravel()

    def forces(self, x):
        """Force and local stiffness at every point, both [N, 3]. None if an element is turned over."""
        F = np.swapaxes(x[self.tets], 1, 2) @ self.gradient
        a, b, c, d, e, f, g, h, i = F.reshape(-1, 9).T
        C = np.stack([e * i - f * h, f * g - d * i, d * h - e * g, c * h - b * i, a * i - c * g, b * g - a * h,
                      b * f - c * e, c * d - a * f, a * e - b * d], 1)
        J = a * C[:, 0] + b * C[:, 1] + c * C[:, 2]
        if not (J > 0).all():
            return None
        H, log = (C / J[:, None]).reshape(-1, 3, 3), np.log(J)
        P = self.mu * (F - H) + (self.lam * log)[:, None, None] * H
        turned = self.gradient @ np.swapaxes(H, 1, 2)
        volume = self.volume[:, None, None]
        force = self.gather @ (volume * (self.gradient @ np.swapaxes(P, 1, 2))).reshape(-1, 3)
        stiff = self.gather @ (volume * (self.mu + self.lam * (1 - log))[:, None, None] * turned**2).reshape(-1, 3)
        return force, stiff + self.soft[:, None]

    def __call__(self, x):
        """Both signals of plan.yaml for one shape x, [N, 3] mm."""
        found = self.forces(np.asarray(x, float))
        if found is None:
            return {"residual": np.inf, "near_band": np.inf}
        force, stiff = np.abs(found[0]), np.abs(found[1])
        return {"residual": float(force[self.free].max() / self.scale), "near_band": float((force / stiff)[self.near].max())}


def solver_number(solver, x):
    """The solver's own residual of a shape x, computed with the solver's own code."""
    return float(np.abs(solver.body.force(x).ravel()[solver.free]).max() / solver.scale)


def gap(ours, own):
    """Relative difference, or the plain one for an almost finished shape."""
    return abs(ours - own) / (own if own > SMALL else 1.0)


def compare_run(case):
    """Differences between the new code and the solver on one validation run."""
    model = fast.FastModel(case)
    check, solver = PhysicsCheck(model.body, model.grip, case["band_width_mm"]), Solver(model.body, model.grip)
    early = {n: Solver(model.body, model.grip, {**solver.settings, "newton_max_iterations": n}) for n in ROUNDS}
    path, x = path_of(case), model.points.copy()
    worst = {"stopped": 0.0, "predicted": 0.0, "finished": 0.0, "stiffness": 0.0}
    for t in range(1, len(path)):
        move = path[t] - path[t - 1]
        if t in COMPARED_STEPS:
            for n in ROUNDS:
                shape, _, own, _ = early[n]._settle(x, move)
                worst["stopped"] = max(worst["stopped"], gap(check(shape)["residual"], own))
            shape = model.predict(path[t])
            own = solver_number(solver, shape)
            worst["predicted"] = max(worst["predicted"], gap(check(shape)["residual"], own))
            own = np.abs(model.body.stiffness(shape).diagonal().reshape(-1, 3))
            worst["stiffness"] = max(worst["stiffness"], float(np.abs(check.forces(shape)[1] - own).max() / own.max()))
        x, ok, own, _, _ = solver.step(x, move)
        if not ok:
            raise SystemExit(f"STOP: the solver did not finish run {case['seed']}")
        worst["finished"] = max(worst["finished"], gap(check(x)["residual"], own))
    return worst


def signal_run(case):
    """Worst step of both signals and of the true strain error, for one validation run."""
    model = fast.FastModel(case)
    band = mesh.band(model.points, model.body.tets, case["band_width_mm"])
    check, strain = PhysicsCheck(model.body, model.grip, case["band_width_mm"]), fast.BandStrain(model.body, band)
    true, target, moved = base.load(case, "strain_averaged", "gripper_target_mm", "displacement_mm")
    rows, seconds = [], []
    for t in PLAN["steps"]:
        x = model.predict(target[t])
        begin = time.perf_counter()
        signals = check(x)
        seconds.append(time.perf_counter() - begin)
        rows.append({**signals, "true_error": float(np.abs(strain(x) - true[t][band]).max()),
                     "residual_of_truth": check(model.points + moved[t].astype(float))["residual"]})
    return {"seed": case["seed"], **{k: max(r[k] for r in rows) for k in rows[0]}, "ms": 1000 * float(np.median(seconds))}


def picture(rows, follow):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter
    get = lambda key: np.array([r[key] for r in rows])
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained", sharey=True)
    for ax, key, label in ((axes[0], "near_band", "Signal near the band (mm)"), (axes[1], "residual", "Residual over the whole tissue")):
        ax.plot(get(key), get("true_error"), "o", ms=5, mfc="none", color="#0f8a7e")
        ax.set(xscale="log", yscale="log", xlabel=label)
        for side in (ax.xaxis, ax.yaxis):
            side.set_major_locator(LogLocator(subs=(1, 2, 5)))
            side.set_major_formatter(lambda value, _: f"{value:g}")
            side.set_minor_formatter(NullFormatter())
        ax.set_title(f"Rank correlation {follow[key]:.2f}", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("True strain error, worst step of the run")
    fig.savefig(OUT / "residual.png", dpi=130)
    plt.close(fig)


def main(workers):
    from scipy.stats import spearmanr
    begin, cases = time.time(), base.cases_of("val")
    make_v1.stay_awake()
    print(f"comparing with the solver on {COMPARED_RUNS} validation runs", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        found = list(pool.map(compare_run, cases[:COMPARED_RUNS]))
        worst = {k: max(f[k] for f in found) for k in found[0]}
        print(f"done after {time.time() - begin:.0f} s. Now the signals on all {len(cases)} validation runs", flush=True)
        rows = list(pool.map(signal_run, cases, chunksize=4))
    follow = {k: float(spearmanr([r[k] for r in rows], [r["true_error"] for r in rows])[0]) for k in ("near_band", "residual")}
    middle = lambda key: float(np.median([r[key] for r in rows]))
    good = all(config.meets("residual_match", v) for v in worst.values())
    (OUT / "residual_tests.json").write_text(json.dumps({
        "passed": good, "differences": worst, "compared_runs": COMPARED_RUNS, "correlation_with_true_error": follow,
        "median_residual_predicted": middle("residual"), "median_residual_of_true_shape": middle("residual_of_truth"),
        "check_ms": middle("ms"), "runs": rows}, indent=1))
    picture(rows, follow)
    limit = config.contract()["targets"]["residual_match"]["value"]
    print(f"\n{'compared with the solver':40}{'largest difference':>20}{'limit':>9}")
    for key, name in (("stopped", "solver stopped after 0, 1, 2 rounds"), ("predicted", "shapes of the fast model"),
                      ("finished", "finished shapes (plain difference)"), ("stiffness", "local stiffness")):
        print(f"{name:40}{worst[key]:20.1e}{limit:9.0e}")
    print(f"\nresidual of predicted shapes, median   {middle('residual'):.4f}")
    print(f"residual of true shapes, median        {middle('residual_of_truth'):.6f}")
    print(f"follows the true error, near the band  {follow['near_band']:.2f}")
    print(f"follows the true error, whole tissue   {follow['residual']:.2f}")
    print(f"time per check                         {middle('ms'):.1f} ms\n")
    print("STEP 6.1 PASSED" if good else "STEP 6.1 FAILED: the residual code must be fixed before 6.2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
