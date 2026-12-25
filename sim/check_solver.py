"""Step 2.3: run 50 random gripper movements and log how each one converged.
Usage: python -m sim.check_solver"""
import csv, json

import numpy as np

from sim import materials, mesh
from sim.body import Body
from sim.solver import Solver, curved_path
from tools import config

OUT = config.ROOT / "results" / "phase2"
PULL_MM, SIDE_MM, LIFT_MM, BEND_MM = (-5.0, 20.0), (-10.0, 10.0), (20.0, 45.0), (-8.0, 8.0)


def movement(seed):
    """Random tissue and movement. The path sizes are for this check only."""
    rng = np.random.default_rng(seed)
    ranges = config.load(config.RANGES)
    normal, share = ranges["normal"], ranges["pilot_law_share"]
    return {
        "seed": seed,
        "law": str(rng.choice(list(share), p=list(share.values()))),
        "shear_kpa": float(rng.uniform(*normal["shear_modulus_kpa"])),
        "poisson": float(rng.uniform(*normal["poisson_ratio"])),
        "thickness_mm": float(rng.uniform(*normal["thickness_mm"])),
        "grip_y_mm": float(rng.uniform(0.0, 50.0)),
        "pull_mm": float(rng.uniform(*PULL_MM)),
        "side_mm": float(rng.uniform(*SIDE_MM)),
        "lift_mm": float(rng.uniform(*LIFT_MM)),
        "bend_mm": float(rng.uniform(*BEND_MM)),
    }


def simulate(case, allow_halving=True):
    points, tets = mesh.flap(case["thickness_mm"])
    body = Body(points, tets, materials.make(case["law"], case["shear_kpa"], case["poisson"]))
    solver = Solver(body, mesh.grip(points, (80.0, case["grip_y_mm"])))
    path = curved_path((case["pull_mm"], case["side_mm"], case["lift_mm"]), case["bend_mm"])
    return solver, solver.run(path, allow_halving)


def problems(solver, run):
    """Physical checks on a finished run. An empty list means that all are fine."""
    body, found, held = solver.body, [], mesh.clamped(solver.body.points)
    if np.abs(run.x[:, held] - body.points[held]).max() > 0:
        found.append("clamped edge moved")
    if np.abs(run.x[:, solver.grip] - body.points[solver.grip] - run.target[:, None]).max() > 1e-9:
        found.append("gripped points left the gripper")
    if min(np.linalg.det(body.F(x)).min() for x in run.x) <= 0:
        found.append("inverted element")
    balance = body.force(run.x[-1])[held].sum(0) + run.force[-1]
    if np.abs(balance).max() > 1e-6 * np.abs(run.force[-1]).max():
        found.append("forces do not balance")
    return found


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = config.contract()["splits"]["solver_check"]
    rows, seconds = [], []
    for seed in range(split["seed_start"], split["seed_start"] + split["count"]):
        case = movement(seed)
        solver, run = simulate(case)
        finished = bool(run.converged.all())
        bad = problems(solver, run) if finished else ["did not finish"]
        seconds += list(run.seconds[1:][run.converged[1:]])
        rows.append({**{k: round(v, 4) if isinstance(v, float) else v for k, v in case.items()},
                     "converged_steps": int(run.converged[1:].sum()), "steps": len(run.converged) - 1,
                     "converged_fully": bool(finished and run.halvings.max() == 0),
                     "saved_by_halving": bool(finished and run.halvings.max() > 0),
                     "worst_residual": f"{np.nanmax(run.residual):.1e}",
                     "mean_iterations": round(float(run.iterations[1:].mean()), 2),
                     "median_step_s": round(float(np.median(run.seconds[1:])), 3),
                     "final_force_n": round(float(np.linalg.norm(run.force[-1])), 4),
                     "problems": "; ".join(bad)})
        r = rows[-1]
        print(f"{len(rows):2}/{split['count']} seed {seed} {case['law']:12} {r['converged_steps']}/{r['steps']} steps"
              f"  force {r['final_force_n']:.3f} N  {r['median_step_s']:.2f} s/step  {r['problems'] or 'ok'}", flush=True)
    with open(OUT / "solver_log.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {"movements": len(rows), "converged_fully": sum(r["converged_fully"] for r in rows),
               "saved_by_halving": sum(r["saved_by_halving"] for r in rows),
               "with_problems": sum(bool(r["problems"]) for r in rows),
               "median_step_s": round(float(np.median(seconds)), 3)}
    summary["converged_share"] = summary["converged_fully"] / summary["movements"]
    (OUT / "solver_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    good = config.meets("converged_share", summary["converged_share"]) and summary["with_problems"] == 0
    print("STEP 2.3 PASSED" if good else "STEP 2.3 FAILED")


if __name__ == "__main__":
    main()
