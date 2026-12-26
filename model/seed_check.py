"""Step 3.5: how much does the risk test depend on the random start of the training, and does the
fallback (residual plus ensemble spread) help? Run after step 3.4. It never changes that result.
Usage: python -m model.seed_check [--workers 3]"""
import argparse, json, os, time

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.stats import rankdata, spearmanr

from model.reduced import ReducedModel, Shapes, train_correction
from model.risk_test import OUT, load_pilot, measure, tissue_of
from sim import mesh
from sim.strain import Average
from tools import config

SEEDS = (0, 1, 2, 3, 4)


def one_run(job):
    """Worst step of every quantity for one run, for each network and for all of them together."""
    run, shapes, nets, steps = job
    models = [ReducedModel(shapes, net, run["case"]) for net in (None, *nets)]
    average = Average(models[0].body)
    band = mesh.band(models[0].points, models[0].body.tets, run["case"]["band_width_mm"])
    single, together = [], []
    for t in steps:
        x = [m.solve(run["target"][t]) for m in models]
        single.append([measure(m, run, place, t, average, band) for m, place in zip(models, x)])
        strain, true = np.array([average(place)[band] for place in x[1:]]), run["strain"][t][band]
        together.append({"spread": strain.std(0, ddof=1).max(), "error": np.abs(strain.mean(0) - true).max(),
                         "highest_error": abs(strain.mean(0).max() - true.max()),
                         "signal": np.mean([s["signal"] for s in single[-1][1:]])})
    worst = {k: float(max(s[k] for s in together)) for k in together[0]}
    return {"seed": run["case"]["seed"], "law": run["case"]["law"], "together": worst,
            "linear_error": max(s[0]["true_error"] for s in single),
            "single": [{k: max(s[i][k] for s in single) for k in ("signal", "true_error")} for i in range(1, len(models))]}


def compare(rows):
    single = lambda i, k: np.array([r["single"][i][k] for r in rows])
    both = lambda k: np.array([r["together"][k] for r in rows])
    linear = np.median([r["linear_error"] for r in rows])
    rank = lambda a, b: float(spearmanr(a, b)[0])
    joined = rankdata(both("signal")) + rankdata(both("spread"))
    return {"each_training": [{"seed": s, "correlation": rank(single(i, "signal"), single(i, "true_error")),
                               "neural_gain": float(1 - np.median(single(i, "true_error")) / linear)}
                              for i, s in enumerate(SEEDS)],
            "average_of_5_models": {
                "neural_gain": float(1 - np.median(both("error")) / linear),
                "correlation_residual": rank(both("signal"), both("error")),
                "correlation_spread": rank(both("spread"), both("error")),
                "correlation_residual_and_spread": rank(joined, both("error")),
                "highest_strain_residual": rank(both("signal"), both("highest_error")),
                "highest_strain_residual_and_spread": rank(joined, both("highest_error"))}}


def run_check(runs, plan, workers):
    pilot, rules, start = config.contract()["pilot_risk_test"], plan["models"], time.time()
    train, test = runs[:pilot["train"]], runs[pilot["train"]:]
    moves = np.array([r["moves"].reshape(len(r["moves"]), -1) for r in train], float)
    shapes = Shapes(moves, np.array([tissue_of(r) for r in train]), rules["linear_shapes"], rules["neural_extra_shapes"])
    nets = [train_correction(shapes, rules["neural_layers"], seed) for seed in SEEDS]
    print(f"5 trainings done, {time.time() - start:.0f} s", flush=True)
    rows = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(one_run, [(run, shapes, nets, plan["runs"]["steps"]) for run in test]):
            rows.append(row)
            print(f"{len(rows):2}/{len(test)} seed {row['seed']}, {time.time() - start:.0f} s", flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    rows = run_check(load_pilot(), config.load(OUT / "risk_plan.yaml"), parser.parse_args().workers)
    result = compare(rows)
    (OUT / "seed_check.json").write_text(json.dumps({**result, "runs": rows}, indent=1))
    print(json.dumps(result, indent=1))
    print("SEED CHECK DONE")


if __name__ == "__main__":
    main()
