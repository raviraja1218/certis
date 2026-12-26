"""Step 6.2: can the warning signals tell when the model is wrong? The force mismatch must separate tissue with
another material law from normal tissue, on the validation and pilot runs. Rules: results/phase6/plan.yaml.
Usage: python -m certify.signals [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from data import generate, make_v1
from certify import live
from certify.residual import OUT, PLAN
from model import base
from sim import mesh
from tools import config

NAMES = {"near_band": "Leftover force near the band (mm)", "network_spread": "Spread of the three networks",
         "material_spread": "Spread from the material estimate", "noise_spread": "Spread from sensor noise"}


def cases_of(split):
    """Settings of all finished runs. Only the validation and pilot runs are open in this step."""
    if split not in PLAN["step_6_2"]["data"]:
        raise ValueError(f"{split} is closed in step 6.2")
    if split == "val":
        return base.cases_of("val")
    notes = [json.loads(f.read_text()) for f in sorted(generate.folder_of(split).glob("run_*.json"))]
    return [n["case"] for n in notes if n["summary"]["finished"]]


def test_run(case):
    """All signals of one run, and the true errors for comparison."""
    begin = time.perf_counter()
    rows = live.watch({k: case[k] for k in live.KNOWN}, *live.sensors(case), PLAN["steps"])
    seconds = time.perf_counter() - begin
    points, tets = mesh.flap(case["thickness_mm"])
    band = mesh.band(points, tets, case["band_width_mm"])
    with np.load(generate.folder_of(case["split"]) / f"run_{case['seed']}.npz") as data:
        true = data["strain_averaged"][:, band]
    keep = []
    for row in rows:
        off = true[row["step"]] - row["strain"]
        keep.append({**{k: row[k] for k in ("step", *live.SIGNALS, "shear_kpa", "poisson")}, "true_error": float(np.abs(off).max()),
                     "strain_missed": float(off.max()), "highest_predicted": float(row["strain"].max()),
                     "highest_true": float(true[row["step"]].max())})
    return {"split": case["split"], "seed": case["seed"], "law": case["law"], "shear_kpa": case["shear_kpa"],
            "seconds": seconds, "steps": keep}


def auroc(wrong, normal):
    """Chance that a wrong run has a higher score than a normal run. 0.5 is guessing, 1 is perfect."""
    wrong, normal = np.asarray(wrong, float)[:, None], np.asarray(normal, float)[None]
    return float(((wrong > normal) + 0.5 * (wrong == normal)).mean())


def likely_range(wrong, normal, draws=5000):
    rng, wrong, normal = np.random.default_rng(0), np.asarray(wrong), np.asarray(normal)
    values = [auroc(rng.choice(wrong, len(wrong)), rng.choice(normal, len(normal))) for _ in range(draws)]
    return [float(v) for v in np.percentile(values, (2.5, 97.5))]


def table(runs, name):
    """One signal of all runs at all steps, [runs, steps]."""
    return np.array([[s[name] for s in r["steps"]] for r in runs])


def judge(runs):
    from scipy.stats import spearmanr
    law, score = np.array([r["law"] for r in runs]), {k: table(runs, k).max(1) for k in (*live.SIGNALS, "true_error")}
    normal, wrong, value = law == "neo_hookean", law != "neo_hookean", table(runs, "force_mismatch")
    main = score["force_mismatch"]
    return {
        "auroc": auroc(main[wrong], main[normal]), "auroc_95": likely_range(main[wrong], main[normal]),
        "auroc_yeoh": auroc(main[law == "yeoh"], main[normal]), "auroc_ogden": auroc(main[law == "ogden"], main[normal]),
        "auroc_by_step": [auroc(v[wrong], v[normal]) for v in value.T],
        "auroc_of_other_signals": {k: auroc(score[k][wrong], score[k][normal]) for k in NAMES},
        "normal_runs": int(normal.sum()), "wrong_runs": int(wrong.sum()),
        "median_mismatch": {"normal": float(np.median(main[normal])), "wrong": float(np.median(main[wrong]))},
        "median_true_error": {"normal": float(np.median(score["true_error"][normal])), "wrong": float(np.median(score["true_error"][wrong]))},
        "follows_true_error_normal": {k: float(spearmanr(score[k][normal], score["true_error"][normal])[0]) for k in live.SIGNALS}}


def pictures(runs, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import LogLocator, NullFormatter
    law, score = np.array([r["law"] for r in runs]), table(runs, "force_mismatch").max(1)
    teal, orange = "#0f8a7e", "#d1782b"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    rng = np.random.default_rng(0)
    for i, name in enumerate(("neo_hookean", "yeoh", "ogden")):
        values = score[law == name]
        left.plot(i + rng.uniform(-0.18, 0.18, len(values)), values, "o", ms=5, mfc="none", color=orange if i else teal)
        left.plot([i - 0.28, i + 0.28], [np.median(values)] * 2, color="#222", lw=2)
        left.text(i + 0.3, np.median(values), f"{np.median(values):.1f}", va="center", fontsize=9)
    left.set(xticks=range(3), xticklabels=["Normal\n(Neo-Hookean)", "Yeoh", "Ogden"], ylabel="Force mismatch, worst step of the run", ylim=(0, None), xlim=(-0.5, 2.6))
    left.set_title(f"AUROC {result['auroc']:.2f}", fontsize=11)
    limit = config.contract()["targets"]["wrong_material_auroc"]["value"]
    right.plot(PLAN["steps"], result["auroc_by_step"], "o-", color=teal)
    right.axhline(limit, color="#c92a2a", ls="--", lw=1)
    right.text(4, limit + 0.01, "target for the whole run", color="#c92a2a", va="bottom")
    right.axhline(0.5, color="#9aa4af", lw=1)
    right.text(40, 0.49, "guessing", color="#6b7580", va="top", ha="right")
    right.set(xlabel="Gripper step", ylabel="AUROC using this step only", ylim=(0.3, 1.02), xticks=PLAN["steps"])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "force_mismatch.png", dpi=130)
    plt.close(fig)

    normal = [r for r in runs if r["law"] == "neo_hookean"]
    error = table(normal, "true_error").max(1)
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.4), layout="constrained", sharey=True)
    for ax, (name, text) in zip(axes.ravel(), NAMES.items()):
        ax.plot(table(normal, name).max(1), error, "o", ms=4, mfc="none", color=teal)
        ax.set(xscale="log", yscale="log", xlabel=text)
        ax.set_title(f"Rank correlation {result['follows_true_error_normal'][name]:.2f}", fontsize=11)
        for side in (ax.xaxis, ax.yaxis):
            side.set_major_locator(LogLocator(subs=(1, 2, 5)))
            side.set_major_formatter(lambda value, _: f"{value:g}")
            side.set_minor_formatter(NullFormatter())
        ax.spines[["top", "right"]].set_visible(False)
    fig.supylabel("True strain error, worst step of the run", fontsize=10)
    fig.savefig(OUT / "signals.png", dpi=130)
    plt.close(fig)


def main(workers):
    begin, runs = time.time(), []
    make_v1.stay_awake()
    cases = cases_of("val") + cases_of("pilot_v1")
    print(f"watching {len(cases)} runs as the robot would, all 40 steps", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for run in pool.map(test_run, cases, chunksize=2):
            runs.append(run)
            if len(runs) % 50 == 0:
                print(f"{len(runs)} of {len(cases)} runs   {(time.time() - begin) / 60:.1f} min", flush=True)
    result = judge(runs)
    good = config.meets("wrong_material_auroc", result["auroc"])
    (OUT / "signals.json").write_text(json.dumps({"passed": good, **result, "runs": runs}, indent=1))
    pictures(runs, result)
    low, high = result["auroc_95"]
    print(f"\nnormal runs {result['normal_runs']}, runs with another material law {result['wrong_runs']}\n")
    print(f"{'':26}{'normal':>9}{'wrong law':>11}")
    print(f"{'force mismatch, median':26}{result['median_mismatch']['normal']:9.2f}{result['median_mismatch']['wrong']:11.2f}")
    print(f"{'true strain error, median':26}{result['median_true_error']['normal']:9.4f}{result['median_true_error']['wrong']:11.4f}")
    print(f"\nAUROC of the force mismatch  {result['auroc']:.2f}   (95% range {low:.2f} to {high:.2f}, target at least 0.80)")
    print(f"   Yeoh {result['auroc_yeoh']:.2f}   Ogden {result['auroc_ogden']:.2f}")
    print("by step  " + "  ".join(f"{t}: {v:.2f}" for t, v in zip(PLAN["steps"], result["auroc_by_step"])))
    print("\nsignal              finds wrong law   follows the error on normal tissue")
    for name in live.SIGNALS:
        found = result["auroc"] if name == "force_mismatch" else result["auroc_of_other_signals"][name]
        print(f"{name:20}{found:15.2f}{result['follows_true_error_normal'][name]:18.2f}")
    print("\nSTEP 6.2 PASSED" if good else "\nSTEP 6.2 MISSED ITS TARGET: record it, report it and continue")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
