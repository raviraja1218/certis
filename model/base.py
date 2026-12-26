"""Step 5.1: the main shapes of the tissue, learned from the 1,000 training runs, and the linear model built on them.
Usage: python -m model.base [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np

from data import generate, make_v1, manifest
from model.reduced import ReducedModel
from sim import mesh
from sim.strain import Average
from tools import config

OUT, MODEL = config.ROOT / "results" / "phase5", config.ROOT / "model" / "v1"
PLAN = config.load(OUT / "plan.yaml")
TISSUE = ("poisson", "thickness_mm", "grip_y_mm")


def cases_of(split):
    """Settings of the planned runs of one split. Phase 5 may only read training and validation runs."""
    if split not in PLAN["data"].values():
        raise ValueError(f"{split} is closed in Phase 5")
    return [c for (s, seed), c in manifest.cases().items()
            if s == split and seed < config.contract()["splits"][s]["seed_start"] + config.contract()["splits"][s]["count"]]


def load(case, *names):
    with np.load(generate.folder_of(case["split"]) / f"run_{case['seed']}.npz") as data:
        return [data[name] for name in names]


def learn(movements, saved):
    """Main shapes of all movements, most important first. Reads one run at a time, so memory stays small.
    movements: one array [T, 3N] per run. Returns shapes [3N, saved] and the share of motion each one holds."""
    total = 0
    for u in movements:
        u = np.asarray(u, float)
        total = total + u.T @ u
    size, shapes = np.linalg.eigh(total)
    size, shapes = size[::-1], shapes[:, ::-1][:, :saved]
    top = np.abs(shapes).argmax(0)
    return shapes * np.sign(shapes[top, np.arange(saved)]), size[:saved] / size.sum()


@dataclass
class Linear:
    """The first shapes, in the form that ReducedModel needs."""
    main: np.ndarray
    mean: np.ndarray
    spread: np.ndarray


def saved_shapes(count):
    with np.load(MODEL / "basis.npz") as data:
        return Linear(data["shapes"][:, :count].astype(float), data["tissue_mean"], data["tissue_spread"])


def errors(x, points, moved, strain, average, band):
    """Shape and strain error of one predicted shape x."""
    found = average(x)[band]
    return {"shape_mm": float(np.sqrt(((x - points - moved) ** 2).sum(1).mean())),
            "largest_shape_mm": float(np.linalg.norm(x - points - moved, axis=1).max()),
            "strain": float(np.abs(found - strain[band]).max()),
            "highest_strain": float(abs(found.max() - strain[band].max()))}


def test_run(job):
    """Best possible and predicted error of the linear model for one run."""
    case, count = job
    shapes = saved_shapes(count)
    model = ReducedModel(shapes, None, case)
    moved, strain, target = load(case, "displacement_mm", "strain_averaged", "gripper_target_mm")
    moved, band = moved.astype(float), mesh.band(model.points, model.body.tets, case["band_width_mm"])
    average, size = Average(model.body), np.linalg.norm(moved, axis=2).max()
    row = {"seed": case["seed"], "shapes": count, "largest_movement_mm": float(size)}
    for name in ("best", "predicted"):
        rows = []
        for t in PLAN["steps"]:
            u = moved[t].ravel()
            x = model.points + (shapes.main @ (shapes.main.T @ u)).reshape(-1, 3) if name == "best" else model.solve(target[t])
            rows.append(errors(x, model.points, moved[t], strain[t], average, band))
        worst = {k: max(r[k] for r in rows) for r in rows for k in r}
        row[name] = {**worst, "shape_share": worst["shape_mm"] / float(size)}
    return row


def summary(rows):
    result = {}
    for name in ("best", "predicted"):
        get = lambda key: np.array([r[name][key] for r in rows])
        share = get("shape_share")
        result[name] = {"shape_error": float(share.mean()), "shape_error_p95": float(np.percentile(share, 95)),
                        "shape_error_worst": float(share.max()), "shape_mm": float(get("shape_mm").mean()),
                        "strain_error": float(np.median(get("strain"))), "highest_strain_error": float(np.median(get("highest_strain")))}
    return result


def choose(results):
    """The rule of plan.yaml."""
    good = [n for n in PLAN["shape_counts"] if config.meets("shape_error", results[str(n)]["predicted"]["shape_error"])]
    return PLAN["main_shapes"] if PLAN["main_shapes"] in good else (good or PLAN["shape_counts"][-1:])[0]


def picture(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    counts = PLAN["shape_counts"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for ax, key, factor, label in ((axes[0], "shape_error", 100, "Shape error, % of largest movement"),
                                   (axes[1], "strain_error", 1, "Strain error in the band, median")):
        for name, color, text in (("predicted", "#0f8a7e", "predicted by the linear model"), ("best", "#9aa4af", "best possible with these shapes")):
            ax.plot(counts, [factor * results[str(n)][name][key] for n in counts], "o-", color=color, label=text)
        ax.set(xlabel="Number of main shapes", ylabel=label, xticks=counts, ylim=(0, None))
        ax.spines[["top", "right"]].set_visible(False)
    limit = 100 * config.contract()["targets"]["shape_error"]["value"]
    axes[0].axhline(limit, color="#c92a2a", ls="--", lw=1)
    axes[0].text(counts[-1], limit, "target", color="#c92a2a", ha="right", va="bottom")
    axes[0].set_ylim(0, 1.15 * max(limit, 100 * results[str(counts[0])]["predicted"]["shape_error"]))
    axes[1].legend(frameon=False)
    fig.savefig(OUT / "base_error.png", dpi=130)
    plt.close(fig)


def main(workers):
    start, train = time.time(), cases_of("train")
    print(f"learning the main shapes from {len(train)} training runs", flush=True)
    shapes, share = learn((load(c, "displacement_mm")[0].reshape(-1, 3600) for c in train), PLAN["shapes_saved"])
    tissue = np.array([[c[k] for k in TISSUE] for c in train])
    MODEL.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(MODEL / "basis.npz", shapes=shapes.astype(np.float32), share=share,
                        tissue_mean=tissue.mean(0), tissue_spread=tissue.std(0), train_seeds=[c["seed"] for c in train])
    print(f"done after {(time.time() - start) / 60:.1f} min. Testing on the validation runs", flush=True)

    make_v1.stay_awake()
    results, rows = {}, []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for count in PLAN["shape_counts"]:
            found = list(pool.map(test_run, [(c, count) for c in cases_of("val")], chunksize=4))
            rows += found
            results[str(count)] = {"motion_held": float(share[:count].sum()), **summary(found)}
            p = results[str(count)]["predicted"]
            print(f"{count:3} shapes   shape error {100 * p['shape_error']:.2f}%   strain error {p['strain_error']:.4f}"
                  f"   {(time.time() - start) / 60:.1f} min", flush=True)
    chosen = choose(results)
    value = results[str(chosen)]["predicted"]["shape_error"]
    good = config.meets("shape_error", value)
    (OUT / "base.json").write_text(json.dumps({"passed": good, "chosen": chosen, "shape_error": value,
                                               "counts": results, "runs": rows}, indent=1))
    picture(results)
    print(f"\n{'shapes':>6}{'motion held':>13}{'shape error':>13}{'worst 5%':>10}{'worst':>8}{'strain error':>14}{'highest strain':>16}")
    for n in PLAN["shape_counts"]:
        r, p = results[str(n)], results[str(n)]["predicted"]
        print(f"{n:6}{100 * r['motion_held']:12.3f}%{100 * p['shape_error']:12.2f}%{100 * p['shape_error_p95']:9.2f}%{100 * p['shape_error_worst']:7.2f}%"
              f"{p['strain_error']:14.4f}{p['highest_strain_error']:16.4f}")
    print(f"\nchosen: {chosen} shapes, shape error {100 * value:.2f}% (target below 5%)")
    print("STEP 5.1 PASSED" if good else "STEP 5.1 MISSED ITS TARGET: record it and continue")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
