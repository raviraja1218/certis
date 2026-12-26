"""Step 6.3: from warning signals to a safety margin on strain. The signal weights come from the validation runs,
the final size of the margin from the 200 calibration runs. Rules: results/phase6/plan.yaml.
Usage: python -m certify.calibrate [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
from scipy.optimize import linprog

from certify import live
from certify.residual import OUT, PLAN
from data import generate, make_v1, manifest
from sim import mesh
from tools import config

FILE, RUNS = OUT / "calib_v1.json", OUT / "calibration_runs.npz"
PARTS = ("constant", "near_band", "network_spread", "material_spread", "noise_spread")
STEPS = range(1, 41)
SMALLEST = 1e-4  # size is never below this strain, so a score can always be computed
LEVEL = 1 - config.contract()["calibration"]["alpha"]


def cases_of(split, open_splits=("val", "cal")):
    """Settings of the planned runs of one split. Only the validation and calibration runs are open in this step."""
    if split not in open_splits:
        raise ValueError(f"{split} is closed in this step")
    plan = config.contract()["splits"][split]
    return [c for (s, seed), c in manifest.cases().items() if s == split and seed < plan["seed_start"] + plan["count"]]


def follow_run(case):
    """Signals and true errors of one run at all 40 steps. The prediction itself never sees the true strain."""
    rows = live.watch({k: case[k] for k in live.KNOWN}, *live.sensors(case), STEPS)
    points, tets = mesh.flap(case["thickness_mm"])
    with np.load(generate.folder_of(case["split"]) / f"run_{case['seed']}.npz") as data:
        true = data["strain_averaged"][1:, mesh.band(points, tets, case["band_width_mm"])]
    strain = np.array([r["strain"] for r in rows])
    return {**{k: np.array([r[k] for r in rows]) for k in live.SIGNALS}, "missed": (true - strain).max(1),
            "highest_predicted": strain.max(1), "highest_true": true.max(1).astype(float)}


def follow(cases, pool, begin):
    """One table [runs, 40] for every quantity."""
    found = []
    for run in pool.map(follow_run, cases, chunksize=2):
        found.append(run)
        if len(found) % 50 == 0:
            print(f"{cases[0]['split']}: {len(found)} of {len(cases)} runs   {(time.time() - begin) / 60:.1f} min", flush=True)
    return {k: np.array([f[k] for f in found]) for k in found[0]}


def stack(table):
    """The parts of size, side by side: [..., 5]."""
    return np.stack([np.ones_like(table["near_band"]) if k == "constant" else table[k] for k in PARTS], -1)


def quantile_fit(X, y, level):
    """Weights that are not negative, so that X @ weights is above about this share of y."""
    unit, (count, parts) = X.mean(0), X.shape
    cost = np.r_[np.zeros(parts), np.full(count, level), np.full(count, 1 - level)] / count
    found = linprog(cost, A_eq=np.hstack([X / unit, np.eye(count), -np.eye(count)]), b_eq=y, bounds=(0, None), method="highs")
    if not found.success:
        raise RuntimeError(f"STOP: no weights found, {found.message}")
    return found.x[:parts] / unit


def fit_weights(table):
    worst = table["missed"].argmax(1)
    runs = np.arange(len(worst))
    return quantile_fit(stack(table)[runs, worst], table["missed"][runs, worst], LEVEL)


def size_of(table, weights):
    return np.maximum(stack(table) @ weights, SMALLEST)


def scores(table, size):
    """One score per run: the worst step."""
    return (table["missed"] / size).max(1)


def margin_factor(values, alpha):
    """The conformal quantile: the k-th smallest score, k = ceil((n + 1)(1 - alpha))."""
    rank = config.conformal_rank(len(values), alpha)
    return float(np.sort(values)[rank - 1]) if rank <= len(values) else np.inf


class Margin:
    """The frozen safety margin. Steps 6.4, 6.5 and Phase 7 use this and nothing else."""

    def __init__(self, file=FILE):
        saved = json.loads(file.read_text())
        self.weights = np.array([saved["weights"][k] for k in PARTS])
        self.q, self.q95, self.plain = saved["q"], saved["q95"], saved["plain_margin"]

    def __call__(self, table, strict=False):
        """Margin on strain for one step or for whole tables of signals. strict gives the 95% bound."""
        return (self.q95 if strict else self.q) * size_of(table, self.weights)


def picture(values, rank, table, weights, q, plain):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    teal, orange, red = "#0f8a7e", "#d1782b", "#c92a2a"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    order = np.sort(values)
    left.plot(np.arange(1, len(order) + 1), order, ".", ms=5, color=teal)
    left.plot(rank, q, "o", ms=9, mfc="none", mew=2, color=red)
    left.annotate(f"number {rank}: q = {q:.2f}", (rank, q), (0.35 * len(order), q), color=red, va="center",
                  arrowprops={"arrowstyle": "-", "color": red, "lw": 1})
    left.set(xlabel="Calibration runs, smallest score first", ylabel="Score of the run")
    margin, steps = q * size_of(table, weights), np.array(STEPS)
    right.fill_between(steps, *np.percentile(margin, [10, 90], axis=0), color="#cfeae6", label="10% to 90% of runs")
    right.plot(steps, np.median(margin, 0), color=teal, label="CERTIS margin, median")
    right.axhline(plain, color=orange, ls="--", lw=1.5, label="plain margin")
    right.set(xlabel="Gripper step", ylabel="Safety margin on strain", ylim=(0, None), xlim=(1, 40))
    right.legend(frameon=False, loc="upper left")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "calibration.png", dpi=130)
    plt.close(fig)


def main(workers):
    begin, contract = time.time(), config.contract()["calibration"]
    if FILE.exists():
        raise SystemExit("STOP: the margin exists already. It is computed once and then stays as it is")
    make_v1.stay_awake()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        val = follow(cases_of("val"), pool, begin)
        weights = fit_weights(val)
        print("weights fixed: " + "   ".join(f"{k} {w:.4g}" for k, w in zip(PARTS, weights)), flush=True)
        cal = follow(cases_of("cal"), pool, begin)
    values = scores(cal, size_of(cal, weights))
    rank = config.conformal_rank(len(values), contract["alpha"])
    q, q95 = margin_factor(values, contract["alpha"]), margin_factor(values, contract["alpha_fallback"])
    plain = margin_factor(cal["missed"].max(1), contract["alpha"])
    margin, high = q * size_of(cal, weights), cal["highest_predicted"] > 0.15
    share = (stack(cal) * weights).mean((0, 1))
    good = len(values) == 200 and rank == contract["rank_for_200_runs"] and np.isfinite(q) and int((values <= q).sum()) == rank
    FILE.write_text(json.dumps({
        "passed": bool(good), "weights": dict(zip(PARTS, map(float, weights))), "q": q, "q95": q95, "rank": rank,
        "calibration_runs": len(values), "plain_margin": plain, "plain_margin_95": margin_factor(cal["missed"].max(1), contract["alpha_fallback"]),
        "average_margin": float(margin.mean()), "average_margin_at_high_strain": float(margin[high].mean()),
        "share_of_size": dict(zip(PARTS, map(float, share / share.sum()))), "scores": [float(v) for v in values]}, indent=1))
    np.savez_compressed(RUNS, **{f"{name}_{k}": v for name, t in (("val", val), ("cal", cal)) for k, v in t.items()})
    picture(values, rank, cal, weights, q, plain)

    print(f"\n{'part of the margin':22}{'weight':>10}{'share':>9}")
    for name, w, s in zip(PARTS, weights, share / share.sum()):
        print(f"{name:22}{w:10.4f}{100 * s:8.0f}%")
    print(f"\ncalibration runs           {len(values)}")
    print(f"q, number {rank} of {len(values)}       {q:.3f}   (95% bound: {q95:.3f})")
    print(f"\n{'average margin on strain':28}{'all steps':>10}{'strain above 0.15':>20}")
    print(f"{'CERTIS':28}{margin.mean():10.4f}{margin[high].mean():20.4f}")
    print(f"{'plain, always the same':28}{plain:10.4f}{plain:20.4f}")
    print("\nSTEP 6.3 PASSED" if good else "\nSTEP 6.3 FAILED: the margin must be fixed before 6.4")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
