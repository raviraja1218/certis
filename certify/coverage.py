"""Step 6.4: the 200 test runs are opened once. Does the true strain stay below prediction plus margin?
Nothing is chosen or changed here. Rules: results/phase6/plan.yaml.
Usage: python -m certify.coverage [--workers 3]"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from certify import calibrate, live
from certify.residual import OUT, PLAN
from data import make_v1
from data.pilot_stats import interval
from model import encoder, fast
from tools import config

FILE, RUNS = OUT / "coverage_test.json", OUT / "test_runs.npz"


def unsaved_changes():
    """Files that decide the result but are not committed. The test runs stay closed while there are any."""
    return subprocess.run(["git", "status", "--porcelain", "certify", "model", "results/phase6"], cwd=config.ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()


def follow_run(case):
    """Everything that is measured on one run: margin signals, true strain, and the errors of Phase 5."""
    row, plain = calibrate.follow_run(case), fast.test_run(case)
    felt, seen, target = live.sensors(case)
    known = np.array([[case[k] for k in encoder.KNOWN]], np.float32)
    shear = [encoder.estimate(felt[None], seen[None], target[None], known, t)["shear_kpa"][0] for t in PLAN["steps"]]
    return {**row, "tear_strain": case["tear_strain"], "model_strain_error": plain["strain"], "model_shape_error": plain["shape_share"],
            "shear_errors": np.abs(np.array(shear) / case["shear_kpa"] - 1)}


def covered(table, margin):
    """One answer per run: the true strain is never above the bound, at no step and no place in the band."""
    return (table["missed"] <= margin).all(1)


def share(hits):
    hits = np.asarray(hits)
    return {"runs": int(hits.sum()), "of": len(hits), "share": float(hits.mean()), "range_95": [float(v) for v in interval(int(hits.sum()), len(hits))]}


def tears(table, margin):
    """Alarms compared with the true tears."""
    limit = table["tear_strain"][:, None]
    torn, alarm = table["highest_true"] > limit, table["highest_predicted"] + margin > limit
    first = lambda hit: np.where(hit.any(1), hit.argmax(1), 99)
    tear, warned = torn.any(1), first(alarm) <= first(torn)
    return {"torn_runs": int(tear.sum()), "alarm_in_time": int(warned[tear].sum()), "safe_runs": int((~tear).sum()),
            "false_alarms": int(alarm[~tear].any(1).sum())}


def judge(table, margin):
    normal, strict, plain = margin(table), margin(table, strict=True), np.full(table["missed"].shape, margin.plain)
    main, high = share(covered(table, normal)), table["highest_predicted"] > 0.15
    return {"passed": config.meets("coverage", main["share"]), "coverage": main, "coverage_95_bound": share(covered(table, strict)),
            "coverage_plain_margin": share(covered(table, plain)),
            "average_margin": {"CERTIS": float(normal.mean()), "plain": margin.plain},
            "average_margin_at_high_strain": {"CERTIS": float(normal[high].mean()), "plain": margin.plain},
            "largest_excess_strain": float((table["missed"] - normal).max()),
            "tears": {"no margin": tears(table, 0.0), "CERTIS": tears(table, normal), "plain": tears(table, plain)},
            "model": {"strain_error": float(np.median(table["model_strain_error"])), "shape_error": float(table["model_shape_error"].mean()),
                      "stiffness_error": float(np.median(table["shear_errors"]))}}


def picture(table, margin, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    teal, orange, red = "#0f8a7e", "#d1782b", "#c92a2a"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
    used = np.sort((table["missed"] / margin(table)).max(1))
    place, inside = np.arange(1, len(used) + 1), used <= 1
    left.plot(place[inside], used[inside], ".", ms=5, color=teal, label=f"inside the bound: {inside.sum()} runs")
    left.plot(place[~inside], used[~inside], "x", ms=5, color=red, label=f"outside: {(~inside).sum()} runs")
    left.axhline(1, color="#222", lw=1)
    left.set(xlabel="Test runs, smallest first", ylabel="Share of the margin that was needed", ylim=(0, None))
    left.legend(frameon=False, loc="upper left")
    low, high = config.contract()["targets"]["coverage"]["value"]
    right.axvspan(100 * low, 100 * high, color="#eef2f4")
    right.text(50 * (low + high), 2.62, "accepted for the 90% bound", ha="center", fontsize=9, color="#4a4a4a")
    rows = (("coverage", "CERTIS\n90% bound", teal), ("coverage_95_bound", "CERTIS\n95% bound", teal), ("coverage_plain_margin", "plain margin\n90% bound", orange))
    for y, (key, name, color) in zip((2, 1, 0), rows):
        r = result[key]
        right.plot([100 * v for v in r["range_95"]], [y, y], color=color, lw=2)
        right.plot(100 * r["share"], y, "o", ms=8, color=color)
        right.text(100 * r["share"], y + 0.16, f"{100 * r['share']:.1f}%", ha="center", color="#222")
    right.set(yticks=(2, 1, 0), yticklabels=[r[1] for r in rows], xlabel="Test runs inside the bound, %, with 95% range", ylim=(-0.5, 2.85), xlim=(min(75, 100 * result["coverage"]["range_95"][0] - 3), 100))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "coverage_test.png", dpi=130)
    plt.close(fig)


def main(workers):
    if FILE.exists():
        raise SystemExit("STOP: the test runs were opened already. They are used once and the result stays as it is")
    if unsaved_changes():
        raise SystemExit("STOP: commit these files first, then open the test runs:\n" + unsaved_changes())
    begin = time.time()
    make_v1.stay_awake()
    cases = calibrate.cases_of("test", open_splits=("test",))
    print(f"opening {len(cases)} test runs", flush=True)
    found = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for row in pool.map(follow_run, cases, chunksize=2):
            found.append(row)
            if len(found) % 50 == 0:
                print(f"{len(found)} of {len(cases)} runs   {(time.time() - begin) / 60:.1f} min", flush=True)
    table, margin = {k: np.array([f[k] for f in found]) for k in found[0]}, calibrate.Margin()
    np.savez_compressed(RUNS, **table)
    result = judge(table, margin)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    FILE.write_text(json.dumps({**result, "opened_at_commit": commit}, indent=1))
    picture(table, margin, result)

    print(f"\n{'bound':28}{'runs inside':>14}{'coverage':>10}{'95% range':>16}")
    for key, name in (("coverage", "CERTIS, 90% bound"), ("coverage_95_bound", "CERTIS, 95% bound"), ("coverage_plain_margin", "plain margin, 90% bound")):
        r = result[key]
        print(f"{name:28}{r['runs']:7} of {r['of']}{100 * r['share']:9.1f}%{100 * r['range_95'][0]:9.0f} to {100 * r['range_95'][1]:.0f}%")
    print(f"\nlargest strain above the bound   {max(result['largest_excess_strain'], 0):.4f}")
    print(f"average margin                   {result['average_margin']['CERTIS']:.4f}   plain {margin.plain:.4f}")
    print(f"\n{'tears':14}{'alarm in time':>15}{'false alarms':>15}")
    for name, t in result["tears"].items():
        print(f"{name:14}{t['alarm_in_time']:8} of {t['torn_runs']:<4}{t['false_alarms']:8} of {t['safe_runs']:<4}")
    before = {k: json.loads((config.ROOT / "results" / "phase5" / f).read_text()) for k, f in (("speed", "speed.json"), ("encoder", "encoder.json"))}
    accuracy, m = before["speed"]["accuracy"], result["model"]
    print(f"\n{'fast model of Phase 5':28}{'validation':>12}{'test':>9}")
    print(f"{'strain error, median':28}{accuracy['strain_error']:12.4f}{m['strain_error']:9.4f}")
    print(f"{'shape error':28}{100 * accuracy['shape_error']:11.2f}%{100 * m['shape_error']:8.2f}%")
    print(f"{'stiffness error, median':28}{100 * before['encoder']['stiffness_error']:11.1f}%{100 * m['stiffness_error']:8.1f}%")
    print("\nSTEP 6.4 PASSED" if result["passed"] else "\nSTEP 6.4 MISSED ITS TARGET: change nothing and send me this result")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
