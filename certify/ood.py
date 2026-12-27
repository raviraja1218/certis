"""Step 6.5: the four out-of-range sets are opened once. How well does the margin hold on tissue that it was not
calibrated for, with and without the online rule? Rules: results/phase6/plan.yaml.
Usage: python -m certify.ood [--workers 3]"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from certify import calibrate, coverage
from certify.residual import OUT, PLAN
from data import make_v1
from tools import config

FILE, RUNS = OUT / "coverage_ood.json", OUT / "ood_runs.npz"
SETS = {"ood_material": "Fragile, very soft or stiff", "ood_model": "Wrong material law", "ood_shape": "Thick tissue, narrow band", "ood_noise": "Noisy sensors"}
MEMORY = 8  # gripper steps


def recent_worst(mismatch):
    """Largest force mismatch of the last 8 steps, for every step of [runs, steps]."""
    return np.stack([mismatch[:, max(0, t - MEMORY + 1):t + 1].max(1) for t in range(mismatch.shape[1])], 1)


def online(table, margin):
    """The margin that grows when the measured force does not fit the prediction."""
    return margin(table) * np.maximum(1.0, recent_worst(table["force_mismatch"]))


def stop_limit():
    """Force mismatch above which the robot stops, from the calibration runs."""
    with np.load(calibrate.RUNS) as data:
        return calibrate.margin_factor(data["cal_force_mismatch"].max(1), config.contract()["calibration"]["alpha_fallback"])


def first(hit):
    """First step of every run where something happens. 99 means never."""
    return np.where(hit.any(1), hit.argmax(1), 99)


def judge(table, margin, limit):
    wide, stop = online(table, margin), table["force_mismatch"] > limit
    kept = table["missed"] <= wide
    safe = kept.all(1) | (first(stop) <= first(~kept))
    tear, bound = table["tear_strain"][:, None], lambda m: table["highest_predicted"] + m > table["tear_strain"][:, None]
    torn = table["highest_true"] > tear
    hurt, calm = torn.any(1), ~torn.any(1)
    in_time = lambda alarm: {"in_time": int((first(alarm) <= first(torn))[hurt].sum()), "torn_runs": int(hurt.sum()),
                             "false_alarms": int(alarm[calm].any(1).sum()), "safe_runs": int(calm.sum())}
    return {"frozen": coverage.share(coverage.covered(table, margin(table))), "online": coverage.share(coverage.covered(table, wide)),
            "online_and_stop": coverage.share(safe), "plain": coverage.share(coverage.covered(table, np.full(wide.shape, margin.plain))),
            "stopped": coverage.share(stop.any(1)), "median_stop_step": int(np.median(first(stop)[stop.any(1)]) + 1) if stop.any() else None,
            "average_margin": {"frozen": float(margin(table).mean()), "online": float(wide.mean())},
            "median_missed_strain": float(np.median(table["missed"].max(1))),
            "warnings": {"no margin": in_time(bound(0.0)), "frozen": in_time(bound(margin(table))), "online_and_stop": in_time(bound(wide) | stop)}}


def picture(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    teal, orange, grey = "#0f8a7e", "#d1782b", "#8a949e"
    fig, ax = plt.subplots(figsize=(9.5, 4.8), layout="constrained")
    names = {"test": "Normal tissue (test runs)", **SETS}
    marks = (("plain", "plain margin", "s", orange, 0.27), ("frozen", "CERTIS, frozen margin", "o", grey, 0.09),
             ("online", "CERTIS, online margin", "o", teal, -0.09), ("online_and_stop", "CERTIS, online margin and stop alarm", "D", "#1f3d5a", -0.27))
    for i, name in enumerate(names):
        y = len(names) - 1 - i
        for key, text, mark, color, move in marks:
            r = results[name][key]
            ax.plot([100 * v for v in r["range_95"]], [y + move] * 2, color=color, lw=1.5)
            ax.plot(100 * r["share"], y + move, mark, color=color, ms=6, label=text if i == 0 else None)
    ax.axvline(100 * config.contract()["targets"]["ood_coverage"]["value"], color="#c92a2a", ls="--", lw=1)
    ax.text(84, len(names) - 0.52, "target for the unfamiliar sets", color="#c92a2a", fontsize=9, ha="right")
    ax.set(yticks=range(len(names)), yticklabels=list(names.values())[::-1], xlim=(0, 101), ylim=(-0.5, len(names) - 0.35), xlabel="Runs that stay inside the bound, %, with 95% range")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.13), ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "coverage_ood.png", dpi=130)
    plt.close(fig)


def main(workers):
    if FILE.exists():
        raise SystemExit("STOP: these runs were opened already. They are used once and the result stays as it is")
    if coverage.unsaved_changes():
        raise SystemExit("STOP: commit these files first, then open the runs:\n" + coverage.unsaved_changes())
    begin, margin, limit, tables, notes = time.time(), calibrate.Margin(), stop_limit(), {}, {}
    make_v1.stay_awake()
    with np.load(coverage.RUNS) as data:
        tables["test"] = {k: data[k] for k in data.files}
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for name in SETS:
            cases = calibrate.cases_of(name, open_splits=tuple(SETS))
            tables[name] = {**calibrate.follow(cases, pool, begin), "tear_strain": np.array([c["tear_strain"] for c in cases])}
            notes[name] = np.array([c["shear_kpa"] for c in cases])
    np.savez_compressed(RUNS, **{f"{n}__{k}": v for n in SETS for k, v in {**tables[n], "shear_kpa": notes[n]}.items()})
    results = {name: judge(t, margin, limit) for name, t in tables.items()}
    kinds = {"soft (below 2 kPa)": notes["ood_material"] < 2, "stiff (above 15 kPa)": notes["ood_material"] > 15}
    parts = {k: judge({n: v[pick] for n, v in tables["ood_material"].items()}, margin, limit) for k, pick in kinds.items() if pick.any()}
    met = {name: config.meets("ood_coverage", results[name]["online"]["share"]) for name in SETS}
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=config.ROOT, capture_output=True, text=True).stdout.strip()
    FILE.write_text(json.dumps({"target_met": met, "stop_limit": limit, "sets": results, "material_groups": parts, "opened_at_commit": commit}, indent=1))
    picture(results)

    percent = lambda r: f"{100 * r['share']:.0f}%"
    print(f"\n{'runs inside the bound':30}{'plain':>7}{'frozen':>9}{'online':>9}{'+ stop':>9}   target 85%")
    for name, text in {"test": "Normal tissue (test runs)", **SETS}.items():
        r = results[name]
        print(f"{text:30}{percent(r['plain']):>7}{percent(r['frozen']):>9}{percent(r['online']):>9}{percent(r['online_and_stop']):>9}   {'' if name == 'test' else 'met' if met[name] else 'MISSED'}")
    for text, r in parts.items():
        print(f"   {text + ', ' + str(r['online']['of']):27}{percent(r['plain']):>7}{percent(r['frozen']):>9}{percent(r['online']):>9}{percent(r['online_and_stop']):>9}")
    print(f"\nstop limit of the force mismatch: {limit:.2f}")
    print(f"\n{'':30}{'margin':>8}{'online':>8}{'stopped':>9}{'step':>6}{'tears warned: none':>21}{'frozen':>10}{'online + stop':>15}")
    for name, text in {"test": "Normal tissue (test runs)", **SETS}.items():
        r = results[name]
        w = {k: f"{v['in_time']}/{v['torn_runs']}" for k, v in r["warnings"].items()}
        print(f"{text:30}{r['average_margin']['frozen']:8.4f}{r['average_margin']['online']:8.4f}{percent(r['stopped']):>9}{r['median_stop_step'] or '-':>6}{w['no margin']:>21}{w['frozen']:>10}{w['online_and_stop']:>15}")
    print(f"\nSTEP 6.5 COMPLETE: {sum(met.values())} of 4 sets reach the target of 85%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
