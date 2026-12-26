"""Step 4.5: check every saved run of data/v1 against the locked list and against the physics.
The test and out-of-range sets stay closed: only errors are reported for them, never tears or strain.
Usage: python -m data.check_v1 [--workers 3]"""
import argparse
import csv
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from data import generate, make_v1, manifest
from data.cases import path_of
from data.pilot_stats import ARRAYS, interval
from sim import materials, mesh
from sim.body import Body
from sim.record import camera_points, check_shapes, tear
from sim.strain import Average
from tools import config

OUT = config.ROOT / "results" / "phase4"
OPEN = ("train", "val", "cal")  # the other sets are opened in steps 6.4 and 6.5
KINDS = ("file missing", "settings differ from the list", "made with another solver", "wrong array shapes",
         "missing values", "step without a solution", "inverted tissue", "clamp or gripper in the wrong place",
         "strain does not fit the shape", "force does not fit the shape", "tear step does not fit the strain",
         "note differs from the data")


def largest(a, b):
    """Largest difference, relative to the largest value of b."""
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-12))


def problems(case, arrays, solver, note):
    """All problems of one loaded run, and the sums needed to measure the sensor noise."""
    found = set()
    if json.loads(str(arrays["case"])) != case or note["case"] != case:
        found.add("settings differ from the list")
    if str(arrays["solver"]) != solver or note["solver"] != solver:
        found.add("made with another solver")
    if check_shapes(arrays):
        return found | {"wrong array shapes"}, None
    if not all(np.isfinite(arrays[name]).all() for name in ARRAYS):
        return found | {"missing values"}, None
    if not arrays["converged"].all():
        found.add("step without a solution")

    points, tets = mesh.flap(case["thickness_mm"])
    body = Body(points, tets, materials.make(case["law"], case["shear_kpa"], case["poisson"]))
    held, fixed = mesh.grip(points, (80.0, case["grip_y_mm"])), mesh.clamped(points)
    moved = arrays["displacement_mm"].astype(float)
    x = points + moved
    for shape in x:
        if (np.linalg.det(body.F(shape)) <= 0).any():
            found.add("inverted tissue")
    path = path_of(case)
    if (np.abs(moved[:, fixed]).max() > 1e-6 or np.abs(moved[:, held] - path[:, None]).max() > 1e-4
            or np.abs(arrays["gripper_target_mm"] - path).max() > 1e-4 or np.abs(moved[0]).max() > 1e-6):
        found.add("clamp or gripper in the wrong place")

    band = mesh.band(points, tets, case["band_width_mm"])
    outside = np.setdiff1d(np.arange(len(tets)), band)
    average, strain = Average(body), arrays["strain_averaged"]
    for t in (10, 20, 40):
        if largest(average(x[t]), strain[t]) > 1e-4:
            found.add("strain does not fit the shape")
        if largest(body.force(x[t])[held].sum(0), arrays["force_true_n"][t]) > 1e-3:
            found.add("force does not fit the shape")
    if largest(strain[:, band].max(1), arrays["band_strain"]) > 1e-6 or largest(strain[:, outside].max(1), arrays["outside_strain"]) > 1e-6:
        found.add("strain does not fit the shape")
    step = int(arrays["tear_step"])
    if tear(strain, band, case["tear_strain"])[1] != step:
        found.add("tear step does not fit the strain")
    if note["summary"]["tear_step"] != step or abs(note["summary"]["largest_band_strain"] - arrays["band_strain"].max()) > 1e-6:
        found.add("note differs from the data")
    camera = camera_points(points, tets)
    seen = np.array([camera @ shape for shape in x])
    noise = {"camera": float(((arrays["camera_measured_mm"] - seen) ** 2).mean()),
             "force": float(((arrays["force_measured_n"] - arrays["force_true_n"]) ** 2).mean())}
    return found, noise


def check_one(job):
    case, folder, solver = job
    seed = case["seed"]
    file, note = folder / f"run_{seed}.npz", folder / f"run_{seed}.json"
    result = {"split": case["split"], "seed": seed, "problems": ["file missing"], "noise": None, "mark": None, "size": 0, "torn": None}
    if not file.exists() or not note.exists():
        return result
    with np.load(file) as data:
        arrays = {name: data[name] for name in data.files}
    found, noise = problems(case, arrays, solver, json.loads(note.read_text()))
    result.update(problems=sorted(found), noise=noise, size=file.stat().st_size,
                  mark=hashlib.sha256(arrays["displacement_mm"].tobytes()).hexdigest())
    if case["split"] in OPEN:
        result["torn"] = int(arrays["tear_step"]) >= 0
    return result


def copies(results, pilot=()):
    """Pairs of runs with exactly the same movement: inside one set, and between two sets."""
    first, inside, between = {mark: "pilot_v1" for mark in pilot}, 0, 0
    for r in results:
        if r["mark"] is None:
            continue
        if r["mark"] in first:
            inside += first[r["mark"]] == r["split"]
            between += first[r["mark"]] != r["split"]
        first.setdefault(r["mark"], r["split"])
    return inside, between


def used_runs(split):
    """Planned runs, plus the reserve runs that replaced failed ones."""
    folder = generate.folder_of(split)
    with open(folder / "index.csv") as f:
        good = [int(r["seed"]) for r in csv.DictReader(f) if r["finished"] == "True"]
    return [manifest.cases()[split, seed] for seed in good]


def report(counts, totals):
    lines = ["# Data check of data/v1 (step 4.5)", "",
             "Every saved run was read again and compared with the locked list and with the physics.", "",
             "| Set | Runs | Problems | Tears | Camera noise, mm | Force noise, N |", "|---|---|---|---|---|---|"]
    for c in counts:
        tears = f"{c['torn']} ({100 * c['tear_share']:.0f}%)" if c["torn"] != "" else "closed"
        lines.append(f"| {c['split']} | {c['runs']} | {c['problems']} | {tears} | {c['camera_noise_mm']:.3f} | {c['force_noise_n']:.4f} |")
    lines += ["", "Closed: tears of the test and out-of-range sets are not shown before steps 6.4 and 6.5.", "", "## Problems found", ""]
    lines += [f"- {name}: {count}" for name, count in totals.items()]
    return "\n".join(lines) + "\n"


def run(workers):
    solver, planned = generate.fingerprint(), manifest.splits()
    cases = [case for split in planned for case in used_runs(split)]
    jobs = [(case, generate.folder_of(case["split"]), solver) for case in cases]
    print(f"checking {len(jobs)} runs", flush=True)
    make_v1.stay_awake()
    results, start = [], time.time()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for r in pool.map(check_one, jobs, chunksize=5):
            results.append(r)
            if r["problems"]:
                print(f"PROBLEM  {r['split']} run {r['seed']}: {', '.join(r['problems'])}", flush=True)
            if len(results) % 200 == 0:
                left = (time.time() - start) / len(results) * (len(jobs) - len(results)) / 60
                print(f"{len(results):5} checked   about {left:.0f} min left", flush=True)
    pilot = [hashlib.sha256(np.load(p)["displacement_mm"].tobytes()).hexdigest()
             for p in sorted(generate.folder_of("pilot_v1").glob("run_*.npz"))]
    inside, between = copies(results, pilot)

    counts, kinds = [], Counter(kind for r in results for kind in r["problems"])
    wrong_noise = 0
    for split, plan in planned.items():
        own = [r for r in results if r["split"] == split]
        case = next(c for c in cases if c["split"] == split)
        size = {k: float(np.sqrt(np.mean([r["noise"][k] for r in own if r["noise"]]))) for k in ("camera", "force")}
        wrong_noise += abs(size["camera"] / case["camera_noise_mm"] - 1) > 0.03 or abs(size["force"] / case["force_noise_n"] - 1) > 0.03
        torn = sum(bool(r["torn"]) for r in own) if split in OPEN else ""
        low, high = interval(torn, len(own)) if split in OPEN else ("", "")
        counts.append({"split": split, "planned": plan["count"], "runs": len(own), "problems": sum(bool(r["problems"]) for r in own),
                       "torn": torn, "tear_share": torn / len(own) if split in OPEN else "", "tear_low": low, "tear_high": high,
                       "camera_noise_mm": size["camera"], "force_noise_n": size["force"], "gb": sum(r["size"] for r in own) / 1e9})
    totals = {**{kind: kinds[kind] for kind in KINDS}, "missing or extra runs": sum(abs(c["runs"] - c["planned"]) for c in counts),
              "copies inside one set": inside, "copies between two sets, pilot included": between, "sets with wrong sensor noise": wrong_noise}

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "counts.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, counts[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(counts)
    good = not any(totals.values()) and config.meets("missing_values", totals["missing values"]) and config.meets("split_leaks", between)
    (OUT / "data_check.json").write_text(json.dumps({"passed": good, "runs_checked": len(results), "problems": totals, "sets": counts}, indent=1))
    (OUT / "data_report.md").write_text(report(counts, totals))

    print(f"\n{'set':14}{'runs':>6}{'problems':>10}{'tears':>14}{'camera noise':>15}{'force noise':>14}")
    for c in counts:
        tears = f"{c['torn']} ({100 * c['tear_share']:.0f}%)" if c["torn"] != "" else "closed"
        print(f"{c['split']:14}{c['runs']:6}{c['problems']:10}{tears:>14}{c['camera_noise_mm']:12.3f} mm{c['force_noise_n']:12.4f} N")
    print()
    for name, count in totals.items():
        print(f"{count:5}  {name}")
    print("STEP 4.5 PASSED" if good else "STEP 4.5 FAILED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    run(parser.parse_args().workers)
