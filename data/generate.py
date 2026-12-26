"""Step 3.2 and Phase 4: make all runs of one split. It continues where it stopped.
Usage: python -m data.generate pilot_v1 [--workers 3]"""
import argparse, csv, hashlib, json, os, time

for name in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name, "1")
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from data import manifest
from data.cases import draw, path_of
from sim.record import check_shapes, record
from tools import config


def folder_of(split):
    return config.ROOT / "data" / (split if split.startswith("pilot") else f"v1/{split}")


def fingerprint():
    """Identity of the locked solver, stored in every run."""
    return hashlib.sha256((config.ROOT / "locks" / "sim.json").read_bytes()).hexdigest()


def summary(case, result):
    return {**{k: v for k, v in case.items()}, "converged_steps": int(result["converged"][1:].sum()),
            "steps": len(result["converged"]) - 1, "finished": bool(result["converged"].all()),
            "halvings": int(result["halvings"].max()), "tear_step": result["tear_step"],
            "largest_band_strain": float(np.nanmax(result["band_strain"])),
            "largest_outside_strain": float(np.nanmax(result["outside_strain"])),
            "largest_force_n": float(np.nanmax(np.linalg.norm(result["force_true_n"], axis=1))),
            "seconds": float(result["seconds"].sum())}


def one_run(job):
    """Make one run, or read its summary if it already exists. A half-written file is never kept."""
    split, seed, folder, solver = job
    case, note, file = draw(split, seed), folder / f"run_{seed}.json", folder / f"run_{seed}.npz"
    if split in manifest.splits():
        manifest.expect(case)
    if note.exists():
        old = json.loads(note.read_text())
        if old["solver"] != solver or old["case"] != case:
            raise RuntimeError(f"STOP: run {seed} was made with other settings. Use a new version folder.")
        if not old["summary"]["finished"] or file.exists():
            return old["summary"]
    result = record(case, path_of(case))
    if check_shapes(result):
        raise RuntimeError(f"STOP: run {seed} has wrong array shapes")
    row = summary(case, result)
    if row["finished"]:
        half = folder / f"run_{seed}.part"
        with open(half, "wb") as f:
            np.savez(f, **{k: v for k, v in result.items() if k != "seconds"}, case=json.dumps(case), solver=solver)
        half.replace(file)
    note.write_text(json.dumps({"solver": solver, "case": case, "summary": row}, indent=1))
    return row


def generate(split, workers, folder=None, solver=None):
    plan, folder, solver = config.contract()["splits"][split], folder or folder_of(split), solver or fingerprint()
    folder.mkdir(parents=True, exist_ok=True)
    first, wanted = plan["seed_start"], plan["count"]
    rows, seeds, start = [], list(range(first, first + wanted)), time.time()
    reserve = list(range(first + wanted, first + wanted + plan["reserve"]))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        while seeds:
            for row in pool.map(one_run, [(split, s, folder, solver) for s in seeds]):
                rows.append(row)
                state = "ok" if row["finished"] else f"FAILED at step {row['converged_steps'] + 1}"
                print(f"{len(rows):4}  seed {row['seed']}  {row['law']:12} strain {row['largest_band_strain']:.3f} / "
                      f"limit {row['tear_strain']:.3f}  {'tear' if row['tear_step'] >= 0 else '    '}  {state}"
                      f"  {(time.time() - start) / 60:.1f} min", flush=True)
            missing = wanted - sum(r["finished"] for r in rows)
            seeds, reserve = reserve[:missing], reserve[missing:]
    with open(folder / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    planned = rows[:wanted]
    totals = {"split": split, "planned": wanted, "finished_of_planned": sum(r["finished"] for r in planned),
              "finished_share": sum(r["finished"] for r in planned) / wanted,
              "usable_runs": sum(r["finished"] for r in rows), "reserve_used": len(rows) - wanted,
              "helped_by_smaller_steps": sum(r["halvings"] > 0 for r in rows), "solver": solver}
    (folder / "totals.json").write_text(json.dumps(totals, indent=1))
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split")
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    totals = generate(options.split, options.workers)
    print(json.dumps(totals, indent=1))
    if options.split.startswith("pilot"):
        good = config.meets("pilot_finished", totals["finished_share"]) and totals["usable_runs"] == totals["planned"]
        print("STEP 3.2 PASSED" if good else "STEP 3.2 FAILED")


if __name__ == "__main__":
    main()
