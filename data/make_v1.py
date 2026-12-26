"""Steps 4.2 to 4.4: make the runs of the locked list in groups of 50. Stop with Ctrl + C, start again to continue.
Only the progress is shown, never strain or tears, so that nobody looks at the test results too early.
Usage: python -m data.make_v1 4.2 [--workers 3]"""
import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from data import generate, manifest
from tools import config

OUT = config.ROOT / "results" / "phase4"
STEPS = {"4.2": (("train", "val"), "train_val_finished"),
         "4.3": (("cal", "test"), "cal_test_finished"),
         "4.4": (("ood_material", "ood_model", "ood_shape", "ood_noise"), "ood_finished")}


def quiet():
    """Workers finish their run after Ctrl + C. Only the main program reacts."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def stay_awake():
    """On a Mac: no sleep while this program runs. It ends together with the program."""
    if shutil.which("caffeinate"):
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())], start_new_session=True)


def exists(folder, seed):
    note = folder / f"run_{seed}.json"
    if not note.exists():
        return False
    return (folder / f"run_{seed}.npz").exists() or not json.loads(note.read_text())["summary"]["finished"]


def make_split(split, pool, clock):
    """Make all planned runs of one split, then replace failed runs from the reserve, in order."""
    own = [r for r in manifest.read() if r["split"] == split]
    planned = [r for r in own if r["use"] == "planned"]
    reserve = [r["seed"] for r in own if r["use"] == "reserve"]
    folder, solver = generate.folder_of(split), generate.fingerprint()
    folder.mkdir(parents=True, exist_ok=True)
    groups = [[r["seed"] for r in planned if r["group"] == g] for g in range(1, max(r["group"] for r in planned) + 1)]
    rows = []

    def make(seeds, name):
        new = [s for s in seeds if not exists(folder, s)]
        start = time.time()
        done = list(pool.map(generate.one_run, [(split, s, folder, solver) for s in seeds]))
        rows.extend(done)
        if new:
            clock["runs"] += len(new)
            clock["seconds"] += time.time() - start
        clock["left"] -= len(new)
        left = clock["left"] * clock["seconds"] / clock["runs"] / 60 if clock["runs"] else 0
        failed = [r["seed"] for r in done if not r["finished"]]
        print(f"{split:13} {name:15} {sum(r['finished'] for r in done):3} of {len(seeds)} finished"
              f"{'' if new else ', made earlier'}{f', FAILED {failed}' if failed else ''}   about {left:.0f} min left", flush=True)

    for number, seeds in enumerate(groups, 1):
        make(seeds, f"group {number} of {len(groups)}")
    missing = sum(not r["finished"] for r in rows)
    while missing and reserve:
        seeds, reserve = reserve[:missing], reserve[missing:]
        make(seeds, "reserve")
        missing = len(planned) - sum(r["finished"] for r in rows)

    with open(folder / "index.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    first = rows[:len(planned)]
    totals = {"split": split, "planned": len(planned), "finished_of_planned": sum(r["finished"] for r in first),
              "finished_share": sum(r["finished"] for r in first) / len(planned),
              "usable_runs": sum(r["finished"] for r in rows), "reserve_used": len(rows) - len(planned),
              "helped_by_smaller_steps": sum(r["halvings"] > 0 for r in rows),
              "failures": [{"seed": r["seed"], "stopped_after_step": r["converged_steps"]} for r in rows if not r["finished"]],
              "size_gb": round(sum(p.stat().st_size for p in folder.glob("*.npz")) / 1e9, 3), "solver": solver}
    (folder / "totals.json").write_text(json.dumps(totals, indent=1))
    return totals


def run(step, workers):
    splits, target = STEPS[step]
    if not (config.ROOT / "locks" / "data_v1_list.json").exists():
        raise SystemExit("STOP: lock data/v1_list first")
    if any((config.ROOT / "locks" / f"data_{name}.json").exists() for name in ("v1", *(f"v1_{s}" for s in splits))):
        raise SystemExit("STOP: this data is locked already")
    left = sum(not exists(generate.folder_of(r["split"]), r["seed"]) for r in manifest.read()
               if r["split"] in splits and r["use"] == "planned")
    print(f"step {step}: {left} runs to make. Stop with Ctrl + C, the same command continues.", flush=True)
    stay_awake()
    clock = {"runs": 0, "seconds": 0.0, "left": left}
    pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=quiet)
    try:
        report = [make_split(split, pool, clock) for split in splits]
    except KeyboardInterrupt:
        print("\nStopping. The runs in progress are being finished, about 20 seconds.", flush=True)
        pool.shutdown(wait=True, cancel_futures=True)
        raise SystemExit("STOPPED. Everything finished so far is saved. Start the same command to continue.")
    except BaseException:
        pool.shutdown(wait=False, cancel_futures=True)
        raise
    pool.shutdown()
    OUT.mkdir(parents=True, exist_ok=True)
    good = all(config.meets(target, t["finished_share"]) and t["usable_runs"] == t["planned"] for t in report)
    (OUT / f"step_{step.replace('.', '_')}.json").write_text(json.dumps({"passed": good, "splits": report}, indent=1))
    print()
    for t in report:
        print(f"{t['split']:13} {t['finished_of_planned']} of {t['planned']} planned runs finished, {t['reserve_used']} from the reserve, "
              f"{t['helped_by_smaller_steps']} helped by smaller steps, {t['size_gb']:.2f} GB")
    print(f"STEP {step} PASSED" if good else f"STEP {step} FAILED")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=list(STEPS))
    parser.add_argument("--workers", type=int, default=3)
    options = parser.parse_args()
    run(options.step, options.workers)
