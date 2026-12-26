"""Step 4.1: write the list of all Phase 4 runs before any of them is made. Usage: python -m data.manifest"""
import csv
import hashlib
import json
import shutil
from functools import lru_cache

import numpy as np

from data.cases import NUMBERS, draw
from tools import config

FOLDER = config.ROOT / "data" / "v1_list"
FILE, PLAN = FOLDER / "manifest.csv", FOLDER / "plan.json"
GROUP = 50
TEXT = ("split", "law")
SETTINGS = {"shear_kpa": "shear_modulus_kpa", "poisson": "poisson_ratio", **{name: name for name in NUMBERS[2:]}}


def splits():
    return {name: row for name, row in config.contract()["splits"].items() if row["group"] == "main"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make():
    """One row for every planned run and every reserve run."""
    rows = []
    for split, plan in splits().items():
        for i in range(plan["count"] + plan["reserve"]):
            use = "planned" if i < plan["count"] else "reserve"
            rows.append({"use": use, "group": i // GROUP + 1 if use == "planned" else 0,
                         **draw(split, plan["seed_start"] + i)})
    return rows


def read():
    with open(FILE, newline="") as f:
        return [{k: v if k in TEXT or k == "use" else int(v) if k in ("group", "seed") else float(v)
                 for k, v in row.items()} for row in csv.DictReader(f)]


@lru_cache
def cases():
    """Settings of every run on the list, by split and seed."""
    return {(r["split"], r["seed"]): {k: v for k, v in r.items() if k not in ("use", "group")} for r in read()}


def expect(case):
    """Stop if a run is not on the list or has other settings than the list."""
    if cases().get((case["split"], case["seed"])) != case:
        raise RuntimeError(f"STOP: run {case['seed']} of {case['split']} does not match data/v1_list/manifest.csv")


def inside(value, limits):
    return any(low <= value <= high for low, high in np.atleast_2d(np.asarray(limits, float)))


def check(rows):
    """Number of problems of each kind. Every number must be zero."""
    ranges, contract = config.load(config.RANGES), config.contract()["splits"]
    planned = [r for r in rows if r["use"] == "planned"]
    others = {s for name, row in contract.items() if row["group"] != "main" for s in config.seeds(row)}
    seeds = [r["seed"] for r in rows]
    numbers = [tuple(round(r[name], 9) for name in SETTINGS) for r in rows]
    found = {
        "missing or extra planned runs": abs(len(planned) - sum(p["count"] for p in splits().values())),
        "missing or extra reserve runs": abs(len(rows) - len(planned) - sum(p["reserve"] for p in splits().values())),
        "seeds used twice": len(seeds) - len(set(seeds)),
        "seeds shared with pilot, check or control runs": len(set(seeds) & others),
        "runs with the same settings": len(numbers) - len(set(numbers)),
        "settings outside their range": 0, "wrong material law": 0, "wrong sensor noise": 0,
        "out-of-range runs that look normal": 0,
    }
    for r in rows:
        own = ranges[r["split"]] if r["split"].startswith("ood_") else {}
        wanted = {**ranges["normal"], **own}
        found["settings outside their range"] += sum(not inside(r[k], wanted[name]) for k, name in SETTINGS.items())
        found["wrong material law"] += r["law"] not in wanted["material_law"]
        found["wrong sensor noise"] += any(r[k] != wanted[k] for k in ("camera_noise_mm", "force_noise_n"))
        if own:
            values = {**{name: r[k] for k, name in SETTINGS.items()}, "material_law": r["law"],
                      "camera_noise_mm": r["camera_noise_mm"], "force_noise_n": r["force_noise_n"]}
            normal = ranges["normal"]
            changed = [name for name in own if name in values]
            same = {"material_law": lambda v: v in normal["material_law"], "camera_noise_mm": lambda v: v == normal["camera_noise_mm"],
                    "force_noise_n": lambda v: v == normal["force_noise_n"]}
            found["out-of-range runs that look normal"] += any(
                same.get(name, lambda v, n=name: normal[n][0] < v < normal[n][1])(values[name]) for name in changed)
    return found


def picture(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    normal = [r for r in rows if not r["split"].startswith("ood_")]
    views = [("shear_kpa", "tear_strain", "Stiffness, kPa", "Tear limit, strain", "ood_material", "fragile or stiff tissue"),
             ("thickness_mm", "band_width_mm", "Thickness, mm", "Attachment band, mm", "ood_shape", "new shape"),
             ("pull_mm", "lift_mm", "Pull, mm", "Lift, mm", None, None)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for ax, (x, y, xname, yname, split, label) in zip(axes, views):
        ax.scatter([r[x] for r in normal], [r[y] for r in normal], s=5, color="#9aa4af", label="normal ranges")
        if split:
            special = [r for r in rows if r["split"] == split]
            ax.scatter([r[x] for r in special], [r[y] for r in special], s=12, color="#d9480f", label=label)
        ax.set(xlabel=xname, ylabel=yname)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2, frameon=False)
    fig.savefig(FOLDER / "manifest.png", dpi=130)
    plt.close(fig)


def main():
    if FILE.exists():
        raise SystemExit("STOP: the list exists already. It is never written twice.")
    rows = make()
    found = check(rows)
    print(f"{'split':14}{'planned':>9}{'reserve':>9}{'groups':>8}   seeds")
    for split in splits():
        own = [r for r in rows if r["split"] == split]
        planned = [r for r in own if r["use"] == "planned"]
        print(f"{split:14}{len(planned):9}{len(own) - len(planned):9}{max(r['group'] for r in own):8}   {own[0]['seed']} to {own[-1]['seed']}")
    planned = sum(r["use"] == "planned" for r in rows)
    print(f"{'all':14}{planned:9}{len(rows) - planned:9}\n")
    for name, count in found.items():
        print(f"{count:5}  {name}")
    if any(found.values()):
        raise SystemExit("STEP 4.1 FAILED: nothing was written")

    pilot = config.ROOT / "data" / "pilot_v1"
    sizes = [p.stat().st_size for p in pilot.glob("run_*.npz")]
    need, free = np.mean(sizes) * planned / 1e9 if sizes else None, shutil.disk_usage(config.ROOT).free / 1e9
    FOLDER.mkdir(parents=True)
    with open(FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if read() != rows:
        raise SystemExit("STEP 4.1 FAILED: the saved list differs")
    picture(rows)
    PLAN.write_text(json.dumps({
        "planned": planned, "reserve": len(rows) - planned, "group_size": GROUP, "problems": found,
        "manifest_sha256": sha(FILE), "contract_sha256": sha(config.CONTRACT), "ranges_sha256": sha(config.RANGES),
        "solver_lock_sha256": sha(config.ROOT / "locks" / "sim.json")}, indent=1))
    print(f"\ndisk space needed about {need:.1f} GB, free {free:.0f} GB" if sizes else "\npilot run files not found, disk space not estimated")
    print(f"fingerprint of the list: {sha(FILE)[:16]}")
    if sizes and free < need + 10:
        print("WARNING: free some disk space before step 4.2")
    print("STEP 4.1 PASSED")


if __name__ == "__main__":
    main()
