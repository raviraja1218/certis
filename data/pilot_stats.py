"""Step 3.3: check the pilot data, then measure tearing and the spread of strain and force.
Usage: python -m data.pilot_stats [pilot_v1]"""
import csv, json, sys

import numpy as np

from data.generate import fingerprint, folder_of
from sim.record import check_shapes
from tools import config

OUT = config.ROOT / "results" / "phase3"
NAMES = {"neo_hookean": "Neo-Hookean", "yeoh": "Yeoh", "ogden": "Ogden"}
ARRAYS = ("displacement_mm", "strain_averaged", "gripper_target_mm", "force_true_n", "force_measured_n",
          "camera_measured_mm", "band_strain", "outside_strain")


def read(split):
    folder = folder_of(split)
    with open(folder / "index.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["finished"] == "True"]
    return rows, [np.load(folder / f"run_{r['seed']}.npz") for r in rows]


def data_problems(rows, runs):
    """Everything that would make the data unusable. An empty list means that all is fine."""
    found, solver, seen = [], fingerprint(), set()
    for row, run in zip(rows, runs):
        seed, case = row["seed"], json.loads(str(run["case"]))
        arrays = {name: run[name] for name in (*ARRAYS, "converged")}
        if str(run["solver"]) != solver:
            found.append(f"{seed}: made with another solver")
        if check_shapes(arrays):
            found.append(f"{seed}: wrong array shapes")
        if not all(np.isfinite(arrays[name]).all() for name in ARRAYS):
            found.append(f"{seed}: missing values")
        above = np.flatnonzero(arrays["band_strain"] > case["tear_strain"])
        if (int(above[0]) if len(above) else -1) != int(run["tear_step"]) or int(row["tear_step"]) != int(run["tear_step"]):
            found.append(f"{seed}: tear step does not fit the strain")
        mark = arrays["displacement_mm"][-1].tobytes()
        if mark in seen:
            found.append(f"{seed}: same result as another run")
        seen.add(mark)
    return found


def interval(hits, total, z=1.96):
    """95% Wilson interval of a share."""
    p, d = hits / total, 1 + z**2 / total
    half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / d
    return [float((p + z**2 / (2 * total)) / d - half), float((p + z**2 / (2 * total)) / d + half)]


def spread(values):
    return {f"p{q}": float(np.percentile(values, q)) for q in (5, 25, 50, 75, 95)}


def statistics(rows):
    column = lambda name: np.array([float(r[name]) for r in rows])
    torn, laws = column("tear_step") >= 0, np.array([r["law"] for r in rows])
    ratio = column("largest_band_strain") / column("tear_strain")
    return {"runs": len(rows), "torn": int(torn.sum()), "tear_share": float(torn.mean()),
            "tear_share_95": interval(int(torn.sum()), len(rows)),
            "by_law": {law: {"runs": int((laws == law).sum()), "torn": int(torn[laws == law].sum())} for law in NAMES},
            "within_10_percent_of_limit": int((np.abs(ratio - 1) < 0.1).sum()),
            "tear_step": spread(column("tear_step")[torn]) if torn.any() else None,
            "largest_band_strain": spread(column("largest_band_strain")),
            "largest_strain_outside_band": spread(column("largest_outside_strain")),
            "largest_force_n": spread(column("largest_force_n"))}


def tear_picture(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    for law, mark in (("neo_hookean", "o"), ("yeoh", "s"), ("ogden", "^")):
        for torn, colour in ((False, "#1f6f78"), (True, "#b3261e")):
            part = [r for r in rows if r["law"] == law and (int(r["tear_step"]) >= 0) == torn]
            axis.plot([float(r["tear_strain"]) for r in part], [float(r["largest_band_strain"]) for r in part], mark,
                      color=colour, mfc=colour if torn else "none", mew=1.4, ms=6)
        axis.plot([], [], mark, color="#4a4a4a", mfc="none", mew=1.4, label=NAMES[law])
    axis.plot([], [], "o", color="#b3261e", label="Torn (filled)")
    top = 1.05 * max(float(r["largest_band_strain"]) for r in rows)
    axis.plot([0, 1], [0, 1], color="#4a4a4a", lw=1)
    axis.annotate("tears above this line", (0.205, 0.215), rotation=0, xytext=(0.2, 0.05), fontsize=9,
                  arrowprops={"arrowstyle": "-", "color": "#8a8a8a", "lw": 0.8})
    axis.set(xlabel="Tear limit of the tissue", ylabel="Largest averaged strain in the band", xlim=(0.19, 0.46), ylim=(0, top))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    figure.savefig(path, dpi=200)
    plt.close(figure)


def spread_picture(rows, runs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9.6, 4), layout="constrained")
    curves = (np.array([r["band_strain"] for r in runs]),
              np.array([np.linalg.norm(r["force_true_n"], axis=1) for r in runs]))
    for axis, values, label in zip(axes, curves, ("Largest strain in the band", "Gripper force (N)")):
        steps = np.arange(values.shape[1])
        axis.plot(steps, values.T, color="#1f6f78", lw=0.6, alpha=0.25)
        low, middle, high = np.percentile(values, (5, 50, 95), axis=0)
        axis.fill_between(steps, low, high, color="#1f6f78", alpha=0.15, lw=0, label="5% to 95% of runs")
        axis.plot(steps, middle, color="#d1782b", lw=2.4, label="Median run")
        axis.set(xlabel="Gripper step", ylabel=label, xlim=(0, steps[-1]), ylim=(0, None))
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "pilot_v1"
    rows, runs = read(split)
    problems, stats = data_problems(rows, runs), statistics(rows)
    stats = {"split": split, "data_problems": problems, **stats}
    (OUT / "pilot_stats.json").write_text(json.dumps(stats, indent=1))
    tear_picture(rows, OUT / "pilot_tears.png")
    spread_picture(rows, runs, OUT / "pilot_spread.png")
    print(json.dumps(stats, indent=1))
    if problems:
        print("STEP 3.3 FAILED: the data has problems")
    elif config.meets("tear_share", stats["tear_share"]):
        print("STEP 3.3 PASSED")
    else:
        print("STEP 3.3: tear share is outside the target. Change the path length or tear range and make pilot_v2")


if __name__ == "__main__":
    main()
