"""Step 2.5: check the tear rule and the sensors, and measure the time per step.
Usage: python -m sim.check_sensors"""
import json, platform, resource, sys

import numpy as np

from sim import mesh
from sim.check_solver import movement
from sim.record import CAMERA, FORCE, add_noise, camera_points, check_shapes, record, tear
from sim.solver import curved_path
from tools import config

OUT = config.ROOT / "results" / "phase2"
SEEDS = (1000, 1002, 1004, 1007, 1009, 1017, 1025)  # five Neo-Hookean runs, one Ogden and one Yeoh


def full_case(seed):
    """A movement of step 2.3 with the tear limit, band and noise added."""
    normal, rng = config.load(config.RANGES)["normal"], np.random.default_rng([seed, 9])
    case = movement(seed)
    path = curved_path((case["pull_mm"], case["side_mm"], case["lift_mm"]), case["bend_mm"])
    return {**case, "tear_strain": float(rng.uniform(*normal["tear_strain"])),
            "band_width_mm": float(rng.uniform(*normal["band_width_mm"])),
            "camera_noise_mm": normal["camera_noise_mm"], "force_noise_n": normal["force_noise_n"]}, path


def same(a, b):
    return all(np.array_equal(a[k], b[k], equal_nan=np.asarray(a[k]).dtype.kind == "f") for k in a if k != "seconds")


def sensor_checks(case, path, result):
    points, tets = mesh.flap(case["thickness_mm"])
    camera, band = camera_points(points, tets), mesh.band(points, tets, case["band_width_mm"])
    marks = camera @ points
    exact = result["displacement_mm"].astype(float) + points
    seen = np.array([camera @ x for x in exact])
    camera_noise = add_noise(np.zeros((400, 64, 3)), case["camera_noise_mm"], 1, CAMERA)
    force_noise = add_noise(np.zeros((25600, 3)), case["force_noise_n"], 1, FORCE)
    strain = result["strain_averaged"]
    peak = float(strain[:, band].max())
    by_hand = next((t for t in range(len(strain)) if strain[t, band].max() > 0.6 * peak), -1)
    other = record({**case, "seed": case["seed"] + 1}, path)
    return {
        "same_seed_same_arrays": same(result, record(case, path)),
        "other_seed_changes_only_noise": bool(
            np.array_equal(result["displacement_mm"], other["displacement_mm"])
            and not np.array_equal(result["camera_measured_mm"], other["camera_measured_mm"])
            and not np.array_equal(result["force_measured_n"], other["force_measured_n"])),
        "shapes_match_contract": check_shapes(result) == [],
        "camera_points_on_top": bool(np.allclose(marks[:, 2], points[:, 2].max()) and len(np.unique(marks.round(6), axis=0)) == 64),
        "camera_noise_mm": float(camera_noise.std()), "camera_noise_wanted_mm": case["camera_noise_mm"],
        "camera_noise_in_run_mm": float((result["camera_measured_mm"] - seen).std()),
        "force_noise_n": float(force_noise.std()), "force_noise_wanted_n": case["force_noise_n"],
        "tear_found_at_the_right_step": tear(strain, band, 0.6 * peak)[1] == by_hand,
        "no_tear_exactly_at_the_limit": tear(strain, band, peak)[1] == -1,
    }


def passed(c):
    return all(v for v in c.values() if isinstance(v, bool)) \
        and abs(c["camera_noise_mm"] / c["camera_noise_wanted_mm"] - 1) < 0.02 \
        and abs(c["camera_noise_in_run_mm"] / c["camera_noise_wanted_mm"] - 1) < 0.05 \
        and abs(c["force_noise_n"] / c["force_noise_wanted_n"] - 1) < 0.02


def picture(case, result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    points, tets = mesh.flap(case["thickness_mm"])
    faces, x, step = mesh.surface(tets), points + result["displacement_mm"][-1], np.arange(len(result["converged"]))
    total, count = np.zeros(len(points)), np.zeros(len(points))
    np.add.at(total, tets, result["strain_averaged"][-1][:, None])
    np.add.at(count, tets, 1)
    top = max(2 * float(result["band_strain"].max()), 0.1)
    colours = plt.cm.viridis(np.clip((total / count)[faces].mean(1) / top, 0, 1))
    figure = plt.figure(figsize=(12, 4.2))
    axis = figure.add_axes((0.0, 0.02, 0.40, 0.90), projection="3d", computed_zorder=False)
    skin = Poly3DCollection(x[faces], facecolors=colours, edgecolors="#00000030", linewidths=0.2)
    axis.add_collection3d(skin)
    skin.set_clip_on(False)
    axis.scatter(*result["camera_measured_mm"][-1].T, s=9, color="#e4572e", depthshade=False, zorder=5)
    low, high = np.minimum(x.min(0), 0), x.max(0)
    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]),
             title="Last step with camera points (red), in mm")
    axis.set_box_aspect(high - low, zoom=1.0)
    axis.view_init(22, -120)
    bar = figure.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, top), "viridis"), cax=figure.add_axes((0.405, 0.2, 0.01, 0.55)),
                          extend="max")
    bar.set_label("Averaged strain")
    left = figure.add_axes((0.51, 0.15, 0.20, 0.72))
    for i, (name, colour) in enumerate(zip("xyz", ("#1f6f78", "#d1782b", "#6a51a3"))):
        left.plot(step, result["force_true_n"][:, i], color=colour, lw=1.6, label=name)
        left.plot(step, result["force_measured_n"][:, i], ".", color=colour, ms=4)
    left.set(title="Gripper force (dots: sensor)", xlabel="Gripper step", ylabel="Force (N)")
    left.legend(frameon=False)
    right = figure.add_axes((0.79, 0.15, 0.20, 0.72))
    right.plot(step, result["band_strain"], color="#1f6f78", lw=1.8)
    right.axhline(case["tear_strain"], color="#b3261e", ls="--", lw=1.4)
    right.text(0, case["tear_strain"], "tear limit", color="#b3261e", va="bottom")
    if result["tear_step"] >= 0:
        right.plot(result["tear_step"], result["band_strain"][result["tear_step"]], "o", color="#b3261e", ms=7)
    right.set(title="Largest strain in the band", xlabel="Gripper step", ylabel="Averaged strain",
              ylim=(0, 1.15 * max(case["tear_strain"], float(result["band_strain"].max()))))
    for axis in (left, right):
        axis.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in SEEDS:
        case, path = full_case(seed)
        result = record(case, path)
        runs.append((case, path, result))
        print(f"seed {seed} {case['law']:12} {np.median(result['seconds'][1:]):.3f} s/step  band strain "
              f"{result['band_strain'].max():.3f}  limit {case['tear_strain']:.3f}  tear step {result['tear_step']}"
              f"  outside the band {result['outside_strain'].max():.2f}", flush=True)
    checks = sensor_checks(*runs[0])
    (OUT / "sensor_tests.json").write_text(json.dumps(checks, indent=1))
    torn = [r for r in runs if r[2]["tear_step"] >= 0]
    case, _, result = (torn or runs)[0]
    picture(case, result, OUT / "sensors.png")

    seconds = np.concatenate([r[2]["seconds"][1:] for r in runs])
    steps, median = len(runs[0][1]) - 1, float(np.median(seconds))
    memory = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**30 if sys.platform == "darwin" else 2**20)
    timing = {"machine": platform.machine(), "system": platform.platform(), "gripper_steps": steps,
              "median_step_s": median, "p95_step_s": float(np.percentile(seconds, 95)),
              "median_by_law_s": {law: float(np.median(np.concatenate(
                  [r[2]["seconds"][1:] for r in runs if r[0]["law"] == law]))) for law in sorted({r[0]["law"] for r in runs})},
              "hours_for_2000_runs": 2000 * steps * float(seconds.mean()) / 3600, "peak_memory_gb": memory}
    (OUT / "timing.json").write_text(json.dumps(timing, indent=1))
    print(json.dumps(checks, indent=1))
    print(json.dumps(timing, indent=1))
    fast = config.meets("step_seconds", median)
    if not fast:
        print("Too slow: set gripper_steps to 30 in sim/solver.yaml and run this again")
    print("STEP 2.5 PASSED" if passed(checks) and fast else "STEP 2.5 FAILED")


if __name__ == "__main__":
    main()
