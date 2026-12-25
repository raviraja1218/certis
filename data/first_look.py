"""Step 3.1: make 5 runs, check them and draw each one as a moving 3D picture.
Usage: python -m data.first_look"""
import json

import numpy as np

from data.cases import draw, path_of
from sim import mesh
from sim.record import check_shapes, record
from tools import config

OUT = config.ROOT / "results" / "phase3" / "first_look"
LARGEST_JUMP = 0.02  # sudden change of force between two steps, as a share of the largest force
RISING_STEPS = 0.70  # the force may fall for a short time when the path bends sideways


def check(case, result):
    points, _ = mesh.flap(case["thickness_mm"])
    size = np.linalg.norm(result["force_true_n"], axis=1)
    jump = np.linalg.norm(np.diff(result["force_true_n"], 2, axis=0), axis=1).max() / size.max()
    edge = np.abs(result["displacement_mm"][:, mesh.clamped(points)]).max()
    return {"seed": case["seed"], "law": case["law"], "finished": bool(result["converged"].all()),
            "shapes_ok": check_shapes(result) == [], "edge_movement_mm": float(edge),
            "largest_force_n": float(size.max()), "force_rising_steps": float((np.diff(size) > 0).mean()),
            "largest_force_jump": float(jump), "largest_band_strain": float(result["band_strain"].max()),
            "tear_limit": case["tear_strain"], "tear_step": result["tear_step"]}


def passed(row):
    return row["finished"] and row["shapes_ok"] and row["edge_movement_mm"] == 0 \
        and row["largest_force_jump"] < LARGEST_JUMP and row["force_rising_steps"] > RISING_STEPS


def animate(case, result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    points, tets = mesh.flap(case["thickness_mm"])
    faces, x, steps = mesh.surface(tets), points + result["displacement_mm"], np.arange(len(result["converged"]))
    count = np.bincount(tets.ravel(), minlength=len(points))
    strain = np.array([np.bincount(tets.ravel(), np.repeat(s, 4), minlength=len(points)) / count
                       for s in result["strain_averaged"]])
    top = max(1.5 * case["tear_strain"], 0.1)
    figure = plt.figure(figsize=(9.6, 4.4), dpi=90)
    axis = figure.add_axes((0.0, 0.0, 0.56, 0.90), projection="3d")
    skin = Poly3DCollection(x[0][faces], edgecolors="#00000030", linewidths=0.2)
    axis.add_collection3d(skin)
    skin.set_clip_on(False)
    low, high = x.min((0, 1)), x.max((0, 1))
    axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    axis.set_box_aspect(high - low, zoom=1.0)
    axis.view_init(20, -115)
    figure.text(0.02, 0.94, f"Seed {case['seed']}, {case['law'].replace('_', '-')}, {case['shear_kpa']:.1f} kPa, "
                            f"{case['thickness_mm']:.1f} mm thick. Axes in mm.", fontsize=10)
    bar = figure.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, top), "viridis"),
                          cax=figure.add_axes((0.575, 0.2, 0.012, 0.55)), extend="max")
    bar.set_label("Averaged strain")
    force = np.linalg.norm(result["force_true_n"], axis=1)
    dots = []
    for spot, values, label in ((0.60, force, "Gripper force (N)"), (0.13, result["band_strain"], "Band strain")):
        chart = figure.add_axes((0.735, spot, 0.24, 0.31))
        chart.plot(steps, values, color="#1f6f78", lw=1.6)
        chart.set_ylabel(label)
        chart.spines[["top", "right"]].set_visible(False)
        if label == "Band strain":
            chart.axhline(case["tear_strain"], color="#b3261e", ls="--", lw=1.2)
            chart.text(0, case["tear_strain"], "tear limit", color="#b3261e", va="bottom", fontsize=8)
            chart.set(xlabel="Gripper step", ylim=(0, 1.2 * max(case["tear_strain"], values.max())))
        dots.append((chart.plot([0], [0], "o", color="#d1782b", ms=6)[0], values))

    def show(t):
        skin.set_verts(x[t][faces])
        skin.set_facecolor(plt.cm.viridis(np.clip(strain[t][faces].mean(1) / top, 0, 1)))
        for dot, values in dots:
            dot.set_data([t], [values[t]])

    frames = [*steps, *[steps[-1]] * 8]
    FuncAnimation(figure, show, frames=frames).save(path, writer=PillowWriter(fps=12))
    show(steps[-1])
    figure.savefig(path.with_suffix(".png"))
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    split = config.contract()["splits"]["first_look"]
    rows = []
    for seed in range(split["seed_start"], split["seed_start"] + split["count"]):
        case = draw("first_look", seed)
        result = record(case, path_of(case))
        r = check(case, result)
        r["ok"] = passed(r)
        rows.append(r)
        animate(case, result, OUT / f"seed_{seed}.gif")
        print(f"seed {seed} {r['law']:12} force {r['largest_force_n']:.2f} N, rising {r['force_rising_steps']:.0%}, "
              f"jump {r['largest_force_jump']:.1%}  strain {r['largest_band_strain']:.3f} / limit {r['tear_limit']:.3f}"
              f"  tear step {r['tear_step']}  {'ok' if r['ok'] else 'CHECK'}", flush=True)
    (OUT / "checks.json").write_text(json.dumps(rows, indent=1))
    print("STEP 3.1 CHECKS PASSED: now watch the 5 animations" if all(r["ok"] for r in rows) else "STEP 3.1 CHECKS FAILED")


if __name__ == "__main__":
    main()
