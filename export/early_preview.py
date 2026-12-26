"""Step E1: draw the exported files, to check them by eye. It reads only what the website will read.
Usage: python -m export.early_preview"""
import json

import matplotlib
import numpy as np

from export.early_runs import OUT, SITE, unpack

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def main():
    data = json.loads((OUT / "runs.json").read_text())
    faces = np.array(data["faces"]).reshape(-1, 3)
    figure = plt.figure(figsize=(12, 6.6))
    for i, run in enumerate(data["runs"]):
        place, strain = unpack(run["file"], run)
        axis = figure.add_axes(((i % 3) / 3, 0.47 * (1 - i // 3), 0.33, 0.46), projection="3d", computed_zorder=False)
        colour = plt.cm.viridis(np.clip(strain[-1][faces].mean(1) / (1.5 * run["tear_limit"]), 0, 1))
        skin = Poly3DCollection(place[-1][faces], facecolors=colour, edgecolors="#00000030", linewidths=0.2)
        axis.add_collection3d(skin)
        skin.set_clip_on(False)
        axis.plot(*np.array(run["gripper_mm"]).T, color="#e4572e", lw=1.5, zorder=5)
        low, high = place.min((0, 1)), place.max((0, 1))
        axis.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), zlim=(low[2], high[2]))
        axis.set_box_aspect(high - low)
        axis.view_init(20, -115)
        axis.set_axis_off()
        end = f"tears at step {run['tear_step']}" if run["tear_step"] >= 0 else "no tear"
        axis.set_title(f"{run['title']}: seed {run['seed']}, {end}", fontsize=11, y=0.98)
    figure.savefig(SITE / "export_preview.png", dpi=130)
    print("saved export_preview.png")


if __name__ == "__main__":
    main()
