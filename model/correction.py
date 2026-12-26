"""Step 5.2: three small networks that correct the linear model. They learn how the finer shapes follow from
the 24 main shapes and the tissue. The final model uses the average of the three.
Usage: python -m model.correction [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from data import make_v1  # sets one thread per process before torch is loaded
import torch

from model import base
from model.reduced import ReducedModel
from sim import mesh
from sim.strain import Average as StrainAverage
from tools import config

FILE = base.MODEL / "correction.pt"
SETTINGS = {"extra_shapes": 72, "layers": [128, 128], "steps": 24000, "batch": 512, "learning_rate": 2e-3, "weight_decay": 1e-4}
SEEDS = config.contract()["training_seeds"]["correction"]
CHECK_EVERY = 400


def network(inputs, layers, outputs):
    sizes, parts = [inputs, *layers], []
    for a, b in zip(sizes, sizes[1:]):
        parts += [torch.nn.Linear(a, b), torch.nn.SiLU()]
    return torch.nn.Sequential(*parts, torch.nn.Linear(sizes[-1], outputs))


class Mean(torch.nn.Module):
    """The average of several networks, used as one network."""

    def __init__(self, nets):
        super().__init__()
        self.nets = torch.nn.ModuleList(nets)

    def forward(self, x):
        return torch.stack([net(x) for net in self.nets]).mean(0)


def examples(split, main, extra):
    """Main shapes, extra shapes and tissue of every step of every run in one split."""
    cases = base.cases_of(split)
    parts = [u @ np.c_[main, extra] for u in (base.load(c, "displacement_mm")[0].reshape(-1, len(main)).astype(float) for c in cases)]
    values, steps = np.concatenate(parts), len(parts[0])
    tissue = np.repeat([[c[k] for k in base.TISSUE] for c in cases], steps, 0)
    return values[:, :main.shape[1]], values[:, main.shape[1]:], tissue


def train(job):
    """One network. Returns its weights and the error on training and validation examples along the way."""
    seed, x, y, x_val, y_val = job
    x, y, x_val, y_val = (torch.tensor(a, dtype=torch.float32) for a in (x, y, x_val, y_val))
    torch.manual_seed(seed)
    net = network(x.shape[1], SETTINGS["layers"], y.shape[1])
    optimizer = torch.optim.AdamW(net.parameters(), SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, SETTINGS["steps"])
    curve = []
    for step in range(1, SETTINGS["steps"] + 1):
        pick = torch.randint(len(x), (SETTINGS["batch"],))
        loss = ((net(x[pick]) - y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % CHECK_EVERY == 0:
            with torch.no_grad():
                curve.append([step, *(float(((net(a) - b) ** 2).mean()) for a, b in ((x[::7], y[::7]), (x_val, y_val)))])
    return {k: v.clone() for k, v in net.state_dict().items()}, curve


class Shapes(base.Linear):
    """Main and extra shapes with the scales of the networks, in the form that ReducedModel needs."""


def load_model():
    """The shapes and the three trained networks."""
    saved = torch.load(FILE, weights_only=True)
    count, more = saved["main_shapes"], saved["settings"]["extra_shapes"]
    shapes = base.saved_shapes(count)
    with np.load(base.MODEL / "basis.npz") as data:
        shapes.extra = data["shapes"][:, count:count + more].astype(float)
    shapes.z_scale, shapes.h_scale = saved["main_scale"].numpy(), float(saved["extra_scale"])
    nets = []
    for weights in saved["weights"]:
        net = network(count + len(base.TISSUE), saved["settings"]["layers"], more)
        net.load_state_dict(weights)
        nets.append(net.double().eval())
    return shapes, nets


def test_run(job):
    """Worst-step errors of one run, for each network and for their average."""
    case, which = job
    shapes, nets = load_model()
    net = Mean(nets) if which == "average" else nets[which]
    model = ReducedModel(shapes, net, case)
    moved, strain, target = base.load(case, "displacement_mm", "strain_averaged", "gripper_target_mm")
    average, band = StrainAverage(model.body), mesh.band(model.points, model.body.tets, case["band_width_mm"])
    rows = [base.errors(model.solve(target[t]), model.points, moved[t].astype(float), strain[t], average, band) for t in base.PLAN["steps"]]
    worst = {k: max(r[k] for r in rows) for k in rows[0]}
    return {"seed": case["seed"], "model": str(which), **worst,
            "shape_share": worst["shape_mm"] / float(np.linalg.norm(moved, axis=2).max())}


def summary(rows):
    get = lambda key: np.array([r[key] for r in rows])
    return {"shape_error": float(get("shape_share").mean()), "strain_error": float(np.median(get("strain"))),
            "strain_error_p95": float(np.percentile(get("strain"), 95)), "highest_strain_error": float(np.median(get("highest_strain")))}


def picture(curves, linear, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    for i, curve in enumerate(curves):
        step, learned, unseen = np.array(curve).T
        left.plot(step, unseen, color="#0f8a7e", lw=1.2, label="validation runs" if i == 0 else None)
        left.plot(step, learned, color="#9aa4af", lw=1.2, label="training runs" if i == 0 else None)
    left.set(yscale="log", xlabel="Training step", ylabel="Mean squared error, scaled")
    left.legend(frameon=False)
    names = ["24 shapes", "48 shapes", *[f"network {i + 1}" for i in range(len(curves))], "average\nof 3"]
    values = [linear["24"], linear["48"], *[results[str(i)]["strain_error"] for i in range(len(curves))], results["average"]["strain_error"]]
    bars = right.bar(names, values, width=0.62, color=["#9aa4af"] * 2 + ["#8fcfc7"] * len(curves) + ["#0f8a7e"])
    right.bar_label(bars, [f"{v:.4f}" for v in values], padding=3)
    right.set(ylabel="Strain error in the band, median", ylim=(0, 1.12 * max(values)))
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(base.OUT / "correction.png", dpi=130)
    plt.close(fig)


def main(workers):
    start = time.time()
    make_v1.stay_awake()
    saved = json.loads((base.OUT / "base.json").read_text())
    count, more = saved["chosen"], SETTINGS["extra_shapes"]
    shapes = base.saved_shapes(count)
    with np.load(base.MODEL / "basis.npz") as data:
        extra = data["shapes"][:, count:count + more].astype(float)
    print("reading the training and validation runs", flush=True)
    z, h, tissue = examples("train", shapes.main, extra)
    z_val, h_val, tissue_val = examples("val", shapes.main, extra)
    scale, extra_scale = z.std(0), float(h.std(0).max())
    pack = lambda z, tissue: np.c_[z / scale, (tissue - shapes.mean) / shapes.spread]
    print(f"{len(z)} training examples. Training {len(SEEDS)} networks", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(train, [(s, pack(z, tissue), h / extra_scale, pack(z_val, tissue_val), h_val / extra_scale) for s in SEEDS]))
    curves = [curve for _, curve in done]
    torch.save({"weights": [w for w, _ in done], "seeds": SEEDS, "settings": SETTINGS, "main_shapes": count,
                "main_scale": torch.tensor(scale), "extra_scale": extra_scale}, FILE)
    print(f"trained after {(time.time() - start) / 60:.1f} min. Testing on the validation runs", flush=True)

    results, rows = {}, []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for which in (*range(len(SEEDS)), "average"):
            found = list(pool.map(test_run, [(c, which) for c in base.cases_of("val")], chunksize=4))
            rows += found
            results[str(which)] = summary(found)
            name = "average" if which == "average" else f"network {which + 1}"
            print(f"{name:10}  strain error {results[str(which)]['strain_error']:.4f}   {(time.time() - start) / 60:.1f} min", flush=True)
    linear = {str(n): saved["counts"][str(n)]["predicted"] for n in (count, 48)}
    gain = {n: 1 - results["average"]["strain_error"] / linear[n]["strain_error"] for n in linear}
    good = config.meets("neural_gain", gain[str(count)])
    (base.OUT / "correction.json").write_text(json.dumps({
        "passed": good, "neural_gain": gain[str(count)], "gain_over_48_shapes": gain["48"], "settings": SETTINGS, "seeds": SEEDS,
        "models": results, "curves": curves, "runs": rows}, indent=1))
    picture(curves, {n: linear[n]["strain_error"] for n in linear}, results)

    print(f"\n{'model':14}{'shape error':>13}{'strain error':>14}{'worst 5%':>10}{'highest strain':>16}")
    for n in linear:
        print(f"{n + ' shapes':14}{100 * linear[n]['shape_error']:12.2f}%{linear[n]['strain_error']:14.4f}{'':10}{linear[n]['highest_strain_error']:16.4f}")
    for which, r in results.items():
        name = "average of 3" if which == "average" else f"network {int(which) + 1}"
        print(f"{name:14}{100 * r['shape_error']:12.2f}%{r['strain_error']:14.4f}{r['strain_error_p95']:10.4f}{r['highest_strain_error']:16.4f}")
    print(f"\nstrain error {100 * gain[str(count)]:.0f}% lower than {count} shapes alone (target at least 10%)")
    print(f"strain error {100 * gain['48']:.0f}% lower than 48 shapes alone (no target)")
    print("STEP 5.2 PASSED" if good else "STEP 5.2 MISSED ITS TARGET: use the linear model and record it")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
