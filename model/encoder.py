"""Step 5.4: five small networks that estimate the tissue from the sensors: shear modulus and Poisson ratio,
each with an uncertainty. They see only what a robot would have: noisy camera points and force up to now,
the gripper movement, the thickness and the grip place.
Usage: python -m model.encoder [--workers 3]"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context

import numpy as np

from data import make_v1  # sets one thread per process before torch is loaded
import torch

from model import base, correction
from sim import mesh
from sim.record import camera_points
from tools import config

SETTINGS = {"layers": [128, 64], "steps": 6000, "batch": 256, "learning_rate": 2e-3, "weight_decay": 1e-3,
            "bins": 8, "camera_bins": 2, "camera_noise_mm": 0.5, "force_noise_n": 0.02}
SEEDS = config.contract()["training_seeds"]["encoder"]
KNOWN = ("thickness_mm", "grip_y_mm")
STEPS = 40
CENTRE = 2.0  # logarithm of a typical shear modulus in kPa for a force of 1 N


def file_of(number):
    return base.MODEL / f"encoder_{number}.pt"


def read(split):
    """Sensor data of all runs of one split. clean and true are noise-free and only used for training."""
    names = ("clean", "seen", "true", "felt", "move", "known", "shear", "poisson")
    data, weight = {k: [] for k in names}, None
    for case in base.cases_of(split):
        points, tets = mesh.flap(case["thickness_mm"])
        weight = camera_points(points, tets) if weight is None else weight
        moved, camera, true, felt, move = base.load(case, "displacement_mm", "camera_measured_mm", "force_true_n",
                                                    "force_measured_n", "gripper_target_mm")
        row = (np.array([weight @ u for u in moved]), camera - weight @ points, true, felt, move,
               [case[k] for k in KNOWN], case["shear_kpa"], case["poisson"])
        for name, value in zip(names, row):
            data[name].append(np.asarray(value, np.float32))
    return {k: np.array(v) for k, v in data.items()}


@lru_cache
def windows():
    """Averages over 8 equal parts of the time from step 1 to step t, for every t."""
    bins = SETTINGS["bins"]
    weight = np.zeros((STEPS + 1, bins, STEPS + 1), np.float32)
    for t in range(1, STEPS + 1):
        edge = np.linspace(0, t, bins + 1)
        for k in range(bins):
            low = int(np.floor(edge[k])) + 1
            high = max(int(np.ceil(edge[k + 1])), low)
            weight[t, k, low:high + 1] = 1 / (high - low + 1)
    return torch.tensor(weight)


def inputs(scale, force, camera, move, known, t):
    """What a network sees at step t. The force is divided by its size, so that soft and stiff tissue look alike."""
    w = windows()[t]
    f, g, c = w @ force, w @ move, w[:, -SETTINGS["camera_bins"]:] @ camera.flatten(2)
    size = (f**2).mean((1, 2)).sqrt().clamp_min(1e-3)
    parts = ((f / size[:, None, None]).flatten(1), (g / scale["move"]).flatten(1), (known - scale["known_mean"]) / scale["known_spread"],
             (SETTINGS["force_noise_n"] / size)[:, None], t[:, None] / STEPS, (c / scale["camera"]).flatten(1))
    return torch.cat(parts, 1), torch.log(size)


def train(job):
    seed, data, scale = job
    data, scale = ({k: torch.tensor(v) for k, v in part.items()} for part in (data, scale))
    torch.manual_seed(seed)
    count, batch = len(data["shear"]), SETTINGS["batch"]
    look = lambda i, t: inputs(scale, data["true"][i] + SETTINGS["force_noise_n"] * torch.randn(len(i), STEPS + 1, 3),
                               data["clean"][i] + SETTINGS["camera_noise_mm"] * torch.randn(len(i), STEPS + 1, 64, 3),
                               data["move"][i], data["known"][i], t)
    net = correction.network(look(torch.arange(2), torch.tensor([5, 6]))[0].shape[1], SETTINGS["layers"], 4)
    optimizer = torch.optim.AdamW(net.parameters(), SETTINGS["learning_rate"], weight_decay=SETTINGS["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, SETTINGS["steps"])
    for _ in range(SETTINGS["steps"]):
        i, t = torch.randint(count, (batch,)), torch.randint(1, STEPS + 1, (batch,))
        x, log_size = look(i, t)
        y = net(x)
        off_shear = torch.log(data["shear"][i]) - log_size - CENTRE - y[:, 0]
        off_poisson = (data["poisson"][i] - scale["poisson_mean"]) / scale["poisson_spread"] - y[:, 2]
        loss = (off_shear**2 * torch.exp(-y[:, 1]) + y[:, 1] + off_poisson**2 * torch.exp(-y[:, 3]) + y[:, 3]).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    torch.save({"weights": net.state_dict(), "seed": seed, "settings": SETTINGS, "scale": scale, "inputs": x.shape[1]},
               file_of(seed + 1))
    return seed


@lru_cache
def networks():
    nets = []
    for seed in SEEDS:
        saved = torch.load(file_of(seed + 1), weights_only=True)
        net = correction.network(saved["inputs"], saved["settings"]["layers"], 4)
        net.load_state_dict(saved["weights"])
        nets.append(net.eval())
    return nets, saved["scale"]


def estimate(force, camera, move, known, t, each=False):
    """Estimates for a batch of runs at step t, from the sensor data up to step t.
    force and move: [runs, 41, 3], camera: movement of the 64 marks [runs, 41, 64, 3]. Later steps are not used.
    Returns shear modulus (kPa), its relative uncertainty, Poisson ratio and its uncertainty."""
    nets, scale = networks()
    force, camera, move, known = (torch.as_tensor(np.asarray(a), dtype=torch.float32) for a in (force, camera, move, known))
    with torch.no_grad():
        x, log_size = inputs(scale, force, camera, move, known, torch.full((len(force),), int(t)))
        y = torch.stack([net(x) for net in nets])
    log_shear, poisson = y[..., 0] + log_size + CENTRE, y[..., 2] * scale["poisson_spread"] + scale["poisson_mean"]
    if each:
        return torch.exp(log_shear).numpy(), poisson.numpy()
    spread = lambda mean, log_var, unit: torch.sqrt(mean.var(0) + torch.exp(log_var).mean(0) * unit**2)
    return {"shear_kpa": torch.exp(log_shear.mean(0)).numpy(), "shear_uncertainty": spread(log_shear, y[..., 1], 1.0).numpy(),
            "poisson": poisson.mean(0).numpy(), "poisson_uncertainty": spread(poisson, y[..., 3], scale["poisson_spread"]).numpy()}


def picture(by_step, last, truth):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.3), layout="constrained")
    steps = [r["step"] for r in by_step]
    left.plot(steps, [100 * r["shear_error"] for r in by_step], "o-", color="#0f8a7e", label="median")
    left.plot(steps, [100 * r["shear_error_p90"] for r in by_step], "o-", color="#8fcfc7", label="90% of runs are below")
    left.axhline(15, color="#c92a2a", ls="--", lw=1)
    left.text(40, 15, "target for the median", color="#c92a2a", ha="right", va="bottom")
    left.set(xlabel="Gripper step", ylabel="Stiffness error, %", ylim=(0, None))
    left.legend(frameon=False)
    right.plot([2, 15], [2, 15], color="#9aa4af", lw=1)
    right.errorbar(truth, last["shear_kpa"], yerr=1.645 * last["shear_kpa"] * last["shear_uncertainty"], fmt="o", ms=4, lw=1, color="#0f8a7e")
    right.set(xlabel="True stiffness, kPa", ylabel="Estimate at step 20, kPa")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(base.OUT / "encoder.png", dpi=130)
    plt.close(fig)


def test(data):
    """Errors on the validation runs with their saved, noisy sensor data."""
    by_step = []
    for t in base.PLAN["steps"]:
        found = estimate(data["felt"], data["seen"], data["move"], data["known"], t)
        off, off_poisson = found["shear_kpa"] / data["shear"] - 1, found["poisson"] - data["poisson"]
        inside = np.abs(np.log(found["shear_kpa"] / data["shear"])) <= 1.645 * found["shear_uncertainty"]
        by_step.append({"step": t, "shear_error": float(np.median(np.abs(off))), "shear_error_p90": float(np.percentile(np.abs(off), 90)),
                        "poisson_error": float(np.median(np.abs(off_poisson))), "inside_90": float(inside.mean()),
                        "poisson_inside_90": float((np.abs(off_poisson) <= 1.645 * found["poisson_uncertainty"]).mean()),
                        "all_shear_errors": [float(v) for v in np.abs(off)]})
    return by_step


def main(workers):
    begin = time.time()
    make_v1.stay_awake()
    print("reading the sensor data", flush=True)
    data = read("train")
    scale = {"move": data["move"].reshape(-1, 3).std(0), "camera": data["clean"].std(), "known_mean": data["known"].mean(0),
             "known_spread": data["known"].std(0), "poisson_mean": data["poisson"].mean(), "poisson_spread": data["poisson"].std()}
    small = {k: data[k] for k in ("clean", "true", "move", "known", "shear", "poisson")}
    print(f"training {len(SEEDS)} networks on {len(data['shear'])} runs", flush=True)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for seed in pool.map(train, [(s, small, scale) for s in SEEDS]):
            print(f"network {seed + 1} trained   {(time.time() - begin) / 60:.1f} min", flush=True)

    unseen = read("val")
    by_step = test(unseen)
    error = float(np.median([e for r in by_step for e in r["all_shear_errors"]]))
    each = [float(np.median([np.abs(estimate(unseen["felt"], unseen["seen"], unseen["move"], unseen["known"], t, each=True)[0][i]
                                    / unseen["shear"] - 1) for t in base.PLAN["steps"]])) for i in range(len(SEEDS))]
    guess = float(np.median(np.abs(np.median(data["shear"]) / unseen["shear"] - 1)))
    guess_poisson = float(np.median(np.abs(scale["poisson_mean"] - unseen["poisson"])))
    good = config.meets("stiffness_error", error)
    (base.OUT / "encoder.json").write_text(json.dumps({
        "passed": good, "stiffness_error": error, "definition": "median over 100 validation runs and the 10 steps of plan.yaml",
        "each_network": each, "error_without_sensors": guess, "poisson_error_without_sensors": guess_poisson,
        "poisson_error": float(np.mean([r["poisson_error"] for r in by_step])), "by_step": by_step, "settings": SETTINGS, "seeds": SEEDS}, indent=1))
    picture(by_step, estimate(unseen["felt"], unseen["seen"], unseen["move"], unseen["known"], 20), unseen["shear"])

    print(f"\n{'step':>4}{'stiffness error':>17}{'90% below':>11}{'Poisson error':>15}{'truth inside 90% range':>25}")
    for r in by_step:
        print(f"{r['step']:4}{100 * r['shear_error']:16.1f}%{100 * r['shear_error_p90']:10.1f}%{r['poisson_error']:15.4f}{100 * r['inside_90']:24.0f}%")
    print(f"\nmedian stiffness error   {100 * error:.1f}% (target below 15%). Without sensors it would be {100 * guess:.0f}%")
    print(f"single networks          {', '.join(f'{100 * e:.1f}%' for e in each)}")
    print(f"Poisson ratio error      {np.mean([r['poisson_error'] for r in by_step]):.4f}. Without sensors {guess_poisson:.4f}")
    print("STEP 5.4 PASSED" if good else "STEP 5.4 MISSED ITS TARGET: record it, Phase 6 uses wider uncertainty")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    main(parser.parse_args().workers)
