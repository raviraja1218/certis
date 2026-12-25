"""Step 3.1: turn a seed into one simulated case. Every dataset of the project uses this file."""
import numpy as np

from sim.solver import curved_path
from tools import config

CASE = 0  # random stream of the case. Streams 1 and 2 belong to the sensor noise
NUMBERS = ("shear_modulus_kpa", "poisson_ratio", "thickness_mm", "band_width_mm", "tear_strain",
           "grip_y_mm", "pull_mm", "side_mm", "lift_mm", "bend_mm")
FIRST_LOOK_LAWS = ("neo_hookean", "neo_hookean", "neo_hookean", "yeoh", "ogden")


def pick(limits, share):
    """Value at the given share (0 to 1) of one range, or of several ranges joined together."""
    parts = np.atleast_2d(np.asarray(limits, float))
    length = parts[:, 1] - parts[:, 0]
    distance = share * length.sum()
    for (low, _), size in zip(parts, length):
        if distance <= size:
            return float(low + distance)
        distance -= size
    return float(parts[-1, 1])


def draw(split, seed):
    """All settings of one run. The order of the random numbers is fixed, so a changed range
    never changes the other settings of the same seed."""
    ranges, row = config.load(config.RANGES), config.contract()["splits"][split]
    if not row["seed_start"] <= seed < row["seed_start"] + row["count"] + row["reserve"]:
        raise ValueError(f"seed {seed} does not belong to {split}")
    settings = {**ranges["normal"], **(ranges[split] if split.startswith("ood_") else {})}
    shares = np.random.default_rng([seed, CASE]).random(len(NUMBERS) + 1)
    value = {name: pick(settings[name], share) for name, share in zip(NUMBERS, shares)}
    if split.startswith("pilot"):
        mix = ranges["pilot_law_share"]
        law = list(mix)[int(np.searchsorted(np.cumsum(list(mix.values()))[:-1], shares[-1], side="right"))]
    elif split == "first_look":
        law = FIRST_LOOK_LAWS[seed - row["seed_start"]]
    else:
        law = settings["material_law"][int(shares[-1] * len(settings["material_law"]))]
    return {"split": split, "seed": seed, "law": law,
            "shear_kpa": value["shear_modulus_kpa"], "poisson": value["poisson_ratio"],
            **{name: value[name] for name in NUMBERS[2:]},
            "camera_noise_mm": float(settings["camera_noise_mm"]), "force_noise_n": float(settings["force_noise_n"])}


def path_of(case):
    """Curved gripper path of a case, [T, 3] mm."""
    return curved_path((case["pull_mm"], case["side_mm"], case["lift_mm"]), case["bend_mm"])
