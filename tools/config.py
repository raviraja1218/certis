"""Load and check the CERTIS settings. Later scripts import their numbers from here."""
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "results" / "phase1" / "contract.yaml"
SOLVER = ROOT / "sim" / "solver.yaml"
RANGES = ROOT / "results" / "phase3" / "ranges.yaml"

KEYS = {
    "units": "length force stiffness_input stress kpa_to_n_per_mm2 strain",
    "precision": "solver network storage relative_error",
    "mesh": "size_mm cells fine_cells points tetrahedra volume_mm3 clamped_edge attachment_band",
    "arrays": "camera_points shapes",
    "splits": "solver_check first_look pilot_v1 pilot_v2 train val cal test ood_material ood_model "
              "ood_shape ood_noise control_dev control_cal control_test",
    "pilot_risk_test": "train test",
    "training_seeds": "correction encoder",
    "calibration": "alpha alpha_fallback score rank rank_for_200_runs",
    "targets": "browser_match inverted_elements derivative_error converged_share stretch_error "
               "mesh_strain_change step_seconds pilot_finished tear_share residual_correlation "
               "pilot_neural_gain train_val_finished cal_test_finished ood_finished missing_values "
               "split_leaks shape_error neural_gain speedup stiffness_error onnx_match residual_match "
               "wrong_material_auroc coverage ood_coverage unsafe_commands tear_reduction extra_time "
               "frames_per_second first_view_seconds live_steps_under_16ms live_match "
               "sample_files_handled wrong_site_numbers",
}
SHAPES = ("displacement_mm strain_averaged gripper_target_mm force_true_n force_measured_n "
          "camera_measured_mm converged")
RULES = {"<": lambda x, v: x < v, "<=": lambda x, v: x <= v, ">=": lambda x, v: x >= v,
         "==": lambda x, v: x == v, "between": lambda x, v: v[0] <= x <= v[1]}


def load(path):
    return yaml.safe_load(Path(path).read_text())


def need(condition, message):
    if not condition:
        raise ValueError(message)


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def same_keys(data, names, where):
    need(isinstance(data, dict), f"{where} must be a group of fields")
    wrong = set(data) ^ set(names.split())
    need(not wrong, f"{where}: missing or unknown field {sorted(wrong)}")
    need(all(v not in (None, "", [], {}) for v in data.values()), f"{where}: empty field")


def seeds(split):
    return range(split["seed_start"], split["seed_start"] + split["count"] + split["reserve"])


def conformal_rank(n, alpha):
    return math.ceil(round((n + 1) * (1 - alpha), 9))


def validate_contract(c):
    same_keys(c, "version rules " + " ".join(KEYS), "contract")
    for group, names in KEYS.items():
        same_keys(c[group], names, group)
    same_keys(c["arrays"]["shapes"], SHAPES, "arrays.shapes")
    need(c["version"] == 1, "version must be 1")
    need(len(c["rules"]) == 5, "there must be 5 rules")
    need(c["units"]["kpa_to_n_per_mm2"] == 0.001, "1 kPa is 0.001 N/mm2")
    need(c["precision"]["solver"] == "float64", "the solver needs float64")

    m = c["mesh"]
    need(all(len(m[k]) == 3 for k in ("size_mm", "cells", "fine_cells")), "mesh needs 3 directions")
    need(m["points"] == math.prod(n + 1 for n in m["cells"]), "points do not fit cells")
    need(m["tetrahedra"] == 6 * math.prod(m["cells"]), "tetrahedra do not fit cells")
    need(math.isclose(m["volume_mm3"], math.prod(m["size_mm"])), "volume does not fit size")

    used = set()
    for name, split in c["splits"].items():
        same_keys(split, "seed_start count reserve group used_in", f"splits.{name}")
        need(not used & set(seeds(split)), f"splits.{name}: seeds overlap another split")
        used |= set(seeds(split))
    main = sum(s["count"] for s in c["splits"].values() if s["group"] == "main")
    need(main == 1900, f"main runs must be 1900, found {main}")
    need(sum(c["pilot_risk_test"].values()) == c["splits"]["pilot_v1"]["count"], "pilot 70/30 split")
    need([len(c["training_seeds"][k]) for k in ("correction", "encoder")] == [3, 5], "3 and 5 seeds")

    cal = c["calibration"]
    need(0 < cal["alpha_fallback"] < cal["alpha"] < 1, "alpha values")
    need(cal["rank_for_200_runs"] == conformal_rank(200, cal["alpha"]), "calibration rank")

    for name, t in c["targets"].items():
        same_keys(t, "step rule value fallback", f"targets.{name}")
        need(t["rule"] in RULES, f"targets.{name}: unknown rule")
        values = t["value"] if t["rule"] == "between" else [t["value"]]
        need(all(is_number(v) for v in values), f"targets.{name}: value is not a number")
        need(t["rule"] != "between" or (len(values) == 2 and values[0] < values[1]), f"targets.{name}: range")
    return c


def contract():
    return validate_contract(load(CONTRACT))


def meets(name, result):
    """True if a result reaches its target, for example meets("speedup", 12)."""
    target = contract()["targets"][name]
    return bool(RULES[target["rule"]](result, target["value"]))
