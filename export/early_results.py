"""Step E4: collect every number of the early website from the locked result files.
Usage: python -m export.early_results"""
import json
import subprocess
import sys

import numpy as np

from tools import config

SITE = config.ROOT / "web" / "early"
OUT = SITE / "results.json"
PHASE2, PHASE3, PHASE5, PHASE6 = (config.ROOT / "results" / f"phase{n}" for n in (2, 3, 5, 6))
SETS = {"test": "Normal,|unseen", "ood_material": "Fragile, soft|or stiff", "ood_model": "Another|material law",
        "ood_shape": "Thick tissue,|narrow band", "ood_noise": "Very noisy|sensors"}


def load(path):
    return json.loads(path.read_text())


def percent(value, digits=0):
    return f"{100 * value:.{digits}f}%"


def tested(target, verdict):
    """Numbers of the final fast model and of the safety margin, Phases 5 and 6."""
    speed, fixed, stiff = (load(PHASE5 / f"{name}.json") for name in ("speed", "correction", "encoder"))
    signals, test, outside = (load(PHASE6 / f"{name}.json") for name in ("signals", "coverage_test", "coverage_ood"))
    of = lambda tears: f"{tears['alarm_in_time']} of {tears['torn_runs']}"
    text = {
        "speedup": f"{speed['speedup']:.1f}", "speed_verdict": verdict("speedup", speed["speedup"]),
        "correction_target": percent(target("neural_gain")), "correction": percent(fixed["neural_gain"]), "correction_verdict": verdict("neural_gain", fixed["neural_gain"]),
        "stiffness_target": percent(target("stiffness_error")), "stiffness": percent(stiff["stiffness_error"], 1), "stiffness_verdict": verdict("stiffness_error", stiff["stiffness_error"]),
        "law_target": f"{target('wrong_material_auroc'):.2f}", "law": f"{signals['auroc']:.2f}", "law_verdict": verdict("wrong_material_auroc", signals["auroc"]),
        "perfect": "1", "guess": "0.5",
        "coverage": percent(test["coverage"]["share"], 1), "covered": str(test["coverage"]["runs"]), "coverage_verdict": verdict("coverage", test["coverage"]["share"]),
        "coverage_low": percent(target("coverage")[0]), "coverage_high": percent(target("coverage")[1]), "ood_target": percent(target("ood_coverage")),
        "plain_warned": of(test["tears"]["plain"]), "plain_false": str(test["tears"]["plain"]["false_alarms"]), "certis_false": str(test["tears"]["CERTIS"]["false_alarms"]),
        "outside_each": str(outside["sets"]["ood_model"]["online"]["of"]),
    }
    for name in SETS:
        result = outside["sets"][name]
        text[f"stopped_{name}"] = percent(result["stopped"]["share"])
        for key, saved in (("none", "no margin"), ("frozen", "frozen"), ("stop", "online_and_stop")):
            text[f"warned_{key}_{name}"] = f"{result['warnings'][saved]['in_time']} of {result['warnings'][saved]['torn_runs']}"
        if name != "test":
            text[name], text[f"{name}_verdict"] = percent(result["online"]["share"]), verdict("ood_coverage", result["online"]["share"])
    rows = [{"name": title, **{k: outside["sets"][name][k]["share"] for k in ("plain", "frozen", "online")}} for name, title in SETS.items()]
    return text, {"target": target("ood_coverage"), "rows": rows}


def collect():
    contract = config.contract()
    target, split = (lambda name: contract["targets"][name]["value"]), contract["splits"]
    solver, checks, timing = config.load(config.SOLVER), load(PHASE2 / "verification.json"), load(PHASE2 / "timing.json")
    pilot, risk, five = load(PHASE3 / "pilot_stats.json"), load(PHASE3 / "risk_test.json"), load(PHASE3 / "seed_check.json")
    plan = config.load(PHASE3 / "risk_plan.yaml")
    change = checks["strain_change"][str(round(solver["strain_radius_mm"]))]
    stretch = max(law["worst_error"] for law in checks["stretch_test"].values())
    single = [t["correlation"] for t in five["each_training"]]
    average = five["average_of_5_models"]
    speed = load(SITE / "known_limits.json")["safari_frames_per_second"]
    verdict = lambda name, value: "Met" if config.meets(name, value) else "Missed"
    follows = verdict("residual_correlation", risk["correlation"])
    if follows == "Met" and min(single) < target("residual_correlation"):
        follows = "Borderline"
    text = {
        "points": f"{contract['mesh']['points']:,}", "tetrahedra": f"{contract['mesh']['tetrahedra']:,}",
        "stretch_target": percent(target("stretch_error")), "stretch": f"{100 * stretch:.6f}%", "stretch_verdict": verdict("stretch_error", stretch),
        "mesh_target": percent(target("mesh_strain_change")), "mesh": percent(change["median"], 1), "mesh_worst": percent(change["worst"], 1),
        "mesh_verdict": verdict("mesh_strain_change", change["median"]), "radius": f"{solver['strain_radius_mm']:g} mm",
        "step_target": f"{target('step_seconds'):g} s", "step": f"{timing['median_step_s']:.2f} s",
        "step_verdict": verdict("step_seconds", timing["median_step_s"]),
        "runs": str(pilot["runs"]), "torn": str(pilot["torn"]), "tear_low": percent(target("tear_share")[0]), "tear_high": percent(target("tear_share")[1]),
        "tear_verdict": verdict("tear_share", pilot["tear_share"]),
        "other_law": str(pilot["runs"] - pilot["by_law"]["neo_hookean"]["runs"]),
        "gain_target": percent(target("pilot_neural_gain")), "gain": percent(risk["neural_gain"]), "gain_verdict": verdict("pilot_neural_gain", risk["neural_gain"]),
        "follow_target": f"{target('residual_correlation'):.2f}", "follow": f"{risk['correlation']:.2f}", "follow_verdict": follows,
        "follow_low": f"{min(single):.2f}", "follow_high": f"{max(single):.2f}", "networks": str(len(single)),
        "gain_average": percent(average["neural_gain"]), "follow_average": f"{average['correlation_residual']:.2f}",
        "follow_both": f"{average['correlation_residual_and_spread']:.2f}",
        "train_pilot": str(contract["pilot_risk_test"]["train"]), "test_pilot": str(len(five["runs"])),
        "hold": percent(1 - contract["calibration"]["alpha"]),
        "train": f"{split['train']['count']:,}", "cal": str(split["cal"]["count"]), "test": str(split["test"]["count"]),
        "outside": str(sum(s["count"] for name, s in split.items() if name.startswith("ood_"))),
        "faster": str(target("speedup")), "fewer_tears": percent(target("tear_reduction")), "extra_time": percent(target("extra_time")),
        "safari": str(speed), "frames_target": str(target("frames_per_second")),
    }
    text_of_margin, coverage = tested(target, verdict)
    text |= text_of_margin
    dots = [[round(float(np.float64(r["together"]["signal"])), 5), round(float(r["together"]["error"]), 5), r["law"] == "neo_hookean"]
            for r in five["runs"]]
    assert plan["runs"]["test"].startswith(f"last {len(dots)} ")
    return {"text": text, "dots": dots, "coverage": coverage}


def main():
    lock = subprocess.run([sys.executable, str(config.ROOT / "tools" / "lock.py"), "verify"], capture_output=True, text=True)
    if lock.returncode:
        raise SystemExit(lock.stdout + lock.stderr)
    data = collect()
    OUT.write_text(json.dumps(data, indent=1))
    for name, value in data["text"].items():
        print(f"{name:16} {value}")
    print(f"STEP E4 NUMBERS SAVED: {len(data['text'])} values, {len(data['dots'])} dots")


if __name__ == "__main__":
    main()
