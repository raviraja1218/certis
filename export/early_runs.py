"""Step E1: export 6 locked pilot runs as small files for the early website.
Usage: python -m export.early_runs"""
import hashlib, json, subprocess, sys

import numpy as np

from data.pilot_stats import NAMES, read
from sim import mesh
from tools import config

SITE = config.ROOT / "web" / "early"
OUT = SITE / "public" / "data"
STEP_MM, STEP_STRAIN = 0.005, 0.0001  # size of one whole number in the files
LARGEST_ERROR_MM, LARGEST_FOLDER_MB = 0.01, 5.0


def choose(rows):
    """Fixed rules, so that the runs show different outcomes and are not picked by taste."""
    normal = [r for r in rows if r["law"] == "neo_hookean"]
    ratio = lambda r: float(r["largest_band_strain"]) / float(r["tear_strain"])
    step, seed = lambda r: int(r["tear_step"]), lambda r: int(r["seed"])
    safe, torn = [r for r in normal if step(r) < 0], [r for r in normal if step(r) >= 0]
    middle = lambda group, key: sorted(group, key=lambda r: (key(r), seed(r)))[len(group) // 2]
    yeoh = [r for r in rows if r["law"] == "yeoh" and step(r) >= 0]
    ogden = [r for r in rows if r["law"] == "ogden"]
    return [
        ("Safe lift", "the middle one of all safe runs", middle(safe, ratio)),
        ("Close call", "the safe run that comes closest to its tear limit", max(safe, key=ratio)),
        ("Late tear", "the run that tears last", max(torn, key=lambda r: (step(r), -seed(r)))),
        ("Early tear", "the run that tears first", min(torn, key=lambda r: (step(r), seed(r)))),
        ("Yeoh tissue", "the middle one of all torn Yeoh runs", middle(yeoh, step)),
        ("Ogden tissue", "the Ogden run that comes closest to its tear limit", max(ogden, key=ratio)),
    ]


def pack(run, case):
    """Outer surface of one run as whole numbers, plus the curves for the charts."""
    points, tets = mesh.flap(case["thickness_mm"])
    faces = mesh.surface(tets)
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    place = points + run["displacement_mm"].astype(float)
    corners, count = tets.ravel(), np.bincount(tets.ravel(), minlength=len(points))
    strain = np.array([np.bincount(corners, np.repeat(s, 4), minlength=len(points)) / count
                       for s in run["strain_averaged"].astype(float)])
    band = mesh.band(points, tets, case["band_width_mm"])
    peak = band[run["strain_averaged"][:, band].argmax(1)]
    marks = lambda index: np.flatnonzero(np.isin(used, index)).tolist()
    exact = {"place": place[:, used], "strain": strain[:, used]}
    whole = {"place": np.round(exact["place"] / STEP_MM), "strain": np.round(exact["strain"] / STEP_STRAIN)}
    if np.abs(whole["place"]).max() > 32767 or whole["strain"].max() > 65535 or whole["strain"].min() < 0:
        raise SystemExit("STOP: a value does not fit into the file format")
    peak_place = np.array([x[tets[t]].mean(0) for x, t in zip(place, peak)])
    about = {"points": len(used), "steps": len(place), "clamped": marks(mesh.clamped(points)),
             "gripped": marks(mesh.grip(points, (80.0, case["grip_y_mm"]))),
             "gripper_mm": (run["gripper_target_mm"] + [80.0, case["grip_y_mm"], case["thickness_mm"] / 2]).round(3).tolist(),
             "peak_mm": peak_place.round(2).tolist(),
             "force_n": np.linalg.norm(run["force_true_n"], axis=1).round(4).tolist(),
             "sensor_n": np.linalg.norm(run["force_measured_n"], axis=1).round(4).tolist(),
             "band_strain": run["band_strain"].astype(float).round(4).tolist()}
    return faces, whole, exact, about


def unpack(name, about):
    """Read a file back in the same way as the website does."""
    raw, size = (OUT / name).read_bytes(), about["steps"] * about["points"]
    place = np.frombuffer(raw, "<i2", size * 3).reshape(about["steps"], -1, 3) * STEP_MM
    strain = np.frombuffer(raw, "<u2", size, offset=size * 6).reshape(about["steps"], -1) * STEP_STRAIN
    return place, strain


def main():
    lock = subprocess.run([sys.executable, str(config.ROOT / "tools" / "lock.py"), "verify"], capture_output=True, text=True)
    if lock.returncode:
        raise SystemExit(lock.stdout + lock.stderr)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, runs = read("pilot_v1")
    number, saved, errors = {r["seed"]: i for i, r in enumerate(rows)}, [], {"place": 0.0, "strain": 0.0}
    for title, rule, row in choose(rows):
        run = runs[number[row["seed"]]]
        case = json.loads(str(run["case"]))
        faces, whole, exact, about = pack(run, case)
        name = f"run_{row['seed']}.bin"
        (OUT / name).write_bytes(whole["place"].astype("<i2").tobytes() + whole["strain"].astype("<u2").tobytes())
        place, strain = unpack(name, about)
        errors["place"] = max(errors["place"], float(np.abs(place - exact["place"]).max()))
        errors["strain"] = max(errors["strain"], float(np.abs(strain - exact["strain"]).max()))
        saved.append({"seed": int(row["seed"]), "title": title, "rule": rule, "file": name, "law": NAMES[case["law"]],
                      "sha256": hashlib.sha256((OUT / name).read_bytes()).hexdigest(),
                      **{k: round(case[k], 3) for k in ("shear_kpa", "poisson", "thickness_mm", "band_width_mm")},
                      "tear_limit": round(case["tear_strain"], 4), "tear_step": int(run["tear_step"]), **about})
        print(f"seed {row['seed']}  {title:13} {NAMES[case['law']]:12} largest strain {max(about['band_strain']):.3f} / "
              f"limit {case['tear_strain']:.3f}  tear step {int(run['tear_step']):3}  {(OUT / name).stat().st_size / 1024:.0f} KB")
    (OUT / "runs.json").write_text(json.dumps({
        "label": "Precomputed", "source": "data/pilot_v1, locked as pilot_v1", "step_mm": STEP_MM, "step_strain": STEP_STRAIN,
        "faces": faces.ravel().tolist(), "runs": saved}, separators=(",", ":")))
    size = sum(f.stat().st_size for f in OUT.iterdir() if f.is_file()) / 1e6
    check = {"runs": len(saved), "largest_place_error_mm": errors["place"], "largest_strain_error": errors["strain"],
             "folder_mb": round(size, 2)}
    (SITE / "export_check.json").write_text(json.dumps(check, indent=1))
    print(json.dumps(check, indent=1))
    good = len(saved) == 6 and errors["place"] < LARGEST_ERROR_MM and size < LARGEST_FOLDER_MB
    print("STEP E1 PASSED" if good else "STEP E1 FAILED")


if __name__ == "__main__":
    main()
