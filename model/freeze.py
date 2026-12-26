"""Step 5.5: choose the final model, export its networks to ONNX for the browser, compare both versions
and write the model card. After this step model/v1 is locked and the weights never change.
Usage: python -m model.freeze"""
import hashlib
import json
import logging
import time

import numpy as np

from data import make_v1  # sets one thread per process before torch is loaded
import torch

from model import base, correction, encoder, fast
from sim import mesh
from tools import config

RESULTS = ("base", "correction", "speed", "encoder")
FILES = {"correction": base.MODEL / "correction.onnx", "start": base.MODEL / "start.onnx", "encoder": base.MODEL / "encoder.onnx"}
COMPARED_RUNS = 20
# The exported networks must meet the target of this step. The whole model also contains the search, which can stop
# slightly earlier or later with 32-bit numbers. Its limit is the one that the contract sets for step 8.2.
LIMITS = {"extra shapes": "onnx_match", "slope": "onnx_match", "start": "onnx_match", "estimate": "onnx_match",
          "whole model: shape": "live_match", "whole model: band strain": "live_match"}
CODE = ("reduced.py", "base.py", "correction.py", "fast.py", "encoder.py")


def code_marks():
    """Fingerprints of the program files that belong to the frozen model."""
    return {name: hashlib.sha256((config.ROOT / "model" / name).read_bytes()).hexdigest() for name in CODE}


class Correction(torch.nn.Module):
    """Main shapes z [24] and tissue [3] to the extra shapes [72] and their derivative by z [72, 24]."""

    def __init__(self):
        super().__init__()
        shapes, nets = correction.load_model()
        self.nets = torch.nn.ModuleList([net.float() for net in nets])
        self.main, self.scale = shapes.main.shape[1], shapes.h_scale / len(nets)
        for name, value in (("z_scale", shapes.z_scale), ("mean", shapes.mean), ("spread", shapes.spread)):
            self.register_buffer(name, torch.tensor(np.asarray(value), dtype=torch.float32))

    def forward(self, z, tissue):
        tissue = (tissue - self.mean) / self.spread
        x, rest = torch.cat([z / self.z_scale, tissue]), torch.cat([torch.zeros_like(z), tissue])
        value, slope = 0.0, 0.0
        for net in self.nets:
            first, second, last = net[0], net[2], net[4]
            a = first(x)
            s = torch.sigmoid(a)
            p, dp = a * s, s * (1 + a * (1 - s))
            b = second(p)
            s = torch.sigmoid(b)
            q, dq = b * s, s * (1 + b * (1 - s))
            value = value + last(q) - net(rest)
            slope = slope + last.weight @ (dq[:, None] * (second.weight @ (dp[:, None] * first.weight[:, :self.main])))
        return value * self.scale, slope * self.scale / self.z_scale


class Start(torch.nn.Module):
    """Gripper position [3] and tissue [3] to a first guess of the main shapes [24]."""

    def __init__(self):
        super().__init__()
        saved, shapes = torch.load(fast.STEPPER, weights_only=True), correction.load_model()[0]
        self.net = correction.network(3 + len(base.TISSUE), saved["settings"]["layers"], len(saved["main_scale"]))
        self.net.load_state_dict(saved["weights"])
        for name, value in (("move_scale", saved["move_scale"]), ("main_scale", saved["main_scale"]), ("mean", shapes.mean), ("spread", shapes.spread)):
            self.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.float32))

    def forward(self, target, tissue):
        tissue = (tissue - self.mean) / self.spread
        run = lambda move: self.net(torch.cat([move / self.move_scale, tissue]))
        return (run(target) - run(torch.zeros_like(target))) * self.main_scale


class Encoder(torch.nn.Module):
    """Sensor data of one run up to step t to shear modulus, Poisson ratio and their uncertainties."""

    def __init__(self):
        super().__init__()
        nets, scale = encoder.networks()
        self.nets = torch.nn.ModuleList(nets)
        self.scale = scale
        self.register_buffer("windows", encoder.windows().clone())

    def forward(self, force, camera, move, known, t):
        w = self.windows[t]
        f, g, c = w @ force[None], w @ move[None], w[:, -encoder.SETTINGS["camera_bins"]:] @ camera.reshape(1, 41, 192)
        size, scale = (f**2).mean((1, 2)).sqrt().clamp_min(1e-3), self.scale
        x = torch.cat([(f / size).reshape(1, -1), (g / scale["move"]).reshape(1, -1), (known[None] - scale["known_mean"]) / scale["known_spread"],
                       (encoder.SETTINGS["force_noise_n"] / size)[:, None], t[:, None].float() / encoder.STEPS, (c / scale["camera"]).reshape(1, -1)], 1)
        y = torch.stack([net(x)[0] for net in self.nets])
        log_shear = y[:, 0] + torch.log(size) + encoder.CENTRE
        poisson = y[:, 2] * scale["poisson_spread"] + scale["poisson_mean"]
        spread = lambda mean, log_var, unit: torch.sqrt(((mean - mean.mean())**2).sum() / (len(self.nets) - 1) + torch.exp(log_var).mean() * unit**2)
        return torch.stack([torch.exp(log_shear.mean()), spread(log_shear, y[:, 1], 1.0), poisson.mean(), spread(poisson, y[:, 3], scale["poisson_spread"])])


def export():
    ones = lambda *size: torch.ones(size)
    jobs = {"correction": (Correction(), (ones(24), ones(3)), ["z", "tissue"], ["extra", "slope"]),
            "start": (Start(), (ones(3), ones(3)), ["target", "tissue"], ["z"]),
            "encoder": (Encoder(), (ones(41, 3), ones(41, 64, 3), ones(41, 3), ones(2), torch.tensor([20])),
                        ["force", "camera", "move", "known", "step"], ["estimate"])}
    import onnx
    logging.getLogger("torch.onnx").setLevel(logging.ERROR)
    for name, (net, example, inputs, outputs) in jobs.items():
        torch.onnx.export(net.eval(), example, str(FILES[name]), input_names=inputs, output_names=outputs,
                          opset_version=18, dynamo=True, external_data=False, verbose=False)
        onnx.checker.check_model(str(FILES[name]))


def session(name):
    import onnxruntime
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    return onnxruntime.InferenceSession(str(FILES[name]), options, providers=["CPUExecutionProvider"])


def difference(a, b):
    """Relative difference as defined in the contract: largest difference divided by the largest value of b."""
    return float(np.abs(np.asarray(a) - np.asarray(b)).max() / np.abs(np.asarray(b)).max())


class BrowserModel(fast.FastModel):
    """The fast model, but every network call goes through ONNX with 32-bit numbers, as in the browser."""

    def __init__(self, case, sessions):
        self.sessions = sessions
        self.raw_tissue = np.array([case[k] for k in base.TISSUE], np.float32)
        super().__init__(case)

    def extra(self, z, slope=True):
        value, turn = self.sessions["correction"].run(None, {"z": z.astype(np.float32), "tissue": self.raw_tissue})
        return value.astype(float), turn.astype(float)

    def guess(self, target):
        return self.sessions["start"].run(None, {"target": target.astype(np.float32), "tissue": self.raw_tissue})[0].astype(float)


def compare():
    """Largest relative difference between PyTorch and ONNX for every output, on validation data."""
    sessions = {name: session(name) for name in FILES}
    worst = {k: 0.0 for k in LIMITS}
    keep = lambda name, a, b: worst.__setitem__(name, max(worst[name], difference(a, b)))
    for case in base.cases_of("val")[:COMPARED_RUNS]:
        ours, theirs = fast.FastModel(case), BrowserModel(case, sessions)
        strain = fast.BandStrain(ours.body, mesh.band(ours.points, ours.body.tets, case["band_width_mm"]))
        moved, camera, felt, target = base.load(case, "displacement_mm", "camera_measured_mm", "force_measured_n", "gripper_target_mm")
        weight = encoder.camera_points(ours.points, ours.body.tets)
        known, seen = np.array([case[k] for k in encoder.KNOWN], np.float32), (camera - weight @ ours.points).astype(np.float32)
        for t in range(1, 41):
            z = ours.shapes.main.T @ moved[t].ravel().astype(float)
            for name, a, b in zip(("extra shapes", "slope"), theirs.extra(z), ours.extra(z)):
                keep(name, a, b)
            keep("start", theirs.guess(target[t].astype(float)), ours.guess(target[t].astype(float)))
            right = encoder.estimate(felt[None], seen[None], target[None], known[None], t)
            found = sessions["encoder"].run(None, {"force": felt, "camera": seen, "move": target, "known": known, "step": np.array([t])})[0]
            for a, name in zip(found, ("shear_kpa", "shear_uncertainty", "poisson", "poisson_uncertainty")):
                keep("estimate", a, right[name][0])
            x, y = ours.predict(target[t]), theirs.predict(target[t])
            keep("whole model: shape", y - ours.points, x - ours.points)
            keep("whole model: band strain", strain(y), strain(x))
    return worst


def card(saved, worst):
    b, c, s, e = (saved[k] for k in RESULTS)
    plain = b["counts"][str(b["chosen"])]["predicted"]
    return f"""# Model card: CERTIS fast tissue model, version 1

Frozen in step 5.5. Trained on 1,000 simulated lifts, chosen with 100 validation lifts. The test, calibration and
out-of-range sets were not read. Simulation only. Not a medical device. Not for clinical use.

## What it does

It predicts the shape and strain of a soft tissue flap, 80 x 50 mm, that is clamped at one edge and moved by a gripper.

- Inputs: gripper movement, grip place, thickness, shear modulus and Poisson ratio.
- Outputs: position of 1,200 points and the averaged strain in the attachment band.
- Method: {b['chosen']} main shapes, {c['settings']['extra_shapes']} finer shapes from the average of {len(c['seeds'])} networks, and a search for the lowest elastic energy on
  {s['elements']} of 4,320 tetrahedra. A small network gives the first guess.
- Five more networks estimate shear modulus and Poisson ratio, with uncertainty, from noisy camera points and force.

## Results on the 100 validation lifts

| Quantity | Result | Target |
|---|---|---|
| Shape error, {b['chosen']} main shapes alone | {100 * b['shape_error']:.2f}% | below 5% |
| Strain error of the networks compared with main shapes alone | {100 * c['neural_gain']:.0f}% lower | at least 10% lower |
| Speed compared with the solver, per gripper step | {s['speedup']:.1f} times faster ({s['model_ms']:.1f} ms) | at least 10 times |
| Stiffness error, median | {100 * e['stiffness_error']:.1f}% | below 15% |
| Exported networks, PyTorch and ONNX, largest relative difference | {max(v for k, v in worst.items() if LIMITS[k] == "onnx_match"):.1e} | below 1e-4 |

Final fast model: shape error {100 * s['accuracy']['shape_error']:.2f}%, median strain error {s['accuracy']['strain_error']:.4f}, 5% of lifts above {s['accuracy']['strain_error_p95']:.4f}.
Main shapes alone: strain error {plain['strain_error']:.4f}. Differences between walking to the last step and jumping there: at most {s['drift_mm']:.4f} mm.

## Limits

- It always assumes a Neo-Hookean material. Tissue with another law is predicted wrongly without a warning from this model.
- It is only trained inside the ranges of `results/phase3/ranges.yaml`: thickness 4 to 8 mm, shear modulus 2 to 15 kPa.
- Validation lifts were also used to choose settings, so these numbers can be slightly too good. The test set is opened in step 6.4.
- Early in a lift the force is small, and the stiffness estimate can be far off.
- The predicted uncertainty of the stiffness is not calibrated. Phase 6 sets the safety margin.

## Files

`basis.npz` shapes, `correction.pt` three networks, `elements.npz` chosen tetrahedra, `stepper.pt` first guess,
`encoder_1.pt` to `encoder_5.pt` stiffness networks. The `.onnx` files hold the same networks for the browser.
"""


def main():
    begin = time.time()
    saved = {name: json.loads((base.OUT / f"{name}.json").read_text()) for name in RESULTS}
    missed = [name for name in RESULTS if not saved[name]["passed"]]
    if missed:
        raise SystemExit(f"STOP: {missed} missed a target. The fallback of the contract decides the final model")
    print("final model: fast model with the average of three networks. All steps 5.1 to 5.4 met their targets")
    export()
    print(f"three ONNX files written. Comparing on {COMPARED_RUNS} validation runs, all 40 steps", flush=True)
    worst = compare()
    good = all(config.meets(LIMITS[k], v) for k, v in worst.items())
    (base.OUT / "freeze.json").write_text(json.dumps({"passed": good, "final_model": "fast model, average of 3 networks", "differences": worst,
                                                      "runs": COMPARED_RUNS, "code_sha256": code_marks(), "sizes_kb": {k: round(f.stat().st_size / 1000) for k, f in FILES.items()}}, indent=1))
    (base.MODEL / "model_card.md").write_text(card(saved, worst))
    targets = config.contract()["targets"]
    print(f"\n{'compared output':28}{'largest relative difference':>28}{'limit':>9}")
    for name, value in worst.items():
        print(f"{name:28}{value:28.1e}{targets[LIMITS[name]]['value']:9.0e}")
    print(f"\ncompared in {time.time() - begin:.0f} s")
    print(f"files: {', '.join(f'{f.name} {f.stat().st_size / 1000:.0f} kB' for f in FILES.values())}")
    print("STEP 5.5 PASSED" if good else "STEP 5.5 FAILED: fix the export before the lock")


if __name__ == "__main__":
    main()
