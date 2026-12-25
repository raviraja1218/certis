"""Step 3.4: does the residual follow the true error, and does the neural model beat the linear one?
All rules come from results/phase3/risk_plan.yaml, which was committed before the pilot was run.
Usage: python -m model.risk_test"""
import json, time

import numpy as np
from scipy.stats import spearmanr

from data.pilot_stats import read
from model.reduced import ReducedModel, Shapes, train_correction
from sim import mesh
from sim.strain import Average
from tools import config

OUT = config.ROOT / "results" / "phase3"
NEAR_MM = 6.0


def load_pilot():
    rows, runs = read("pilot_v1")
    order = np.argsort([int(r["seed"]) for r in rows])
    return [{"case": json.loads(str(runs[i]["case"])), "moves": runs[i]["displacement_mm"],
             "target": runs[i]["gripper_target_mm"], "strain": runs[i]["strain_averaged"]} for i in order]


def tissue_of(run):
    return [run["case"][k] for k in ("poisson", "thickness_mm", "grip_y_mm")]


def measure(model, run, x, step, average, band):
    """Signals that need no truth, and the true errors, for one predicted shape x."""
    body, points, true = model.body, model.points, run["strain"][step][band]
    strain = average(x)[band]
    free = points[:, 0] > 0
    free[model.grip] = False
    near = free & (points[:, 0] <= run["case"]["band_width_mm"] + NEAR_MM)
    force = body.force(x)
    local = np.abs(body.stiffness(x).diagonal().reshape(-1, 3))
    return {"signal": float((np.abs(force) / local)[near].max()),
            "plain_residual": float(np.sqrt((force[free] ** 2).mean()) / body.material.mu),
            "true_error": float(np.abs(strain - true).max()),
            "highest_strain_error": float(abs(strain.max() - true.max())),
            "shape_error_mm": float(np.abs(x - points - run["moves"][step]).max())}


def score(runs, shapes, net, steps):
    """One row per run: the worst step of every quantity."""
    rows = []
    for run in runs:
        model = ReducedModel(shapes, net, run["case"])
        average = Average(model.body)
        band = mesh.band(model.points, model.body.tets, run["case"]["band_width_mm"])
        found = [measure(model, run, model.solve(run["target"][t]), t, average, band) for t in steps]
        rows.append({"seed": run["case"]["seed"], "law": run["case"]["law"],
                     **{k: max(f[k] for f in found) for k in found[0]}})
    return rows


def column(rows, name):
    return np.array([r[name] for r in rows])


def follow(rows, signal="signal", error="true_error"):
    return float(spearmanr(column(rows, signal), column(rows, error))[0])


def likely_range(function, count, draws=10000):
    """95% bootstrap range over the test runs."""
    rng = np.random.default_rng(0)
    values = [function(rng.integers(0, count, count)) for _ in range(draws)]
    return [float(v) for v in np.nanpercentile(values, (2.5, 97.5))]


def judge(linear, neural):
    def gain(pick, name):
        return float(1 - np.median(column(neural, name)[pick]) / np.median(column(linear, name)[pick]))

    everyone, normal = np.arange(len(neural)), [i for i, r in enumerate(neural) if r["law"] == "neo_hookean"]
    correlation, neural_gain = follow(neural), gain(everyone, "true_error")
    if config.meets("residual_correlation", correlation):
        first = "met"
    else:
        first = "missed: add ensemble spread" if correlation >= 0.3 else "missed: use ensemble spread as the main signal"
    return {
        "correlation": correlation,
        "correlation_95": likely_range(lambda p: follow([neural[i] for i in p]), len(neural), 2000),
        "correlation_target": first,
        "neural_gain": neural_gain, "neural_gain_95": likely_range(lambda p: gain(p, "true_error"), len(neural)),
        "neural_gain_target": "met" if config.meets("pilot_neural_gain", neural_gain) else "missed: keep the linear model",
        "median_true_error": {"linear": float(np.median(column(linear, "true_error"))),
                              "neural": float(np.median(column(neural, "true_error")))},
        "also_reported": {
            "correlation_linear_model": follow(linear),
            "correlation_plain_residual": follow(neural, "plain_residual"),
            "correlation_with_highest_strain_error": follow(neural, error="highest_strain_error"),
            "gain_highest_strain": gain(everyone, "highest_strain_error"),
            "correlation_neo_hookean_only": follow([neural[i] for i in normal]),
            "gain_neo_hookean_only": gain(normal, "true_error"),
            "neo_hookean_test_runs": len(normal)}}


def picture(linear, neural, verdict, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, NullFormatter
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
    for law, mark, name in (("neo_hookean", "o", "Neo-Hookean"), ("yeoh", "s", "Yeoh"), ("ogden", "^", "Ogden")):
        part = [i for i, r in enumerate(neural) if r["law"] == law]
        style = {"color": "#1f6f78" if law == "neo_hookean" else "#d1782b", "mfc": "none", "mew": 1.5, "ms": 7}
        if part:
            axes[0].plot(column(neural, "signal")[part], column(neural, "true_error")[part], mark, label=name, **style)
            axes[1].plot(column(linear, "true_error")[part], column(neural, "true_error")[part], mark, **style)
    axes[0].set(xscale="log", yscale="log", xlabel="Residual signal near the band (mm)",
                ylabel="True strain error of the neural model",
                title=f"Does the signal follow the error?  Rank correlation {verdict['correlation']:.2f}")
    for side, ticks in ((axes[0].xaxis, (0.02, 0.05, 0.1)), (axes[0].yaxis, (0.005, 0.01, 0.02, 0.05, 0.1))):
        side.set_major_locator(FixedLocator(ticks))
        side.set_major_formatter(lambda value, _: f"{value:g}")
        side.set_minor_formatter(NullFormatter())
    axes[0].legend(frameon=False, loc="lower right")
    top = 1.08 * max(column(linear, "true_error").max(), column(neural, "true_error").max())
    axes[1].plot([0, top], [0, top], color="#4a4a4a", lw=1)
    axes[1].text(0.97 * top, 0.06 * top, "neural model better below the line", ha="right", fontsize=9)
    axes[1].set(xlim=(0, top), ylim=(0, top), xlabel="True strain error, linear model", ylabel="True strain error, neural model",
                title=f"Neural against linear: error {verdict['neural_gain']:.0%} lower")
    axes[1].set_aspect("equal")
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.title.set_fontsize(11)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def run_test(runs, plan):
    pilot, rules = config.contract()["pilot_risk_test"], plan["models"]
    train, test = runs[:pilot["train"]], runs[pilot["train"]:]
    if len(test) != pilot["test"]:
        raise SystemExit("STOP: the risk test needs exactly 70 training and 30 test runs")
    moves = np.array([r["moves"].reshape(len(r["moves"]), -1) for r in train], float)
    shapes = Shapes(moves, np.array([tissue_of(r) for r in train]), rules["linear_shapes"], rules["neural_extra_shapes"])
    start = time.time()
    net = train_correction(shapes, rules["neural_layers"], rules["neural_seed"])
    print(f"training done, {time.time() - start:.0f} s", flush=True)
    linear = score(test, shapes, None, plan["runs"]["steps"])
    print(f"linear model tested, {time.time() - start:.0f} s", flush=True)
    neural = score(test, shapes, net, plan["runs"]["steps"])
    print(f"neural model tested, {time.time() - start:.0f} s", flush=True)
    return linear, neural


def main():
    plan = config.load(OUT / "risk_plan.yaml")
    linear, neural = run_test(load_pilot(), plan)
    verdict = judge(linear, neural)
    (OUT / "risk_test.json").write_text(json.dumps({**verdict, "linear_runs": linear, "neural_runs": neural}, indent=1))
    picture(linear, neural, verdict, OUT / "risk_test.png")
    print(json.dumps(verdict, indent=1))
    print(f"STEP 3.4 DONE. Residual signal: {verdict['correlation_target']}. Neural model: {verdict['neural_gain_target']}.")


if __name__ == "__main__":
    main()
