"""Step 2.4: check the solver against exact theory and against a finer mesh.
Usage: python -m sim.verify"""
import json

import numpy as np

from sim import materials, mesh
from sim.body import Body
from sim.check_solver import movement
from sim.solver import Solver, curved_path
from sim.strain import Average
from tools import config

OUT = config.ROOT / "results" / "phase2"
# Decided before the check was run: 10 movements, 10 gripper steps, and the median change counts.
MOVEMENTS, STEPS = 10, 10
RADII = ("4", "6")  # the planned averaging radius and its fallback, in mm
STRETCHES = (1.1, 1.2, 1.3, 1.4, 1.5)
NAMES = {"neo_hookean": "Neo-Hookean", "yeoh": "Yeoh", "ogden": "Ogden"}
COLOURS = {"neo_hookean": "#1f6f78", "yeoh": "#d1782b", "ogden": "#6a51a3"}


def stretch_test(law):
    """Pull the whole flap in x with free sides. The exact stress is known."""
    points, tets = mesh.flap()
    body = Body(points, tets, materials.make(law, 6.0, 0.45))
    size, end = points.max(0), np.flatnonzero(points[:, 0] == points[:, 0].max())
    hold = points == 0
    hold[end, 0] = True
    path = np.zeros((len(STRETCHES) + 1, 3))
    path[1:, 0] = (np.array(STRETCHES) - 1) * size[0]
    run = Solver(body, end, hold=hold).run(path)
    exact = np.array([materials.pull(body.material, s)[1] for s in STRETCHES])
    solved = run.force[1:, 0] / (size[1] * size[2])
    return {"converged": bool(run.converged.all()), "exact_n_per_mm2": exact.tolist(),
            "solver_n_per_mm2": solved.tolist(), "worst_error": float(np.abs(solved / exact - 1).max())}


def flap_run(case, fine, radii):
    points, tets = mesh.flap(case["thickness_mm"], fine)
    body = Body(points, tets, materials.make(case["law"], case["shear_kpa"], case["poisson"]))
    solver = Solver(body, mesh.grip(points, (80.0, case["grip_y_mm"])))
    path = curved_path((case["pull_mm"], case["side_mm"], case["lift_mm"]), case["bend_mm"], STEPS)
    run = solver.run(path)
    if not run.converged.all():
        raise RuntimeError(f"seed {case['seed']} did not converge")
    band = mesh.band(points, tets, 12.0)
    strain = {f"{r:g}": float(Average(body, r)(run.x[-1])[band].max()) for r in radii}
    return strain, float(np.linalg.norm(run.force[-1]))


def mesh_test(radii):
    start, rows = config.contract()["splits"]["solver_check"]["seed_start"], []
    for seed in range(start, start + MOVEMENTS):
        case = movement(seed)
        (flap, force), (fine, fine_force) = flap_run(case, False, radii), flap_run(case, True, radii)
        rows.append({"seed": seed, "law": case["law"], "flap_strain": flap, "fine_strain": fine,
                     "flap_force_n": force, "fine_force_n": fine_force})
        print(f"seed {seed}  " + "  ".join(f"{r} mm: {flap[r]:.3f} / {fine[r]:.3f} ({flap[r] / fine[r] - 1:+.1%})"
                                           for r in flap) + f"  force ({force / fine_force - 1:+.1%})", flush=True)
    return rows


def change(rows, radius=None):
    """Size of the change from the flap mesh to the finer mesh, for strain or for force."""
    if radius is None:
        return np.array([abs(r["flap_force_n"] / r["fine_force_n"] - 1) for r in rows])
    return np.array([abs(r["flap_strain"][radius] / r["fine_strain"][radius] - 1) for r in rows])


def stretch_picture(stretch, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    line = np.linspace(1, 1.5, 51)
    for law, r in stretch.items():
        m = materials.make(law, 6.0, 0.45)
        axis.plot(line, [1000 * materials.pull(m, s)[1] for s in line], color=COLOURS[law], lw=1.8,
                  label=f"{NAMES[law]}, exact")
        axis.plot(STRETCHES, 1000 * np.array(r["solver_n_per_mm2"]), "o", ms=7, mfc="none", mew=1.6,
                  color=COLOURS[law], label=f"{NAMES[law]}, solver")
    axis.set(xlabel="Stretch (length / rest length)", ylabel="Pulling stress (kPa)", xlim=(1, 1.52), ylim=(0, None))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False)
    figure.savefig(path, dpi=200)
    plt.close(figure)


def mesh_picture(rows, radii, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 4.4), layout="constrained")
    for radius, colour, mark in zip(radii, ("#1f6f78", "#d1782b"), "os"):
        axes[0].plot([r["fine_strain"][radius] for r in rows], [r["flap_strain"][radius] for r in rows], mark,
                     color=colour, mfc="none", mew=1.6, ms=7, label=f"{radius} mm average")
    axes[1].plot([r["fine_force_n"] for r in rows], [r["flap_force_n"] for r in rows], "o",
                 color="#6a51a3", mfc="none", mew=1.6, ms=7)
    limit = config.contract()["targets"]["mesh_strain_change"]["value"]
    for axis, title, unit in zip(axes, ("Largest averaged strain in the band", "Gripper force"), ("", " (N)")):
        top = 1.08 * max(axis.get_xlim()[1], axis.get_ylim()[1])
        axis.plot([0, top], [0, top], color="#4a4a4a", lw=1, label="No change")
        axis.fill_between([0, top], [0, top * (1 - limit)], [0, top * (1 + limit)], color="#4a4a4a", alpha=0.15,
                          lw=0, label=f"Within {limit:.0%}")
        axis.set(title=title, xlabel=f"Finer mesh{unit}", ylabel=f"Flap mesh{unit}", xlim=(0, top), ylim=(0, top))
        axis.set_aspect("equal")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, loc="upper left")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    radii = RADII
    stretch = {law: stretch_test(law) for law in materials.LAWS}
    for law, r in stretch.items():
        print(f"stretch test {law:12} worst error {r['worst_error']:.1e}")
    print("\nlargest averaged strain, flap mesh / finer mesh (change)")
    rows = mesh_test([float(r) for r in radii])
    strain = {r: {"median": float(np.median(change(rows, r))), "worst": float(change(rows, r).max())} for r in radii}
    force = {"median": float(np.median(change(rows))), "worst": float(change(rows).max())}
    stretch_ok = all(r["converged"] and config.meets("stretch_error", r["worst_error"]) for r in stretch.values())
    met = {r: config.meets("mesh_strain_change", strain[r]["median"]) for r in radii}
    summary = {"stretch_test": stretch, "stretch_passed": stretch_ok, "strain_change": strain,
               "force_change": force, "strain_target_met": met, "movements": rows}
    (OUT / "verification.json").write_text(json.dumps(summary, indent=1))
    stretch_picture(stretch, OUT / "stretch_test.png")
    mesh_picture(rows, radii, OUT / "mesh_check.png")

    word = {True: "met", False: "MISSED"}
    lines = ["# Solver verification (step 2.4)", "", "## Stretch test against the exact formula", "",
             "| Law | Worst error | Target 2% |", "|---|---|---|",
             *[f"| {NAMES[k]} | {r['worst_error']:.1e} | {word[config.meets('stretch_error', r['worst_error'])]} |"
               for k, r in stretch.items()],
             "", "## Flap mesh against the finer mesh", "",
             f"{MOVEMENTS} random movements. The median change decides, as fixed before the check.", "",
             "| Quantity | Median change | Worst change | Target 5% |", "|---|---|---|---|",
             *[f"| Strain, {r} mm average | {strain[r]['median']:.1%} | {strain[r]['worst']:.1%} | {word[met[r]]} |"
               for r in radii],
             f"| Gripper force | {force['median']:.1%} | {force['worst']:.1%} | no target |", ""]
    if met[radii[1]] and not met[radii[0]]:
        lines += ["The 4 mm average missed the target, so the 6 mm fallback is used from here on.",
                  "Some movements still change by more than 5%, which is a stated limit of the simulator.", ""]
    if not any(met.values()):
        lines += ["The strain target was missed, also with the 6 mm fallback. This is recorded and not hidden:",
                  "the largest strain near the clamped edge still depends on mesh size. All later results are true",
                  "for this mesh, and the size of the change is a stated limit of the simulator.", ""]
    (OUT / "verification.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))
    if not stretch_ok:
        print("STEP 2.4 FAILED: fix the solver before going on")
    elif met[radii[0]]:
        print("STEP 2.4 PASSED")
    elif met[radii[1]]:
        print("STEP 2.4 PASSED WITH FALLBACK: use the 6 mm radius")
    else:
        print("STEP 2.4 DONE: stretch test passed, strain target missed and recorded")


if __name__ == "__main__":
    main()
