"""Step 2.2: check the material laws against numerical derivatives and save the results.
Usage: python -m sim.check_materials"""
import json

import numpy as np

from sim import materials, mesh
from sim.body import Body
from tools import config

OUT = config.ROOT / "results" / "phase2"
SHEAR_KPA, POISSON = 6.0, 0.45


def rel(a, b):
    return float(np.abs(a - b).max() / np.abs(b).max())


def slope(f, x, move, h=1e-3):
    """Numerical derivative of f at x in the direction move (4th order)."""
    return (8 * (f(x + h * move) - f(x - h * move)) - f(x + 2 * h * move) + f(x - 2 * h * move)) / (12 * h)


def rotations(n, rng):
    Q = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    return Q * np.sign(np.linalg.det(Q))[:, None, None]


def sample_deformations(rng):
    """Random stretches from 0.6 to 1.8, plus the awkward cases with equal stretches."""
    s = rng.uniform(0.6, 1.8, (200, 3))
    s[:20] = 1.0
    s[20:60, 1] = s[20:60, 2]
    s[60:80, 1] = s[60:80, 0] * (1 + 1e-6)
    s[80:100] = s[80:100, :1]
    return rotations(200, rng) @ (s[:, :, None] * rotations(200, rng))


def check(law):
    rng = np.random.default_rng(0)
    m = materials.make(law, SHEAR_KPA, POISSON)
    F = sample_deformations(rng)
    P, A = materials.stress(m, F), materials.tangent(m, F)
    P_num, A_num = np.zeros_like(P), np.zeros_like(A)
    for k in range(3):
        for l in range(3):
            move = np.zeros((3, 3))
            move[k, l] = 1.0
            P_num[:, k, l] = slope(lambda f: materials.energy(m, f), F, move)
            A_num[:, :, :, k, l] = slope(lambda f: materials.stress(m, f), F, move)

    body = Body(*mesh.flap(), m)
    X = body.points
    x = X * [1.10, 0.97, 1.02] + 3 * np.sin(X[:, [1, 2, 0]] / 15) + rng.normal(0, 0.05, X.shape)
    force, K = body.force(x), body.stiffness(x)
    force_error = stiffness_error = 0.0
    for _ in range(10):
        move = rng.normal(size=x.shape)
        exact = float((force * move).sum())
        scale = np.linalg.norm(force) * np.linalg.norm(move) / np.sqrt(x.size)
        force_error = max(force_error, abs(slope(body.energy, x, move) - exact) / scale)
        stiffness_error = max(stiffness_error, rel((K @ move.ravel()).reshape(x.shape), slope(body.force, x, move)))

    Q = rotations(1, rng)[0]
    turned = X @ Q.T + [5.0, -3.0, 2.0]
    unit = m.mu * 6.0**2
    small = np.eye(3) + 1e-6 * rng.normal(size=(20, 3, 3))
    strain = (small + np.swapaxes(small, 1, 2)) / 2 - np.eye(3)
    linear = 2 * m.mu * strain + m.lam * np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3)
    return {
        "stress_vs_numerical": rel(P, P_num),
        "tangent_vs_numerical": rel(A, A_num),
        "mesh_force_vs_numerical": force_error,
        "mesh_stiffness_vs_numerical": stiffness_error,
        "stiffness_not_symmetric": float(abs(K - K.T).max() / abs(K).max()),
        "force_at_rest": float(np.abs(body.force(X)).max() / unit),
        "force_after_rotation": float(np.abs(body.force(turned)).max() / unit),
        "rotation_changes_stress": rel(materials.stress(m, Q @ F), Q @ P),
        "small_strain_vs_linear": rel(materials.stress(m, small), linear),
        "pull_stress_at_1.3_n_per_mm2": float(materials.pull(m, 1.3)[1]),
        "yeoh_c2_over_mu": m.c2, "ogden_alpha": m.alpha,
    }


def passed(r):
    derivatives = [v for k, v in r.items() if k.endswith("_vs_numerical")]
    zero = ("stiffness_not_symmetric", "force_at_rest", "force_after_rotation", "rotation_changes_stress")
    return len(derivatives) == 4 and all(config.meets("derivative_error", v) for v in derivatives) \
        and all(r[k] < 1e-10 for k in zero) and r["small_strain_vs_linear"] < 1e-4


def picture(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axis = plt.subplots(figsize=(6.4, 4.2), layout="constrained")
    stretch = np.linspace(1, 1.5, 51)
    for law, name, colour, line in (("neo_hookean", "Neo-Hookean", "#1f6f78", "-"),
                                    ("yeoh", "Yeoh", "#d1782b", "--"), ("ogden", "Ogden", "#6a51a3", "-.")):
        m = materials.make(law, SHEAR_KPA, POISSON)
        axis.plot(stretch, [1000 * materials.pull(m, s)[1] for s in stretch], line, color=colour, lw=2, label=name)
    axis.set(xlabel="Stretch (length / rest length)", ylabel="Pulling stress (kPa)", xlim=(1, 1.5), ylim=(0, None))
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, title=f"Shear modulus {SHEAR_KPA:g} kPa, Poisson {POISSON:g}")
    figure.savefig(path, dpi=200)
    plt.close(figure)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {law: check(law) for law in materials.LAWS}
    (OUT / "material_tests.json").write_text(json.dumps(results, indent=1))
    picture(OUT / "material_curves.png")
    print(f"{'':32}" + "".join(f"{law:>13}" for law in materials.LAWS))
    for key in results["yeoh"]:
        print(f"{key:32}" + "".join(f"{results[law][key]:13.3g}" for law in materials.LAWS))
    print("STEP 2.2 PASSED" if all(passed(r) for r in results.values()) else "STEP 2.2 FAILED")


if __name__ == "__main__":
    main()
