"""Step 1.5: small elastic block -> arrays -> tiny network -> ONNX -> browser.
Test code only. The real solver is written fresh in Phase 2.
Usage: python tools/tiny_chain.py build  |  python tools/tiny_chain.py report"""
import json, sys
from itertools import permutations, product
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import config

OUT = config.ROOT / "results" / "phase1" / "tiny_chain"
SIZE, CELLS = np.array([20.0, 10.0, 6.0]), (8, 4, 2)
SHEAR_KPA, POISSON = 5.0, 0.40
FRAMES = 41


def rel(a, b):
    return float(np.abs(np.asarray(a, float) - b).max() / np.abs(b).max())


def make_block():
    nx, ny, nz = CELLS
    axes = [np.linspace(0, s, n + 1) for s, n in zip(SIZE, CELLS)]
    X = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    tets = []
    for cell in product(range(nx), range(ny), range(nz)):
        for order in permutations(range(3)):
            p, tet = list(cell), []
            for axis in (None, *order):
                if axis is not None:
                    p[axis] += 1
                tet.append((p[0] * (ny + 1) + p[1]) * (nz + 1) + p[2])
            tets.append(tet)
    T = np.array(tets)
    flip = np.linalg.det(X[T[:, 1:]] - X[T[:, :1]]) < 0
    T[flip] = T[flip][:, [0, 2, 1, 3]]
    return X, T


def outer_faces(T):
    faces = np.concatenate([T[:, f] for f in ([0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2])])
    _, first, count = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    return faces[first[count == 1]]


def stiffness(X, T):
    """Linear elasticity on 4-point tetrahedra. Units: N and mm."""
    import scipy.sparse as sp
    mu = SHEAR_KPA * config.contract()["units"]["kpa_to_n_per_mm2"]
    lam = 2 * mu * POISSON / (1 - 2 * POISSON)
    C = np.diag([2 * mu] * 3 + [mu] * 3)
    C[:3, :3] += lam
    edges = np.transpose(X[T[:, 1:]] - X[T[:, :1]], (0, 2, 1))
    volume = np.linalg.det(edges) / 6
    G = np.linalg.inv(edges)
    G = np.concatenate([-G.sum(1, keepdims=True), G], 1)
    B = np.zeros((len(T), 6, 12))
    for a in range(4):
        x, y, z = G[:, a].T
        B[:, 0, 3 * a], B[:, 1, 3 * a + 1], B[:, 2, 3 * a + 2] = x, y, z
        B[:, 3, 3 * a], B[:, 3, 3 * a + 1] = y, x
        B[:, 4, 3 * a + 1], B[:, 4, 3 * a + 2] = z, y
        B[:, 5, 3 * a], B[:, 5, 3 * a + 2] = z, x
    Ke = np.einsum("eki,kl,elj,e->eij", B, C, B, volume)
    dof = (3 * T[:, :, None] + np.arange(3)).reshape(len(T), 12)
    rows, cols = np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel()
    return sp.csc_matrix((Ke.ravel(), (rows, cols)), shape=(X.size, X.size))


def solve(X, K, moves):
    """Hold the face x = 0, move the far edge, and find where all other points settle."""
    import scipy.sparse.linalg as sla
    held = np.flatnonzero(X[:, 0] == 0)
    grip = np.flatnonzero((X[:, 0] == SIZE[0]) & (X[:, 2] == SIZE[2]))
    fixed = (3 * np.concatenate([held, grip])[:, None] + np.arange(3)).ravel()
    free = np.setdiff1d(np.arange(X.size), fixed)
    factor = sla.splu(K[free][:, free])
    U, F, worst = np.zeros((len(moves), X.size)), np.zeros((len(moves), 3)), 0.0
    for i, move in enumerate(moves):
        u = U[i].reshape(-1, 3)
        u[grip] = move
        U[i, free] = factor.solve(-(K[free] @ U[i]))
        force = K @ U[i]
        F[i] = force.reshape(-1, 3)[grip].sum(0)
        if np.abs(force).max() > 0:
            worst = max(worst, np.abs(force[free]).max() / np.abs(force).max())
    return U.reshape(len(moves), -1, 3), F, float(worst)


def build():
    import onnx, onnxruntime as ort, torch
    OUT.mkdir(parents=True, exist_ok=True)
    X, T = make_block()
    K = stiffness(X, T)
    rigid = np.abs(K @ np.tile([1.0, 2.0, 3.0], len(X))).max() / np.abs(K).max()

    rng = np.random.default_rng(0)
    limit = np.array([2.0, 2.0, 4.0])
    train_moves = rng.uniform(-limit, limit, (80, 3))
    s = np.linspace(0, 1, FRAMES)
    path = np.stack([-1.0 * s**2, 1.5 * np.sin(np.pi * s), 4.0 * s], 1)
    train_u, _, r1 = solve(X, K, train_moves)
    U, force, r2 = solve(X, K, path)
    residual = max(r1, r2)
    np.savez_compressed(OUT / "chain.npz", points_mm=X, tetrahedra=T,
                        displacement_mm=U.astype(np.float32), gripper_target_mm=path.astype(np.float32),
                        force_true_n=force.astype(np.float32))

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.tensor([*(1 / SIZE), *(1 / limit)], dtype=torch.float32))
            self.layers = torch.nn.Sequential(torch.nn.Linear(6, 64), torch.nn.SiLU(),
                                              torch.nn.Linear(64, 64), torch.nn.SiLU(), torch.nn.Linear(64, 3))
        def forward(self, x):
            return self.layers(x * self.scale)

    def inputs(moves):
        left = np.broadcast_to(X, (len(moves), *X.shape))
        right = np.broadcast_to(np.asarray(moves)[:, None], left.shape)
        return torch.tensor(np.concatenate([left, right], -1).reshape(-1, 6), dtype=torch.float32)

    torch.manual_seed(0)
    net, x, y = Net(), inputs(train_moves), torch.tensor(train_u.reshape(-1, 3), dtype=torch.float32)
    steps = 3000
    optimizer = torch.optim.Adam(net.parameters(), lr=3e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    for step in range(steps):
        pick = torch.randint(len(x), (2048,))
        loss = ((net(x[pick]) - y[pick]) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 1000 == 0:
            print(f"training step {step}, loss {loss.item():.2e}")

    net.eval()
    x = inputs(path)
    predicted = net(x).detach().numpy()
    torch.onnx.export(net, (x,), str(OUT / "tiny.onnx"), input_names=["x"], output_names=["y"],
                      dynamo=True, external_data=False, verbose=False)
    onnx.checker.check_model(str(OUT / "tiny.onnx"))
    session = ort.InferenceSession(str(OUT / "tiny.onnx"), providers=["CPUExecutionProvider"])
    reference = {"frames": FRAMES, "points": X.ravel().tolist(), "faces": outer_faces(T).ravel().tolist(),
                 "x": x.numpy().ravel().tolist(), "network": predicted.ravel().tolist(),
                 "solver": U.astype(np.float32).ravel().tolist(), "force": np.linalg.norm(force, axis=1).tolist()}
    (OUT / "reference.json").write_text(json.dumps(reference))
    summary = {"points": len(X), "tetrahedra": len(T), "frames": FRAMES,
               "solver_residual": residual, "rigid_move_force": float(rigid),
               "largest_move_mm": float(np.abs(U).max()), "largest_force_n": float(np.abs(force).max()),
               "network_vs_solver": rel(predicted, U.reshape(-1, 3)),
               "pytorch_vs_onnx": rel(session.run(None, {"x": x.numpy()})[0], predicted)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    good = residual < 1e-10 and rigid < 1e-10 and summary["network_vs_solver"] < 0.1 \
        and config.meets("browser_match", summary["pytorch_vs_onnx"])
    print("BUILD PASSED" if good else "BUILD FAILED")


def report():
    summary = json.loads((OUT / "summary.json").read_text())
    lines = ["# Tiny full chain (step 1.5)", "", "Test of the tools only. Not a research result.", "",
             *[f"- {k}: {v:.3g}" for k, v in summary.items()], "",
             "| Browser | Network | Relative error | Moving mesh |", "|---|---|---|---|"]
    good = True
    for name in ("chrome", "safari"):
        path = OUT / f"browser_{name}.json"
        if not path.exists():
            sys.exit(f"STOP: {path.name} is missing. Open the page in {name.title()}.")
        r = json.loads(path.read_text())
        good &= r["moving"] and "wasm" in r["errors"]
        for provider, error in r["errors"].items():
            good &= config.meets("browser_match", error)
            lines.append(f"| {name.title()} | {provider} | {error:.1e} | {r['moving']} |")
    lines += ["", "STEP 1.5 PASSED" if good else "STEP 1.5 FAILED"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    {"build": build, "report": report}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
