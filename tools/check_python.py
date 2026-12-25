"""Step 1.2: test each Python tool. Usage: python tools/check_python.py"""
import json, platform, traceback
from importlib.metadata import version
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase1"
WEB = ROOT / "web" / "toolcheck" / "public"
OUT.mkdir(parents=True, exist_ok=True)
WEB.mkdir(parents=True, exist_ok=True)
results = {}


def rel(a, b):
    """Largest difference divided by the largest reference value."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return float(np.abs(a - b).max() / np.abs(b).max())


def check(name, func):
    try:
        ok, detail = func()
    except Exception as err:
        traceback.print_exc()
        ok, detail = False, f"{type(err).__name__}: {err}"
    results[name] = {"pass": bool(ok), "detail": detail}
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")


def scipy_solve():
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    def line(n):
        return sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1])
    grid = sp.kronsum(sp.kronsum(line(25), line(16)), line(3))
    A = sp.kron(grid, sp.eye(3)).tocsc()
    x_true = np.random.default_rng(0).normal(size=A.shape[0])
    error = rel(sla.spsolve(A, A @ x_true), x_true)
    return A.shape[0] == 3600 and error < 1e-10, f"{A.shape[0]} unknowns, relative error {error:.1e}"


def numpy_mesh():
    from itertools import permutations, product
    nx, ny, nz = 24, 15, 2
    axes = [np.linspace(0, s, n + 1) for s, n in ((80, nx), (50, ny), (6, nz))]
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
    vol = np.linalg.det(X[T[:, 1:]] - X[T[:, :1]]) / 6
    T[vol < 0] = T[vol < 0][:, [0, 2, 1, 3]]
    vol = np.linalg.det(X[T[:, 1:]] - X[T[:, :1]]) / 6
    ok = len(X) == 1200 and len(T) == 4320 and vol.min() > 0 and abs(vol.sum() - 24000) < 1e-6
    return ok, f"{len(X)} points, {len(T)} tetrahedra, volume {vol.sum():.3f} mm3 (replaces Gmsh)"


def small_net():
    import torch
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(30, 128), torch.nn.SiLU(),
                               torch.nn.Linear(128, 128), torch.nn.SiLU(),
                               torch.nn.Linear(128, 3))


def forward_and_grad(device):
    import torch
    net = small_net().to(device)
    x = torch.randn(1200, 30, generator=torch.Generator().manual_seed(1)).to(device)
    y = net(x)
    (y ** 2).mean().backward()
    return y.detach().cpu().numpy(), net[0].weight.grad.cpu().numpy()


def torch_cpu():
    y, g = forward_and_grad("cpu")
    return bool(np.isfinite(y).all() and np.isfinite(g).all()), f"output {y.shape}, gradient {g.shape}"


def torch_mps():
    import torch
    if not torch.backends.mps.is_available():
        return False, "MPS not available, use CPU"
    (y0, g0), (y1, g1) = forward_and_grad("cpu"), forward_and_grad("mps")
    ey, eg = rel(y1, y0), rel(g1, g0)
    return ey < 1e-4 and eg < 1e-4, f"CPU vs MPS: output {ey:.1e}, gradient {eg:.1e}"


def onnx_export():
    import onnx, onnxruntime as ort, torch
    net = small_net().eval()
    x = torch.randn(1200, 30, generator=torch.Generator().manual_seed(1))
    path = WEB / "tiny.onnx"
    torch.onnx.export(net, (x,), str(path), input_names=["x"], output_names=["y"],
                      dynamo=True, external_data=False)
    onnx.checker.check_model(str(path))
    y = net(x).detach().numpy()
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    error = rel(session.run(None, {"x": x.numpy()})[0], y)
    reference = {"shape": [1200, 30], "x": x.numpy().ravel().tolist(), "y": y.ravel().tolist()}
    (WEB / "reference.json").write_text(json.dumps(reference))
    return error < 1e-4, f"PyTorch vs ONNX {error:.1e}, file {path.stat().st_size / 1024:.0f} KB"


def mujoco_flex():
    import mujoco
    model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <option timestep="0.0002" integrator="Euler"/>
      <worldbody>
        <geom type="plane" size="1 1 .1"/>
        <flexcomp name="block" type="grid" count="5 5 3" spacing=".02 .02 .02"
                  pos="0 0 .1" dim="3" radius=".002" mass=".1">
          <contact selfcollide="none"/>
          <elasticity young="5e3" poisson="0.3" damping="0.001"/>
        </flexcomp>
      </worldbody>
    </mujoco>""")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    z0 = data.flexvert_xpos[:, 2].mean()
    for _ in range(2500):
        mujoco.mj_step(model, data)
    z1 = data.flexvert_xpos[:, 2].mean()
    warnings = int(sum(w.number for w in data.warning))
    ok = np.isfinite(data.qpos).all() and warnings == 0 and 0 < z1 < z0
    return ok, f"{model.nflexvert} points, mean height {z0:.3f} -> {z1:.3f} m after 2500 steps, {warnings} warnings"


for name, func in [("SciPy sparse solve", scipy_solve), ("NumPy mesh", numpy_mesh),
                   ("PyTorch CPU", torch_cpu), ("PyTorch MPS", torch_mps),
                   ("ONNX export", onnx_export), ("MuJoCo soft body", mujoco_flex)]:
    check(name, func)

packages = ["numpy", "scipy", "torch", "onnx", "onnxscript", "onnxruntime", "mujoco", "meshio"]
report = {"system": f"macOS {platform.mac_ver()[0]} {platform.machine()}, Python {platform.python_version()}",
          "versions": {p: version(p) for p in packages}, "results": results}
(OUT / "check_python.json").write_text(json.dumps(report, indent=1))
print(f"\n{sum(r['pass'] for r in results.values())} of {len(results)} passed")
