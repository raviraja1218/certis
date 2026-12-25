"""Step 1.2: join all checks into tool_report.md. Usage: python tools/make_tool_report.py"""
import json, subprocess, sys
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "results" / "phase1"
WEB = OUT.parents[1] / "web" / "toolcheck" / "package.json"
REPLACEMENT = {"PyTorch MPS": "PyTorch CPU", "ONNX WebGPU": "ONNX WASM",
               "MuJoCo soft body": "Postponed: baseline only"}

python = json.loads((OUT / "check_python.json").read_text())
groups = {"Python": python["results"]}
for name in ("chrome", "safari"):
    path = OUT / f"check_{name}.json"
    if not path.exists():
        sys.exit(f"STOP: {path.name} is missing. Open the test page in {name.title()}.")
    groups[name.title()] = json.loads(path.read_text())["results"]

package = json.loads(WEB.read_text())
node = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout.strip()
versions = {**python["versions"], "node": node, **package["dependencies"], **package["devDependencies"]}

lines = ["# CERTIS tool report (step 1.2)", "", python["system"], "",
         "| Where | Tool | Result | Detail | Decision |", "|---|---|---|---|---|"]
blocked = []
for where, results in groups.items():
    for tool, r in results.items():
        decision = "Use it" if r["pass"] else REPLACEMENT.get(tool, "BLOCKED")
        if decision == "BLOCKED":
            blocked.append(f"{where}: {tool}")
        detail = r["detail"].replace("|", "/").replace("\n", " ")
        lines.append(f"| {where} | {tool} | {'pass' if r['pass'] else 'fail'} | {detail} | {decision} |")
lines += ["", "Gmsh is not installed: it loads a second OpenMP runtime beside PyTorch. "
          "The NumPy mesh replaces it.", "", "## Versions", ""]
lines += [f"- {name}: {number}" for name, number in versions.items()]
(OUT / "tool_report.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("\nSTEP 1.2 BLOCKED: " + ", ".join(blocked) if blocked else "\nSTEP 1.2 PASSED")
