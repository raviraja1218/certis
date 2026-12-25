"""Usage: python tools/lock.py lock results/phase1  |  python tools/lock.py verify"""
import hashlib, json, stat, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCKS = ROOT / "locks"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def scan(folder):
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(folder.rglob("*"))
            if p.is_file() and p.name != ".DS_Store" and "__pycache__" not in p.parts}


def lock(folder):
    folder = (ROOT / folder).resolve()
    record = LOCKS / ("_".join(folder.relative_to(ROOT).parts) + ".json")
    if record.exists():
        sys.exit(f"STOP: {record.name} exists. Make a new version folder instead.")
    files = scan(folder)
    if not files:
        sys.exit("STOP: folder is missing or empty.")
    LOCKS.mkdir(exist_ok=True)
    record.write_text(json.dumps({"folder": str(folder.relative_to(ROOT)), "files": files}, indent=1))
    for name in files:
        (ROOT / name).chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"LOCKED {len(files)} files -> {record.name}")


def verify():
    bad = []
    records = sorted(LOCKS.glob("*.json"))
    for record in records:
        saved = json.loads(record.read_text())
        now = scan(ROOT / saved["folder"])
        for name in sorted(set(saved["files"]) | set(now)):
            if saved["files"].get(name) != now.get(name):
                bad.append(name)
    if bad:
        sys.exit("STOP, locked files changed:\n" + "\n".join(bad))
    print(f"OK: {len(records)} locks verified", *[r.stem for r in records])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "lock":
        lock(sys.argv[2])
    elif sys.argv[1:] == ["verify"]:
        verify()
    else:
        sys.exit(__doc__)
