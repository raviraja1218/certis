"""Copy a locked folder to iCloud Drive and compare every copied file with its locked fingerprint.
Usage: python tools/backup_data.py data/v1"""
import json
import shutil
import sys
from pathlib import Path

from lock import LOCKS, ROOT, sha

CLOUD = Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs"


def backup(folder, cloud=CLOUD):
    record = LOCKS / (folder.strip("/").replace("/", "_") + ".json")
    if not record.exists():
        sys.exit(f"STOP: lock {folder} first")
    if not cloud.exists():
        sys.exit("STOP: iCloud Drive was not found on this Mac")
    files, goal, copied = json.loads(record.read_text())["files"], cloud / "certis_backup", 0
    for name, mark in files.items():
        place = goal / name
        if not place.exists() or place.stat().st_size != (ROOT / name).stat().st_size:
            place.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, place)
            copied += 1
    wrong = [name for name, mark in files.items() if sha(goal / name) != mark]
    print(f"{len(files)} files in the backup, {copied} copied now, {len(wrong)} wrong")
    print(f"BACKUP READY: {goal / folder}" if not wrong else f"BACKUP FAILED: {wrong[:5]}")
    return not wrong


if __name__ == "__main__":
    sys.exit(not backup(sys.argv[1]))
