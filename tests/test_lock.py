"""Every test uses a small temporary project, so real locks are never touched."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

LOCK = Path(__file__).resolve().parents[1] / "tools" / "lock.py"


def run(project, *args):
    done = subprocess.run([sys.executable, str(project / "tools" / "lock.py"), *args],
                          capture_output=True, text=True)
    return done.returncode, done.stdout + done.stderr


@pytest.fixture
def project(tmp_path):
    (tmp_path / "tools").mkdir()
    shutil.copy(LOCK, tmp_path / "tools" / "lock.py")
    folder = tmp_path / "results" / "demo"
    (folder / "inner").mkdir(parents=True)
    (folder / "a.txt").write_text("one")
    (folder / "inner" / "b.txt").write_text("two")
    code, text = run(tmp_path, "lock", "results/demo")
    assert code == 0 and "LOCKED 2 files" in text
    return tmp_path


def assert_stop(project, name):
    code, text = run(project, "verify")
    assert code != 0 and "STOP" in text and name in text


def test_untouched_folder_passes(project):
    code, text = run(project, "verify")
    assert code == 0 and "OK: 1 locks verified" in text


def test_changed_file_is_caught(project):
    file = project / "results" / "demo" / "a.txt"
    file.chmod(0o644)
    file.write_text("changed")
    assert_stop(project, "a.txt")


def test_added_file_is_caught(project):
    (project / "results" / "demo" / "new.txt").write_text("new")
    assert_stop(project, "new.txt")


def test_deleted_file_is_caught(project):
    (project / "results" / "demo" / "inner" / "b.txt").unlink()
    assert_stop(project, "b.txt")


def test_second_lock_is_refused(project):
    code, text = run(project, "lock", "results/demo")
    assert code != 0 and "STOP" in text


def test_missing_folder_is_refused(project):
    code, text = run(project, "lock", "results/nothing")
    assert code != 0 and "STOP" in text


def test_locked_files_are_read_only(project):
    assert (project / "results" / "demo" / "a.txt").stat().st_mode & 0o222 == 0


def test_mac_and_python_cache_files_are_ignored(project):
    (project / "results" / "demo" / ".DS_Store").write_text("x")
    cache = project / "results" / "demo" / "__pycache__"
    cache.mkdir()
    (cache / "x.pyc").write_text("x")
    assert run(project, "verify")[0] == 0
