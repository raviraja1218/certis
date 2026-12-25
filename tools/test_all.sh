#!/bin/bash
# Check all locks, then run all tests. Give a file name to also save the log:
# bash tools/test_all.sh results/phase1/test_log.txt
set -euo pipefail
cd "$(dirname "$0")/.."
{
  date
  python --version
  python tools/lock.py verify
  python -m pytest -q -p no:cacheprovider
  echo "ALL TESTS PASSED"
} 2>&1 | tee "${1:-/dev/null}"
