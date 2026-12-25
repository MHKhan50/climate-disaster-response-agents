#!/bin/bash
# Installs the package, runs the tests, downloads CrisisLexT26 (not committed) and runs the full study (~55 min on CPU).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -q -e ".[dev]"
python3 -m pytest -q
crisisfilter --data data --out results --figures figures
