#!/bin/bash
# Downloads CrisisLexT26 from the authors' GitHub repository (not committed), runs tests and the evaluation (about 8 minutes).
set -e
cd "$(dirname "$0")/.."
python3 -m pip install --user -q numpy scikit-learn pytest
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m crisisfilter.run
