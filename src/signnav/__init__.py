"""sign-nav: reads wayfinding signs through smart glasses and tells a blind or low-vision
walker what they say, plus a small memory of the walk (docs/step1-goal.md, docs/step2-memory.md)."""
from pathlib import Path

# The checkout this package runs from (installed editable: `pip install -e .`). Config, data and
# run outputs live here, not inside the package.
REPO_ROOT = Path(__file__).resolve().parents[2]
