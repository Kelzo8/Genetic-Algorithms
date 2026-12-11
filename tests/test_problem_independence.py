"""The GP engine and the symbolic regression problem never load TSP code, so a
new problem can be added without touching tsp/."""

import subprocess
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[1]

# Imports every module of GP/ and symreg/, then lists any tsp modules loaded.
CHECK = """
import pkgutil, importlib, sys
import GP, symreg
for package in (GP, symreg):
    for module in pkgutil.iter_modules(package.__path__):
        importlib.import_module(f"{package.__name__}.{module.name}")
print(sorted(name for name in sys.modules if name == "tsp" or name.startswith("tsp.")))
"""


def test_the_gp_engine_and_symbolic_regression_load_no_tsp_code():
    # A fresh interpreter: this test session has already imported tsp.
    loaded = subprocess.run([sys.executable, "-c", CHECK], cwd=REPOSITORY,
                            capture_output=True, text=True, check=True).stdout

    assert loaded.strip() == "[]"
