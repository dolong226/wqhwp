"""Check that a machine reproduces the optimizer protocol before running run_extended.py there.

Recomputes depth p = 3 from the stored p = 2 angles (EXACT and Q2, SK n = 14, idx 0), compares r with
results/tradeoff.json and prints the library versions. A difference of 0.0 means bit-identical results; differences of
order 1e-12 or below come from a different BLAS or library build and do not affect the reported medians.
results/windows_check.txt is the output of this check on the Windows machine.
Usage (from release/): OMP_NUM_THREADS=1 python scripts/check_platform.py
"""
import json
import platform
import sys

import numpy as np
import scipy

import run_extended as X

print("python", sys.version.split()[0], "| numpy", np.__version__, "| scipy", scipy.__version__,
      "|", platform.platform(), platform.machine())
inst = json.loads(X.TRADEOFF.read_text())["instances"][0]
for arm in ("EXACT", "Q2"):
    r = X.deep_task((14, 0, inst["seed"], arm, 3, inst["arms"][arm]["p"]["2"]["angles"]))[0]["r"]
    print(arm, "r(p=3) diff vs tradeoff.json:", r - inst["arms"][arm]["p"]["3"]["r"])
