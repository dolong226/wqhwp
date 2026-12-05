#!/usr/bin/env bash
# Regenerate every result and number of the paper. Run from this directory with numpy/scipy from requirements.txt.
# Core results: about 6 h on a laptop with 8 workers (the QAOA simulations dominate).
# EXTENDED=1 also reruns the extended experiments (about 20 h) into results_extended/ and builds numbers.tex from there.
set -euo pipefail
PY=${PYTHON:-python}
W=${WORKERS:-8}
export OMP_NUM_THREADS=1
$PY scripts/verify_circuits.py               # gate-level check, 108 configurations (~1 s)
$PY scripts/run_resources.py                 # resources table, n = 16..256 (~2 s)
$PY scripts/run_preservation.py enumerate    # optimum preservation, n = 12..24 (~1 min)
for C in tradeoff.json tradeoff_regular3.json; do    # QAOA on 48 SK + 48 weighted 3-regular MaxCut instances (~3.5 h + ~2 h)
  $PY scripts/run_tradeoff.py --config $C --workers "$W"
  $PY scripts/run_preservation.py tradeoff $C       # preservation vs P_ret on the same instances (~15 s)
done
$PY scripts/run_noise.py --workers 3         # optimizer noise of EXACT (~40 min)
EXT=results
if [ "${EXTENDED:-0}" = "1" ]; then
  EXT=results_extended
  $PY scripts/run_extended.py all --workers "$W" --out "$EXT"
fi
$PY scripts/make_numbers.py --extended "$EXT"     # results/numbers.tex
$PY figures/fig_scheme.py                        # figures/fig_scheme_body.tex
$PY figures/fig_budget.py                        # figures/fig_budget_body.tex (reads results/deep_n*.jsonl)
# Results in results/ were produced with Python 3.14.7 on macOS (Apple Accelerate BLAS), except sk_n20.jsonl and
# deep_n18_part2-3.jsonl (Python 3.14.5, Windows 11, OpenBLAS); see README.md.
