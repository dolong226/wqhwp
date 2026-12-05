# Weight rounding and Hamming-weight phasing for low-T-count weighted QAOA phase separators

Code and data for the paper by Do Duc Long and Nguyen Van Duy (2026; full citation to be added on publication).

On a fault-tolerant computer each arbitrary-angle rotation costs tens of $T$ gates, and the phase separator of a
weighted QAOA needs one rotation per term because every weight gives a different angle. Rounding each weight to a sign
times a $b$-bit magnitude leaves at most $2^b-1$ distinct angles; all terms with the same magnitude are then applied
together with Hamming-weight phasing (HWP), and the sign costs one Clifford gate. Samples are always scored with the
original cost, so the price of rounding is a loss of QAOA solution quality, which this code measures, together with
what the saved $T$ gates buy when they are spent on more layers.

## Layout

```
wqhwp/            library
  instances.py    SK and weighted 3-regular MaxCut instances, exact energies, optimum-preservation test
  quantize.py     Q_b (sign + b-bit magnitude), MAGKM_b, PRUNE_b, CLUSTER_k (optimal 1D k-means), GRID_k
  qaoa.py         statevector QAOA, L-BFGS-B with INTERP initialization
  resources.py    rotations / Toffolis / ancillas / T-count of every construction, cost models M1 and M2
  circuits.py     reversible gate-level simulation used to verify the constructions
scripts/          one script per result (see table below)
configs/          parameters of each script (instance sizes, seeds, arms, batch sizes)
results/          raw outputs (JSON / JSON lines) and numbers.tex, the LaTeX macros quoted in the paper
figures/          scripts that write the TikZ bodies of the method figure and the equal-T-budget figure
```

## Reproducing the paper

Python 3.14 with the versions in `requirements.txt`:

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
./reproduce.sh            # core results, about 6 h on a laptop with 8 workers
EXTENDED=1 ./reproduce.sh # also the extended experiments (deeper circuits, more families, n = 20): about 20 h more
```

| script | in the paper | output | time |
|---|---|---|---|
| `scripts/verify_circuits.py` | gate-level check of 108 configurations (Method) | `results/verify.json` | ~1 s |
| `scripts/run_resources.py` | resources table, n = 16..256 | `results/resources.json` | ~2 s |
| `scripts/run_preservation.py enumerate` | optimum preservation, n = 12..24 (exhaustive) | `results/preservation.json` | ~1 min |
| `scripts/run_tradeoff.py --config tradeoff.json` | quality-per-bit table, 48 SK instances, p = 1..3; equal T budget at p <= 3 | `results/tradeoff.json` | ~3.5 h |
| `scripts/run_tradeoff.py --config tradeoff_regular3.json` | weighted MaxCut on 3-regular graphs (48 instances) | `results/tradeoff_regular3.json` | ~2 h |
| `scripts/run_preservation.py tradeoff <config>` | preservation of the optimum vs. retention of P_opt | `results/preservation_<output>` | ~15 s |
| `scripts/run_noise.py` | optimizer noise: EXACT re-optimized from independent random starts | `results/noise_exact.json` | ~40 min |
| `scripts/run_extended.py coarse` | precision-matched (coarse-synthesis) baseline | `results/coarse_synthesis.jsonl` | ~5 min |
| `scripts/run_extended.py deep` | deeper circuits, p = 4..6, on the 48 SK instances | `results/deep_n{14,16,18}*.jsonl` | ~12 h |
| `scripts/run_extended.py families` | Student-t5 and log-uniform weights (24 instances each) | `results/families.jsonl` | ~1.5 h |
| `scripts/run_extended.py n20` | 8 SK instances with n = 20 | `results/sk_n20.jsonl` | ~5.5 h |
| `scripts/make_numbers.py` | all numbers in the text and tables | `results/numbers.tex` | ~10 s |
| `figures/fig_scheme.py`, `figures/fig_budget.py` | method figure; r against cumulative T-count | `figures/fig_*_body.tex` | ~1 s |

Times are the measured wall-clock times of the stored runs (2-8 workers). Run the scripts from this directory. `run_extended.py` appends to its output files and skips finished units, so a run
into `results/` finds nothing to do; use `--out DIR` to recompute into another directory, and
`scripts/check_platform.py` to see whether a new machine reproduces the stored optimizer runs.

## Provenance

- The JSON outputs record the SHA-256 of the script and config that produced them and the Python / NumPy / SciPy
  versions. With `OMP_NUM_THREADS=1` and the versions in `requirements.txt` the outputs are reproduced bit for bit on
  the machine they were produced on; on other platforms (different BLAS) the optimizer may reach slightly different
  local optima, which changes the numbers in the last digits only.
- All results were produced on macOS (Apple Accelerate BLAS) with Python 3.14.7, NumPy 2.5.4 and SciPy 1.18.1, except
  `sk_n20.jsonl` and `deep_n18_part2-3.jsonl`, which were produced on Windows 11 (OpenBLAS) with Python 3.14.5 and the
  same NumPy and SciPy. `results/windows_check.txt` shows that this machine reproduces r at p = 3 to about 1e-13.
- The extended results were produced by an earlier version of `run_extended.py` that had the parameters of
  `configs/extended.json` built in and used other file names; the current script reproduces the stored lines bit for
  bit on macOS (checked on units of `deep`, `families` and `coarse`).
- The rounding arms were renamed from `BP<b>` to `Q<b>` after `tradeoff*.json` and `preservation*.json` were computed.
  Only the arm names changed; the script and config hashes stored in these files refer to the versions in commit
  `5b72ab1`.

## Definitions used in the code

- Instances: SK, complete graph, $w_{ij}\sim\mathcal N(0,1)$; weighted MaxCut on random 3-regular graphs,
  $w_e\sim U(0,1)$; complete graphs with Student-$t_5$ weights or log-uniform weights $\pm10^{U(-1,1)}$. Instance seeds
  are given in `configs/`.
- Q$_b$ ("$b$-bit rounding" in the paper): $\hat w_e = s_e\,d\,m_e$, $m_e\in\{0,\dots,2^b-1\}$, step $d$ minimizing
  $\lVert w-\hat w\rVert_2$ on a grid.
- MAGKM$_b$ ("optimal levels"): $\hat w_e = s_e\,q(|w_e|)$ with $q$ the optimal 1D quantizer with levels
  $\{0,c_1,\dots,c_{2^b-1}\}$: same number of equal-angle groups as Q$_b$, unequal levels.
- PRUNE$_b$ ("pruning only"): original weights on the edges Q$_b$ keeps, 0 on the edges it drops.
- CLUSTER_4 / GRID_4: the signed weights quantized to four levels by optimal 1D $k$-means / a uniform grid.
- QAOA: phase Hamiltonian of each arm divided by its standard deviation; angles maximize the expected *original* cost.
- Quality: $r=(E_{\max}-\overline E)/(E_{\max}-E_{\min})$, $\Delta r = r_w - r_{\hat w}$;
  $P_{\mathrm{ret}} = P_{\mathrm{opt}}(\hat w)/P_{\mathrm{opt}}(w)$, at $p=3$ unless stated otherwise.
- Cost: VALUE construction ("magnitude grouping": one HWP group per magnitude, batches of at most $B$ terms); model M1
  uses 40 $T$ per rotation ($\delta=10^{-4}$) and 4 $T$ per Toffoli. Equal-budget comparisons count the cumulative
  phase-separator $T$-count of $p$ layers, optionally plus the mixer ($n$ rotations of 40 $T$ per layer).
- Coarse-synthesis baseline: every $R_z$ angle of the optimized exact-weight circuit gets an independent error uniform
  in $[-2\delta, 2\delta]$ (diagonal error model, 10 draws per $\delta$).

## License

MIT, see `LICENSE`.
