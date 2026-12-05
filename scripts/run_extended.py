"""Extended experiments on top of tradeoff.json (parameters in configs/extended.json). Resumable.

  coarse    coarse-synthesis baseline: the EXACT circuits of tradeoff.json at their p = 3 optimum, with an independent
            error uniform in [-2 delta, 2 delta] on every R_z angle (diagonal model)       -> coarse_synthesis.jsonl
  deep      EXACT / Q2 / Q3 on the SK instances of tradeoff.json, continued from p = 3 to p = 6 -> deep_n<n>.jsonl
  families  Student-t5 and log-uniform weights on complete graphs, p <= 3                  -> families.jsonl
  n20       8 new SK instances with n = 20, p <= 3                                         -> sk_n20.jsonl

Every finished unit (instance, arm, depth) is appended as one JSON line; a restart skips finished units and continues a
depth chain from its last stored angles. Create the file STOP in this directory to stop after the running units.
The optimizer protocol is that of run_tradeoff.py. results/ already holds the outputs, so a run into results/ finds
nothing to do; use --out to recompute into another directory.
Usage (from release/): OMP_NUM_THREADS=1 python scripts/run_extended.py {coarse,deep,families,n20,all}
                           [--workers 2] [--n 18] [--idx 2-3] [--out DIR]
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy

from _common import ROOT, RESULTS, CONFIGS, load_config
from wqhwp.instances import sk_instance, spins, energy
from wqhwp.quantize import quantize, magnitudes, level_sizes
from wqhwp.qaoa import optimize, interp, mix
from wqhwp.resources import tcount, TROT

CONFIG = "extended.json"
CFG = load_config(CONFIG)
ARM_INDEX = CFG["arm_index"]
TRADEOFF = RESULTS / "tradeoff.json"
STOP = ROOT / "STOP"
OUT = RESULTS            # set by --out


# ----------------------------------------------------------------------------------------------------------- helpers
def family_instance(fam, seed, n):
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    rng = np.random.default_rng(seed)
    if fam == "sk":
        return sk_instance(seed, n)
    if fam == "t5":
        return edges, rng.standard_t(5, len(edges))
    if fam == "logu":
        return edges, rng.choice([-1.0, 1.0], len(edges)) * 10 ** rng.uniform(-1, 1, len(edges))
    raise ValueError(fam)


def problem(edges, w, n):
    """Spins, original cost f = -E_w, its range, optimal states, and f normalized to unit standard deviation."""
    Z = spins(n)
    f = -energy(Z, edges, w)
    fmin, fmax = f.min(), f.max()
    return Z, f, fmin, fmax, f >= fmax - 1e-9 * max(1.0, abs(fmax)), (f - f.mean()) / f.std()


def t_value(arm, w, q):
    """M1 T-count of one phase-separator layer: magnitude grouping with B = 16, or one rotation per term (EXACT)."""
    if arm.startswith("Q"):
        b = int(arm[1:]); mag, _ = magnitudes(w, b)
        return int(tcount([int((mag == v).sum()) for v in range(1, 2 ** b)], 16)[0])
    if arm.startswith("MAGKM"):
        a = np.abs(q); return int(tcount(level_sizes(a[a > 0]), 16)[0])
    return TROT * len(w)


def done_keys(path):
    keys = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); keys[tuple(r["key"])] = r
    return keys


def run_pool(fname, tasks, fn, workers):
    path = OUT / fname
    if not tasks:
        print(f"[{fname}] nothing to do"); return
    print(f"[{fname}] {len(tasks)} tasks", flush=True)
    t0 = time.time()
    with Pool(workers, maxtasksperchild=4) as pool:
        for lines in pool.imap(fn, tasks):
            with path.open("a") as fh:
                for r in lines:
                    fh.write(json.dumps(r) + "\n")
            print(f"[{fname} {time.time() - t0:8.1f}s] {lines[-1]['key'] if lines else ''}", flush=True)
            if STOP.exists():
                pool.terminate(); print("STOP file found, stopping"); sys.exit(0)


# ------------------------------------------------------------------------------------------------- deep: p = 4..6
def deep_task(t):
    """One depth p of one (instance, arm), started by INTERP from the stored depth-(p-1) angles."""
    n, idx, seed, arm, p, prev = t
    edges, w = sk_instance(seed, n)
    Z, f, fmin, fmax, opt, fnorm = problem(edges, w, n)
    q = quantize(arm, w)
    H = energy(Z, edges, q); H = H / H.std()
    rs = np.random.default_rng(seed * 100 + ARM_INDEX[arm] * 10 + p)
    x, prob = optimize(H, fnorm, n, p, rs, interp(np.array(prev), p - 1))
    return [{"key": [n, idx, arm, p], "seed": seed, "L": len(w), "T_layer": t_value(arm, w, q),
             "r": float((prob @ f - fmin) / (fmax - fmin)), "P_opt": float(prob[opt].sum()), "angles": x.tolist()}]


def deep(workers, sizes, idx_set=None, tag=""):
    """Depth rounds per size: all (instance, arm) at p = 4, then p = 5, ...; every round is a complete data set.
    idx_set / tag: only these instance indices, written to deep_n<n><tag>.jsonl (to split a size over machines)."""
    c = CFG["deep"]
    insts = json.loads(TRADEOFF.read_text())["instances"]
    for n in sizes:
        fname = f"deep_n{n}{tag}.jsonl"
        T = [i for i in insts if i["n"] == n and (idx_set is None or i["idx"] in idx_set)]
        for p in c["depths"]:
            done = done_keys(OUT / fname)
            tasks = []
            for inst in T:
                for arm in c["arms"]:
                    if (inst["n"], inst["idx"], arm, p) in done:
                        continue
                    prev = (inst["arms"][arm]["p"]["3"]["angles"] if p == 4
                            else done[(inst["n"], inst["idx"], arm, p - 1)]["angles"])
                    tasks.append((inst["n"], inst["idx"], inst["seed"], arm, p, prev))
            run_pool(fname, tasks, deep_task, workers)


# --------------------------------------------------------------------------------- families / n20: new instances
def chain_task(t):
    """One depth p of one (family, instance, arm); p = 1 from random starts, p > 1 by INTERP from depth p-1."""
    fam, n, idx, seed, arm, p, prev = t
    edges, w = family_instance(fam, seed, n)
    Z, f, fmin, fmax, opt, fnorm = problem(edges, w, n)
    q = quantize(arm, w)
    H = energy(Z, edges, q); H = H / H.std()
    rs = (np.random.default_rng([seed, ARM_INDEX[arm], p]) if fam != "sk"
          else np.random.default_rng(seed * 100 + ARM_INDEX[arm] * 10 + p))
    x, prob = optimize(H, fnorm, n, p, rs, interp(np.array(prev), p - 1) if prev is not None else None)
    return [{"key": [fam, n, idx, arm, p], "seed": seed, "L": len(w), "L_nz": int((q != 0).sum()),
             "eps": float(np.linalg.norm(w - q) / np.linalg.norm(w)), "T_layer": t_value(arm, w, q),
             "r": float((prob @ f - fmin) / (fmax - fmin)), "P_opt": float(prob[opt].sum()), "angles": x.tolist()}]


def chains(fname, insts, arms, depths, workers):
    for p in depths:
        done = done_keys(OUT / fname)
        tasks = [(fam, n, idx, seed, arm, p, None if p == 1 else done[(fam, n, idx, arm, p - 1)]["angles"])
                 for fam, n, idx, seed in insts for arm in arms if (fam, n, idx, arm, p) not in done]
        run_pool(fname, tasks, chain_task, workers)


def families(workers):
    c = CFG["families"]
    insts = [(fam, int(n), i, base + 1000 * int(n) + i)
             for n, k in c["sizes"].items() for fam, base in c["seed_base"].items() for i in range(k)]
    chains(c["output"], insts, c["arms"], c["depths"], workers)


def n20(workers):
    c = CFG["n20"]
    insts = [("sk", c["n"], i, c["seed_base"] + 1000 * c["n"] + i) for i in range(c["count"])]
    chains(c["output"], insts, c["arms"], c["depths"], workers)


# ---------------------------------------------------------------------------------- coarse-synthesis baseline
def coarse_task(t):
    n, idx, seed, angles = t
    c = CFG["coarse"]
    edges, w = sk_instance(seed, n)
    Z, f, fmin, fmax, opt, fnorm = problem(edges, w, n)
    H = energy(Z, edges, w); H = H / H.std()
    p = len(angles) // 2
    plus = np.full(2 ** n, 2 ** (-n / 2), dtype=complex)
    out = []
    for di, delta in enumerate(c["deltas"]):
        rs_list = []
        for draw in range(c["draws"]):
            rng = np.random.default_rng([seed, 3000 + di, draw])
            psi = plus
            for l in range(p):
                dphi = rng.uniform(-2 * delta, 2 * delta, len(w))        # error of each R_z angle
                psi = mix(psi * np.exp(-1j * (angles[l] * H + energy(Z, edges, dphi / 2))), angles[p + l], n)
            prob = np.abs(psi) ** 2
            rs_list.append(float((prob @ f - fmin) / (fmax - fmin)))
        out.append({"key": [n, idx, delta], "seed": seed, "L": len(w), "r": rs_list})
    return out


def coarse(workers):
    c = CFG["coarse"]
    done = done_keys(OUT / c["output"])
    T = json.loads(TRADEOFF.read_text())["instances"]
    tasks = [(i["n"], i["idx"], i["seed"], i["arms"]["EXACT"]["p"]["3"]["angles"]) for i in T
             if any((i["n"], i["idx"], d) not in done for d in c["deltas"])]
    run_pool(c["output"], tasks, coarse_task, workers)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=CFG["order"] + ["all"])
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--n", type=int, default=None, help="deep only: one size instead of all")
    ap.add_argument("--idx", default=None, help="deep only: instance indices, e.g. 4-7 or 0,1; output deep_n<n>_part<idx>.jsonl")
    ap.add_argument("--out", default=str(RESULTS), help="output directory (default: results/)")
    a = ap.parse_args()
    OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
    meta = {"script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "config_sha256": hashlib.sha256((CONFIGS / CONFIG).read_bytes()).hexdigest(),
            "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__},
            "platform": f"{platform.platform()} {platform.machine()}", "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "argv": sys.argv[1:]}
    (OUT / f"extended_meta_{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(meta, indent=1))
    idx_set, tag = None, ""
    if a.idx:
        lo, _, hi = a.idx.partition("-")
        idx_set = set(range(int(lo), int(hi) + 1)) if hi else {int(x) for x in a.idx.split(",")}
        tag = "_part" + a.idx.replace(",", "_")
    sizes = [a.n] if a.n else CFG["deep"]["sizes"]
    run = {"coarse": lambda: coarse(a.workers), "deep": lambda: deep(a.workers, sizes, idx_set, tag),
           "families": lambda: families(a.workers), "n20": lambda: n20(a.workers)}
    for e in (CFG["order"] if a.exp == "all" else [a.exp]):
        if STOP.exists():
            print("STOP file present; remove it to run"); return
        run[e]()


if __name__ == "__main__":
    main()
