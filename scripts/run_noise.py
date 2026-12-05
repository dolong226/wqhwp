"""Optimizer noise floor: re-optimize EXACT with independent random starts (same instances as tradeoff.json).

The paired difference r(EXACT, tradeoff.json) - r(EXACT, replica) shows how large Delta r can be from the optimizer
alone, i.e. which part of the Delta r of a rounded arm lies within optimizer variation.
Usage (from release/): OMP_NUM_THREADS=1 python scripts/run_noise.py [--workers 3]
"""
import argparse
import os
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np

from _common import load_config, write_result
from wqhwp.instances import INSTANCES, spins, energy
from wqhwp.qaoa import optimize, interp

CONFIG = "noise_exact.json"
cfg = lru_cache(None)(load_config)


def run_task(task):
    n, idx = task
    c = cfg(CONFIG)
    seed = c["seed_base"] + 1000 * n + idx
    edges, w = INSTANCES[c["family_key"]](seed, n)
    Z = spins(n)
    f = -energy(Z, edges, w)
    fmin, fmax = f.min(), f.max()
    opt = f >= fmax - 1e-9 * max(1.0, abs(fmax))
    fnorm = (f - f.mean()) / f.std()
    H = energy(Z, edges, w); H = H / H.std()
    out = {"n": n, "idx": idx, "seed": seed, "replicas": {}}
    for rep in c["replicas"]:
        prev, rec = None, {}
        for p in c["depths"]:
            rs = np.random.default_rng([seed, 1000 + rep, p])
            x, prob = optimize(H, fnorm, n, p, rs, interp(prev, p - 1) if prev is not None else None)
            prev = x
            rec[str(p)] = {"r": float((prob @ f - fmin) / (fmax - fmin)), "P_opt": float(prob[opt].sum()),
                           "angles": x.tolist()}
        out["replicas"][str(rep)] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    c = cfg(CONFIG)
    tasks = sorted([(int(n), i) for n, k in c["sizes"].items() for i in range(k)], key=lambda t: -t[0])
    t0, res = time.time(), []
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(run_task, tasks):
            res.append(r)
            print(f"[{time.time() - t0:7.1f}s] n={r['n']} idx={r['idx']}", flush=True)
    res.sort(key=lambda r: (r["n"], r["idx"]))
    write_result(c["output"], __file__, CONFIG,
                 {"runtime_s": time.time() - t0, "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
                  "workers": a.workers, "instances": res})


if __name__ == "__main__":
    main()
