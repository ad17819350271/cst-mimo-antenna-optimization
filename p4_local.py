# -*- coding: utf-8 -*-
"""P4: local constrained DE around the two-resonance family (low 2.45 / high 3.5-3.6)."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts")

import p2_optimize as p2  # noqa: E402
import dualband_mimo_model as dm  # noqa: E402
import optimizers as opt  # noqa: E402

CORE = p2.CORE
PBOUNDS = {
    "patch_W": (34.8, 36.8),
    "patch_L": (25.6, 27.4),
    "feed_w": (3.1, 3.9),
    "inset_1": (8.0, 10.8),
    "uslot_w": (10.2, 12.2),
    "uslot_l": (7.4, 9.4),
    "uslot_t": (0.55, 0.95),
    "elem_gap": (13.0, 19.0),
    "dgs_slot_l": (18.0, 26.0),
    "dgs_slot_w": (0.8, 1.6),
}
LB = np.asarray([PBOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([PBOUNDS[k][1] for k in CORE], dtype=float)
OUT = os.path.join(HERE, "p4_summary.json")


def vec(**ov):
    d = dict(dm.NOMINAL)
    d.update({"patch_W": 35.78, "patch_L": 27.2, "inset_1": 9.5, "feed_w": 3.528,
              "uslot_w": 11.0, "uslot_l": 8.0, "uslot_t": 0.6, "elem_gap": 14.0,
              "dgs_slot_l": 22.0, "dgs_slot_w": 1.2})
    d.update(ov)
    return np.clip(np.asarray([d[k] for k in CORE], dtype=float), LB, UB)


SEEDS = [
    vec(patch_L=27.2, inset_1=9.5),                                  # D3
    vec(patch_L=26.2, inset_1=9.4),                                  # S3-shifted
    vec(patch_W=35.78, patch_L=26.0, inset_1=8.9, feed_w=3.5, uslot_w=11.2, uslot_l=8.2, uslot_t=0.7),
    vec(patch_W=35.78, patch_L=26.4, inset_1=9.2, feed_w=3.3, uslot_w=11.0, uslot_l=8.0, uslot_t=0.65),
    vec(patch_W=35.78, patch_L=26.2, inset_1=9.6, feed_w=3.6, uslot_w=11.6, uslot_l=8.6, uslot_t=0.75),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=18)
    ap.add_argument("--popsize", type=int, default=6)
    ap.add_argument("--seed", type=int, default=23)
    args = ap.parse_args()
    cache, loaded = p2.load_ledger()
    ant = dm.CstDualBandMimo(p2.PROJECT)
    ant.open(new_de=True)
    ant.open_existing()
    ev = p2.Evaluator(ant)
    ev.cache.update(cache)
    ev.sim_count = loaded
    print("P4 resume: %d cached (%d sims); budget=%d popsize=%d" % (len(cache), loaded, args.budget, args.popsize), flush=True)

    def func(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.asarray([ev.evaluate(r)["objectives"][0] for r in X]).reshape(-1, 1)

    def constraint(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.asarray([ev.evaluate(r)["g"] for r in X])

    try:
        res = opt.de(func, LB, UB, n_eval=args.budget, popsize=args.popsize, seed=args.seed,
                     strategy="current-to-best/1/bin", F_scale=0.55, CR=0.9, dither=True,
                     stall_restart=0, init_X=np.asarray(SEEDS, dtype=float), constraint=constraint)
        sim = [r for r in ev.cache.values() if r.get("simulated")]
        best_cv = min(sim, key=lambda r: (r["cv"], r["objectives"][0]))
        best_match = min(sim, key=lambda r: r["objectives"][0])
        print("P4 DONE evals=%d sims_total=%d best_cv=%.3f best_match=%.2f" % (
            res.n_evals, ev.sim_count, best_cv["cv"], best_match["objectives"][0]), flush=True)
        print("P4 best x=", [float(v) for v in res.x], flush=True)
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump({"updated": p2.now(), "algorithm": res.algorithm, "n_evals": res.n_evals,
                       "simulated_total": ev.sim_count, "meta": res.meta,
                       "de_best_x": [float(v) for v in res.x],
                       "best_by_cv": {"params": best_cv["params"], "objectives": best_cv["objectives"],
                                      "g": best_cv["g"], "cv": best_cv["cv"], "metrics": best_cv["metrics"]},
                       "best_match": {"params": best_match["params"], "objectives": best_match["objectives"],
                                      "cv": best_match["cv"], "metrics": best_match["metrics"]},
                       "history": res.history}, fh, ensure_ascii=False, indent=1)
    finally:
        try:
            ant.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
