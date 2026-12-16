# -*- coding: utf-8 -*-
"""P3: feasibility-first constrained DE on the narrowed physical region.

Objective (minimise): worst in-band reflection over both bands and both ports (dB).
Constraints (CDP g<=0): g1,g2,g3,g4 as in p2_optimize (Spp, S21, efficiency).
Seeds: best points from the p2 probe/NSGA sessions (cache hits from p2_ledger).
"""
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
# Narrowed physical region around the promising two-resonance family
NBOUNDS = {
    "patch_W": (33.0, 39.0),
    "patch_L": (25.5, 28.5),
    "feed_w": (2.6, 4.2),
    "inset_1": (4.0, 12.5),
    "uslot_w": (9.0, 14.0),
    "uslot_l": (6.0, 11.0),
    "uslot_t": (0.5, 1.6),
    "elem_gap": (12.0, 20.0),
    "dgs_slot_l": (16.0, 30.0),
    "dgs_slot_w": (0.6, 2.0),
}
LB = np.asarray([NBOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([NBOUNDS[k][1] for k in CORE], dtype=float)

STATUS = os.path.join(HERE, "p3_status.json")
OUT = os.path.join(HERE, "p3_summary.json")


def seed_vecs():
    nom = dict(dm.NOMINAL)
    base = {"patch_W": 35.78, "patch_L": 28.09, "inset_1": 8.317, "feed_w": 3.528}

    def vec(b, **ov):
        d = dict(nom); d.update(b); d.update(ov)
        v = np.asarray([d[k] for k in CORE], dtype=float)
        return np.clip(v, LB, UB)

    seeds = []
    seeds.append(vec(base, patch_L=27.2, uslot_w=10.0, uslot_l=6.0, uslot_t=0.6))   # S1
    seeds.append(vec(base, uslot_w=10.0, uslot_l=6.0, uslot_t=0.6))                 # Q2
    seeds.append(vec(base, uslot_w=11.0, uslot_l=8.0, uslot_t=0.6))                 # S2
    seeds.append(vec(base, patch_L=27.2, uslot_w=11.0, uslot_l=8.0, uslot_t=0.6))   # S3
    seeds.append(vec(base, patch_L=27.2, uslot_w=11.0, uslot_l=8.0, uslot_t=0.8))   # S4
    # some crossing variations
    seeds.append(vec(base, patch_L=26.2, uslot_w=12.0, uslot_l=9.0, uslot_t=0.8, inset_1=6.5))
    seeds.append(vec(base, patch_L=26.0, uslot_w=11.0, uslot_l=8.0, uslot_t=0.6, inset_1=5.5))
    return seeds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=44)
    ap.add_argument("--popsize", type=int, default=11)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    cache, loaded_sim = p2.load_ledger()
    ant = dm.CstDualBandMimo(p2.PROJECT)
    ant.open(new_de=True)
    ant.open_existing()
    ev = p2.Evaluator(ant)
    # use narrowed mapping for params
    def make_params(x):
        p = dict(dm.NOMINAL)
        for n, v in zip(CORE, x):
            p[n] = float(round(float(v), 3))
        p["inset_2"] = p["inset_1"]
        return p
    ev.cache.update(cache)
    ev.sim_count = loaded_sim
    print("resume: %d cached (%d sims); budget=%d popsize=%d" % (len(cache), loaded_sim, args.budget, args.popsize), flush=True)

    seeds = seed_vecs()
    # map cache keys from original bounds (3-decimals same keys)
    def func(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        out = []
        for row in X:
            r = ev.evaluate(row)
            out.append(r["objectives"][0])
        return np.asarray(out, dtype=float).reshape(-1, 1)

    def constraint(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        G = []
        for row in X:
            r = ev.evaluate(row)
            G.append(r["g"])
        return np.asarray(G, dtype=float)

    t0 = time.time()
    try:
        res = opt.de(
            func, LB, UB, n_eval=args.budget, popsize=args.popsize, seed=args.seed,
            strategy="current-to-best/1/bin", F_scale=0.6, CR=0.9, dither=True,
            stall_restart=0, init_X=np.asarray(seeds, dtype=float),
            constraint=constraint,
        )
        sim = [r for r in ev.cache.values() if r.get("simulated")]
        best_cv = min(sim, key=lambda r: (r["cv"], r["objectives"][0]))
        best_match = min(sim, key=lambda r: r["objectives"][0])
        print("DE DONE evals=%d sims_total=%d best_cv=%.3f best_match=%.2f" % (
            res.n_evals, ev.sim_count, best_cv["cv"], best_match["objectives"][0]), flush=True)
        print("DE best x=", [float(v) for v in res.x], flush=True)
        print("DE best obj=%.3f feas=%s" % (float(res.f), res.meta.get("feasible")), flush=True)
        with open(OUT, "w", encoding="utf-8") as fh:
            json.dump({
                "updated": p2.now(), "algorithm": res.algorithm, "n_evals": res.n_evals,
                "simulated_total": ev.sim_count, "meta": res.meta,
                "de_best_x": [float(v) for v in res.x],
                "best_by_cv": {"params": best_cv["params"], "objectives": best_cv["objectives"],
                               "g": best_cv["g"], "cv": best_cv["cv"], "metrics": best_cv["metrics"]},
                "best_match": {"params": best_match["params"], "objectives": best_match["objectives"],
                               "cv": best_match["cv"], "metrics": best_match["metrics"]},
                "history": res.history,
            }, fh, ensure_ascii=False, indent=1)
    finally:
        try:
            ant.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
