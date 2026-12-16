# -*- coding: utf-8 -*-
"""P5 / Option A: continue constrained optimization with B2 retuned to 3.70-3.95 GHz.

B1 stays 2.40-2.50 GHz. Uses a FRESH ledger (p5_ledger.jsonl) because the
cached objectives from the old B2 3.40-3.60 definition are not comparable.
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
# Region spanning both good families found under the new band definition
PBOUNDS = {
    "patch_W": (34.5, 40.5),
    "patch_L": (25.5, 29.0),
    "feed_w": (2.8, 4.2),
    "inset_1": (7.5, 11.0),
    "uslot_w": (9.5, 14.0),
    "uslot_l": (7.0, 16.0),
    "uslot_t": (0.55, 2.0),
    "elem_gap": (12.0, 22.0),
    "dgs_slot_l": (11.0, 24.0),
    "dgs_slot_w": (0.8, 1.8),
}
LB = np.asarray([PBOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([PBOUNDS[k][1] for k in CORE], dtype=float)

LEDGER = os.path.join(HERE, "p5_ledger.jsonl")
STATUS = os.path.join(HERE, "p5_status.json")
SUMMARY = os.path.join(HERE, "p5_summary.json")
PROJECT = os.path.join(HERE, "p5_opt.cst")


def now():
    return p2.now()


def vec(**ov):
    d = dict(dm.NOMINAL)
    d.update({"patch_W": 38.835, "patch_L": 27.95, "feed_w": 3.917, "inset_1": 9.625,
              "uslot_w": 11.13, "uslot_l": 15.756, "uslot_t": 1.818,
              "elem_gap": 20.577, "dgs_slot_l": 13.075, "dgs_slot_w": 1.681})
    d.update(ov)
    return np.clip(np.asarray([d[k] for k in CORE], dtype=float), LB, UB)


SEEDS = [
    vec(),                                                           # old balanced
    vec(patch_W=36.173, patch_L=26.253, feed_w=3.204, inset_1=9.642,
        uslot_w=10.573, uslot_l=8.208, uslot_t=0.6, elem_gap=13.515,
        dgs_slot_l=21.627, dgs_slot_w=0.931),                        # old lowband
    vec(patch_W=38.835, patch_L=27.3, feed_w=3.917, inset_1=9.625,
        uslot_w=11.13, uslot_l=15.756, uslot_t=1.818, elem_gap=20.577,
        dgs_slot_l=13.075, dgs_slot_w=1.681),                        # shorter L
    vec(patch_W=38.835, patch_L=27.95, feed_w=3.917, inset_1=10.4,
        uslot_w=11.13, uslot_l=15.756, uslot_t=1.818, elem_gap=20.577,
        dgs_slot_l=13.075, dgs_slot_w=1.681),                        # deeper inset
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--seed", type=int, default=31)
    args = ap.parse_args()

    # Point the shared Evaluator at the Option A ledger / project
    p2.LEDGER = LEDGER
    p2.PROJECT = PROJECT

    ant = dm.CstDualBandMimo(PROJECT)
    ant.open(new_de=True)
    if os.path.exists(PROJECT):
        ant.open_existing()
        print("opened existing %s with B1=%.2f-%.2f B2=%.2f-%.2f F_MON2=%.2f" % (
            PROJECT, dm.B1_LOW, dm.B1_HIGH, dm.B2_LOW, dm.B2_HIGH, dm.F_MON2), flush=True)
    else:
        ant.build(dict(dm.NOMINAL), force=True)  # rebuild with new 3.85 GHz monitor
        print("built %s with B1=%.2f-%.2f B2=%.2f-%.2f F_MON2=%.2f" % (
            PROJECT, dm.B1_LOW, dm.B1_HIGH, dm.B2_LOW, dm.B2_HIGH, dm.F_MON2), flush=True)

    ev = p2.Evaluator(ant)
    cache, loaded = p2.load_ledger()
    ev.cache.update(cache)
    ev.sim_count = loaded
    print("P5 resume: %d cached (%d sims); budget=%d popsize=%d" % (
        len(cache), loaded, args.budget, args.popsize), flush=True)

    # Penalise parameter points that already hung the solver: never re-simulate them.
    err_keys = set()
    if os.path.isfile(LEDGER):
        with open(LEDGER, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                if r.get("status") == "error":
                    k = tuple(float(v) for v in r.get("key", r.get("x", [])))
                    if len(k) == len(CORE):
                        err_keys.add(k)
    for k in err_keys:
        if k not in ev.cache:
            ev.cache[k] = {"key": k, "x": list(k), "params": p2.make_params(list(k)),
                           "timestamp": now(), "simulated": False, "status": "error_cached",
                           "objectives": [30.0, 0.0, 0.0],
                           "g": [1, 1, 1, 1, 500.0], "cv": 504.0,
                           "geom_ok": True, "metrics": {}, "elapsed_s": 0.0}
    print("P5 penalty-cached %d hung points" % len(err_keys), flush=True)

    # Warm-start the DE population from the best valid points already in the ledger.
    good = sorted([r for r in cache.values() if r.get("simulated")],
                  key=lambda r: (r["cv"], r["objectives"][0]))
    warm = [np.asarray(r["x"], dtype=float) for r in good[: max(0, args.popsize - len(SEEDS))]]
    init_X = np.asarray(SEEDS + warm, dtype=float)

    def func(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.asarray([ev.evaluate(r)["objectives"][0] for r in X]).reshape(-1, 1)

    def constraint(X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        return np.asarray([ev.evaluate(r)["g"] for r in X])

    try:
        res = opt.de(func, LB, UB, n_eval=args.budget, popsize=args.popsize, seed=args.seed,
                     strategy="current-to-best/1/bin", F_scale=0.55, CR=0.9, dither=True,
                     stall_restart=0, init_X=init_X, constraint=constraint)
        sim = [r for r in ev.cache.values() if r.get("simulated")]
        best_cv = min(sim, key=lambda r: (r["cv"], r["objectives"][0]))
        best_match = min(sim, key=lambda r: r["objectives"][0])
        print("P5 DONE evals=%d sims_total=%d best_cv=%.3f best_match=%.2f" % (
            res.n_evals, ev.sim_count, best_cv["cv"], best_match["objectives"][0]), flush=True)
        print("P5 best x=", [float(v) for v in res.x], flush=True)
        with open(SUMMARY, "w", encoding="utf-8") as fh:
            json.dump({"updated": now(), "band": {"B1": [dm.B1_LOW, dm.B1_HIGH],
                                                   "B2": [dm.B2_LOW, dm.B2_HIGH]},
                       "algorithm": res.algorithm, "n_evals": res.n_evals,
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
