# -*- coding: utf-8 -*-
"""P6 / Option B: constrained DE on Rogers RO4350B substrate.

B1=2.40-2.50, B2=3.70-3.95 GHz. Lower eps_r (3.66 vs 4.4) shifts resonances
up (~sqrt(4.4/3.66)=1.10), so geometry bounds are enlarged vs the FR-4 run.
Independent ledger p6_ledger.jsonl.
"""
from __future__ import annotations

import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts")

import p2_optimize as p2  # noqa: E402
import dualband_mimo_ro4350 as dm  # noqa: E402
import optimizers as opt  # noqa: E402

CORE = p2.CORE
# Enlarged bounds for eps_r=3.66: patch ~1.08x, uslot ~1.1x of FR-4 optimum
PBOUNDS = {
    "patch_W": (38.0, 47.0),
    "patch_L": (27.0, 33.0),
    "feed_w": (3.2, 4.8),
    "inset_1": (9.0, 14.0),
    "uslot_w": (11.0, 18.0),
    "uslot_l": (15.0, 24.0),
    "uslot_t": (1.5, 2.6),
    "elem_gap": (18.0, 26.0),
    "dgs_slot_l": (12.0, 24.0),
    "dgs_slot_w": (1.3, 2.4),
}
LB = np.asarray([PBOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([PBOUNDS[k][1] for k in CORE], dtype=float)

LEDGER = os.path.join(HERE, "p6_ledger.jsonl")
SUMMARY = os.path.join(HERE, "p6_summary.json")
PROJECT = os.path.join(HERE, "p6_ro4350.cst")

P5 = {"patch_W": 38.696, "patch_L": 27.786, "feed_w": 3.935, "inset_1": 9.357,
      "uslot_w": 11.496, "uslot_l": 15.747, "uslot_t": 1.804,
      "elem_gap": 21.038, "dgs_slot_l": 14.111, "dgs_slot_w": 1.63}


def vec(**ov):
    d = dict(P5); d.update(ov)
    return np.clip(np.asarray([d[k] for k in CORE], dtype=float), LB, UB)


SEEDS = [
    vec(),                                                                     # baseline P5 geometry
    vec(patch_W=41.8, patch_L=29.9, uslot_l=18.5, uslot_w=13.5),             # scaled +1.08x, longer slot
    vec(patch_W=42.5, patch_L=30.5, uslot_l=20.5, uslot_w=14.5, uslot_t=2.2),# stronger slot
    vec(patch_W=40.5, patch_L=29.0, uslot_l=19.5, uslot_w=12.5, inset_1=10.5),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--seed", type=int, default=51)
    args = ap.parse_args()

    p2.LEDGER = LEDGER
    p2.PROJECT = PROJECT

    ant = dm.CstDualBandMimo(PROJECT)
    ant.open(new_de=True)
    ant.open_existing()
    print("opened %s  B1=%.2f-%.2f B2=%.2f-%.2f  eps_r=%.2f tand=%.4f" % (
        PROJECT, dm.B1_LOW, dm.B1_HIGH, dm.B2_LOW, dm.B2_HIGH, dm.ER, dm.TAN_D), flush=True)

    ev = p2.Evaluator(ant)
    cache, loaded = p2.load_ledger()
    ev.cache.update(cache)
    ev.sim_count = loaded
    print("P6 resume: %d cached (%d sims); budget=%d popsize=%d" % (
        len(cache), loaded, args.budget, args.popsize), flush=True)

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
        best_eff = max(sim, key=lambda r: (r["metrics"].get("rad_eff_min_center") or 0))
        print("P6 DONE evals=%d sims_total=%d best_cv=%.3f best_match=%.2f eff_max=%.3f" % (
            res.n_evals, ev.sim_count, best_cv["cv"], best_match["objectives"][0],
            best_eff["metrics"].get("rad_eff_min_center") or 0), flush=True)
        print("P6 best x=",[float(v) for v in res.x], flush=True)
        with open(SUMMARY, "w", encoding="utf-8") as fh:
            json.dump({"updated": p2.now(), "band": {"B1": [dm.B1_LOW, dm.B1_HIGH],
                                                      "B2": [dm.B2_LOW, dm.B2_HIGH]},
                       "substrate": {"eps_r": dm.ER, "tan_d": dm.TAN_D},
                       "algorithm": res.algorithm, "n_evals": res.n_evals,
                       "simulated_total": ev.sim_count, "meta": res.meta,
                       "de_best_x": [float(v) for v in res.x],
                       "best_by_cv": {"params": best_cv["params"], "objectives": best_cv["objectives"],
                                      "g": best_cv["g"], "cv": best_cv["cv"], "metrics": best_cv["metrics"]},
                       "best_match": {"params": best_match["params"], "objectives": best_match["objectives"],
                                      "cv": best_match["cv"], "metrics": best_match["metrics"]},
                       "best_eff": {"params": best_eff["params"], "objectives": best_eff["objectives"],
                                    "cv": best_eff["cv"], "metrics": best_eff["metrics"]},
                       "history": res.history}, fh, ensure_ascii=False, indent=1)
    finally:
        try: ant.close()
        except Exception: pass

if __name__ == "__main__":
    main()
