# -*- coding: utf-8 -*-
"""P7 / Topology V2 (O-ACSP-MIMO): constrained DE on 16-variable stacked patch MIMO.

Orthogonal-polarization H-slot aperture-coupled dual-layer stacked patch MIMO
on Rogers RO4350B (B1=2.40-2.50 GHz, B2=3.70-3.95 GHz).
Independent ledger p7_ledger.jsonl and CST project p7_acsp.cst.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SKILL_OPT = r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts"
if SKILL_OPT not in sys.path:
    sys.path.insert(0, SKILL_OPT)

import p2_optimize as p2  # noqa: E402
import dualband_mimo_acsp as dm  # noqa: E402
import optimizers as opt  # noqa: E402

# 16 design variables directly from dm.BOUNDS (no hardcoded parameter order)
PBOUNDS = dm.BOUNDS
CORE = list(PBOUNDS.keys())
LB = np.asarray([PBOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([PBOUNDS[k][1] for k in CORE], dtype=float)

LEDGER = os.path.join(HERE, "p7_ledger.jsonl")
SUMMARY = os.path.join(HERE, "p7_summary.json")
PROJECT = os.path.join(HERE, "p7_acsp.cst")


def make_params(x):
    """Map 16-dim decision vector to V2 parameter dict (rounded to 3 decimals)."""
    p = dict(dm.NOMINAL)
    for n, v in zip(CORE, x):
        p[n] = float(round(float(v), 3))
    return p


def vec(**ov):
    """Build a clipped 16-dim seed vector starting from dm.NOMINAL."""
    d = dict(dm.NOMINAL)
    d.update(ov)
    return np.clip(np.asarray([d[k] for k in CORE], dtype=float), LB, UB)


# Physics-guided seeds. Probe findings (p7_probe*.log):
#   B1 resonance sits at 2.20 GHz (too low) -> shorten p1_L (41.5 -> ~38) to move up to 2.45.
#   High band dip tracks p2_L (18->4.43GHz, 24->3.64, 30->3.16, 36->3.0) but is shallow
#   (~-1dB) -> p2_L~24-26 for B2 center, longer slot_l / tuned stubs to deepen coupling.
SEEDS = [
    # Round-3/4 probes: thin h_air2 deepens upper-patch coupling dramatically
    # (B2 dip -5.19 dB @3.749 GHz with h_air2=2.0), but B1 gets shallow ->
    # retune p1_L to recover B1 while keeping h_air2 thin.
    vec(p1_W=36.0, p1_L=36.0, p2_W=26.0, p2_L=22.0, h_air1=1.5, h_air2=2.0,
        slot_l=20.0, slot_arm_l=9.0, stub_1=9.0, feed_w=3.45, cwin_w=16.0,
        cwin_l=7.0, slot_w=1.6, stub_2=9.0, elem_gap=16.0, elem2_y_off=0.0),
    vec(p1_W=36.0, p1_L=39.0, p2_W=26.0, p2_L=21.0, h_air1=2.0, h_air2=2.0,
        slot_l=20.0, slot_arm_l=9.0, stub_1=9.0, feed_w=3.45, cwin_w=16.0,
        cwin_l=7.0, slot_w=1.6, stub_2=9.0, elem_gap=16.0, elem2_y_off=0.0),
    vec(p1_W=35.0, p1_L=38.0, p2_W=25.0, p2_L=23.0, h_air1=2.2, h_air2=2.4,
        slot_l=19.0, slot_arm_l=8.5, stub_1=10.0, feed_w=3.5, cwin_w=15.5,
        cwin_l=6.5, slot_w=1.7, stub_2=10.0, elem_gap=15.5, elem2_y_off=0.0),
    vec(p1_L=38.0, p2_L=24.0, slot_l=18.0, slot_arm_l=8.5,
        stub_1=11.0, stub_2=11.0),                              # probe-corrected: shorter p1_L, p2_L at B2, stronger slot
    vec(p1_L=39.0, p2_L=26.0, h_air1=2.2, h_air2=5.0,
        slot_l=17.0, cwin_w=15.0),                              # wider air gaps + mid p2_L
    vec(),                                                      # nominal baseline (diversity)
    vec(p1_L=37.0, p2_L=22.0, slot_l=20.0, slot_arm_l=9.0,
        stub_1=9.0, stub_2=9.0, cwin_w=16.0, cwin_l=7.0),      # aggressive coupling + shorter patches
]


def _pick_summary(rec, include_g=False):
    if rec is None:
        return None
    out = {
        "params": rec["params"],
        "objectives": rec["objectives"],
        "cv": rec["cv"],
        "metrics": rec["metrics"],
    }
    if include_g:
        out["g"] = rec["g"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--seed", type=int, default=61)
    args = ap.parse_args()

    # Bind shared p2 Evaluator / ledger helpers to Topology V2 (16 vars, V2 geometry check)
    p2.dm = dm
    p2.CORE = CORE
    p2.LB = LB
    p2.UB = UB
    p2.D = len(CORE)
    p2.make_params = make_params
    p2.LEDGER = LEDGER
    p2.PROJECT = PROJECT

    ant = dm.CstDualBandMimo(PROJECT)
    ant.open(new_de=True)
    if os.path.exists(PROJECT):
        ant.open_existing()
    else:
        ant.build(dict(dm.NOMINAL), force=True)
    print(
        "opened %s  B1=%.2f-%.2f B2=%.2f-%.2f  eps_r=%.2f tand=%.4f  D=%d"
        % (PROJECT, dm.B1_LOW, dm.B1_HIGH, dm.B2_LOW, dm.B2_HIGH, dm.ER, dm.TAN_D, len(CORE)),
        flush=True,
    )

    ev = p2.Evaluator(ant)
    cache, loaded = p2.load_ledger()
    ev.cache.update(cache)
    ev.sim_count = loaded
    print(
        "P7 resume: %d cached (%d sims); budget=%d popsize=%d seed=%d"
        % (len(cache), loaded, args.budget, args.popsize, args.seed),
        flush=True,
    )

    # Penalise crashed/hung points: never re-simulate them (V2 farfield prep is crash-prone)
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
            ev.cache[k] = {
                "key": k, "x": list(k), "params": make_params(list(k)),
                "timestamp": p2.now(), "simulated": False, "status": "error_cached",
                "objectives": [30.0, 0.0, 0.0], "g": [1, 1, 1, 1, 500.0], "cv": 504.0,
                "geom_ok": True, "metrics": {}, "elapsed_s": 0.0,
            }
    print("P7 penalty-cached %d crashed points" % len(err_keys), flush=True)

    # Warm-start from best valid points in the ledger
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
        res = opt.de(
            func,
            LB,
            UB,
            n_eval=args.budget,
            popsize=args.popsize,
            seed=args.seed,
            strategy="current-to-best/1/bin",
            F_scale=0.55,
            CR=0.9,
            dither=True,
            stall_restart=0,
            init_X=init_X,
            constraint=constraint,
        )
        sim = [r for r in ev.cache.values() if r.get("simulated")]
        best_cv = min(sim, key=lambda r: (r["cv"], r["objectives"][0])) if sim else None
        best_match = min(sim, key=lambda r: r["objectives"][0]) if sim else None
        best_eff = (
            max(sim, key=lambda r: (r["metrics"].get("rad_eff_min_center") or 0))
            if sim
            else None
        )
        print(
            "P7 DONE evals=%d sims_total=%d best_cv=%s best_match=%s eff_max=%s"
            % (
                res.n_evals,
                ev.sim_count,
                f"{best_cv['cv']:.3f}" if best_cv else "None",
                f"{best_match['objectives'][0]:.2f}" if best_match else "None",
                f"{(best_eff['metrics'].get('rad_eff_min_center') or 0):.3f}" if best_eff else "None",
            ),
            flush=True,
        )
        print("P7 best x=", [float(v) for v in res.x] if res.x is not None else None, flush=True)
        with open(SUMMARY, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "updated": p2.now(),
                    "band": {
                        "B1": [dm.B1_LOW, dm.B1_HIGH],
                        "B2": [dm.B2_LOW, dm.B2_HIGH],
                    },
                    "substrate": {"eps_r": dm.ER, "tan_d": dm.TAN_D},
                    "params_order": CORE,
                    "algorithm": res.algorithm,
                    "n_evals": res.n_evals,
                    "simulated_total": ev.sim_count,
                    "meta": res.meta,
                    "de_best_x": [float(v) for v in res.x] if res.x is not None else None,
                    "best_by_cv": _pick_summary(best_cv, include_g=True),
                    "best_match": _pick_summary(best_match, include_g=False),
                    "best_eff": _pick_summary(best_eff, include_g=False),
                    "history": res.history,
                },
                fh,
                ensure_ascii=False,
                indent=1,
            )
    finally:
        try:
            ant.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
