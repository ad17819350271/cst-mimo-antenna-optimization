# -*- coding: utf-8 -*-
"""P2: constrained NSGA-II driving the real CST dual-band MIMO model.

Design variables : 10 core parameters (CORE); inset_2 is mirrored to inset_1
                   so both orthogonal elements stay symmetric.
Objectives (min) : f1 worst in-band reflection (dB, max over both bands and ports)
                   f2 worst in-band mutual coupling |S21| (dB)
                   f3 -min radiation efficiency at the two farfield monitors
Constraints (CDP): g1 B1 Spp <= -10 dB
                   g2 B2 Spp <= -10 dB
                   g3 |S21| <= -15 dB
                   g4 rad efficiency >= 0.70
                   g5 geometry validity (pre-check; invalid points never simulated)

Every simulated point is appended to p2_ledger.jsonl. Re-running with the same
seed resumes from the ledger (cache key = rounded parameter tuple).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SKILL_OPT = r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts"
if SKILL_OPT not in sys.path:
    sys.path.insert(0, SKILL_OPT)

import dualband_mimo_model as dm  # noqa: E402
import optimizers as opt  # noqa: E402

CORE = list(dm.CORE_PARAMS)
LB = np.asarray([dm.BOUNDS[k][0] for k in CORE], dtype=float)
UB = np.asarray([dm.BOUNDS[k][1] for k in CORE], dtype=float)
D = len(CORE)

LEDGER = os.path.join(HERE, "p2_ledger.jsonl")
STATUS = os.path.join(HERE, "p2_status.json")
SUMMARY = os.path.join(HERE, "p2_summary.json")
PROJECT = os.path.join(HERE, "p2_opt.cst")


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def make_params(x):
    p = dict(dm.NOMINAL)
    for n, v in zip(CORE, x):
        p[n] = float(round(float(v), 3))
    p["inset_2"] = p["inset_1"]
    return p


def seed_vectors():
    """Physics-guided seeds from the p2_probe2/3 sessions, best first."""
    seeds = []
    nom = dict(dm.NOMINAL)

    def vec(base, **ov):
        d = dict(nom); d.update(base); d.update(ov)
        return np.asarray([d[k] for k in CORE], dtype=float)

    # probe base used in probe2/3: patch_W 35.78, patch_L 28.09, inset 8.317, feed_w 3.528
    base_good = {"patch_W": 35.78, "patch_L": 28.09, "inset_1": 8.317, "feed_w": 3.528}
    # S1: L 27.2 -> low-band resonance at 2.44 GHz (-9.4 dB) / high band 3.84 GHz
    seeds.append(vec(base_good, patch_L=27.2, uslot_w=10.0, uslot_l=6.0, uslot_t=0.6))
    # Q2 with slot min: low band -8.8 dB at 2.375 GHz
    seeds.append(vec(base_good, uslot_w=10.0, uslot_l=6.0, uslot_t=0.6))
    # S2: slot l8 w11 -> two resonances 2.3 / 3.58
    seeds.append(vec(base_good, uslot_w=11.0, uslot_l=8.0, uslot_t=0.6))
    # S3: L27.2 slot l8 w11
    seeds.append(vec(base_good, patch_L=27.2, uslot_w=11.0, uslot_l=8.0, uslot_t=0.6))
    # nominal
    seeds.append(vec({}))
    return [np.clip(s, LB, UB) for s in seeds]


class Evaluator:
    def __init__(self, ant):
        self.ant = ant
        self.cache = {}
        self.records = []
        self.sim_count = 0
        self.error_count = 0
        self.t_start = time.time()

    @staticmethod
    def key(x):
        return tuple(round(float(v), 3) for v in x)

    def evaluate(self, x):
        """Returns record dict with objectives (list len3), g (list len5), cv."""
        x = np.clip(np.asarray(x, dtype=float), LB, UB)
        k = self.key(x)
        if k in self.cache:
            return self.cache[k]
        p = make_params(x)
        geom_ok, viol, geom_viol = dm.check_geometry(p)
        rec = {"key": k, "x": [float(v) for v in k], "params": p,
               "timestamp": now(), "simulated": False}
        if not geom_ok:
            rec.update({
                "objectives": [30.0, 0.0, 0.0],
                "g": [1.0, 1.0, 1.0, 1.0, 1000.0 + float(geom_viol)],
                "cv": 1003.0 + float(geom_viol),
                "geom_ok": False, "geom_violations": viol,
                "metrics": {}, "elapsed_s": 0.0, "gpu_active": False,
            })
            self.cache[k] = rec
            self.records.append(rec)
            return rec

        t0 = time.time()
        try:
            out = self.ant.evaluate(p, timeout_s=300.0)
        except Exception as exc:  # transient solver issue -> penalise, do not cache
            self.error_count += 1
            err = {"key": k, "x": rec["x"], "params": p, "timestamp": now(),
                   "simulated": False, "status": "error", "error": str(exc)[:500],
                   "objectives": [30.0, 0.0, 0.0], "g": [1, 1, 1, 1, 500.0],
                   "cv": 504.0, "geom_ok": True, "metrics": {}, "elapsed_s": round(time.time() - t0, 2)}
            # Cache the failure in memory for this run: DE evaluates each trial
            # twice (func then constraint), and a hung solver point must not be
            # re-simulated immediately.
            self.cache[k] = err
            with open(LEDGER, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(err, ensure_ascii=False) + "\n")
            return err

        m = out["metrics"]
        worst_match = float(max(m["b1_s11_max_db"], m["b1_s22_max_db"],
                                m["b2_s11_max_db"], m["b2_s22_max_db"]))
        worst_iso = float(max(m["b1_s21_max_db"], m["b2_s21_max_db"]))
        rad_min = m.get("rad_eff_min_center")
        rad_eff = float(rad_min) if rad_min is not None else 0.0
        g1 = (max(m["b1_s11_max_db"], m["b1_s22_max_db"]) + 10.0) / 10.0
        g2 = (max(m["b2_s11_max_db"], m["b2_s22_max_db"]) + 10.0) / 10.0
        g3 = (worst_iso + 15.0) / 15.0
        g4 = (0.70 - rad_eff) / 0.70
        g = [float(g1), float(g2), float(g3), float(g4), 0.0]
        cv = float(sum(max(0.0, v) for v in g))
        rec.update({
            "objectives": [worst_match, worst_iso, -rad_eff],
            "g": g, "cv": cv, "geom_ok": True,
            "metrics": {
                "b1_s11_max_db": m["b1_s11_max_db"], "b1_s22_max_db": m["b1_s22_max_db"],
                "b2_s11_max_db": m["b2_s11_max_db"], "b2_s22_max_db": m["b2_s22_max_db"],
                "b1_s21_max_db": m["b1_s21_max_db"], "b2_s21_max_db": m["b2_s21_max_db"],
                "b1_bw10_p1_mhz": m.get("b1_bw10_p1_mhz"), "b2_bw10_p1_mhz": m.get("b2_bw10_p1_mhz"),
                "rad_eff_min_center": rad_eff,
                "tot_eff_min_center": m.get("tot_eff_min_center"),
                "b1_ecc_s_max": m.get("b1_ecc_s_max"), "b2_ecc_s_max": m.get("b2_ecc_s_max"),
            },
            "elapsed_s": round(time.time() - t0, 2),
            "gpu_active": bool(out.get("gpu_active")),
            "simulated": True,
            "geom_ok": True, "geom_violations": [],
        })
        self.sim_count += 1
        self.cache[k] = rec
        self.records.append(rec)
        with open(LEDGER, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print("[%s] eval#%d %s obj=[%.2f, %.2f, %.3f] cv=%.2f elapsed=%.1fs gpu=%s" % (
            now(), self.sim_count, k, worst_match, worst_iso, -rad_eff, cv,
            rec["elapsed_s"], rec["gpu_active"]), flush=True)
        return rec


def load_ledger():
    cache = {}
    sim = 0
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
                    continue
                k = tuple(float(v) for v in r.get("key", r.get("x", [])))
                if len(k) != D:
                    continue
                if r.get("simulated"):
                    sim += 1
                cache[k] = r
    return cache, sim


def random_lhs(rng, n):
    out = []
    tries = 0
    while len(out) < n and tries < 500:
        tries += 1
        u = rng.random(D)
        x = LB + u * (UB - LB)
        p = make_params(x)
        ok, _, _ = dm.check_geometry(p)
        if ok:
            out.append(x)
    return out


def run(budget=64, popsize=8, seed=42, generations=100):
    rng = np.random.default_rng(seed)
    cache, loaded_sim = load_ledger()

    ant = dm.CstDualBandMimo(PROJECT)
    ant.open(new_de=True)
    if os.path.exists(PROJECT):
        ant.open_existing()
    else:
        ant.build(dict(dm.NOMINAL), force=True)
    ev = Evaluator(ant)
    ev.cache.update(cache)
    ev.sim_count = loaded_sim
    print("resume: loaded %d cached records (%d simulated); budget=%d popsize=%d" % (
        len(cache), loaded_sim, budget, popsize), flush=True)

    try:
        # ---- initial population: seeds + geometry-valid LHS ----------
        seeds = seed_vectors()[: min(len(seed_vectors()), popsize)]
        n_lhs = popsize - len(seeds)
        if n_lhs > 0:
            seeds = seeds + random_lhs(rng, n_lhs)
        P = np.asarray(seeds, dtype=float)
        recs = [ev.evaluate(x) for x in P]
        FP = np.asarray([r["objectives"] for r in recs], dtype=float)
        CVP = np.asarray([r["cv"] for r in recs], dtype=float)

        gen = 0
        history = []
        while ev.sim_count < budget and gen < generations:
            gen += 1
            fronts = opt.fast_non_dominated_sort(FP, CVP)
            rank = np.empty(popsize, dtype=int)
            crowd = np.empty(popsize)
            for ri, fr in enumerate(fronts):
                rank[fr] = ri
                crowd[fr] = opt.crowding_distance(FP, fr)
            a = rng.integers(0, popsize, popsize)
            b = rng.integers(0, popsize, popsize)
            better = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
            parents = P[np.where(better, a, b)]
            pm = 1.0 / D
            children = []
            for i in range(0, popsize - 1, 2):
                p1, p2 = parents[i], parents[i + 1]
                if rng.random() < 0.9:
                    c1, c2 = opt._sbx(p1, p2, 15.0, rng, LB, UB)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                children.append(opt._poly_mutation(c1, 20.0, pm, rng, LB, UB))
                children.append(opt._poly_mutation(c2, 20.0, pm, rng, LB, UB))
            Q = np.asarray(children[:popsize], dtype=float)
            qrecs = [ev.evaluate(x) for x in Q]
            FQ = np.asarray([r["objectives"] for r in qrecs], dtype=float)
            CVQ = np.asarray([r["cv"] for r in qrecs], dtype=float)

            R = np.vstack([P, Q]); FR = np.vstack([FP, FQ]); CVR = np.concatenate([CVP, CVQ])
            rf = opt.fast_non_dominated_sort(FR, CVR)
            chosen = []
            for fr in rf:
                if len(chosen) + len(fr) <= popsize:
                    chosen.extend(fr.tolist())
                else:
                    cd = opt.crowding_distance(FR, fr)
                    order = np.argsort(-cd, kind="stable")
                    chosen.extend(fr[order[: popsize - len(chosen)]].tolist())
                    break
            chosen = np.asarray(chosen, dtype=int)
            P, FP, CVP = R[chosen], FR[chosen], CVR[chosen]

            best_i = int(np.argmin(CVP))
            hist = {"gen": gen, "sim_count": ev.sim_count,
                    "feasible_in_pop": int((CVP <= 0).sum()),
                    "best_match_db": float(FP[:, 0].min()),
                    "best_cv": float(CVP.min()),
                    "pop_match": [round(float(v), 2) for v in FP[:, 0]],
                    "pop_cv": [round(float(v), 2) for v in CVP]}
            history.append(hist)
            print("GEN %d: sims=%d feasible=%d best_match=%.2f best_cv=%.2f" % (
                gen, ev.sim_count, hist["feasible_in_pop"], hist["best_match_db"], hist["best_cv"]), flush=True)
            with open(STATUS, "w", encoding="utf-8") as fh:
                json.dump({"updated": now(), "history": history, "elapsed_s": round(time.time() - ev.t_start, 1)}, fh, ensure_ascii=False, indent=1)

        # ---- archive over every simulated record (including resumed ones) ----
        sim_recs = [r for r in ev.cache.values() if r.get("simulated")]
        F_all = np.asarray([r["objectives"] for r in sim_recs], dtype=float)
        CV_all = np.asarray([r["cv"] for r in sim_recs], dtype=float)
        nd_mask = np.asarray(opt._non_dominated(F_all, CV_all), dtype=bool).ravel()
        nd = np.where(nd_mask)[0]
        archive = []
        for i in nd:
            r = sim_recs[int(i)]
            archive.append({"x": r["x"], "params": r["params"], "objectives": r["objectives"],
                            "g": r["g"], "cv": r["cv"], "metrics": r["metrics"],
                            "elapsed_s": r.get("elapsed_s"), "timestamp": r["timestamp"]})
        archive.sort(key=lambda a: (a["cv"] > 0, a["cv"], a["objectives"][0]))
        best_cv = min(sim_recs, key=lambda r: (r["cv"], r["objectives"][0]))
        best_match = min(sim_recs, key=lambda r: r["objectives"][0])
        summary = {
            "updated": now(), "seed": seed, "popsize": popsize, "budget": budget,
            "simulated_total": ev.sim_count, "errors": ev.error_count,
            "generations_run": gen, "history": history,
            "best_by_cv": {"params": best_cv["params"], "g": best_cv["g"], "cv": best_cv["cv"],
                           "objectives": best_cv["objectives"], "metrics": best_cv["metrics"]},
            "best_match": {"params": best_match["params"], "objectives": best_match["objectives"],
                           "cv": best_match["cv"], "metrics": best_match["metrics"]},
            "archive": archive,
        }
        with open(SUMMARY, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, ensure_ascii=False, indent=1)
        print("DONE sims=%d errors=%d best_cv=%.3f best_match=%.2f" % (
            ev.sim_count, ev.error_count, best_cv["cv"], best_match["objectives"][0]), flush=True)
    finally:
        try:
            ant.close()
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--popsize", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run(budget=args.budget, popsize=args.popsize, seed=args.seed)
