# -*- coding: utf-8 -*-
"""Offline analysis of p2_ledger.jsonl: recompute Pareto archive, pick Top-K candidates."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts")
import optimizers as opt  # noqa: E402

LEDGER = os.path.join(HERE, "p2_ledger.jsonl")
OUT = os.path.join(HERE, "p2_archive.json")


def load():
    recs = []
    with open(LEDGER, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "error" or not r.get("simulated"):
                continue
            recs.append(r)
    return recs


def main():
    recs = load()
    if not recs:
        print("no records"); return
    F = np.asarray([r["objectives"] for r in recs], dtype=float)
    CV = np.asarray([r["cv"] for r in recs], dtype=float)
    mask = np.asarray(opt._non_dominated(F, CV), dtype=bool).ravel()
    idx = np.where(mask)[0]
    arch = []
    for i in idx:
        r = recs[int(i)]
        arch.append({
            "x": r["x"], "params": r["params"], "objectives": r["objectives"],
            "g": r["g"], "cv": r["cv"], "metrics": r["metrics"],
            "elapsed_s": r.get("elapsed_s"), "timestamp": r.get("timestamp"),
            "gpu_active": r.get("gpu_active"),
        })
    arch.sort(key=lambda a: (a["cv"] > 0, a["cv"], a["objectives"][0]))
    feasible = [a for a in arch if a["cv"] <= 0]
    best_cv = min(recs, key=lambda r: (r["cv"], r["objectives"][0]))
    best_match = min(recs, key=lambda r: r["objectives"][0])
    best_iso = min(recs, key=lambda r: r["objectives"][1])
    best_eff = min(recs, key=lambda r: r["objectives"][2])
    out = {
        "n_simulated": len(recs),
        "n_errors": len([1 for l in open(LEDGER, encoding="utf-8") if '"status": "error"' in l]),
        "n_feasible": int((CV <= 0).sum()),
        "pareto_archive_size": len(arch),
        "pareto_feasible_size": len(feasible),
        "archive": arch,
        "best_by_cv": {"params": best_cv["params"], "objectives": best_cv["objectives"], "cv": best_cv["cv"],
                       "g": best_cv["g"], "metrics": best_cv["metrics"], "elapsed_s": best_cv.get("elapsed_s")},
        "best_match": {"params": best_match["params"], "objectives": best_match["objectives"], "cv": best_match["cv"],
                       "metrics": best_match["metrics"]},
        "best_iso": {"params": best_iso["params"], "objectives": best_iso["objectives"], "cv": best_iso["cv"],
                     "metrics": best_iso["metrics"]},
        "best_eff": {"params": best_eff["params"], "objectives": best_eff["objectives"], "cv": best_eff["cv"],
                     "metrics": best_eff["metrics"]},
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("n=%d errors=%d feasible=%d archive=%d feasible_archive=%d" % (
        out["n_simulated"], out["n_errors"], out["n_feasible"], len(arch), len(feasible)))
    for name in ("best_by_cv", "best_match", "best_iso", "best_eff"):
        b = out[name]
        print("%-12s obj=%s cv=%.2f" % (name, [round(v, 2) if v is not None else None for v in b["objectives"]], b["cv"]))
    # progress by simulation order
    order = sorted(range(len(recs)), key=lambda i: recs[i].get("timestamp", ""))
    for j, i in enumerate(order):
        if j % 8 == 0 or j == len(order) - 1:
            r = recs[i]
            print("  #%02d obj=[%.2f %.2f %.3f] cv=%.2f" % (j + 1, r["objectives"][0], r["objectives"][1], r["objectives"][2], r["cv"]))


if __name__ == "__main__":
    main()
