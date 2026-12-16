# -*- coding: utf-8 -*-
"""Final Pareto analysis over the current-band (B1 2.40-2.50 / B2 3.70-3.95 GHz) ledgers.

Covers P5 (FR-4, option A band), P6 (RO4350B V1 topo), P7 (RO4350B V2 O-ACSP topo).
Objectives (all minimise):
  f1 = worst in-band |S11|/|S22| over both bands and both ports (dB)
  f2 = worst in-band |S21| over both bands (dB, more negative = better isolation)
  f3 = -min radiation efficiency (dimensionless, more negative = better)
Outputs: pareto_final.json, pareto_figures/*.png
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = r"E:\dsh-data\cst-opt"
FIG = os.path.join(D, "pareto_figures")
os.makedirs(FIG, exist_ok=True)

SOURCES = {
    "P5_FR4_optA": "p5_ledger.jsonl",
    "P6_RO4350B_V1": "p6_ledger.jsonl",
    "P7_RO4350B_V2": "p7_ledger.jsonl",
}


def load(name):
    out = []
    with open(os.path.join(D, name), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("simulated"):
                out.append(r)
    return out


def non_dominated_mask(F):
    """i is dominated if some j has all coords <= and at least one <."""
    n = len(F)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        le = np.all(F[i] <= F, axis=1)
        lt = np.any(F[i] < F, axis=1)
        # points strictly dominated by i (i dominates them)
        dominated |= (le & lt)
    return ~dominated


def main():
    allok = []
    per_tag = {}
    for tag, f in SOURCES.items():
        recs = load(f)
        for r in recs:
            r["_tag"] = tag
        per_tag[tag] = recs
        allok += recs
    F = np.asarray([r["objectives"] for r in allok], dtype=float)
    CV = np.asarray([r["cv"] for r in allok], dtype=float)
    mask = non_dominated_mask(F)
    idx = np.where(mask)[0]
    # sort frontier by f1
    order = idx[np.argsort(F[idx, 0])]
    frontier = []
    for i in order:
        r = allok[int(i)]
        frontier.append({
            "source": r["_tag"],
            "objectives": [float(v) for v in r["objectives"]],
            "cv": float(r["cv"]),
            "worst_match_db": float(r["objectives"][0]),
            "worst_iso_db": float(r["objectives"][1]),
            "rad_eff_min": float(-r["objectives"][2]),
            "params": r["params"],
            "metrics": r["metrics"],
            "elapsed_s": r.get("elapsed_s"),
        })

    # knee: normalise frontier objectives to [0,1], distance to ideal point
    Pf = F[order]
    lo, hi = Pf.min(0), Pf.max(0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    Pn = (Pf - lo) / span
    d_eu = np.linalg.norm(Pn, axis=1)
    knee_i = int(np.argmin(d_eu))

    # representative solutions (normalised to the same field set as frontier entries)
    def slim(r):
        return {
            "source": r["_tag"],
            "objectives": [float(v) for v in r["objectives"]],
            "cv": float(r["cv"]),
            "worst_match_db": float(r["objectives"][0]),
            "worst_iso_db": float(r["objectives"][1]),
            "rad_eff_min": float(-r["objectives"][2]),
            "params": r["params"],
            "metrics": r["metrics"],
            "elapsed_s": r.get("elapsed_s"),
        }

    def pick(key):
        i = min(range(len(allok)), key=lambda k: key(allok[k]))
        return slim(allok[i])

    reps = {
        "knee": frontier[knee_i],
        "best_efficiency": pick(lambda r: r["objectives"][2]),
        "best_worst_match": pick(lambda r: r["objectives"][0]),
        "best_isolation": pick(lambda r: r["objectives"][1]),
        "best_cv": pick(lambda r: r["cv"]),
    }

    out = {
        "scope": "B1 2.40-2.50 GHz, B2 3.70-3.95 GHz, RO4350B/FR-4, three topologies",
        "n_points": len(allok),
        "n_per_source": {t: len(v) for t, v in per_tag.items()},
        "n_pareto": len(frontier),
        "frontier": frontier,
        "knee_index_on_frontier": knee_i,
        "knee": frontier[knee_i],
        "representatives": reps,
        "objective_ranges": {"f1_min": float(lo[0]), "f1_max": float(hi[0]),
                             "f2_min": float(lo[1]), "f2_max": float(hi[1]),
                             "f3_min": float(lo[2]), "f3_max": float(hi[2])},
    }
    with open(os.path.join(D, "pareto_final.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)

    # ---- figures ----
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.3})
    colors = {"P5_FR4_optA": "#1f77b4", "P6_RO4350B_V1": "#ff7f0e", "P7_RO4350B_V2": "#2ca02c"}
    labels = {"P5_FR4_optA": "P5 FR-4 (V1 U-slot)", "P6_RO4350B_V1": "P6 RO4350B (V1 U-slot)", "P7_RO4350B_V2": "P7 RO4350B (V2 O-ACSP)"}

    # 1) f1 vs efficiency
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for tag in SOURCES:
        recs = per_tag[tag]
        x = [r["objectives"][0] for r in recs]
        y = [-r["objectives"][2] * 100 for r in recs]
        ax.scatter(x, y, s=18, alpha=0.45, color=colors[tag], label=labels[tag])
    fx = [f["objectives"][0] for f in frontier]
    fy = [-f["objectives"][2] * 100 for f in frontier]
    ax.scatter(fx, fy, s=48, facecolors="none", edgecolors="black", linewidths=1.2, label="Pareto frontier (19)")
    ax.scatter([reps["knee"]["objectives"][0]], [-reps["knee"]["objectives"][2] * 100], marker="*", s=180, color="red", zorder=5, label="Knee point")
    ax.set_xlabel("Worst in-band |S11|/|S22| (dB)  [more negative is better]")
    ax.set_ylabel("Min radiation efficiency (%)")
    ax.set_title("Dual-band MIMO antenna optimization: match vs. efficiency")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pareto_match_vs_efficiency.png"), dpi=220)
    plt.close(fig)

    # 2) f1 vs isolation
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for tag in SOURCES:
        recs = per_tag[tag]
        x = [r["objectives"][0] for r in recs]
        y = [r["objectives"][1] for r in recs]
        ax.scatter(x, y, s=18, alpha=0.45, color=colors[tag], label=labels[tag])
    ax.scatter(fx, [f["objectives"][1] for f in frontier], s=48, facecolors="none", edgecolors="black", linewidths=1.2, label="Pareto frontier (19)")
    ax.scatter([reps["knee"]["objectives"][0]], [reps["knee"]["objectives"][1]], marker="*", s=180, color="red", zorder=5, label="Knee point")
    ax.set_xlabel("Worst in-band |S11|/|S22| (dB)  [more negative is better]")
    ax.set_ylabel("Worst in-band |S21| (dB)  [more negative is better]")
    ax.set_title("Dual-band MIMO antenna optimization: match vs. isolation")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pareto_match_vs_isolation.png"), dpi=220)
    plt.close(fig)

    # 3) 3D objective cloud + frontier
    fig = plt.figure(figsize=(7.4, 5.4))
    ax = fig.add_subplot(111, projection="3d")
    for tag in SOURCES:
        recs = per_tag[tag]
        ax.scatter([r["objectives"][0] for r in recs], [r["objectives"][1] for r in recs],
                   [-r["objectives"][2] * 100 for r in recs], s=14, alpha=0.4, color=colors[tag], label=labels[tag])
    ax.scatter(fx, [f["objectives"][1] for f in frontier], [-f["objectives"][2] * 100 for f in frontier],
               s=40, color="black", label="Pareto frontier")
    ax.set_xlabel("worst |S11|/|S22| dB")
    ax.set_ylabel("worst |S21| dB")
    ax.set_zlabel("radiation efficiency (%)")
    ax.set_title("3-objective Pareto set")
    ax.legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pareto_3d.png"), dpi=220)
    plt.close(fig)

    # console summary
    print("n_points", len(allok), {t: len(v) for t, v in per_tag.items()})
    print("n_pareto", len(frontier))
    for i, f in enumerate(frontier):
        print("  frontier[%02d] %s f1=%.2f f2=%.1f eff=%.1f%% cv=%.2f" % (
            i, f["source"], f["worst_match_db"], f["worst_iso_db"], f["rad_eff_min"] * 100, f["cv"]))
    print("knee idx", knee_i, "->", frontier[knee_i]["source"],
          "f1=%.2f f2=%.1f eff=%.1f%%" % (frontier[knee_i]["worst_match_db"],
                                           frontier[knee_i]["worst_iso_db"], frontier[knee_i]["rad_eff_min"] * 100))
    print("figures ->", FIG)


if __name__ == "__main__":
    main()
