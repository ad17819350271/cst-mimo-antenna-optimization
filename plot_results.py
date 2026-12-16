# -*- coding: utf-8 -*-
"""Plot optimisation convergence and best-design S11 from CST results.

Usage:
    python plot_results.py --log de_log.jsonl --summary de_summary.json \
        --project patch_antenna.cst --outdir figs
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_log(path):
    rows = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            if d.get("status") == "error" or d.get("objective") is None:
                continue
            rows.append(d)
    return rows


def plot_convergence(rows, out_png):
    best = []
    cur = float("inf")
    for r in rows:
        cur = min(cur, float(r["objective"]))
        best.append(cur)
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=140)
    x = np.arange(1, len(best) + 1)
    ax.plot(x, [float(r["objective"]) for r in rows], ".", ms=5, color="#9aa7b4",
            label="single evaluation")
    ax.plot(x, best, "-", lw=2, color="#1f6fb2", label="best so far")
    ax.set_xlabel("CST full-wave evaluation #")
    ax.set_ylabel("objective (lower is better)")
    ax.set_title("DE optimisation convergence (CST 2026, FR-4 patch)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.axhline(-10.0, ls="--", lw=1, color="#c0392b")
    ax.text(len(best) * 0.02, -10.4, "-10 dB target", color="#c0392b", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return {"n": len(best), "best": best[-1] if best else None}


def plot_s11(csv_path, out_png, band=(2.40, 2.50)):
    f, db, vswr = [], [], []
    with open(csv_path, "r", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            f.append(float(r["freq_ghz"]))
            db.append(float(r["s11_db"]))
            vswr.append(float(r["vswr"]))
    f = np.asarray(f); db = np.asarray(db); vswr = np.asarray(vswr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8), dpi=140)
    ax1.plot(f, db, color="#1f6fb2", lw=1.8)
    ax1.axhline(-10, ls="--", color="#c0392b", lw=1)
    ax1.axvspan(band[0], band[1], color="#f39c12", alpha=0.15, label="target band 2.40-2.50 GHz")
    ax1.set_xlim(f.min(), f.max())
    ax1.set_ylim(max(-40, db.min() - 3), 3)
    ax1.set_xlabel("Frequency (GHz)")
    ax1.set_ylabel("|S11| (dB)")
    ax1.set_title("Optimised patch: |S11|")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="lower right", fontsize=8)
    i = int(np.argmin(db))
    ax1.annotate("%.2f GHz\n%.2f dB" % (f[i], db[i]), xy=(f[i], db[i]),
                 xytext=(f[i] + 0.12, db[i] - 2), fontsize=8,
                 arrowprops=dict(arrowstyle="->", lw=0.8))

    ax2.plot(f, vswr, color="#2e8b57", lw=1.8)
    ax2.axhline(2.0, ls="--", color="#c0392b", lw=1)
    ax2.set_xlim(f.min(), f.max())
    ax2.set_ylim(1, min(8, max(3, np.nanmax(vswr[np.isfinite(vswr)]) + 0.5)))
    ax2.set_xlabel("Frequency (GHz)")
    ax2.set_ylabel("VSWR")
    ax2.set_title("Input VSWR")
    ax2.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return {"s11_min_db": float(db.min()), "f_at_min_ghz": float(f[i]) if False else float(f[int(np.argmin(db))])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--outdir", default=os.path.join(HERE, "figs"))
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    rows = load_log(args.log)
    conv = plot_convergence(rows, os.path.join(args.outdir, "convergence.png"))

    sys.path.insert(0, HERE)
    import export_s11
    csv_path = os.path.join(args.outdir, "best_s11.csv")
    info = export_s11.export(args.project, csv_path)
    s = plot_s11(csv_path, os.path.join(args.outdir, "best_s11.png"))
    print(json.dumps({"convergence": conv, "s11": info, "plot": s, "outdir": args.outdir}, indent=1))


if __name__ == "__main__":
    main()
