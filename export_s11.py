# -*- coding: utf-8 -*-
"""Dump S11 (frequency, complex, dB) from a solved CST project via cst.results (offline)."""
from __future__ import annotations

import argparse
import csv
import os
import sys

CST_LIB = r"D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries"
if CST_LIB not in sys.path:
    sys.path.insert(0, CST_LIB)

import cst.results as cr
import numpy as np


def export(project: str, out_csv: str):
    pf = cr.ProjectFile(project, allow_interactive=True)
    rm = pf.get_3d()
    item = rm.get_result_item(r"1D Results\S-Parameters\S1,1")
    f = np.asarray([float(v) for v in item.get_xdata()], dtype=float)
    z = np.asarray([complex(v) for v in item.get_ydata()], dtype=complex)
    db = 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))
    vswr = np.where(np.abs(z) < 1.0 - 1e-12,
                    (1 + np.abs(z)) / np.maximum(1 - np.abs(z), 1e-12), np.nan)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["freq_ghz", "s11_real", "s11_imag", "s11_db", "vswr"])
        for i in range(len(f)):
            w.writerow([f[i], z[i].real, z[i].imag, db[i], vswr[i]])
    return {"project": project, "csv": out_csv, "n": len(f), "f_min": float(f.min()),
            "f_max": float(f.max()), "s11_min_db": float(db.min()),
            "f_at_min_ghz": float(f[int(np.argmin(db))])}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("out_csv")
    a = ap.parse_args()
    print(export(a.project, a.out_csv))
