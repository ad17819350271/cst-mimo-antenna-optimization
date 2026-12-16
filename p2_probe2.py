# -*- coding: utf-8 -*-
"""Diagnostic probes: find which geometry change kills the 2.45 GHz match."""
import os, sys, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dualband_mimo_model import CstDualBandMimo, NOMINAL, check_geometry
import numpy as np

WORK = r"E:\dsh-data\cst-opt\p2_work.cst"

BASE = dict(NOMINAL)
BASE.update({"patch_W": 35.78, "patch_L": 28.09, "inset_1": 8.317, "feed_w": 3.528})

PROBES = [
    ("Q1_known_good_plain", {}),
    ("Q2_uslot_min", {"uslot_w": 10.0, "uslot_l": 6.0, "uslot_t": 0.6}),
    ("Q3_dgs_min", {"dgs_slot_l": 10.0, "dgs_slot_w": 0.6}),
    ("Q4_gap_max", {"elem_gap": 24.0}),
]


def main():
    lines = []
    def log(m):
        print(m, flush=True); lines.append(m)

    ant = CstDualBandMimo(WORK)
    ant.open(new_de=True)
    try:
        ant.open_existing()
        for name, ov in PROBES:
            p = dict(BASE); p.update(ov); p["inset_2"] = p["inset_1"]
            ok, viol, _ = check_geometry(p)
            if not ok:
                log("%s GEOM_INVALID %s" % (name, viol)); continue
            r = ant.evaluate(p, timeout_s=900.0)
            m = r["metrics"]
            data = ant.read_s_params()
            f = data["freq_ghz"]; a = data["s11_db"]; b = data["s22_db"]
            def minima(db):
                idx = [i for i in range(1, len(db)-1) if db[i] < db[i-1] and db[i] < db[i+1]]
                return sorted([(round(float(db[i]), 2), round(float(f[i]), 3)) for i in idx])[:6]
            log("%s elapsed=%.1fs gpu=%s" % (name, r["elapsed_s"], r["gpu_active"]))
            log("   B1 S11max=%.2f S22max=%.2f S21max=%.1f | B2 S11max=%.2f S22max=%.2f S21max=%.1f" % (
                m["b1_s11_max_db"], m["b1_s22_max_db"], m["b1_s21_max_db"],
                m["b2_s11_max_db"], m["b2_s22_max_db"], m["b2_s21_max_db"]))
            log("   S11 minima: %s" % minima(a))
            log("   S22 minima: %s" % minima(b))
            log("   rad_eff_min=%.3f" % m["rad_eff_min_center"])
    finally:
        try:
            ant.close()
        except Exception:
            pass
        with open(r"E:\dsh-data\cst-opt\p2_probe2.log", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
