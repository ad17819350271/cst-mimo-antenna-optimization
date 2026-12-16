# -*- coding: utf-8 -*-
"""Option B: baseline evaluate P5 best geometry on RO4350B substrate."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dualband_mimo_ro4350 as dm
import numpy as np

PROJ = r"E:\dsh-data\cst-opt\p6_ro4350.cst"
# P5 best_by_cv geometry (core 10 vars), from p5_summary.json
P5 = {"patch_W": 38.696, "patch_L": 27.786, "feed_w": 3.935, "inset_1": 9.357,
      "uslot_w": 11.496, "uslot_l": 15.747, "uslot_t": 1.804,
      "elem_gap": 21.038, "dgs_slot_l": 14.111, "dgs_slot_w": 1.63}

def main():
    p = dict(dm.NOMINAL); p.update(P5); p["inset_2"] = p["inset_1"]
    ant = dm.CstDualBandMimo(PROJ)
    ant.open(new_de=True); ant.open_existing()
    try:
        r = ant.evaluate(p, timeout_s=300.0)
        m = r["metrics"]
        print("P6 BASELINE elapsed=%.1fs gpu=%s feasible=%s cv=%.3f" % (r["elapsed_s"], r["gpu_active"], r["feasible"], r["violation"]))
        print("B1 S11=%.2f/%.2f S21=%.1f | B2 S11=%.2f/%.2f S21=%.1f" % (
            m["b1_s11_max_db"],m["b1_s22_max_db"],m["b1_s21_max_db"],
            m["b2_s11_max_db"],m["b2_s22_max_db"],m["b2_s21_max_db"]))
        print("rad_eff_min=%.3f tot_eff_min=%.3f" % (m["rad_eff_min_center"], m["tot_eff_min_center"]))
        print("g=",[round(g,2) for g in r["constraints"]])
        # resonance locations for diagnosing frequency shift
        data=ant.read_s_params(); f=data["freq_ghz"]; a=data["s11_db"]
        idx=[i for i in range(1,len(a)-1) if a[i]<a[i-1] and a[i]<a[i+1]]
        mins=sorted([(round(float(a[i]),2),round(float(f[i]),3)) for i in idx])[:6]
        print("S11 minima:",mins)
    finally:
        try: ant.close()
        except Exception: pass

if __name__ == "__main__":
    main()
