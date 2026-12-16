# -*- coding: utf-8 -*-
"""Option A: re-evaluate historical best points under the new B2 3.70-3.95 GHz band."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from dualband_mimo_model import CstDualBandMimo, NOMINAL, B1_LOW, B1_HIGH, B2_LOW, B2_HIGH

PROJ = r"E:\dsh-data\cst-opt\dualband_mimo.cst"
OUT = r"E:\dsh-data\cst-opt\p5_check_optionA.log"

# historical best points from p2_ledger (10 core vars; inset_2 mirrors inset_1)
CANDS = {
    "OLD_best_lowband": {"patch_W": 36.173, "patch_L": 26.253, "feed_w": 3.204, "inset_1": 9.642,
                          "uslot_w": 10.573, "uslot_l": 8.208, "uslot_t": 0.6,
                          "elem_gap": 13.515, "dgs_slot_l": 21.627, "dgs_slot_w": 0.931},
    "OLD_best_balanced": {"patch_W": 38.835, "patch_L": 27.95, "feed_w": 3.917, "inset_1": 9.625,
                           "uslot_w": 11.13, "uslot_l": 15.756, "uslot_t": 1.818,
                           "elem_gap": 20.577, "dgs_slot_l": 13.075, "dgs_slot_w": 1.681},
    "OLD_best_iso": {"patch_W": 30.761, "patch_L": 32.176, "feed_w": 3.312, "inset_1": 4.367,
                      "uslot_w": 20.654, "uslot_l": 12.44, "uslot_t": 1.523,
                      "elem_gap": 13.355, "dgs_slot_l": 19.877, "dgs_slot_w": 1.154},
}


def main():
    lines = []
    def log(m):
        print(m, flush=True); lines.append(m)
    log("NEW B1=%.2f-%.2f GHz  B2=%.2f-%.2f GHz" % (B1_LOW, B1_HIGH, B2_LOW, B2_HIGH))
    ant = CstDualBandMimo(PROJ)
    ant.open(new_de=True)
    ant.open_existing()
    try:
        for name, ov in CANDS.items():
            p = dict(NOMINAL); p.update(ov); p["inset_2"] = p["inset_1"]
            r = ant.evaluate(p, timeout_s=900.0)
            m = r["metrics"]
            log("%s elapsed=%.1fs gpu=%s" % (name, r["elapsed_s"], r["gpu_active"]))
            log("   B1 S11=%.2f/%.2f S21=%.1f | B2 S11=%.2f/%.2f S21=%.1f" % (
                m["b1_s11_max_db"], m["b1_s22_max_db"], m["b1_s21_max_db"],
                m["b2_s11_max_db"], m["b2_s22_max_db"], m["b2_s21_max_db"]))
            log("   rad_eff_min=%.3f tot_eff_min=%.3f ecc=%.4f/%.4f" % (
                m["rad_eff_min_center"] or 0, m["tot_eff_min_center"] or 0,
                m["b1_ecc_s_max"], m["b2_ecc_s_max"]))
            log("   cv=%.3f g=%s feasible=%s" % (r["violation"],
                [round(g, 2) if g is not None else None for g in r["constraints"]], r["feasible"]))
    finally:
        try:
            ant.close()
        except Exception:
            pass
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
