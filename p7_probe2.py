# -*- coding: utf-8 -*-
"""V2 probe round 3: inspect full-band resonance of the best-cv point, then sweep
B2-coupling knobs (h_air2, cwin, slot_l, p2_L) around it to find a deeper B2 dip."""
import os, sys
import numpy as np
sys.path.insert(0, r"E:\dsh-data\cst-opt")
import dualband_mimo_acsp as dm

PROJ = r"E:\dsh-data\cst-opt\p7_acsp.cst"
# best-cv point from p7_summary.json (cv=1.191)
BEST = {"p1_W": 33.739, "p1_L": 37.075, "p2_W": 24.13, "p2_L": 28.266,
        "h_air1": 2.119, "h_air2": 4.902, "slot_l": 16.387, "slot_arm_l": 5.898,
        "stub_1": 12.53, "feed_w": 3.671, "cwin_w": 14.804, "cwin_l": 6.103,
        "slot_w": 1.791, "stub_2": 12.803, "elem_gap": 15.237, "elem2_y_off": -0.111}

PROBES = [
    ("B0_best_cv",              {}),
    ("B1_hair2_3.0",            {"h_air2": 3.0}),
    ("B2_hair2_2.0",            {"h_air2": 2.0}),
    ("B3_slot_l_20",            {"slot_l": 20.0}),
    ("B4_cwin_17x8",            {"cwin_w": 17.0, "cwin_l": 8.0}),
    ("B5_p2L_24",               {"p2_L": 24.0}),
]


def minima(f, a):
    idx = [i for i in range(1, len(a) - 1) if a[i] < a[i - 1] and a[i] < a[i + 1]]
    return [(round(float(a[i]), 2), round(float(f[i]), 3)) for i in sorted(idx, key=lambda i: a[i])[:8]]


def main():
    ant = dm.CstDualBandMimo(PROJ)
    ant.open(new_de=True); ant.open_existing()
    try:
        for name, ov in PROBES:
            p = dict(BEST); p.update(ov)
            ok, viol, _ = dm.check_geometry(p)
            if not ok:
                print(name, "GEOM_INVALID", viol[:3], flush=True); continue
            r = ant.evaluate(p, timeout_s=300.0)
            m = r["metrics"]
            data = ant.read_s_params()
            f = data["freq_ghz"]; a11 = data["s11_db"]; a22 = data["s22_db"]
            print("%s B1=%.2f B2=%.2f eff=%.3f | S11 mins=%s" % (
                name, max(m["b1_s11_max_db"], m["b1_s22_max_db"]),
                max(m["b2_s11_max_db"], m["b2_s22_max_db"]),
                m["rad_eff_min_center"], minima(f, a11)), flush=True)
    finally:
        try: ant.close()
        except Exception: pass

if __name__ == "__main__":
    main()
