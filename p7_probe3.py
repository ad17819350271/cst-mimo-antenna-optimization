# -*- coding: utf-8 -*-
"""V2 probe round 4: combine thin h_air2 (deeper upper-patch coupling) with
shorter p2_L to place the B2 dip inside 3.70-3.95 GHz. Base = best-B2 point."""
import os, sys
import numpy as np
sys.path.insert(0, r"E:\dsh-data\cst-opt")
import dualband_mimo_acsp as dm

PROJ = r"E:\dsh-data\cst-opt\p7_acsp.cst"
# best B2 point (cv=1.654): p2_L=22, slot_l=20, slot_arm_l=9, cwin=16x7, h_air2=4.0
BASE = {"p1_W": 36.0, "p1_L": 37.0, "p2_W": 26.0, "p2_L": 22.0,
        "h_air1": 1.5, "h_air2": 4.0, "slot_l": 20.0, "slot_arm_l": 9.0,
        "stub_1": 9.0, "feed_w": 3.45, "cwin_w": 16.0, "cwin_l": 7.0,
        "slot_w": 1.6, "stub_2": 9.0, "elem_gap": 16.0, "elem2_y_off": 0.0}

PROBES = [
    ("T1_hair2_2.0",          {"h_air2": 2.0}),
    ("T2_hair2_2.0_p2L18",    {"h_air2": 2.0, "p2_L": 18.0}),
    ("T3_hair2_2.0_p2L17_p2W22", {"h_air2": 2.0, "p2_L": 17.0, "p2_W": 22.0}),
    ("T4_hair2_2.5_p2L19",    {"h_air2": 2.5, "p2_L": 19.0}),
    ("T5_hair2_1.5_p2L18",    {"h_air2": 1.5, "p2_L": 18.0}),
    ("T6_hair2_2.0_p2L20_slot22", {"h_air2": 2.0, "p2_L": 20.0, "slot_l": 22.0, "slot_arm_l": 10.0}),
]


def minima(f, a):
    idx = [i for i in range(1, len(a) - 1) if a[i] < a[i - 1] and a[i] < a[i + 1]]
    return [(round(float(a[i]), 2), round(float(f[i]), 3)) for i in sorted(idx, key=lambda i: a[i])[:8]]


def main():
    ant = dm.CstDualBandMimo(PROJ)
    ant.open(new_de=True); ant.open_existing()
    try:
        for name, ov in PROBES:
            p = dict(BASE); p.update(ov)
            ok, viol, _ = dm.check_geometry(p)
            if not ok:
                print(name, "GEOM_INVALID", viol[:3], flush=True); continue
            r = ant.evaluate(p, timeout_s=300.0)
            m = r["metrics"]
            data = ant.read_s_params()
            f = data["freq_ghz"]; a11 = data["s11_db"]
            hi = (f >= 3.0) & (f <= 4.5)
            i_hi = int(np.argmin(np.where(hi, a11, 1e9)))
            print("%s B1=%.2f B2=%.2f eff=%.3f hi_min=%.2f@%.3fGPU GHz | S11 mins=%s" % (
                name, max(m["b1_s11_max_db"], m["b1_s22_max_db"]),
                max(m["b2_s11_max_db"], m["b2_s22_max_db"]),
                m["rad_eff_min_center"], a11[i_hi], f[i_hi], minima(f, a11)), flush=True)
    finally:
        try: ant.close()
        except Exception: pass

if __name__ == "__main__":
    main()
