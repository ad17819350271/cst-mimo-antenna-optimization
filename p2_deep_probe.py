# -*- coding: utf-8 -*-
"""Deep probes: map resonance vs patch_L / inset / feed_w around the best family."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dualband_mimo_model import CstDualBandMimo, NOMINAL, check_geometry
import numpy as np

WORK = r"E:\dsh-data\cst-opt\p2_work.cst"
BASE = {"patch_W": 35.78, "patch_L": 28.09, "inset_1": 8.317, "feed_w": 3.528,
        "uslot_w": 10.0, "uslot_l": 6.0, "uslot_t": 0.6}
PROBES = [
    ("D1_L25.0", {"patch_L": 25.0}),
    ("D2_L26.0", {"patch_L": 26.0}),
    ("D3_L27.2_inset9.5", {"patch_L": 27.2, "inset_1": 9.5}),
    ("D4_L27.2_inset10.5", {"patch_L": 27.2, "inset_1": 10.5}),
    ("D5_L26.4_inset9.2_fw3.0", {"patch_L": 26.4, "inset_1": 9.2, "feed_w": 3.0}),
    ("D6_L26.4_inset9.2_fw4.0", {"patch_L": 26.4, "inset_1": 9.2, "feed_w": 4.0}),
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
            p = dict(NOMINAL); p.update(BASE); p.update(ov); p["inset_2"] = p["inset_1"]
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
            log("%s elapsed=%.1fs" % (name, r["elapsed_s"]))
            log("   B1 S11max=%.2f S22max=%.2f | B2 S11max=%.2f S22max=%.2f | S21max=%.1f/%.1f" % (
                m["b1_s11_max_db"], m["b1_s22_max_db"], m["b2_s11_max_db"], m["b2_s22_max_db"],
                m["b1_s21_max_db"], m["b2_s21_max_db"]))
            log("   S11 mins: %s" % minima(a))
            log("   rad_eff_min=%.3f" % (m["rad_eff_min_center"],))
    finally:
        try:
            ant.close()
        except Exception:
            pass
        with open(r"E:\dsh-data\cst-opt\p2_deep_probe.log", "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
