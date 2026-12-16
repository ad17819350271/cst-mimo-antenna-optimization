# -*- coding: utf-8 -*-
"""P2 quick physics probes on the dual-band MIMO CST model (serial, one DE)."""
import json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dualband_mimo_model import CstDualBandMimo, NOMINAL, BOUNDS, check_geometry
import numpy as np

WORK = r"E:\dsh-data\cst-opt\p2_work.cst"
OUT = r"E:\dsh-data\cst-opt\p2_probe.log"

PROBES = [
    ("P1_patchL24", {"patch_L": 24.0}),
    ("P2_slot_min", {"uslot_l": 6.0, "uslot_w": 10.0, "uslot_t": 0.6}),
    ("P3_patchL24_slotmin", {"patch_L": 24.0, "uslot_l": 6.0, "uslot_w": 10.0, "uslot_t": 0.6}),
]

def summarize(r):
    f = np.asarray(r.get("freq_ghz", []), dtype=float)
    return r


def main():
    lines = []
    def log(msg):
        print(msg, flush=True)
        lines.append(msg)

    ant = CstDualBandMimo(WORK)
    ant.open(new_de=True)
    try:
        ant.build(NOMINAL, force=True)
        log("built %s" % WORK)
        for name, ov in PROBES:
            p = dict(NOMINAL); p.update(ov)
            ok, viol, _ = check_geometry(p)
            if not ok:
                log("%s GEOM_INVALID %s" % (name, viol)); continue
            t0 = time.time()
            r = ant.evaluate(p, timeout_s=900.0)
            m = r["metrics"]
            data = ant.read_s_params()
            f = data["freq_ghz"]
            s11 = data["s11_db"]; s22 = data["s22_db"]
            def minima(db):
                idx = [i for i in range(1, len(db)-1) if db[i] < db[i-1] and db[i] < db[i+1]]
                return sorted([(round(float(db[i]),2), round(float(f[i]),3)) for i in idx])[:5]
            log("%s obj=%.3f elapsed=%.1fs gpu=%s" % (name, r["objective"], time.time()-t0, r["gpu_active"]))
            log("   B1 S11max=%.2f S22max=%.2f S21max=%.1f" % (m["b1_s11_max_db"], m["b1_s22_max_db"], m["b1_s21_max_db"]))
            log("   B2 S11max=%.2f S22max=%.2f S21max=%.1f" % (m["b2_s11_max_db"], m["b2_s22_max_db"], m["b2_s21_max_db"]))
            log("   S11 minima: %s" % minima(s11))
            log("   S22 minima: %s" % minima(s22))
    finally:
        try:
            ant.close()
        except Exception:
            pass
        with open(OUT, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
