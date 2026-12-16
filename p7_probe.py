# -*- coding: utf-8 -*-
"""V2 probe: locate the B2 resonance by scanning upper-patch / aperture / air-gap params."""
import os, sys
import numpy as np
sys.path.insert(0, r"E:\dsh-data\cst-opt")
import dualband_mimo_acsp as dm

PROJ = r"E:\dsh-data\cst-opt\dualband_mimo_acsp.cst"
BASE = dict(dm.NOMINAL)

PROBES = [
    # Sweep ONLY the upper-patch length: if the high-band dip moves with p2_L,
    # the upper patch is coupled and merely mistuned; if not, coupling path is broken.
    ("S1_p2L18", {"p2_L": 18.0}),
    ("S2_p2L24", {"p2_L": 24.0}),
    ("S3_p2L30", {"p2_L": 30.0}),
    ("S4_p2L36", {"p2_L": 36.0}),
]

def minima(f, a):
    idx = [i for i in range(1, len(a) - 1) if a[i] < a[i - 1] and a[i] < a[i + 1]]
    return [(round(float(a[i]), 2), round(float(f[i]), 3)) for i in sorted(idx, key=lambda i: a[i])[:6]]

def main():
    ant = dm.CstDualBandMimo(PROJ)
    ant.open(new_de=True); ant.open_existing()
    try:
        for name, ov in PROBES:
            p = dict(BASE); p.update(ov)
            ok, viol, v = dm.check_geometry(p)
            if not ok:
                print(name, "GEOM_INVALID", viol, flush=True); continue
            r = ant.evaluate(p, timeout_s=300.0)
            m = r["metrics"]
            data = ant.read_s_params()
            f = data["freq_ghz"]; a = data["s11_db"]
            hi = (f >= 3.0) & (f <= 4.5)
            i_hi = int(np.argmin(np.where(hi, a, 1e9)))
            print("%s B1=%.2f B2=%.2f hi_min=%.2f@%.3fGHz mins=%s" % (
                name, m["b1_s11_max_db"], m["b2_s11_max_db"],
                a[i_hi], f[i_hi], minima(f, a)), flush=True)
    finally:
        try: ant.close()
        except Exception: pass

if __name__ == "__main__":
    main()
