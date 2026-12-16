# -*- coding: utf-8 -*-
"""Re-evaluate the point that failed with 'License key check failed' to check determinism."""
import sys, os, time
sys.path.insert(0, r'E:\dsh-data\cst-opt')
from cst_patch_model import CstPatchAntenna, NOMINAL
P = r'E:\dsh-data\cst-opt\patch_diag2.cst'
BAD = {"patch_W": 32.3022, "patch_L": 29.4963, "inset": 10.1559, "feed_w": 3.9995, "notch_g": 1.1099}
ant = CstPatchAntenna(P)
de = ant.open(new_de=True)
print('pid', de.pid(), flush=True)
try:
    ant.build()
    for i in range(2):
        try:
            r = ant.evaluate(dict(BAD))
            print('BAD-POINT RUN', i, 'OK', r['objective'], r['metrics']['s11_min_db'], r['elapsed_s'], flush=True)
        except Exception as e:
            print('BAD-POINT RUN', i, 'FAIL', repr(str(e))[:300], flush=True)
    # also try the next DE point (fresh geometry)
    p2 = {"patch_W": 41.2, "patch_L": 33.4, "inset": 9.0, "feed_w": 3.0, "notch_g": 1.0}
    try:
        r = ant.evaluate(p2)
        print('P2 OK', r['objective'], r['elapsed_s'], flush=True)
    except Exception as e:
        print('P2 FAIL', repr(str(e))[:300], flush=True)
finally:
    ant.close()
print('closed', flush=True)
