# -*- coding: utf-8 -*-
"""Capture one full cst.interface exception text + solver tail for repeated runs."""
import json, sys, os
sys.path.insert(0, r'E:\dsh-data\cst-opt')
from cst_patch_model import CstPatchAntenna, NOMINAL

P = r'E:\dsh-data\cst-opt\patch_diag.cst'
ant = CstPatchAntenna(P)
de = ant.open(new_de=True)
print('pid', de.pid(), flush=True)
try:
    ant.build()
    for i in range(3):
        try:
            r = ant.evaluate(dict(NOMINAL))
            print('RUN', i, 'OK obj', r['objective'], r['elapsed_s'], flush=True)
        except Exception as exc:
            print('RUN', i, 'FAIL', type(exc).__name__, repr(str(exc))[:600], flush=True)
            tail = open(os.path.join(os.path.dirname(P), 'patch_diag', 'Result', 'output.txt'), encoding='utf-8', errors='replace').read()[-500:]
            print('TAIL:', tail.replace('\n', ' | ')[-400:], flush=True)
finally:
    try:
        ant.close()
    except Exception as e:
        print('close err', e, flush=True)
    print('closed', flush=True)
