# -*- coding: utf-8 -*-
"""Stress one DE through many parameter changes/solves to find the failure pattern.
Prints per-run outcome and captures license/result state. Closes DE in finally."""
import json, sys, os, time
sys.path.insert(0, r'E:\dsh-data\cst-opt')
from cst_patch_model import CstPatchAntenna, NOMINAL

P = r'E:\dsh-data\cst-opt\patch_stress.cst'
ant = CstPatchAntenna(P)
de = ant.open(new_de=True)
print('pid', de.pid(), flush=True)
rng = __import__('numpy').random.default_rng(7)
result_path = os.path.join(os.path.dirname(P), 'patch_stress', 'Result', 'output.txt')
ok = fail = 0
try:
    ant.build()
    for i in range(24):
        p = {
            'patch_W': float(rng.uniform(31, 45)),
            'patch_L': float(rng.uniform(23, 35)),
            'inset': float(rng.uniform(4.5, 15)),
            'feed_w': float(rng.uniform(2.2, 4.8)),
            'notch_g': float(rng.uniform(0.5, 1.9)),
        }
        try:
            r = ant.evaluate(p)
            ok += 1
            print('RUN %02d OK obj=%.3f s11min=%.2f t=%.1f' % (i, r['objective'], r['metrics']['s11_min_db'], r['elapsed_s']), flush=True)
        except Exception as exc:
            fail += 1
            print('RUN %02d FAIL %s' % (i, repr(str(exc))[:300]), flush=True)
            try:
                tail = open(result_path, encoding='utf-8', errors='replace').read()[-700:]
                print('  TAIL:', ' | '.join(x.strip() for x in tail.splitlines() if x.strip())[-450:], flush=True)
            except Exception as e2:
                print('  no tail', e2, flush=True)
            # try to detect solver state
            try:
                print('  solver_running?', ant.model3d.is_solver_running(), flush=True)
            except Exception as e3:
                print('  state err', e3, flush=True)
            break
finally:
    try:
        ant.close()
    except Exception as e:
        print('close err', e, flush=True)
print('DONE ok=%d fail=%d' % (ok, fail), flush=True)
