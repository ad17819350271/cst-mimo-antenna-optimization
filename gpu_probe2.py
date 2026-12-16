# -*- coding: utf-8 -*-
"""Test: after full_history_rebuild, re-apply Solver.HardwareAcceleration True then run_solver."""
import sys, os, time
sys.path.insert(0, r'E:\dsh-data\cst-opt')
from cst_patch_model import CstPatchAntenna, NOMINAL

P = r'E:\dsh-data\cst-opt\gpu_probe2.cst'
ant = CstPatchAntenna(P)
de = ant.open(new_de=True)
print('pid', de.pid(), flush=True)
try:
    ant.build(force=True)
    ant.delete_results()
    ant.set_params({k: float(v) for k, v in NOMINAL.items()})
    ant.rebuild()
    # apply GPU switch AFTER rebuild
    ant.exec_vba('Solver.HardwareAcceleration True')
    print('applied HardwareAcceleration True', flush=True)
    t0 = time.time()
    try:
        ok = ant.model3d.run_solver(timeout=600.0)
        print('run_solver returned', ok, 'in %.1fs' % (time.time() - t0), flush=True)
    except Exception as e:
        print('run_solver EXC', repr(str(e))[:400], flush=True)
    logdir = os.path.join(os.path.dirname(P), 'gpu_probe2', 'Result')
    out = os.path.join(logdir, 'output.txt')
    if os.path.exists(out):
        txt = open(out, encoding='utf-8', errors='replace').read()
        for key in ('GPU', 'CUDA', 'Hardware Accelerator', 'threads used', 'ERROR'):
            hits = [ln.strip() for ln in txt.splitlines() if key in ln]
            print('LOG', key, hits[:8], flush=True)
    for name in ('PP-GPU.log', 'Model.log'):
        fp = os.path.join(logdir, name)
        if os.path.exists(fp):
            print('---', name, '---', flush=True)
            print(open(fp, encoding='utf-8', errors='replace').read()[:1200], flush=True)
finally:
    ant.close()
    print('closed', flush=True)
