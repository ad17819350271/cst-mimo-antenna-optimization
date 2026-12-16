# -*- coding: utf-8 -*-
"""Probe CST 2026 solver GPU acceleration switches via cst.interface (VBA)."""
import sys, os, time
sys.path.insert(0, r'E:\dsh-data\cst-opt')
from cst_patch_model import CstPatchAntenna, NOMINAL

P = r'E:\dsh-data\cst-opt\gpu_probe.cst'
ant = CstPatchAntenna(P)
de = ant.open(new_de=True)
print('pid', de.pid(), flush=True)
try:
    ant.build(force=True)
    # probe: read solver properties / try HardwareAcceleration
    for code in [
        'ReportInformation "HWACCEL=" & CStr(Solver.HardwareAcceleration())',
        'Solver.HardwareAcceleration True',
    ]:
        try:
            ant.exec_vba(code)
            print('EXEC OK:', code, flush=True)
        except Exception as e:
            print('EXEC ERR:', code, '->', repr(str(e))[:300], flush=True)
    time.sleep(2)
    try:
        msgs = ant.prj.get_messages() or []
        for m in msgs[-8:]:
            print('MSG', str(m)[:300], flush=True)
    except Exception as e:
        print('msg read err', e, flush=True)
    # now solve once and check output
    r = ant.evaluate(dict(NOMINAL))
    print('EVAL', r['objective'], r['metrics']['s11_min_db'], r['elapsed_s'], flush=True)
    log = os.path.join(os.path.dirname(P), 'gpu_probe', 'Result', 'output.txt')
    txt = open(log, encoding='utf-8', errors='replace').read()
    for key in ('GPU', 'CUDA', 'Hardware Accelerator', 'threads used'):
        hits = [ln.strip() for ln in txt.splitlines() if key in ln]
        print('LOG', key, hits[:6], flush=True)
    for name in ('PP-GPU.log', 'Model.log'):
        fp = os.path.join(os.path.dirname(log), name)
        if os.path.exists(fp):
            print('---', name, '---', flush=True)
            print(open(fp, encoding='utf-8', errors='replace').read()[:1500], flush=True)
finally:
    ant.close()
    print('closed', flush=True)
