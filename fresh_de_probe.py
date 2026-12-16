# -*- coding: utf-8 -*-
"""Test: can a FRESH DesignEnvironment start and build+solve a trivial model?
Run in background; prints progress with flush. Closes its own DE when done.
"""
import sys, os, time
LIB = r'D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries'
if LIB not in sys.path:
    sys.path.insert(0, LIB)
import cst.interface as ci
import cst.results as cr

t0 = time.time()
print('starting fresh DE...', flush=True)
de = ci.DesignEnvironment.new()
print('fresh DE pid', de.pid(), 'ver', de.version().splitlines()[0], 'in %.1fs' % (time.time() - t0), flush=True)
try:
    de.set_quiet_mode(True)
except Exception as exc:
    print('set_quiet_mode err', exc, flush=True)

prj = de.new_mws()
print('project created', prj.filename(), flush=True)
vba_units = 'With Units\n .SetUnit "Length", "mm"\n .SetUnit "Frequency", "GHz"\nEnd With'
prj.modeler.add_to_history('units', vba_units)
print('messages after units:', prj.get_messages(), flush=True)

# Tiny model: PEC brick + plane wave + farfield monitor + TD solve (broadband RCS)
steps = [
    ('freq', 'With Solver\n .FrequencyRange "8", "12"\nEnd With'),
    ('brick', 'With Brick\n .Reset\n .Name "plate"\n .Component "component1"\n .Material "PEC"\n .Xrange "-15", "15"\n .Yrange "-15", "15"\n .Zrange "-0.5", "0.5"\n .Create\nEnd With'),
    ('bc', 'With Boundary\n .Xmin "expanded open"\n .Xmax "expanded open"\n .Ymin "expanded open"\n .Ymax "expanded open"\n .Zmin "expanded open"\n .Zmax "expanded open"\n .Xsymmetry "none"\n .Ysymmetry "none"\n .Zsymmetry "none"\nEnd With'),
    ('pw', 'With PlaneWave\n .Reset\n .Normal "0", "0", "-1"\n .EVector "1", "0", "0"\n .Polarization "Linear"\n .ReferenceFrequency "10"\n .PhaseDifference "0"\n .AxialRatio "1.0"\n .Store\nEnd With'),
    ('solver', 'With Solver\n .CalculationType "TD-S"\n .StimulationPort "All"\n .StimulationMode "All"\n .SteadyStateLimit "-30"\n .MeshAdaption "False"\n .StimulationType "Gaussian"\nEnd With'),
]
for h, c in steps:
    before = len(prj.get_messages() or [])
    prj.modeler.add_to_history(h, c)
    errs = [m for m in (prj.get_messages() or [])[before:] if m.get('type') == 'ERROR']
    print(h, 'errors:', [e.get('text', '')[:200] for e in errs], flush=True)

out = os.path.join(r'E:\dsh-data\cst-opt', 'fresh_de_probe.cst')
os.makedirs(os.path.dirname(out), exist_ok=True)
prj.save(out, True)
print('saved', flush=True)
t1 = time.time()
try:
    res = prj.modeler.run_solver()
    print('solver returned', res, 'in %.1fs' % (time.time() - t1), flush=True)
except Exception as exc:
    print('solver EXC', repr(exc), 'in %.1fs' % (time.time() - t1), flush=True)

try:
    pf = cr.ProjectFile(out, allow_interactive=True)
    rm = pf.get_3d()
    print('result items:', [str(x) for x in rm.get_tree_items()][:20], flush=True)
    try:
        item = rm.get_result_item(r'1D Results\Cross Sections\Total RCS [pw]')
        print('RCS y sample:', list(item.get_ydata())[:5], flush=True)
    except Exception as exc:
        print('rcs read err', repr(exc), flush=True)
except Exception as exc:
    print('results EXC', repr(exc), flush=True)

try:
    de.close()
    print('DE closed cleanly', flush=True)
except Exception as exc:
    print('close err', exc, flush=True)
print('DONE in %.1fs' % (time.time() - t0), flush=True)
