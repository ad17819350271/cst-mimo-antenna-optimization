# -*- coding: utf-8 -*-
"""Read-only state probe for CST 2026 via cst.interface."""
import sys, os, time
LIB = r'D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries'
if LIB not in sys.path:
    sys.path.insert(0, LIB)
import cst.interface as ci
try:
    import cst.results as cr
    print('cst.results import OK', cr.__file__)
except Exception as exc:
    print('cst.results import FAIL', repr(exc))

print('running DEs:', ci.running_design_environments())
de = ci.DesignEnvironment.connect_to_any_or_new()
print('pid:', de.pid(), 'ver:', de.version().splitlines()[0])
p = de.active_project()
print('active project:', p.filename() if p else None)
if p:
    for m in (p.get_messages() or [])[-10:]:
        print('MSG', m.get('type'), str(m.get('text'))[:300])
    m = p.model3d
    try:
        print('solver running:', m.is_solver_running())
    except Exception as exc:
        print('is_solver_running err', exc)
    try:
        for i in range(m.GetNumberOfParameters()):
            print('PARAM', m.GetParameterName(i), '=', m.GetParameterNValue(i))
    except Exception as exc:
        print('param read err', exc)
