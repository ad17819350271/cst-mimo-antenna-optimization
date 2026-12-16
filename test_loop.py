# -*- coding: utf-8 -*-
"""Two-point loop test: prove repeated evaluate() in one DE works and that
changing patch_L shifts resonance as expected (parameterisation is live)."""
import json, sys, time, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cst_patch_model import CstPatchAntenna, NOMINAL, BOUNDS, DEFAULT_PROJECT

PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "loop_test.cst")

with CstPatchAntenna(PROJECT) as ant:
    print("DE pid", ant.open().pid(), flush=True)
    ant.build()
    print("built", flush=True)
    p1 = dict(NOMINAL)
    r1 = ant.evaluate(p1)
    print("RUN1", json.dumps({"p": p1, "obj": r1["objective"], "m": r1["metrics"], "t": r1["elapsed_s"]}), flush=True)

    p2 = dict(NOMINAL)
    p2["patch_L"] = 31.5   # longer patch -> lower resonance frequency
    r2 = ant.evaluate(p2)
    print("RUN2", json.dumps({"p": p2, "obj": r2["objective"], "m": r2["metrics"], "t": r2["elapsed_s"]}), flush=True)

    # restore nominal with solved results for inspection
    r3 = ant.evaluate(dict(NOMINAL))
    print("RUN3", json.dumps({"p": NOMINAL, "obj": r3["objective"], "m": r3["metrics"], "t": r3["elapsed_s"]}), flush=True)
print("LEFT with", PROJECT)
