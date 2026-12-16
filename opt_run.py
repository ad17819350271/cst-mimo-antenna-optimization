# -*- coding: utf-8 -*-
"""Evaluation + optimiser driver for the parametric CST patch antenna.

Usage:
    python opt_run.py --method de --n-eval 60 --popsize 10 --seed 42 [--project ...]

The script owns ONE CstPatchAntenna (fresh DesignEnvironment) for the whole run,
evaluates each candidate serially through the real CST full-wave solver and logs
every evaluation to ``<outdir>/<method>_log.jsonl`` via OptimizationRunner
(cache, resume, JSONL logging).  After the run it writes a summary JSON and
leaves the best design built & solved in the project for inspection.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np

from cst_patch_model import BOUNDS, NOMINAL, PARAM_ORDER, DEFAULT_PROJECT, CstPatchAntenna
from optlib.optimizer_adapter import OptimizationRunner


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="de", choices=["de", "pso", "ga", "cmaes"])
    ap.add_argument("--n-eval", type=int, default=60)
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--project", default=os.path.join(HERE, "patch_antenna.cst"))
    ap.add_argument("--log", default=os.path.join(HERE, "opt_log.jsonl"))
    ap.add_argument("--summary", default=os.path.join(HERE, "opt_summary.json"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--init-nominal", action="store_true",
                    help="seed DE initial population with the nominal design")
    args = ap.parse_args(argv)

    t_start = time.time()
    ant = CstPatchAntenna(args.project)
    de = ant.open(new_de=True)
    print("CST DE pid", de.pid(), flush=True)
    if args.resume and os.path.exists(args.project):
        ant.open_existing()
        print("opened existing project", args.project, flush=True)
    else:
        ant.build(force=True)

    def evaluate(params):
        last = None
        for attempt in range(3):
            try:
                res = ant.evaluate(params, timeout_s=args.timeout)
                break
            except Exception as exc:
                last = exc
                msg = str(exc)
                transient = ("License key check failed" in msg) or ("Terminated on unknown error" in msg)
                print("EVAL-ERROR attempt=%d transient=%s %s\n  %s" % (
                    attempt + 1, transient, json.dumps(params, ensure_ascii=False),
                    msg.replace("\n", " ")[:200]), flush=True)
                if not transient or attempt == 2:
                    raise
                time.sleep(2.0)
                try:
                    ant.delete_results()
                except Exception:
                    pass
                try:
                    ant.close()
                except Exception:
                    pass
                de2 = ant.open(new_de=True)
                print("  restarted CST DE pid", de2.pid(), flush=True)
                try:
                    ant.open_existing()
                except Exception:
                    ant.build(force=True)
                time.sleep(2.0)
        print("EVAL p=%s -> obj=%.4f s11min=%.2f dB @ %.4f GHz bandmax=%.2f dB gpu=%s [%.1fs]" % (
            json.dumps(params, ensure_ascii=False),
            res["objective"], res["metrics"]["s11_min_db"], res["metrics"]["f_at_min_ghz"],
            res["metrics"]["band_max_s11_db"], res.get("gpu_active"), res["elapsed_s"]), flush=True)
        return res

    runner = OptimizationRunner(
        evaluate, BOUNDS, args.log, seed=args.seed,
        round_digits=4, load_existing=args.resume,
    )
    print("log", args.log, "loaded_cache", runner.loaded_count, flush=True)

    init_X = None
    if args.init_nominal:
        init_X = np.asarray([[NOMINAL[k] for k in PARAM_ORDER]], dtype=float)

    summary = runner.run(
        method=args.method, n_eval=args.n_eval, popsize=args.popsize,
        seed=args.seed, init_X=init_X,
    )
    summary["total_wall_s"] = round(time.time() - t_start, 1)
    summary["project"] = args.project
    print("SUMMARY " + json.dumps(summary, ensure_ascii=False), flush=True)

    # Leave the best design built and solved in the project for inspection.
    best = runner.best_record()
    if best is not None:
        final = ant.evaluate(best.params, timeout_s=args.timeout)
        summary["final_check"] = final
        summary["best_params"] = best.params
        summary["best_objective"] = best.objective
        print("FINAL " + json.dumps(final, ensure_ascii=False), flush=True)

    with open(args.summary, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    ant.close()
    print("TOTAL %.1fs" % (time.time() - t_start), flush=True)


if __name__ == "__main__":
    main()
