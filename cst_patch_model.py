# -*- coding: utf-8 -*-
"""Parametric inset-fed rectangular microstrip patch antenna for CST Studio Suite 2026.

Responsibilities
----------------
* Build a fully parametric CST MWS project (``.cst``):
    - FR-4 substrate ``Substrate``, PEC ground ``Ground``, PEC patch ``Patch``,
      inset notches ``Notch_left``/``Notch_right``, 50-ohm microstrip feed ``Feed``
    - all geometry is driven by the CST Parameter List (``patch_W``, ``patch_L``,
      ``inset``, ``feed_w``, ``notch_g`` ...)
    - wave-guide port 1 on the feed end face (``ymin``), hexahedral TD solver,
      expanded-open boundaries, farfield monitor at ``f_mon``.
* Expose ``evaluate(params) -> dict`` used by the optimizer: writes parameters,
  deletes stale results, rebuilds history, solves, reads S11 from cst.results.
* Provide a small CLI for build / solve / single evaluation.

Usage (Python 3.12, CST 2026 library on sys.path inside this module):
    python cst_patch_model.py build  [--project patch_antenna.cst]
    python cst_patch_model.py eval   [--project patch_antenna.cst]
    python cst_patch_model.py report [--project patch_antenna.cst]

The module only drives CST through the official ``cst.interface`` / ``cst.results``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

CST_LIB = r"D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries"
if CST_LIB not in sys.path:
    sys.path.insert(0, CST_LIB)

import numpy as np  # noqa: E402

import cst.interface as ci  # noqa: E402
import cst.results as cr  # noqa: E402

# ---------------------------------------------------------------------------
# Design constants (fixed technology, not optimization variables)
# ---------------------------------------------------------------------------
ER = 4.4            # FR-4 relative permittivity
TAN_D = 0.02        # FR-4 loss tangent
SUB_H = 1.6         # substrate height (mm)
METAL_T = 0.035     # copper thickness (mm)
F_MIN = 1.70        # solver sweep start (GHz)
F_MAX = 3.20        # solver sweep end (GHz)
F_MON = 2.45        # farfield monitor frequency (GHz)

# Optimisation variables: name -> (lower, upper) in mm
BOUNDS: dict[str, tuple[float, float]] = {
    "patch_W": (30.0, 46.0),
    "patch_L": (22.0, 36.0),
    "inset": (4.0, 16.0),
    "feed_w": (2.0, 5.0),
    "notch_g": (0.4, 2.0),
}

# Nominal values computed with the antenna-optimization skill (Balanis /
# Hammerstad-Jensen sizing) for 2.45 GHz, FR-4 h=1.6 mm, inset feed.
NOMINAL = {
    "patch_W": 37.2343,
    "patch_L": 28.8093,
    "inset": 10.6869,
    "feed_w": 3.2,
    "notch_g": 1.0,
}

GROUND_X = 74.4685   # mm (fixed)
GROUND_Y = 57.6186   # mm (fixed)

# Target band for the optimizer objective: 2.40-2.50 GHz (ISM 2.45 band)
BAND_LOW = 2.40
BAND_HIGH = 2.50

PARAM_ORDER = list(BOUNDS.keys())


# ---------------------------------------------------------------------------
# VBA snippets (verified syntax: CST Studio Suite 2026.1)
# ---------------------------------------------------------------------------
def _f(x: float) -> str:
    return ("%.6g" % float(x))


def vba_units() -> str:
    return (
        "With Units\n"
        ' .SetUnit "Length", "mm"\n'
        ' .SetUnit "Frequency", "GHz"\n'
        ' .SetUnit "Time", "ns"\n'
        "End With"
    )


def vba_store_params(values: dict[str, float]) -> str:
    lines = []
    for name in PARAM_ORDER:
        lines.append('StoreParameter "%s", "%s"' % (name, _f(values[name])))
    for name, value in (("sub_h", SUB_H), ("metal_t", METAL_T), ("gnd_x", GROUND_X),
                        ("gnd_y", GROUND_Y), ("eps_r", ER), ("tan_d", TAN_D),
                        ("fmin_GHz", F_MIN), ("fmax_GHz", F_MAX), ("f_mon", F_MON)):
        lines.append('StoreParameter "%s", "%s"' % (name, _f(value)))
    return "\n".join(lines)


def vba_material() -> str:
    return (
        "With Material\n"
        " .Reset\n"
        ' .Name "FR4_Lossy"\n'
        ' .Type "Normal"\n'
        ' .Epsilon "%s"\n'
        ' .Mu "1.0"\n'
        ' .TanD "%s"\n'
        ' .TanDGiven "True"\n'
        ' .TanDModel "ConstTanD"\n'
        " .Colour 0.2, 0.55, 0.3\n"
        " .Wireframe \"False\"\n"
        ' .Transparency "0.35"\n'
        " .Create\n"
        "End With" % (_f(ER), _f(TAN_D))
    )


def _brick(name: str, xr, yr, zr, material: str = "PEC", component: str = "Antenna") -> str:
    return (
        "With Brick\n"
        " .Reset\n"
        ' .Name "%s"\n'
        ' .Component "%s"\n'
        ' .Material "%s"\n'
        ' .Xrange "%s", "%s"\n'
        ' .Yrange "%s", "%s"\n'
        ' .Zrange "%s", "%s"\n'
        " .Create\n"
        "End With" % (name, component, material, xr[0], xr[1], yr[0], yr[1], zr[0], zr[1])
    )


def vba_steps() -> list[tuple[str, str]]:
    """Ordered modelling history for the parametric patch antenna."""
    steps: list[tuple[str, str]] = []
    steps.append(("units", vba_units()))
    steps.append(("material_substrate", vba_material()))
    steps.append(("brick_ground", _brick(
        "Ground", ("-gnd_x/2", "gnd_x/2"), ("-gnd_y/2", "gnd_y/2"), ("-metal_t", "0"))))
    steps.append(("brick_substrate", _brick(
        "Substrate", ("-gnd_x/2", "gnd_x/2"), ("-gnd_y/2", "gnd_y/2"), ("0", "sub_h"),
        material="FR4_Lossy")))
    steps.append(("brick_patch", _brick(
        "Patch", ("-patch_W/2", "patch_W/2"), ("-patch_L/2", "patch_L/2"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_left", _brick(
        "Notch_left", ("-feed_w/2-notch_g", "-feed_w/2"),
        ("-patch_L/2-metal_t", "-patch_L/2+inset"), ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_right", _brick(
        "Notch_right", ("feed_w/2", "feed_w/2+notch_g"),
        ("-patch_L/2-metal_t", "-patch_L/2+inset"), ("sub_h", "sub_h+metal_t"))))
    steps.append(("boolean_inset_notches", (
        'Solid.Subtract "Antenna:Patch", "Antenna:Notch_left"\n'
        'Solid.Subtract "Antenna:Patch", "Antenna:Notch_right"')))

    # Port aperture: fixed numeric box that encloses the microstrip mode for any
    # feed_w in BOUNDS (x half-width 13.5 mm covers feed_w up to 5 mm, z up to 9 mm).
    steps.append(("brick_feed", _brick(
        "Feed", ("-feed_w/2", "feed_w/2"), ("-gnd_y/2", "-patch_L/2+inset"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("port_waveguide_1", (
        "With Port\n"
        " .Reset\n"
        ' .PortNumber "1"\n'
        ' .NumberOfModes "1"\n'
        ' .AdjustPolarization "False"\n'
        ' .PolarizationAngle "0.0"\n'
        ' .ReferencePlaneDistance "0"\n'
        ' .TextSize "50"\n'
        ' .Coordinates "Free"\n'
        ' .Orientation "ymin"\n'
        ' .PortOnBound "False"\n'
        ' .ClipPickedPortToBound "False"\n'
        ' .Xrange "-13.5", "13.5"\n'
        ' .Yrange "-gnd_y/2", "-gnd_y/2"\n'
        ' .Zrange "-metal_t", "9.0"\n'
        " .Create\n"
        "End With")))
    steps.append(("frequency_range", (
        "With Solver\n"
        ' .FrequencyRange "1.70", "3.20"\n'
        "End With")))
    steps.append(("boundaries", (
        'Boundary.Xmin "expanded open"\n'
        'Boundary.Xmax "expanded open"\n'
        'Boundary.Ymin "expanded open"\n'
        'Boundary.Ymax "expanded open"\n'
        'Boundary.Zmin "expanded open"\n'
        'Boundary.Zmax "expanded open"')))
    steps.append(("mesh_hex", (
        "With MeshSettings\n"
        ' .SetMeshType "Hex"\n'
        ' .Set "StepsPerWaveNear", "10"\n'
        ' .Set "StepsPerWaveFar", "10"\n'
        ' .Set "StepsPerBoxNear", "5"\n'
        ' .Set "StepsPerBoxFar", "5"\n'
        "End With\n"
        "With Mesh\n"
        ' .RatioLimit "20"\n'
        "End With")))
    steps.append(("monitor_farfield", (
        "With Monitor\n"
        " .Reset\n"
        ' .Name "farfield (f=2.45)"\n'
        ' .Domain "Frequency"\n'
        ' .FieldType "Farfield"\n'
        ' .Frequency "2.45"\n'
        ' .ExportFarfieldSource "False"\n'
        " .Create\n"
        "End With")))
    steps.append(("solver_td", (
        "With Solver\n"
        ' .CalculationType "TD-S"\n'
        ' .StimulationPort "All"\n'
        ' .StimulationMode "All"\n'
        ' .SteadyStateLimit "-30"\n'
        ' .MeshAdaption "False"\n'
        ' .StimulationType "Gaussian"\n'
        ' .AutoNormImpedance "False"\n'
        ' .NormingImpedance "50"\n'
        "End With")))
    return steps


# ---------------------------------------------------------------------------
# CST interface wrapper
# ---------------------------------------------------------------------------
class CstPatchAntenna:
    """Owns one DesignEnvironment + one CST project."""

    def __init__(self, project_path: str, timeout_s: float = 30.0):
        self.project_path = os.path.abspath(project_path)
        self.timeout_s = timeout_s
        self.de = None
        self.prj = None
        self.model3d = None

    # -- lifecycle ---------------------------------------------------------
    def clean(self):
        """Delete the project file and its side folder. Call only while no DE holds them."""
        import shutil
        import subprocess
        if os.path.exists(self.project_path):
            try:
                os.remove(self.project_path)
            except OSError:
                pass
        project_dir = os.path.splitext(self.project_path)[0]
        if os.path.isdir(project_dir):
            try:
                shutil.rmtree(project_dir)
            except OSError:
                # A slow-settling CST helper process can keep a handle for a
                # few seconds; retry briefly before giving up.
                for _ in range(10):
                    time.sleep(1.0)
                    try:
                        shutil.rmtree(project_dir)
                        break
                    except OSError:
                        continue
                if os.path.isdir(project_dir):
                    subprocess.run(["cmd", "/c", "rd", "/s", "/q", project_dir],
                                   check=False, capture_output=True)

    def open_existing(self):
        """Open an already-built project in this DE (for resuming a solve loop)."""
        self.prj = self.de.open_project(self.project_path)
        self.model3d = self.prj.model3d
        return self.prj

    def open(self, new_de: bool = True):
        if new_de:
            self.de = ci.DesignEnvironment.new()
        else:
            self.de = ci.DesignEnvironment.connect_to_any_or_new()
        self.de.set_quiet_mode(True)
        return self.de

    def close(self):
        if self.de is not None:
            try:
                self.de.close()
            except Exception:
                pass
            self.de = None
            self.prj = None
            self.model3d = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # -- low level ---------------------------------------------------------
    def _check_messages(self, since: int, label: str):
        msgs = self.prj.get_messages() or []
        new = msgs[since:]
        errs = [m for m in new if str(m.get("type", "")).upper() == "ERROR"]
        if errs:
            text = "; ".join(str(e.get("text", "")) for e in errs)
            raise RuntimeError("CST ERROR in '%s': %s" % (label, text[:800]))

    def add_history(self, label: str, code: str):
        before = len(self.prj.get_messages() or [])
        self.model3d.add_to_history(label, code)
        self._check_messages(before, label)

    def exec_vba(self, code: str):
        """Execute VBA outside history (Sub Main body) without recording it."""
        if not code.lstrip().upper().startswith("SUB MAIN"):
            code = "Sub Main()\n" + code + "\nEnd Sub\n"
        execute = getattr(self.model3d, "_execute_vba_code")
        execute(code, timeout=self.timeout_s)

    # -- public API --------------------------------------------------------
    def build(self, params: dict[str, float] | None = None, save: bool = True, force: bool = False):
        """Create a new project and write its modelling history.

        With ``force=True`` an existing project (file + side folder) is deleted
        first.  Without it an existing project file is an error: use
        :meth:`open_existing` to resume working on an already-built project.
        """
        if self.prj is None:
            if os.path.exists(self.project_path) or os.path.isdir(os.path.splitext(self.project_path)[0]):
                if not force:
                    raise RuntimeError(
                        "%s already exists; pass force=True or use open_existing()" % self.project_path)
                self.clean()
            self.prj = self.de.new_mws()
            self.model3d = self.prj.model3d
            os.makedirs(os.path.dirname(self.project_path), exist_ok=True)
            self.prj.save(self.project_path, False)
        p = dict(NOMINAL)
        if params:
            p.update(params)
        self.exec_vba(vba_store_params(p))
        for label, code in vba_steps():
            self.add_history(label, code)
        if save:
            self.save()
        return p

    def save(self):
        self.prj.save(self.project_path, True)

    def set_params(self, params: dict[str, float]):
        lines = ['StoreParameter "%s", "%s"' % (k, _f(v)) for k, v in params.items()]
        self.exec_vba("\n".join(lines))

    def rebuild(self):
        self.model3d.full_history_rebuild(timeout=max(60.0, self.timeout_s))

    def delete_results(self):
        self.exec_vba("DeleteResults")

    def solve(self, timeout_s: float = 600.0, use_gpu: bool = True):
        """Run the TD solver.  ``Solver.HardwareAcceleration True`` must be
        (re)applied after every history rebuild: the rebuild resets solver
        settings, which is why the earlier CPU-only runs showed
        '[Matrixcalc GPU acceleration: off (by user)]'."""
        if use_gpu:
            self.exec_vba("Solver.HardwareAcceleration True")
        t0 = time.time()
        try:
            res = self.model3d.run_solver(timeout=timeout_s)
        except TypeError:
            res = self.model3d.run_solver()
        return {"ok": bool(res) if res is not None else True, "elapsed_s": round(time.time() - t0, 2),
                "gpu_requested": bool(use_gpu)}

    def _gpu_active_in_last_log(self) -> bool:
        """True when the latest solve's logs show GPU acceleration was active.

        The solver writes ``Result/MCalc.log`` and ``Result/PP-GPU.log`` during
        the run; ``output.txt`` is only produced at finalization.
        """
        result_dir = os.path.join(os.path.splitext(self.project_path)[0], "Result")
        checks = (
            (os.path.join(result_dir, "MCalc.log"),
             ("[Matrixcalc GPU acceleration: on", "Acceleration mode: GPU")),
            (os.path.join(result_dir, "output.txt"),
             ("GPU acceleration: on", "CUDA GPU solver used")),
        )
        for path, needles in checks:
            try:
                txt = open(path, "r", encoding="utf-8", errors="replace").read()[-4000:]
            except OSError:
                continue
            if any(n in txt for n in needles):
                return True
        return False

    # -- results -----------------------------------------------------------
    def read_s11(self) -> dict:
        self.save()
        pf = cr.ProjectFile(self.project_path, allow_interactive=True)
        rm = pf.get_3d()
        item = rm.get_result_item(r"1D Results\S-Parameters\S1,1")
        f = np.asarray([float(v) for v in item.get_xdata()], dtype=float)
        z = np.asarray([complex(v) for v in item.get_ydata()], dtype=complex)
        db = 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))
        return {"freq_ghz": f, "s11": z, "s11_db": db}

    def evaluate(self, params: dict[str, float] | None = None, timeout_s: float = 600.0) -> dict:
        """Evaluate one design point: update parameters -> rebuild -> solve -> read S11."""
        t0 = time.time()
        p = dict(NOMINAL)
        if params:
            p.update(params)
        self.delete_results()
        self.set_params({k: float(v) for k, v in p.items()})
        self.rebuild()
        solved = self.solve(timeout_s=timeout_s)
        data = self.read_s11()
        f = data["freq_ghz"]
        db = data["s11_db"]
        band = (f >= BAND_LOW) & (f <= BAND_HIGH)
        if not np.any(band):
            raise RuntimeError("no S11 samples inside %.2f-%.2f GHz" % (BAND_LOW, BAND_HIGH))
        fb = f[band]
        db_b = db[band]
        i_min = int(np.argmin(db))
        db_min = float(db[i_min])
        f_min = float(f[i_min])
        # -10 dB continuous bandwidth around the global minimum
        below = np.where(db <= -10.0)[0]
        bw_low = bw_high = None
        if len(below) > 0:
            idx = int(np.argmin(np.abs(below - i_min)))
            i = int(below[idx])
            j = i
            while j - 1 >= 0 and db[j - 1] <= -10.0:
                j -= 1
            k = i
            while k + 1 < len(db) and db[k + 1] <= -10.0:
                k += 1
            bw_low = float(f[j])
            bw_high = float(f[k])
        metrics = {
            "s11_min_db": db_min,
            "f_at_min_ghz": f_min,
            "band_max_s11_db": float(np.max(db_b)),
            "band_mean_s11_db": float(np.mean(db_b)),
            "bw10_low_ghz": bw_low,
            "bw10_high_ghz": bw_high,
            "bw10_mhz": (bw_high - bw_low) * 1000.0 if bw_low is not None else 0.0,
            "n_points": int(len(f)),
        }
        # Single objective (minimise): worst reflection inside target band plus
        # a light average term to keep the whole band low.  < -10 dB is matched.
        objective = float(np.max(db_b)) + 0.20 * float(np.mean(db_b))
        return {
            "params": p,
            "objective": objective,
            "metrics": metrics,
            "elapsed_s": round(time.time() - t0, 2),
            "solver": solved,
            "gpu_active": self._gpu_active_in_last_log(),
        }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
DEFAULT_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "patch_antenna.cst")


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description="Parametric microstrip patch antenna (CST 2026)")
    ap.add_argument("cmd", choices=["build", "eval", "report"])
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--set", action="append", default=[], help="name=value override")
    args = ap.parse_args(argv)

    over = {}
    for s in args.set:
        k, v = s.split("=", 1)
        over[k] = float(v)

    with CstPatchAntenna(args.project) as ant:
        ant.open()
        ant.build(over)
        if args.cmd == "build":
            n = ant.model3d.GetNumberOfParameters()
            names = [ant.model3d.GetParameterName(i) for i in range(n)]
            _print_json({"built": args.project, "parameters": names[:30]})
        elif args.cmd == "eval":
            out = ant.evaluate(over, timeout_s=args.timeout)
            out.pop("s11_db", None)
            _print_json(out)
        elif args.cmd == "report":
            data = ant.read_s11() if os.path.exists(args.project) else None
            _print_json({"project": args.project, "has_s11": bool(data and len(data["freq_ghz"]))})


if __name__ == "__main__":
    main()
