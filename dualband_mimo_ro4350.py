# -*- coding: utf-8 -*-
"""Parametric dual-band orthogonal-polarization U-slot + DGS MIMO patch antenna for CST Studio Suite 2026.

Responsibilities
----------------
* Build a fully parametric CST MWS project (``.cst``):
    - PEC ground ``Ground`` with 3-brick dumbbell DGS slot subtracted
    - Rogers RO4350B substrate ``Substrate`` (``RO4350B``, eps_r=3.66, tan_d=0.0037 @ 2.95 GHz)
    - Element 1 (0 deg, Y-pol): ``Patch_1`` with inset notches, 3-brick U-slot,
      and 50-ohm microstrip ``Feed_1`` merged via ``Solid.Add``
    - Element 2 (90 deg, X-pol): ``Patch_2`` with inset notches, 3-brick U-slot,
      and 50-ohm microstrip ``Feed_2`` merged via ``Solid.Add``
    - All geometry driven by CST Parameter List expressions (16 design vars + constants)
    - Two waveguide ports: Port 1 on ``ymin``, Port 2 on ``xmax`` (``Coordinates "Free"``,
      ``PortOnBound "False"``), expanded-open boundaries, Hex TD solver,
      farfield monitors at 2.45 GHz and 3.5 GHz, GPU acceleration enabled.
* Expose ``evaluate(x) -> dict`` compatible with ``opt_run.py`` / ``OptimizationRunner``:
  pre-validates geometry -> deletes stale results -> updates parameters -> rebuilds
  -> re-applies GPU acceleration -> solves -> reads S1,1/S2,2/S2,1/S1,2 via ``cst.results``
  -> verifies GPU usage via ``Result/simulation_overview.json``.
* Provide a CLI for ``build`` / ``eval`` / ``report``.

Usage (Python 3.12, CST 2026 library on sys.path inside this module):
    python dualband_mimo_model.py build  [--project dualband_mimo.cst]
    python dualband_mimo_model.py eval   [--project dualband_mimo.cst]
    python dualband_mimo_model.py report [--project dualband_mimo.cst]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence

CST_LIB = r"D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries"
if CST_LIB not in sys.path:
    sys.path.insert(0, CST_LIB)

import numpy as np  # noqa: E402

import cst.interface as ci  # noqa: E402
import cst.results as cr  # noqa: E402

# ---------------------------------------------------------------------------
# Design constants (fixed technology, written to CST Parameter List)
# ---------------------------------------------------------------------------
ER = 3.66            # Rogers RO4350B relative permittivity (option B)
TAN_D = 0.0037       # Rogers RO4350B loss tangent (5x lower than FR-4)
TAN_D_FREQ = 2.95    # loss tangent reference frequency (GHz)
SUB_H = 1.6          # substrate height (mm)
METAL_T = 0.035      # copper thickness (mm)
GROUND_X = 120.0     # ground / substrate X dimension (mm)
GROUND_Y = 70.0      # ground / substrate Y dimension (mm)

F_MIN = 1.80         # solver sweep start (GHz)
F_MAX = 4.50         # solver sweep end (GHz)
F_MON1 = 2.45        # farfield monitor 1 frequency (GHz)
F_MON2 = 3.85        # farfield monitor 2 frequency (GHz); Option A: inside B2 3.70-3.95

# Target operating bands (GHz): B1 (2.45 ISM), B2 (3.70-3.95, Option A retune)
B1_LOW = 2.40
B1_HIGH = 2.50
B2_LOW = 3.70
B2_HIGH = 3.95

# Optimisation variables (16): name -> (lower, upper) in mm, matching MODEL_DECISION.md §3.2
BOUNDS: dict[str, tuple[float, float]] = {
    "patch_W": (28.0, 42.0),
    "patch_L": (24.0, 33.0),
    "feed_w": (2.2, 4.2),
    "inset_1": (3.0, 12.5),
    "uslot_w": (10.0, 22.0),
    "uslot_l": (6.0, 16.0),
    "uslot_t": (0.6, 2.2),
    "elem_gap": (8.0, 24.0),
    "dgs_slot_l": (10.0, 34.0),
    "dgs_slot_w": (0.6, 3.0),
    "inset_2": (3.0, 12.5),
    "notch_g": (0.5, 2.0),
    "uslot_off": (-4.0, 5.0),
    "elem2_y_off": (-6.0, 6.0),
    "dgs_head_w": (3.0, 10.0),
    "dgs_head_l": (3.0, 10.0),
}

NOMINAL: dict[str, float] = {
    "patch_W": 34.0,
    "patch_L": 28.5,
    "feed_w": 3.05,
    "inset_1": 7.5,
    "uslot_w": 15.0,
    "uslot_l": 10.5,
    "uslot_t": 1.2,
    "elem_gap": 14.0,
    "dgs_slot_l": 22.0,
    "dgs_slot_w": 1.2,
    "inset_2": 7.5,
    "notch_g": 0.8,
    "uslot_off": 1.0,
    "elem2_y_off": 0.0,
    "dgs_head_w": 6.0,
    "dgs_head_l": 6.0,
}

PARAM_ORDER: list[str] = list(BOUNDS.keys())
CORE_PARAMS: list[str] = PARAM_ORDER[:10]
ADVANCED_PARAMS: list[str] = PARAM_ORDER[10:]


# ---------------------------------------------------------------------------
# Parameter & geometric feasibility helpers
# ---------------------------------------------------------------------------
def _f(x: float) -> str:
    return "%.6g" % float(x)


def calc_port_hw(feed_w: float) -> float:
    """Waveguide port half-width in mm: min(3 * feed_w + 4 * sub_h, 15.0)."""
    return min(3.0 * float(feed_w) + 4.0 * SUB_H, 15.0)


def coerce_params(x: Mapping[str, float] | Sequence[float] | np.ndarray | None) -> dict[str, float]:
    """Convert dict, 16-vector, 10-core-vector, or None into a validated 16-param dict."""
    p = dict(NOMINAL)
    if x is None:
        return p
    if isinstance(x, Mapping):
        unknown = set(x.keys()) - set(PARAM_ORDER)
        if unknown:
            raise KeyError("Unknown design parameters: %s" % sorted(unknown))
        for k, v in x.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError("Non-finite value for %s: %r" % (k, v))
            p[k] = fv
        return p
    if isinstance(x, (Sequence, np.ndarray)) and not isinstance(x, (str, bytes)):
        arr = [float(v) for v in x]
        if len(arr) == len(PARAM_ORDER):
            keys = PARAM_ORDER
        elif len(arr) == len(CORE_PARAMS):
            keys = CORE_PARAMS
        else:
            raise ValueError(
                "Expected vector of length %d or %d, got %d"
                % (len(PARAM_ORDER), len(CORE_PARAMS), len(arr))
            )
        for k, fv in zip(keys, arr):
            if not math.isfinite(fv):
                raise ValueError("Non-finite value for %s: %r" % (k, fv))
            p[k] = fv
        return p
    raise TypeError("Unsupported parameter container type: %s" % type(x).__name__)


def check_geometry(params: Mapping[str, float]) -> tuple[bool, list[str], float]:
    """Pre-check the 5 geometric safety rules (8 inequalities) before touching CST.

    Returns ``(geom_ok, violations, total_violation)``.
    """
    patch_W = float(params["patch_W"])
    patch_L = float(params["patch_L"])
    feed_w = float(params["feed_w"])
    inset_1 = float(params["inset_1"])
    inset_2 = float(params["inset_2"])
    notch_g = float(params["notch_g"])
    uslot_w = float(params["uslot_w"])
    uslot_l = float(params["uslot_l"])
    uslot_t = float(params["uslot_t"])
    elem_gap = float(params["elem_gap"])
    elem2_y_off = float(params["elem2_y_off"])
    dgs_head_w = float(params["dgs_head_w"])
    dgs_head_l = float(params["dgs_head_l"])
    dgs_slot_l = float(params["dgs_slot_l"])

    checks = [
        ("uslot_w <= patch_W - 3.0", uslot_w - (patch_W - 3.0)),
        ("uslot_l <= patch_L - max(inset_1, inset_2) - 2.5",
         uslot_l - (patch_L - max(inset_1, inset_2) - 2.5)),
        ("uslot_w >= 2*uslot_t + 2.0", (2.0 * uslot_t + 2.0) - uslot_w),
        ("feed_w + 2*notch_g <= patch_W - 4.0", (feed_w + 2.0 * notch_g) - (patch_W - 4.0)),
        ("elem_gap/2 + patch_W <= 54.0", (elem_gap / 2.0 + patch_W) - 54.0),
        ("|elem2_y_off| + patch_W/2 <= 29.0", (abs(elem2_y_off) + patch_W / 2.0) - 29.0),
        ("elem_gap >= dgs_head_w + 2.0", (dgs_head_w + 2.0) - elem_gap),
        ("dgs_slot_l + 2*dgs_head_l <= 58.0", (dgs_slot_l + 2.0 * dgs_head_l) - 58.0),
    ]
    violations: list[str] = []
    total_violation = 0.0
    for desc, excess in checks:
        if excess > 0.0:
            violations.append("%s (excess=%.4f mm)" % (desc, excess))
            total_violation += excess
    return (len(violations) == 0), violations, float(total_violation)


# ---------------------------------------------------------------------------
# VBA snippets (CST Studio Suite 2026.1, Brick + Solid.Subtract/Add only)
# ---------------------------------------------------------------------------
def vba_units() -> str:
    return (
        "With Units\n"
        ' .SetUnit "Length", "mm"\n'
        ' .SetUnit "Frequency", "GHz"\n'
        ' .SetUnit "Time", "ns"\n'
        "End With"
    )


def vba_store_params(values: Mapping[str, float]) -> str:
    lines = []
    for name in PARAM_ORDER:
        lines.append('StoreParameter "%s", "%s"' % (name, _f(values[name])))
    port_hw = calc_port_hw(values["feed_w"])
    lines.append('StoreParameter "port_hw", "%s"' % _f(port_hw))
    for name, value in (
        ("sub_h", SUB_H),
        ("metal_t", METAL_T),
        ("gnd_x", GROUND_X),
        ("gnd_y", GROUND_Y),
        ("eps_r", ER),
        ("tan_d", TAN_D),
        ("tan_d_freq", TAN_D_FREQ),
        ("fmin_GHz", F_MIN),
        ("fmax_GHz", F_MAX),
        ("f_mon1", F_MON1),
        ("f_mon2", F_MON2),
    ):
        lines.append('StoreParameter "%s", "%s"' % (name, _f(value)))
    return "\n".join(lines)


def vba_material() -> str:
    return (
        "With Material\n"
        " .Reset\n"
        ' .Name "RO4350B"\n'
        ' .Type "Normal"\n'
        ' .Epsilon "%s"\n'
        ' .Mu "1.0"\n'
        ' .TanD "%s"\n'
        ' .TanDGiven "True"\n'
        ' .TanDModel "ConstTanD"\n'
        ' .TanDFreq "%s"\n'
        " .Colour 0.2, 0.55, 0.3\n"
        ' .Wireframe "False"\n'
        ' .Transparency "0.35"\n'
        " .Create\n"
        "End With" % (_f(ER), _f(TAN_D), _f(TAN_D_FREQ))
    )


def _brick(
    name: str,
    xr: tuple[str, str],
    yr: tuple[str, str],
    zr: tuple[str, str],
    material: str = "PEC",
    component: str = "Antenna",
) -> str:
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


def _port_vba(
    port_num: int,
    orientation: str,
    xr: tuple[str, str],
    yr: tuple[str, str],
    zr: tuple[str, str],
) -> str:
    return (
        "With Port\n"
        " .Reset\n"
        ' .PortNumber "%d"\n'
        ' .NumberOfModes "1"\n'
        ' .AdjustPolarization "False"\n'
        ' .PolarizationAngle "0.0"\n'
        ' .ReferencePlaneDistance "0"\n'
        ' .TextSize "50"\n'
        ' .Coordinates "Free"\n'
        ' .Orientation "%s"\n'
        ' .PortOnBound "False"\n'
        ' .ClipPickedPortToBound "False"\n'
        ' .Xrange "%s", "%s"\n'
        ' .Yrange "%s", "%s"\n'
        ' .Zrange "%s", "%s"\n'
        " .Create\n"
        "End With" % (port_num, orientation, xr[0], xr[1], yr[0], yr[1], zr[0], zr[1])
    )


def _monitor_farfield_vba(name: str, freq_str: str) -> str:
    return (
        "With Monitor\n"
        " .Reset\n"
        ' .Name "%s"\n'
        ' .Domain "Frequency"\n'
        ' .FieldType "Farfield"\n'
        ' .Frequency "%s"\n'
        ' .ExportFarfieldSource "False"\n'
        " .Create\n"
        "End With" % (name, freq_str)
    )


def vba_steps() -> list[tuple[str, str]]:
    """Ordered modelling history for the dual-band U-slot + DGS MIMO antenna."""
    steps: list[tuple[str, str]] = []
    steps.append(("units", vba_units()))
    steps.append(("material_substrate", vba_material()))
    steps.append(("component_antenna", 'Component.New "Antenna"'))

    # 1. PEC ground plane and 3-brick dumbbell DGS slot (cuts Ground only)
    steps.append(("brick_ground", _brick(
        "Ground", ("-gnd_x/2", "gnd_x/2"), ("-gnd_y/2", "gnd_y/2"), ("-metal_t", "0"))))
    steps.append(("brick_dgs_slot", _brick(
        "DGS_slot",
        ("-dgs_slot_w/2", "dgs_slot_w/2"),
        ("-dgs_slot_l/2-dgs_head_l/2", "dgs_slot_l/2+dgs_head_l/2"),
        ("-metal_t", "0"))))
    steps.append(("brick_dgs_head_bot", _brick(
        "DGS_head_bot",
        ("-dgs_head_w/2", "dgs_head_w/2"),
        ("-dgs_slot_l/2-dgs_head_l", "-dgs_slot_l/2"),
        ("-metal_t", "0"))))
    steps.append(("brick_dgs_head_top", _brick(
        "DGS_head_top",
        ("-dgs_head_w/2", "dgs_head_w/2"),
        ("dgs_slot_l/2", "dgs_slot_l/2+dgs_head_l"),
        ("-metal_t", "0"))))
    steps.append(("boolean_dgs", (
        'Solid.Subtract "Antenna:Ground", "Antenna:DGS_slot"\n'
        'Solid.Subtract "Antenna:Ground", "Antenna:DGS_head_bot"\n'
        'Solid.Subtract "Antenna:Ground", "Antenna:DGS_head_top"')))

    # 2. Rogers RO4350B substrate
    steps.append(("brick_substrate", _brick(
        "Substrate", ("-gnd_x/2", "gnd_x/2"), ("-gnd_y/2", "gnd_y/2"), ("0", "sub_h"),
        material="RO4350B")))

    # 3. Element 1 (0 deg, Y-polarized, centered at cx1 = -elem_gap/2 - patch_W/2, cy1 = 0)
    cx1 = "-elem_gap/2-patch_W/2"
    steps.append(("brick_patch_1", _brick(
        "Patch_1", ("-elem_gap/2-patch_W", "-elem_gap/2"),
        ("-patch_L/2", "patch_L/2"), ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_1_L", _brick(
        "Notch_1_L",
        ("%s-feed_w/2-notch_g" % cx1, "%s-feed_w/2" % cx1),
        ("-patch_L/2-metal_t", "-patch_L/2+inset_1"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_1_R", _brick(
        "Notch_1_R",
        ("%s+feed_w/2" % cx1, "%s+feed_w/2+notch_g" % cx1),
        ("-patch_L/2-metal_t", "-patch_L/2+inset_1"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_1_bot", _brick(
        "Uslot_1_bot",
        ("%s-uslot_w/2" % cx1, "%s+uslot_w/2" % cx1),
        ("uslot_off-uslot_l/2", "uslot_off-uslot_l/2+uslot_t"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_1_L", _brick(
        "Uslot_1_L",
        ("%s-uslot_w/2" % cx1, "%s-uslot_w/2+uslot_t" % cx1),
        ("uslot_off-uslot_l/2+uslot_t/2", "uslot_off+uslot_l/2"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_1_R", _brick(
        "Uslot_1_R",
        ("%s+uslot_w/2-uslot_t" % cx1, "%s+uslot_w/2" % cx1),
        ("uslot_off-uslot_l/2+uslot_t/2", "uslot_off+uslot_l/2"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("boolean_patch_1_cuts", (
        'Solid.Subtract "Antenna:Patch_1", "Antenna:Notch_1_L"\n'
        'Solid.Subtract "Antenna:Patch_1", "Antenna:Notch_1_R"\n'
        'Solid.Subtract "Antenna:Patch_1", "Antenna:Uslot_1_bot"\n'
        'Solid.Subtract "Antenna:Patch_1", "Antenna:Uslot_1_L"\n'
        'Solid.Subtract "Antenna:Patch_1", "Antenna:Uslot_1_R"')))
    steps.append(("brick_feed_1", _brick(
        "Feed_1",
        ("%s-feed_w/2" % cx1, "%s+feed_w/2" % cx1),
        ("-gnd_y/2", "-patch_L/2+inset_1"),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("boolean_feed_1_add", 'Solid.Add "Antenna:Patch_1", "Antenna:Feed_1"'))

    # 4. Element 2 (90 deg rotated CCW, X-polarized, centered at cx2 = elem_gap/2 + patch_L/2, cy2 = elem2_y_off)
    cx2 = "elem_gap/2+patch_L/2"
    cy2 = "elem2_y_off"
    steps.append(("brick_patch_2", _brick(
        "Patch_2",
        ("elem_gap/2", "elem_gap/2+patch_L"),
        ("%s-patch_W/2" % cy2, "%s+patch_W/2" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_2_B", _brick(
        "Notch_2_B",
        ("elem_gap/2+patch_L-inset_2", "elem_gap/2+patch_L+metal_t"),
        ("%s-feed_w/2-notch_g" % cy2, "%s-feed_w/2" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_notch_2_T", _brick(
        "Notch_2_T",
        ("elem_gap/2+patch_L-inset_2", "elem_gap/2+patch_L+metal_t"),
        ("%s+feed_w/2" % cy2, "%s+feed_w/2+notch_g" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_2_bot", _brick(
        "Uslot_2_bot",
        ("%s-uslot_off+uslot_l/2-uslot_t" % cx2, "%s-uslot_off+uslot_l/2" % cx2),
        ("%s-uslot_w/2" % cy2, "%s+uslot_w/2" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_2_B", _brick(
        "Uslot_2_B",
        ("%s-uslot_off-uslot_l/2" % cx2, "%s-uslot_off+uslot_l/2-uslot_t/2" % cx2),
        ("%s-uslot_w/2" % cy2, "%s-uslot_w/2+uslot_t" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("brick_uslot_2_T", _brick(
        "Uslot_2_T",
        ("%s-uslot_off-uslot_l/2" % cx2, "%s-uslot_off+uslot_l/2-uslot_t/2" % cx2),
        ("%s+uslot_w/2-uslot_t" % cy2, "%s+uslot_w/2" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("boolean_patch_2_cuts", (
        'Solid.Subtract "Antenna:Patch_2", "Antenna:Notch_2_B"\n'
        'Solid.Subtract "Antenna:Patch_2", "Antenna:Notch_2_T"\n'
        'Solid.Subtract "Antenna:Patch_2", "Antenna:Uslot_2_bot"\n'
        'Solid.Subtract "Antenna:Patch_2", "Antenna:Uslot_2_B"\n'
        'Solid.Subtract "Antenna:Patch_2", "Antenna:Uslot_2_T"')))
    steps.append(("brick_feed_2", _brick(
        "Feed_2",
        ("elem_gap/2+patch_L-inset_2", "gnd_x/2"),
        ("%s-feed_w/2" % cy2, "%s+feed_w/2" % cy2),
        ("sub_h", "sub_h+metal_t"))))
    steps.append(("boolean_feed_2_add", 'Solid.Add "Antenna:Patch_2", "Antenna:Feed_2"'))

    # 5. Waveguide ports (Port 1 on ymin, Port 2 on xmax)
    steps.append(("port_waveguide_1", _port_vba(
        1,
        "ymin",
        ("%s-port_hw" % cx1, "%s+port_hw" % cx1),
        ("-gnd_y/2", "-gnd_y/2"),
        ("-metal_t", "sub_h+5*sub_h"),
    )))
    steps.append(("port_waveguide_2", _port_vba(
        2,
        "xmax",
        ("gnd_x/2", "gnd_x/2"),
        ("%s-port_hw" % cy2, "%s+port_hw" % cy2),
        ("-metal_t", "sub_h+5*sub_h"),
    )))

    # 6. Frequency range, boundaries, mesh, dual-band farfield monitors, TD solver
    steps.append(("frequency_range", (
        "With Solver\n"
        ' .FrequencyRange "1.80", "4.50"\n'
        "End With")))
    steps.append(("boundaries", (
        'Boundary.Xmin "expanded open"\n'
        'Boundary.Xmax "expanded open"\n'
        'Boundary.Ymin "expanded open"\n'
        'Boundary.Ymax "expanded open"\n'
        'Boundary.Zmin "expanded open"\n'
        'Boundary.Zmax "expanded open"\n'
        'Boundary.Xsymmetry "none"\n'
        'Boundary.Ysymmetry "none"\n'
        'Boundary.Zsymmetry "none"')))
    steps.append(("mesh_hex", (
        "With MeshSettings\n"
        ' .SetMeshType "Hex"\n'
        ' .Set "StepsPerWaveNear", "12"\n'
        ' .Set "StepsPerWaveFar", "12"\n'
        ' .Set "StepsPerBoxNear", "15"\n'
        ' .Set "StepsPerBoxFar", "5"\n'
        "End With\n"
        "With Mesh\n"
        ' .RatioLimit "15"\n'
        "End With")))
    steps.append(("monitor_farfield_245", _monitor_farfield_vba("farfield (f=2.45)", "2.45")))
    steps.append(("monitor_farfield_385", _monitor_farfield_vba("farfield (f=3.85)", "3.85")))
    steps.append(("solver_td", (
        "' AutoNormImpedance \"False\" normalizes S-parameters to each port's calculated\n"
        "' impedance (NormingImpedance \"50\" only applies when AutoNormImpedance=\"True\").\n"
        "With Solver\n"
        ' .CalculationType "TD-S"\n'
        ' .StimulationPort "All"\n'
        ' .StimulationMode "All"\n'
        ' .SteadyStateLimit "-40"\n'
        ' .MeshAdaption "False"\n'
        ' .StimulationType "Gaussian"\n'
        ' .AutoNormImpedance "False"\n'
        ' .NormingImpedance "50"\n'
        "End With")))
    return steps


# ---------------------------------------------------------------------------
# CST interface wrapper
# ---------------------------------------------------------------------------
class CstDualBandMimo:
    """Owns one DesignEnvironment + one CST project for the dual-band MIMO antenna."""

    def __init__(self, project_path: str, timeout_s: float = 30.0):
        self.project_path = os.path.abspath(project_path)
        self.timeout_s = timeout_s
        self.de = None
        self.prj = None
        self.model3d = None

    # -- lifecycle ---------------------------------------------------------
    def clean(self):
        """Delete the project file and its side folder. Call only while no DE holds them."""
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
                for _ in range(10):
                    time.sleep(1.0)
                    try:
                        shutil.rmtree(project_dir)
                        break
                    except OSError:
                        continue
                if os.path.isdir(project_dir):
                    subprocess.run(
                        ["cmd", "/c", "rd", "/s", "/q", project_dir],
                        check=False,
                        capture_output=True,
                    )

    def open(self, new_de: bool = True):
        if self.de is not None:
            return self.de
        if new_de:
            self.de = ci.DesignEnvironment.new()
        else:
            self.de = ci.DesignEnvironment.connect_to_any_or_new()
        self.de.set_quiet_mode(True)
        return self.de

    def open_existing(self):
        """Open an already-built project in this DE (for resuming a solve loop)."""
        if self.de is None:
            self.open()
        self.prj = self.de.open_project(self.project_path)
        self.model3d = self.prj.model3d
        return self.prj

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
        """Execute VBA outside history (Sub Main body) with message-diff error check."""
        if not code.lstrip().upper().startswith("SUB MAIN"):
            code = "Sub Main()\n" + code + "\nEnd Sub\n"
        execute = getattr(self.model3d, "_execute_vba_code")
        before = len(self.prj.get_messages() or []) if self.prj is not None else 0
        execute(code, timeout=self.timeout_s)
        if self.prj is not None:
            self._check_messages(before, "exec_vba")

    # -- public API --------------------------------------------------------
    def build(
        self,
        params: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        save: bool = True,
        force: bool = False,
        use_gpu: bool = True,
    ) -> dict[str, float]:
        """Create a new project and write its modelling history."""
        if self.de is None:
            self.open()
        p = coerce_params(params)
        if self.prj is None:
            if os.path.exists(self.project_path) or os.path.isdir(
                os.path.splitext(self.project_path)[0]
            ):
                if not force:
                    raise RuntimeError(
                        "%s already exists; pass force=True or use open_existing()"
                        % self.project_path
                    )
                self.clean()
            self.prj = self.de.new_mws()
            self.model3d = self.prj.model3d
            os.makedirs(os.path.dirname(self.project_path), exist_ok=True)
            self.prj.save(self.project_path, False)
        self.exec_vba(vba_store_params(p))
        for label, code in vba_steps():
            self.add_history(label, code)
        if use_gpu:
            self.exec_vba("Solver.HardwareAcceleration True")
        if save:
            self.save()
        return p

    def save(self):
        self.prj.save(self.project_path, True)

    def set_params(self, params: Mapping[str, float]):
        items = dict(params)
        if "feed_w" in items and "port_hw" not in items:
            items["port_hw"] = calc_port_hw(items["feed_w"])
        lines = ['StoreParameter "%s", "%s"' % (k, _f(v)) for k, v in items.items()]
        self.exec_vba("\n".join(lines))

    def rebuild(self):
        before = len(self.prj.get_messages() or [])
        try:
            self.model3d.full_history_rebuild(timeout=max(60.0, self.timeout_s))
        except TypeError:
            self.model3d.full_history_rebuild()
        self._check_messages(before, "full_history_rebuild")

    def delete_results(self):
        self.exec_vba("DeleteResults")

    def solve(self, timeout_s: float = 600.0, use_gpu: bool = True) -> dict:
        """Re-apply GPU acceleration after rebuild, then run the TD solver."""
        if use_gpu:
            self.exec_vba("Solver.HardwareAcceleration True")
        # 1D power-loss monitor is reset by full_history_rebuild; re-apply it
        # after rebuild (and before run_solver) so the power balance can be
        # verified at the farfield-monitor frequencies.
        self.exec_vba(
            "Solver.ActivatePowerLoss1DMonitor True\n"
            "Solver.UseFarFieldMonitorForPowerLoss1DMonitor True"
        )
        t0 = time.time()
        try:
            res = self.model3d.run_solver(timeout=timeout_s)
        except TypeError:
            res = self.model3d.run_solver()
        return {
            "ok": bool(res) if res is not None else True,
            "elapsed_s": round(time.time() - t0, 2),
            "gpu_requested": bool(use_gpu),
        }

    def _gpu_active_from_overview(self) -> bool:
        """True when Result/simulation_overview.json reports num_gpus > 0."""
        overview_path = os.path.join(
            os.path.splitext(self.project_path)[0], "Result", "simulation_overview.json"
        )
        try:
            with open(overview_path, "r", encoding="utf-8", errors="replace") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            return False
        runs = data.get("solver_runs_and_tasks", {}).get("solver_run")
        if isinstance(runs, list):
            if not runs:
                return False
            run = runs[-1]
        elif isinstance(runs, dict):
            run = runs
        else:
            return False
        hw = run.get("solver_hwacc_usage") or {}
        req = run.get("license_and_hardware_request") or {}
        # CST 2026 reports ``license_and_hardware_request.num_gpus=1`` for the
        # GPU-enabled solve while ``solver_hwacc_usage.num_gpus`` can be 0
        # (CUDA-explicit-core accounting).  Treat either positive value as GPU
        # active, then fall back to the solver log when both fields are zero.
        try:
            if int(hw.get("num_gpus", 0)) > 0 or int(req.get("num_gpus", 0)) > 0:
                return True
        except (TypeError, ValueError):
            pass
        result_dir = os.path.join(os.path.splitext(self.project_path)[0], "Result")
        for name in ("output.txt", "MCalc.log", "PP-GPU.log"):
            path = os.path.join(result_dir, name)
            try:
                text = open(path, "r", encoding="utf-8", errors="replace").read()
            except OSError:
                continue
            if any(k in text for k in (
                "1 CUDA GPU solver used", "Matrixcalc GPU acceleration: on",
                "Acceleration mode: GPU", "far field monitors are calculated on GPU",
            )):
                return True
        return False

    # -- results -----------------------------------------------------------
    def read_s_params(self) -> dict:
        """Read S1,1, S2,2, S2,1, S1,2 from cst.results."""
        if self.prj is not None:
            self.save()
        pf = cr.ProjectFile(self.project_path, allow_interactive=True)
        rm = pf.get_3d()
        curves: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        freq_ref = None
        for key, path in (
            ("s11", r"1D Results\S-Parameters\S1,1"),
            ("s22", r"1D Results\S-Parameters\S2,2"),
            ("s21", r"1D Results\S-Parameters\S2,1"),
            ("s12", r"1D Results\S-Parameters\S1,2"),
        ):
            item = rm.get_result_item(path)
            f = np.asarray([float(v) for v in item.get_xdata()], dtype=float)
            z = np.asarray([complex(v) for v in item.get_ydata()], dtype=complex)
            db = 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))
            if freq_ref is None:
                freq_ref = f
            curves[key] = (f, z, db)
        eff = {}
        for key, path in (
            ("rad_p1", r"1D Results\Efficiencies\Rad. Efficiency [1]"),
            ("rad_p2", r"1D Results\Efficiencies\Rad. Efficiency [2]"),
            ("tot_p1", r"1D Results\Efficiencies\Tot. Efficiency [1]"),
            ("tot_p2", r"1D Results\Efficiencies\Tot. Efficiency [2]"),
        ):
            try:
                it = rm.get_result_item(path)
                ef = np.asarray([float(v) for v in it.get_xdata()], dtype=float)
                ev = np.asarray([float(np.real(complex(v))) for v in it.get_ydata()], dtype=float)
                eff[key] = {"freq_ghz": ef, "value": ev}
            except Exception:
                eff[key] = None
        return {
            "freq_ghz": freq_ref,
            "s11": curves["s11"][1],
            "s11_db": curves["s11"][2],
            "s22": curves["s22"][1],
            "s22_db": curves["s22"][2],
            "s21": curves["s21"][1],
            "s21_db": curves["s21"][2],
            "s12": curves["s12"][1],
            "s12_db": curves["s12"][2],
            "efficiency": eff,
        }

    @staticmethod
    def _band_bw10_mhz(f: np.ndarray, db: np.ndarray, mask: np.ndarray) -> float:
        sub_idx = np.where(mask)[0]
        i_min = int(sub_idx[int(np.argmin(db[sub_idx]))])
        if db[i_min] > -10.0:
            return 0.0
        j = i_min
        while j - 1 >= 0 and db[j - 1] <= -10.0:
            j -= 1
        k = i_min
        while k + 1 < len(db) and db[k + 1] <= -10.0:
            k += 1
        return float((f[k] - f[j]) * 1000.0)

    def _compute_metrics(self, data: dict) -> dict:
        f = data["freq_ghz"]
        s11 = data["s11"]
        s22 = data["s22"]
        s21 = data["s21"]
        s12 = data["s12"]
        s11_db = data["s11_db"]
        s22_db = data["s22_db"]
        s21_db = data["s21_db"]
        s12_db = data["s12_db"]

        b1 = (f >= B1_LOW) & (f <= B1_HIGH)
        b2 = (f >= B2_LOW) & (f <= B2_HIGH)
        if not np.any(b1) or not np.any(b2):
            raise RuntimeError(
                "Missing S-parameter samples in B1 (%.2f-%.2f) or B2 (%.2f-%.2f) GHz"
                % (B1_LOW, B1_HIGH, B2_LOW, B2_HIGH)
            )

        # S-parameter ECC (Blanch et al.)
        num = np.abs(np.conj(s11) * s12 + np.conj(s21) * s22) ** 2
        den = (1.0 - np.abs(s11) ** 2 - np.abs(s21) ** 2) * (
            1.0 - np.abs(s22) ** 2 - np.abs(s12) ** 2
        )
        ecc_s = np.clip(num / np.maximum(den, 1e-12), 0.0, 1.0)

        b1_s11_max = float(np.max(s11_db[b1]))
        b1_s22_max = float(np.max(s22_db[b1]))
        b1_s21_max = float(np.max(s21_db[b1]))
        b1_s11_min = float(np.min(s11_db[b1]))
        b1_bw10 = self._band_bw10_mhz(f, s11_db, b1)
        b1_ecc_max = float(np.max(ecc_s[b1]))

        b2_s11_max = float(np.max(s11_db[b2]))
        b2_s22_max = float(np.max(s22_db[b2]))
        b2_s21_max = float(np.max(s21_db[b2]))
        b2_s11_min = float(np.min(s11_db[b2]))
        b2_bw10 = self._band_bw10_mhz(f, s11_db, b2)
        b2_ecc_max = float(np.max(ecc_s[b2]))

        reciprocity_err_db = float(np.max(np.abs(s21_db - s12_db)))
        reciprocity_max_linear = float(np.max(np.abs(s21 - s12)))

        match_b1 = max(b1_s11_max, b1_s22_max)
        match_b2 = max(b2_s11_max, b2_s22_max)
        iso_b1 = b1_s21_max
        iso_b2 = b2_s21_max
        ecc_pen = max(0.0, max(b1_ecc_max, b2_ecc_max) - 0.05) * 100.0

        # Efficiency curves are produced at the two farfield monitor
        # frequencies (2.45 and 3.5 GHz). They live inside B1/B2.
        eff_metrics = {}
        eff_data = data.get("efficiency") or {}
        for key in ("rad_p1", "rad_p2", "tot_p1", "tot_p2"):
            item = eff_data.get(key)
            if not item:
                continue
            for band_tag, lo, hi in (("b1", B1_LOW, B1_HIGH), ("b2", B2_LOW, B2_HIGH)):
                mask = (item["freq_ghz"] >= lo) & (item["freq_ghz"] <= hi)
                if np.any(mask):
                    eff_metrics["%s_%s" % (band_tag, key)] = float(np.mean(item["value"][mask]))
        rad_keys = ("b1_rad_p1", "b2_rad_p1", "b1_rad_p2", "b2_rad_p2")
        rad_vals = [eff_metrics[k] for k in rad_keys if k in eff_metrics]
        tot_vals = [eff_metrics[k] for k in ("b1_tot_p1", "b2_tot_p1", "b1_tot_p2", "b2_tot_p2") if k in eff_metrics]
        rad_eff_min_center = min(rad_vals) if rad_vals else None
        tot_eff_min_center = min(tot_vals) if tot_vals else None
        # Mean in-band reflection (dB): smooth companion to worst-case mask.
        b1_s11_mean = float(np.mean(s11_db[b1]))
        b1_s22_mean = float(np.mean(s22_db[b1]))
        b2_s11_mean = float(np.mean(s11_db[b2]))
        b2_s22_mean = float(np.mean(s22_db[b2]))

        metrics = {
            "b1_s11_max_db": b1_s11_max,
            "b1_s22_max_db": b1_s22_max,
            "b1_s21_max_db": b1_s21_max,
            "b1_s11_min_db": b1_s11_min,
            "b1_bw10_p1_mhz": b1_bw10,
            "b2_s11_max_db": b2_s11_max,
            "b2_s22_max_db": b2_s22_max,
            "b2_s21_max_db": b2_s21_max,
            "b2_s11_min_db": b2_s11_min,
            "b2_bw10_p1_mhz": b2_bw10,
            "b1_ecc_s_max": b1_ecc_max,
            "b2_ecc_s_max": b2_ecc_max,
            "b1_s11_mean_db": b1_s11_mean,
            "b1_s22_mean_db": b1_s22_mean,
            "b2_s11_mean_db": b2_s11_mean,
            "b2_s22_mean_db": b2_s22_mean,
            "efficiency": eff_metrics,
            "rad_eff_min_center": rad_eff_min_center,
            "tot_eff_min_center": tot_eff_min_center,
            "reciprocity_err_db": reciprocity_err_db,
            "reciprocity_max_linear": reciprocity_max_linear,
            "obj_terms": {
                "match_b1": match_b1,
                "match_b2": match_b2,
                "iso_b1": iso_b1,
                "iso_b2": iso_b2,
                "ecc_pen": ecc_pen,
            },
            "farfield": {
                "available": False,
                "b1_gain_p1_dbi": None,
                "b1_rad_eff_p1": None,
                "b1_ecc_3d": None,
                "b2_gain_p1_dbi": None,
                "b2_rad_eff_p1": None,
                "b2_ecc_3d": None,
            },
        }
        return metrics, reciprocity_max_linear

    def evaluate(
        self,
        x: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
        timeout_s: float = 600.0,
    ) -> dict:
        """Evaluate one design point: pre-check -> set_params -> rebuild -> solve -> read S-params."""
        t0 = time.time()
        p = coerce_params(x)
        geom_ok, geom_violations, geom_violation = check_geometry(p)
        board_area = GROUND_X * GROUND_Y

        if not geom_ok:
            constraints = [None, None, None, None, None, None, geom_violation, None]
            return {
                "params": p,
                "objective": 1000.0 + geom_violation,
                "feasible": False,
                "geom_ok": False,
                "geom_violations": geom_violations,
                "elapsed_s": round(time.time() - t0, 2),
                "gpu_active": False,
                "solver": {
                    "ok": False,
                    "elapsed_s": 0.0,
                    "reciprocity_err_db": None,
                    "n_freq_points": 0,
                },
                "metrics": {
                    "b1_s11_max_db": None,
                    "b1_s22_max_db": None,
                    "b1_s21_max_db": None,
                    "b1_s11_min_db": None,
                    "b1_bw10_p1_mhz": None,
                    "b2_s11_max_db": None,
                    "b2_s22_max_db": None,
                    "b2_s21_max_db": None,
                    "b2_s11_min_db": None,
                    "b2_bw10_p1_mhz": None,
                    "b1_ecc_s_max": None,
                    "b2_ecc_s_max": None,
                    "obj_terms": {
                        "match_b1": None,
                        "match_b2": None,
                        "iso_b1": None,
                        "iso_b2": None,
                        "ecc_pen": None,
                    },
                    "farfield": {
                        "available": False,
                        "b1_gain_p1_dbi": None,
                        "b1_rad_eff_p1": None,
                        "b1_ecc_3d": None,
                        "b2_gain_p1_dbi": None,
                        "b2_rad_eff_p1": None,
                        "b2_ecc_3d": None,
                    },
                },
                "objectives": [None, None, None, None, board_area],
                "constraints": constraints,
                "violation": geom_violation,
            }

        self.delete_results()
        self.set_params(p)
        self.rebuild()
        solved = self.solve(timeout_s=timeout_s)
        gpu_active = self._gpu_active_from_overview()
        data = self.read_s_params()
        metrics, reciprocity_max_linear = self._compute_metrics(data)

        terms = metrics["obj_terms"]
        match_b1 = terms["match_b1"]
        match_b2 = terms["match_b2"]
        iso_b1 = terms["iso_b1"]
        iso_b2 = terms["iso_b2"]
        ecc_pen = terms["ecc_pen"]

        # Scalar objective for single-objective optimizers (minimise; negative when well matched)
        worst_match = max(match_b1, match_b2)
        worst_iso = max(iso_b1, iso_b2)
        objective = (
            0.5 * (match_b1 + match_b2)
            + 0.5 * worst_match
            + 0.25 * max(0.0, worst_iso + 15.0)
            + 0.05 * worst_iso
            + ecc_pen
        )

        # 5-objective vector [f1, f2, f3, f4, f5] (f3/f4 require .ffs farfield export)
        rad_eff_min = metrics.get("rad_eff_min_center")
        objectives = [
            worst_match, worst_iso, None,
            (-rad_eff_min if rad_eff_min is not None else None),
            board_area,
        ]

        # Normalized constraints g_k <= 0 (g4, g5, g8 require farfield / power balance export)
        g1 = (match_b1 + 10.0) / 10.0
        g2 = (match_b2 + 10.0) / 10.0
        g3 = (worst_iso + 15.0) / 15.0
        g4 = ((0.70 - rad_eff_min) / 0.70) if rad_eff_min is not None else None
        g6 = (max(metrics["b1_ecc_s_max"], metrics["b2_ecc_s_max"]) - 0.05) / 0.05
        g7 = 0.0
        constraints = [g1, g2, g3, g4, None, g6, g7, None]
        violation = float(sum(max(0.0, g) for g in constraints if g is not None))
        feasible = bool(
            solved["ok"]
            and geom_ok
            and reciprocity_max_linear < 0.01
            and all(g <= 0.0 for g in constraints if g is not None)
        )

        return {
            "params": p,
            "objective": float(objective),
            "feasible": feasible,
            "geom_ok": True,
            "geom_violations": [],
            "elapsed_s": round(time.time() - t0, 2),
            "gpu_active": gpu_active,
            "solver": {
                "ok": bool(solved["ok"]),
                "elapsed_s": solved["elapsed_s"],
                "reciprocity_err_db": metrics["reciprocity_err_db"],
                "reciprocity_max_linear": reciprocity_max_linear,
                "n_freq_points": int(len(data["freq_ghz"])),
            },
            "metrics": metrics,
            "objectives": objectives,
            "constraints": constraints,
            "violation": violation,
        }


def evaluate(
    x: Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    project_path: str | None = None,
    timeout_s: float = 600.0,
) -> dict:
    """One-shot module-level evaluation helper (opens/builds project if needed)."""
    p = coerce_params(x)
    geom_ok, geom_violations, geom_violation = check_geometry(p)
    if not geom_ok:
        # Fast reject without launching CST
        dummy = CstDualBandMimo(project_path or DEFAULT_PROJECT)
        return dummy.evaluate(p, timeout_s=timeout_s)

    path = os.path.abspath(project_path or DEFAULT_PROJECT)
    with CstDualBandMimo(path) as ant:
        if os.path.exists(path):
            ant.open_existing()
        else:
            ant.build(p, force=True)
        return ant.evaluate(p, timeout_s=timeout_s)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
DEFAULT_PROJECT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dualband_mimo.cst")


def _print_json(obj):
    print(json.dumps(obj, ensure_ascii=False, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Parametric dual-band U-slot + DGS MIMO patch antenna (CST 2026)"
    )
    ap.add_argument("cmd", choices=["build", "eval", "report"])
    ap.add_argument("--project", default=DEFAULT_PROJECT)
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--set", action="append", default=[], help="name=value override")
    args = ap.parse_args(argv)

    over: dict[str, float] = {}
    for s in args.set:
        k, v = s.split("=", 1)
        over[k] = float(v)

    if args.cmd == "report":
        if not os.path.exists(args.project):
            _print_json({"project": args.project, "exists": False, "has_s_params": False})
            return
        ant = CstDualBandMimo(args.project)
        data = ant.read_s_params()
        metrics, reciprocity_max_linear = ant._compute_metrics(data)
        _print_json({
            "project": args.project,
            "exists": True,
            "has_s_params": True,
            "n_freq_points": int(len(data["freq_ghz"])),
            "reciprocity_err_db": metrics["reciprocity_err_db"],
            "reciprocity_max_linear": reciprocity_max_linear,
            "gpu_active": ant._gpu_active_from_overview(),
            "metrics": metrics,
        })
        return

    with CstDualBandMimo(args.project) as ant:
        if args.cmd == "build":
            p = coerce_params(over)
            geom_ok, geom_violations, _ = check_geometry(p)
            if not geom_ok:
                raise ValueError("Invalid geometry for build: %s" % "; ".join(geom_violations))
            ant.build(p, force=True)
            n = ant.model3d.GetNumberOfParameters()
            names = [ant.model3d.GetParameterName(i) for i in range(n)]
            _print_json({"built": args.project, "geom_ok": True, "parameters": names})
        elif args.cmd == "eval":
            p = coerce_params(over)
            geom_ok, _, _ = check_geometry(p)
            if geom_ok:
                if os.path.exists(args.project):
                    ant.open_existing()
                else:
                    ant.build(p, force=True)
            out = ant.evaluate(p, timeout_s=args.timeout)
            _print_json(out)


if __name__ == "__main__":
    main()
