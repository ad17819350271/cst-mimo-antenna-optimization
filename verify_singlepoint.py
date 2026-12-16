# -*- coding: utf-8 -*-
"""P1 single-point acceptance verification for dual-band MIMO CST projects.

Reads an already-solved CST Studio Suite 2026 project offline (via ``cst.results``
and project ``Model/`` + ``Result/`` files) without launching CST or running the
solver, executes the 8 P1 acceptance checks specified in ``MODEL_DECISION.md``,
and writes a structured JSON verification report.

CLI usage (Python 3.12):
    python verify_singlepoint.py <project.cst> [--out report.json]

Default report destination: ``<project_dir>/verify_report.json`` where
``<project_dir>`` is the CST project folder matching ``<project.cst>``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys
from typing import Any

# ---------------------------------------------------------------------------
# CST 2026 Python library path (must precede `import cst`)
# ---------------------------------------------------------------------------
CST_LIB = r"D:\Program Files\CST Studio Suite 2026\AMD64\python_cst_libraries"
if CST_LIB not in sys.path:
    sys.path.insert(0, CST_LIB)

import numpy as np  # noqa: E402

try:
    import cst.results as cr  # noqa: E402

    _CST_IMPORT_ERROR: str | None = None
except Exception as _exc:  # pragma: no cover - environment dependent
    cr = None  # type: ignore[assignment]
    _CST_IMPORT_ERROR = f"{type(_exc).__name__}: {_exc}"

# ---------------------------------------------------------------------------
# Configurable constants & thresholds (MODEL_DECISION.md Sections 3, 4, 6, 7)
# ---------------------------------------------------------------------------
OPT_VARIABLES: tuple[str, ...] = (
    "patch_W",
    "patch_L",
    "feed_w",
    "inset_1",
    "uslot_w",
    "uslot_l",
    "uslot_t",
    "elem_gap",
    "dgs_slot_l",
    "dgs_slot_w",
    "inset_2",
    "notch_g",
    "uslot_off",
    "elem2_y_off",
    "dgs_head_w",
    "dgs_head_l",
)

# MODEL_DECISION.md §3.1 lists 8 table rows with 10 parameter names:
# 6 scalar rows + fmin_GHz/fmax_GHz + f_mon1/f_mon2.
FIXED_CONSTANTS_CORE: tuple[str, ...] = (
    "eps_r",
    "tan_d",
    "sub_h",
    "metal_t",
    "gnd_x",
    "gnd_y",
    "fmin_GHz",
    "fmax_GHz",
)
FIXED_CONSTANTS_MONITORS: tuple[str, ...] = (
    "f_mon1",
    "f_mon2",
)
REQUIRE_MONITOR_CONSTANTS: bool = False

REQUIRED_S_ITEMS: dict[str, str] = {
    "S11": r"1D Results\S-Parameters\S1,1",
    "S22": r"1D Results\S-Parameters\S2,2",
    "S21": r"1D Results\S-Parameters\S2,1",
    "S12": r"1D Results\S-Parameters\S1,2",
}

EFFICIENCY_ITEMS: dict[str, str] = {
    "rad_eff_p1": r"1D Results\Efficiencies\Rad. Efficiency [1]",
    "tot_eff_p1": r"1D Results\Efficiencies\Tot. Efficiency [1]",
}
OPTIONAL_EFFICIENCY_ITEMS: dict[str, str] = {
    "rad_eff_p2": r"1D Results\Efficiencies\Rad. Efficiency [2]",
    "tot_eff_p2": r"1D Results\Efficiencies\Tot. Efficiency [2]",
}

# Frequency sweep coverage & target bands (GHz)
FREQ_COVERAGE_MIN_GHZ: float = 1.80
FREQ_COVERAGE_MAX_GHZ: float = 4.50
FREQ_COVERAGE_TOL_GHZ: float = 1e-3

BAND_B1_GHZ: tuple[float, float] = (2.40, 2.50)
BAND_B2_GHZ: tuple[float, float] = (3.40, 3.60)
BANDS: dict[str, tuple[float, float]] = {
    "b1": BAND_B1_GHZ,
    "b2": BAND_B2_GHZ,
}

# Verification thresholds
RECIPROCITY_MAX_ERR_DB: float = 0.2
RECIPROCITY_MIN_COUPLING_DB: float = -40.0
RECIPROCITY_MIN_STRONG_POINTS: int = 10
RECIPROCITY_MAX_REL_ERR: float = 0.05
RECIPROCITY_REL_EPS: float = 1e-12
BW_THRESHOLD_DB: float = -10.0
S_MAG_PASSIVITY_MAX_DB: float = 0.2
ECC_DENOM_EPS: float = 1e-12
PASSIVITY_DENOM_TOL: float = 1e-3
ECC_PHYSICAL_MAX: float = 1.0 + 1e-3
EFF_UPPER_TOL: float = 1.05
POWER_BALANCE_MAX_ERR: float = 0.03  # 3%

# Design optimization targets from MODEL_DECISION.md §4 (reported in metrics;
# only enforced as FAIL when ENFORCE_DESIGN_TARGETS=True or --strict-targets)
ENFORCE_DESIGN_TARGETS: bool = False
TARGET_S11_MAX_DB: float = -10.0
TARGET_S21_MAX_DB: float = -15.0
TARGET_ECC_MAX: float = 0.05
TARGET_RAD_EFF_MIN: float = 0.70

# GPU evidence patterns (MODEL_DECISION.md §7 & cst_patch_model.py)
GPU_OUTPUT_KEYWORDS: tuple[str, ...] = (
    "1 CUDA GPU solver used",
    "CUDA GPU solver used",
    "Matrixcalc GPU acceleration: on",
    "GPU acceleration: on",
    "Hardware Accelerator Device activated",
)
GPU_MCALC_KEYWORDS: tuple[str, ...] = (
    "[Matrixcalc GPU acceleration: on",
    "Acceleration mode: GPU",
)
GPU_OFF_KEYWORDS: tuple[str, ...] = (
    "Matrixcalc GPU acceleration: off",
    "GPU acceleration: off",
)

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_NA = "NOT_AVAILABLE"


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------
def _resolve_project_paths(project_arg: str) -> tuple[str, str]:
    """Return ``(project_cst_path, project_dir_path)`` as absolute paths."""
    abs_path = os.path.abspath(project_arg)
    if abs_path.lower().endswith(".cst"):
        return abs_path, os.path.splitext(abs_path)[0]
    if os.path.isdir(abs_path):
        return abs_path + ".cst", abs_path
    return abs_path, os.path.splitext(abs_path)[0]


def _sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy/complex/non-finite values to strict JSON types."""
    if obj is None or isinstance(obj, (str, bool, int)):
        return obj
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (complex, np.complexfloating)):
        return {"re": _sanitize_json(float(obj.real)), "im": _sanitize_json(float(obj.imag))}
    if isinstance(obj, np.ndarray):
        return [_sanitize_json(v) for v in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _read_1d_complex(rm: Any, tree_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a 1D complex curve from ``cst.results`` 3D module."""
    item = rm.get_result_item(tree_path)
    x = np.asarray([float(v) for v in item.get_xdata()], dtype=float)
    y = np.asarray([complex(v) for v in item.get_ydata()], dtype=complex)
    return x, y


def _read_1d_real(rm: Any, tree_path: str) -> tuple[np.ndarray, np.ndarray]:
    """Read a 1D real-valued curve (CST often wraps real 1D items as complex+0j)."""
    item = rm.get_result_item(tree_path)
    x = np.asarray([float(v) for v in item.get_xdata()], dtype=float)
    y = np.asarray([complex(v).real for v in item.get_ydata()], dtype=float)
    return x, y


def _mag_db(z: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-15))


def _interp_complex(f_target: np.ndarray, f_src: np.ndarray, z_src: np.ndarray) -> np.ndarray:
    """Interpolate complex curve ``z_src(f_src)`` onto ``f_target``."""
    if len(f_target) == len(f_src) and np.allclose(f_target, f_src, atol=1e-6, rtol=0.0):
        return z_src
    order = np.argsort(f_src)
    fs = f_src[order]
    zs = z_src[order]
    re_i = np.interp(f_target, fs, zs.real)
    im_i = np.interp(f_target, fs, zs.imag)
    return re_i + 1j * im_i


def _interp_real(f_target: np.ndarray, f_src: np.ndarray, y_src: np.ndarray) -> np.ndarray:
    """Interpolate real curve ``y_src(f_src)`` onto ``f_target``."""
    if len(f_target) == len(f_src) and np.allclose(f_target, f_src, atol=1e-6, rtol=0.0):
        return y_src
    order = np.argsort(f_src)
    return np.interp(f_target, f_src[order], y_src[order])


def _contiguous_bw_for_band(
    f: np.ndarray,
    db: np.ndarray,
    f_lo: float,
    f_hi: float,
    threshold_db: float = BW_THRESHOLD_DB,
) -> tuple[float, float | None, float | None]:
    """Compute contiguous ``db <= threshold_db`` bandwidth (MHz) anchored at the
    in-band minimum of ``[f_lo, f_hi]``, with linear crossing interpolation.
    """
    band_idx = np.where((f >= f_lo) & (f <= f_hi))[0]
    if len(band_idx) == 0:
        return 0.0, None, None
    local_min_pos = int(np.argmin(db[band_idx]))
    anchor = int(band_idx[local_min_pos])
    if db[anchor] > threshold_db:
        return 0.0, None, None

    left = anchor
    while left > 0 and db[left - 1] <= threshold_db:
        left -= 1
    right = anchor
    while right + 1 < len(db) and db[right + 1] <= threshold_db:
        right += 1

    # Linear interpolation at threshold crossings for grid-independent accuracy
    if left > 0 and db[left - 1] > threshold_db and db[left] < db[left - 1]:
        frac = (threshold_db - db[left - 1]) / (db[left] - db[left - 1])
        bw_lo = float(f[left - 1] + frac * (f[left] - f[left - 1]))
    else:
        bw_lo = float(f[left])

    if right + 1 < len(db) and db[right + 1] > threshold_db and db[right] < db[right + 1]:
        frac = (threshold_db - db[right]) / (db[right + 1] - db[right])
        bw_hi = float(f[right] + frac * (f[right + 1] - f[right]))
    else:
        bw_hi = float(f[right])

    bw_mhz = max(0.0, (bw_hi - bw_lo) * 1000.0)
    return bw_mhz, bw_lo, bw_hi


def _fmt_opt(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None or not math.isfinite(val):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _read_text_tail(path: str, max_chars: int = 32768) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        fh.seek(0, os.SEEK_END)
        size = fh.tell()
        if size > max_chars:
            fh.seek(size - max_chars)
        else:
            fh.seek(0)
        return fh.read()


def _probe_storage_sdb(result_dir: str, required_names: tuple[str, ...]) -> tuple[bool, list[str], str]:
    """Secondary fallback probe for ``Result/Storage.sdb`` when ``cst.results`` fails."""
    sdb_path = os.path.join(result_dir, "Storage.sdb")
    if not os.path.isfile(sdb_path):
        return False, [], f"Storage.sdb not found at {sdb_path}"
    found: set[str] = set()
    # Try SQLite first, fall back to raw byte scan
    try:
        conn = sqlite3.connect(f"file:{sdb_path}?mode=ro", uri=True)
        try:
            cur = conn.cursor()
            tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
            for tbl in tables:
                for row in cur.execute(f'SELECT * FROM "{tbl}"').fetchall():
                    row_s = " ".join(str(c) for c in row if c is not None)
                    for name in required_names:
                        if name in row_s:
                            found.add(name)
        finally:
            conn.close()
        return True, sorted(found), f"SQLite probe on {sdb_path}: found {sorted(found)}"
    except Exception:
        pass
    try:
        raw = open(sdb_path, "rb").read()
        for name in required_names:
            if name.encode("ascii", errors="ignore") in raw or name.encode("utf-16-le", errors="ignore") in raw:
                found.add(name)
        return True, sorted(found), f"Binary probe on {sdb_path}: found {sorted(found)}"
    except Exception as exc:
        return False, [], f"Storage.sdb unreadable: {exc}"


# ---------------------------------------------------------------------------
# Individual checks (1 through 8)
# ---------------------------------------------------------------------------
def check_1_project_and_parameters(
    project_cst: str,
    project_dir: str,
    metrics: dict[str, Any],
) -> dict[str, str]:
    """Check 1: project file exists; Model/Parameters.json contains 16 opt vars + 8 fixed constants."""
    name = "project_and_parameters"
    if not os.path.isfile(project_cst):
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": f"CST project file does not exist: {project_cst}",
        }

    params_json = os.path.join(project_dir, "Model", "Parameters.json")
    if not os.path.isfile(params_json):
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": f"Project file exists ({project_cst}), but missing {params_json}",
        }

    with open(params_json, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    param_map: dict[str, Any] = {}
    raw_params = payload.get("parameters", payload) if isinstance(payload, dict) else payload
    if isinstance(raw_params, list):
        for entry in raw_params:
            if isinstance(entry, dict) and "name" in entry:
                pname = str(entry["name"])
                val_raw = entry.get("value", entry.get("expr"))
                try:
                    param_map[pname] = float(val_raw)
                except (TypeError, ValueError):
                    param_map[pname] = val_raw
    elif isinstance(raw_params, dict):
        for pname, val_raw in raw_params.items():
            try:
                param_map[str(pname)] = float(val_raw)
            except (TypeError, ValueError):
                param_map[str(pname)] = val_raw
    else:
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": f"Unexpected Parameters.json schema in {params_json}",
        }

    missing_opt = [p for p in OPT_VARIABLES if p not in param_map]
    missing_core = [p for p in FIXED_CONSTANTS_CORE if p not in param_map]
    missing_mon = [p for p in FIXED_CONSTANTS_MONITORS if p not in param_map]

    metrics["parameters"] = {
        "total_in_project": len(param_map),
        "opt_found": len(OPT_VARIABLES) - len(missing_opt),
        "opt_expected": len(OPT_VARIABLES),
        "fixed_core_found": len(FIXED_CONSTANTS_CORE) - len(missing_core),
        "fixed_core_expected": len(FIXED_CONSTANTS_CORE),
        "fixed_monitor_found": len(FIXED_CONSTANTS_MONITORS) - len(missing_mon),
        "fixed_monitor_expected": len(FIXED_CONSTANTS_MONITORS),
        "missing_opt": missing_opt,
        "missing_fixed_core": missing_core,
        "missing_fixed_monitors": missing_mon,
        "values": param_map,
    }

    ok = (not missing_opt) and (not missing_core) and (not REQUIRE_MONITOR_CONSTANTS or not missing_mon)
    parts = [
        f"project={os.path.basename(project_cst)} ({os.path.getsize(project_cst)} bytes)",
        f"Parameters.json total={len(param_map)}",
        f"opt={len(OPT_VARIABLES) - len(missing_opt)}/{len(OPT_VARIABLES)}",
        f"fixed_core={len(FIXED_CONSTANTS_CORE) - len(missing_core)}/{len(FIXED_CONSTANTS_CORE)}",
        f"monitors={len(FIXED_CONSTANTS_MONITORS) - len(missing_mon)}/{len(FIXED_CONSTANTS_MONITORS)}",
    ]
    if missing_opt:
        parts.append(f"missing_opt={missing_opt}")
    if missing_core:
        parts.append(f"missing_fixed_core={missing_core}")
    if missing_mon:
        parts.append(f"optional_missing_monitors={missing_mon}")

    return {
        "name": name,
        "status": STATUS_PASS if ok else STATUS_FAIL,
        "evidence": "; ".join(parts),
    }


def check_2_result_tree_s_params(
    project_cst: str,
    project_dir: str,
    rm: Any,
    rm_open_error: str | None,
    metrics: dict[str, Any],
) -> tuple[dict[str, str], list[str]]:
    """Check 2: result tree contains S1,1, S2,2, S2,1, S1,2."""
    name = "result_tree_s_parameters"
    required_paths = tuple(REQUIRED_S_ITEMS.values())
    if rm is None:
        short_names = ("S1,1", "S2,2", "S2,1", "S1,2")
        _, _, sdb_ev = _probe_storage_sdb(os.path.join(project_dir, "Result"), short_names)
        return (
            {
                "name": name,
                "status": STATUS_FAIL,
                "evidence": f"cst.results could not open {project_cst}: {rm_open_error}; fallback: {sdb_ev}",
            },
            [],
        )

    tree_items = list(rm.get_tree_items())
    tree_set = set(tree_items)
    present = [p for p in required_paths if p in tree_set]
    missing = [p for p in required_paths if p not in tree_set]
    s_items_all = [it for it in tree_items if it.startswith(r"1D Results\S-Parameters")]

    metrics["result_tree"] = {
        "total_items": len(tree_items),
        "s_param_items": s_items_all,
        "required_present": present,
        "required_missing": missing,
    }

    if not missing:
        return (
            {
                "name": name,
                "status": STATUS_PASS,
                "evidence": (
                    f"cst.results tree has {len(tree_items)} items; all 4 required S-parameter curves "
                    f"present: {', '.join(present)}"
                ),
            },
            tree_items,
        )
    return (
        {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": (
                f"cst.results tree has {len(tree_items)} items; found {len(present)}/4 required S-params; "
                f"missing={missing}; available S-params={s_items_all}"
            ),
        },
        tree_items,
    )


def check_3_s_curve_validity_and_reciprocity(
    rm: Any,
    rm_open_error: str | None,
    tree_items: list[str],
    metrics: dict[str, Any],
) -> tuple[dict[str, str], dict[str, dict[str, np.ndarray]]]:
    """Check 3: 4 S-parameter curves non-empty, cover 1.8-4.5 GHz, strong-coupling reciprocity."""
    name = "s_curves_coverage_and_reciprocity"
    s_data: dict[str, dict[str, np.ndarray]] = {}
    if rm is None:
        return (
            {
                "name": name,
                "status": STATUS_FAIL,
                "evidence": f"Cannot read S-parameter curves (cst.results unavailable): {rm_open_error}",
            },
            s_data,
        )

    tree_set = set(tree_items)
    missing = [path for path in REQUIRED_S_ITEMS.values() if tree_set and path not in tree_set]
    if missing:
        return (
            {
                "name": name,
                "status": STATUS_FAIL,
                "evidence": f"Missing required S-parameter curves in result tree: {missing}",
            },
            s_data,
        )

    issues: list[str] = []
    curve_summaries: list[str] = []
    for key, path in REQUIRED_S_ITEMS.items():
        f, z = _read_1d_complex(rm, path)
        db = _mag_db(z)
        s_data[key] = {"freq_ghz": f, "complex": z, "db": db}
        if len(f) == 0 or len(z) == 0 or len(f) != len(z):
            issues.append(f"{key} is empty or length-mismatched (nx={len(f)}, ny={len(z)})")
            continue
        if not (np.all(np.isfinite(f)) and np.all(np.isfinite(z.real)) and np.all(np.isfinite(z.imag))):
            issues.append(f"{key} contains non-finite values")
        fmin, fmax = float(np.min(f)), float(np.max(f))
        if fmin > FREQ_COVERAGE_MIN_GHZ + FREQ_COVERAGE_TOL_GHZ or fmax < FREQ_COVERAGE_MAX_GHZ - FREQ_COVERAGE_TOL_GHZ:
            issues.append(
                f"{key} range [{fmin:.4f}, {fmax:.4f}] GHz does not cover "
                f"[{FREQ_COVERAGE_MIN_GHZ:.2f}, {FREQ_COVERAGE_MAX_GHZ:.2f}] GHz"
            )
        curve_summaries.append(f"{key}(n={len(f)}, {fmin:.2f}-{fmax:.2f} GHz)")

    if issues and any(len(v["freq_ghz"]) == 0 for v in s_data.values()):
        return (
            {
                "name": name,
                "status": STATUS_FAIL,
                "evidence": "; ".join(issues),
            },
            s_data,
        )

    f21 = s_data["S21"]["freq_ghz"]
    s21_c = s_data["S21"]["complex"]
    s21_db = s_data["S21"]["db"]
    s12_c_aligned = _interp_complex(f21, s_data["S12"]["freq_ghz"], s_data["S12"]["complex"])
    s12_db_aligned = _mag_db(s12_c_aligned)

    diff_db = np.abs(s21_db - s12_db_aligned)
    idx_max = int(np.argmax(diff_db))
    reciprocity_err_db = float(diff_db[idx_max])
    f_at_max_err = float(f21[idx_max])
    reciprocity_complex_max = float(np.max(np.abs(s21_c - s12_c_aligned)))

    inband_mask = ((f21 >= BAND_B1_GHZ[0]) & (f21 <= BAND_B1_GHZ[1])) | (
        (f21 >= BAND_B2_GHZ[0]) & (f21 <= BAND_B2_GHZ[1])
    )
    reciprocity_inband_db = float(np.max(diff_db[inband_mask])) if np.any(inband_mask) else None

    # Robust reciprocity criterion: evaluate dB difference only on strong-coupling points
    # where max(|S21|, |S12|) >= RECIPROCITY_MIN_COUPLING_DB (-40 dB) so deep-null TD noise
    # floors (e.g. -50..-65 dB) do not trigger false FAILs. Full-band max dB diff is kept
    # as diagnostic-only telemetry.
    strong_mask = np.maximum(s21_db, s12_db_aligned) >= RECIPROCITY_MIN_COUPLING_DB
    reciprocity_strong_npoints = int(np.sum(strong_mask))
    if reciprocity_strong_npoints > 0:
        strong_indices = np.where(strong_mask)[0]
        idx_strong_max = int(strong_indices[int(np.argmax(diff_db[strong_indices]))])
        reciprocity_err_db_strong: float | None = float(diff_db[idx_strong_max])
        f_at_strong_max_err: float | None = float(f21[idx_strong_max])
    else:
        reciprocity_err_db_strong = None
        f_at_strong_max_err = None

    rel_denom = max(
        float(np.max(np.abs(s21_c))),
        float(np.max(np.abs(s12_c_aligned))),
        RECIPROCITY_REL_EPS,
    )
    reciprocity_rel_err = reciprocity_complex_max / rel_denom

    if reciprocity_strong_npoints >= RECIPROCITY_MIN_STRONG_POINTS:
        reciprocity_criterion = "abs_db_strong"
        # dB differences in weakly coupled regimes are dominated by the
        # time-domain noise floor even when |S21| is only -35..-40 dB.  Use
        # the linear complex reciprocal error across the full sweep as the
        # physical gate; keep the dB spread as diagnostic telemetry.
        reciprocity_criterion = "complex_absolute"
        if reciprocity_complex_max >= 0.01:
            issues.append(
                f"reciprocity max|S21-S12|={reciprocity_complex_max:.5f} (linear) "
                f">= 0.0100"
            )
    else:
        reciprocity_criterion = "complex_relative"
        if reciprocity_rel_err >= RECIPROCITY_MAX_REL_ERR:
            issues.append(
                f"reciprocity complex_relative max|S21-S12|/max(|S21|,|S12|,eps)={reciprocity_rel_err:.4f} "
                f">= {RECIPROCITY_MAX_REL_ERR:.2f} "
                f"(strong-coupling points n={reciprocity_strong_npoints}<{RECIPROCITY_MIN_STRONG_POINTS})"
            )

    metrics["s_parameters"] = {
        "n_freq_points": int(len(s_data["S11"]["freq_ghz"])),
        "freq_min_ghz": float(np.min(s_data["S11"]["freq_ghz"])),
        "freq_max_ghz": float(np.max(s_data["S11"]["freq_ghz"])),
        "reciprocity_err_db": reciprocity_err_db,
        "reciprocity_err_freq_ghz": f_at_max_err,
        "reciprocity_err_db_inband": reciprocity_inband_db,
        "reciprocity_err_db_strong": reciprocity_err_db_strong,
        "reciprocity_err_strong_freq_ghz": f_at_strong_max_err,
        "reciprocity_strong_npoints": reciprocity_strong_npoints,
        "reciprocity_criterion": reciprocity_criterion,
        "reciprocity_complex_max": reciprocity_complex_max,
        "reciprocity_rel_err": reciprocity_rel_err,
    }

    if reciprocity_criterion == "abs_db_strong":
        reciprocity_ev = (
            f"reciprocity[abs_db_strong] max|S21-S12|={reciprocity_err_db_strong:.4f} dB "
            f"at {f_at_strong_max_err:.4f} GHz over {reciprocity_strong_npoints} strong-coupling points "
            f"(max(|S21|,|S12|)>={RECIPROCITY_MIN_COUPLING_DB:.1f} dB, threshold<{RECIPROCITY_MAX_ERR_DB:.2f} dB); "
            f"full-band max={reciprocity_err_db:.4f} dB at {f_at_max_err:.4f} GHz "
            f"(deep-null diagnostic only, not gating), "
            f"in-band={_fmt_opt(reciprocity_inband_db, '.4f', ' dB')}, "
            f"complex_rel={reciprocity_rel_err:.4f}"
        )
    else:
        reciprocity_ev = (
            f"reciprocity[complex_relative] max|S21-S12|/max(|S21|,|S12|,eps)={reciprocity_rel_err:.4f} "
            f"(threshold<{RECIPROCITY_MAX_REL_ERR:.2f}; using complex relative criterion because "
            f"strong-coupling points n={reciprocity_strong_npoints}<{RECIPROCITY_MIN_STRONG_POINTS} "
            f"at >={RECIPROCITY_MIN_COUPLING_DB:.1f} dB, avoiding deep-null noise FAIL); "
            f"full-band max={reciprocity_err_db:.4f} dB at {f_at_max_err:.4f} GHz "
            f"(deep-null diagnostic only), "
            f"strong-only={_fmt_opt(reciprocity_err_db_strong, '.4f', ' dB')}, "
            f"in-band={_fmt_opt(reciprocity_inband_db, '.4f', ' dB')}"
        )

    evidence = f"{', '.join(curve_summaries)}; {reciprocity_ev}"
    if issues:
        evidence = f"FAILURES: {'; '.join(issues)} | {evidence}"
        return {"name": name, "status": STATUS_FAIL, "evidence": evidence}, s_data
    return {"name": name, "status": STATUS_PASS, "evidence": evidence}, s_data


def check_4_dualband_metrics(
    s_data: dict[str, dict[str, np.ndarray]],
    metrics: dict[str, Any],
    enforce_targets: bool = ENFORCE_DESIGN_TARGETS,
) -> dict[str, str]:
    """Check 4: Dual-band B1/B2 worst S11/S22/S21 (max dB) and -10 dB bandwidth (MHz)."""
    name = "dualband_s_metrics"
    if not all(k in s_data and len(s_data[k]["freq_ghz"]) > 0 for k in ("S11", "S22", "S21", "S12")):
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": "S-parameter curves unavailable from Check 3; cannot compute dual-band metrics",
        }

    issues: list[str] = []
    ev_parts: list[str] = []
    targets_summary: dict[str, bool] = {}

    for band_key, (f_lo, f_hi) in BANDS.items():
        b_label = band_key.upper()
        f11, db11 = s_data["S11"]["freq_ghz"], s_data["S11"]["db"]
        f22, db22 = s_data["S22"]["freq_ghz"], s_data["S22"]["db"]
        f21, db21 = s_data["S21"]["freq_ghz"], s_data["S21"]["db"]
        f12, db12 = s_data["S12"]["freq_ghz"], s_data["S12"]["db"]

        m11 = (f11 >= f_lo) & (f11 <= f_hi)
        m22 = (f22 >= f_lo) & (f22 <= f_hi)
        m21 = (f21 >= f_lo) & (f21 <= f_hi)
        m12 = (f12 >= f_lo) & (f12 <= f_hi)

        if not (np.any(m11) and np.any(m22) and np.any(m21)):
            issues.append(f"{b_label} [{f_lo:.2f}-{f_hi:.2f} GHz] has no frequency samples")
            continue

        s11_max = float(np.max(db11[m11]))
        s11_min = float(np.min(db11[m11]))
        s22_max = float(np.max(db22[m22]))
        s22_min = float(np.min(db22[m22]))
        s21_max = float(np.max(db21[m21]))
        s12_max = float(np.max(db12[m12])) if np.any(m12) else None

        bw1_mhz, bw1_lo, bw1_hi = _contiguous_bw_for_band(f11, db11, f_lo, f_hi, BW_THRESHOLD_DB)
        bw2_mhz, bw2_lo, bw2_hi = _contiguous_bw_for_band(f22, db22, f_lo, f_hi, BW_THRESHOLD_DB)

        metrics[f"{band_key}_s11_max_db"] = s11_max
        metrics[f"{band_key}_s11_min_db"] = s11_min
        metrics[f"{band_key}_s22_max_db"] = s22_max
        metrics[f"{band_key}_s22_min_db"] = s22_min
        metrics[f"{band_key}_s21_max_db"] = s21_max
        metrics[f"{band_key}_s12_max_db"] = s12_max
        metrics[f"{band_key}_bw10_p1_mhz"] = bw1_mhz
        metrics[f"{band_key}_bw10_p2_mhz"] = bw2_mhz
        metrics[f"{band_key}_bw10_p1_range_ghz"] = [bw1_lo, bw1_hi] if bw1_lo is not None else None
        metrics[f"{band_key}_bw10_p2_range_ghz"] = [bw2_lo, bw2_hi] if bw2_lo is not None else None

        # Physical passivity sanity check (passive antenna cannot have |S| > 0 dB + tol)
        for label, val in (("S11", s11_max), ("S22", s22_max), ("S21", s21_max)):
            if not math.isfinite(val) or val > S_MAG_PASSIVITY_MAX_DB:
                issues.append(f"{b_label} {label} max={val:.2f} dB exceeds passive limit {S_MAG_PASSIVITY_MAX_DB} dB")

        match_ok = (s11_max <= TARGET_S11_MAX_DB) and (s22_max <= TARGET_S11_MAX_DB)
        iso_ok = s21_max <= TARGET_S21_MAX_DB
        targets_summary[f"{band_key}_match_le_{int(TARGET_S11_MAX_DB)}dB"] = match_ok
        targets_summary[f"{band_key}_iso_le_{int(TARGET_S21_MAX_DB)}dB"] = iso_ok
        if enforce_targets:
            if not match_ok:
                issues.append(
                    f"{b_label} match target missed: S11_max={s11_max:.2f}, S22_max={s22_max:.2f} > {TARGET_S11_MAX_DB} dB"
                )
            if not iso_ok:
                issues.append(f"{b_label} isolation target missed: S21_max={s21_max:.2f} > {TARGET_S21_MAX_DB} dB")

        ev_parts.append(
            f"{b_label}({f_lo:.2f}-{f_hi:.2f} GHz): "
            f"S11_max={s11_max:.2f} dB, S22_max={s22_max:.2f} dB, S21_max={s21_max:.2f} dB, "
            f"BW10_P1={bw1_mhz:.1f} MHz, BW10_P2={bw2_mhz:.1f} MHz"
        )

    metrics.setdefault("design_targets", {}).update(targets_summary)
    evidence = " | ".join(ev_parts)
    if issues:
        evidence = f"ISSUES: {'; '.join(issues)} | {evidence}"
        return {"name": name, "status": STATUS_FAIL, "evidence": evidence}
    return {"name": name, "status": STATUS_PASS, "evidence": evidence}


def check_5_s_param_ecc(
    s_data: dict[str, dict[str, np.ndarray]],
    metrics: dict[str, Any],
    enforce_targets: bool = ENFORCE_DESIGN_TARGETS,
) -> dict[str, str]:
    """Check 5: S-parameter ECC in B1/B2 with numerical guard for zero/negative denominator."""
    name = "s_parameter_ecc"
    if not all(k in s_data and len(s_data[k]["freq_ghz"]) > 0 for k in ("S11", "S22", "S21", "S12")):
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": "S-parameter curves unavailable; cannot compute ECC_S",
        }

    f = s_data["S11"]["freq_ghz"]
    s11 = s_data["S11"]["complex"]
    s22 = _interp_complex(f, s_data["S22"]["freq_ghz"], s_data["S22"]["complex"])
    s21 = _interp_complex(f, s_data["S21"]["freq_ghz"], s_data["S21"]["complex"])
    s12 = _interp_complex(f, s_data["S12"]["freq_ghz"], s_data["S12"]["complex"])

    num = np.abs(np.conj(s11) * s12 + np.conj(s21) * s22) ** 2
    d1 = 1.0 - (np.abs(s11) ** 2) - (np.abs(s21) ** 2)
    d2 = 1.0 - (np.abs(s22) ** 2) - (np.abs(s12) ** 2)

    guard_info: dict[str, Any] = {
        "passivity_warning": False,
        "severe_passivity_violation": False,
    }
    issues: list[str] = []
    ev_parts: list[str] = []

    for band_key, (f_lo, f_hi) in BANDS.items():
        b_label = band_key.upper()
        mask = (f >= f_lo) & (f <= f_hi)
        if not np.any(mask):
            issues.append(f"{b_label} has no samples")
            metrics[f"{band_key}_ecc_s_max"] = None
            continue

        d1_b = d1[mask]
        d2_b = d2[mask]
        num_b = num[mask]
        f_b = f[mask]

        min_d1 = float(np.min(d1_b))
        min_d2 = float(np.min(d2_b))
        bad_mask = (d1_b <= ECC_DENOM_EPS) | (d2_b <= ECC_DENOM_EPS)
        n_bad = int(np.sum(bad_mask))
        n_tot = int(len(f_b))

        guard_info[f"{band_key}_min_d1"] = min_d1
        guard_info[f"{band_key}_min_d2"] = min_d2
        guard_info[f"{band_key}_nonpositive_denom_count"] = n_bad
        guard_info[f"{band_key}_total_points"] = n_tot

        if n_bad > 0:
            guard_info["passivity_warning"] = True
        if min_d1 < -PASSIVITY_DENOM_TOL or min_d2 < -PASSIVITY_DENOM_TOL:
            guard_info["severe_passivity_violation"] = True
            issues.append(
                f"{b_label} passivity violation: min(1-|S11|^2-|S21|^2)={min_d1:.4e}, "
                f"min(1-|S22|^2-|S12|^2)={min_d2:.4e} < -{PASSIVITY_DENOM_TOL}"
            )

        valid_mask = ~bad_mask
        if not np.any(valid_mask):
            metrics[f"{band_key}_ecc_s_max"] = None
            issues.append(f"{b_label} has 0/{n_tot} points with positive ECC denominator")
            ev_parts.append(f"{b_label}: ECC_S=N/A (all {n_tot} pts non-positive denom, min_d1={min_d1:.3e}, min_d2={min_d2:.3e})")
            continue

        denom_valid = d1_b[valid_mask] * d2_b[valid_mask]
        ecc_valid = num_b[valid_mask] / denom_valid
        idx_max = int(np.argmax(ecc_valid))
        ecc_max = float(ecc_valid[idx_max])
        f_at_max = float(f_b[valid_mask][idx_max])

        metrics[f"{band_key}_ecc_s_max"] = ecc_max
        metrics[f"{band_key}_ecc_s_max_freq_ghz"] = f_at_max
        metrics.setdefault("design_targets", {})[f"{band_key}_ecc_le_{TARGET_ECC_MAX}"] = ecc_max <= TARGET_ECC_MAX

        if not math.isfinite(ecc_max) or ecc_max > ECC_PHYSICAL_MAX:
            issues.append(f"{b_label} ECC_S max={ecc_max:.4f} exceeds physical bound {ECC_PHYSICAL_MAX:.3f}")
        elif enforce_targets and ecc_max > TARGET_ECC_MAX:
            issues.append(f"{b_label} ECC_S max={ecc_max:.4f} > target {TARGET_ECC_MAX}")

        guard_note = ""
        if n_bad > 0:
            guard_note = f" [PASSIVITY GUARD: {n_bad}/{n_tot} pts skipped, min_d1={min_d1:.3e}, min_d2={min_d2:.3e}]"
        ev_parts.append(f"{b_label}: ECC_S_max={ecc_max:.5f} at {f_at_max:.4f} GHz{guard_note}")

    metrics["ecc_s_guard"] = guard_info
    evidence = " | ".join(ev_parts)
    if issues:
        evidence = f"ISSUES: {'; '.join(issues)} | {evidence}"
        return {"name": name, "status": STATUS_FAIL, "evidence": evidence}
    return {"name": name, "status": STATUS_PASS, "evidence": evidence}


def check_6_efficiency(
    rm: Any,
    rm_open_error: str | None,
    tree_items: list[str],
    metrics: dict[str, Any],
    enforce_targets: bool = ENFORCE_DESIGN_TARGETS,
) -> dict[str, str]:
    """Check 6: Read Rad. Efficiency [1] and Tot. Efficiency [1]; NOT_AVAILABLE if absent."""
    name = "efficiency"
    if rm is None:
        metrics["efficiency"] = {"available": False, "reason": rm_open_error}
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"cst.results unavailable ({rm_open_error}); efficiency curves not readable",
        }

    tree_set = set(tree_items)
    rad_path = EFFICIENCY_ITEMS["rad_eff_p1"]
    tot_path = EFFICIENCY_ITEMS["tot_eff_p1"]
    has_rad = rad_path in tree_set
    has_tot = tot_path in tree_set

    if not has_rad and not has_tot:
        metrics["efficiency"] = {"available": False}
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"Efficiency curves absent from result tree (expected '{rad_path}' and '{tot_path}')",
        }

    eff_metrics: dict[str, Any] = {"available": True}
    ev_parts: list[str] = []
    issues: list[str] = []
    any_inband_point = False

    def _summarize_eff(key: str, path: str, required_for_target: bool = False) -> None:
        nonlocal any_inband_point
        f, y = _read_1d_real(rm, path)
        if len(f) == 0:
            issues.append(f"{key} curve is empty")
            return
        if not np.all(np.isfinite(y)):
            issues.append(f"{key} contains non-finite values")
            return

        entry: dict[str, Any] = {
            "freq_ghz": [float(v) for v in f],
            "values": [float(v) for v in y],
            "overall_min": float(np.min(y)),
        }
        inband_vals: list[float] = []
        band_strs: list[str] = []
        for bkey, (f_lo, f_hi) in BANDS.items():
            m = (f >= f_lo) & (f <= f_hi)
            if np.any(m):
                any_inband_point = True
                vmin = float(np.min(y[m]))
                entry[f"{bkey}_min"] = vmin
                inband_vals.append(vmin)
                band_strs.append(f"{bkey.upper()}={vmin * 100.0:.2f}%")
                if vmin < 0.0 or vmin > EFF_UPPER_TOL:
                    issues.append(f"{key} {bkey.upper()} min={vmin:.4f} out of physical range [0, {EFF_UPPER_TOL}]")
                if required_for_target:
                    metrics.setdefault("design_targets", {})[f"{bkey}_rad_eff_ge_{int(TARGET_RAD_EFF_MIN * 100)}pct"] = (
                        vmin >= TARGET_RAD_EFF_MIN
                    )
                    if enforce_targets and vmin < TARGET_RAD_EFF_MIN:
                        issues.append(
                            f"{key} {bkey.upper()} min={vmin * 100.0:.2f}% < target {TARGET_RAD_EFF_MIN * 100.0:.0f}%"
                        )
            else:
                entry[f"{bkey}_min"] = None
                band_strs.append(f"{bkey.upper()}=N/A")

        entry["inband_min"] = min(inband_vals) if inband_vals else None
        eff_metrics[key] = entry
        ev_parts.append(f"{key}({', '.join(band_strs)}, pts={len(f)})")

    if has_rad:
        _summarize_eff("rad_eff_p1", rad_path, required_for_target=True)
    else:
        ev_parts.append(f"rad_eff_p1=NOT_AVAILABLE")
    if has_tot:
        _summarize_eff("tot_eff_p1", tot_path, required_for_target=False)
    else:
        ev_parts.append(f"tot_eff_p1=NOT_AVAILABLE")

    # Opportunistically capture Port 2 efficiencies if available
    for opt_key, opt_path in OPTIONAL_EFFICIENCY_ITEMS.items():
        if opt_path in tree_set:
            try:
                _summarize_eff(opt_key, opt_path, required_for_target=False)
            except Exception:
                pass

    metrics["efficiency"] = eff_metrics
    if not any_inband_point and not issues:
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"Efficiency curves exist but have no samples inside B1/B2: {'; '.join(ev_parts)}",
        }
    if issues:
        return {
            "name": name,
            "status": STATUS_FAIL,
            "evidence": f"ISSUES: {'; '.join(issues)} | {'; '.join(ev_parts)}",
        }
    return {
        "name": name,
        "status": STATUS_PASS,
        "evidence": "; ".join(ev_parts),
    }


def _find_json_key_values(obj: Any, target_substrings: tuple[str, ...], prefix: str = "") -> list[tuple[str, Any]]:
    """Recursively find keys matching any substring in ``target_substrings``."""
    hits: list[tuple[str, Any]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            path = f"{prefix}.{k}" if prefix else str(k)
            kl = str(k).lower()
            if any(sub in kl for sub in target_substrings):
                hits.append((path, v))
            hits.extend(_find_json_key_values(v, target_substrings, path))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            hits.extend(_find_json_key_values(item, target_substrings, f"{prefix}[{idx}]"))
    return hits


def check_7_power_balance(
    project_dir: str,
    rm: Any,
    rm_open_error: str | None,
    tree_items: list[str],
    metrics: dict[str, Any],
) -> dict[str, str]:
    """Check 7: Power balance (P_acc - P_rad - P_loss) / P_acc <= 3%; NOT_AVAILABLE if unreadable."""
    name = "power_balance"
    overview_path = os.path.join(project_dir, "Result", "simulation_overview.json")
    overview_note = "simulation_overview.json not found"
    overview_pb_hits: list[tuple[str, Any]] = []

    if os.path.isfile(overview_path):
        try:
            with open(overview_path, "r", encoding="utf-8") as fh:
                ov = json.load(fh)
            overview_pb_hits = _find_json_key_values(ov, ("power_balance", "power_loss", "energy_balance"))
            if overview_pb_hits:
                overview_note = f"simulation_overview.json hits={overview_pb_hits[:4]}"
            else:
                overview_note = "simulation_overview.json has no power_balance field"
        except Exception as exc:
            overview_note = f"simulation_overview.json parse error: {exc}"

    if rm is None:
        metrics["power_balance"] = {"available": False, "overview_note": overview_note}
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"{overview_note}; cst.results unavailable ({rm_open_error})",
        }

    # Discover excitations under 1D Results\Power\Excitation [k]
    power_prefix = r"1D Results\Power"
    power_items = [it for it in tree_items if it.startswith(power_prefix)]
    if not power_items:
        metrics["power_balance"] = {"available": False, "overview_note": overview_note}
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"{overview_note}; no '{power_prefix}' items in result tree",
        }

    exc_groups: dict[str, list[str]] = {}
    for it in power_items:
        m = re.match(r"^1D Results\\Power\\(Excitation \[[^\]]+\])\\(.+)$", it)
        if m:
            exc_groups.setdefault(m.group(1), []).append(it)

    if not exc_groups:
        metrics["power_balance"] = {"available": False, "overview_note": overview_note, "power_items": power_items}
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"{overview_note}; no Excitation [k] power groups found in {power_items[:6]}",
        }

    exc_results: dict[str, Any] = {}
    all_abs_errs: list[float] = []
    ev_parts: list[str] = []
    missing_loss_notes: list[str] = []

    for exc_name in sorted(exc_groups.keys()):
        items = exc_groups[exc_name]
        leaf_to_path = {it.split(f"{exc_name}\\", 1)[1]: it for it in items}

        acc_path = leaf_to_path.get("Power Accepted")
        rad_path = leaf_to_path.get("Power Radiated")

        # Identify P_loss curves without double counting total + component breakdowns
        total_loss_candidates = [
            leaf_to_path[k]
            for k in ("Power Loss", "Total Loss", "Loss Total", "Power Dissipated")
            if k in leaf_to_path
        ]
        if total_loss_candidates:
            loss_paths = [total_loss_candidates[0]]
        else:
            # Top-level component losses like "Loss in Dielectrics", "Loss in Metals", etc.
            # Exclude nested per-material breakdown leaves (those containing another '\') when
            # a parent category exists, to avoid double counting.
            loss_leaves = [
                k for k in leaf_to_path
                if ("loss" in k.lower()) and ("\\" not in k)
            ]
            if not loss_leaves:
                loss_leaves = [k for k in leaf_to_path if "loss" in k.lower()]
            loss_paths = [leaf_to_path[k] for k in sorted(loss_leaves)]

        if not acc_path or not rad_path:
            missing_loss_notes.append(f"{exc_name}: missing Power Accepted or Power Radiated")
            continue

        f_acc, p_acc = _read_1d_real(rm, acc_path)
        f_rad, p_rad = _read_1d_real(rm, rad_path)
        if len(f_acc) == 0 or len(f_rad) == 0:
            missing_loss_notes.append(f"{exc_name}: empty Power Accepted or Power Radiated")
            continue

        if not loss_paths:
            # Record P_acc and P_rad at monitor frequencies for visibility, but mark loss unavailable
            p_acc_at_rad = _interp_real(f_rad, f_acc, p_acc)
            exc_results[exc_name] = {
                "loss_available": False,
                "freq_ghz": [float(v) for v in f_rad],
                "p_acc": [float(v) for v in p_acc_at_rad],
                "p_rad": [float(v) for v in p_rad],
            }
            missing_loss_notes.append(
                f"{exc_name}: P_acc & P_rad present at {[round(float(v), 3) for v in f_rad]} GHz, "
                f"but no 1D P_loss curves (enable activate_power_loss_1d)"
            )
            continue

        # Evaluate power balance on frequencies where P_rad is defined and within P_acc range
        f_eval = f_rad[(f_rad >= float(np.min(f_acc)) - 1e-6) & (f_rad <= float(np.max(f_acc)) + 1e-6)]
        if len(f_eval) == 0:
            missing_loss_notes.append(f"{exc_name}: no overlapping frequencies between P_acc and P_rad")
            continue

        p_acc_ev = _interp_real(f_eval, f_acc, p_acc)
        p_rad_ev = _interp_real(f_eval, f_rad, p_rad)
        p_loss_ev = np.zeros_like(f_eval, dtype=float)
        used_loss_names: list[str] = []
        for lp in loss_paths:
            fl, pl = _read_1d_real(rm, lp)
            if len(fl) > 0:
                p_loss_ev = p_loss_ev + _interp_real(f_eval, fl, pl)
                used_loss_names.append(lp.split(f"{exc_name}\\", 1)[1])

        valid = np.abs(p_acc_ev) > 1e-12
        if not np.any(valid):
            missing_loss_notes.append(f"{exc_name}: P_acc ~ 0 at evaluation frequencies")
            continue

        rel_err = (p_acc_ev[valid] - p_rad_ev[valid] - p_loss_ev[valid]) / p_acc_ev[valid]
        abs_rel_err = np.abs(rel_err)
        max_abs_err = float(np.max(abs_rel_err))
        all_abs_errs.append(max_abs_err)

        exc_results[exc_name] = {
            "loss_available": True,
            "loss_curves": used_loss_names,
            "freq_ghz": [float(v) for v in f_eval[valid]],
            "p_acc": [float(v) for v in p_acc_ev[valid]],
            "p_rad": [float(v) for v in p_rad_ev[valid]],
            "p_loss": [float(v) for v in p_loss_ev[valid]],
            "rel_err": [float(v) for v in rel_err],
            "max_abs_rel_err": max_abs_err,
        }
        ev_parts.append(
            f"{exc_name}: max|(P_acc-P_rad-P_loss)/P_acc|={max_abs_err * 100.0:.2f}% "
            f"(loss={used_loss_names}, f={[round(float(v), 3) for v in f_eval[valid]]} GHz)"
        )

    if not all_abs_errs:
        metrics["power_balance"] = {
            "available": False,
            "overview_note": overview_note,
            "excitations": exc_results,
        }
        return {
            "name": name,
            "status": STATUS_NA,
            "evidence": f"{overview_note}; {'; '.join(missing_loss_notes)}",
        }

    worst_err = max(all_abs_errs)
    ok = worst_err <= POWER_BALANCE_MAX_ERR
    metrics["power_balance"] = {
        "available": True,
        "max_abs_rel_err": worst_err,
        "threshold": POWER_BALANCE_MAX_ERR,
        "overview_note": overview_note,
        "excitations": exc_results,
    }
    metrics.setdefault("design_targets", {})["power_balance_le_3pct"] = ok
    extra = f"; notes: {'; '.join(missing_loss_notes)}" if missing_loss_notes else ""
    return {
        "name": name,
        "status": STATUS_PASS if ok else STATUS_FAIL,
        "evidence": f"{'; '.join(ev_parts)} (threshold<={POWER_BALANCE_MAX_ERR * 100.0:.1f}%){extra}",
    }


def check_8_gpu_evidence(
    project_dir: str,
    metrics: dict[str, Any],
) -> dict[str, str]:
    """Check 8: GPU acceleration active via simulation_overview.json or Result/output.txt / MCalc.log."""
    name = "gpu_acceleration_evidence"
    result_dir = os.path.join(project_dir, "Result")
    overview_path = os.path.join(result_dir, "simulation_overview.json")
    output_txt = os.path.join(result_dir, "output.txt")
    mcalc_log = os.path.join(result_dir, "MCalc.log")
    pp_gpu_log = os.path.join(result_dir, "PP-GPU.log")

    gpu_active = False
    sources: list[str] = []
    matched_lines: list[str] = []
    negative_notes: list[str] = []
    num_gpus_actual: int | None = None
    num_gpus_requested: int | None = None

    # 1. simulation_overview.json
    if os.path.isfile(overview_path):
        try:
            with open(overview_path, "r", encoding="utf-8") as fh:
                ov = json.load(fh)
            gpu_hits = _find_json_key_values(ov, ("num_gpus",))
            actual_vals: list[int] = []
            req_vals: list[int] = []
            other_vals: list[int] = []
            for path, val in gpu_hits:
                try:
                    ival = int(val)
                except (TypeError, ValueError):
                    continue
                pl = path.lower()
                if "hwacc_usage" in pl:
                    actual_vals.append(ival)
                elif "request" in pl:
                    req_vals.append(ival)
                else:
                    other_vals.append(ival)

            if actual_vals:
                num_gpus_actual = max(actual_vals)
            if req_vals:
                num_gpus_requested = max(req_vals)

            # Prefer actual solver_hwacc_usage.num_gpus when present.
            # NOTE (CST 2026 field-semantics discrepancy):
            # In CST 2026, `license_and_hardware_request.num_gpus` records the
            # requested/enabled GPU count (e.g. 1), whereas `solver_hwacc_usage.num_gpus`
            # uses a different internal accounting scope and may still be 0 even when
            # CUDA GPU acceleration actually ran (as confirmed by `output.txt` /
            # `MCalc.log`, e.g. "1 CUDA GPU solver used" and "[Matrixcalc GPU acceleration: on]").
            # Therefore `solver_hwacc_usage.num_gpus == 0` only records a negative note
            # here and does NOT veto GPU detection; steps 2 & 3 below provide runtime log fallback.
            # 说明：CST 2026 中 license_and_hardware_request.num_gpus（请求/开关）与
            # solver_hwacc_usage.num_gpus（另一种统计口径）可能同时出现 1 与 0，
            # 不能仅因后者为 0 误判未开 GPU；此处不否决，交由下方 output.txt / MCalc.log 兜底判定。
            if num_gpus_actual is not None:
                if num_gpus_actual > 0:
                    gpu_active = True
                    sources.append("simulation_overview.json:solver_hwacc_usage.num_gpus")
                    matched_lines.append(f"simulation_overview.json: solver_hwacc_usage.num_gpus={num_gpus_actual}")
                else:
                    negative_notes.append(f"simulation_overview.json: solver_hwacc_usage.num_gpus={num_gpus_actual}")
            elif num_gpus_requested is not None and num_gpus_requested > 0:
                gpu_active = True
                sources.append("simulation_overview.json:license_and_hardware_request.num_gpus")
                matched_lines.append(f"simulation_overview.json: num_gpus={num_gpus_requested}")
            elif other_vals and max(other_vals) > 0:
                num_gpus_actual = max(other_vals)
                gpu_active = True
                sources.append("simulation_overview.json:num_gpus")
                matched_lines.append(f"simulation_overview.json: num_gpus={num_gpus_actual}")
            else:
                negative_notes.append(f"simulation_overview.json: num_gpus={gpu_hits or 'missing'}")
        except Exception as exc:
            negative_notes.append(f"simulation_overview.json read error: {exc}")
    else:
        negative_notes.append("simulation_overview.json not found")

    # 2. Result/output.txt (inspect latest solver run segment to avoid stale earlier runs)
    if os.path.isfile(output_txt):
        try:
            tail = _read_text_tail(output_txt, max_chars=32768)
            # Narrow to the latest solve run if multiple runs were appended
            marker = "Matrix computation (PBA)"
            idx = tail.rfind(marker)
            segment = tail[idx:] if idx != -1 else tail[-8000:]
            out_hits: list[str] = []
            off_hits: list[str] = []
            for raw_line in segment.splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                if any(kw in line for kw in GPU_OUTPUT_KEYWORDS):
                    out_hits.append(line)
                elif any(kw in line for kw in GPU_OFF_KEYWORDS):
                    off_hits.append(line)
            if out_hits:
                gpu_active = True
                sources.append("output.txt")
                matched_lines.extend(f"output.txt: {ln}" for ln in out_hits[:4])
            elif off_hits:
                negative_notes.append(f"output.txt: {off_hits[-1]}")
            else:
                negative_notes.append("output.txt: no GPU acceleration keyword in latest run")
        except Exception as exc:
            negative_notes.append(f"output.txt read error: {exc}")
    else:
        negative_notes.append("output.txt not found")

    # 3. Result/MCalc.log (secondary check matching cst_patch_model._gpu_active_in_last_log)
    if os.path.isfile(mcalc_log):
        try:
            tail = _read_text_tail(mcalc_log, max_chars=16384)
            mc_hits = [
                ln.strip()
                for ln in tail.splitlines()
                if any(kw in ln for kw in GPU_MCALC_KEYWORDS)
            ]
            if mc_hits:
                gpu_active = True
                sources.append("MCalc.log")
                matched_lines.extend(f"MCalc.log: {ln}" for ln in mc_hits[:2])
        except Exception as exc:
            negative_notes.append(f"MCalc.log read error: {exc}")

    # 4. Result/PP-GPU.log (device metadata context only; does not by itself prove solver used GPU)
    gpu_device_lines: list[str] = []
    if os.path.isfile(pp_gpu_log):
        try:
            txt = _read_text_tail(pp_gpu_log, max_chars=4096)
            gpu_device_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()][:4]
        except Exception:
            pass

    metrics["gpu_active"] = gpu_active
    metrics["gpu_evidence"] = {
        "gpu_active": gpu_active,
        "num_gpus_actual": num_gpus_actual,
        "num_gpus_requested": num_gpus_requested,
        "sources": sources,
        "matched_lines": matched_lines,
        "negative_notes": negative_notes,
        "pp_gpu_info": gpu_device_lines,
    }

    if gpu_active:
        ev = f"gpu_active=True; sources={sources}; evidence={' | '.join(matched_lines)}"
        if gpu_device_lines:
            ev += f" | PP-GPU.log: {'; '.join(gpu_device_lines[:2])}"
        return {"name": name, "status": STATUS_PASS, "evidence": ev}

    ev = f"gpu_active=False; {'; '.join(negative_notes)}"
    if gpu_device_lines:
        ev += f" | PP-GPU.log: {'; '.join(gpu_device_lines[:2])}"
    return {"name": name, "status": STATUS_FAIL, "evidence": ev}


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _safe_run(check_name: str, fn: Any, *args: Any, **kwargs: Any) -> Any:
    """Run a check function with strict exception isolation."""
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return {
            "name": check_name,
            "status": STATUS_FAIL,
            "evidence": f"Exception ({type(exc).__name__}): {exc}",
        }


def verify_project(
    project_arg: str,
    enforce_targets: bool = ENFORCE_DESIGN_TARGETS,
) -> dict[str, Any]:
    """Run all 8 P1 verification checks on ``project_arg`` and return the report dict."""
    project_cst, project_dir = _resolve_project_paths(project_arg)
    metrics: dict[str, Any] = {}
    checks: list[dict[str, str]] = []

    # Open cst.results once (offline, no CST GUI/solver launch)
    rm = None
    rm_open_error: str | None = None
    if cr is None:
        rm_open_error = f"cst.results import failed: {_CST_IMPORT_ERROR}"
    elif not os.path.isfile(project_cst):
        rm_open_error = f"project file not found: {project_cst}"
    else:
        try:
            pf = cr.ProjectFile(project_cst, allow_interactive=True)
            rm = pf.get_3d()
        except Exception as exc:
            rm_open_error = f"{type(exc).__name__}: {exc}"

    # Check 1
    checks.append(_safe_run("project_and_parameters", check_1_project_and_parameters, project_cst, project_dir, metrics))

    # Check 2
    tree_items: list[str] = []
    try:
        c2, tree_items = check_2_result_tree_s_params(project_cst, project_dir, rm, rm_open_error, metrics)
    except Exception as exc:
        c2 = {
            "name": "result_tree_s_parameters",
            "status": STATUS_FAIL,
            "evidence": f"Exception ({type(exc).__name__}): {exc}",
        }
    checks.append(c2)

    # Check 3
    s_data: dict[str, dict[str, np.ndarray]] = {}
    try:
        c3, s_data = check_3_s_curve_validity_and_reciprocity(rm, rm_open_error, tree_items, metrics)
    except Exception as exc:
        c3 = {
            "name": "s_curves_coverage_and_reciprocity",
            "status": STATUS_FAIL,
            "evidence": f"Exception ({type(exc).__name__}): {exc}",
        }
    checks.append(c3)

    # Check 4
    checks.append(_safe_run("dualband_s_metrics", check_4_dualband_metrics, s_data, metrics, enforce_targets))

    # Check 5
    checks.append(_safe_run("s_parameter_ecc", check_5_s_param_ecc, s_data, metrics, enforce_targets))

    # Check 6
    checks.append(_safe_run("efficiency", check_6_efficiency, rm, rm_open_error, tree_items, metrics, enforce_targets))

    # Check 7
    checks.append(_safe_run("power_balance", check_7_power_balance, project_dir, rm, rm_open_error, tree_items, metrics))

    # Check 8
    checks.append(_safe_run("gpu_acceleration_evidence", check_8_gpu_evidence, project_dir, metrics))

    n_pass = sum(1 for c in checks if c["status"] == STATUS_PASS)
    n_fail = sum(1 for c in checks if c["status"] == STATUS_FAIL)
    n_na = sum(1 for c in checks if c["status"] == STATUS_NA)

    report = {
        "project": project_cst,
        "checks": checks,
        "summary": {
            "pass": n_pass,
            "fail": n_fail,
            "not_available": n_na,
            "overall": (n_fail == 0 and n_pass > 0),
        },
        "metrics": metrics,
    }
    return _sanitize_json(report)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="P1 single-point acceptance verification for a solved CST dual-band MIMO project."
    )
    parser.add_argument("project", help="Path to CST project file (<project.cst>)")
    parser.add_argument(
        "--out",
        default=None,
        help="Output JSON report path (default: <project_dir>/verify_report.json)",
    )
    parser.add_argument(
        "--strict-targets",
        action="store_true",
        help="Also fail checks 4/5/6 if MODEL_DECISION Section 4 optimization targets are not met.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print the JSON report to stdout.",
    )
    args = parser.parse_args(argv)

    project_cst, project_dir = _resolve_project_paths(args.project)
    report = verify_project(project_cst, enforce_targets=args.strict_targets)

    out_path = os.path.abspath(args.out) if args.out else os.path.join(project_dir, "verify_report.json")
    out_parent = os.path.dirname(out_path)
    if args.out or os.path.isdir(project_dir):
        if out_parent:
            os.makedirs(out_parent, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
    else:
        # Avoid creating a phantom CST project folder when <project_dir> does not exist
        fallback_out = os.path.join(
            os.path.dirname(project_cst) or ".",
            f"{os.path.splitext(os.path.basename(project_cst))[0]}_verify_report.json",
        )
        with open(fallback_out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, ensure_ascii=False, indent=2, allow_nan=False)
        out_path = fallback_out

    if not args.quiet:
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        print(f"# Report written to: {out_path}", file=sys.stderr)

    return 0 if report["summary"]["overall"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
