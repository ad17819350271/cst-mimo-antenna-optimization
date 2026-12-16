#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
optimizer_adapter.py — 面向串行全波电磁仿真（如 CST）的纯 Python 优化器适配层。

功能：
1. 封装技能库中的单目标优化器（DE / PSO / GA / CMA-ES，纯 numpy 实现，无 pymoo/cma 依赖）。
2. 提供参数向量与命名参数字典的稳定互转（保持 bounds 传入顺序、越界裁剪与小数取整）。
3. 提供基于取整参数元组的去重缓存、逐次追加的 UTF-8 JSONL 持久化日志、异常记录以及中断续跑。
4. 适配 optimizers.py 的批量评估约定（func(X) -> shape (n, 1) float ndarray），内部严格串行调用 evaluate。

注意：
    经核对源码 `optimizers.py`（`_eval(func, X)` 与 `as_batch`），原库约定
    `func(X)` 接收形状 (n, d) 的 ndarray 并返回形状 (n, 1) 或 (n,) 的 float ndarray；
    返回 `(F, X.shape[0])` 的是原库内部辅助函数 `_eval`。因此本模块提供的
    `OptimizationRunner.evaluate_batch(X)` 返回形状 (n, 1) 的 float ndarray，
    并在 runner 内部精确统计真实新增评估数 `n_eval` 与缓存命中数 `n_cached`。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

# 原始技能库路径（通过 sys.path 导入，不修改原技能文件）
OPTIMIZERS_SCRIPT_DIR = Path(
    r"C:\Users\Administrator\.dsh\skills\antenna-optimization\modules\optimizer-implementation\scripts"
)

Bounds = dict[str, tuple[float, float]]
EvaluateFn = Callable[[dict[str, float]], Mapping[str, Any]]

SUPPORTED_METHODS = ("de", "pso", "ga", "cmaes")


def _load_optimizers_module():
    """通过 sys.path 加载原技能库中的 optimizers.py（若本地已有 vendored 副本则可回退）。"""
    if (OPTIMIZERS_SCRIPT_DIR / "optimizers.py").is_file():
        script_dir_str = str(OPTIMIZERS_SCRIPT_DIR)
        if script_dir_str not in sys.path:
            sys.path.insert(0, script_dir_str)
    else:
        local_dir = str(Path(__file__).resolve().parent)
        if local_dir not in sys.path:
            sys.path.insert(0, local_dir)

    import optimizers  # type: ignore

    return optimizers


def _to_jsonable(obj: Any) -> Any:
    """递归将 numpy 标量/数组及 Path 等对象转为标准 JSON 可序列化类型。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return [_to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


@dataclass
class EvalRecord:
    """单次目标函数评估记录。"""

    params: dict[str, float]
    objective: float
    metrics: dict[str, Any]
    elapsed_s: float
    timestamp: str
    feasible: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": dict(self.params),
            "objective": float(self.objective),
            "metrics": dict(self.metrics),
            "elapsed_s": float(self.elapsed_s),
            "timestamp": str(self.timestamp),
            "feasible": bool(self.feasible),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalRecord":
        params_raw = data["params"]
        if not isinstance(params_raw, Mapping):
            raise ValueError("EvalRecord.params 必须为 dict")
        metrics_raw = data.get("metrics", {})
        if not isinstance(metrics_raw, Mapping):
            metrics_raw = {}
        return cls(
            params={str(k): float(v) for k, v in params_raw.items()},
            objective=float(data["objective"]),
            metrics=dict(metrics_raw),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            timestamp=str(data.get("timestamp", "")),
            feasible=bool(data.get("feasible", True)),
        )


def _normalize_scalar(
    value: float,
    lo: float | None = None,
    hi: float | None = None,
    round_digits: int | None = None,
) -> float:
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"参数值必须为有限实数，收到: {value!r}")
    if lo is not None and hi is not None:
        if val < lo:
            val = lo
        elif val > hi:
            val = hi
    if round_digits is not None:
        val = round(val, round_digits) + 0.0  # 消除 -0.0
        if lo is not None and hi is not None:
            if val < lo:
                val = lo
            elif val > hi:
                val = hi
    return float(val)


def params_from_vector(
    x: Sequence[float] | np.ndarray,
    names: Sequence[str],
    bounds: Bounds | None = None,
    round_digits: int | None = None,
) -> dict[str, float]:
    """按给定参数名顺序把一维向量转为参数字典，可选裁剪到 bounds 并取整。"""
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size != len(names):
        raise ValueError(f"向量长度 {arr.size} 与参数名数量 {len(names)} 不一致")
    params: dict[str, float] = {}
    for name, val in zip(names, arr):
        lo = hi = None
        if bounds is not None and name in bounds:
            lo, hi = float(bounds[name][0]), float(bounds[name][1])
        params[str(name)] = _normalize_scalar(float(val), lo=lo, hi=hi, round_digits=round_digits)
    return params


def vector_from_params(p: Mapping[str, float], names: Sequence[str]) -> np.ndarray:
    """按给定参数名顺序把参数字典转为 1D float ndarray。"""
    missing = [name for name in names if name not in p]
    if missing:
        raise KeyError(f"参数字典缺少必要键: {missing}")
    vec = np.asarray([float(p[name]) for name in names], dtype=float)
    if not np.all(np.isfinite(vec)):
        raise ValueError(f"参数字典包含非有限数值: {p}")
    return vec


class OptimizationRunner:
    """面向串行仿真的优化器运行器：缓存 + JSONL 日志 + 断点续跑 + 算法适配。"""

    def __init__(
        self,
        evaluate: EvaluateFn,
        bounds: Bounds,
        log_path: str | Path,
        seed: int = 42,
        round_digits: int = 4,
        minimize: bool = True,
        load_existing: bool = True,
    ) -> None:
        if not callable(evaluate):
            raise TypeError("evaluate 必须为可调用对象")
        if not bounds:
            raise ValueError("bounds 不能为空")

        validated_bounds: Bounds = {}
        for name, pair in bounds.items():
            if len(pair) != 2:
                raise ValueError(f"参数 {name!r} 的界必须为 (lo, hi) 二元组")
            lo, hi = float(pair[0]), float(pair[1])
            if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
                raise ValueError(f"参数 {name!r} 的界非法: ({lo}, {hi})，要求有限且 hi > lo")
            validated_bounds[str(name)] = (lo, hi)

        self.evaluate: EvaluateFn = evaluate
        self.bounds: Bounds = validated_bounds
        self.param_names: tuple[str, ...] = tuple(validated_bounds.keys())
        self.lb: np.ndarray = np.asarray([validated_bounds[k][0] for k in self.param_names], dtype=float)
        self.ub: np.ndarray = np.asarray([validated_bounds[k][1] for k in self.param_names], dtype=float)
        self.log_path: Path = Path(log_path)
        self.seed: int = int(seed)
        self.round_digits: int = int(round_digits)
        self.minimize: bool = bool(minimize)

        self.cache: dict[tuple[float, ...], EvalRecord] = {}
        self.records: list[EvalRecord] = []
        self.n_eval: int = 0
        self.n_cached: int = 0
        self.n_errors: int = 0
        self.loaded_count: int = 0
        self.skipped_lines: int = 0

        if load_existing and self.log_path.is_file():
            self.resume(self.log_path)

    def _make_key(self, params: Mapping[str, float]) -> tuple[float, ...]:
        """以取整后的参数元组作为稳定缓存键。"""
        return tuple(
            _normalize_scalar(float(params[name]), round_digits=self.round_digits)
            for name in self.param_names
        )

    def _append_jsonl(self, payload: Mapping[str, Any]) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(_to_jsonable(payload), ensure_ascii=False)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def resume(self, log_path: str | Path | None = None) -> int:
        """从已有 JSONL 日志恢复缓存，自动跳过空行、损坏行与失败 error 记录。"""
        path = Path(log_path) if log_path is not None else self.log_path
        if not path.is_file():
            return 0

        loaded = 0
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    self.skipped_lines += 1
                    continue

                if not isinstance(data, Mapping):
                    self.skipped_lines += 1
                    continue

                # 跳过错误记录，避免缓存失败评估
                if data.get("status") == "error" or "error" in data:
                    continue

                obj_val = data.get("objective")
                params_raw = data.get("params")
                if obj_val is None or not isinstance(params_raw, Mapping):
                    self.skipped_lines += 1
                    continue
                if any(name not in params_raw for name in self.param_names):
                    self.skipped_lines += 1
                    continue

                try:
                    objective = float(obj_val)
                    if not math.isfinite(objective):
                        self.skipped_lines += 1
                        continue
                    norm_params = {
                        name: _normalize_scalar(float(params_raw[name]), round_digits=self.round_digits)
                        for name in self.param_names
                    }
                    record = EvalRecord(
                        params=norm_params,
                        objective=objective,
                        metrics=dict(data.get("metrics", {}) or {})
                        if isinstance(data.get("metrics", {}), Mapping)
                        else {},
                        elapsed_s=float(data.get("elapsed_s", 0.0)),
                        timestamp=str(data.get("timestamp", "")),
                        feasible=bool(data.get("feasible", True)),
                    )
                    key = self._make_key(norm_params)
                except (TypeError, ValueError):
                    self.skipped_lines += 1
                    continue

                self.cache[key] = record
                self.records.append(record)
                loaded += 1

        self.loaded_count += loaded
        return loaded

    def evaluate_fn(self, x: np.ndarray | Sequence[float]) -> float:
        """单点评估入口：裁剪取整 -> 查缓存 -> 未命中则调用 evaluate 并追加 JSONL 日志。"""
        params = params_from_vector(
            x,
            self.param_names,
            bounds=self.bounds,
            round_digits=self.round_digits,
        )
        key = self._make_key(params)
        cached = self.cache.get(key)
        if cached is not None:
            self.n_cached += 1
            return float(cached.objective)

        t0 = time.perf_counter()
        timestamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        try:
            raw_result = self.evaluate(dict(params))
            if not isinstance(raw_result, Mapping) or "objective" not in raw_result:
                raise ValueError(
                    "evaluate(params) 返回值必须为包含 'objective' 键的 dict"
                )
            objective = float(raw_result["objective"])
            if math.isnan(objective):
                raise ValueError("evaluate(params) 返回了 NaN objective")
            metrics_raw = raw_result.get("metrics", {})
            metrics = dict(metrics_raw) if isinstance(metrics_raw, Mapping) else {"raw_metrics": metrics_raw}
            feasible = bool(raw_result.get("feasible", True))
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 6)
            self.n_errors += 1
            self._append_jsonl(
                {
                    "params": params,
                    "objective": None,
                    "metrics": {},
                    "elapsed_s": elapsed,
                    "timestamp": timestamp,
                    "feasible": False,
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise

        elapsed = round(time.perf_counter() - t0, 6)
        record = EvalRecord(
            params=params,
            objective=objective,
            metrics=metrics,
            elapsed_s=elapsed,
            timestamp=timestamp,
            feasible=feasible,
        )
        self._append_jsonl(record.to_dict())
        self.cache[key] = record
        self.records.append(record)
        self.n_eval += 1
        return objective

    def evaluate_batch(self, X: np.ndarray) -> np.ndarray:
        """串行批量评估包装，满足 optimizers.py 的 func(X) -> (n, 1) float ndarray 约定。"""
        X_arr = np.atleast_2d(np.asarray(X, dtype=float))
        if X_arr.shape[1] != len(self.param_names):
            raise ValueError(
                f"输入矩阵列数 {X_arr.shape[1]} 与参数维度 {len(self.param_names)} 不一致"
            )
        sign = 1.0 if self.minimize else -1.0
        values = [sign * self.evaluate_fn(row) for row in X_arr]
        return np.asarray(values, dtype=float).reshape(-1, 1)

    def best_record(self) -> EvalRecord | None:
        """返回当前缓存中目标值最优的评估记录（若为空返回 None）。"""
        if not self.cache:
            return None
        if self.minimize:
            return min(self.cache.values(), key=lambda r: r.objective)
        return max(self.cache.values(), key=lambda r: r.objective)

    def _normalize_init_X(self, init_X: Any) -> np.ndarray | None:
        if init_X is None:
            return None
        if isinstance(init_X, Mapping):
            arr = vector_from_params(init_X, self.param_names)[None, :]
        elif isinstance(init_X, Sequence) and len(init_X) > 0 and isinstance(init_X[0], Mapping):
            arr = np.vstack([vector_from_params(item, self.param_names) for item in init_X])
        else:
            arr = np.atleast_2d(np.asarray(init_X, dtype=float))
        if arr.shape[1] != len(self.param_names):
            raise ValueError(
                f"init_X 列数 {arr.shape[1]} 与参数维度 {len(self.param_names)} 不一致"
            )
        return np.clip(arr, self.lb, self.ub)

    def run(
        self,
        method: str = "de",
        n_eval: int = 60,
        popsize: int = 10,
        seed: int | None = None,
        init_X: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """调用 optimizers.py 中的单目标优化器并返回结构化结果摘要。"""
        method_key = method.strip().lower()
        if method_key not in SUPPORTED_METHODS:
            raise ValueError(f"不支持的优化方法 {method!r}，可选: {SUPPORTED_METHODS}")
        if n_eval < 1:
            raise ValueError(f"n_eval 必须 >= 1，收到: {n_eval}")
        if popsize < 2:
            raise ValueError(f"popsize 必须 >= 2，收到: {popsize}")

        opt_mod = _load_optimizers_module()
        run_seed = self.seed if seed is None else int(seed)
        init_arr = self._normalize_init_X(init_X)

        t0 = time.perf_counter()
        n_eval_before = self.n_eval
        n_cached_before = self.n_cached
        extra_kwargs = dict(kwargs)

        if method_key == "de":
            res = opt_mod.de(
                self.evaluate_batch,
                self.lb,
                self.ub,
                n_eval=n_eval,
                popsize=popsize,
                init_X=init_arr,
                seed=run_seed,
                **extra_kwargs,
            )
        elif method_key == "pso":
            res = opt_mod.pso(
                self.evaluate_batch,
                self.lb,
                self.ub,
                n_eval=n_eval,
                popsize=popsize,
                seed=run_seed,
                **extra_kwargs,
            )
        elif method_key == "ga":
            res = opt_mod.ga(
                self.evaluate_batch,
                self.lb,
                self.ub,
                n_eval=n_eval,
                popsize=popsize,
                seed=run_seed,
                **extra_kwargs,
            )
        else:  # cmaes
            x0 = extra_kwargs.pop("x0", None)
            sigma0 = extra_kwargs.pop("sigma0", None)
            if x0 is None:
                x0_arr = init_arr[0] if init_arr is not None else 0.5 * (self.lb + self.ub)
            elif isinstance(x0, Mapping):
                x0_arr = vector_from_params(x0, self.param_names)
            else:
                x0_arr = np.asarray(x0, dtype=float).ravel()
            if sigma0 is None:
                sigma0 = float(opt_mod.suggest_sigma0(self.lb, self.ub))
            res = opt_mod.cmaes(
                self.evaluate_batch,
                x0=x0_arr,
                sigma0=float(sigma0),
                lb=self.lb,
                ub=self.ub,
                n_eval=n_eval,
                popsize=popsize,
                seed=run_seed,
                **extra_kwargs,
            )

        elapsed_s = round(time.perf_counter() - t0, 6)
        sign = 1.0 if self.minimize else -1.0
        best_params = params_from_vector(
            res.x,
            self.param_names,
            bounds=self.bounds,
            round_digits=self.round_digits,
        )
        best_objective = float(res.f) * sign
        history = [float(v) * sign for v in res.history]
        run_n_eval = self.n_eval - n_eval_before
        run_n_cached = self.n_cached - n_cached_before

        return {
            "method": method_key,
            "algorithm": str(res.algorithm),
            "best_params": best_params,
            "best_objective": best_objective,
            "history": history,
            "n_eval": run_n_eval,
            "n_total_evals": int(res.n_evals),
            "elapsed_s": elapsed_s,
            "log_path": str(self.log_path),
            "n_cached": run_n_cached,
            "meta": dict(res.meta),
        }


def _build_demo_problem() -> tuple[Bounds, dict[str, float], EvaluateFn]:
    """构造 5 维贴片天线参数风格的解析测试函数（归一化 Sphere）。"""
    bounds: Bounds = {
        "patch_W": (20.0, 40.0),
        "patch_L": (20.0, 40.0),
        "inset": (2.0, 12.0),
        "feed_w": (1.0, 5.0),
        "notch_g": (0.2, 2.0),
    }
    target = {
        "patch_W": 30.5,
        "patch_L": 28.0,
        "inset": 7.0,
        "feed_w": 3.0,
        "notch_g": 1.0,
    }

    def evaluate(params: dict[str, float]) -> dict[str, Any]:
        sq_terms = {}
        total = 0.0
        for name, (lo, hi) in bounds.items():
            norm_diff = (params[name] - target[name]) / (hi - lo)
            term = norm_diff * norm_diff
            sq_terms[name] = round(term, 8)
            total += term
        return {
            "objective": float(total),
            "metrics": {
                "l2_norm": float(math.sqrt(total)),
                "sq_terms": sq_terms,
            },
        }

    return bounds, target, evaluate


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="OptimizationRunner CLI（用于解析函数自检与演示）"
    )
    parser.add_argument("--demo", action="store_true", help="运行 5 维解析函数优化演示")
    parser.add_argument(
        "--method",
        choices=list(SUPPORTED_METHODS),
        default="de",
        help="优化算法 (de/pso/ga/cmaes)",
    )
    parser.add_argument("--n-eval", type=int, default=40, help="目标评估预算")
    parser.add_argument("--popsize", type=int, default=8, help="种群大小")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument(
        "--log-path",
        type=str,
        default=None,
        help="JSONL 日志输出路径（默认写入 optlib/demo_eval.jsonl）",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="若日志已存在则从日志恢复缓存（默认 demo 清空旧默认日志以干净演示）",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.demo:
        print("请指定 --demo 运行解析函数演示，例如: python optlib/optimizer_adapter.py --demo --method de --n-eval 40")
        return 0

    bounds, target, evaluate = _build_demo_problem()
    default_log = Path(__file__).resolve().parent / "demo_eval.jsonl"
    log_path = Path(args.log_path) if args.log_path else default_log
    if not args.resume and args.log_path is None and log_path.exists():
        log_path.unlink()

    runner = OptimizationRunner(
        evaluate=evaluate,
        bounds=bounds,
        log_path=log_path,
        seed=args.seed,
        load_existing=args.resume,
    )
    summary = runner.run(
        method=args.method,
        n_eval=args.n_eval,
        popsize=args.popsize,
        seed=args.seed,
    )
    output = {
        "target_params": target,
        "result": summary,
    }
    print(json.dumps(_to_jsonable(output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
