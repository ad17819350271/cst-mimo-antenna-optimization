#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
test_optimizer_adapter.py — OptimizationRunner 单元测试（仅依赖 Python 标准库 unittest 与 numpy）。

可直接运行：
    python optlib/test_optimizer_adapter.py
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# 允许直接 `python optlib/test_optimizer_adapter.py` 或 `python -m unittest` 运行
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from optimizer_adapter import (  # noqa: E402
    Bounds,
    EvalRecord,
    OptimizationRunner,
    params_from_vector,
    vector_from_params,
)


PATCH_BOUNDS: Bounds = {
    "patch_W": (20.0, 40.0),
    "patch_L": (20.0, 40.0),
    "inset": (2.0, 12.0),
    "feed_w": (1.0, 5.0),
    "notch_g": (0.2, 2.0),
}

PATCH_TARGET = {
    "patch_W": 30.0,
    "patch_L": 28.0,
    "inset": 7.0,
    "feed_w": 3.0,
    "notch_g": 1.0,
}


def make_sphere_evaluator(bounds: Bounds, target: dict[str, float]):
    """构造 5 维归一化球面解析目标函数及调用计数器。"""
    calls: list[dict[str, float]] = []

    def evaluate(params: dict[str, float]) -> dict:
        calls.append(dict(params))
        total = 0.0
        for name, (lo, hi) in bounds.items():
            diff = (params[name] - target[name]) / (hi - lo)
            total += diff * diff
        return {
            "objective": float(total),
            "metrics": {
                "l2": np.float64(np.sqrt(total)),
                "dim": np.int64(len(bounds)),
            },
        }

    return evaluate, calls


class TestVectorParamHelpers(unittest.TestCase):
    def test_roundtrip_and_order_clip_round(self):
        names = list(PATCH_BOUNDS.keys())
        vec = np.array([15.0, 45.0, 7.12346, 2.99999, -0.00001])
        params = params_from_vector(vec, names, bounds=PATCH_BOUNDS, round_digits=4)
        self.assertEqual(list(params.keys()), names)
        self.assertEqual(params["patch_W"], 20.0)  # clipped to lower
        self.assertEqual(params["patch_L"], 40.0)  # clipped to upper
        self.assertEqual(params["inset"], 7.1235)  # rounded
        self.assertEqual(params["feed_w"], 3.0)
        self.assertEqual(params["notch_g"], 0.2)  # clipped to lower

        vec_back = vector_from_params(params, names)
        np.testing.assert_allclose(vec_back, [20.0, 40.0, 7.1235, 3.0, 0.2])

    def test_vector_from_params_missing_key_raises(self):
        with self.assertRaises(KeyError):
            vector_from_params({"patch_W": 30.0}, ["patch_W", "patch_L"])


class TestOptimizationRunner(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.TemporaryDirectory(prefix="_test_optlib_", dir=_THIS_DIR)
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self):
        self._tmpdir.cleanup()

    def test_cache_hit_does_not_reinvoke_evaluate(self):
        evaluate, calls = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        log_path = self.tmp_path / "cache_test.jsonl"
        runner = OptimizationRunner(
            evaluate=evaluate,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            round_digits=4,
        )

        x1 = np.array([30.00001, 28.00004, 7.0, 3.0, 1.0])
        x2 = np.array([30.00004, 27.99996, 7.0, 3.0, 1.0])  # 取整到 4 位后与 x1 相同
        x_oob_1 = np.array([10.0, 50.0, 7.0, 3.0, 1.0])
        x_oob_2 = np.array([19.5, 41.2, 7.0, 3.0, 1.0])  # 裁剪到边界后与 x_oob_1 相同

        v1 = runner.evaluate_fn(x1)
        v2 = runner.evaluate_fn(x2)
        self.assertAlmostEqual(v1, v2, places=12)
        self.assertEqual(len(calls), 1)
        self.assertEqual(runner.n_eval, 1)
        self.assertEqual(runner.n_cached, 1)

        vo1 = runner.evaluate_fn(x_oob_1)
        vo2 = runner.evaluate_fn(x_oob_2)
        self.assertAlmostEqual(vo1, vo2, places=12)
        self.assertEqual(len(calls), 2)
        self.assertEqual(runner.n_eval, 2)
        self.assertEqual(runner.n_cached, 2)

        # 日志应只写入 2 条真实评估记录
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 2)

    def test_jsonl_persistence_and_resume_with_corrupt_lines(self):
        evaluate1, calls1 = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        log_path = self.tmp_path / "resume_test.jsonl"
        runner1 = OptimizationRunner(
            evaluate=evaluate1,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            round_digits=4,
        )

        x_a = np.array([30.0, 28.0, 7.0, 3.0, 1.0])
        x_b = np.array([25.0, 32.0, 5.0, 2.5, 0.8])
        val_a = runner1.evaluate_fn(x_a)
        val_b = runner1.evaluate_fn(x_b)
        self.assertEqual(len(calls1), 2)

        # 检查已落盘字段完整性
        raw_rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(raw_rows), 2)
        for row in raw_rows:
            for key in ("params", "objective", "metrics", "elapsed_s", "timestamp", "feasible"):
                self.assertIn(key, row)

        # 人为注入损坏 JSON 行、空行与 error 记录，检验续跑鲁棒性
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write("\n")
            fh.write("{corrupted json truncated...\n")
            fh.write('"just a string"\n')
            fh.write(
                json.dumps(
                    {
                        "params": PATCH_TARGET,
                        "objective": None,
                        "metrics": {},
                        "elapsed_s": 0.01,
                        "timestamp": "2026-12-15T00:00:00+08:00",
                        "feasible": False,
                        "status": "error",
                        "error": "RuntimeError: CST timeout",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

        # 新 runner 从旧日志恢复缓存
        evaluate2, calls2 = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        runner2 = OptimizationRunner(
            evaluate=evaluate2,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            round_digits=4,
            load_existing=True,
        )
        self.assertEqual(runner2.loaded_count, 2)
        self.assertEqual(runner2.skipped_lines, 2)

        # 命中缓存，不应触发 evaluate2
        self.assertAlmostEqual(runner2.evaluate_fn(x_a), val_a, places=12)
        self.assertAlmostEqual(runner2.evaluate_fn(x_b), val_b, places=12)
        self.assertEqual(len(calls2), 0)
        self.assertEqual(runner2.n_eval, 0)
        self.assertEqual(runner2.n_cached, 2)

        # 新点才会触发 evaluate2
        x_c = np.array([35.0, 24.0, 9.0, 4.0, 1.5])
        runner2.evaluate_fn(x_c)
        self.assertEqual(len(calls2), 1)
        self.assertEqual(runner2.n_eval, 1)

    def test_exception_logs_error_and_reraises(self):
        fail_state = {"should_fail": True}

        def flaky_evaluate(params: dict[str, float]) -> dict:
            if fail_state["should_fail"]:
                raise RuntimeError("模拟 CST 仿真失败")
            return {"objective": 0.123, "metrics": {"s11_db": -18.5}}

        log_path = self.tmp_path / "error_test.jsonl"
        runner = OptimizationRunner(
            evaluate=flaky_evaluate,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
        )
        x = np.array([30.0, 28.0, 7.0, 3.0, 1.0])
        with self.assertRaises(RuntimeError):
            runner.evaluate_fn(x)

        self.assertEqual(runner.n_eval, 0)
        self.assertEqual(runner.n_errors, 1)
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["status"], "error")
        self.assertIn("RuntimeError", rows[0]["error"])
        self.assertIsNone(rows[0]["objective"])

        # 失败点不应被缓存，修复后再次评估应成功
        fail_state["should_fail"] = False
        val = runner.evaluate_fn(x)
        self.assertAlmostEqual(val, 0.123, places=12)
        self.assertEqual(runner.n_eval, 1)
        self.assertEqual(runner.n_cached, 0)

    def test_batch_interface_and_serial_dedup(self):
        evaluate, calls = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        log_path = self.tmp_path / "batch_test.jsonl"
        runner = OptimizationRunner(
            evaluate=evaluate,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            round_digits=4,
        )

        X = np.array(
            [
                [30.0, 28.0, 7.0, 3.0, 1.0],
                [25.0, 25.0, 5.0, 2.0, 0.5],
                [30.00002, 28.00001, 7.0, 3.0, 1.0],  # 与第 0 行取整后重复
                [35.0, 35.0, 9.0, 4.0, 1.5],
                [25.0, 25.0, 5.0, 2.0, 0.5],  # 与第 1 行完全重复
            ]
        )
        F = runner.evaluate_batch(X)
        self.assertEqual(F.shape, (5, 1))
        self.assertEqual(F.dtype, np.float64)
        self.assertAlmostEqual(float(F[0, 0]), float(F[2, 0]), places=12)
        self.assertAlmostEqual(float(F[1, 0]), float(F[4, 0]), places=12)

        # 5 行中只有 3 个唯一点，evaluate 只能被调用 3 次，缓存命中 2 次
        self.assertEqual(len(calls), 3)
        self.assertEqual(runner.n_eval, 3)
        self.assertEqual(runner.n_cached, 2)
        lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(lines), 3)

    def test_de_converges_on_5d_sphere_and_counts_reasonable(self):
        evaluate, calls = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        log_path = self.tmp_path / "de_sphere.jsonl"
        runner = OptimizationRunner(
            evaluate=evaluate,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            seed=42,
            round_digits=4,
        )

        n_eval_budget = 40
        popsize = 8
        res = runner.run(method="de", n_eval=n_eval_budget, popsize=popsize, seed=42)

        for key in (
            "method",
            "best_params",
            "best_objective",
            "history",
            "n_eval",
            "elapsed_s",
            "log_path",
            "n_cached",
        ):
            self.assertIn(key, res)

        self.assertEqual(res["method"], "de")
        self.assertEqual(list(res["best_params"].keys()), list(PATCH_BOUNDS.keys()))
        # 在 5 维归一化球面函数上，40 次评估（popsize=8）下 DE 应明显收敛到较小目标值
        self.assertLess(res["best_objective"], 0.05)
        self.assertGreaterEqual(len(res["history"]), 2)
        self.assertLessEqual(res["history"][-1], res["history"][0] + 1e-12)

        # 评估次数与日志行数严格一致且在预算合理范围内（DE 整代结束检查预算）
        log_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(log_lines), res["n_eval"])
        self.assertEqual(len(calls), res["n_eval"])
        self.assertEqual(res["n_eval"] + res["n_cached"], res["n_total_evals"])
        self.assertLessEqual(res["n_total_evals"], n_eval_budget + popsize)

        # 最优参数在 bounds 内，且命中缓存可得到相同目标值
        for k, (lo, hi) in PATCH_BOUNDS.items():
            self.assertGreaterEqual(res["best_params"][k], lo)
            self.assertLessEqual(res["best_params"][k], hi)
        best_vec = vector_from_params(res["best_params"], list(PATCH_BOUNDS.keys()))
        cached_val = runner.evaluate_fn(best_vec)
        self.assertAlmostEqual(cached_val, res["best_objective"], places=12)
        self.assertEqual(len(calls), res["n_eval"])  # 确认来自缓存未新增调用

    def test_de_hot_start_with_init_X_and_resume_reuse(self):
        evaluate, calls = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        log_path = self.tmp_path / "de_hotstart.jsonl"
        runner = OptimizationRunner(
            evaluate=evaluate,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            seed=7,
        )
        # 注入接近目标的热启动点
        init_points = [
            {"patch_W": 30.2, "patch_L": 28.1, "inset": 7.0, "feed_w": 3.0, "notch_g": 1.0}
        ]
        res1 = runner.run(method="de", n_eval=24, popsize=8, seed=7, init_X=init_points)
        self.assertLess(res1["best_objective"], 0.005)
        first_calls = len(calls)

        # 新 runner 从日志恢复并用完全相同的 seed 和预算重跑，应 100% 命中缓存（0 次新评估）
        evaluate2, calls2 = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
        runner2 = OptimizationRunner(
            evaluate=evaluate2,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            seed=7,
            load_existing=True,
        )
        res2 = runner2.run(method="de", n_eval=24, popsize=8, seed=7, init_X=init_points)
        self.assertEqual(len(calls2), 0)
        self.assertEqual(res2["n_eval"], 0)
        self.assertEqual(res2["n_cached"], res1["n_total_evals"])
        self.assertAlmostEqual(res2["best_objective"], res1["best_objective"], places=12)
        self.assertGreater(first_calls, 0)

    def test_all_supported_methods_run_cleanly(self):
        for method in ("pso", "ga", "cmaes"):
            with self.subTest(method=method):
                evaluate, calls = make_sphere_evaluator(PATCH_BOUNDS, PATCH_TARGET)
                log_path = self.tmp_path / f"{method}_smoke.jsonl"
                runner = OptimizationRunner(
                    evaluate=evaluate,
                    bounds=PATCH_BOUNDS,
                    log_path=log_path,
                    seed=123,
                )
                res = runner.run(method=method, n_eval=24, popsize=6, seed=123)
                self.assertEqual(res["method"], method)
                self.assertGreater(res["n_eval"], 0)
                self.assertEqual(len(calls), res["n_eval"])
                self.assertLessEqual(res["n_total_evals"], 24 + 6)
                self.assertIsInstance(res["best_objective"], float)
                self.assertIsInstance(runner.best_record(), EvalRecord)

    def test_maximize_mode(self):
        def neg_sphere(params: dict[str, float]) -> dict:
            val = 0.0
            for name, (lo, hi) in PATCH_BOUNDS.items():
                d = (params[name] - PATCH_TARGET[name]) / (hi - lo)
                val -= d * d
            return {"objective": float(val), "metrics": {}}

        log_path = self.tmp_path / "max_test.jsonl"
        runner = OptimizationRunner(
            evaluate=neg_sphere,
            bounds=PATCH_BOUNDS,
            log_path=log_path,
            minimize=False,
            seed=42,
        )
        res = runner.run(method="de", n_eval=40, popsize=8, seed=42)
        # 最大值接近 0.0
        self.assertGreater(res["best_objective"], -0.05)
        self.assertLessEqual(res["best_objective"], 0.0)
        self.assertGreaterEqual(res["history"][-1], res["history"][0] - 1e-12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
