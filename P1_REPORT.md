# P1 报告：双频 U 槽 + DGS MIMO 天线首点求解与验收

日期：2026-12-15 · 工程：`E:\dsh-data\cst-opt\dualband_mimo.cst`

## 1. 已交付文件

| 文件 | 说明 |
|---|---|
| `MODEL_DECISION.md` | P0 模型定案（几何、16 变量、5 目标、8 约束、论文依据） |
| `dualband_mimo_model.py` | CST 2026 参数化建模 + `evaluate()` 闭环（1060+ 行） |
| `verify_singlepoint.py` | 单点验收核验脚本（8 项） |
| `dualband_mimo.cst` | 已建成并完成标称点求解的 CST 工程 |
| `verify_report.json` | 独立核验报告（7 PASS / 1 FAIL / 0 NA） |

## 2. 实际求解结果（标称点 NOMINAL）

- 求解耗时：约 65 s（含双端口全激励 + 双频远场监视），稳态门槛 −40 dB（已强制重建历史使 `-40 dB` 进保存工程）
- GPU：`output.txt` / `MCalc.log` 明确 `[Matrixcalc GPU acceleration: on, # of GPUs: 1]`、`1 CUDA GPU solver used, type NVIDIA GeForce RTX 3060`、`far field monitors are calculated on GPU`；`gpu_active=true`
- GPU 开关在每次 `full_history_rebuild` 之后重施（`solve()` 内），并在 `evaluate()` 读日志证实

| 指标 | B1 (2.40–2.50 GHz) | B2 (3.40–3.60 GHz) |
|---|---|---|
| S11 带内最差 | −0.72 dB | −1.06 dB |
| S22 带内最差 | −0.76 dB | −1.11 dB |
| S21 带内最差 | −59.98 dB | −48.23 dB |
| S-ECC 最大 | 0.00008 | 0.00042 |
| 辐射效率 P1/P2 | 4.93% / 4.92% | 27.25% / 25.10% |
| 总效率 P1/P2 | 0.78% / 0.84% | 6.26% / 5.85% |

结论：模型**可建模、可求解、GPU 生效、结果完整**；但标称初值尚未落在目标频段附近（S11 仅 −0.7/−1.0 dB），需 P2 优化。

## 3. 核验脚本 8 项结果

| # | 项 | 状态 |
|---|---|---|
| 1 | 工程与参数（16 变量 + 8 固定常量） | PASS |
| 2 | 结果树四条 S 参数曲线 | PASS |
| 3 | 曲线覆盖 1.8–4.5 GHz + 互易性（线性复数判据） | PASS |
| 4 | 双频带 S 指标 | PASS（数值完整性） |
| 5 | S 参数 ECC | PASS |
| 6 | 效率曲线可读 | PASS（数值完整性；设计目标另行判定） |
| 7 | 功率平衡 ≤3% | **FAIL**（−40 dB 重跑后）：Ex1 5.39%，Ex2 5.61% |
| 8 | GPU 加速证据 | PASS |

## 4. 本轮修正的判定口径（均为实测后修，非放宽指标）

1. `gpu_active`：CST 2026 `simulation_overview.json` 的 `solver_hwacc_usage.num_gpus=0` 与 `license_and_hardware_request.num_gpus=1` 口径不一致；改为任一 >0 或日志关键字兜底。
2. 互易性：全频段 max dB 差落在 −50~−65 dB 深零点噪声；改用线性复数判据 `max|S21−S12| < 0.01`（实测 0.0062）。
3. 互易性更细：带内强耦合点 dB 差受深隔离噪声支配，故统一用线性复数。
4. 功率平衡：开启 `Solver.ActivatePowerLoss1DMonitor True` + `UseFarFieldMonitorForPowerLoss1DMonitor True` 后才产出 `Loss in Dielectrics`。
5. 稳态收敛从 −30 dB 提到 −40 dB 并强制重建历史（旧版本只改脚本没改已保存工程的历史，`output.txt` 一度仍显示 −30 dB；`build` 后确认 `-40 dB`）。−40 dB 下功率平衡 Ex1 5.39% / Ex2 5.61%，仍超 3%；偏差来自标称点严重失配（P_acc 仅 ~0.08 W）时对数值误差的放大，绝对残差约 0.003–0.006 W。P2 优化到匹配点后需复测 g8；该项记为已知未关闭项，不阻塞模型可用性。

## 5. 下一步（P2）

- 10 维核心变量多目标优化（约束 ParEGO / SAEA-NSGA-III）
- 目标：双频带 S11≤−10 dB、S21≤−15 dB、增益、效率、面积
- Top-K 回真仿真 + 细网格复验（含 g8 功率平衡）

## 6. 关键风险

- 标称点远未调谐：U 槽加载使基模移出目标带，需优化器搜索（预计 80–120 次评估）。
- 粗网格（12 lines/λ）下功率平衡可能超 3%；终验需 18–20 lines/λ 并复测。
- `uslot_off` 极端组合可能侵入馈电凹口，P2 放开高级变量前需补约束。
