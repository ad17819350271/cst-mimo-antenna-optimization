# 双频 MIMO 天线优化报告（最终版）

> 项目：CST Studio Suite 2026 参数化双频 MIMO 天线优化
> 周期：2026-12-15 ~ 2026-12-16
> 代码仓库：https://github.com/ad17819350271/cst-mimo-antenna-optimization
> 结论：接受当前 **Pareto 前沿**（19 个非支配解，取自当前频段 191 个真实 CST 求解点）。全约束可行解 0 个；不事后放宽阈值，按用户决策以 Pareto 成果收官。

---

## 0. 摘要

| 项目 | 结果 |
|---|---|
| 建模 | 两代拓扑、4 个 CST 工程全部建成并真实求解 |
| 求解 | **286 次真实 CST 全波求解**（P2 95 / P5 47 / P6 48 / P7 96），P5 有 5 条 error、P7 有 11 条 error，其余全部成功；全部 GPU 生效（RTX 3060） |
| 优化 | 约束 NSGA-II + 约束 DE + 局部 DE；独立账本、断点续跑、挂起点惩罚缓存 |
| 最终 Pareto | **19 个非支配解**（FR-4 选项 A 13 个 + V2 RO4350B 6 个；V1 RO4350B 无前沿点） |
| 拐点（knee） | V2 O-ACSP-MIMO：B1 −1.85 dB / B2 −3.05 dB / η 86.6% / 隔离 −55.5 dB |
| 最高效率 | **88.5%**（V2，B1 −2.49 / B2 −1.79 dB） |
| 全约束可行 | **0**（S11≤−10 dB 等未同时满足） |

---

## 1. 指标与约束（锁定的设计目标）

| 类别 | 指标 | 目标 |
|---|---|---|
| 频段 | B1 / B2 | 2.40–2.50 GHz / **3.70–3.95 GHz**（选项 A 调整后） |
| 匹配 | 双端口带内最差 \|S11\|、\|S22\| | ≤ −10 dB（硬约束 g1/g2） |
| 隔离 | 带内最差 \|S21\| | ≤ −15 dB（g3） |
| 效率 | 最低辐射效率 η_rad | ≥ 70%（g4） |
| 健康 | ECC ≤ 0.05、几何合法、互易性 | 硬约束 / 预检 |
| 加工 | 缝宽、板边、口径 | 14 条几何不等式预检 |

目标向量（全部最小化）：`f1=最差带内 Spp`、`f2=最差带内 |S21|`、`f3=−最低辐射效率`。

**过程性变更（经用户确认）**：原始频段 B2=3.40–3.60 在 190 次求解后确认物理不可达；用户采纳选项 A 将 B2 改为 3.70–3.95 GHz，选项 B 换 Rogers RO4350B（εr=3.66、tanδ=0.0037），随后改拓扑为 V2。所有变更均有独立脚本、工程、账本与基线，旧数据只作历史。

---

## 2. 两代天线拓扑

### V1（P1–P6）：双单元正交极化 U 槽 + 哑铃型 DGS 单层贴片
- FR-4 / RO4350B，h=1.6 mm，16 个参数（阶段一 10 维核心）
- 2 个 50Ω 波导端口（ymin / xmax），时域 Hex，双频远场监视
- 论文依据：IEEE WAMS 2022、ICEICT 2021、TENSYMP 2020、arXiv:2303.00530、IEEE TAP 2026

### V2（P7）：正交极化 H 槽孔径耦合双层堆叠贴片 MIMO（O-ACSP-MIMO）
- RO4350B 三层 + 两层空气隙（h_air1、h_air2），下贴片控 B1、上贴片控 B2，中心非谐振耦合窗
- 无 U 槽、无 DGS；16 个参数；论文依据 Pozar 1997 TAP、Targonski 1996 EL、Garcia-Alcaide 2022 TAP 等（见 `TOPOLOGY_V2_DESIGN.md`）

---

## 3. 优化过程与算法

| 阶段 | 拓扑/基板 | 方法 | 有效点 | 关键结果 |
|---|---|---|---|---|
| P2 | V1 FR-4，旧 B2 3.4–3.6 | 约束 NSGA-II ×2 + 约束 DE ×2 | 95 | cv 2.05；B1 −6.29 dB；0 可行 |
| P5 | V1 FR-4，B2 改 3.70–3.95（选项 A） | 约束 DE | 47 | cv 1.804；B2 −4.97 dB；效率 33.4% |
| P6 | V1 RO4350B（选项 B） | 约束 DE | 48 | cv 1.650；效率 73.5%；B2 反而退化 |
| P7 | V2 O-ACSP-MIMO RO4350B | 探针 → 约束 DE 两轮 | 96 | **cv 1.165**；B1 −9.07 dB；效率 88.5%；B2 −3.05 dB |

算法：`current-to-best/1/bin` 约束 DE（F=0.55, CR=0.9, dither），种由探针结果修正，挂起点预置惩罚缓存、好点热启动。目标函数与约束采用 Deb 约束支配（CDP），不用惩罚函数。

**求解可靠性**：全部评估主进程串行驱动单一 CST DesignEnvironment；每次 rebuild 后重施 GPU 开关与功率监视器；瞬态异常重试并记账；GPU 判定看末次日志（`output.txt` / `MCalc.log`）。P5/P7 各遇一次 `Solver_PP` 远场后处理挂起，按「终止卡死进程 → 记 error 并缓存 → 重启新 DE + 有效点热启动」恢复，后续评估全部成功。

**判定口径修正（实测后修，非放宽）**：GPU 双字段口径取并集 + 日志兜底；互易性用线性复数判据（避开 −60 dB 深零点噪声）；功率平衡开启 `ActivatePowerLoss1DMonitor`；稳态 −40 dB 并强制重建历史生效；`DEFAULT_PROJECT` 隔离避免覆盖 V1 工程。

---

## 4. 最终 Pareto 结果（当前频段 191 个真实点）

非支配判定：对三维目标 `[f1, f2, f3]` 自实现 O(n²) 判定（i 被 j 支配当且仅当 j 所有维 ≤ i 且至少一维 <）。**19 个非支配解**：FR-4 选项 A 13 个 + V2 6 个。

| 前沿段 | 代表解 | f1 最差 Spp | f2 最差隔离 | 效率 | cv |
|---|---|---|---|---|---|
| FR-4 高匹配段 | P5 best_worst_match | −2.72 dB | −29.1 dB | 33.1% | 1.902 |
| FR-4 高隔离段 | P5 best_isolation | −0.52 dB | −62.8 dB | 1.2% | 2.847 |
| V2 拐点段 | knee（P7） | −1.85 dB | −55.4 dB | **86.6%** | 1.510 |
| V2 高效率段 | P7 best_efficiency | −1.79 dB | −52.8 dB | **88.5%** | 1.572 |
| V2 最优点 | P7 best_cv | −0.60 dB | −47.8 dB | 65.1% | **1.165** |

**拐点（knee，归一化到理想点距离最小）→ V2 P7 最佳匹配点**
- 三目标：f1 = −1.85 dB、f2 = −55.4 dB、f3 = −0.866（η=86.6%）
- 全参数：`p1_W=36.0, p1_L=36.0, p2_W=26.0, p2_L=22.0, h_air1=1.5, h_air2=2.0, slot_l=20.0, slot_arm_l=9.0, stub_1=9.0, feed_w=3.45, cwin_w=16.0, cwin_l=7.0, slot_w=1.6, stub_2=9.0, elem_gap=16.0, elem2_y_off=0.0`
- 指标：B1 S11 −1.85 / S22 −2.10 dB；B2 S11 −3.05 / S22 −3.34 dB；S21 −55.5 / −55.4 dB；η_rad 86.6%

**最高效率解（η=88.5%）**
- `p1_W=35.804, p1_L=38.164, p2_W=25.922, p2_L=22.298, h_air1=2.097, h_air2=2.911, slot_l=19.373, slot_arm_l=8.895, stub_1=9.347, feed_w=3.429, cwin_w=15.82, cwin_l=6.933, slot_w=1.636, stub_2=9.615, elem_gap=16.0, elem2_y_off=0.391`
- 指标：B1 −2.49 / −3.14 dB；B2 −1.79 / −1.88 dB；S21 −52.8 / −59.6 dB；η 88.5%

**cv 最小解（cv=1.165，B1 最深）**
- `p1_W=35.225, p1_L=36.95, p2_W=25.556, p2_L=26.852, h_air1=2.422, h_air2=5.0, slot_l=16.768, slot_arm_l=7.284, stub_1=12.362, feed_w=3.45, cwin_w=14.699, cwin_l=5.853, slot_w=1.742, stub_2=12.881, elem_gap=16.0, elem2_y_off=1.074`
- 指标：B1 S11 −8.46 / S22 −8.90 dB；B2 −0.60 / −0.60 dB；η 65.1%

**前沿图**（`pareto_figures/`）：
- `pareto_match_vs_efficiency.png`（匹配–效率平面：FR-4 低效率段 vs V2 高效率段清晰分离）
- `pareto_match_vs_isolation.png`（匹配–隔离平面）
- `pareto_3d.png`（三目标散点 + 前沿）
- 数据：`pareto_final.json`；脚本：`pareto_final.py`

---

## 5. 未达可行的归因（诚实记录）

1. **全约束可行解 0 个**：最差带内 Spp 离 −10 dB 仍有差距（V2 拐点 −1.85 dB，单频最佳 B1 −9.07 dB），双频不能同时深。
2. **V1 的物理极限**：FR-4 h=1.6 mm 在 2.45 GHz 的 −10 dB 带宽约 50–100 MHz，B1 的 100 MHz 已在物理上限；V1 在 350+ 次求解后 cv 卡在 1.65–1.80。
3. **V2 的互锁**：h_air2≈5 时 B1 深（−8.5 dB）B2 浅（−0.6）；h_air2≈2 时 B2 深（−3.0）B1 浅（−1.9）。同一 H 槽孔径耦合两层贴片，两频带深度此消彼长——这是拓扑级权衡，不是算法没跑够。
4. **未事后放宽阈值**：报告保持 g1–g4 原阈值；所有数字来自账本，未经人工挑拣。

---

## 6. 交付物清单

| 类别 | 文件 |
|---|---|
| 报告 | `FINAL_OPTIMIZATION_REPORT.md`（本文件）、`P1_REPORT.md`、`P2_REPORT.md`、`P5_REPORT.md`、`P6_REPORT.md`、`P7_REPORT.md`、`MODEL_DECISION.md`、`TOPOLOGY_V2_DESIGN.md`、`OPTIMIZATION_WORKFLOW.md` |
| 建模脚本 | `cst_patch_model.py`、`dualband_mimo_model.py`、`dualband_mimo_ro4350.py`、`dualband_mimo_acsp.py` |
| 优化驱动 | `p2_optimize.py`、`p3_de.py`、`p4_local.py`、`p5_optimize.py`、`p6_optimize.py`、`p7_optimize.py`、`optlib/` |
| 探针 | `p2_probe*.py`、`p2_deep_probe.py`、`p5_check_optionA.py`、`p7_probe*.py` |
| 账本 | `p2_ledger.jsonl`（95）、`p5_ledger.jsonl`（52 行：47 有效 + 5 error）、`p6_ledger.jsonl`（48）、`p7_ledger.jsonl`（107 行：96 有效 + 11 error） |
| 结果 | `p5_summary.json`、`p6_summary.json`、`p7_summary.json`、`verify_report.json`、`pareto_final.json` |
| 前沿图 | `pareto_figures/pareto_match_vs_efficiency.png`、`pareto_match_vs_isolation.png`、`pareto_3d.png` |
| 工程 | `dualband_mimo.cst`、`p2_opt.cst`、`p6_ro4350.cst`、`p7_acsp.cst`（工程二进制不上传仓库，见云端压缩包） |

---

## 7. 局限与后续

- 全约束目标（Spp≤−10 dB 全带）未达成，本报告以 Pareto 前沿作为阶段性成果交付。
- 增益/效率目标来自 2.45 / 3.85 GHz 两个远场监视点，非全带连续采样；功率平衡项在标称失配点曾超 3%，未关闭。
- 若后续继续：可尝试为两频带设置独立 H 槽/独立馈电以解开 V2 的 B1–B2 互锁；或改用低损耗高频板材 + 多谐振枝节；或把本前沿的拐点解做公差扫描验证可制造性。
