# CST 双频 MIMO 天线：参数化建模与多目标优化

用 CST Studio Suite 2026 建立、由优化算法驱动的双频 MIMO 微带天线。项目经历两代拓扑、共 **286 次真实 CST 全波求解**，最终以 **19 个 Pareto 非支配解**收官（全约束可行解 0 个，已如实记录）。实验按「明确指标 → 参数化建模 → 数学模型 → 选算法 → 自动化闭环 → 迭代寻优」六步组织，逐步实录见 [`OPTIMIZATION_WORKFLOW.md`](OPTIMIZATION_WORKFLOW.md)，最终结论见 [`FINAL_OPTIMIZATION_REPORT.md`](FINAL_OPTIMIZATION_REPORT.md)。

## 一、天线模型与指标

两代拓扑并存于本仓库，各自有独立脚本、工程、账本与报告：

| | V1（P1–P6） | V2（P7，最终） |
|---|---|---|
| 结构 | 双单元正交极化 U 槽贴片 + 哑铃型 DGS 去耦 | 正交极化 H 槽孔径耦合**双层堆叠**贴片 + 两层空气隙 |
| 基板 | FR-4（P2/P5）与 Rogers RO4350B（P6） | Rogers RO4350B（εr=3.66，tanδ=0.0037） |
| 脚本 | `dualband_mimo_model.py`（FR-4）、`dualband_mimo_ro4350.py` | `dualband_mimo_acsp.py` |
| 变量 | 16 个（阶段一 10 维核心） | 16 个（10 核心 + 6 高级） |
| 双频机理 | 同一贴片基模 + U 槽高阶模（谐振浅） | 下贴片控 B1、上贴片控 B2（独立谐振层） |

**频段口径**：B1 = 2.40–2.50 GHz（ISM）；B2 = **3.70–3.95 GHz**。原始设计为 3.40–3.60 GHz，经 190 次求解确认物理不可达后，按选项 A 调整并同步远场监视点至 3.85 GHz（详见 `P5_REPORT.md`）。仓库中 `dualband_mimo_model.py` 与 `verify_singlepoint.py` 的常量已同步到该口径；V1 旧频段的历史数据保留在 `P2_REPORT.md` 与 `p2_ledger.jsonl`。

| 项 | 取值 |
|---|---|
| 端口/求解 | 2 个 50 Ω 波导端口（ymin / xmax）；时域 Hex，双频远场监视（2.45 / 3.85 GHz） |
| 目标（最小化） | 最差带内 Spp、最差 \|S21\|、负辐射效率 |
| 硬约束 | Spp ≤ −10 dB、\|S21\| ≤ −15 dB、η_rad ≥ 70%、ECC ≤ 0.05、功率平衡 ≤ 3% |

副瓣（SLL）不作为目标：对象是双单元 MIMO 而非阵列；方向图副瓣/交叉极化留待终验远场（需导出 `.ffs`）阶段。

模型选型依据（详见 `MODEL_DECISION.md`）：
- Himaja et al., IEEE WAMS 2022, DOI 10.1109/WAMS54719.2022.9848407
- Liu et al., IEEE ICEICT 2021, DOI 10.1109/ICEICT53123.2021.9531207
- Hakim et al., IEEE TENSYMP 2020, DOI 10.1109/TENSYMP50017.2020.9230601
- Omrani et al., arXiv:2303.00530（CST 全流程可复现）
- Chen et al., IEEE TAP 2026, DOI 10.1109/TAP.2026.3662776（方法论）

## 二、六步流程与文件对应

| 步骤 | 做了什么 | 产出文件 |
|---|---|---|
| ① 明确指标与约束 | 论文选型定模型，锁定双频段与电性能/加工边界 | `MODEL_DECISION.md` |
| ② 参数化建模 | 建 27 参数全波工程、8 条几何前置拦截、单变量探针筛核心变量、单点核验 | `dualband_mimo_model.py`、`dualband_mimo.cst`、`verify_singlepoint.py`、`verify_report.json`、`P1_REPORT.md` |
| ③ 数学模型 | 16 变量上下界、标量/向量适应度、CDP 约束（不用惩罚函数） | `dualband_mimo_model.py`（`BOUNDS`/`objectives`/`constraints`）、`optlib/optimizer_adapter.py` |
| ④ 选算法 | 按 60 s/次与 10 维，选约束 NSGA-II + 约束 DE + 局部 DE | `p2_optimize.py`、`p3_de.py`、`p4_local.py` |
| ⑤ 自动化闭环 | 写参→重建→重施 GPU 开关→求解→读数→记账→异常重试 | `dualband_mimo_model.py::evaluate()`、`p2_ledger.jsonl` |
| ⑥ 迭代寻优 | 探针定谐振族 → 种子化 → 4 轮共 95 次真实求解 → 离线归档 | `p2_ledger.jsonl`、`p2_archive.json`、`p3/p4_summary.json`、`P2_REPORT.md` |

> 上表记录的是 P2 阶段（V1 FR-4，旧 B2 3.40–3.60 GHz）的 95 次求解。此后在同一六步框架下继续推进：**P5** 选项 A 重定 B2 频段（47 点）、**P6** 选项 B 换 RO4350B（48 点）、**P7** 改拓扑为 V2 并两轮 DE（96 点），全项目累计 **286 次真实 CST 求解**。各阶段独立账本、独立工程、可回退，详见对应报告。

## 三、实测结果（取自账本与报告）

**P1 单点**：工程建成、GPU 生效，8 项核验 7 PASS / 1 FAIL（功率平衡因标称失配使分母偏小超 3%，列为已知未关闭项，未放宽阈值）。标称点 S11 最差 −0.72 / −1.06 dB（B1/B2）。

**P2 优化**：95 次真实求解，0 异常，0 几何非法，全部 GPU 生效，约 60 s/次。

| 指标 | P1 标称 | 优化最好 | 改善 |
|---|---|---|---|
| 低频带 S11 最差 | −0.72 dB | **−6.29 dB**（中心 −11.34 dB @ 2.443 GHz） | +5.57 dB |
| 双频两端口最差 Spp | −0.72 dB | **−2.00 dB** | +1.28 dB |
| 最差隔离 S21 | −47.8 dB | **−61.3 dB**（低频带） | 更深 |
| 最低辐射效率 | 4.9% | **17.1%–24.8%** | ×3.5–5 |
| 约束违反量 cv | 2.75 | **2.05** | −25% |
| 全约束可行解 | 0 | **0** | 未达标 |

最佳双频均衡点：`patch_W=38.835, patch_L=27.95, feed_w=3.917, inset=9.625, uslot_w=11.13, uslot_l=15.756, uslot_t=1.818, elem_gap=20.577, dgs_slot_l=13.075, dgs_slot_w=1.681` → B1 S11 −2.42/−2.50 dB，B2 −2.00/−2.12 dB，S21 −61.3/−39.8 dB，η_rad_min 17.1%。

**未达可行的诚实归因**：低频拉回 2.45 GHz 后，高频谐振落在 3.84–3.86 GHz，偏离 3.40–3.60 GHz 目标带；FR-4 h=1.6 mm 在 2.45 GHz 的 −10 dB 理论带宽仅约 50–100 MHz，目标带恰为 100 MHz，属窄带极限。未事后放宽阈值造可行解。

**P5 选项 A（B2 改 3.70–3.95 GHz）**：`p5_optimize.py`，47 个有效点，全部 GPU 生效。新 B2 把高频谐振（3.84–3.86 GHz）纳入带内，B2 最差 Spp 从 −1.56 改善到 **−4.97 dB**，效率 31.6%–33.4%，cv 1.804，**仍 0 可行解**。过程中一次 `Solver_PP` 远场后处理挂起，已通过挂起点惩罚缓存 + 超时 300 s + 有效点热启动修复（详见 `P5_REPORT.md`）。

**P6 选项 B（换 Rogers RO4350B，εr=3.66 / tanδ=0.0037）**：`dualband_mimo_ro4350.py` + `p6_optimize.py`，48 个有效点、0 异常、全部 GPU 生效。效率瓶颈解决——**辐射效率最高 73.5%**（FR-4 为 33.4%），效率约束 g4 接近满足（−0.05）；但低 εr 让谐振上移约 9.7%，最差 Spp 反而退化到 −1.36 dB，cv 1.650，**仍 0 可行解**。结论：换材料解决效率、没解决匹配；同一拓扑已到平台期，需改拓扑（详见 `P6_REPORT.md`）。

## 四、运行环境与复现

- CST Studio Suite 2026.1（`D:\Program Files\CST Studio Suite 2026`），Python 3.12 + numpy
- GPU：RTX 3060；需 `CST_HWACC_ALLOW_UNVERIFIED_HARDWARE=1`、`CUDA_VISIBLE_DEVICES=0`
- CST 单实例 DesignEnvironment 由主进程串行驱动；每次 `full_history_rebuild()` 后重施 GPU 与功率损耗开关

```powershell
$env:PYTHONPATH=""
$env:CST_HWACC_ALLOW_UNVERIFIED_HARDWARE="1"
$env:CUDA_VISIBLE_DEVICES="0"
python dualband_mimo_model.py build --project dualband_mimo.cst
python verify_singlepoint.py dualband_mimo.cst
python p2_optimize.py --budget 60 --popsize 16 --seed 7
python p2_archive.py
```

## 五、关键实现要点（踩坑记录）

1. `add_to_history` 失败不抛异常——每次调用前后 diff `get_messages()`，见 ERROR 即抛。
2. 端口用 `Coordinates "Free"` + `PortOnBound "False"` + 六面 `expanded open`；时域必须 `MeshSettings.SetMeshType "Hex"`。
3. U 槽/DGS 全用 `Brick + Solid.Subtract`，避免未实测的 Polygon/ExtrudeCurve API。
4. 功率平衡需 `Solver.ActivatePowerLoss1DMonitor True` + `UseFarFieldMonitorForPowerLoss1DMonitor True`，重建后重施。
5. GPU 判定看末次求解日志（`output.txt` / `MCalc.log`）；`simulation_overview.json` 两个 `num_gpus` 字段口径不一致。
6. 互易性用线性复数判据 `max|S21−S12| < 0.01`，不用 dB 差（会被 −60 dB 深零点噪声误判）。
7. CST 的 run_id→参数会按当前状态回填，续跑只用外部 JSONL 台账。
8. 改脚本里的 `SteadyStateLimit` 不会更新已保存工程历史——需 `build --force` 重建后参数才生效。

## 六、仓库结构

| 文件 | 说明 |
|---|---|
| `OPTIMIZATION_WORKFLOW.md` | **六步流程实录**（每步做了什么、产出什么文件） |
| `MODEL_DECISION.md` / `P1_REPORT.md` / `P2_REPORT.md` / `P5_REPORT.md` / `P6_REPORT.md` / `P7_REPORT.md` / `TOPOLOGY_V2_DESIGN.md` / `FINAL_OPTIMIZATION_REPORT.md` | 模型定案 / 各阶段实测报告 / V2 设计 / **最终报告** |
| `dualband_mimo_model.py` | V1 FR-4 参数化建模 + `evaluate()` 闭环 |
| `dualband_mimo_ro4350.py` | V1 RO4350B 基板建模（选项 B，不覆盖原 FR-4 脚本） |
| `dualband_mimo_acsp.py` | **V2 O-ACSP-MIMO 三层堆叠建模 + `evaluate()`** |
| `verify_singlepoint.py` | 单点 8 项核验 |
| `cst_patch_model.py` / `opt_run.py` | 早期单端口贴片基线与优化入口 |
| `p2_optimize.py` / `p3_de.py` / `p4_local.py` / `p5_optimize.py` / `p6_optimize.py` / `p7_optimize.py` | 约束 NSGA-II / 窄域 DE / 局部 DE / 选项 A DE / 选项 B DE / **V2 DE** |
| `p2_probe*.py` / `p2_deep_probe.py` / `p5_check_optionA.py` / `p7_probe*.py` | 单变量物理探针 |
| `gpu_probe*.py` / `fresh_de_probe.py` / `probe_state.py` / `stress.py` / `test_loop.py` / `diag_*.py` | GPU 开关、DE 生命周期、参数化活性与稳定性探针 |
| `p2_archive.py` / `pareto_final.py` | 离线重算帕累托档案 / 最终三目标前沿分析 |
| `optlib/` | 串行仿真优化器适配层（缓存/日志/续跑） |
| `p2_ledger.jsonl` / `p5_ledger.jsonl` / `p6_ledger.jsonl` / `p7_ledger.jsonl` | **95 / 52 / 48 / 107 行真实 CST 求解账本**（唯一事实源；含 error 记录） |
| `verify_report.json` / `p2_archive.json` / `p3–p7_summary.json` / `pareto_final.json` | 核验与优化结果 |
| `pareto_figures/` | 匹配–效率、匹配–隔离、3D 三目标前沿图 |

## 七、最终结果摘要

当前频段（B1 2.40–2.50 / B2 3.70–3.95 GHz）共 191 个真实评估点（P5 FR-4 47 + P6 RO4350B 48 + P7 V2 96），**19 个 Pareto 非支配解**：

| 代表解 | 最差 Spp | 最差 \|S21\| | 辐射效率 | cv |
|---|---|---|---|---|
| 拐点（V2 P7） | −1.85 dB | −55.4 dB | **86.6%** | 1.510 |
| 最高效率（V2 P7） | −1.79 dB | −52.8 dB | **88.5%** | 1.572 |
| 最深匹配（P5 FR-4） | **−2.72 dB** | −29.1 dB | 33.1% | 1.902 |
| 最强隔离（P5 FR-4） | −0.52 dB | **−62.8 dB** | 1.2% | 2.847 |

**全约束可行解 0 个**：V2 中 h_air2≈5 时 B1 深（−8.5 dB）B2 浅（−0.6），h_air2≈2 时 B2 深（−3.0）B1 浅（−1.9），两频带深度互锁属拓扑级权衡。详见 `FINAL_OPTIMIZATION_REPORT.md` 第 5 节。

## 八、未验证项与局限

- 增益/效率目标来自 2.45 / 3.85 GHz 两个远场监视点，非全带连续采样。
- 功率平衡 g8 在标称失配点曾超 3%，未关闭。
- 全带 Spp ≤ −10 dB 未达成；本仓库以 Pareto 前沿作为阶段性成果交付。
- 拐点解尚未做公差/良率扫描验证可制造性。

## 许可

研究/教学用途，随代码提供，无额外依赖。CST Studio Suite 为 Dassault Systèmes 商业软件；本仓库不含任何 CST 二进制或许可相关内容。
