# CST 双频 MIMO 天线：参数化建模与多目标优化

用 CST Studio Suite 2026 建立、并用优化算法驱动的**双单元正交极化 U 槽加载 + 哑铃型 DGS 去耦双频 MIMO 微带贴片天线**。本仓库包含可复现的建模脚本、单点核验脚本、约束多目标优化驱动，以及 95 次真实 CST 全波求解的完整评估账本。

## 天线模型

- **结构**：2 个正交极化（0°/90°）U 槽贴片 + 接地板哑铃型 DGS 去耦
- **频段**：B1 = 2.40–2.50 GHz（ISM），B2 = 3.40–3.60 GHz（Sub-6G n78 邻近）
- **基板**：FR-4（εr=4.4，tanδ=0.02，h=1.6 mm，铜厚 0.035 mm），地板 120×70 mm
- **端口**：2 个 50 Ω 波导端口（ymin / xmax），时域 Hex 求解器，双频远场监视
- **参数**：16 个 CST 设计参数，阶段一开放 10 个核心变量
- **目标**：最差带内匹配、最差隔离、负辐射效率（全部最小化）
- **约束**：Spp≤−10 dB、|S21|≤−15 dB、η_rad≥70%，用 Deb 约束支配（CDP）

模型选型依据（会议/期刊论文，详见 `MODEL_DECISION.md`）：
- Himaja et al., IEEE WAMS 2022, DOI 10.1109/WAMS54719.2022.9848407
- Liu et al., IEEE ICEICT 2021, DOI 10.1109/ICEICT53123.2021.9531207
- Hakim et al., IEEE TENSYMP 2020, DOI 10.1109/TENSYMP50017.2020.9230601
- Omrani et al., arXiv:2303.00530（CST 全流程可复现）
- Chen et al., IEEE TAP 2026, DOI 10.1109/TAP.2026.3662776（方法论）

## 仓库结构

| 文件 | 说明 |
|---|---|
| `dualband_mimo_model.py` | 参数化建模 + `evaluate(x)` 闭环（写参→删结果→重建→GPU 求解→读 S 参数/效率） |
| `verify_singlepoint.py` | 单点 8 项验收（参数/结果树/互易性/双频指标/ECC/效率/功率平衡/GPU） |
| `cst_patch_model.py` | 早期单端口 inset-fed 贴片模型（基线） |
| `p2_optimize.py` | 约束 NSGA-II（3 目标 + CDP），带 JSONL 断点续跑 |
| `p3_de.py` / `p4_local.py` | 窄域与局部约束 DE（current-to-best/1） |
| `p2_probe*.py` / `p2_deep_probe.py` | 单变量物理探针（定位双谐振族） |
| `p2_archive.py` | 离线重算帕累托档案与代表解 |
| `optlib/optimizer_adapter.py` | 串行仿真优化器适配层（缓存/日志/续跑） |
| `p2_ledger.jsonl` | **95 次真实 CST 求解账本**（参数、目标、约束、耗时、GPU） |
| `MODEL_DECISION.md` / `P1_REPORT.md` / `P2_REPORT.md` | 模型定案、P1 单点验收、P2 优化实测报告 |
| `verify_report.json` / `p3_summary.json` / `p4_summary.json` | 核验与优化结果 |

## 运行环境

- CST Studio Suite 2026.1（安装路径 `D:\Program Files\CST Studio Suite 2026`）
- Python 3.12 + numpy（CST 库路径由脚本内 `sys.path` 注入）
- GPU：RTX 3060；需设置 `CST_HWACC_ALLOW_UNVERIFIED_HARDWARE=1`、`CUDA_VISIBLE_DEVICES=0`
- CST 单实例 DesignEnvironment 由主进程串行驱动；每次 `full_history_rebuild()` 后重施 `Solver.HardwareAcceleration True`

```powershell
$env:PYTHONPATH=""
$env:CST_HWACC_ALLOW_UNVERIFIED_HARDWARE="1"
$env:CUDA_VISIBLE_DEVICES="0"
python dualband_mimo_model.py build --project dualband_mimo.cst
python dualband_mimo_model.py eval  --project dualband_mimo.cst
python verify_singlepoint.py dualband_mimo.cst
```

## 关键实现要点（踩坑记录）

1. `add_to_history` 失败不抛异常——每次调用前后 diff `get_messages()`，见 ERROR 即抛。
2. 端口用 `Coordinates "Free"` + `PortOnBound "False"` + 六面 `expanded open`；时域必须 `MeshSettings.SetMeshType "Hex"`。
3. U 槽/DGS 全部用 `Brick + Solid.Subtract` 实现，避免未实测的 Polygon/ExtrudeCurve API。
4. 功率平衡需 `Solver.ActivatePowerLoss1DMonitor True` + `UseFarFieldMonitorForPowerLoss1DMonitor True`，且重建后重施。
5. GPU 判定看末次求解日志（`output.txt` / `MCalc.log`），`simulation_overview.json` 的两个 `num_gpus` 字段口径不一致。
6. 互易性用线性复数判据 `max|S21−S12|<0.01`，不用 dB 差（会被 −60 dB 深零点噪声误判）。
7. CST 的 run_id→参数记录会按当前状态回填，续跑只用外部 JSONL 台账。

## 实测结果摘要

- P1 单点：工程建成、GPU 生效、8 项核验 7 PASS（功率平衡因标称失配超 3%，标为已知未关闭项）。
- P2 优化：95 次真实求解，0 异常，全部 GPU 生效，约 60 s/次。
  - 低频带 S11 最差：−0.72 dB → **−6.29 dB**（中心 −11.34 dB @ 2.443 GHz）
  - 双频两端口最差 Spp：−0.72 dB → **−2.00 dB**
  - 最差隔离 S21：−47.8 dB → **−61.3 dB**（低频带）
  - 最低辐射效率：4.9% → **17.1%–24.8%**
  - 全约束可行解：**0 个**（未达 −10 dB 全带；高频谐振落在 3.84–3.86 GHz，偏离 3.4–3.6 GHz 目标带）

详见 `P2_REPORT.md`。原始记录全部在 `p2_ledger.jsonl`，可离线重算任何指标或帕累托前沿。

## 许可

研究/教学用途，随代码提供，无额外依赖。CST Studio Suite 为 Dassault Systèmes 商业软件，本仓库不含任何 CST 二进制或许可相关内容。
