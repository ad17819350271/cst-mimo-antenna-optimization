# P7 报告：拓扑 V2（O-ACSP-MIMO）建模与首次优化

日期：2026-12-16 · 工程：`E:\dsh-data\cst-opt\p7_acsp.cst`（建模脚本 `dualband_mimo_acsp.py`）
基板：Rogers RO4350B（εr=3.66, tanδ=0.0037）· 频段沿用选项 A：B1 2.40–2.50 / B2 3.70–3.95 GHz

## 1. 新拓扑落地情况

设计见 `TOPOLOGY_V2_DESIGN.md`：正交极化 H 槽孔径耦合双层堆叠贴片 MIMO。
- 三层 RO4350B + 两层空气（h_air1 / h_air2 为参数）
- 底面 50Ω 馈线 + 开路枝节，经地板正交 H 槽孔径耦合
- 下贴片控 B1（2.45 GHz），上贴片控 B2（3.85 GHz），中心开非谐振耦合窗 `cwin`
- 无 U 槽、无 DGS；16 个设计变量（10 核心 + 6 高级）

实现文件：`dualband_mimo_acsp.py`（由 `dualband_mimo_ro4350.py` 复制改造：`BOUNDS`/`NOMINAL`、`check_geometry()` 14 条不等式、`vba_steps()` 32 步三层堆叠历史、`DEFAULT_PROJECT` 改 `dualband_mimo_acsp.cst`、timeout 300 s、显式 `Background Normal`）。

工程一次建成，32 条建模历史无 ERROR。标称点首解 51.9 s、GPU 生效、效率 58.7%、隔离 −58 dB、互易性线性误差 0.002。
（独立审查由 `v2-reviewer` 完成，指出了 H 槽重叠、坐标表达式、`DEFAULT_PROJECT` 覆盖 V1 等风险，均已落实。）

## 2. 物理探针（探针先行）

标称点只出现一个 B1 谷（2.20 GHz, −9.36 dB），B2 无谷。做两轮单变量探针：
- 第 1 轮（5 点）：扫 p2_L/h_air2/slot_l/cwin/h_air1 —— B2 带内仍 −0.4~−0.5 dB
- 第 2 轮（4 点）：只扫上贴片长度 p2_L：18→高频谷 4.43 GHz；24→3.64；30→3.16；36→3.00 GHz
  → **上贴片确实被耦合激励（谷随 p2_L 移动），但谷深只有 −0.85~−0.97 dB（耦合浅）**
  → B1 谐振在 2.20 GHz 偏低 → 需缩短 p1_L 把 B1 抬到 2.45

按此修正种子（p1_L 41.5→37~39，p2_L→22~26，加长 slot_l 增强耦合）。

## 3. 优化过程

约束 DE（current-to-best/1/bin, F=0.55, CR=0.9, dither, 16 维全变量），独立账本 `p7_ledger.jsonl`：

| 段 | 说明 | 有效点 |
|---|---|---|
| seed 61，预算 60 | 跑至 eval#43 时一个点 `Farfield Preparation` 后处理挂起 >10 min；终止 Solver_PP 后 CST 会话连续报 `Aborted by user`，停作业清理 | 43 |
| seed 77，预算 30 | 加入挂起点惩罚缓存（11 个崩溃点不再重试）、账本好点热启动、新 DE 会话；eval#44–63 全部成功 | +20 |
| 合计 | **63 个有效点 + 11 条 error**，有效点全部 GPU 生效，约 55–75 s/点 | 63 |

错误类型：1 个 `Farfield Preparation` 终止、1 个 `Adaptive port meshing failed`、其余为会话损坏后的 `Terminated on unknown error`（均为重启前/挂起后产生，重启后无新错误）。

## 4. 结果

| 指标 | V1 最好（FR-4 选项 A / RO4350B 选项 B） | **V2 最好** |
|---|---|---|
| B1 最差 Spp（两端口） | −2.51 dB | **−9.07 dB（另一端口 −10.32 dB）** |
| B2 最差 Spp | −4.97 dB / −1.36 dB | −0.47 dB |
| 最低辐射效率 | 33.4% / 73.5% | **87.2%** |
| 隔离 S21 | −61.8/−28.4 dB | −46.8/−56.5 dB |
| 约束违反量 cv | 1.804 / 1.650 | **1.191** |
| 可行解 | 0 / 0 | **0** |

**cv 最优均衡点（cv=1.191）**：`p1_W=33.739, p1_L=37.075, p2_W=24.13, p2_L=28.266, h_air1=2.119, h_air2=4.902, slot_l=16.387, slot_arm_l=5.898, stub_1=12.53, feed_w=3.671, cwin_w=14.804, cwin_l=6.103, slot_w=1.791, stub_2=12.803, elem_gap=15.237, elem2_y_off=-0.111`
→ B1 −9.07/−10.32 dB；B2 −0.47/−0.52 dB；S21 −46.8/−56.5 dB；η_rad 59.8%

**效率/匹配最佳点（cv=1.654）**：`p1_W=36.0, p1_L=37.0, p2_W=26.0, p2_L=22.0, h_air1=1.5, h_air2=4.0, slot_l=20.0, slot_arm_l=9.0, stub_1=9.0, feed_w=3.45, cwin_w=16.0, cwin_l=7.0, slot_w=1.6, stub_2=9.0, elem_gap=16.0, elem2_y_off=0.0`
→ B1 −1.85/−2.17 dB；B2 −1.61/−1.70 dB；**η_rad 87.2%**；S21 −56 dB

## 5. 结论

- **新拓扑有效**：B1 从 V1 最好 −2.51 dB 提升到 **−9.07 dB**（距 −10 dB 仅 0.93 dB），cv 从 1.65 降到 1.19，效率最高 87.2%——空气层 + 独立堆叠贴片确实打破了 V1 的 Q 限制。
- **瓶颈转移到 B2**：B2 带内始终没有形成深谷（最好 −1.61 dB，cv 最优点只有 −0.47 dB）。探针已证明上贴片被激励（谷随 p2_L 移动）但耦合太浅。
- 可行解仍为 **0**；需解决 B2 的孔径耦合强度（cwin 尺寸/位置、H 槽形状、h_air2、上贴片尺寸）才能把 B2 压到 −10 dB。

## 6. 交付文件

- `dualband_mimo_acsp.py`、`p7_optimize.py`、`p7_probe.py`
- `p7_ledger.jsonl`（74 条：63 有效 + 11 error）、`p7_summary.json`、`p7_opt.log`、`p7_opt2.log`、`p7_probe*.log`
- `p7_acsp.cst`（工程）
- `TOPOLOGY_V2_DESIGN.md`、本报告
