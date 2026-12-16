# 多目标可优化天线模型 —— 确定方案（CST Studio Suite 2026）

> 阶段：P0 模型确定。本文件只定模型，不含求解结果。
> 生成时间：2026-12-15 · 工作目录：`E:\dsh-data\cst-opt`
>
> 用户要求逐条落地：①多目标；②不能太简单；③参考会议论文；④用 CST MCP 工具链；⑤用 GPU 硬件加速求解。

---

## 0. 结论速览

| 项 | 确定内容 |
|---|---|
| **天线模型** | 双单元正交极化 U 槽加载双频 MIMO 微带贴片 + 哑铃型 DGS 去耦 |
| **工作频段** | B1 = 2.40–2.50 GHz（2.45 ISM）；B2 = 3.40–3.60 GHz（Sub-6G n78 邻近） |
| **基板** | FR-4：εr=4.4，tanδ=0.02，h=1.6 mm，铜厚 0.035 mm；地板 120×70 mm |
| **端口** | 2 个 50 Ω 波导端口：Port1=`ymin`（Y 极化），Port2=`xmax`（X 极化，单元 2 旋转 90°） |
| **设计变量** | 16 个 CST 参数；优化核心 10 维（阶段一）+ 高级 6 维（阶段二放开） |
| **目标** | 5 个最小化目标：双频最差回波、最差隔离、负实现增益、负效率、板面积 |
| **约束** | 8 条归一化约束，用 Deb 约束支配（CDP），不用惩罚函数 |
| **求解器** | 时域 Hex，`StimulationPort=All`，CPU/GPU 并行，双频远场监视 |
| **GPU 加速** | 工程级开关 `Solver.HardwareAcceleration True`；每次 `full_history_rebuild` 后重施并保存 |
| **优化算法** | 预算 <200 次 → 约束 ParEGO；200–2000 次 → SAEA-NSGA-III；代理解必须回真仿真 |

---

## 1. 选型依据（会议论文锚点）

不凭空设计，模型由以下会议/期刊论文的可复现要素融合而成。本机已有单端口 inset-fed 贴片脚本验证通过，选这个拓扑可按最小增量扩展。

| # | 文献 | 会议/年份 | DOI | 借鉴要素 |
|---|---|---|---|---|
| P1 | Himaja et al., *Design and Analysis of a Dual Band MIMO Antenna for Improved Isolation using the Defected Ground Structure* | IEEE WAMS 2022 | [10.1109/WAMS54719.2022.9848407](https://doi.org/10.1109/wams54719.2022.9848407) | 双频 MIMO + DGS 提高隔离的核心结构；双频工作机理 |
| P2 | Liu et al., *Isolation Improvement of Dual-polarized Microstrip Array Antenna by Using DGS Scheme* | IEEE ICEICT 2021 | [10.1109/ICEICT53123.2021.9531207](https://doi.org/10.1109/iceict53123.2021.9531207) | 双极化 + DGS 去耦的地板开槽思路；正交馈电 |
| P3 | Hakim et al., *28/38 GHz Dual-Band Microstrip Patch Antenna with DGS and Stub-Slot Configurations and Its 2×2 MIMO Design* | IEEE TENSYMP 2020 | [10.1109/TENSYMP50017.2020.9230601](https://doi.org/10.1109/tensymp50017.2020.9230601) | 贴片开槽产生第二谐振 + DGS + MIMO 的组合范式（降频到 Sub-6G 复现） |
| P4 | Omrani et al., *An Ultra-Wideband Microstrip MIMO Antenna with EBG Loading for WLAN and Sub-6G Applications* | arXiv 2023（CST Studio Suite 2022 仿真） | [arXiv:2303.00530](https://arxiv.org/abs/2303.00530) | 槽加载 SIR 单元 + 两对称单元 + 地板去耦结构；实测 S21 提升约 3 dB；可直接对照的 CST 建模流程 |
| P5 | Chen et al., *Deep Learning-Enabled Generative Antenna Design: Review and Prospects* | IEEE TAP 2026, 74(5):4051-4066 | [10.1109/TAP.2026.3662776](https://doi.org/10.1109/TAP.2026.3662776) | 方法论依据：多自由度天线需代理模型/主动学习，而非直接加权单目标扫描 |

### 为什么选它（对照用户要求）

- **多目标成立**：P1/P2 的隔离度目标与 P3/P4 的双频匹配、带宽目标天然冲突；再加增益、效率、尺寸构成 5 目标 Pareto 问题，不是单目标 S11。
- **不太简单**：16 个参数、两个谐振机制（贴片基模 + U 槽高阶模）、一个去耦机制（DGS 带阻）、双端口正交极化，几何/电磁耦合明显；远不止一个矩形贴片。
- **会议论文依据**：P1/P2/P3 均为 IEEE 会议论文，P4 提供完整尺寸表/仿真/方向图，可直接复现。
- **CST 可落地**：核心建模原语（Brick / Solid.Subtract / Monitor / Port / Solver）已在现有 `cst_patch_model.py` 中用 CST 2026.1 实测通过，增量只是多两组布尔与第二个端口。
- **可优化**：参数以 CST Parameter List 驱动，改参 → DeleteResults → rebuild → solve → 读 S 参数的闭环已跑通 30+ 轮。

### 明确不选的方案
- 28/38 GHz 毫米波版（P3 原始频段）：FR-4 εr=4.4/tanδ=0.02 在毫米波损耗过大，且本机验证资产在 Sub-6G，改用 2.45/3.5 GHz 复现其结构思想。
- 4T4R 大型阵列：单次仿真成本过高，超出本机优化预算。
- 单贴片双正交端口：U 槽破坏极化对称性，DGS 对同腔 S21 改善弱；改用双单元正交排布。

---

## 2. 几何拓扑与坐标系

```
基板俯视（x 水平，y 垂直，z 向上）：

   y=+35  ┌────────────────────────────────────────────┐
          │                                          │
          │   ┌──────────┐        ┌──────────┐        │
          │   │ Patch 1  │ gap    │ Patch 2  │        │  ← Patch2 旋转 90°
          │   │  U-slot  │←──────→│  U-slot  │        │
          │   └────┬─────┘        └────┬─────┘        │
          │        │feed1               │feed2 →      │
   y=-35  │  P1 ↓  │      [DGS 哑铃槽]  │        P2   │
          └────────────────────────────────────────────┘
            x=-60                              x=+60
```

- **单元 1（0°）**：贴片 x 向 `patch_W`、y 向 `patch_L`，中心 `(cx1, 0)`，`cx1 = -elem_gap/2 - patch_W/2`；Port1 在 `ymin`，馈线沿 −y 引出。
- **单元 2（90°）**：贴片 x 向 `patch_L`、y 向 `patch_W`，中心 `(cx2, elem2_y_off)`，`cx2 = elem_gap/2 + patch_L/2`；Port2 在 `xmax`，馈线沿 +x 引出。
- **U 槽**：每个贴片刻 three-branch U 形槽（底横臂 + 左右竖臂），产生 3.5 GHz 第二谐振；两单元槽参数共用以保证极化对称。
- **DGS**：地板上刻哑铃型槽（中心细槽 + 两端哑铃头），位于两单元之间、沿 y 向，截断单元间表面波电流以降低 `S21`。
- **S-ECC**：优化期由 S 参数直接计算（零额外成本）；终验期用 `.ffs` 远场源算 3D 精确 ECC。

### 前置几何可行性校验（不合格直接拦截，不调用 CST）

1. `uslot_w <= patch_W - 3.0`；`uslot_l <= patch_L - max(inset_1, inset_2) - 2.5`；`uslot_w >= 2*uslot_t + 2.0`
2. `feed_w + 2*notch_g <= patch_W - 4.0`
3. `elem_gap/2 + patch_W <= 54.0`（x 两侧各留 ≥6 mm 端口均匀段）；`|elem2_y_off| + patch_W/2 <= 29.0`
4. `elem_gap >= dgs_head_w + 2.0`
5. `dgs_slot_l + 2*dgs_head_l <= 58.0`（DGS 距 ymin/ymax 端口面各 ≥6 mm）

---

## 3. 参数表

### 3.1 固定常量（写入 CST 参数表，不参与优化）

| 参数 | 值 | 单位 | 说明 |
|---|---|---|---|
| `eps_r` | 4.4 | — | FR-4 介电常数 |
| `tan_d` | 0.02 | — | FR-4 损耗角正切（建议补 `TanDFreq "2.95"`） |
| `sub_h` | 1.6 | mm | 基板厚度 |
| `metal_t` | 0.035 | mm | 铜厚 |
| `gnd_x` | 120.0 | mm | 地板 x 尺寸 |
| `gnd_y` | 70.0 | mm | 地板 y 尺寸 |
| `fmin_GHz` / `fmax_GHz` | 1.80 / 4.50 | GHz | 求解扫频范围 |
| `f_mon1` / `f_mon2` | 2.45 / 3.50 | GHz | 远场监视点 |

### 3.2 设计变量（16 个）

| # | 变量 | 含义 | 单位 | 范围 | 初值 | 精度 | 层级 |
|---|---|---|---|---|---|---|---|
| 1 | `patch_W` | 贴片非谐振边宽 | mm | 28.0–42.0 | 34.0 | 0.05 | 核心 |
| 2 | `patch_L` | 贴片谐振边长 | mm | 24.0–33.0 | 28.5 | 0.05 | 核心 |
| 3 | `feed_w` | 50 Ω 馈线宽 | mm | 2.2–4.2 | 3.05 | 0.05 | 核心 |
| 4 | `inset_1` | 单元 1 嵌入馈电深度 | mm | 3.0–12.5 | 7.5 | 0.05 | 核心（两单元共用） |
| 5 | `uslot_w` | U 槽底臂外宽 | mm | 10.0–22.0 | 15.0 | 0.05 | 核心 |
| 6 | `uslot_l` | U 槽竖臂长 | mm | 6.0–16.0 | 10.5 | 0.05 | 核心 |
| 7 | `uslot_t` | U 槽缝宽 | mm | 0.6–2.2 | 1.2 | 0.05 | 核心（工艺下限 0.5） |
| 8 | `elem_gap` | 两单元边缘净距 | mm | 8.0–24.0 | 14.0 | 0.10 | 核心 |
| 9 | `dgs_slot_l` | DGS 中心细槽长 | mm | 10.0–34.0 | 22.0 | 0.10 | 核心 |
| 10 | `dgs_slot_w` | DGS 细槽宽 | mm | 0.6–3.0 | 1.2 | 0.05 | 核心 |
| 11 | `inset_2` | 单元 2 馈电深度 | mm | 3.0–12.5 | 7.5 | 0.05 | 高级 |
| 12 | `notch_g` | 馈电凹槽缝宽 | mm | 0.5–2.0 | 0.8 | 0.05 | 高级 |
| 13 | `uslot_off` | U 槽沿谐振轴偏置 | mm | −4.0–5.0 | 1.0 | 0.05 | 高级 |
| 14 | `elem2_y_off` | 单元 2 的 y 偏置 | mm | −6.0–6.0 | 0.0 | 0.10 | 高级 |
| 15 | `dgs_head_w` | DGS 哑铃头宽（x） | mm | 3.0–10.0 | 6.0 | 0.10 | 高级 |
| 16 | `dgs_head_l` | DGS 哑铃头长（y） | mm | 3.0–10.0 | 6.0 | 0.10 | 高级 |

**两级策略**：阶段一只开放 1–10 维（10 维，适配 Kriging 代理）；阶段二预算充足时放开 11–16 维（16 维，分组交替优化：贴片/馈电组、U 槽组、DGS/布局组）。

---

## 4. 多目标 formulation

统一最小化（增益/效率取负，输出展示时还原）。`B = B1 ∪ B2`。

| 目标 | 公式 | 冲突对象 |
|---|---|---|
| `f1` 双频最差回波 | `max_{p∈{1,2}, f∈B} \|S_pp(f)\|_dB` | 与 `f2/f3/f5` 冲突 |
| `f2` 最差互耦 | `max_{f∈B} \|S21(f)\|_dB` | DGS 改变边界条件会失谐 `f1`；深槽背射降 `f3` |
| `f3` 负实现增益 | `−min_{p,f∈B} G_realized,p(f)` | 口径/效率/尺寸约束 |
| `f4` 负总效率 | `−min_{p,f∈B} η_tot,p(f)`，`η_tot=η_rad(1−\|Spp\|²−\|Sqp\|²)` | 与带宽、小型化冲突 |
| `f5` 板面积 | `A_bbox = gnd_x · gnd_y`（本方案固定 8400 mm²，若允许缩小地板则改为 `W_sub·L_sub`） | 与所有电性能冲突 |

### 硬约束（归一化 `g_k ≤ 0`，Deb CDP）

| 约束 | 判据 |
|---|---|
| `g1`, `g2` | 两端口在 B1 / B2 带内 `\|Spp\| ≤ −10 dB` |
| `g3` | 带内 `\|S21\| ≤ −15 dB` |
| `g4` | 带内最低辐射效率 ≥ 70%（防靠损耗换带宽） |
| `g5` | 带内最低实现增益 ≥ 3.0 dBi |
| `g6` | 带内最大 ECC ≤ 0.05 |
| `g7` | 第 2 节 5 条几何安全间距全部满足 |
| `g8` | CST 功率平衡 `(P_acc−P_rad−P_loss)/P_acc ≤ 3%` |

CDP：可行解永远支配不可行解；均不可行比总违反量 `V=Σmax(0,g_k)`；均可行比 Pareto 支配。仿真失败或功率失衡直接 `V=10⁶`。

### 算法与预算

- **<200 次**：约束 ParEGO。LHS 初样 20–30，Tchebycheff 标量化 + `EI×PoF`，`refit_every=5`；效率约束放 CDP 内，目标保留 `[f1,f2,f3,f5]`。
- **200–2000 次**：SAEA-NSGA-III + CDP。LHS 80–120， Das-Dennis 参考点，批量大小=并行度；`popsize=64–80`，60–100 代。
- 变量 >20 时先 Morris 粗筛再 Sobol 降维；任何代理预测解必须回 CST 真仿真。

---

## 5. `evaluate(x) -> dict` 数据契约

顶层必须有 `objective`（有限数值）、`metrics`（dict）、`feasible`（bool），兼容现有 `optimizer_adapter.py`。

```python
{
  "params": {...16维...},
  "objective": float, "feasible": bool, "geom_ok": bool,
  "geom_violations": [...], "elapsed_s": float, "gpu_active": bool,
  "solver": {"ok": bool, "elapsed_s": float,
             "reciprocity_err_db": float, "n_freq_points": int},
  "metrics": {
    "b1_s11_max_db","b1_s22_max_db","b1_s21_max_db","b1_s11_min_db","b1_bw10_p1_mhz",
    "b2_s11_max_db","b2_s22_max_db","b2_s21_max_db","b2_s11_min_db","b2_bw10_p1_mhz",
    "b1_ecc_s_max","b2_ecc_s_max",
    "obj_terms": {"match_b1","match_b2","iso_b1","iso_b2","ecc_pen"},
    "farfield": {"available": bool, "b1_gain_p1_dbi","b1_rad_eff_p1","b1_ecc_3d",
                             "b2_gain_p1_dbi","b2_rad_eff_p1","b2_ecc_3d"}
  },
  "objectives": [f1,f2,f3,f4,f5], "constraints": [g1..g8], "violation": float
}
```

---

## 6. CST MCP 工具链落地路径

### 6.1 建模历史顺序（VBA，逐条 `add_to_history` + 消息 diff 检查）

1. `units` → 2. `material FR4_Lossy`（补 `TanDFreq "2.95"`）→ 3. `Component.New "Antenna"`
4. `Ground`（PEC 整板）→ 5. **DGS 三块切割体 + `Solid.Subtract "Antenna:Ground"`**（只切地板）
6. `Substrate`（FR4_Lossy）→ 7. `Patch_1` → 8. 馈电凹口 + U 槽三切割块 → 9. `Solid.Subtract` 逐块
10. `Feed_1` + `Solid.Add`（消除金属拼缝）→ 11. 单元 2 全部对应步骤（直接参数化 Brick，不用 Transform.MultipleObjects）
12. `Port 1`（`ymin`, `Coordinates "Free"`, `PortOnBound "False"`, X 窗 `cx1±port_hw`, Z `-metal_t ~ sub_h+5*sub_h`）
13. `Port 2`（`xmax`, 同上，Y 窗 `cy2±port_hw`）
14. `Solver.FrequencyRange "1.80","4.50"` → 15. 六面 `expanded open`，对称全 `none`
16. `MeshSettings.SetMeshType "Hex"`，近场 12（终验 18）、`StepsPerBoxNear 15`、`RatioLimit 15`
17. 两个 `Monitor`：`farfield (f=2.45)` / `farfield (f=3.5)`
18. `Solver`: `TD-S`, `StimulationPort "All"`, `SteadyStateLimit −30`（终验 −40）, `NormingImpedance 50`

### 6.2 关键易错点

- `add_to_history` 失败不抛异常：每次调用前后 diff `get_messages() or []`，见 ERROR 即抛。
- 端口窗口半宽 `port_hw = min(3*feed_w + 4*sub_h, 15.0)`；两端口窗口不得在板角相交。
- 时域必须显式 `SetMeshType "Hex"`，否则 `Not enough longitudinal points for port number 1`。
- `PortOnBound "False"` + 六面 `expanded open`（勿用 `"open (add space)"`）。
- 结果读取用 `cst.results.ProjectFile(abs_path, allow_interactive=True)`；读 `S1,1/S2,2/S2,1/S1,2` 校验互易性 `max|S21−S12| < 0.2 dB`。
- 每次改参先 `DeleteResults`，严禁用 CST run_id 记录反查参数（会被回填覆盖），用外部 JSONL 台账。
- `cst.results` 只能读 0D/1D；远场只能在终验期导出 `.ffs` 解析（优化期用 S-ECC）。

### 6.3 建议使用的 CST MCP 工具（用户已接入）

`cst_connect` / `cst_create_project` / `cst_set_parameter` / `cst_add_field_monitor` / `cst_configure_time_domain_solver(activate_power_loss_1d=true)` / `cst_set_mesh_type` / `cst_set_boundary` / `cst_run_simulation_async` + `cst_wait_for_simulation` / `cst_get_s_parameters` / `cst_evaluate_antenna` / `cst_check_power_balance` / `cst_get_efficiency` / `cst_get_farfield_metrics` / `cst_list_saved_results`。

---

## 7. GPU 硬件加速方案（本次新增要求）

### 7.1 已核实的环境事实

| 项 | 值 | 来源 |
|---|---|---|
| `CST_HWACC_ALLOW_UNVERIFIED_HARDWARE` | `1`（Machine 级，进程内也为 1） | 环境变量直读 2026-12-15 |
| `CUDA_VISIBLE_DEVICES` | `0`（User 级） | 环境变量直读 |
| GPU | NVIDIA GeForce RTX 3060，CUDA Driver 13.4 / Runtime 12.8 | `gpu_probe2.log` / `PP-GPU.log` |
| 实测证据 | `[Matrixcalc GPU acceleration: on, # of GPUs: 1]`、`1 CUDA GPU solver used`、`far field monitors are calculated on GPU`、`Asynchronous communication is used for GPU Computing` | `E:\dsh-data\cst-opt\gpu_probe2.log` |
| 实测耗时 | 单端口小模型 29.8 s（CPU 26–30 s，该尺寸下 GPU 收益有限，主要开销在矩阵以外） | 同上 |

### 7.2 落地规则（写进建模/评估脚本）

1. **工程级开关**：每个新工程默认 GPU 关闭，建好后执行一次
   `Solver.HardwareAcceleration True`（可用 `gpu_enable_for_project.py <project.cst> --save`）。
2. **重建后重施**：`full_history_rebuild()` 会重置求解器设置，必须在其后、`run_solver()` 之前再次执行
   `Solver.HardwareAcceleration True`（`cst_patch_model.py::solve()` 已有此逻辑，新脚本沿用）。
3. **保存落盘**：`Solver.HardwareAcceleration` 是工程级设置，不保存则重开失效；设置后调用 `prj.save()`。
4. **日志核验**：每次求解后读 `Result/simulation_overview.json`（`num_gpus > 0`）或 `Result/output.txt` 中的 GPU 关键字，写入 `evaluate()` 的 `gpu_active` 字段，不能只看 VBA 返回值。
5. **本机提醒**：消费级卡必须保留上述两个环境变量；`os.environ` 只在当前进程有效，MCP 启动的 DE 若未继承则需确认 Machine/User 级已持久化（现已满足）。

### 7.3 预期

双端口 + U 槽 + DGS 网格量约为现有单贴片的 2–3 倍，矩阵计算占比上升，GPU 收益应比单贴片明显。粗网格阶段（12 lines/λ）先跑 80–120 轮全局搜索，终验切 18–20 lines/λ + `.ffs` 远场导出。

---

## 8. 分期实施

| 阶段 | 内容 | 产出 |
|---|---|---|
| **P0（本次）** | 模型确定 | 本文件 |
| P1 | 按第 6 节建 CST 工程，单点求解 + S11/S22/S21/效率/方向图核验，GPU 日志核验 | `dualband_mimo.cst`、基准报告 |
| P2 | 10 维代理优化（ParEGO / SAEA-NSGA-III），JSONL 台账 | Pareto 前沿 |
| P3 | Top-3 回真仿真 + 公差/良率扫描，选定可制造解 | 最终设计 |

---

## 参考

- 论文 P1–P5 见第 1 节表格（DOI 链接）。
- 本机验证资产：`E:\dsh-data\cst-opt\cst_patch_model.py`、`opt_run.py`、`gpu_probe2.log`、`de_log.jsonl`。
- 技能：`cst-automation`、`antenna-optimization`。
