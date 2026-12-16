# 双频 MIMO 天线多目标优化实验——六步流程实录

> 对象：CST Studio Suite 2026 参数化模型 `dualband_mimo.cst`
> 时间：2026-12-15 ~ 2026-12-16
> 代码仓库：https://github.com/ad17819350271/cst-mimo-antenna-optimization
> 说明：本文按「明确指标→参数化建模→数学模型→选算法→自动化闭环→迭代寻优」六步复盘，逐步列出做了什么、产生了什么文件、改了什么。所有数字取自真实账本 `p2_ledger.jsonl` 与实测日志，不虚构。

## 总览：六步与对应产出

| 步骤 | 核心动作 | 主要产出文件 |
|---|---|---|
| ① 明确指标与约束 | 会议论文选型、锁定双频段与电性能/加工边界 | `MODEL_DECISION.md` |
| ② 参数化建模 | 建 27 参数全波工程 + 几何前置校验 + 单点核验 | `dualband_mimo_model.py`、`dualband_mimo.cst`、`verify_singlepoint.py`、`verify_report.json`、`P1_REPORT.md` |
| ③ 数学模型 | 定义 16 变量上下界、标量/向量适应度、CDP 约束 | `dualband_mimo_model.py`（`BOUNDS`/`objectives`/`constraints`）、`optlib/optimizer_adapter.py` |
| ④ 选算法 | 按预算与维度选约束 NSGA-II + 约束 DE + 局部 DE | `p2_optimize.py`、`p3_de.py`、`p4_local.py` |
| ⑤ 自动化闭环 | 封装写参→重建→GPU 求解→读数→记账→异常重试 | `dualband_mimo_model.py::evaluate`、`optlib/optimizer_adapter.py`、`p2_ledger.jsonl` |
| ⑥ 迭代寻优 | 探针定谐振族→种子化→多轮搜索→离线归档 | `p2_ledger.jsonl`、`p2_archive.json`、`p3_summary.json`、`p4_summary.json`、`P2_REPORT.md` |

---

## ① 明确指标与约束

### 做了什么

先做模型选型，而不是直接建模。检索近 5 年会议/期刊论文，筛出可 CST 复现、目标互相冲突的模型，最终定案为「双单元正交极化 U 槽加载 + 哑铃型 DGS 去耦双频 MIMO 微带贴片」，理由是要比原来的单端口单目标贴片明显复杂、且天然多目标冲突。

锁定指标如下：

| 类别 | 指标 | 取值/边界 |
|---|---|---|
| 工作频段 | B1（ISM） | 2.40–2.50 GHz |
| 工作频段 | B2（Sub-6G n78 邻近） | 3.40–3.60 GHz |
| 匹配 | 两端口带内 \|S11\|、\|S22\| | ≤ −10 dB |
| 隔离 | 带内 \|S21\| | ≤ −15 dB |
| 效率 | 最低辐射效率 η_rad | ≥ 70% |
| 增益 | 最低实现增益 | ≥ 3 dBi |
| MIMO | 带内 ECC | ≤ 0.05 |
| 仿真可信 | 功率平衡残差 | ≤ 3% |
| 加工 | U 槽缝宽/DGS 缝宽下限 | ≥ 0.5 / 0.6 mm |
| 加工 | 贴片不越界、单元不重叠、端口均匀段 | 几何不等式共 8 条 |

**关于"增益、副瓣"**：本对象是双单元 MIMO 天线而非阵列，副瓣电平（SLL）不作为本次目标；增益通过「辐射效率 + 实现增益」间接进入约束，远场方向图的副瓣/交叉极化留给终验阶段（需导出 `.ffs`）。如实记录这一边界，未把读不到的量硬塞进优化目标。

### 产生的文件 / 改变

- 新建 `MODEL_DECISION.md`：模型定案书，含论文依据（WAMS 2022 / ICEICT 2021 / TENSYMP 2020 / arXiv:2303.00530 / TAP 2026，均附 DOI）、几何拓扑、16 变量表、5 目标 8 约束、GPU 方案、分期实施计划。
- 无 CST 工程改动——本阶段只定指标与约束。

---

## ② 参数化建模

### 做了什么

用 `cst.interface` 驱动 CST 2026 建立全参数化工程。`add_to_history` 失败不抛异常，因此每条建模语句前后都 diff `get_messages()`，见 ERROR 即抛，避免静默错误。

关键建模动作：
1. 写 16 个设计变量 + 固定常量到 CST Parameter List（不是只存 history，避免重建覆盖）。
2. 建 PEC 地板 → 3 块 Brick 做哑铃型 DGS → `Solid.Subtract` 只切地板。
3. 建 FR-4 基板 → 单元 1（贴片 + 馈电凹口 + 3 臂 U 槽）→ `Solid.Subtract` → 馈线 `Solid.Add`。
4. 单元 2 旋转 90° 参数化重建（不用 `Transform.MultipleObjects`，避免自动后缀破坏布尔）。
5. 两个波导端口：`Coordinates "Free"` + `PortOnBound "False"` + 六面 `expanded open`。
6. Hex 网格（时域必需）、双频远场监视（2.45 / 3.5 GHz）、`TD-S` 求解器 `StimulationPort "All"`。

**几何无干涉**：`check_geometry()` 实现 8 条不等式前置拦截（U 槽不越界、馈电槽不越界、单元不越板边、DGS 距端口 ≥6 mm、两端口窗口不相交等），不合格点直接拒绝，不调用 CST。

**核心变量筛选**：用单变量物理探针（改 `patch_L`、`uslot_*`、`feed_w`、`inset` 等逐点求解）定位双谐振族，把 16 维收敛到 10 维核心变量（阶段一开放），进阶 6 维留到阶段二。**这里做的是探针式单变量敏感性筛查，不是严格的 Morris/Sobol 灵敏度分析**——如实标注，避免夸大方法。

**单点基准核验**：标称点求解后跑 8 项校验，7 PASS / 1 FAIL（功率平衡因标称失配使分母偏小而超 3%，记为已知未关闭项，未放宽阈值）。

### 产生的文件 / 改变

| 文件 | 说明 |
|---|---|
| `dualband_mimo_model.py` | 建模 + `evaluate()` 闭环，含 `vba_steps()`、`check_geometry()`、`CstDualBandMimo` 类 |
| `dualband_mimo.cst` | 建成工程，27 个参数（16 变量 + 固定常量 + `port_hw`/`tan_d_freq`），标称点已求解 |
| `verify_singlepoint.py` | 8 项独立核验脚本（异常隔离，单项失败不使整体崩溃） |
| `verify_report.json` | 核验报告：7 PASS / 1 FAIL / 0 NA，`overall` 受功率平衡项影响 |
| `P1_REPORT.md` | P1 单点报告（实测指标、GPU 证据、判定口径修正说明） |

**改动记录**：求解脚本迭代修正过 4 处判定口径——① GPU 字段口径不一致改看末次日志；② 互易性改线性复数判据（避开 −60 dB 深零点噪声）；③ 功率平衡开启 `ActivatePowerLoss1DMonitor`；④ 稳态 −30→−40 dB 并强制重建历史使其生效（旧工程只改脚本不更新已存历史）。

---

## ③ 数学模型

### 做了什么

在 `dualband_mimo_model.py` 内把优化模型定死，做到"几何与目标函数只写一份"，避免优化脚本尺寸与 CST 模型脱节。

**决策变量**：16 维，每维有 `(lo, hi)` 与精度（0.05/0.1 mm），并区分连续与离散。`BOUNDS` 字典是唯一真相源，`PARAM_ORDER` 固定顺序。阶段一取前 10 维 `CORE_PARAMS`，`inset_2` 镜像到 `inset_1` 保证双单元对称。

**适应度函数**（统一最小化）：
- 标量目标（单目标优化器用）：
  `objective = 0.5·mean(match_b1,match_b2) + 0.5·max(match) + 0.25·max(0, worst_iso+15) + 0.05·worst_iso + ecc_pen`
- 向量目标（多目标用）：`[worst_match, worst_iso, -rad_eff, None, A_bbox]`，其中增益/效率取负号统一为最小化。
- `match_bk = max(S11_max, S22_max)` 取带内最差，不用全局最小值替代分段指标。

**约束与惩罚机制**：8 条归一化 `g_k ≤ 0`，走 Deb 约束支配（CDP），不用惩罚函数——可行解永远支配不可行解，都不可行比总违反量 `V = Σmax(0,g_k)`；几何不合法 `V=1000+违反量`，仿真异常记 error 不进缓存。

> 实测中 `f3`（增益）、`f4`（效率）曾因 `cst.results` 读不到远场而为 `None`；后续补读效率曲线（在 2.45/3.5 GHz 远场监视点有采样），把 `rad_eff_min_center` 落进目标与约束，做到"目标只设可读量"。

### 产生的文件 / 改变

- `dualband_mimo_model.py`：新增/确定 `BOUNDS`、`NOMINAL`、`PARAM_ORDER`、`CORE_PARAMS`、`check_geometry()`、`_compute_metrics()`、`evaluate()` 中的 `objectives` / `constraints` / `violation` / `feasible` 字段。
- `optlib/optimizer_adapter.py`：把向量参数 ↔ 字典互转、越界裁剪、取整、缓存键统一到这套 `BOUNDS` 口径，保证评估与核验同尺度。

---

## ④ 选择优化算法

### 做了什么

**选择依据**：单次真实求解约 60 s/次（双端口全激励 + 双频远场 + 稳态 −40 dB），变量维度阶段一 10 维，可用 CPU 6 核 + RTX 3060。预算远低于 200 次时按技能推荐本应走 ParEGO；但代理模块的 ParEGO 不支持约束且 `n_obj≥2`，本问题的匹配约束难以直接表达，故改为**两阶段、全部真实求解**：

1. **约束 NSGA-II**（3 目标 + CDP）：探索 Pareto 形状。种群 8→16，LHS 初始化 + 物理种子热启动，SBX + 多项式变异。
2. **约束 DE**（`current-to-best/1/bin`）：可行性优先，在收窄的物理域内快速压低违反量 `cv`；带 dither 防早熟。
3. **局部 DE**：在最 promising 的双谐振族附近小球域做最终微调（小种群、短预算）。

算法来自 `antenna-optimization` 技能的 `optimizers.py`，通过 `sys.path` 导入，不复制、不改数值内核。

### 产生的文件 / 改变

| 文件 | 说明 |
|---|---|
| `p2_optimize.py` | 约束 NSGA-II 驱动（3 目标 + CDP，`_non_dominated`/`fast_non_dominated_sort` 用官方实现），带缓存与账本 |
| `p3_de.py` | 窄域约束 DE，物理种子热启动，`init_X` 由探针好点构造 |
| `p4_local.py` | 局部 DE，参数域进一步收窄（如 `patch_L 25.6–27.4`、`uslot_l 7.4–9.4`） |

未改动 `optimizers.py` 本体；`optlib/` 只做适配层封装。

---

## ⑤ 搭建自动化闭环

### 做了什么

把"算法给参数 → 仿真 → 回读指标 → 记账"封装成一键循环，全程无需人工干预：

1. **参数写入**：`set_params()` 用 `StoreParameter` 写 CST 参数表，`feed_w` 变化时联动更新 `port_hw`。
2. **重建与开关重施**：`delete_results()` → `full_history_rebuild()`（带 `TypeError` 回退）→ solve 前重施 `Solver.HardwareAcceleration True` 与功率损耗监视器（rebuild 会重置）。
3. **求解**：`run_solver(timeout)`，GPU 加速实测生效。
4. **解析**：`cst.results.ProjectFile(abs, allow_interactive=True)` 读 S1,1/S2,2/S2,1/S1,2 与效率曲线，算带内指标、ECC、互易性、功率平衡。
5. **记账**：每点追加 `p2_ledger.jsonl`（参数、目标、约束、耗时、GPU、时间戳），缓存键为取整参数元组，支持断点续跑。
6. **异常处理**：瞬态失败最多重试 3 次，DE 求解器挂掉时重启 DesignEnvironment；异常记录 `status:"error"` 且**不进缓存**，避免缓存失败点。

### 产生的文件 / 改变

- `dualband_mimo_model.py::evaluate()`：完整闭环封装，返回 `objective`/`objectives`/`constraints`/`violation`/`feasible`/`gpu_active`/`metrics`。
- `optlib/optimizer_adapter.py`：`OptimizationRunner` 提供缓存、JSONL 日志、断点续跑、批量评估适配。
- `p2_ledger.jsonl`：逐次追加的真实评估记录（最终 95 条 simulated，0 error）。
- `optlib/test_optimizer_adapter.py`：适配层自检（不启动 CST，验证缓存/取整/日志逻辑）。

---

## ⑥ 执行迭代寻优

### 做了什么

**先探针、后搜索**（昂贵评估的稳妥路线）：

1. **物理探针**（在 `p2_work.cst` 副本上，约 17 点，不计入正式账本）：发现原 U 槽 15×10.5×1.2 mm 把低频谐振推到 3.24 GHz；压到 10×6×0.6 mm 后低频回到 2.44 GHz（−9.4 dB），但高频落到 3.84–3.86 GHz。据此确定双谐振族与搜索种子。
2. **正式账本 95 次真实求解（eval#1–95，全部 GPU 生效、0 异常、平均 60.5 s/次）**：

| 阶段 | 账本区间 | 次数 | 方法 |
|---|---|---|---|
| 初始探索 | eval#1–14 | 14 | 约束 NSGA-II（seed=42，种群 8） |
| 引导重启 | eval#15–37 | 23 | 约束 NSGA-II（seed=7，物理种子 + 种群 16） |
| 窄域搜索 | eval#38–77 | 40 | 约束 DE（seed=11，current-to-best） |
| 局部微调 | eval#78–95 | 18 | 局部 DE（seed=23，小球域） |

**收敛监控**：每代打印 `sim_count / feasible_in_pop / best_match / best_cv`，写 `p2_status.json`；全程后台作业轮询，不并发驱动同一 DE。终止条件为预算耗尽（非收敛到可行）。

**结果（账本实测）**：

| 指标 | 起点（P1 标称） | 优化最好 | 变化 |
|---|---|---|---|
| 低频带 S11 最差 | −0.72 dB | **−6.29 dB**（中心 −11.34 dB @2.443 GHz） | +5.57 dB |
| 双频两端口最差 Spp | −0.72 dB | **−2.00 dB** | +1.28 dB |
| 最差隔离 S21 | −47.8 dB | **−61.3 dB**（低频） | 更深 |
| 最低辐射效率 | 4.9% | **17.1%–24.8%** | ×3.5–5 |
| 约束违反量 cv | 2.75 | **2.05** | −25% |
| 可行解（cv≤0） | 0 | **0** | 未达标 |

**诚实归因（未收敛到可行）**：低频拉回 2.45 GHz 后高频谐振落在 3.84–3.86 GHz，偏离 3.40–3.60 GHz 目标带；FR-4 h=1.6 mm 在 2.45 GHz 的 −10 dB 理论带宽仅约 50–100 MHz，目标带恰为 100 MHz，属窄带极限。未事后放宽阈值造可行解。

**帕累托前沿**：用户后续要求"只找帕累托前沿"，两路子任务（离线非支配排序 + 论文级出图）在被停止前未落盘；账本 `p2_ledger.jsonl` 完整保留，可随时离线重算前沿与拐点。

### 产生的文件 / 改变

| 文件 | 说明 |
|---|---|
| `p2_ledger.jsonl` | 95 条完整评估记录（参数/目标/约束/耗时/GPU/时间戳），约 116 KB |
| `p2_archive.json` | 离线重算的帕累托档案与代表解 |
| `p2_summary.json` / `p3_summary.json` / `p4_summary.json` | 各轮优化汇总（算法、评估数、最优参数/目标、收敛历史） |
| `p2_opt.log` / `p3_de.log` / `p4_local.log` | 逐次求解日志（本地留存，未上传仓库） |
| `P2_REPORT.md` | P2 完整报告：方法、结果、未达标归因、四个后续方向 |

---

## 附：数据流与复现

```text
论文选型 → MODEL_DECISION.md
   ↓
参数化建模 → dualband_mimo_model.py + dualband_mimo.cst → verify_singlepoint.py → verify_report.json / P1_REPORT.md
   ↓
数学模型(BOUNDS/objectives/constraints) → optlib/optimizer_adapter.py
   ↓
算法(p2_optimize / p3_de / p4_local) ──→ evaluate() 闭环 ──→ p2_ledger.jsonl（95 条）
   ↓
离线归档 p2_archive.py → p2_archive.json / P2_REPORT.md
```

复现命令（PowerShell）：

```powershell
$env:PYTHONPATH=""
$env:CST_HWACC_ALLOW_UNVERIFIED_HARDWARE="1"
$env:CUDA_VISIBLE_DEVICES="0"
python dualband_mimo_model.py build --project dualband_mimo.cst
python verify_singlepoint.py dualband_mimo.cst
python p2_optimize.py --budget 60 --popsize 16 --seed 7
python p2_archive.py
```

**未验证项**：帕累托前沿图与拐点分析尚未产出（子任务被停止）；功率平衡 g8 在标称失配点超 3%，需在匹配改善后细网格复测；增益/效率的目标值来自两远场监视点（2.45/3.5 GHz），非全带连续采样。
