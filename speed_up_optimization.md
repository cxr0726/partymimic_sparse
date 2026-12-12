# 模块 1 批量数据采集耗时瓶颈剖析与加速优化方案

> **适用范围**：`EvoKeypoint-VLA` 模块 1 物理闭环数据引擎（重点覆盖 HUMANO L-9 `plan_a --local-recovery --vla-check` 采集链路，以及后续 A-3 与 `T1`–`T5` 批量合成与同步训练导出）。
> **对应基线与源码快照**：基于 [EvoKeypoint_VLA_BlueprintA_v2_4_Handoff.md](EvoKeypoint_VLA_BlueprintA_v2_4_Handoff.md)、[docs/vla_handoff_1d_sliding_window.md](docs/vla_handoff_1d_sliding_window.md#L298-L310) 以及 `partymimic_sparse`（`agy-dev` @ `c516c37`）源码审计结果。
> 当前 L-9 采集命令、抓取扰动筛选和 50 帧末端验收见[第十四节](#十四局部位置扰动评分和缩短投递验收)。
> 第六节记录 P0 实测，第七节记录六环境 CUDA 对照，第八节记录十二环境回退调度和稳定投递回归。前三节中的方案估算按对应实测复核。

---

## 一、实测基线与核心诊断结论

先汇总 [docs/vla_handoff_1d_sliding_window.md](docs/vla_handoff_1d_sliding_window.md#L298-L310) 记录的 31 个固定 L-9 布局（6 并发、关闭视频渲染）实测数据：

| 实测批次（31 个固定布局，6 并发） | 单布局子进程均值 / 中位数 | P90 / 范围 | 批次总墙钟 | 整轨主尝试数 | 补步完整审计数 | 动作时长均值 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `d6da4de`（`plan_a --local-recovery --vla-check --foot-audit`） | **206.20 / 192.09 s** | 388.25 s / 29.66–568.25 s | **1260.86 s (21.0 min)** | **202**（6.52/布局） | **178**（5.74/布局） | 23.28 s（~1,164 帧） |
| 历史 `plan_a_rigid --dock-first --vla-check` | **71.41 / 70.03 s** | — | **435.29 s (7.3 min)** | **41**（1.32/布局） | **17**（0.55/布局） | 20.96 s（~1,048 帧） |

按这轮历史基线的吞吐（6 并发约 **40.67 s / 条合格参考**）估算，采集单任务 200 条需 >2.2 小时，5 个任务（1,000 条）需 >11 小时，且困难布局极易触发长尾甚至超时。

**核心结论：耗时瓶颈绝对不只是单一的“解 IK 慢”，而是以下四层瓶颈互相叠乘的结果：**
1. **搜索与重算乘数爆炸（最大放大器）**：单布局平均执行 **~22.5–24.5 次完整 1,164 帧仿真回放**与 **~23,000–24,500 帧全身 IK 求解**，其中包含大量可位级等价消除的废尾 IK、死循环仿真与从 `t=0` 反复重跑冻结前缀的浪费。
2. **全身 IK（`ik.py`）单帧实现极重**：每帧调用 **2 次全动力学 `mj_forward`**（含凸包碰撞与椭圆摩擦锥/noslip 求解）+ **冷启动稀疏 OSQP** 求解极小规模稠密 QP（$n=35$）+ 重复 `ConvexHull` 与 SciPy `Rotation`。
3. **被严重低估的隐性大头——`sparse5.onnx` 单线程 CPU 内存带宽瓶颈 + 物理多余开销**：底层策略约 **8.7M–9.1M FP32 参数（~35–36 MB/步）** 锁死在单线程 `CPUExecutionProvider`，多进程并发时彻底打穿 CPU L3 缓存受限于主存带宽；同时 `L9Scene.step_ctrl` 每 50 Hz 拍多算了 1 次完整 `mj_forward`。
4. **外围工程调度开销**：每条布局起全新 `subprocess`（重复导入 `torch`/`mjlab`、重编译 XML 凸包与 ONNX session）、批量采数开启无用的 `--foot-audit` 写盘，以及未按难度排序导致的波次尾延迟。

---

## 二、模块 1 批量采数耗时瓶颈逐层解剖

### 2.1 瓶颈一：搜索与重算乘数爆炸（最大放大器）

逐行审计 [src/partymimic/evokeypoint/l9/collector.py](src/partymimic/evokeypoint/l9/collector.py) 与 [src/partymimic/evokeypoint/l9/docking.py](src/partymimic/evokeypoint/l9/docking.py)，`d6da4de` 单布局平均开销拆解如下：
- **主循环尝试**：`202 / 31 = 6.52` 次/布局；每次尝试跑 **2 次**完整仿真（Rollout A 逐拍生成 + L2249 Rollout B 1D 滑窗重放）= **~13.04 次完整回放**，且每次尝试调用 4 次 `ik.solve` ≈ **~19,600 IK 帧**。
- **实测补步搜索**：`178 / 31 = 5.74` 次完整审计/布局（外加 `try_fresh_measured_docking` 内的预览 `measure()`），贡献 **~6.5–8.0 次完整回放**与 **~3,500–4,500 IK 帧**。
- **终验门**：1 次独立确定性重放（含 `foot_audit`）+ 2 次 VLA 分块重放（50/15 与 50/20）= **3.0 次完整回放**。
- **单布局均值总计**：**~22.5–24.5 次完整 1,164 帧 MuJoCo+ONNX 回放**（≈ 27,300 个控制拍 ≈ **109,000 次 200 Hz 物理子步**）+ **~23,000–24,500 帧全身 IK** + **~15,000 帧 FK 证书复算**。

其中存在 **4 处极高占比的纯冗余计算**：

1. **主循环每轮做 4 次“从当前帧到结尾”的全尾段 IK，60% IK 帧当场作废**（[l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L1823-L2147)）：
   - **Call 1（L1824）**：`ik.solve(iter_target, stance, qpos0)` 求解全部 `0..1164` 帧；但在 `plan_a` 中，走到 L1920（`f == arrival_frame` ≈ 200）时 `anchor_pickup=True` **必然触发** L1966 重解 `200..1164` 并覆盖 `feasible[200:]` —— 第一次解的后 **~950 帧从未被使用**（实际仅需解到 `arrival_frame + FUTURE`）！
   - **Call 2（L1966）**：重解 `200..1164`，到 L1997（`f == carry_arr` ≈ 650）时再次被 L2027 覆盖 `650..1164` —— 又白解 **~500 帧**！
   - **Call 3（L2027）**：重解 `650..1164`，到 L2048（`f == basket_settle_frame` ≈ 800）时再次被 L2136 覆盖 `800..1164` —— 再白解 **~350 帧**！
   - **Call 4（L2136）**：重解 `800..1164`（~364 帧）。
   - **合计**：单次尝试解了 `1164 + 964 + 514 + 364 ≈ 3,006` 帧，实际被读取的仅 `210 + 460 + 160 + 364 = 1,194` 帧，**纯浪费 2.52×（零语义变更即可删除）**。

2. **主循环 Rollout A 在 `basket_settle_frame` 之后是 100% 死计算**（[l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L2048-L2256)）：
   - 在 `open_loop=True`（`plan_a`）模式下，过了 `f == basket_settle_frame`（L2048）之后再无任何重规划或在线反馈。
   - 然而 `while f < n_frames` 依然继续执行剩余 ~364 帧的 `controller.act()` 与 `scene.step()`，紧接着在 L2249 立刻通过 `_replay_packets` **彻底覆写 `rows` 和 `actions`**！
   - 在 `basket_settle_frame` 重解完成后直接 `break` 并拼接 `feasible[f+1:]` 与 `ik_state[f+1:]`，可直接省掉 **~31% 的 Rollout A 仿真开销**，且结果**100% 位级等价**。

3. **补步搜索反复从 `t = 0` 重跑已冻结的前 ~650 帧**（[l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L1639-L1647)、[l9/docking.py](src/partymimic/evokeypoint/l9/docking.py#L169-L233)、[l9/docking.py](src/partymimic/evokeypoint/l9/docking.py#L262-L459)）：
   - 在 `try_measured_docking`（最多 5 轮腕部微调 × 最多 `3 × 4 = 12` 组候选）与 `try_fresh_measured_docking` 中，`cmd[:carry_arr]` 完全冻结不变。
   - 尽管 [`L9Scene.snapshot()`](src/partymimic/evokeypoint/l9/scene.py#L240-L247) 与 [`Sparse5Controller.snapshot()`](src/partymimic/evokeypoint/controller.py#L53-L65) 都已现成存在，现行代码每次测试候选都从 `initial_state (t = 0)` 重跑整段 Approach + 抓篮 + 持篮步行（~650 帧）。
   - 尤其在 [`try_fresh_measured_docking`](src/partymimic/evokeypoint/l9/docking.py#L381) 中，`measure(new_cmd, new_hand, settle_frame)` 调用 `measure_docking` 把整条 ~1,200 帧跑完只为读取 `settle_frame` 和 `a_grasp` 两处状态，紧接着 L423 `audit_candidate` 再从 `t = 0` 跑满 1,200 帧！
   - 只要在 `carry_arr - FUTURE` 处保存一次 `(scene_snap, ctrl_snap, prefix_rows, prefix_forces)`，后续所有候选测试只需续跑后半段（~400–500 帧；`measure()` 到目标 `frame` 即停只需 ~70–200 帧），仅最终胜出候选做 1 次完整 `t = 0` 确定性复验。

4. **整轨粗粒度缓存失效与缺少 Fail-Fast 早停**：
   - [l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L1774-L1821) 中只要 `stations_xy`、`wrist_delta`、`dock_gait` 任一字段变化（即便仅改了末尾苹果抓取 `wrist_delta[2]`），就会将整条 `cached_base_ik` 全部作废；
   - 主循环中即便在 `arrival_frame` 或抓篮阶段就已明显失败（且不满足 `recovery_seeds` 条件），仍继续跑完 Rollout A 与 Rollout B 的全部帧。

---

### 2.2 瓶颈二：全身 IK（`ik.py`）单帧实现极重（单帧可提速 20–50×）

逐行核查 [`WholeBodyIK.solve`](src/partymimic/evokeypoint/ik.py#L183-L337) 的帧循环（L229–337），存在 **3 处严重低效实现**：

1. **每帧调用两次全动力学 `mj.mj_forward(m, d)`（L230 与 L332）**：
   - `L9Scene` 包含 G1（29 DoF）+ 双侧 Dex3（14 DoF）+ 篮子/苹果多凸包 mesh + `mjCONE_ELLIPTIC` + `impratio=10` + `noslip_iterations=2`。调用 `mj_forward` 会完整执行 **3D 凸包碰撞检测 + 接触约束求解 + 动力学加速度**；
   - 而且 L332 在循环末尾调用 `mj_forward` 更新完 `d` 后，下一帧 L230 对**完全相同的 `d.qpos`** 再次调用 `mj_forward`！
   - 实际上 IK 仅读取 `d.xpos`/`d.xquat`/`d.xmat`、`mj_jacBody`/`mj_jac`/`d.subtree_com`/`mj_jacSubtreeCom` 以及 `mj_geomDistance`，完全不依赖动力学与接触力，只需**循环前 1 次 + `mj_integratePos` 后每帧 1 次 `mj_kinematics(m, d)` + `mj_comPos(m, d)`**（同仓 [`BimanualFeasibleReference`](src/partymimic/evokeypoint/l9/collector.py#L83-L84) 和 [`project_wrist_offsets`](src/partymimic/evokeypoint/l9/distill.py#L136-L137) 已经采用该做法），仅此一项即可将 IK 内部 MuJoCo 调用提速 **30–100×**。

2. **用冷启动稀疏 ADMM（OSQP）硬解极小规模稠密 QP（L304–326）**：
   - 本问题规模极小：变量维度仅 **$n = 35$**（6 浮基 + 29 关节），约束仅 **$m \approx 40\text{–}45$**（35 盒约束 + 4–6 条 CoM 凸包不等式 + 0–3 条避障不等式），且 Hessian $P = A^\top A + 0.025I \succ 0$ 为**严格正定稠密 $35 \times 35$ 矩阵**。
   - 现行代码每帧 `qp = osqp.OSQP()` 新建工作区 → 两次 `scipy.sparse.csc_matrix` 稠密转稀疏 → Ruiz 缩放 + AMD 排序 + 符号/数值稀疏 LDL 分解 → **零冷启动**迭代至紧容差 `eps_abs = eps_rel = 2e-5`。一阶 ADMM 对小型病态 QP 收敛极慢，极易出现罚参数停滞（实测 `ep2_full_s304` 跑满 `3,000 + 9,000 + 3,000 = 15,000` 次迭代才收敛）。
   - **理论最优解法**：
     - **无约束 Cholesky 快速通道**：对严格凸 QP，先计算无约束全局最优解 $x_u = -P^{-1}q$（$35\times 35$ 稠密 Cholesky 仅需 **~5 µs**）。只要检验满足 $l \le C x_u \le u$（在大部分非极限/安全站姿帧命中率达 **70–85%**），$x_u$ 即为**数学上严格精确的全局最优解（$10^{-15}$ 精度）**，直接跳过 QP 求解器！
     - **对偶有效集稠密求解器 + 跨帧热启动**：当有约束激活时，使用专为小型稠密 QP 设计的对偶有效集求解器——**`DAQP`**（`mink` 默认求解器）、**`ProxQP`（dense 后端）** 或 MuJoCo 4.1 内置 C 函数 **`mju_QP`**，配合上一帧有效集热启动，单帧求解仅需 **15–50 µs**（比冷启动 OSQP 快 **20–100×**），且彻底消除 ADMM 收敛卡死。

3. **逐帧 Python / SciPy 琐碎开销**：
   - [`_constraints`](src/partymimic/evokeypoint/ik.py#L152-L156) 在双脚钉死的数百个连续帧内每帧重跑 `scipy.spatial.ConvexHull`（完全可按支撑脚位姿缓存）；
   - 每帧循环内创建 ~12 次 `scipy.spatial.transform.Rotation` 对象（改用 MuJoCo 原生 C 函数 `mj.mju_subQuat` 或纯 NumPy 向量化四元数可省 ~0.2 ms/帧）。

---

### 2.3 瓶颈三：CPU 物理仿真 + 隐性大头 `sparse5.onnx` 单线程内存带宽瓶颈

1. **隐藏大头：`DeploySparse5` 约 8.7M–9.1M 参数（~35 MB/步）跑在单线程 CPU ONNXRuntime**（[controller.py](src/partymimic/evokeypoint/controller.py#L30-L35)、[networks.py](src/partymimic/networks.py#L313-L361)、[export_deploy_onnx.py](tools/export_deploy_onnx.py#L106-L145)）：
   - 核查 [`Policy`](src/partymimic/networks.py#L313-L361) 结构：`enc`（`510 → 2048 → 1024 → 512 → 256 → 32`）约 **3.80M 参数**，`dec`（`1049 → 2048 → 1024 → 512 → 256 → 29`）约 **4.91M 参数**，外加可选 `kp2q` 共 **~8.7M–9.1M FP32 参数 ≈ 35–36 MB 权重**。
   - Batch=1 的全连接网络前向属于极端 **Memory-Bandwidth Bound**（算术强度仅 0.5 FLOP/Byte），每次 `controller.act()` 必须完整读取 ~35 MB 权重。
   - 当 6–14 个并发子进程（[collect_l9_vla_batch.py](tools/data/collect_l9_vla_batch.py#L181) 默认 14 worker）同时以 `CPUExecutionProvider`、`intra_op_num_threads=1` 推理时，总权重工作集达 **210–490 MB**，彻底击穿 CPU L3 缓存，所有进程争抢 DDR 主存带宽！满载下单次 `controller.act()` 可达 **1.5–3.5 ms**，乘以单布局 ~27,300 次调用，仅 CPU ONNX 推理即可占 **~40–85 s/布局**！
   - 值得注意的是，[`Policy.encode(goal)`](src/partymimic/networks.py#L372-L374)（占 44% 权重）**完全不依赖机器人实时状态 `proprio`**，只依赖参考窗口 `ref_kp`，具备极强的批量预计算潜力。

2. **`L9Scene.step_ctrl` 每 50 Hz 拍多算 1 次完整 `mj_forward`**（[l9/scene.py](src/partymimic/evokeypoint/l9/scene.py#L259-L271)）：
   - L265–268 执行 4 次 200 Hz `mj_step` 后，L271 紧接着额外调用一次完整 `mj_forward`；下一拍第一次 `mj_step` 中的 `mj_step1` 会立即对相同的 `(qpos, qvel)` 重复计算位置/碰撞阶段——相当于每拍白多算 **~20–25%** 物理量。按 MuJoCo 官方文档推荐拆分为 `mj_step2` + `mj_step1` 即可消除重复。

3. **Python 层每子步/每帧接触遍历开销**：
   - [`interfoot_force`](src/partymimic/evokeypoint/gait_metrics.py#L7-L17) 在每个 200 Hz 子步（单布局 ~10 万次）用 Python 遍历 `data.contact`；[`L9Scene.contacts`](src/partymimic/evokeypoint/l9/scene.py#L290-L342) 每 50 Hz 拍遍历全部接触并调用 `mj_contactForce`。用预计算的 geom 布尔掩码过滤后再调 `mj_contactForce`（或搜索阶段仅 50 Hz 粗查，终验再跑 200 Hz）可显著减少 Python 解释器开销。

---

### 2.4 瓶颈四：外围工程开销（进程冷启动 + 无用审计落盘 + 调度长尾）

1. **逐条起新 `subprocess`**（[validate_humano_l9.py](tools/data/validate_humano_l9.py#L106-L119)、[collect_l9_vla_batch.py](tools/data/collect_l9_vla_batch.py#L126-L134)）：每条布局都重新 `import torch`/`mjlab`/`scipy`/`onnxruntime`，重新解析 XML 凸包 mesh 编译 `MjModel` 并初始化 ONNX session（白耗 ~2–5 s/条）。
2. **批量采数仍开启 `--foot-audit`**（[collect_l9_vla_batch.py](tools/data/collect_l9_vla_batch.py#L118)）：[`SoleMeasurements`](src/partymimic/evokeypoint/foot_audit.py#L10-L54) 逐帧计算双脚底 geom 距离与滑移雅可比并 gzip 写 `foot_frames.csv.gz`，但同步训练导出器 [`export_l9_episode`](src/partymimic/evokeypoint/l9/vla_export.py#L287-L475) 并不读取该文件。
3. **长尾效应（Straggler）**：单条耗时跨度高达 29.66–568.25 s，默认按清单顺序提交会导致慢例卡在最后，31 例实测批墙钟 1260.86 s 比 6 核理想均分（1065 s）多耗 **18%**。按步距/转角估计难度降序调度（LPT）可明显压缩总墙钟。

---

### 2.5 量级占比估算与实机一键精确剖析方案

基于 `d6da4de` 最小值（`29.66 s`，1 轮过关、无 approach，约 1,550 IK 帧 + 4,000 仿真帧）与均值（`206.20 s`，约 23,300 IK 帧 + 27,300 仿真帧）的线性分解，单布局 206 s 的大致耗时占比估算如下：

| 耗时大项 | 估算占比 | 估算耗时 / 布局 | 核心根因 |
| :--- | :---: | :---: | :--- |
| **全身 IK 求解（`ik.solve`）** | **~30%–45%** | ~60–95 s | 4 次全尾段重解（2.5× 冗余）× 双 `mj_forward` × 冷启动 OSQP |
| **CPU ONNX 策略推理（`controller.act`）** | **~25%–40%** | ~50–85 s | ~35 MB MLP 跑单线程 CPU，多并发击穿 L3 缓存（~27k 次/布局） |
| **CPU MuJoCo 物理与接触统计（`scene.step` + `_observe`）** | **~20%–35%** | ~40–70 s | ~23.5 次全轨回放（含补步从 `t=0` 重跑）× 5 次/拍求解（多余 `mj_forward`） |
| **FK 证书 + 进程冷启动 + `foot_audit` / 落盘** | **~5%–10%** | ~10–20 s | 子进程重复编译模型/加载 ONNX、重复 FK 校验、gzip 写盘 |

> **实机实测建议**：优化动工前，建议在目标机器上对 1 条代表性耗时布局（如 `ep2_moderate_02` 或 `ep2_full_s304`）运行以下零侵入脚本，3 分钟即可拿到该 CPU 型号上的精确毫秒账本：
> ```bash
> MUJOCO_GL=disable .venv/bin/python - <<'PY'
> import json, time
> from pathlib import Path
> from partymimic.evokeypoint.ik import WholeBodyIK
> from partymimic.evokeypoint.controller import Sparse5Controller
> from partymimic.evokeypoint.l9.scene import L9Scene
> from partymimic.evokeypoint.l9 import collector as C
>
> stats = {}
> def wrap(obj, attr, label):
>     fn = getattr(obj, attr)
>     def wrapped(*a, **kw):
>         t0 = time.perf_counter()
>         try:
>             return fn(*a, **kw)
>         finally:
>             t, n = stats.get(label, (0.0, 0))
>             stats[label] = (t + time.perf_counter() - t0, n + 1)
>     setattr(obj, attr, wrapped)
>
> wrap(WholeBodyIK, "solve", "ik.solve")
> wrap(Sparse5Controller, "act", "onnx.act")
> wrap(L9Scene, "step", "mj.step")
> wrap(L9Scene, "contacts", "mj.contacts")
> wrap(C, "_fk_certificate_1d", "fk_cert")
>
> skill = json.loads(Path("data/humano_l9/skills/episode_000002.json").read_text())
> t0 = time.perf_counter()
> C.collect_l9(
>     skill, "results/humano_a3/sparse5.onnx", "data/humano_l9", "/tmp/l9_prof",
>     start_offset_xy=(-0.5269, -0.1152), start_yaw_deg=30.7817,
>     table_offset_xy=(0.562, -0.0886), table_yaw_deg=-16.4587,
>     basket_offset_xy=(-0.0307, -0.1764), basket_yaw_deg=-12.8677,
>     apple_offset_xy=(0.0521, -0.0527),
>     mode="plan_a", local_recovery=True, vla_check=True, foot_audit=True,
> )
> total = time.perf_counter() - t0
> print(f"TOTAL: {total:.2f}s")
> for k, (t, n) in sorted(stats.items(), key=lambda kv: -kv[1][0]):
>     print(f"  {k:14s}: {t:7.2f}s ({100*t/total:5.1f}%) | calls={n} | avg={1000*t/max(n,1):.3f}ms")
> PY
> ```

---

## 三、哪些部分适合放到 GPU 上跑？（前沿调研与避坑结论）

**核心原则：绝不能把现有 $B=1$ 逐帧串行代码直接往 GPU 上搬（CUDA kernel launch 延迟会反向拖慢）；必须按“是否可大批量并发 + 物理精度一致性要求”拆分决策。**

结合 2025–2026 机器人仿真与优化生态调研，四大模块的 GPU 加速评估如下：

| 计算模块 | 是否推荐上 GPU | $B=1$ 串行上 GPU | 批量并行（$B=32\text{–}512$）上 GPU | 技术结论、最新工具与核心避坑点 |
| :--- | :---: | :---: | :---: | :--- |
| **1. `Sparse5` 底层策略推理（~9M 参数 MLP）** | 已实装原 `.pt` FP32 + CUDA Graph | 低延迟取决于合批、拷贝与进程间通信 | 大批量模型吞吐待测。12 槽对照实测平均 1.66 个有效请求/批 | MuJoCo 仍在 CPU 执行。GPU 与 ONNX 的浮点差异可改变落物接触，入库使用 CPU ONNX 复验。冻结参考的 `encode(goal)` 与 `kp2q(goal)` 可单独评估缓存。 |
| **2. 全身约束 IK（`ik.py`）** | **⚠️ 先改 CPU，超大规模再考虑 GPU** | **❌ 变慢！**（$n=35$ 过小且时间串行，kernel launch 开销反超计算） | **✅ 批量可行**：**`cuPIQP`**（arXiv:2610.41021，GPU 批量内点法 QP，最高 16,384 并行）、**`PyRoKi`**（JAX 批量 LM，比 cuRobo 快 1.4–1.7×）、**`cuRoboV2`**、**`ReLU-QP`** | **关键判断**：在 CPU 上修掉双 `mj_forward` + 60% 废尾求解 + 换 `DAQP`/Cholesky 快通道后，单条 1,164 帧 IK 将从 ~5 s 暴降至 **~0.1–0.2 s**（占总耗时 <2%），**单卡采 200 条/任务完全无需为 IK 维护 GPU 求解栈**；仅当未来要一次性并行生成数千条轨迹候选时，才值得引入 `cuPIQP` 或 `PyRoKi`。 |
| **3. MuJoCo 物理仿真（`L9Scene`）** | **⚠️ 有条件可行（`MuJoCo-Warp`）** | **❌ 变慢！**（官方文档明确 MJWarp 针对高吞吐而非低延迟） | **🔥 10–50× 总吞吐**（单卡 4090 并行 128–512 环境；项目 `uv.lock` 已含 `mujoco-warp==3.11.0` 与 `mjlab==1.6.0`） | **必须警惕的两大硬坑**：<br>① `mujoco_warp` **不支持 `noslip_iterations > 0`**（官方 GitHub Issue #87 已关闭且不计划实现，因 noslip 为串行 PGS 后处理），而 [`l9/scene.py`](src/partymimic/evokeypoint/l9/scene.py#L155-L157) 依赖 `elliptic + impratio=10 + noslip_iterations=2` 抑制 Dex3 抓苹果/提篮滑脱。<br>② `mujoco_warp` 为 **FP32**（CPU MuJoCo 为 FP64），凸包 narrowphase 与椭圆摩擦存在微小 parity 差异（Issue #1415/#1885/#2090），不能 1-bit 替代 CPU 确定性验收。<br>**可行路线**：① **GPU 批量粗筛 + CPU 精确过门**（4090 并行扫数百个布局×站位/步态/补步候选，仅胜出者过 1 遍 CPU 门）；或 ② 先实测将 `L9Scene` 物理统一为 **`pyramidal + noslip=0`**（与 [env.py](src/partymimic/env.py#L77-L86) 中 `PartyMimic` 训练配置完全一致），若 Dex3 抓握稳健则可直接全链路原生 GPU 并行。 |
| **4. 视觉 RGB 渲染与导出（`vla_export.py`）** | **✅ 建议 GPU 渲染 + 硬编** | EGL 已在 GPU 渲染 | 多进程 EGL + `h264_nvenc` | 采数阶段已设 `MUJOCO_GL=disable` 不耗时；但导出 200+ 条 `640×360 @ 50Hz` MP4 时，改用 `h264_nvenc` 硬编并向量化 [vla_export.py](src/partymimic/evokeypoint/l9/vla_export.py#L596-L602) 的 `q01/q99` 双重循环可显著压缩导出时间。 |

### 3.1 `Sparse5` 底层策略上 GPU：现行 ONNX 的限制与三种落地方案

针对“**现有 `sparse5.onnx` 能否直接放到 GPU 推理？需要导出什么模型？**”，经源码核查（[pyproject.toml](pyproject.toml#L22-L23)、[controller.py](src/partymimic/evokeypoint/controller.py#L30-L35)、[tools/export_deploy_onnx.py](tools/export_deploy_onnx.py#L106-L200)）有以下两点硬限制与三种落地方案：

#### 现有 `sparse5.onnx` 的 2 个硬限制
1. **当前依赖为纯 CPU 版 `onnxruntime`**：[pyproject.toml](pyproject.toml#L22-L23) 装的是 `onnxruntime>=1.23.2`（不含 CUDA EP），[`Sparse5Controller`](src/partymimic/evokeypoint/controller.py#L33-L35) 硬编码了 `providers=["CPUExecutionProvider"]`。若用 ORT 跑 GPU 需先卸载 `onnxruntime` 再安装 **`onnxruntime-gpu`**（并对齐本机 CUDA/cuDNN）。
2. **现有 `sparse5.onnx` 写死了 `batch_size = 1`，无法合批**：[`DeploySparse5`](tools/export_deploy_onnx.py#L106-L145) 与 [`export_sparse5`](tools/export_deploy_onnx.py#L198-L200) 的三个输入全是 **1D 扁平向量**（`proprio: [H*93]`、`root_quat_hist: [H*8]`、`ref_kp: [(W+1)*42]`），内部 `.view(self.W + 1, ...)` / `.reshape(1, -1)` / `.unsqueeze(0)` 均按单样本硬编码且未传 `dynamic_axes`。直接切 `CUDAExecutionProvider` 只能跑 `B = 1`，既无法合批释放显存带宽，也会在多进程各自建 session 时浪费多份 CUDA 上下文显存，且无法拆分预计算 `encode(goal)`。

#### GPU 推理的三种模型与落地路径

| 方案 | 需要导出什么模型？ | 依赖改动 | 批量 (`B=16–64`) + 预计算 `z` | 推荐场景 |
| :--- | :--- | :--- | :---: | :--- |
| **方案 A：PyTorch GPU 直接加载原 `.pt`** | **无需导出任何新模型**（直接复用训练 `.pt`，如 `ckpt_200000.pt`） | **零新依赖**（`uv.lock` 已有 `torch==2.9.0+cu128`） | **✅ 全部支持**（+ CUDA Graph） | **⭐ 首选（有原 `.pt` 时最省心、最快）** |
| **方案 B：从 `.pt` 重导动态 Batch ONNX** | 导出 `sparse5_batched.onnx`（可选拆 `encoder` / `decoder` 两个 ONNX） | 需换装 `onnxruntime-gpu`（或 TensorRT） | **✅ 支持批量**（拆分后可预计算 `z`） | 需保留纯 ONNX / C++ 跨语言部署契约 |
| **方案 C：手头仅有一份 `sparse5.onnx`（无 `.pt`）** | ① 直接跑现成 `.onnx`（仅 `B=1`）；<br>② **推荐**：把 `.onnx` 权重直接读回 PyTorch 批量模型 | ① 换装 `onnxruntime-gpu`；<br>② 仅用 `onnx` 包读权重进现成 `torch` | ① ❌ 仅 `B=1`；<br>② **✅ 全部支持** | 暂时拿不到原 `.pt` 时的最佳替代 |

- **方案 A 实装**使用带前导 batch 维的 [`DeploySparse5`](src/partymimic/sparse5_deploy.py) 与单进程 CUDA Graph。冻结参考的 `encode(goal)` 和 `kp2q(goal)` 都可进一步评估预计算。缓存要匹配实际下发的完整前瞻窗口，实测本体特征继续逐帧计算。
- **方案 B 实施要点（动态 Batch ONNX）**：基于上述 `BatchedDeploySparse5` 重新导出，传入动态 batch 轴并在推理端配合 `CUDAExecutionProvider` + `IOBinding`：
  ```python
  torch.onnx.export(
      batched_dep,
      (prop_b, rq_b, rk_b),
      "sparse5_batched.onnx",
      input_names=["proprio", "root_quat_hist", "ref_kp"],
      output_names=["action"],
      dynamic_axes={
          "proprio": {0: "B"},
          "root_quat_hist": {0: "B"},
          "ref_kp": {0: "B"},
          "action": {0: "B"},
      },
      opset_version=17,
      dynamo=False,
  )
  ```
- **方案 C 实施要点（无 `.pt` 复用现成 `.onnx`）**：现行 `sparse5.onnx` 仅含标准 `Linear + ELU + RunningNorm` 与运动学张量运算（无自定义算子，全部权重位于 `graph.initializer`），可直接解析 initializer 权重灌入 PyTorch `BatchedDeploySparse5`（或经 `onnx2torch` 转换），无需原 `.pt` 即可获得与方案 A 等同的批量 GPU 推理与 `z` 预计算能力。
- **精度与验收两条实战铁律**：
  1. **坚持 FP32，不要盲目开 FP16/BF16**：`Sparse5` 仅 ~9M 参数（~35–46 MB），在 4070 SUPER / 4090 上 FP32 批量前向仅 ~0.2 ms、显存仅占几十 MB；保持 FP32 可把 GPU 与 CPU ONNX 的单步误差压在 $\sim 10^{-6}$。
  2. **搜索走 GPU，终验对齐部署后端**。胜出参考用 CPU `sparse5.onnx` 两次整轨复验确定性，并各跑一次 50/15 与 50/20。浮点差异对接触的影响见第七、八节。

> **方案 A 已接入实验采集入口。** 同一份原始 `.pt` 由单个 GPU 进程加载，CPU worker 通过共享内存传送观测。当前实现使用固定大小的 CUDA Graph 和编译后的运动学，GPU 搜索、同后端确定性以及 CPU ONNX 入库复验详见第七节。本节的显存、批量吞吐和延迟数字是选型估算。

### 3.2 CPU 侧的“零架构改动”生态红利
- **MuJoCo 4.1.0（2026-12-01 发布）**：当前 `uv.lock` 锁在 `3.11.0`。4.1.0 新增 **4-wide SIMD 核**（官方基准实测 **Unitree G1 + 灵巧手 CPU 步进提速 ~1.3×**，Shadow Hand/ALOHA 提速 2.1–2.2×），并原生内置 C 层对偶有效集稠密 QP 求解器 **`mju_QP`**（原生支持盒约束、双边线性不等式、软约束与有效集热启动，零外部依赖）。升级前在 31 个固定布局上跑一遍回归确认通过率即可无痛白拿提速。
- **C++ 多线程 CPU 步进**：若物理层坚持使用 CPU FP64 + `noslip=2`，可借助 MuJoCo 官方 `mujoco.rollout`（或社区持久化环境池 `MuJoCoUni` `BatchEnvPool`）绕开 Python GIL，在单进程内驱动多核 C++ 线程并行推进多个候选环境并与单 GPU 策略服务对接。

---

## 四、分优先级优化落地路线图

按实测收益安排后续工作。P0 和 FP32 CUDA 推理已经实现。十二环境运行的采集吞吐和单布局工作时间分别看第八节。早期的 `8×–20×`、`10–25 s/条` 与 `200 条 5–10 分钟` 均为规划估算，当前面板的实现收益以批次墙钟为准。

### P0（初版预计提速 3.5×–6×，本机组合复测 1.60×，见第六节）

1. **消除主循环 60% 废尾 IK 与 31% 死代码仿真**（[src/partymimic/evokeypoint/l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L1823-L2256)）：
   - `mode == "plan_a"` 下，Call 1（L1824）仅求解 `[:arrival_frame + FUTURE]`（若 `has_approach`），Call 2（L1966）仅求解 `[arrival_frame : carry_arr + FUTURE]`（若 `has_carry_walk`），Call 3（L2027）仅求解 `[carry_arr : basket_settle_frame + FUTURE]`，仅 Call 4（L2136）解到 `n_frames`；
   - `open_loop=True` 下，L2048 完成 `stage2_retargeted` 重解后直接 `break`，把 `feasible[f:]` 和 `ik_state[f:]` 拼入 `cmd_seq` / `q_seq`，直接进入 L2249 的 `_replay_packets`；
   - 仅当修改到 Stage 0 站位时才失效 Stage 0 的基础 IK 缓存，避免改桌前参数时重算前期段。
2. **补步搜索启用快照分叉续跑**（[src/partymimic/evokeypoint/l9/collector.py](src/partymimic/evokeypoint/l9/collector.py#L1597-L1648)、[src/partymimic/evokeypoint/l9/docking.py](src/partymimic/evokeypoint/l9/docking.py#L169-L459)）：
   - 对每个 `seed` 在 `fork_f = max(0, carry_arr - FUTURE)` 处调用现成的 `scene.snapshot()` 与 `controller.snapshot()` 保存前缀快照与前缀 `rows[:fork_f]`、`forces[:fork_f]`；
   - `audit_docking` 与 `measure_docking` 均从 `fork_f` 恢复并续跑；且 `measure_docking(cmd, hands, stop_frame)` 在跑完 `stop_frame`（或 `a_grasp`）后立刻停止，不再空跑尾段；
   - 仅在选出最终胜出候选后，于 L2734 执行 1 次从 `t = 0` 的完整独立确定性复验。
3. **修复 `ik.py` 双 `mj_forward` 与逐帧开销**（[src/partymimic/evokeypoint/ik.py](src/partymimic/evokeypoint/ik.py#L139-L337)）：
   - L230/L332 两次全动力学 `mj_forward` 改为循环前 1 次 + `mj_integratePos` 后每帧 1 次 `mj_kinematics(m, d)` + `mj_comPos(m, d)`；
   - 在 `_constraints()` 中按 `(tuple(stance_poses.ravel()))` 缓存双脚 `ConvexHull` 方程；
   - 用 `mj.mju_subQuat` 或纯 NumPy 运算替代逐帧 12 次 `scipy.spatial.transform.Rotation`。
4. **常驻 Worker 池 + 精简批量采集参数**（[tools/data/collect_l9_vla_batch.py](tools/data/collect_l9_vla_batch.py)）：
   - 改 `subprocess.run` 为 `ProcessPoolExecutor` 常驻 worker，每个 worker 只加载 1 次 `Sparse5Controller` 与基础 `MjModel`（不同布局只更新桌/篮/苹果位姿与重置状态）；
   - 批量采 VLA 数据时默认关闭 `--foot-audit`（省去 `SoleMeasurements` 逐帧距离/雅可比与 gzip 落盘，仍保留 200 Hz `interfoot_force <= 1.0 N` 验收门）；
   - 任务清单按 `||start_offset_xy|| + ||table_offset_xy|| + |start_yaw_deg|` 降序提交（LPT 调度），消灭末尾长尾空转。

### P1（CUDA 与同池回退已实现，后续优先减少物理重放）

1. **`Sparse5` 底层策略迁移至常驻 GPU 批量推理服务**（[src/partymimic/evokeypoint/controller.py](src/partymimic/evokeypoint/controller.py)，模型选型与导出细节见 **§3.1 方案 A/B/C**）：
   - 优先按 **§3.1 方案 A** 直接用 PyTorch GPU 加载原 `.pt` 构建 `BatchedDeploySparse5`（FP32 + `torch.cuda.CUDAGraph`，零新依赖；无 `.pt` 时按方案 C 从现有 `sparse5.onnx` 读取权重灌入，或按方案 B 导出带 `dynamic_axes` 的 `sparse5_batched.onnx`）；
   - 当前 worker 用固定槽位的共享内存提交观测。实测批大小与合批等待影响后续收益，可扫 `--gpu-batch-wait-us` 并对照请求分布和验收质量。
   - 进一步评估 [`Policy.encode(goal)`](src/partymimic/networks.py#L372-L374) 和 `kp2q(goal)` 的冻结参考缓存。
   - CPU `sparse5.onnx` 继续独立复核。CPU 回退与 GPU 搜索共用工作进程池，拒收后可立即交给空闲进程。
2. **用“Cholesky 快通道 + 对偶有效集稠密 QP”替换 OSQP**（[src/partymimic/evokeypoint/ik.py](src/partymimic/evokeypoint/ik.py#L300-L328)）：
   - 每帧先做 $35 \times 35$ 稠密 Cholesky 求解 $x_u = -P^{-1}q$ 并检查 $l \le C x_u \le u$，满足则直接精确返回；
   - 约束激活时调用 **`daqp`**（或 **`proxsuite` ProxQP dense**，或升级 MuJoCo 4.1 后直接调原生 C 接口 **`mujoco.mju_QP`**）并跨帧热启动有效集。单条布局总 IK 耗时压至 **< 1 s**，同时根除 `ep2_full_s304` 类 ADMM 收敛卡死。
3. **优先评估物理与搜索策略精简**。
   - 优先复用更多候选的冻结前缀，对已经无法过门且无需保留救援状态的候选提前停止。
   - 对 [`L9Scene.step_ctrl`](src/partymimic/evokeypoint/l9/scene.py) 的 `mj_forward` 做调用顺序实验，逐拍验证 implicitfast 状态、接触力及两个 Oracle 回放。
   - [`interfoot_force`](src/partymimic/evokeypoint/gait_metrics.py#L7-L17) 先按预计算足部 geom 掩码做向量化初筛，命中双脚接触才调 `mj_contactForce`；
   - 主循环搜索加入 Fail-Fast 早停（如到篮超差且不满足回滚前提时提前终止），并评估在 `plan_a` 中引入类似 `--dock-first` 的早期局部补步策略，将均值主尝试次数从 6.52 次压到 ~2–3 次。

### P2（中长期｜面向 `T1`–`T5` + `HUMANO` 数千条规模数据工厂｜再提速 **5×–10×**）

1. **`MuJoCo-Warp` GPU 批量候选预筛引擎**：
   - 复用仓内已依赖的 `mjlab` / `mujoco_warp`（[src/partymimic/env.py](src/partymimic/env.py)），在单卡 RTX 4090 上并行起 128–512 个环境，一次性并行 rollout 多布局 × 多组 `(stations_xy, dock_gait, dock_gain)` 候选，把通过任务谓词的极少数候选送入 CPU MuJoCo 完成最终 1 次精确双门验收（规避 `noslip` 缺失与 FP32 parity 差异）；
   - 同步做一组专项消融：测试 `L9Scene` 切至 `pyramidal + noslip=0`（与 `PartyMimic` 原生训练一致）时 Dex3 抓取苹果/篮子的通过率；若无明显掉点，可整体统一为纯 GPU `MuJoCo-Warp` 闭环引擎。
2. **同步导出流水线加速**（[src/partymimic/evokeypoint/l9/vla_export.py](src/partymimic/evokeypoint/l9/vla_export.py)）：
   - 向量化 `export_l9_dataset` L596–602 的 `encode_chunk_numpy` 滑动起点循环；
   - MP4 编码增加 `h264_nvenc`（GPU 硬件编码）可选项，压缩大规模 `640×360 @ 50Hz` 导出耗时。

---

## 五、回归验收门槛（每步优化后必跑）

任何加速改造合入前，必须以固定 31 布局面板（[manifests/humano_l9_module1_validation.json](manifests/humano_l9_module1_validation.json) + [manifests/humano_l9_extended_validation.json](manifests/humano_l9_extended_validation.json)）复验：
1. **P0（纯工程与冗余消除）**：整轨 1D 滑窗、Oracle 50/15、Oracle 50/20、FK 证书、确定性均为 **31/31**，200 Hz 双脚互碰力与触桌力不退化；其中“去废尾 IK + Rollout A 早停 + 单 `mj_kinematics`”在相同求解器下应对 `cmd_ref_kp_pose_w` 保持位级或 $\le 10^{-12}$ 数值等价。
2. **P1（换 QP 求解器 / GPU 策略推理）**：31 布局双时域通过率维持 **31/31**，且 `reference_certificate`、`interfoot_peak_200hz_N <= 1.0 N` 与 `deterministic == True` 全通过；同时对比优化前后的单布局均值、P90、最大墙钟与批次吞吐并归档。

---

## 六、`speed-up` 分支实装与核查（2026-12-11）

本轮以 `agy-dev` 的 `37fda02` 为基线。该版已包含新篮放位和苹果抓取高度，第一节的 `d6da4de` 墙钟只作历史背景。所有优化共用原有 `sparse5.onnx`、MuJoCo 3.11.0、31 布局、6 并发、8 cm 默认篮前门限及双时域回放。

| 优化 | 实装方式 | 保持动作与验收口径的关键 |
| :--- | :--- | :--- |
| P0.1 `0edb354` | 各相位只求下一重解点之前跟踪会看到的 IK。复用完全相同的首段，最后一次重解后直接进入整轨验收。 | 截止时保留未来 10 拍和原关节混合长度。IK 仍读取完整支撑时序来确定摆动落点。整轨评估使用独立重放数据。 |
| P0.2 `3d36445` | 补步候选从共享的场景和控制器快照续跑。预览执行到所需观测帧。 | 快照位于首次可能改变控制器前瞻之前。运行前核对前缀可见的全部参考和手部指令。拼回原前缀的动作、观测和 200 Hz 足间力。到站重解操作时仍可读取预抓时刻的苹果位置。 |
| P0.3 `b5afcd2` | IK 每帧只更新运动学与 CoM。支撑足姿态一致时复用凸包，六点姿态误差合成一次 SciPy 批调用。 | 保留 MuJoCo 碰撞距离、CoM 与关节雅可比，沿用 OSQP 与原旋转数值路径。仿真物理步进独立执行。 |
| P0.4 `0bcf5ad` | 每个常驻进程复用 MuJoCo 模型和 ONNX session。每一波优先提交预计较难的布局。批量默认关闭逐帧足底文件。 | MuJoCo 模型缓存按资产、台面尺寸和 ONNX 区分。移动桌／篮／苹果时重建位姿常量并重置仿真。恢复完成的归档时按原清单顺序选用。200 Hz 足间门和 Oracle 仍运行。 |

单独的定向核查中，从快照续跑与从初态重放的动作、观测和 200 Hz 足间力逐项位级一致。真实参考的 320 帧 IK 留有摆动、支撑及两种操作姿态配置，位姿和关节见证位级一致。普通配置的总求解用时从约 0.58 s 降至 0.20 s。相同姿态裸 `mj_forward` 约 235 μs，`mj_kinematics + mj_comPos` 约 3 μs。两者的倍数对应的分别是完整 IK 样本和底层更新调用。复用场景还在 31 个布局上逐项核对了编译模型的位姿、逆质量常量和单步积分，平均重编译约 228 ms，布局更新约 0.53 ms。

当前 ONNX 中 12 个主要 FP32 稠密权重矩阵共约 1,081 万参数、43.23 MB（十进制），其中含本模型启用的 `kp2q`。模型为单线程 CPU 推理。矩阵的工作集超过本机 33 MiB L3，实测调用时间用于判断推理占比，内存带宽占比仍需硬件计数器验证。物理步进中的额外 `mj_forward` 也确实存在，它向观测提供最后一个子步积分后的状态。等价替换应重新验证子步接触时序。

### 瓶颈归因

- 最新基线在 31 个布局上执行了 201 次主搜索、235 次补步候选完整审计。历史版的 202 和 178 次不能代替这轮实测。难例 `ep2_moderate_02` 的插桩耗时 347.22 s，其中 ONNX 控制调用 184.54 s（53.1%），物理步进和子步足间力统计 86.74 s（25.0%），IK 57.50 s（16.6%），环境观测和接触读数 13.31 s（3.8%）。全身 IK 处理 30,554 帧，控制与物理各执行 46,201 拍。逐帧足底详细测量和写盘在此例共约 0.36 s。[基线插桩](results/humano_l9/p0_speedup_20261211/profile_baseline/profile.json)
- 同一难例中，P0.1 将 IK 从 30,554 帧减至 17,436 帧，控制拍数从 46,201 减至 43,954。P0.2 将控制拍数再降至 32,045。P0.3 保持计算次数，IK 用时从 32.11 s 降至 11.58 s。叠加后三项的插桩样本总用时为 219.47 s，ONNX 与物理分别还有 132.04 s 和 61.61 s。插桩期间主机负载有变化，单项整体墙钟按全量批次比较。[P0.1 插桩](results/humano_l9/p0_speedup_20261211/profile_p0_1/profile.json) · [P0.2 插桩](results/humano_l9/p0_speedup_20261211/profile_p0_2/profile.json) · [P0.3 插桩](results/humano_l9/p0_speedup_20261211/profile_p0_3/profile.json)
- CPU 推理的并发代价也可以在独立的固定输入测试中复现。单进程平均约 2.7–3.0 ms/次，六个会话同时推理的各进程平均约 5.7–6.8 ms/次。该测试与桌面进程共用主机，数据说明并发争用，内存带宽和处理器调度的贡献留待进一步测量。[ONNX 微基准](results/humano_l9/p0_speedup_20261211/onnx_probe.log)
- worker 调度分数使用起点和桌面平移模长加起点转角弧度，种子布局由同一场景采样器预估。按逐例耗时离线模拟六并发排程，基线由约 1366 s 降至 1306 s，P0.3 版由 904.95 s 降至 893.75 s。排序只估计几何难度，实际批跑 P0.4 的耗时同时受进程复用、审计参数和主机负载影响。

### 31 布局分项基准

以 Intel Core i7-14700K 上每批 6 个环境的端到端墙钟为准，关闭视频。P0.1–P0.3 逐项叠加，沿用原清单顺序、独立子进程与足底审计。P0.4 改为正式的常驻批量入口及默认参数。最后一项的逐条耗时为 worker 任务执行时间，父进程和 worker 的公共启动开销计入批次墙钟。

| 配置 | 单条均值 / 中位数 (s) | P90 / 最大值 (s) | 六并发墙钟 (s) | 较上一步节省 | 整轨 / 50/15 / 50/20 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `37fda02` 基线 | 227.43 / 227.35 | 377.81 / 411.31 | 1365.99 | — | 31/31 · 31/31 · 31/31 |
| + P0.1 分段 IK 与停止预跑 | 193.56 / 191.94 | 321.31 / 364.65 | 1157.09 | 208.90 s（15.29%） | 31/31 · 31/31 · 31/31 |
| + P0.2 补步快照续跑 | 165.90 / 176.52 | 249.78 / 274.28 | 969.50 | 187.59 s（16.21%） | 31/31 · 31/31 · 31/31 |
| + P0.3 运动学与 CoM 更新 | 155.50 / 165.38 | 234.25 / 255.29 | 904.95 | 64.55 s（6.66%） | 31/31 · 31/31 · 31/31 |
| + P0.4 常驻批量、调度及精简落盘（复测） | 153.70 / 156.47 | 240.94 / 305.06 | 855.58 | 49.37 s（5.46%） | 31/31 · 31/31 · 31/31 |

P0.4 首轮与诊断插桩共用 CPU，墙钟为 932.81 s，单条均值 168.66 s。本表采用无并行插桩的复测。第四项在这一轮缩短了批次墙钟，若干长例仍用时较长，P90 和最大值均高于 P0.3。基线末段也与一次单例诊断共用主机，整批收益取此固定面板实测值。阶段表是逐项叠加的净收益，不同主机或任务的边际收益需要复测。[配对耗时及验收摘要](results/humano_l9/p0_speedup_20261211/stage_comparison.json) · [逐布局对照](results/humano_l9/p0_speedup_20261211/stage_comparison.csv) · [P0.4 首轮](results/humano_l9/p0_speedup_20261211/p0_4/collection_summary.json)

### 组合验收

基线和每个版本的整轨、50/15、50/20、FK 和确定性均为 **31/31**，全部布局实际用 8 cm 篮前门限。四项叠加后，批次墙钟从 **1365.99 s 降至 855.58 s**，节省 37.37%，吞吐从 81.7 增至 130.4 条/小时。六轮共 186 条 NPZ，按布局比较的 SHA-256 全部一致，逐例物理和任务报告也一致（耗时字段除外）。200 Hz 双足互碰峰值为 0 N。50 Hz 机器人触桌基线峰值约 4.823 N，发生在 `ep2_apple_far`，优化版三种回放的对应峰值逐项一致。P0.1–P0.3 的解压足底审计 CSV 与基线逐条一致。[基线报告](results/humano_l9/p0_speedup_20261211/baseline/summary.json) · [四项组合复测报告](results/humano_l9/p0_speedup_20261211/p0_4_repeat/collection_summary.json)

### 复现与批量采集

用[既有 31 布局命令](docs/vla_handoff_1d_sliding_window.md#31-布局复现)合并两个固定清单。用该节的验证器复现基线和 P0.1–P0.3。P0.4 使用同一清单，通过实际批量入口验证常驻 worker：

```bash
PANEL=results/humano_l9/plan_a_recheck/manifest.json
.venv/bin/python -u tools/data/collect_l9_vla_batch.py \
  --manifest "$PANEL" --target 31 --workers 6 --timeout 2400 \
  --out results/humano_l9/plan_a_speedup_panel
```

常规采集可按任务规模选用现有批量清单和 `--target`。需要诊断时加 `--foot-audit` 写逐帧足底 CSV。输出目录可用于续跑，完成的任务按现有报告复核。每个任务的归档在整条采集及条件回退完成后才发布。worker 的超时异常在控制流回到 Python 时处理。

---

## 七、方案 A 实装与 GPU 对照（2026-12-11）

从 `ckpt_200000.pt` 恢复策略、归一化和 `kp2q`，复用 ONNX 导出器的 Sparse5 输入语义。批量实现与单条导出共用 PyTorch 几何计算。现用 ONNX 中 33 个有同名的策略初始化张量均与检查点逐字节一致，单条重导出通过现有 ONNX 输入形状和动作对拍。MuJoCo、IK、8 cm 默认篮前门限和参考编码沿用 CPU 采集配置。[原始策略和批量几何](src/partymimic/sparse5_deploy.py) · [导出接口复核](results/humano_l9/sparse5_gpu_20261211/export_check.log)

- **GPU 搜索**使用单进程、固定 worker 槽位和 CUDA Graph。每次推理的批量形状及请求所在行固定，避免异步到达改变同一 worker 的计算路径。编译只融合运动学与姿态特征，策略用 FP32 IEEE 运算，保持 `kp2q` 分支。[GPU 服务](src/partymimic/evokeypoint/sparse5_gpu.py)
- **物理入库**先验证 GPU 侧整轨、确定性、FK 和两个 Oracle 时域，再从同一起点用现有 CPU ONNX 独立重放同一个冻结参考。CPU 跑两次整轨对拍确定性，并分别跑 50/15 和 50/20。需要桌面净空的候选在 CPU 侧也应用对应触桌门限。双后端都过门才输出训练 NPZ，实测骨盆来自 CPU ONNX 重放，供现有视觉导出与动作锚定使用。[采集终验](src/partymimic/evokeypoint/l9/collector.py)

```bash
PANEL=results/humano_l9/plan_a_recheck/manifest.json
CKPT=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
.venv/bin/python -u tools/data/collect_l9_vla_batch.py \
  --manifest "$PANEL" --target 31 --workers 6 --timeout 2400 \
  --sparse5-pt "$CKPT" --out results/humano_l9/plan_a_gpu_panel
```

CPU 基线用同一批量入口与清单，设置独立输出目录并省略 `--sparse5-pt`。实验用 `--save-rejected-reference` 可保留诊断用的一维参考。当前实现每帧仍计算完整策略，包括参考编码和 `kp2q`，优化收益包含共享服务、CUDA Graph 和编译几何的组合。

### 同观测动作对拍

用 4070 SUPER 对 3,769 个来自 CPU ONNX 真实物理回放的观测输入逐帧对拍。GPU/ONNX 的动作平均绝对误差为 `1.02e-6`，P99 为 `6.20e-6`，最大 `1.62e-5`。按各关节的控制比例换算，最大目标关节角差约为 0.00018°。固定 6 槽时，CUDA Graph 的推理与拷贝从未融合几何的约 1.56 ms 降至融合后的约 0.34 ms。先导试验中，`ep2_nom_raw` 的 GPU 搜索产物经 CPU 入库复验后，用原有导出器写了 886 帧 Parquet，实测骨盆同步误差为零。[同输入动作对拍](results/humano_l9/sparse5_gpu_20261211/recorded_action_parity.json) · [未融合计时](results/humano_l9/sparse5_gpu_20261211/graph_smoke.log) · [融合计时](results/humano_l9/sparse5_gpu_20261211/compile_smoke.log) · [导出复核](results/humano_l9/sparse5_gpu_20261211/export_episode.log)

### 31 布局、6 并发的对照

| 采集方式 | 批次墙钟 | 入库 | 搜索后端整轨 / 50/15 / 50/20 | CPU 目标整轨 / 50/15 / 50/20 |
| :--- | ---: | ---: | :--- | :--- |
| CPU ONNX 搜索与复验 | 888.25 s | 31/31 | 31/31 · 31/31 · 31/31 | 31/31 · 31/31 · 31/31 |
| GPU 搜索，增加 CPU ONNX 复验 | 539.35 s | 29/31 | 31/31 · 31/31 · 31/31 | 29/31 · 31/31 · 31/31 |
| GPU 搜索 + CPU 复验 + CPU 回退 | 664.14 s | 31/31 | 31/31 · 31/31 · 31/31 | 31/31 · 31/31 · 31/31 |

GPU 搜索加 CPU 复验将墙钟缩短 39.28%，单条均值由 159.98 s 降至 95.08 s，其中 CPU 复验平均用 23.55 s。CUDA 服务共响应 646,288 次，平均每批约 1.30 个有效请求，图与拷贝的累计执行时间为 174.24 s。六槽是固定容量，实际异步请求多为小批。本轮 GPU 服务单进程显存约 362 MiB。两组 FK 和搜索确定性均为 31/31，CPU 目标两次整轨也全部确定。双足互碰峰值均为 0 N，目标整轨的最大触桌力均约 4.823 N。[CPU 基线](results/humano_l9/sparse5_gpu_20261211/cpu/collection_summary.json) · [GPU 放行报告](results/humano_l9/sparse5_gpu_20261211/gpu/collection_summary.json)

两例未入库均为 CPU 整轨的篮内谓词失败，同一参考在 CPU 的两个 Oracle 时域均通过。入库保留原末帧接触要求。

- `ep1_stress_01` 第 1,251 帧开始出现超过 1 mm 的苹果位置差，发生在放手之前。CPU 整轨曾达到连续 25 拍，末帧苹果位置仍在篮内几何范围，果篮接触力降为 0 N，GPU 对应帧约 0.677 N。同参考最大骨盆水平差约 1.41 mm。[冻结参考复验](results/humano_l9/sparse5_gpu_20261211/ep1_stress_01_frozen_replay.json)
- `ep1_full_s401` 第 913 帧下发释放，第 919 帧苹果位置差超过 1 mm。两后端都在第 923 帧首次检测到果篮接触，随后弹跳路径分开。CPU 的苹果最终落至篮外，GPU 第 942 帧起保持篮内判定。同参考最大骨盆水平差仅 0.054 mm。[冻结参考复验](results/humano_l9/sparse5_gpu_20261211/ep1_full_s401_frozen_replay.json)

这轮六环境试验在 GPU 批次结束后执行 `--gpu-cpu-fallback`，用原 CPU 采集器从初态补采拒收布局。2/2 回退成功，两条 NPZ 的 SHA-256 均与 CPU 基线对应布局一致。CPU 回退阶段用 113.34 s，含重新初始化和续跑检查的整次补采用 124.79 s。将两次运行相加为 664.14 s，比 CPU 基线节省 25.23%，即相同入库数量下吞吐快 1.34 倍。当前参数的同池调度见第八节。[历史 CPU 回退汇总](results/humano_l9/sparse5_gpu_20261211/gpu/collection_summary_fallback.json)

合并后的 31 条里，29 条来自 GPU 搜索，2 条来自 CPU 回退。以同一组布局的实测 CPU 轨迹比较，持篮 49 拍指令／实测骨盆 XY 位移向量误差的逐布局中位数在两种方案中都约为 3.12 cm。桌前操作时的世界系骨盆 XY 间距中位数为 CPU 基线 24.02 cm、组合 22.64 cm。三种 CPU 回放下，逐布局的触桌峰值变化均小于 0.00024 N。组合数据满足已有动作与物理验收，GPU 生成的 29 条参考文件与 CPU 基线存在数值差异。[逐布局对照](results/humano_l9/sparse5_gpu_20261211/per_layout.csv)

## 八、十二环境同池回退与稳定投递（2026-12-11）

`--gpu-cpu-fallback` 现在把拒收布局排到待执行队列前面。GPU 搜索和 CPU 重采共用一组常驻进程，`--workers` 是两类任务合计的环境数上限，默认 12。CPU 重采从原位姿重新搜索，复用该进程的 MuJoCo 模型和 CPU ONNX 会话。GPU 拒收报告保留在 `plan_a`，CPU 重采写入 `cpu_fallback/plan_a`，合并后的入库记录在 `collection_summary_fallback.json`。

本节的 `--settled-delivery` 对照在 `a8211cc` 使用了 120 拍入库尾段。规划和候选筛选仍使用原来的时序和谓词。在选定的一维参考之后重复 120 拍末端指令及其 FK 见证，提供 2.40 s 稳定观察，并对整条长参考执行确定性、FK、整轨和两种分块验收。终点窗为脱手指令后最近 0.30 s 的 16 次观测，篮子须一直在桌上，苹果中心须一直在篮坐标系几何范围内，手对苹果的力须 ≤ 0.05 N。相邻两组各 8 帧的篮内平均位置用于计算相对速度，门限为 0.03 m/s，窗内任意两点的相对位移最多 2 cm。短暂失接最多连续两拍。各时域同时报告同一条回放的旧接触规则结果。当前训练参考保留的拍数见第九节。

先导试验发现，在候选搜索里使用稳定门限会改变部分到站和抓取解。只有 0.80 s 的定长观察也仍有多条轨迹在篮内滚动。对旧调度的 31 条合格参考逐时域复放，追加 1.80 s 后还有两个时域超过稳定门限。`ep2_bsk_yawL` 的 CPU 50/20 在 0.30 s 窗内移动了 5.4 cm，追加 2.40 s 后已停稳。`ep1_full_s401` 旧 GPU 参考的 CPU 50/15 在加长观察后依然落在篮外。这两类结果分别由速度与几何连续性识别。 [冻结参考观测](results/humano_l9/speed_up_eager_settled_20261211/motion_traces_extended)

### 同一面板的采集墙钟

Intel Core i7-14700K、RTX 4070 SUPER，合并同一组 31 个固定布局。每轮 12 个环境，关闭视频与视觉导出。下表的回放通过数以最终 CPU ONNX 目标为准。

| 配置 | 批次墙钟 | GPU 产物直接入库 | CPU 回退通过 | 最终 CPU 整轨 / 50/15 / 50/20 |
| --- | ---: | ---: | ---: | --- |
| 未优化 CPU `37fda02` | 1134.44 s | — | — | 31 / 31 / 31 |
| 四项 P0，CPU ONNX | 742.98 s | — | — | 31 / 31 / 31 |
| GPU + 批末 CPU 回退，旧投递验收 | 508.70 s | 30/31 | 1/1 | 31 / 31 / 31 |
| GPU + 同池 CPU 回退，旧投递验收 | 422.82 s | 30/31 | 1/1 | 31 / 31 / 31 |
| GPU + 同池 CPU 回退，稳定投递验收 | **481.67 s** | **30/31** | **1/1** | **31 / 31 / 31** |

只改调度使相同验收的墙钟减少 85.88 s（16.9%），31 条训练 NPZ 的 SHA-256 与批末回退逐例一致。`ep1_full_s401` 在 114.35 s 被 CPU 50/15 拒收并由同一个 worker 接手回退，303.45 s 通过。回退本身在并发下耗时 189.10 s，完全重叠在 GPU 批次内，最后一条 GPU 任务在 419.53 s 结束。日志记录的最大在途任务为 12，结果来自 12 个不同的 worker PID。两轮最终归档均使用 8 cm 篮前门限，200 Hz 双脚互碰为 0 N。 [原十二环境对照](results/humano_l9/gpu12_contact_audit_20261211/timing_and_regression_summary.json) · [同池回退对照](results/humano_l9/speed_up_eager_settled_20261211/eager_strict/collection_summary_fallback.json)

稳定验收比同池旧验收多用 58.85 s（13.9%），比批末回退的旧实现少用 27.03 s（5.3%）。稳定验收在 GPU 搜索的三个时域均为 31/31，GPU 参考的第一轮 CPU 复验为 31/30/31。唯一回退由同一 worker 在 125.92 s 接手，333.57 s 通过，最后的其他 GPU 布局在 478.38 s 完成。最终 31 条的 FK、确定性均通过，全部使用 8 cm 篮前半径，无双脚互碰。三种 CPU 回放合计触桌峰值约 4.823 N，与旧对照一致。在同一条加长后的回放上，旧投递谓词也达到 31/31、31/31 和 31/31。 [三组结果](results/humano_l9/speed_up_eager_settled_20261211/panel_comparison.json) · [逐布局](results/humano_l9/speed_up_eager_settled_20261211/per_layout_comparison.csv)

31 条参考的旧控制帧、FK 见证和整轨 CPU 实测骨盆前缀逐条一致，只有末端多出 120 拍恒定指令。样本中位长度由 1069 帧增至 1189 帧。 [参考前缀对拍](results/humano_l9/speed_up_eager_settled_20261211/reference_prefix_validation.json)

### 重点布局

- `ep1_stress_01` 在新批次原地延长原参考，GPU 参考经 CPU 的整轨、50/15、50/20 都直接通过。三个 CPU 时域各有 16/16 帧保持脱手和篮内几何，最大的平滑相对速度约 0.048 cm/s。
- `ep1_full_s401` 的 GPU 参考在 CPU 50/15 仍有 0/16 帧在篮且脱手。苹果已在篮外停稳，速度低也不能过门。切到 CPU 从初态重采后，三个时域各有 16/16 帧通过连续在篮和脱手检查。 [重点布局明细](results/humano_l9/speed_up_eager_settled_20261211/per_layout_comparison.json)

对历史冻结参考另做同起点的 CPU 复验。六槽 `ep1_stress_01` 在旧末帧接触为 0，追加保持后三个时域都满足稳定验收。六槽 `ep1_full_s401` 的整轨和十二槽同布局的 50/15 均真正落在篮外，追加保持后仍拒收。L-9 的 56 项测试和 Sparse5 批量对拍测试均通过。 [历史冻结参考复验](results/humano_l9/speed_up_eager_settled_20261211/frozen_delivery_comparison.json)

### 复现

以下命令按 [L-9 交接文档](docs/vla_handoff_1d_sliding_window.md#31-布局复现) 的顺序合并固定清单。显式传入 0.08 m 固定篮前半径，整批使用同一个门限。

```bash
PANEL=results/humano_l9/plan_a_settled_panel.json
.venv/bin/python - "$PANEL" <<'PYTHON'
import json
import sys
from pathlib import Path

paths = [Path(f"manifests/humano_l9_{kind}_validation.json") for kind in ("module1", "extended")]
cases = [case for path in paths for case in json.loads(path.read_text())]
assert len(cases) == len({case["case"] for case in cases}) == 31
output = Path(sys.argv[1])
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(cases, indent=2) + "\n")
PYTHON
CKPT=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
.venv/bin/python -u tools/data/collect_l9_vla_batch.py \
  --manifest "$PANEL" --target 31 --workers 12 --timeout 2400 \
  --sparse5-pt "$CKPT" --gpu-cpu-fallback --basket-arrival-tol-m 0.08 \
  --settled-delivery --save-rejected-reference \
  --out results/humano_l9/plan_a_settled_delivery
```

第十四节起，`--settled-delivery` 在 50 帧归档尾段结束时检查持续入篮。复现第九至十三节的 50 + 70 帧静稳验收时再加 `--long-delivery-audit`。复现无保持尾段的旧投递门限时，省略 `--settled-delivery` 并使用独立输出目录。

## 九、训练尾段与 Dex3 预抓对心（2026-12-11）

本节历史批次的 `--settled-delivery` 只另外写入 50 帧恒定指令。剩余 70 帧用于稳定投递的物理验收，整轨保持原指令，两个 Oracle 时域先解码实际入库的 50 帧尾段，播完后继续保持各自最后一个控制包。末尾 70 帧不写入 NPZ 或视觉训练数据，物理验收仍覆盖总长 120 帧的保持区间。从上版 31 条归档裁出训练尾段重复试验，直接在 50 帧处结束时，整轨、50/15、50/20 分别有 26、23、28 条达到稳定门限。只续跑最后一个包 70 帧后，三种回放均为 31/31。[冻结参考尾段复验](results/humano_l9/short_tail_center_grasp_20261211/baseline_probe/summary.json)

`9787b76` 的一维 `--center-apple-grasp` 在 Plan A 的原候选选定之后测试对心。估计 Dex3 拇指和对侧指尖之间的抓取包络中心，利用闭手前的实测苹果和手腕位姿计算横向偏差。只重解主动臂，腕部姿态继续作为 IK 目标。第一档横移上限为 22 mm，未过门可试半幅。校正后横向偏差须至少减小 2 mm，闭手前苹果相对原回放的位移须在 8 mm 内，并通过整轨、碰撞和两个分块验收。GPU 搜索还需由 CPU ONNX 复验。未通过的校正保留原候选。对照使用第八节的命令并增加 `--center-apple-grasp`。

同一面板以 12 个环境运行新方案，整轨、50/15、50/20 均为 31/31，批次墙钟 494.22 s。23 条采用校正（19 条第一档，4 条半幅），6 条原偏差在 1 cm 内，2 条校正未过物理验收。以 CPU 回放闭手前六拍计算横向偏差，31 条的绝对值中位数由 2.28 cm 降到 0.91 cm，超过 2 cm 的由 19 条降到 9 条。闭手后第 5 至第 30 拍里，拇指和至少一个对侧手指同拍接触的比例由 56.7% 提升到 60.9%，三指同拍接触由 15.0% 提升到 35.6%。每个手指以苹果接触法向力超过 0.10 N 计入，这些比例衡量多指参与。 [逐布局指标](results/humano_l9/short_tail_center_grasp_20261211/paired_grasp_metrics.csv)

同一代码快照关闭抓取对心后，31 布局用时 479.86 s。两批都使用 12 个并发环境、8 cm 篮前门限、50 帧入库尾段及 70 帧验收尾段，都只在 `ep1_full_s401` 触发 CPU 回退，三种回放均为 31/31。启用对心的批次多用 14.36 s（3.0%），吞吐由 232.6 条/小时降至 225.8 条/小时。此处比较单次配对批次，计时未包含 RGB 导出。 [关闭对心的批次](results/humano_l9/humano_style_grasp_comparison_20261211/no_grasp_center_panel/collection_summary_fallback.json) · [启用对心的批次](results/humano_l9/short_tail_center_grasp_20261211/center_panel/collection_summary_fallback.json)

从 31 条训练参考合计去掉 2,170 帧。按均匀块首和 50 帧滚动动作块计算，新增恒定尾段占全部有效动作行的比例由 9.88% 降为 4.37%。逐条验证保存长度比物理 FK 验收长度少 70 帧。实际 Parquet 导出在 `ep2_nom_t15` 写出 1,023 帧，与参考长度一致，剩余两帧的起点只保留两个有效动作。 [汇总](results/humano_l9/short_tail_center_grasp_20261211/comparison.json) · [导出复核](results/humano_l9/short_tail_center_grasp_20261211/export_verification.json)

对采用校正的 23 条逐一冻结指令，并把苹果沿原抓取跨度的水平方向偏置 ±8 mm。以持续 5 拍提起至少 4 cm 且抓取手仍有接触作为抓起通过条件，原参考通过 37/46，校正参考通过 43/46。配对中 6 个偏置由失败变为通过。31 条的非主动臂关节和手指指令逐条一致，其余五个参考关键点的最大数值差为 `3.4e-16`。 [偏置复验](results/humano_l9/short_tail_center_grasp_20261211/perturb_grasp.json) · [参考对拍](results/humano_l9/short_tail_center_grasp_20261211/reference_preservation.json)

## 十、自适应二维腕部对心（2026-12-11，历史基线）

`--center-apple-grasp` 先保留 22 mm 限幅的一维横移。闭手前六拍以半闭合时三个 Dex3 指尖估算掌内抓取中心。食指与中指连线投影到桌面得到横向，桌面内的正交方向定义手深。全幅横移未通过或三指参与不足时，从该候选回放测量新的手深误差。误差达到 8 mm 才尝试补偿，给定 (0.8 e_{mathrm{depth}}) 并限幅至 ±16 mm。移动量转回当前参考的偏航坐标系，用与横向相同的五次斜坡叠入主动腕。

全幅横移已经通过时，二维候选需要在闭手后的第 5 至 30 拍中增加至少三拍三指同时接触，并且对捏接触至多减少一拍。横向偏差已在 1 cm 内时，也允许在手深残差较大且接触不足的情况下单独修正手深。1D、2D、半幅与原抓法的选择均受整轨、接触和 VLA 两个分块的原有验收约束。原始回放候选从相同的可见前缀快照续跑，截取时考虑最早受影响的 Sparse5 前瞻包。批量复现沿用第八节的命令并增加 `--center-apple-grasp`，该批次使用独立输出目录，方法为 `adaptive_2d_contact`。当前同一开关采用第十三节的候选选择。

固定 31 布局、12 个环境、8 cm 篮前门限和 50+70 拍尾段，重跑一维基线和自适应二维方案。整轨、50/15、50/20 在两批均通过 31/31。无 RGB 导出的批次墙钟由 502.81 s 降至 472.12 s（−6.1%）。一维基线的 `ep1_full_s401` 在 GPU 搜索后 CPU 50/15 终验未通过，由同池 CPU 采集补回。二维方案仅修正该例手深后通过 CPU 终验，31 条均由 GPU 搜索生成。 [一维基线报告](results/humano_l9/adaptive_grasp_2d_20261211/baseline_panel/collection_summary_fallback.json) · [二维批次报告](results/humano_l9/adaptive_grasp_2d_20261211/adaptive_panel/collection_summary_fallback.json)

| 对拍指标 | 一维基线 | 自适应二维 |
| --- | ---: | ---: |
| 横向偏心中位数 | 0.91 cm | 0.87 cm |
| 手深偏差中位数 | 1.31 cm | 0.97 cm |
| 横向偏心超过 2 cm | 9/31 | 7/31 |
| 三指同拍接触 | 35.6% | 44.0% |
| 拇指与至少一根对侧手指同拍接触 | 60.9% | 62.3% |
| 闭手观测窗口内从未三指同拍接触 | 8/31 | 3/31 |
| 单条 worker 用时均值 | 151.64 s | 144.93 s |

独立 CPU 重放的骨盆与两批归档逐帧位级一致。五例采用手深补偿，闭手窗口的三指同拍接触均增加，其余 26 例与一维基线一致。两批的手指指令逐条一致。除改由 GPU 搜索生成的 `ep1_full_s401`，其余 30 条的非主动臂关节见证一致。 [逐例 CPU 复算](results/humano_l9/adaptive_grasp_2d_20261211/paired_grasp_metrics.csv) · [汇总](results/humano_l9/adaptive_grasp_2d_20261211/paired_summary.json)

固定名义抓取中心的掌面倾角消融在六个布局尝试了额外向下 6° 和 12°。`ep1_stress_03` 的掌面更向下后，三指同拍次数仍为零。`ep2_moderate_02` 从 11 拍降至 9 或 8 拍。`ep2_bsk_yawR` 的 12° 候选增加到 8 拍，并通过整轨、50/15、50/20 与 FK 核验。姿态候选仍属于独立试验，正式批次使用上述手深选择流程。 [掌面倾角消融](results/humano_l9/adaptive_grasp_2d_20261211/orientation_probe.json) · [姿态候选复验](results/humano_l9/adaptive_grasp_2d_20261211/orientation_candidate_certification.json)

原生第一视角视频使用与训练相同的 640 × 360 `ego` 相机和 50 Hz 采样。 [三例前后对比](results/humano_l9/adaptive_grasp_2d_20261211/native_ego_three_cases.mp4)

## 十一、Plan A 苹果分阶段回滚

`--apple-stage-rollback` 在离线采集候选的苹果段启用。借鉴 RoboHome 在动作前保存仿真状态、按失败阶段重做并从初态开环复验的流程。这里恢复 MuJoCo 的积分状态和 Sparse5 的历史观测、姿态历史与上一拍输出。快照前已经发出的跟踪包带十帧前瞻，这些包内的关键点和快照前的手指指令均须逐帧一致。 [RoboHome 附录 B](https://arxiv.org/html/2611.37700#A2)

| 50 Hz 回放证据 | 回滚及修改 |
| --- | --- |
| 未连续五帧建立稳定抬升和持物 | 回到闭手前快照。按腕部跟踪残差或 Dex3 抓取包络偏差平滑修改主动腕，重解主动臂 IK。 |
| 已抓稳后连续失接，且苹果相对腕部滑移或向下掉落 | 回到首次确认抓稳后的可用快照。拉长余下搬运时间，维持该持物帧的闭合量并重新计算 FK。 |
| 开手前有连续持物证据，随后投递谓词失败 | 回到释放前快照。按实测苹果与篮内落点的位置误差修腕，第二档可在开手前加 12 帧持物停留。 |

每个布局最多试四个分阶段候选，同一来源的每个阶段最多两档。候选仍需通过任务、FK、足间接触、整轨及 50/15 和 50/20 回放。GPU 搜索生成的轨迹另外接受 CPU ONNX 终验。最后保存单条 50 Hz 参考及对应的手指指令，保留原 8 cm 篮前门限、50 帧归档尾段及 70 帧只验收尾段。回滚尝试写在 `report.json`，VLA 训练序列只包含入库候选的连续参考。

常规采集沿用第八节的 31 布局命令，在新输出目录加上 `--center-apple-grasp`。分阶段回滚默认关闭，常规采集走原有搜索。只有复现本节的回滚对照时才传 `--apple-stage-rollback`。若要保留被修复的原候选供对拍，同时传入 `--save-rejected-reference`。

### 固定 31 布局对照

基线为 `18961e1` 的自适应二维抓取批次，两轮均关闭视频和 RGB 导出。表中的成功率为最终 CPU ONNX 对冻结参考的回放验收。 [批次对照](results/humano_l9/apple_stage_rollback_20261211/panel_comparison.json) · [逐布局 CSV](results/humano_l9/apple_stage_rollback_20261211/per_layout_comparison.csv)

| 指标 | 二维对心基线 | 启用分阶段回滚 |
| --- | ---: | ---: |
| 整轨、50/15、50/20 各自通过 | 31/31、31/31、31/31 | 31/31、31/31、31/31 |
| 主搜索重试，剔除每个布局的初始尝试 | 170 | 170 |
| 实测到站候选 | 232 | 230 |
| 二维对心候选 | 39 | 39 |
| 苹果分阶段续跑 | 0 | 14 |
| 同池 CPU 回退 | 0 | 0 |
| 批次墙钟 | 472.12 s | 437.26 s |
| 单布局 worker 用时，均值 / 中位数 | 144.93 / 147.16 s | 134.78 / 133.22 s |

31 条入库 NPZ 的 SHA-256 逐条一致。两批 CPU 回放的触桌峰值同为 2.893 N，200 Hz 双脚互碰峰值同为 0 N。新分支在 6 个布局中续跑 14 次（抓取 8 次、释放 6 次），名义后缀合计 2,454 个控制拍。`ep1_moderate_03` 和 `ep2_apple_near` 各有一次抓取回滚恢复到可投递阶段，后续释放仍未通过。31 条最终均由既有搜索收回。这两批墙钟相差 34.86 s（7.4%），单次配对包含并发调度波动，回滚本身没有在这组布局减少主搜索重试。

### 定向回放

四条历史拒收参考用当前稳定门限复验。`ep1_full_s401` 和 `ep1_moderate_03` 在原指令追加完整验收尾段后，末窗仍有 0/16 帧同时进篮且脱手。两条在释放前回滚一次后，整轨及两个 Oracle 分块均通过。`ep1_full_s402` 和 `ep2_full_s302` 的原指令在同一验收下已经通过，未触发修正。 [历史参考复验](results/humano_l9/apple_stage_rollback_20261211/targeted_natural.json)

在 `ep2_bsk_yawR` 和 `ep1_stress_03` 短暂撤销抓稳后的握持指令，模拟得到真实掉落。两例均从已建立持物的快照回滚一次，修正后通过整轨和两个 Oracle 分块。这两条受控掉落用于覆盖搬运分支，31 个标准布局的批次未触发搬运掉落回滚。 [受控掉落复验](results/humano_l9/apple_stage_rollback_20261211/targeted_carry_grip.json)

下列视频左列为原候选、右列为回滚后参考的 CPU 实测回放，上排为固定外部视角，下排为原生训练相机。 [释放 `ep1_full_s401`](results/humano_l9/apple_stage_rollback_20261211/natural_ep1_full_s401_rollback_before_after.mp4) · [释放 `ep1_moderate_03`](results/humano_l9/apple_stage_rollback_20261211/natural_ep1_moderate_03_rollback_before_after.mp4) · [掉落 `ep2_bsk_yawR`](results/humano_l9/apple_stage_rollback_20261211/carry_grip_ep2_bsk_yawR_rollback_before_after.mp4) · [掉落 `ep1_stress_03`](results/humano_l9/apple_stage_rollback_20261211/carry_grip_ep1_stress_03_rollback_before_after.mp4)

## 十二、Dex3 苹果抓取的掌面与下探消融

逐帧复算上节四条视频的闭手后第 5–30 帧。释放修复使用二维对心加入前的参考，`ep1_full_s401` 和 `ep1_moderate_03` 的三指同时接触分别是 0/26 和 11/26。掉落复验中，`ep2_bsk_yawR` 的二维候选未通过物理验收，保存的横向修正参考是 0/26，中指未接触苹果。`ep1_stress_03` 使用了二维校正，为 16/26。四条视频中回滚前后的闭手接触计数均一致。现有二维对心调整桌面内的抓取中心，仍使用示范腕部朝向和每手单个 Dex3 闭合量。 [视频接触复算](results/humano_l9/dex3_top_grasp_20261211/rollback_video_contacts.json)

冻结 31 条现行参考，在相同场景和 CPU ONNX 上重放。候选在闭手前开始，保持相同的行走前缀、足位、手指指令及投递尾段。绕 Dex3 抓取中心旋转腕部，并分别测试仅旋转、近垂直下探和斜向下探。表中的角度是闭手前六拍实测掌面朝向与竖直向下方向的夹角。整轨包含稳定投递与足间、触桌验收，三指计数为闭手后第 5–30 拍的同时接触比例。 [31 布局逐例](results/humano_l9/dex3_top_grasp_20261211/panel.json)

| 候选 | 掌面夹角中位数 | 整轨 | 三指同拍接触 |
| --- | ---: | ---: | ---: |
| 原采集参考 | 40.2° | 31/31 | 44.0% |
| 额外向下转腕 12° | 32.5° | 30/31 | 45.5% |
| 接近竖直，仅调整角度 | 13.5° | 9/31 | 12.0% |
| 接近竖直，从苹果上方下探 | 13.7° | 12/31 | 16.7% |
| 斜向下探并微调对心 | 31.1° | 28/31 | 53.6% |

近垂直下探的合手前抓取中心高出实测苹果中位约 40 mm。保持根和双脚，只允许小幅腰俯仰并根据一次试跑的实测偏差重解，在 8 例中均可提起并持物至释放前。整轨和接触验收通过 2/8，另外 6 例在合手附近均由右拇指末节触桌，峰值为 9.6–47.2 N。`ep2_full_s303` 在该方法中从 0/26 增至 13/26，整轨、50/15 和 50/20 都通过。 [腰俯仰和回放补偿](results/humano_l9/dex3_top_grasp_20261211/waist_pilot.json) · [桌面碰撞对](results/humano_l9/dex3_top_grasp_20261211/top_table_contacts.json)

斜向下探在 11 例满足三指增加至少 3 拍和对捏接触约束，且通过 FK、整轨、50/15 和 50/20。`ep2_bsk_yawR` 与 `ep2_full_s303` 的三指接触从 0/26 分别增至 15/26 和 14/26。保持指令冻结，在闭手前沿两个桌面轴分别移动苹果 ±8 mm 后，斜向候选和同组原参考均持物 44/44。偏置增至 ±15 mm 后，原参考为 42/44，斜向候选为 44/44。八例定向压力测试中，直接近垂直下探为 12/32，原参考为 31/32，腰俯仰和回放补偿为 32/32。该压力测试统计抓起并留在手中到开手前，整轨和触桌验收另计。 [±8 mm 斜向候选复验](results/humano_l9/dex3_top_grasp_20261211/perturb_qualified.json) · [±15 mm 复验](results/humano_l9/dex3_top_grasp_20261211/perturb_15mm.json) · [近垂直压力对照](results/humano_l9/dex3_top_grasp_20261211/perturb_pilot.json)

HuScale `08b3c35` 将物体相对的接近位姿、闭手和抬升拆成独立阶段。它的一条近抓取重解路径用实测物体与掌内虚拟抓取点的偏差修正参考，从已有参考分支重解，固定根和腿并限制腰关节。可沿用这一组织方式给苹果保留斜向和近垂直候选，以接触与持续持物排序，触桌和释放验收作为硬条件。本节为冻结参考的离线试验。第十三节说明哪些候选已接入采集器。 [HuScale 相位标定](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/docs/custom-skills.zh-CN.md) · [掌内点补偿与 IK](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/humanoidverse/deploy_gripper/urcirobot_components/task_manipulation_replanning.py#L1280-L1384)

[斜向下探对照](results/humano_l9/dex3_top_grasp_20261211/ep2_bsk_yawR_grasp_pose_comparison.mp4) · [近垂直下探与腰俯仰补偿](results/humano_l9/dex3_top_grasp_20261211/ep2_full_s303_grasp_pose_comparison.mp4)

## 十三、以苹果中心引导 Dex3 接近与闭手（2026-12-12）

### 原有流程和偏心来源

`stage2_apple` 在桌子坐标系中保存。放篮后，Plan A 按实测苹果与示范苹果的水平位置差移动抓取目标，随后过渡至实测篮内的释放目标。这样可以复用示范，仍会保留示范手相对苹果的偏置、IK 残差和 Sparse5 执行误差。半闭合时拇指末节与食指、中指末节之间的几何中心用来估计掌内抓取点。该点随手腕运动，和腕关节原点有固定距离。

`18961e1` 的二维对心是有条件的搜索。横向偏差超过 10 mm 先试全幅横移，按实测偏差的 80% 修正并限至 22 mm。全幅未通过或三指接触不足时，按全幅回放的手深残差决定是否再补另一轴，触发阈值 8 mm，限幅 16 mm。全幅和组合候选均未通过时可试半幅横移。若原横向偏差在 10 mm 内，只有手深误差大且三指不足才单独修手深。31 条旧参考中 18 条采用全幅横移、2 条采用半幅、3 条采用横移加手深、2 条只改手深、6 条保留初始抓法。

单轴偏差或接触数量不足以衡量对心。例如 `ep2_bsk_yawR` 原始横向偏差 46.6 mm，全幅校正后仍余 27.2 mm，手深修正未通过物理回放，闭手后 26 拍里有 16 拍对捏、0 拍三指同触。`ep2_tbl_R_yaw` 的横向仅偏 4.4 mm，手深却偏 40.5 mm，原参考的 15 拍三指接触使手深修正未触发。

### 冻结参考试验

对第十节 31 条已通过的参考逐一改变主动腕，CPU ONNX 回放，保持手指、放篮前缀与释放尾段一致。平面偏心取抓取点与实测苹果中心的桌面距离，先取单条轨迹中位数，再取跨布局中位数。预抓取用闭手指令前六拍，闭手中用指令后第 6–10 拍。下表只检验整轨及碰撞，不含分块筛选。 [冻结试验明细](results/humano_l9/centered_approach_20261212/explore.json)

| 每条均采用该候选 | 预抓取 / 闭手中偏心 (mm) | 三指同拍 | 整轨含碰撞 |
| --- | ---: | ---: | ---: |
| 原二维对心 | 15.52 / 20.48 | 44.0% | 31/31 |
| 保持朝向，再平移一次 | 5.29 / 6.96 | 54.7% | 18/31 |
| 保持朝向，增加上方接近点 | 4.42 / 6.97 | 54.0% | 20/31 |
| 斜向下探 | 6.60 / 10.11 | 53.6% | 28/31 |
| 减小转腕及竖直修正 | 5.15 / 9.27 | 55.1% | 27/31 |
| 斜向下探后再校正实测平面残差 | 1.68 / 5.51 | 55.1% | 27/31 |

上述每组都能持物到预定开手前。单纯平移有 8 例触桌超限，另有 5 例未通过最终投递。斜向下探的 `ep1_full_s401`、`ep1_moderate_02` 未通过苹果入篮和稳定停留，`ep2_full_s306` 还未通过篮子在桌上的检查。抓取姿态会改变苹果在手中的位置，沿用同一释放轨迹也可能改变最终落点。

### 采集器实现

运行第八节命令并追加 `--center-apple-grasp`，输出到新目录。方法标识为 `apple_relative_approach_v1`，恢复批次时校验版本。`--apple-stage-rollback` 仍默认关闭。相关代码见 [对心几何与质量条件](src/partymimic/evokeypoint/l9/apple_approach.py)、[主动臂 IK](src/partymimic/evokeypoint/l9/distill.py) 和 [Plan A 候选验收](src/partymimic/evokeypoint/l9/collector.py)。

1. 用首个通过整轨初筛的二维候选作为起点。没有合格二维候选时可用主搜索的原抓法。预抓取平面偏心小于 8 mm 且三指接触至少 11/26 拍时直接保留已有抓法。
2. 以实测苹果中心为原点，竖直轴沿重力反向，水平朝向沿用原抓法，忽略苹果自身滚动。用闭手前六拍的实测掌内点误差更新参考，水平改变量限 34 mm，竖直改变量限 −16 至 +26 mm。偏航差只用于将相对残差转回指令系。以掌内点为旋转中心，朝偏离竖直向下 28° 的腕姿转动，最多转 18°。闭手前约 18 拍到达抓取目标上方 40 mm 的参考点，随后下探、闭手、过渡回原抬升轨迹。
3. 斜向试跑后若平面残差仍有 2 mm，按实测残差的 90% 再试一条，每个水平轴限 24 mm，避免进一步下压。两条均未入选初筛时，试转腕量为 60%、竖直改变量为 40% 的较缓候选。每个布局的这轮优化最多测试三条候选。只重解主动臂，保持腿、骨盆、腰、另一只手和两手闭合量。所有改动写入单条一维参考，前缀快照避开 Sparse5 的十拍前瞻。
4. 额外候选要通过整轨、触桌、双足、FK、50/15、50/20，GPU 搜索还要通过 CPU ONNX 终验。检查闭手前苹果相对原回放位移不超过 8 mm，接近至开手前机器人触桌不超过 1 N。抓稳要求连续五拍抬升至少 4 cm 且手与苹果接触力至少 0.35 N，开手前六拍至少四拍仍符合，持物时苹果相对腕部的位移 P90 不超过 15 mm。
5. 对捏拍数最多减少一拍，闭手中的平面偏心至多增加 2 mm。倾向三指参与增加、闭手前和闭手中都靠近中心的候选。允许大幅改善对心时少量减少三指接触，具体边界见 `improves_approach`。候选未通过时继续原二维搜索，保留原抓法的退路。报告中 `approach_seed` 记录起点，`attempts` 记录各候选的物理回放、接触和取舍。

### 31 布局重采与独立回放

同一面板、12 个环境、8 cm 篮前门限、CUDA 搜索和 CPU ONNX 终验，保存 50 拍尾段并续验 70 拍。对照使用 `18961e1` 的归档批次，新版从头采集，均不计 RGB 和视频导出。两批各 31 条入库参考重新从初态进行 CPU 回放，实测骨盆逐帧与各自归档完全一致。 [批次报告](results/humano_l9/centered_approach_20261212/panel/collection_summary_fallback.json) · [汇总](results/humano_l9/centered_approach_20261212/panel/comparison.json) · [逐例指标](results/humano_l9/centered_approach_20261212/panel/paired_metrics.csv)

| 指标 | 原二维对心 | 苹果中心引导及候选筛选 |
| --- | ---: | ---: |
| 整轨 / 50/15 / 50/20 | 31/31、31/31、31/31 | 31/31、31/31、31/31 |
| 预抓取平面偏心中位数 / P90 | 15.52 / 30.94 mm | 2.74 / 12.68 mm |
| 闭手中平面偏心中位数 | 20.48 mm | 6.03 mm |
| 预抓横向 / 手深绝对偏差中位数 | 8.68 / 9.75 mm | 1.34 / 1.19 mm |
| 预抓平面偏心超过 20 mm | 13/31 | 0/31 |
| 三指同拍 / 全部 806 拍 | 355（44.0%） | 454（56.3%） |
| 只有拇指与一根对侧指接触 | 147（18.2%） | 52（6.5%） |
| 三指同拍少于 10 拍的布局 | 10/31 | 0/31 |
| 持物相对腕部位移 P90 的跨布局中位数 / 最大值 | 6.12 / 9.98 mm | 6.26 / 8.33 mm |
| 整轨 50 Hz 触桌峰值 / 200 Hz 双脚互碰峰值 | 2.893 / 0 N | 0 / 0 N |
| 主搜索重试 / CPU 回退 | 170 / 0 | 170 / 0 |
| 批次墙钟 / 单布局 worker 均值 | 472.12 / 144.93 s | 483.47 / 147.95 s |

按实测骨盆水平右向投影，原方案偏右超过 10 mm 和偏左超过 10 mm 各 7 条，新方案分别为 2 和 0 条。手指连线方向随腕姿改变，视频画面右侧、机器人身体右侧及手内偏心并非同一轴。观察窗为闭手后第 5–30 拍，每指与苹果接触法向力超过 0.10 N 计为参与。首次形成对捏的中位时刻为闭手后第 15 拍。新版各布局有 11–16 拍三指同触，接触窗内掌面直接接触仍为 0 拍。实际改进是三指对捏和预抓对准，没有改变 Dex3 的单标量闭合方式。

新增 57 条下探候选中，22 条入选，14 条排序落后，13 条改善不足，6 条未过整轨初筛，2 条未过分块。5 条入库参考用首次斜向解，17 条用斜向解后的平面残差修正，另 9 条的完整指令与原方案相同。22 条替换参考在预抓和闭手中的平面偏心均降低。31 条的手指指令、抓取前缀、释放尾段及主动臂以外的关节见证均与旧版逐条一致。其他关键点的最大数值差小于 4.45 × 10⁻¹⁶。批次耗时增加 11.35 s（2.4%），单次配对包含调度波动。

### 固定指令的偏置测试和局限

闭手前约 1.08 s 从相同前缀出发，沿桌面两轴分别正负平移苹果，清零其自由关节速度，保持各自参考直至开手。每档有 31 × 4 次试验。沿用第十二节的压力测试口径，五拍连续提起 4 cm 以上且有至少 0.35 N 手部接触，开手前六拍中至少四拍仍符合，相对腕部位移 P90 不超过 25 mm。单独统计持物，未对偏置轨迹重新优化或作投递验收。测试的 25 mm 阈值与采集候选的 15 mm 上限分开。 [逐次偏置数据](results/humano_l9/centered_approach_20261212/panel/results.json)

| 桌面偏移 | 抓起，旧 → 新 | 持稳至开手，旧 → 新 | 新增通过 / 新增失败 |
| --- | ---: | ---: | ---: |
| ±15 mm | 118 → 122 | 118 → 122 | 4 / 0 |
| ±20 mm | 117 → 123 | 115 → 120 | 6 / 1 |

把压力测试中的相对位移 P90 上限也收紧到 15 mm 后，±15 mm 偏移仍为 118 → 122，±20 mm 偏移为 114 → 120。

`ep2_bsk_yawR` 和 `ep2_full_s303` 的三指同拍均由 0 增至 16，预抓取偏心分别由 31.16 降至 1.68 mm 和 30.85 降至 2.20 mm。两者的持物滑移 P90 分别从 4.45 增至 8.17 mm 和从 4.40 增至 7.20 mm。31 条中 12 条该项增大，10 条减小，9 条不变。对心和三指参与改善不保证搬运期间的相对位移逐例变小。 [逐帧持物诊断](results/humano_l9/centered_approach_20261212/slip.json)

唯一新增持物失败是 `ep2_moderate_02` 沿桌面 +X 移动 20 mm 的压力测试。第 1138 帧闭手，早期三指接触 14/26 拍，苹果最高升起 17.6 cm。第 1198 帧最后一次三指同触，第 1203 帧最后一次手指接触，早于预定第 1262 帧开手。另试首次斜向解和较缓候选都能持物到开手。可在采集预算允许时对候选做多方向小偏移复验，以持稳率参与排序。本次偏移测试只用于评估，没有据此挑选入库参考。以上结果来自同一组仿真布局，未测真实机器人或下游 VLA 训练效果。 [掉落诊断](results/humano_l9/centered_approach_20261212/drop_diagnostics.json)

[前后对比合集](results/humano_l9/centered_approach_20261212/apple_grasp_comparison.mp4) 依次为 `ep2_full_s303`、`ep2_bsk_yawR`、`ep1_stress_02` 原布局及最后一例沿桌面 +X 偏移 15 mm。左列为旧二维对心，右列为新方案。上排为固定外部视角，下排为原生 640 × 360 训练相机，绿色指示对应手指当前与苹果接触。 [额外 20 mm 偏移的退化案例](results/humano_l9/centered_approach_20261212/ep2_moderate_02_offset_paired.mp4)

## 十四、局部位置扰动评分和缩短投递验收

### 如何复现

`90d4bed` 是第十三节的抓取基线。`--robust-apple-grasp` 为可选项，`--settled-delivery` 默认只用记录尾段。恢复批次时会核对抓取评分、验收方式和记录长度。复用同一份 31 布局清单，维持 8 cm 篮前门限和 12 个环境，分阶段回滚关闭。更换开关时请使用新的输出目录。

```bash
.venv/bin/python tools/data/collect_l9_vla_batch.py \
  --manifest results/humano_l9/gpu12_contact_audit_20261211/panel.json \
  --target 31 --workers 12 --timeout 2400 --basket-arrival-tol-m 0.08 \
  --sparse5-pt logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt \
  --gpu-cpu-fallback --center-apple-grasp --robust-apple-grasp \
  --settled-delivery --no-terminal-stance-check --save-rejected-reference \
  --out results/humano_l9/robust_apple_20261212/reproduction
```

### 扰动如何影响候选

- `--robust-apple-grasp` 在第十三节的候选上评分。默认从闭手前 54 拍的仿真与控制器快照出发，包含 44 拍接近段和 10 拍前瞻。放篮完成较晚时相应缩短。核对前缀和前瞻后，分别沿桌面 X、Y 轴正负方向移动苹果 20 mm，清零苹果自由关节速度。四次均从同一快照独立开始，复用冻结的手指和腕部指令，只跑到计划开手前。
- 各方向按持续提起、持物至开手、腕系滑移 P90 ≤ 15 mm 和局部接触检查计分。机器人触桌按 50 Hz 检查，双足互碰按 200 Hz 检查，均限 1 N。按名义排序依次测试，同分保留原顺序，首条满分即停止比较。候选过不了名义整轨、FK、两种分块或 CPU 终验时继续向后尝试。
- 对原本足够居中、三指接触充分的抓法，只有扰动失分才重新试下探。常规下探均未通过时，若二维起点也有失分，再试一次位移与旋转都减半的下探。半幅须同时满足原质量条件和扰动分数严格提升。评分不作为新的硬性拒收条件。每条数据只写入最终选中的一维参考。分支结果记录在 `apple_grasp_centering` 下的 `position_probes` 中。
- `--settled-delivery` 保留 50 帧尾段，在记录末端检查开手后连续 16 个观测（0.30 s）。篮子须满足原有的桌面放置条件，双手对苹果的各自接触力 ≤ 0.05 N，果心在篮子局部坐标的 |X| ≤ 14 cm、|Y| ≤ 11 cm、−8 cm ≤ Z ≤ 0 范围。接触间隙、相对速度和滑动距离仍记录供诊断。追加 `--long-delivery-audit` 可恢复 70 拍额外回放及原静稳判据。两种方式都保留整条一维参考和 50 帧尾段。额外验收不增加训练帧。

### 三组对照

基线使用第十三节的归档，本轮在两个新目录分别重采，均无断点续跑。成功率来自 CPU ONNX 对冻结参考的实际回放。偏心、手指接触和滑移沿用第十三节定义。相同 SHA-256 的归档共用独立持物诊断。墙钟不包含 RGB、对比视频导出和独立压力复验。 [长验收报告](results/humano_l9/robust_apple_20261212/long/collection_summary_fallback.json) · [短验收报告](results/humano_l9/robust_apple_20261212/panel/collection_summary_fallback.json) · [三组指标](results/humano_l9/robust_apple_20261212/three_way.json) · [计时与归档校验](results/humano_l9/robust_apple_20261212/time_comparison.json)

| 31 布局，12 环境 | 上版，50 + 70 | 开评分，50 + 70 | 开评分，只用 50 |
| --- | ---: | ---: | ---: |
| 整轨 / 50/15 / 50/20 | 31/31、31/31、31/31 | 31/31、31/31、31/31 | 31/31、31/31、31/31 |
| 预抓平面偏心中位 / P90（mm） | 2.74 / 12.68 | 2.74 / 11.80 | 3.10 / 11.80 |
| 闭手中偏心中位 / P90（mm） | 6.03 / 20.01 | 6.03 / 18.95 | 7.14 / 18.95 |
| 三指同拍 / 806 | 454（56.33%） | 453（56.20%） | 452（56.08%） |
| 对捏同拍 / 806 | 506（62.78%） | 506（62.78%） | 507（62.90%） |
| 持物滑移 P90 跨布局中位 / 最大（mm） | 6.26 / 8.33 | 6.26 / 8.33 | 6.26 / 8.47 |
| 持稳，轴向 15 / 20 mm、斜向 20 mm | 122/124、120/124、121/124 | 123/124、123/124、121/124 | 123/124、123/124、121/124 |
| 主搜索重试 / CPU 整例回退 | 170 / 0 | 170 / 0 | 170 / 0 |
| 批次墙钟 / 并行折合单条（s） | 483.47 / 15.60 | 446.14 / 14.39 | 435.39 / 14.04 |
| 单环境处理一条，均值 / 中位（s） | 147.95 / 147.87 | 136.63 / 137.05 | 131.63 / 133.41 |

只加入评分改变 3 条参考，短验收额外改变 `ep2_bsk_yawL` 一条。两种新配置的 31 条均通过确定性与 FK 检查，名义整轨和分块的机器人触桌与双足互碰峰值均为 0 N。短验收和基线有 27 条归档逐字节相同，31 条的手指、抓取前缀、释放尾段和主动臂以外的关节见证均相同。总长仍为 36,230 帧。 [归档长度](results/humano_l9/robust_apple_20261212/archive_lengths.json)

长验收批次用外部脚本单独统计回放区间。31 条共评 37 个候选，148 个扰动分支只跑了 24,244 个控制拍，按单环境用时合计 92.30 s，平均 2.98 s/条（约占该批平均处理时间的 2.2%）。额外 70 拍在候选、整轨重放和两种分块中累计执行 321 次，共 22,470 拍、100.39 s，平均 3.24 s/条。这两项是直接物理回放时间，未计入新增候选的求解或认证。短验收批次比长验收批次少 10.75 s（2.41%）。每个配置只计时一次，调度和系统负载也有影响，不能将相对历史批次的耗时下降归因于增加评分。

同类 L-9 采集建议优先使用 50 帧末端验收。希望提高苹果小幅位置变化下的持稳率时，可同时启用扰动评分。轴向持稳有改善，名义偏心中位数和三指同拍略有代价，斜向持稳未提升，尚无下游 VLA 训练收益证据。

### 50 帧够不够

保留 50 帧，去掉固定续跑的 70 帧及静稳要求。按同一条 CPU ONNX 指令分别读第 50 和第 120 帧处的窗口。对没有改变的归档按 SHA-256 复用回放，对变更的归档重新执行整轨和两种分块。下面每列有 31 次独立布局回放。 [时间窗核查](results/humano_l9/robust_apple_20261212/frame_windows.json) · [速度、接触和持续占用](results/humano_l9/robust_apple_20261212/delivery_audit.json)

| 同一批新参考，不同末端检查 | 整轨 | 50/15 | 50/20 |
| --- | ---: | ---: | ---: |
| 原静稳要求，直接停在 50 帧 | 25 | 22 | 19 |
| 追加的 50 帧每一帧果心都在原几何框内 | 31 | 30 | 31 |
| 50 帧每一帧还要求脱手和篮子在桌上 | 30 | 30 | 30 |
| 第 50 帧末尾连续 16 个观测脱手、在篮内下部、篮子在桌上 | 31 | 31 | 31 |
| 同一批指令再保持 70 帧，检查原静稳要求 | 31 | 31 | 31 |

- 新参考 93 次中，按原判据在 50 帧处有 27 次达不到静稳要求。26 次平均相对速度超过 0.03 m/s，21 次窗口内最大位移超过 20 mm，3 次连续失接超过两拍，原因重叠。末帧有 3 次苹果对篮子接触力为 0。原静稳检查读的是接触对，单次零力并不必然拒收。参考基线在 50 帧处原判据通过 25、24、19 条。两批都没有在 50 帧通过新判据后又于 70 帧续跑期间丢失占用的情况。
- `ep2_full_s306` 的 50/15 回放里，苹果在追加第 16–21 帧间沿篮子 X 轴滚到 14 cm 判定线之外，最大为 14.76 cm，第 50 帧回到 0.64 cm。末窗相对速度为 0.289 m/s，随后仍在篮子里。要求全程 50/50 会误拒这条。原几何框的 Z 上界高达 +18 cm，单帧入框也可能只是从上方经过。继续要求末窗连续在篮内下部可排除这类瞬态。 [带果心轨迹的 50/15 回放](results/humano_l9/robust_apple_20261212/ep2_full_s306_rolling_50_15.mp4)
- 将另外 10 条历史拒收指令统一到 50 帧尾段，做三种回放。仅就投递而言，新短验收和续验 70 帧的原判据同意 22 次、均拒收 8 次。历史拒收也可能由站姿、接触或其他阶段引起，这项检查只比较投递判定。以上是固定面板结果，不能保证未见布局一定不会晚些出篮。
- 短验收改变了 `ep2_bsk_yawL` 的选择。GPU 回放旧候选的第 981–983 帧，篮内局部 Y 为 −111.1、−110.8、−110.4 mm，末窗只满足 13/16，续验则能通过。短验收改选首次下探。该布局预抓偏心从 1.48 增至 6.20 mm，两个候选在 CPU 上三种回放均能完成投递。新验收只用于入库前的物理回放，主搜索早期仍使用原任务的接触条件。 [该例 GPU 末段记录](results/humano_l9/robust_apple_20261212/gpu_landing_ep2_bsk_yawL.json)

### 持稳效果和失败位置

扰动试验从已保存的参考重建 50 Hz 指令并在 CPU ONNX 上独立执行。原布局实测骨盆逐帧与归档相同。沿用第十三节的持物至开手口径，不重新规划，不把持物通过计成整轨投递成功。下表每组 31 × 4 次。将滑移 P90 的 25 mm 上限收紧到评分所用的 15 mm，计数相同。 [逐次压力数据](results/humano_l9/robust_apple_20261212/panel/results.json) · [逐布局 CSV](results/humano_l9/robust_apple_20261212/panel/paired_metrics.csv)

| 移动苹果的方向和距离 | 基线持稳 | 评分和短验收持稳 | 变化 |
| --- | ---: | ---: | --- |
| 两轴 ±15 mm | 122/124 | 123/124 | 修复 `ep1_moderate_03` 的 +X |
| 两轴 ±20 mm，评分使用的偏置 | 120/124 | 123/124 | 修复 `ep1_full_s402`、`ep2_moderate_02` 的 +X 和 `ep1_moderate_03` 的 +Y |
| 四条对角线，模长 20 mm，未参与评分 | 121/124 | 121/124 | 无变化 |

三组均无新增掉果。对角线偏移时，`ep2_tbl_far` 在两个版本均有一次 3.3 N 触桌，若要求同时无超限接触，均为 120/124。轴向仍失败的是 `ep1_nom_t15` 的 +X，15 和 20 mm 均未提起。其常规斜向候选未过分块，半幅也没有提高分数，故保留原抓法。GPU 搜索和 CPU 对同一小偏移也可能得出不同结论，如 `ep2_tbl_R_yaw` 的 +X 20 mm 在 GPU 失分而 CPU 持稳。评分只帮助挑选候选，保留独立 CPU 复验。

`ep2_moderate_02` 的 +X 20 mm 回放在第 1138 帧闭手。两条指令在第 1191 帧均已连续五拍抓稳。原残差修正候选在第 1203 帧仍有对捏，第 1204 帧拇指接触消失，第 1210 帧果心相对腕部移出 92.36 mm。改选首次下探后，苹果在第 1210 帧只移动 1.71 mm。拇指和中指维持对捏到第 1261 帧，下一帧计划开手。该例原布局预抓偏心 1.12 → 3.98 mm，三指同拍 14 → 12，滑移 P90 为 6.11 → 6.40 mm。名义更居中、早期三指参与更多，仍可能在搬运时丢失对捏。 [逐帧力和位移](results/humano_l9/robust_apple_20261212/drop_diagnostics.json) · [旧版与新评分左右对照视频](results/humano_l9/robust_apple_20261212/ep2_moderate_02_offset_paired.mp4)

## 十五、投递末段的双脚稳定性与全身回正（2026-12-12）

### 触发和复验

第十四节检查苹果是否留篮。站立验收还需要单独检查脚的位置和载荷。保持一条不变的 Sparse5 参考时，实测机器人仍会根据惯性和受力迈步。原始 `ep2_full_s306` 在进入最后 50 拍前就已失去支撑余量。[前期逐帧排查与不同起身时机试验](results/humano_l9/terminal_stance_20261212/README.md)

1. 使用 `plan_a --settled-delivery` 时默认启用。对原动作先完成任务回放，在最后 50 个控制间隔的 51 个状态上，逐脚量相对该脚起点的最大水平位移，同时读取 50 Hz 单脚地面载荷。单脚位移 **超过 20 mm** 或任一观测载荷 **低于 20 N** 就触发。区间包含最后一次动作执行后的状态，排除可选的 70 拍额外验收。位移包含脚踝转动造成的运动，不能等同于鞋底滑动。阈值是仿真数据筛选设定。
2. 复用已有的整轨、50/15、50/20 回放。启用 GPU 搜索时也检查独立的 CPU ONNX 部署回放。任一轨迹越界才生成候选。未触发时不改指令。没有通过前面任务检查的轨迹沿用原失败处理。
3. 保留开手帧及之前的一维参考和整个手指序列。按操作手的左右侧给另一只手留出退让空间，肩外展依次试 0.20、0.10、0 rad。原有 45 拍撤手段中，在 24 拍撤腕动作过半时开始提前起身。在最后 50 拍内完成回正，末 10 拍保持。总帧数不增加。
4. [全身求解](src/partymimic/evokeypoint/l9/terminal_stance.py) 使用 `WalkingIK`，按当前的双踝、骨盆朝向和机器人子树重心构造目标。用开手时实测双踝中点把参考放进物理场景求解，再还原指令坐标。锁定双足，协调浮动骨盆、两腿、腰和双臂，保留支撑多边形、关节角度、速度和碰撞约束。对重解段校验 FK 和踝偏移（3 mm、1°）。姿态参数按 G1 设置，代码不读取布局名和种子。
5. 指令变化最多可提前 10 拍进入 Sparse5。每个候选均从初始状态重放，按顺序检查任务、双足、触桌、确定性、分块和部署结果。全部候选失败则拒收。训练文件只保存通过验收的一维指令和对应观测。`report.json` 中的 `terminal_stance` 记录触发、修正前后和尝试原因。`--save-rejected-reference` 在修复成功时另存诊断文件 `terminal_stance_baseline_1d.npz`，仅 `reference_1d.npz` 供训练。

### 复现

沿用第十四节的 8 cm 篮前半径、局部回退、扰动评分、短投递验收和独立 CPU ONNX 终验。关闭苹果分阶段回滚。下例比较同一批布局的开关效果。每次使用空输出目录，旧报告与新开关不匹配时拒绝混用。

```bash
z=results/humano_l9/stance_gate_20261212
bash "$z/run.sh" panel reproduce31
bash "$z/run.sh" panel reproduce31_old --no-terminal-stance-check
```

也可直接使用第十四节的完整采集命令，启用时去掉 `--no-terminal-stance-check` 并更换 `--out`。将清单换成 [holdout.json](results/humano_l9/stance_gate_20261212/holdout.json) 或 [edge.json](results/humano_l9/stance_gate_20261212/edge.json) 时设置 `--target 12`。常规留出组取源 1 的 98101–98106 和源 2 的 98201–98206，分别随机化机器人起点与朝向、桌篮位姿和桌面苹果位置。边界组选源 2，自 99000 起按种子递增，取桌面系苹果偏移 X > 70 mm、Y < −85 mm 的前 12 个，其他量仍按默认分布随机。筛选不使用任务成败。边界组与常规组分开报告。

### 原 31 布局

基线为第十四节已完成的短验收批次。新版使用 12 个环境从空目录重新采集，统计不拼接首次因外部会话超时中断的批次。两批一一核对随机化参数、验收结果和归档。旧版 93 次 CPU 回放的踝移、载荷均与独立记录一致。表中每脚位移是整个批次中该脚的峰值，卸重按左右脚分别计数，一个状态有两只脚低于门限就计两次。

| CPU 回放 | 任务通过，旧 → 新 | 同时通过末段站立，旧 → 新 | 左踝峰值，mm | 右踝峰值，mm | 单脚最低载荷，N | 卸重观测 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 整轨 | 31 → 31 | 30 → 31 | 203.88 → 0.70 | 308.52 → 1.55 | 0 → 57.8 | 19 → 0 |
| 50/15 | 31 → 31 | 30 → 31 | 283.67 → 0.70 | 310.77 → 1.55 | 0 → 57.8 | 25 → 0 |
| 50/20 | 31 → 31 | 30 → 31 | 218.80 → 0.70 | 315.68 → 1.55 | 0 → 57.8 | 22 → 0 |

- 旧版有一个布局三种回放均发生卸重。新版仅该例触发，原候选的指令、手指、FK 见证和实测骨盆与旧版相同。其余 30 条的最终 NPZ 与旧版逐字节相同。总长仍为 36,230 拍，无 CPU 整例回退。两版的 CPU 机器人触桌峰值（50 Hz）和双足互碰峰值（200 Hz）均为 0 N。新版最大踝移来自 `ep2_apple_far`，最低载荷来自 `ep2_stress_03`。
- 12 环境批次墙钟 435.39 → 451.11 s（+3.61%），折合每条合格数据 14.04 → 14.55 s。单个环境处理一个布局的均值 131.63 → 136.73 s，中位数 133.41 → 135.11 s。触发例 120.67 → 181.56 s，其余 30 例均值 132.00 → 135.24 s。总主搜索尝试均为 201 次，补步候选均为 232 个。GPU 请求多了 4,736 拍，恰为该例 1,184 拍的四次回放，另有独立 CPU 重验。每组只跑一次完整计时，含调度和同机负载差异，无法据此把全部墙钟差异归给站姿检查。
- [原版逐例 CSV](results/humano_l9/stance_gate_20261212/base31.csv) · [新版逐例 CSV](results/humano_l9/stance_gate_20261212/final31.csv) · [原版批次](results/humano_l9/robust_apple_20261212/panel/collection_summary_fallback.json) · [新版批次](results/humano_l9/stance_gate_20261212/final31/collection_summary_fallback.json)

### 原 31 布局中的触发例

`ep2_full_s306` 第一次尝试通过。开手在第 1075 帧，指令从 1076 帧起改变，实测状态受前瞻影响从 1067 帧起改变。重解段的参考双踝最大三维偏移为 0.115 mm。下表统计最后 50 拍，重心余量取实测子树质心投影到保守支撑多边形的最小有符号距离，仅作几何诊断。篮子位移另从开手时刻量起。

| 回放 | 改后最大踝移，mm | 改后最低载荷，N | 末段最低重心余量，mm | 末躯干俯仰 | 开手后篮子最大水平位移，mm |
| --- | ---: | ---: | ---: | ---: | ---: |
| 整轨 | 0.96 | 135.2 | −44.5 → 40.9 | 32.9° → −0.9° | 206.87 → 25.68 |
| 50/15 | 1.06 | 135.1 | −49.8 → 42.0 | 32.9° → −0.8° | 18.67 → 25.07 |
| 50/20 | 0.96 | 135.4 | −44.1 → 40.9 | 33.0° → −0.9° | 195.92 → 23.21 |

50/15 的实测骨盆由沿原朝向后退 25.86 cm 变为前移 7.08 cm。起身时骨盆仍会动，双脚保持支撑。此回放中篮子的位移增大了约 6.4 mm，投递仍满足原验收。取修正后的指令做额外 70 拍离线延时诊断，未变化的 30 条沿用已核对归档的独立回放。93 次在这 70 拍中的最大踝移为 0.63 mm，均未卸重，末窗均通过投递。额外诊断不写进训练数据，也不计入采集墙钟。[修复报告](results/humano_l9/stance_gate_20261212/final31/plan_a/ep2_full_s306/report.json) · [逐帧 CSV](results/humano_l9/stance_gate_20261212/s306_per_frame.csv) · [延时复验](results/humano_l9/stance_gate_20261212/post70_summary.json)

### 新增布局的配对复验

常规组和边界组各 12 例，每组分别打开和关闭站立检查，用相同的 12 个环境并行参数完整重采。各计一次批次墙钟。所有任务成功率都以全部布局为分母，站姿、触桌和脚间接触只统计已完成投递的轨迹。原任务失败时采集器不会进入分块验收。对这类拒收参考另做独立 CPU 整轨与两种分块复查，按相同文件哈希复用结果。

| 常规留出组 | 关闭站立检查 | 开启站立检查 |
| --- | ---: | ---: |
| 整轨、50/15、50/20 | 各 11/12 | 各 11/12 |
| 任务和末段站立同时通过 | 各 10/12 | 各 11/12 |
| 最差左踝 / 右踝峰值，mm | 0.58 / 11.53 | 1.22 / 1.00 |
| 整轨、50/15、50/20 的卸重观测数 | 1、1、1 | 0、0、0 |
| 最低单脚载荷，N | 0 | 78.1 |
| 墙钟 / 每条合格数据，s | 267.38 / 24.31 | 274.88 / 24.99 |
| 每个布局累计处理均值 / 中位数，s | 127.75 / 130.95 | 129.01 / 130.50 |

`ep2_holdout_98202` 的首次开手帧是 1358，最后 50 拍对应状态 1417–1467。旧版单踝位移都小于 20 mm，但整轨和两种分块都在第 1452 帧出现右脚 0 N。仅按位移不会触发。第一个全身候选通过后，右踝峰值从 11.53 mm 降至 1.00 mm，左踝从 0.58 mm 增至 1.22 mm。单脚最低载荷约 81 N。该例处理时间 162.02 → 200.01 s。新旧两版的主搜索各 72 次，补步候选各 63 个。新版多 5,868 个 GPU 请求，正好是 1,467 拍的四次回放。[修复报告](results/humano_l9/stance_gate_20261212/gate12/plan_a/ep2_holdout_98202/report.json) · [旧版逐例 CSV](results/humano_l9/stance_gate_20261212/base12.csv) · [新版逐例 CSV](results/humano_l9/stance_gate_20261212/gate12.csv)

把这条轨迹的 50/15 末段重新读到物理子步。200 次采样里，仅第 1452 帧对应的一个 5 ms 子步右脚载荷为零。前后两个子步约为 48.0、46.6 N。脚底碰撞几何到地面的间距约 0.006 mm，末段最低几何重心余量为 49.9 mm。该现象符合短暂失接，无法据此判定将要退步。改后 200 个子步中右脚最低载荷为 176.2 N，左脚为 75.9 N。同样看 50/15，[s306 原版](results/humano_l9/stance_gate_20261212/panel_ep2_full_s306_15_200hz.csv) 两脚低于 20 N 的物理子步数为 45、55，[改后](results/humano_l9/stance_gate_20261212/final31_ep2_full_s306_15_200hz.csv) 为 0、0。当前保留单次低载荷即触发的约定。若后续主要追求避免明显退步，可独立比较低载荷持续时间或结合踝移的方案，先检验能否保留严重失稳的检出率。[修正前 200 Hz](results/humano_l9/stance_gate_20261212/base12_ep2_holdout_98202_15_200hz.csv) · [修正后 200 Hz](results/humano_l9/stance_gate_20261212/gate12_ep2_holdout_98202_15_200hz.csv)

边界组前后三种回放均为 **11/12**，没有触发末段修正。11 条合格参考和 1 条拒收参考的 SHA-256 各自相同。整轨、50/15、50/20 的最大踝移分别为 0.425、0.415、0.420 mm，单脚最低载荷分别为 54.7、54.9、55.0 N，均无卸重。墙钟 297.83 → 282.86 s，折合每条合格数据 27.08 → 25.71 s。单布局累计用时均值 176.34 → 159.43 s，中位数 169.42 → 156.33 s。本组先采新版，再用 `--no-terminal-stance-check` 重采旧版。两组都没有修正分支，旧版计时与两个 CPU 单例剖析有重叠，不能将时间差解释为加入检查带来的提速。[关闭检查](results/humano_l9/stance_gate_20261212/base_edge12.csv) · [启用检查](results/humano_l9/stance_gate_20261212/edge12.csv)

两条拒收案例均在修正开始前失败，启用或关闭末段检查都得到同一条失败参考。CPU 从头重放逐帧核对原始骨盆误差为零，两种分块也未完成任务。

- [常规组 98201](results/humano_l9/stance_gate_20261212/replays/16b78af080_ep2_holdout_98201/verified.json) 到篮误差 0.90 cm，指定手与篮子的接触峰值 0 N，未能提篮。说明到站半径内仍可能缺少合适的手篮对位。
- [边界组 99057](results/humano_l9/stance_gate_20261212/replays/f4daafcc1b_ep2_edge_99057/verified.json) 提篮约 63.3 cm，但最终的 CPU 候选到桌误差 23.19 cm，超过 10 cm，未把篮子放上桌。两例新版的 CPU 回退分别在最后一条 GPU 搜索完成后又占用 62.00 和 103.73 s。

**汇总** · 三个面板共 55 个布局，旧版和新版每个回放口径均为 53/55。新增常规组与边界组共 22/24。旧版任务成功的 53 条中，满足同样站立门限的为 51 条，新版为 53 条。三种回放合计的低载荷单脚观测从 69 个降到 0 个。两条触发案例都一次通过，其余 51 条合格归档字节不变。所有合格案例的双足互碰和机器人触桌峰值均为零。原面板用于选择过门限，边界组按苹果位置特意筛选。新增常规组只出现一次短暂卸重，尚不能估计未见严重失衡的修复概率，也没有测量下游 VLA 训练收益。[批次指标](results/humano_l9/stance_gate_20261212/comparison.json) · [55 例哈希、触发和变化帧](results/humano_l9/stance_gate_20261212/identity.csv)
### 带参考的回放

左列为旧版，右列为启用末段检查后的动作。上排保留下发指令的 XY 坐标，橙色半透明人形用一维参考的 FK 见证、当前指令骨盆和手指指令还原。它展示了与稀疏指令一致的一组全身解。下排外部视角仅在开手时用双踝中点平移对齐一次，之后固定偏移。标为第一视角的下排为原生头部相机。数值使用实测世界系双踝与单脚载荷。视频导出独立于采集，已核对归档和回放的位移及载荷。

- [s306 全程，50/15](results/humano_l9/stance_gate_20261212/videos/ep2_full_s306_15_full.mp4) · [末段双视角，50/15](results/humano_l9/stance_gate_20261212/videos/ep2_full_s306_15_register.mp4) · [末段双视角，50/20](results/humano_l9/stance_gate_20261212/videos/ep2_full_s306_20_register.mp4) · [整轨指令的抓取与投放，含第一视角](results/humano_l9/stance_gate_20261212/videos/ep2_full_s306_0_ego.mp4)
- [98202 新布局，50/15 的瞬时卸重与修复](results/humano_l9/stance_gate_20261212/videos/ep2_holdout_98202_15_register.mp4)，第 1452 帧有短暂停格。
- [未触发的 ep2_moderate_02，50/15](results/humano_l9/stance_gate_20261212/videos/ep2_moderate_02_15_ego.mp4) · [未触发的新布局 98105，50/20](results/humano_l9/stance_gate_20261212/videos/ep1_holdout_98105_20_ego.mp4)
### 速度分析与 HuScale 的可借鉴之处

以下均为外部剖析或临时试验。正式采集器本次只加入站立检查和条件修正。采集批次的计时不包含离线复查和视频导出，额外的单进程分析会竞争同机资源。不同计时口径不能相加。

- **优先减少重复仿真。** [单例 CPU 剖析](results/humano_l9/stance_gate_20261212/search_ep2_moderate_02.json) 中 `ep2_moderate_02` 共执行 38,206 个控制拍。总用时 197.42 s，控制器调用含组装输入和 ONNX 为 104.93 s（53.2%），物理步进含子步观察为 65.12 s（33.0%），43 次全身 IK 共 11.47 s（5.8%）。单例按 CPU 运行，不能当作 12 环境共享 GPU 的时间占比。7 次主搜索共 8,449 拍，其中 2,040 拍与更早主候选的完整 11 帧指令窗及手指输入相同。另有 1,123 拍与本轮规划时的预演相同，两组有重合，且预演缺少 200 Hz 互碰记录，不能直接替代验收。
- **快照复用原型。** 在同一台机器并行启动两个 CPU 单例，仅在搜索中给主候选打快照。核对初始状态、控制器、前瞻指令与手指序列后，主搜索、到桌补步准备、苹果对心准备分别少跑 1,920、2,998、633 拍。独立终验和分块均从头开始。总拍数 38,206 → 32,655（−14.53%），两进程各自用时 255.47 → 248.35 s（−2.79%），归档 SHA-256 相同，去掉耗时字段后报告完全相同。两进程与其他采集共用机器，ONNX 调用总用时分别为 149.39、149.24 s，单拍成本不相同。不能把拍数降幅当作 12 环境加速比。下一步适合做同样本交替次序的配对计时，并限制缓存大小和生命周期。[配对结果](results/humano_l9/stance_gate_20261212/prefix_timing.json) · [临时脚本](results/humano_l9/stance_gate_20261212/prefix_profile.py)
- **到站已失败时，跳过无法影响前段的苹果候选。** 两个新增失败例在 GPU 和 CPU 搜索里，均分别试了 7 个苹果候选。若到桌时刻已经超差，且该时刻早于最早可变动作减去 10 拍前瞻，手臂微调无法改变该次到站。只跳过这种已证实无效的分支，保留会改变到站前缀的导航重试、独立 CPU 回退和终验。稳定性修正也只应在原动作出现风险后付出额外回放开销。
- **优先优化 200 Hz 接触筛选。** [三条归档的逐子步配对测量](results/humano_l9/stance_gate_20261212/contact_benchmark.json) 轮流交换两个算法的执行顺序。预先标记左右脚几何对，先在接触数组里筛选，有命中才调用原始力求和。保持 200 Hz 频率，保留 `mj_forward`。3,580 拍的实测骨盆与归档逐帧相同。14,320 个子步共 374,511 个接触，全部无双足互碰。预筛路径从 1.462 s 降到 0.166 s，约 8.8 倍。按这三段控制、观察和物理耗时估算可省约 6.6%，仍需批量实测。另对 [300 个合成双脚接近姿态](results/humano_l9/stance_gate_20261212/contact_positive.json) 做有碰撞对照，109 个产生非零双足接触力，两算法每次输出完全一致。
- **区分吞吐和单例延迟。** 31 布局的共享 GPU 搜索服务收到 796,849 次请求。固定 12 行 CUDA Graph 平均只有 1.69 个新请求，54.3% 的调用只有一个。Graph 与拷贝耗时 165.63 s，和其他工作并行。优先测试减少 worker 与服务间的唤醒、交接成本，比较每秒完成的控制拍和整批墙钟。变更 batch 形状或精度还要复验动作数值、搜索选择与 CPU 终验。大批量采集可优先排需要多次重试的难例，或在额度允许时让下一波布局填补空闲环境，不能把单个 CPU 回退任务重复提交给多个 worker。
- **参考 HuScale。** [按空闲槽调度](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/scripts/collect_g1_interactive_task_rollouts.py#L134-L176) 与本项目现有的空闲 worker 接手 CPU 回退有相似之处。其 [相位反馈](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/humanoidverse/deploy_gripper/urcirobot_components/task_manipulation_feedback.py#L299-L374) 按阶段授权和尝试次数限制修正。[默认姿态回归函数](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/humanoidverse/deploy_gripper/phase_keypoint_runtime.py#L1429-L1575) 提供五次关节过渡、保持根部 XY 和偏航、根据脚底几何调整根高的实现。这里沿用 50 拍长度，允许骨盆在支撑面上回正，并在物理回放中检查实际双足载荷。HuScale 的 [CUDA IK](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/docs/release-guide.md#L147-L156) 将有限差分雅可比所需的多次 FK 放到 GPU。本项目已调用 MuJoCo 的解析雅可比并逐拍求解 35 维 QP，适合先评估 OSQP 稀疏结构复用，再决定是否迁移 IK。保留独立物理验收，避免把在线反馈或其他后端的状态写入一维训练标签。

## 十六、Plan A 的三项等价加速与 55 布局复验（2026-12-12）

第十五节末尾的三个试验已进入采集器。在 `speed-up` 上以 `40f4f3d` 为基线，按以下顺序累加改动。每项只和上一版比较，最后一版另与基线对照。

1. **双足接触预筛。** [场景初始化](src/partymimic/evokeypoint/l9/scene.py)生成左右脚几何对的双向查找表。[200 Hz 观察器](src/partymimic/evokeypoint/gait_metrics.py)先查当拍接触数组，没有脚间接触就返回零。命中时保留原接触顺序和力累加算法。每个控制拍仍执行四个物理子步和原有的 `mj_forward`。
2. **无效候选提前停止。** [补步搜索](src/partymimic/evokeypoint/l9/docking.py)的两条分支原来都在到桌失败时放弃该落脚。现在读到到桌帧的实测骨盆就能结束这次试跑，保留别的落脚、重规划和回退。已执行的最后一个控制拍仍使用完整前瞻。报告用 `stopped_at_frame`、`skipped_control_ticks` 和前缀峰值注明截断，未执行的操作段不填测量值。苹果修正最早影响参考帧 `s = max(放篮稳定帧, 抓苹果帧 − 44)`。若已失败的到篮或到桌检查在 `s − 10` 帧或更早，观察到的状态只依赖未改变的指令，跳过该组腕部候选。主搜索仍完整保留供排序和导航重试的数据。
3. **扩大快照复用。** [缓存](src/partymimic/evokeypoint/l9/search.py)只活在一次带局部恢复的 Plan A 采集内。先核对场景、控制器和初始状态，再逐拍按字节比较完整的 11 帧窗口和双手闭合指令。只在相同前缀内恢复 MuJoCo 积分状态、Sparse5 的历史和前一拍动作，并取回该前缀全部观测、动作及四个子步的脚间接触力。缓存最多保留 1 条到篮、8 条主候选和 3 条到桌分支，间隔 32 拍和关键交接处留快照。到篮重试经过相同路线也仍会执行实测交接。补步和抓取复用准备阶段，苹果位置扰动各自从扰动后的状态试跑。独立终验、部署端 CPU 认证、50/15 和 50/20 均不用搜索缓存。

[边界条件测试](tests/test_l9_search.py)覆盖后续窗口改变、手指改变、门限时刻、历史恢复及跨场景隔离。[真实 MuJoCo 与 ONNX 对照](tests/test_l9_pipeline.py)用第 46 帧的腕部参考变化验证只能复用前 36 拍，并核对动作、观测、每个物理子步的双足接触力和最终仿真状态。

### 同口径复现

[固定清单](manifests/humano_l9_speed55.json)包含原 31 例、常规新布局 12 例、边界新布局 12 例。四批依次使用全新目录，同一清单和相同调度参数。12 个环境包含 CPU 回退。共享 GPU 使用原始 Sparse5 权重，CPU 部署复验使用 ONNX。篮前 8 cm、桌前 10 cm，启用抓取对心、局部扰动评分、50 帧投递尾段和按需回正。分阶段苹果回滚关闭。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=disable
PYTHONPATH=src .venv/bin/python tools/data/collect_l9_vla_batch.py \
  --manifest manifests/humano_l9_speed55.json --target 55 --workers 12 --timeout 2400 \
  --data-root data/humano_l9 --onnx results/humano_a3/sparse5.onnx \
  --sparse5-pt logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt \
  --gpu-cpu-fallback --basket-arrival-tol-m 0.08 --settled-delivery \
  --center-apple-grasp --robust-apple-grasp --save-rejected-reference \
  --out results/humano_l9/speed55_reproduce
```

`--target 55` 用于跑完清单。若合格数小于 55，脚本会写出 `collection_summary_fallback.json` 并以状态码 1 退出。复验先检查 `attempted=55`、无复用旧结果、无超时，再逐一对比成功集合及归档。

### 12 环境实测

各版各跑一批，55 个布局全部重新采集，每版另有 2 次 CPU 回退。下表中的成功数依次来自 CPU ONNX 整轨、块长 50 执行 15 拍、块长 50 执行 20 拍。分母始终为 55。每个布局的进程用时合计该布局的 GPU 搜索与可能发生的 CPU 回退，不含排队。摊销时间为批次墙钟除以合格条数，包含失败尝试的代价。离线复查、文件比对和渲染均未计入墙钟。

| 累加改动 | 整轨 | 50/15 | 50/20 | 批次墙钟 | 相对上版节省 | 每布局均值 / 中位数 | 每条合格摊销 | 控制拍合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `40f4f3d` 基线 | 53/55 | 53/55 | 53/55 | 742.38 s | — | 143.62 / 146.89 s | 14.01 s | 1,749,523 |
| 加接触预筛 | 53/55 | 53/55 | 53/55 | 674.21 s | 68.17 s，9.18% | 130.83 / 133.96 s | 12.72 s | 1,749,523 |
| 再加提前停止 | 53/55 | 53/55 | 53/55 | 661.43 s | 12.78 s，1.90% | 127.45 / 131.31 s | 12.48 s | 1,667,049 |
| 再加快照复用 | 53/55 | 53/55 | 53/55 | 607.24 s | 54.19 s，8.19% | 117.26 / 118.04 s | 11.46 s | 1,353,187 |

最终比基线节省 **135.14 s（18.20%）**，相同机器上每小时合格吞吐由约 257 条增至 314 条，增幅 **22.25%**。单看 53 个成功布局，进程用时均值从 137.49 s 降至 113.50 s。所有布局合计，工作进程累计耗时从 7,898.97 s 降至 6,449.03 s。一次顺序测试会受机器负载和 GPU 合批情况影响，各项墙钟差值只代表本次实测。

- 接触预筛保留全部控制拍与 GPU 请求。53/55 个布局的进程用时缩短。
- 提前停止在 369 次补步审核中截断 155 次，省下 67,796 拍。两个失败布局分别在 GPU 搜索和 CPU 回退跳过 7 个无效苹果候选，合计少试 28 个，连同前缀准备省下 14,678 拍。总共 25 个布局减少仿真，另外 30 个拍数相同。主搜索尝试始终为 377 次，补步审核数量保持 369 次。
- 快照复用覆盖全部 55 个布局，另省 **313,862 拍**。其中到篮预演 49,081，主候选 120,374，补步前缀准备 76,536，补步分支续跑 18,636，苹果对心前缀准备 49,235。与基线相比，总控制拍减少 22.65%，GPU 请求从 1,421,912 降至 1,051,213。每批 CPU 独立认证始终执行 266,340 拍。
- 52/55 个布局最终进程用时短于基线。另三条 `ep1_nom_t15`、`ep1_full_s402`、`ep1_moderate_01` 分别多用 1.25、3.76、9.54 s。这三条的 CPU 认证拍数各自不变，但认证时间增加 5.20、7.84、15.95 s，均超过该布局总耗时的增量。扣除认证后，三条都更快。独立认证在最终版占工作进程累计耗时的 31.48%，下一步值得单独测并发下 ONNX 的单拍延迟和 CPU 资源竞争。本批未隔离出具体的硬件原因。

### 结果一致性

各版整轨和两种分块均为原 31/31、常规新布局 11/12、边界新布局 11/12，总计 96.36%，逐例成功集合一致。每版 53 条通过独立 CPU 认证。采集器在整轨失败时跳过分块，故另用对应版本的代码对每版 2 条拒收参考分别执行 CPU 整轨和两种分块，共 8 组，全部复现失败，整轨实测骨盆与归档最大差均为零。

- `ep2_holdout_98201` 未提起篮子，最终 CPU 参考到桌误差为 1.1504 m。`ep2_edge_99057` 已提起篮子，但到桌误差为 0.2319 m，未放稳篮子。两者均在苹果操作之前失败。没有放宽验收门限。
- `ep2_full_s306` 和 `ep2_holdout_98202` 仍为仅有的两条选用末段回正的布局。四版的抓取选择、终验、站立回正结果均相同。`ep2_moderate_02` 的控制拍从 43,562 降至 31,323，耗时从 191.63 s 降至 145.40 s。
- **每版 59/59 份 NPZ 与基线逐字节一致**。分别为 53 份合格参考、2 份 GPU 拒收参考、2 份 CPU 拒收参考、2 份回正前备份。逐一核对 SHA-256、字段顺序、形状、类型及每个数组的原始字节，覆盖一维指令、双手指令、FK 见证、实测骨盆和 VLA 契约等。每版最终 55 条参考也与第十五节对应的哈希相同。
- JSON 报告包含耗时、复用拍数和提前截断诊断，文件内容会变化。截断分支只比较已观测的到桌状态及选择结果。其余候选及最终报告去除计时和上述新增诊断后逐项一致。

[实测汇总](results/humano_l9/speed55_20261212/audit.json) · [四版逐布局明细](results/humano_l9/speed55_20261212/layouts.csv) · [归档哈希与数组比对](results/humano_l9/speed55_20261212/files.csv) · [每次搜索与回退](results/humano_l9/speed55_20261212/trials.csv) · [CPU 认证耗时拆分](results/humano_l9/speed55_20261212/certification.csv) · [独立复验](results/humano_l9/speed55_20261212/replays/) · [本地对照脚本](results/humano_l9/speed55_20261212/audit.py)

## 十七、Plan A 到篮交接、抓果触桌修复与无效操作提前停止（2026-12-12）

本节沿用第十六节清单、模型、8 cm 篮前和 10 cm 桌前门限。改动会影响轨迹选择，评估时按布局配对，并单列原成功集合。整轨与两种分块均重放冻结的一维指令，这些结果不代表训练后 λ₀ 的闭环成功率。

### 到篮交接

在旧版 44 条含走到篮前阶段的轨迹中，12 条的行走终点有非零重规划量。交接后 12 个控制周期内，这 12 条的指令骨盆相对双踝中点移动均超过 5 cm。位移向量与站位修正量相加，残差只有 0.06–0.31 cm。

以旧版 `ep2_holdout_98201` 的归档为例，第 309–321 帧没有补步。双踝中点移动 0.29 mm，按交接时机器人朝向分解，指令骨盆后移 7.70 cm、右移 12.54 cm。行走终点已调整，桥接却把骨盆和躯干插回了原操作站位，手腕仍要对准篮子。锁住实测脚后，整段使用同一落脚残差无法消除这个相对位移。保留旧指令原点的常量平移只改变坐标表示，取消它反而会导致整体参考回跳。

现在在初次 IK 与 11 帧预览之前，给桥接和操作段骨盆、躯干补上同一站位变化。补偿随桥接的五次曲线进入，持篮行走开始后随落脚配准一起衰减。到站前行走目标、腕部物体目标均保持不变。若实际插入的补步改变了目标站位，只修改新落脚之后尚未下发的身体目标。最终仍从起点独立重放一维指令。

### 抓取与验收顺序

- 名义腕姿来自示范，放篮后以实测苹果平移抓取目标。进一步按实测掌内抓取中心校正横向和手深，试斜向下探。苹果提供中心，重力提供竖直方向，原抓法提供朝向。启用 `--robust-apple-grasp` 后，对符合条件的候选沿桌坐标 X、Y 各扰动 ±2 cm，检查持物、滑移和碰撞，最优分已确定时可短路。扰动轨迹不写入训练数据。
- 旧 98201 补步候选编号 7 虽然完成任务，在第 1047 帧中指触桌 3.357 N，原先会在进入对心前被淘汰。现在主搜索、篮前补步、桌前补步都可在候选淘汰前调用同一对心优化。条件是已完成任务、FK 与足间力合格，且全部超限触桌都落在可修改的抓果接近或提起窗口。修复后的整轨、50/15、50/20 都需通过 1 N 触桌检查，GPU 搜索结果另做 CPU 终验。
- 若首次到篮和到桌均已合格、篮已放稳但篮果净空不足，且模板尚无横移、未显式指定放篮偏移，尝试保持站位，沿桌面横向远离苹果移动放篮目标 8.5 cm，沿用已有的躯干配合曲线。保留一次同站位抓果修正机会，随后仍可重规划。该分支解决针对性复验出现的净空退化，保留原有最小间距检查。

### 提前停止

到桌前若篮子相对初始高度不足 15 cm 且最近 10 帧持篮手载荷均不超过 0.5 N，或站位偏差超过 45 cm 且至少一个腕目标离实测骨盆超过 1 m，跳过该候选的桌前操作 IK。后者是保守的粗筛，不能替代全身可达性求解。普通的到站误差超过 10 cm 仍有机会补步。失败前缀保留完整前瞻做纯滑窗重放，用于更新下一轮站位和提篮手腕。截断候选不可入库。若没有完整候选，只输出拒收报告。

### 55 布局正式复验

基线使用 `6fb8d08` 对应的第十六节 cache 批次。新批次从空目录开始，使用同一清单、相同的进程外计数器、Sparse5 PT FP32 GPU 搜索和 CPU ONNX 终验。两次均最多 12 个环境，保留 50 帧尾段，不额外延长验收。计时含启动、搜索、回退、认证和参考落盘，不含后续统计、视频或 VLA 图像导出。每版一次计时，无法将墙钟差分解为每项修改的独立加速。

| 指标 | 基线 | 本版 |
|---|---:|---:|
| 整轨 / 50/15 / 50/20 | 各 53/55 | 各 55/55 |
| 重新用 CPU 搜索的布局 | 2 | 0 |
| 环境进程用时均值 / 中位数，含重搜 | 117.26 / 118.04 s | 110.93 / 108.81 s |
| 采集批次墙钟 | 607.24 s | 561.31 s |
| 墙钟除以合格数 | 11.46 s | 10.21 s |
| 执行控制拍合计 | 1,353,187 | 1,229,398 |
| 到篮交接指令相对位移，均值 / P90 / 最大 | 2.448 / 8.876 / 14.705 cm | 0.139 / 0.209 / 0.236 cm |
| 对应实测位移，均值 / P90 / 最大 | 2.128 / 5.016 / 8.562 cm | 0.949 / 1.326 / 1.706 cm |
| 交接后 25 拍内双踝参考中点最大位移 | 0.520 mm | 0.138 mm |
| 交接起 36 帧内最低单脚载荷 | 0 N | 100.48 N |

位移统计只包含实际走到篮前的 44 条。计算交接帧至其后第 12 帧的“骨盆 XY 减双踝中点 XY”的向量差范数。超过 5 cm 的布局由 12 条降至 0 条。另扫描整轨 6 个参考点，未发现单拍整体跳移，或双脚保持低位时半秒内 6 点共同平移。扫描使用 6 点位移中位向量，要求每点沿该向量的投影至少达到其模长的 70%，偏离中位向量不超过其模长的 50%。这些数字检验指令连续性，不能推断世界系参考与实测重合。

- 55 条全部通过 CPU 认证，三种回放机器人的触桌峰值均为 0 N。原 53 条成功全部保留，其中 24 条归档逐字节一致，29 条改变。23 个局部触桌候选尝试对心，17 个修复并被选中。早停 10 次均为未持篮，超远腕目标分支本批未触发。另做禁用重试的单例试验，确认只有失败前缀时不会保存参考。
- 98201 新批次选中了主搜索编号 4 的修复结果，原始触桌峰值 9.06 N。交接参考位移 14.71→0.20 cm，实测 8.56→0.54 cm，最低单脚载荷 0→129.21 N。新结果的抓果视频左侧沿用旧补步候选编号 7，两边按闭手对齐。旧候选的 3.357 N 与新搜索过程中的 9.06 N 属于不同尝试。
- 99057 从另一条持篮前缀重解，两次实测落脚距桌前站位 14.27、3.26 cm，最终整轨复现了这两次落脚。针对性试验出现的 98202 局部触桌在补步搜索内完成对心，正式到桌误差 9.98 cm，仅约 0.22 mm 余量。98106 用协调放篮重试，篮果最小间距 28.17 cm。两者均未放宽门限。

### 同布局抓取质量

用 CPU ONNX 对每条最终参考独立回放，实测骨盆与存档逐元素一致。预抓偏心取闭手前 6 帧掌内抓取中心到果心的平面距离中位数，闭合偏心取闭手后第 6–10 帧。三指接触为闭手后第 5–30 帧内三指同时触果的帧数。滑移取持物期间苹果在腕坐标系相对初始抓稳位置的距离 P90，再跨轨迹求均值。

| 指标 | 原成功 53 条 | 本版相同 53 条 | 本版全部 55 条 |
|---|---:|---:|---:|
| 预抓平面偏心均值 | 6.39 mm | 4.96 mm | 4.92 mm |
| 预抓横向偏差绝对值均值 | 2.87 mm | 2.81 mm | 2.81 mm |
| 闭合平面偏心均值 | 9.48 mm | 8.04 mm | 7.96 mm |
| 三指同时接触均值 | 14.51/26 | 15.02/26 | 14.98/26 |
| 三指接触至少 13 帧 | 47/53 | 51/53 | 53/55 |
| 持物滑移 P90 均值 | 6.25 mm | 6.37 mm | 6.40 mm |

53 对中预抓偏心 17 条减小、24 条不变、12 条增大。三指接触 19 条增加、29 条不变、5 条减少。两项同时退化的为 `ep1_holdout_98106`（1.89→7.60 mm，17→14 帧）、`ep2_full_s306`（10.11→12.16 mm，16→13 帧）和 `ep1_moderate_01`（3.65→4.70 mm，16→15 帧）。`ep2_moderate_02` 的平面偏心从 3.98 增至 12.56 mm，三指从 12 增至 16 帧，滑移 P90 从 6.40 增至 8.94 mm。本版更居中的下探候选只有 13–14 帧三指接触，未达到相对横移候选的改善条件。后续可以单独比较对心、持续接触、扰动保留率与滑移的权衡。55 条均为开发中已使用的布局，仍需独立随机布局验证泛化性。

复现采集可在项目根目录运行以下命令，输出目录须另选空目录。

```bash
.venv/bin/python tools/data/collect_l9_vla_batch.py \
  --manifest manifests/humano_l9_speed55.json --target 55 --workers 12 --timeout 2400 \
  --data-root data/humano_l9 --onnx results/humano_a3/sparse5.onnx \
  --sparse5-pt logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt \
  --gpu-cpu-fallback --basket-arrival-tol-m 0.08 --settled-delivery \
  --save-rejected-reference --center-apple-grasp --robust-apple-grasp \
  --out results/humano_l9/p0_repeat
```

[批次报告](results/humano_l9/p0_20261212/full/collection_summary_fallback.json) · [逐布局](results/humano_l9/p0_20261212/metrics/full_pair.csv) · [抓取退化明细](results/humano_l9/p0_20261212/metrics/full_deltas.csv) · [到篮交接](results/humano_l9/p0_20261212/metrics/full_seam.png) · [抓取图](results/humano_l9/p0_20261212/metrics/full_grasp.png) · [早停试验](results/humano_l9/p0_20261212/early_stop.json)

[98201 交接](results/humano_l9/p0_20261212/media/ep2_holdout_98201_seam.mp4) · [98201 抓果](results/humano_l9/p0_20261212/media/ep2_holdout_98201_apple.mp4) · [98201 全程](results/humano_l9/p0_20261212/media/ep2_holdout_98201_full.mp4) · [99057 全程](results/humano_l9/p0_20261212/media/ep2_edge_99057_full.mp4) · [stress_01 交接](results/humano_l9/p0_20261212/media/ep1_stress_01_seam.mp4) · [s306 交接](results/humano_l9/p0_20261212/media/ep2_full_s306_seam.mp4) · [s306 抓果](results/humano_l9/p0_20261212/media/ep2_full_s306_apple.mp4) · [moderate_02 抓果](results/humano_l9/p0_20261212/media/ep2_moderate_02_apple.mp4)
