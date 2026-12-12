# 模块 1 批量数据采集耗时瓶颈剖析与加速优化方案

> **适用范围**：`EvoKeypoint-VLA` 模块 1 物理闭环数据引擎（重点覆盖 HUMANO L-9 `plan_a --local-recovery --vla-check` 采集链路，以及后续 A-3 与 `T1`–`T5` 批量合成与同步训练导出）。
> **对应基线与源码快照**：基于 [EvoKeypoint_VLA_BlueprintA_v2_4_Handoff.md](EvoKeypoint_VLA_BlueprintA_v2_4_Handoff.md)、[docs/vla_handoff_1d_sliding_window.md](docs/vla_handoff_1d_sliding_window.md#L298-L310) 以及 `partymimic_sparse`（`agy-dev` @ `c516c37`）源码审计结果。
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

复现旧投递门限对照时，省略 `--settled-delivery` 并使用独立输出目录。

## 九、训练尾段与 Dex3 预抓对心（2026-12-11）

当前 `--settled-delivery` 只另外写入 50 帧恒定指令。剩余 70 帧用于稳定投递的物理验收，整轨保持原指令，两个 Oracle 时域先解码实际入库的 50 帧尾段，播完后继续保持各自最后一个控制包。末尾 70 帧不写入 NPZ 或视觉训练数据，物理验收仍覆盖总长 120 帧的保持区间。从上版 31 条归档裁出训练尾段重复试验，直接在 50 帧处结束时，整轨、50/15、50/20 分别有 26、23、28 条达到稳定门限。只续跑最后一个包 70 帧后，三种回放均为 31/31。[冻结参考尾段复验](results/humano_l9/short_tail_center_grasp_20261211/baseline_probe/summary.json)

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
