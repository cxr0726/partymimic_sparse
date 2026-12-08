# PartyMimic × VLA 数据采集交接与关键工程优化清单（基于 `1cbc65a`）

> **适用范围**：`agy-dev`（L-9 独立子包已落地验证）及 `main`（A-3 主线待同步排查与改造）  
> **参考基线**：commit `1cbc65a`（L-9 5 阶段稀疏关键帧 + C2 柔顺衔接 + Blueprint v2.3）、`main` 分支 A-3 采集器  
> **核心结论**：当前在线反馈采集器存在**逐帧隐藏前瞻反馈（`windows[f][m] != windows[f+m][0]`）**，若直接取 `windows[:, 0]` 喂给 VLA 做纯 1D 滑窗重放，L-9 19 条任务通过率会从 **19/19 骤降至 0/19**。本文档给出根因推导、RoboHome (`arXiv:2611.37700`) 对标、已在 L-9 实测达到 **19/19 (100%)** 的**方案 A（纯 1D 开环刚体速度前馈）**与**方案 B（`nav_vel` 积分）**对照数据，以及面向合作者的 6 项工程优化清单。

---

## 一、【最关键 P0】逐帧隐藏前瞻反馈问题剖析与解决方案

### 1.1 `windows` 是什么？为什么 `windows[f][m] != windows[f+m][0]`？

- **`windows` 确实是世界坐标系下的位姿**：在 A-3（`src/partymimic/evokeypoint/collector.py`）和 L-9（`src/partymimic/evokeypoint/l9/collector.py`）中，`windows` 形状为 `(T, 11, 6, 7)`，表示每个 50 Hz 控制步 `f` 喂给 `Sparse5Controller.act(windows[f])` 的 11 帧世界系关键点包（`m = 0, 1, ..., 10`，每帧 6 个刚体的世界系 `xyz + wxyz`）。
- **导致 `windows[f][m] != windows[f+m][0]` 的 3 个根因**（见 `stabilize.py` 与 `l9/collector.py` 的 `window()` 构造逻辑）：
  ```python
  states = self.states[indices].copy()   # indices = [f, f+1, ..., f+10]
  delta += self.maps[side][indices] @ w_offsets[side]          # (1) 第 f 帧实时腕部 EMA 反馈
  states[:, :2] += 0.02 * np.arange(len(states))[:, None] * navigation_velocity_xy  # (2) 未来帧速度胡萝卜
  ```
  1. **`nav_vel` 只叠加在未来帧 `m=1..10`，第 0 帧恒为 `0`（最致命）**：当 `m=0` 时 `0.02 * 0 * v_nav = 0`，即 `windows[f][0]` 根本不含 `nav_vel`；但 `m=1..10` 每帧都被向前推 `+0.02 * m * v_nav(f)`（L-9 中 `m=10` 处最多推前 `4.4–5.6 cm`，A-3 搬运中最高达 `±7.6 cm`）。这相当于在机器人前瞻窗口里挂了一根实时“速度胡萝卜”拉着 PartyMimic 往前走，但 10 帧后到达 `f+10` 时，`windows[f+10][0]` 自身并没有前移那 5 cm。
  2. **`w_offsets`（腕部 EMA 反馈）每帧变化**：第 `f` 帧把 `w_offsets[f]` 均匀叠加到整个窗口 `m=0..10`；但在 1D 滑窗重放 `cmd[f : f+11]` 中，第 `m` 步携带的是 `w_offsets[f+m]`，导致差分 `cmd[f+m] - cmd[f]` 多出一个伪腕部速度项 `w_offsets[f+m] - w_offsets[f]`。
  3. **到达帧 Lookahead 截断（Clamp）**：接近 `arrival_frame` / `carry_arr` 时 `indices` 被截断在 `end`，导致 `windows[arr-5][10]` 停在站位处，而 `windows[arr+5][0]` 已经进入下一阶段。

### 1.2 为什么“原有确定性重放通过” ≠ “VLA 滑窗重放通过”？

- 原有确定性重放调用的是 `controller.act(windows[f])`，把整张二维包表 `(T, 11, 6, 7)` 原封不动喂回去（保留了 `m=1..10` 里的隐藏 `nav_vel` 胡萝卜），所以必然 100% 复现。
- 但上层 VLA（`λ₀-2B` / `GR00T N1.7` / `π₀.₅`）只能输出一条一维轨迹 `cmd[0..T]`（每次输出 50 步 chunk），部署推理时只能滑窗切片喂给底层：`cmd[f : f+11]`。
- **L-9 19 条全场景随机化任务实测**：
  - 实测 `||windows[f][m] - windows[f+m][0]||` 峰值达 **`3.85–4.29 cm`**；
  - 将原 19/19 通过的数据直接取第 0 帧 `cmd0 = windows[:, 0]` 做纯 1D 滑窗重放（对照组 `B0`），结果 **0/19（0%）全部失败**！剥离隐藏 `nav_vel` 胡萝卜后，PartyMimic 在行走段普遍出现 ~10–17% 步幅欠冲（桌前少走 12–14 cm，根本够不到苹果）。

### 1.3 `main` 分支（A-3）核查结论

已只读核查 `main` 分支源码，**存在完全一致的逐帧隐藏前瞻反馈问题**：
- `main:src/partymimic/evokeypoint/stabilize.py`（L303）：在 `FeasibleReference.window()` 中逐帧叠加 `0.02 * m * navigation_velocity_xy`。
- `main:src/partymimic/evokeypoint/collector.py`（L1038–1053）：A-3 搬运中以最高 `±0.38 m/s`（`m=10` 处 `±7.6 cm`）驱动 `navigation_velocity_xy` 并叠加在线 `wrist_feedback`，落盘的 `ref_window` / `sparse5_goal` 未经过纯 1D 滑窗重放验证。
- **合作者同步动作**：A-3 在导出供 VLA 微调的数据集前，务必同步增加 1D 滑窗重放验收门，并优先按下方**方案 A** 改造采集流程。

### 1.4 RoboHome (`arXiv:2611.37700`) 对标

核查 RoboHome 论文 Sec. 6.4 与 Appendix B / G 原文：
- RoboHome 动作标签是一条**单一的 50 Hz 一维参考序列** $\tau = \{a_t\}_{t=1}^T \in \mathbb{R}^{40}$，由冻结跟踪策略 $\pi_{\text{trk}}$（PartyMimic）执行；
- RoboHome **不使用逐帧隐藏前瞻反馈**，而是采用**阶段级回滚改写整条一维参考 $\tau$**：每段动作前保存仿真快照，执行后测量实际偏差 $e = \hat{h} - x^*$，超阈值则恢复快照、把指令终点改写为 $x^* - e$ 后重跑；
- 最终从初始状态做**纯开环重放（open-loop replay）**，仅当开环重放通过任务验收后才将 $\tau$ 落盘供 ACT / $\pi_{0.5}$ / GR00T N1.7 微调——因此采集期与 VLA 部署期 100% 同分布。

### 1.5 数学推导与两条工程实现方案（已在 L-9 完成实现与 19 条全测）

检查 `Sparse5Controller.act()`（`src/partymimic/evokeypoint/controller.py` L67–100）与 `DeploySparse5` 图内变换：ONNX 输入中**不包含机器人实际世界 XY 坐标**，且对输入窗口 `ref_kp` `(11, 6, 7)` 全部 6 个刚体的**整体世界 XY 刚体平移完全不变**，其内部 `goal` 仅依赖相对差分：

$$p^{\text{goal}}_{f, m, k} = H_f^\top \left(p^W_{f, m, k} - p^W_{f, 0, \text{pelvis}}\right)$$

由此得出两条完全自洽的 1D 工程路线（均已在 `src/partymimic/evokeypoint/l9/collector.py` 实现，支持 `--mode {online,plan_a,plan_b}`）：

#### 方案 A（强烈推荐，RoboHome 同构，19/19 = 100% 通过且耗时更低）
- **核心机制**：彻底关闭在线逐帧反馈（`nav_vel = 0`, `w_offsets = 0`）与段末 lookahead 截断；在基础 WalkingIK 解完平衡步态后，对步行段 `[a, b]` 用 `_apply_rigid_ff_shift` 沿路径进度 $s(t) \in [0, 1]$ 对全部 6 个刚体和 `ik_state[:, :2]` 施加**纯开环刚体 XY 速度前馈平移** $s(t)\cdot \Delta_{\text{extra}}$（`b` 帧之后保持恒定 $+\Delta_{\text{extra}}$ 无回跳）：
  - **为什么不用固定步数拉长步幅或强行增步**：实测发现固定步数拉伸步态（+18%）会超出 `DeploySparse5` 负重舒适步幅引发偏航漂移（`0.1° -> 7.7°`）；而增步会缩短单步步长触发负重小步长死区反而走得更短；刚体 XY 速度前馈则保持 29 个关节角 100% 原样、零步态畸变、零脚滑、MuJoCo FK 误差 `< 7e-16 m`。
- **解耦回滚（Rollback）**：仅当某步行段未达标或误差超过死区（`4.5 cm / 5.5 cm`）时，按牛顿步长更新该段开环前馈向量 $\Delta_{\text{extra}} \leftarrow \Delta_{\text{extra}} - 2.1 e_{\text{arr}}$；仅当步行已达标但抓取偏位时，调用 `_apply_wrist_compensation` 离线修补 `working_target` 腕部轨迹。
- **纯 1D 滑窗验收门**：每轮直接用 `_replay_sliding_window_1d` 切片 `cmd_seq[min(f + arange(11), T - 1)]` 纯开环重放，并通过 `_fk_certificate_1d`、任务谓词、`deterministic == True` 与 200 Hz 双脚互撞力 `<= 1.0 N` 才允许入库。
- **额外加速红利**：因无需构造每轮 4 次的 `BimanualFeasibleReference`（6 刚体雅可比 + 35×35 求解），且缓存基础 IK，**方案 A 反比在线/方案 B 更快**。

#### 方案 B（对照/零改在线采集器兜底方案）
- **核心机制**：保留在线反馈采集，额外记录每帧 `nav_vel[t]`，利用平移不变性做时间累积积分：

  $$\text{cmd}_{\text{int}}[t] = W[t, 0] + \sum_{\tau=0}^{t-1} 0.02\, v_{\text{nav}}(\tau)$$

  - **`B1`（全程 1D 积分）**：导出单一序列 `cmd_int[0..T]` 做纯 1D 滑窗重放（`reconstruct_plan_b_1d`），全程累计偏移可达 `20–110 cm`。
  - **`B2`（VLA 分块局部积分，推荐若采用方案 B）**：落盘 `cmd0 = W[:, 0]` + `cmd.nav_vel_w`（每帧仅 8 字节），DataLoader 切 50 步训练块 $[t_n, t_n+49]$ 时从块起点归零局部积分，每块起点贴合实测位姿无全局漂移：

    $$p^{W,\text{chunk}}_{t_n+j, k} = p^{W,\text{cmd0}}_{t_n+j, k} + \sum_{\tau=t_n}^{t_n+j-1} 0.02\, v_{\text{nav}}(\tau)$$

- **`w_offsets` 实测影响**：在 18 条安全桌距场景上，在线 `w_offsets` 峰值为 `4.1–5.7 cm`，10 步变化量为 `2.4–3.3 cm`（`ep2_nom_raw` 撞桌时飙升至 `7.86 / 5.79 cm`）。只积分 `nav_vel` 可把成功率从 `0/19` 拉升至 `17–18/19`，但剩余 `1–2/19` 失败正是 `w_offsets` 10 步伪速度漂移造成的结构性上限（无法在 1D 序列中无损消去）。

### 1.6 L-9 全部 19 条全场景随机化任务实测汇总（6 进程并行）

| 方案 / 模式 | 19 条通过率 | 18 条安全桌距 | 1D 滑窗一致 | 200Hz 脚撞峰值 | `carry_roll` | 19 条墙钟耗时 | 单条均值 / 中位数 | 失败项 |
|---|---:|---:|:---:|---:|---:|---:|---:|---|
| 原在线 `online`（二维包 `W[f]`） | 19/19 (100%) | 18/18 (100%) | 否 | `0.0 N` | `1.2°–2.0°` | — | — | 无 |
| 对照 `B0`（直接取 `W[:,0]` 滑窗） | **0/19 (0%)** | **0/18 (0%)** | 是 | `0.0 N` | — | — | — | 全部 19 条（欠走 10–17%） |
| 方案 B（原在线 `stand_nav=True`）— `B1` | 17/19 (89.5%) | 17/18 (94.4%) | 是 | `0.0 N` | — | `129.1 s` | — | `ep2_nom_raw`, `ep2_full_s301` |
| 方案 B（原在线 `stand_nav=True`）— `B2` | 18/19 (94.7%) | 18/18 (100%) | chunk 内 1D | `0.0 N` | — | 同上 | — | `ep2_nom_raw` |
| 方案 B（`stand_nav=False`）— `B1` / `B2` | 17/19 (89.5%) | 16/18 (88.9%) | 是 | `0.0 N` | — | `109.7 s` | `30.2 s` / `29.0 s` | `ep1_tbl_far_yaw`, `ep2_full_s306` |
| **方案 A（纯 1D 开环刚体前馈）** | **19/19 (100%)** | **18/18 (100%)** | **完全 1D 开环** | **`0.0 N`** | **`1.0°–2.1°`** | **`105.7 s`** | **`26.4 s` / `22.3 s`** | **无（15 条首轮过，3 条 2 轮，1 条 3 轮）** |

> 结论：**强烈推荐全线采用方案 A（`--mode plan_a`）作为统一数据采集默认范式**——100% 纯 1D 开环一致、零 DataLoader 额外积分逻辑、零全局漂移、更高通过率（19/19）、更低采集耗时（105.7 s）。

---

## 二、Commit `1cbc65a` 及蓝图对接的 6 项关键工程待优化清单

供合作者在同步推进 A-3 数据采集、统一 Parquet 导出器与上层 VLA（`λ₀-2B` / `GR00T`）训练对接时逐条核查落实：

### 1. 【P0】`cmd.ref_kp_pose_w` 真实口径与“滑窗重放验收门”
- **现状隐患**：蓝图假定存在单一 1D 序列 `cmd.ref_kp_pose_w[0..T]` 使得第 `t` 步喂给 PartyMimic 的 11 帧窗口恰好等于 `cmd.ref_kp_pose_w[t : t+11]`；但 `1cbc65a` 的 A-3/L-9 在线采集期存在 `windows[f][m] != windows[f+m][0]` 且确定性重放未验 1D 滑窗。
- **落实要求**：
  - 采集侧切换到**方案 A**（优先，L-9 已落地 `--mode plan_a`；A-3 需同步迁移），将经纯 1D 滑窗开环重放验收通过的单一 FK 认证序列直接写入 `cmd.ref_kp_pose_w`；
  - 若旧数据复用**方案 B**，必须明确落盘 `cmd.ref_kp_pose_w[f] = windows[f][0]` + `cmd.nav_vel_w[f]`，并过 `B2` 分块滑窗重放门。
  - **入库铁律**：所有入库轨迹必须通过与模块 2 VLA 推理切片方式 100% 一致的 **Sliding-Window Replay Check** + FK 证书 + 200 Hz 足间力 `<= 1.0 N`。

### 2. 【P1】跨块轻量混合窗宽从 `3–5` 帧放宽至 `6–10` 帧（并加脚高下界保护）
- **实测依据**：L-9 到达桌前实测表明，哪怕仅 `4 cm` 的参考步进错位，若在 `1–3` 帧内过急衔接，PartyMimic 膝/肩关节会瞬间打出 `3.6°/tick` 冲击并诱发全身晃动；拉宽为五次样条柔顺混合后立刻降至 `0.44°/tick`。
- **落实要求**：
  - 在同步无 RTC 执行的跨块拼接处，将混合窗设为可配置的 **`6–10` 帧（120–200 ms）五次/余弦 + SLERP 混合**；
  - 对解码后的双踝高度施加轻量下界保护（`ankle_z >= 0.032 m`），防止 VLA 偶发预测穿地触发急刹。

### 3. 【P1】原始落盘 `obs.proprio` 补存关节速度与基座速度（几乎零开销）
- **现状隐患**：原蓝图仅落盘 34D（`29 q + 2 hand + 3 proj_grav`），不含关节速度 $\dot{q}$、基座角速度 $\omega_b$ 或线速度 $v_b$；在行走急停、抱篮防晃与模块 3 State-Fork 滑倒前摇检测时，单帧位置无法区分“静止站立”和“正以 `0.4 m/s` 前冲/后仰”。
- **落实要求**：
  - 原始 Parquet 直接一并落盘 `obs.qvel (29)`、`obs.base_ang_vel_b (3)`、`obs.base_lin_vel_b (3)`，以及 `obs.hand_q`、`meta.task_prompt`、`meta.stage_id`（每条轨迹仅增加几十 KB）；
  - DataLoader 侧按需切出 34D 喂给 VLM 文本离散通道，并可选择将速度并入连续 `action_encoders["6"]` 分支。

### 4. 【P1】`DeploySparse5` ONNX 接口细节与 WorldModel 权重留存
- **核查事实**（见 `src/partymimic/evokeypoint/controller.py`）：
  - `sparse5.onnx` 内部已完成世界系 `(11, 6, 7)` 到 `510D goal / 27D kp_err / 6D rel` 的转换；从 VLA 53D 动作还原为 `(11, 6, 7)` 喂给 ONNX 时，**必须给被丢弃的 `head_pos`（`ref[:, 1, :3]`）填充有限值**（例如 `ref[:, 1, :3] = ref[:, 0, :3]`），否则会触发 `controller.py:69` 的 `np.isfinite(ref).all()` 断言失败；
  - `sparse5.onnx` 仅导出策略头，不含 WorldModel 与 Critic。若模块 2 启用 Best-of-N 物理安全盾，底层训练后需保留完整 `.pt` 权重；并且 Best-of-N 采样 `N=4–8` 块时必须显式**复用 1 次 VLM 前向的 KV Cache**，仅批量跑 170M 的 `LayerwiseActionExpert`，避免 2B VLM 重复推理 8 次拖垮单卡（4070 SUPER）延迟。

### 5. 【P1】`λ₀-2B` 双路状态注入对齐预训练 VLM 文本状态通道顺序
- **风险点**：保留 `discrete_vlm` 文本离散状态的同时打通连续 `action_encoders["6"]` 在 `--freeze_vlm` 阶段很有价值，但必须核查 `lambda0-midtrain-100k` 预训练时离散状态文本的精确维度、关节顺序与分位数归一化（例如原版是否使用 14D Dex3 手指而非 2D 夹爪）。若通道错位，冻结 VLM 会将其读成噪声。
- **落实要求**：在阶段 A 先做一个轻量对照消融（`discrete_vlm` 严格对齐原布局 + 连续状态 vs. 仅连续状态注入动作专家），确认收益后再锁定训练配置。

### 6. 【P2】仿真采数轻量视觉/相机外参随机化（DR）与相机尺寸确认
- **相机分辨率确认**：当前 A-3（`scene.py`）和 L-9（`l9/scene.py`）头戴相机均已与 HUMANO 对齐为 **`640 × 360`（16:9，`fovy=77.55°`，`fovx=110.0°`，俯角 `47.6°`）**，相比 `640 × 480` 可直接节省 27%–52% 视觉 token 与显存，建议保持该尺寸落盘。
- **轻量视觉 DR**：当前地板、桌面、光源方向与相机外参完全固定。批量采集 150–200 条轨迹前，建议在统一数据导出器中加入低成本视觉 DR（灯光方向/亮度微扰、桌面/地面颜色微扰、头戴相机外参 `±1 cm, ±1.5°` 微扰），降低仿真域过拟合与未来 Sim-to-Real 落差。

---

## 三、复现与验证命令（L-9）

```bash
# 1. 运行 L-9 方案 A（推荐，纯 1D 开环 + 1D 滑窗验收门）
MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m partymimic.evokeypoint.l9.collector \
  --episode 2 --seed 301 --randomize-scene --mode plan_a \
  --out results/humano_l9/demo_plan_a_s301

# 2. 运行 L-9 方案 B（nav_vel 累积积分对照，支持 --no-standing-nav-vel）
MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m partymimic.evokeypoint.l9.collector \
  --episode 2 --seed 301 --randomize-scene --mode plan_b --no-standing-nav-vel \
  --out results/humano_l9/demo_plan_b_s301

# 3. 回归单测（L-9 13 项 + A-3 73 项）
MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_l9*.py' -v
MPLCONFIGDIR=/tmp/mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m unittest discover -s tests -p 'test_a3*.py' -v
```
