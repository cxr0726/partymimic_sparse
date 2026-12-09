# PartyMimic L-9 与 VLA 数据采集交接

本交接以 `codex-dev` 的现行 Plan A 为采集入口，第五节记录 31 布局的复现方法，第七节定义 λ₀ 动作和同步观测。第一至四节保留 `agy-dev` 的 `1cbc65a` 与旧在线窗口对照，供迁移旧归档及检查 `main` 的 A-3 采集器。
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

### 1.5 数学推导与两条工程实现方案


在深入排查时，我顺手把 `DeploySparse5`（`ik.py`）的输入公式做了一步线性代数推导，并且已经在 L-9 上验证跑通了：

`DeploySparse5` 算 `goal` 时用的是差分：

$$\mathbf{p}^{\text{goal}}_{f,m,k} = H_f^\top \left(\mathbf{p}^{W}_{f,m,k} - \mathbf{p}^{W}_{f,0,\text{pelvis}}\right)$$

而 `kp_err` 和 `rel` 也完全不依赖 `ref[0, pelvis]` 的绝对世界 XY 位置（只看相对位姿和朝向）！因此，想把 `nav_vel` 变成一条严格自洽的一维序列，绝不能简单加常数提前量（差分会抵消），而是要对 `nav_vel` 做时间累积积分：

$$\text{cmd}_{\text{int}}[t] = \mathbf{W}[t, 0] + \sum_{\tau=0}^{t-1} 0.02\,\mathbf{v}_{\text{nav}}(\tau)$$

这样任意切片差分 $\text{cmd}_{\text{int}}[f + m] - \text{cmd}_{\text{int}}[f] \approx (\mathbf{W}[f + m, 0] - \mathbf{W}[f, 0]) + 0.02\,m\,\mathbf{v}_{\text{nav}}(f)$，与原闭环包一阶等价！

* **我刚在 `ep2_full_s301` 上实测验证了这个公式：把累积积分后的纯一维序列 `cmd_int[f : f+11]` 喂给 `Sparse5Controller` 做纯开环滑窗重放——立刻从失败逆转为成功（`basket_ok=True, apple_ok=True, hold=26, apple_lift=0.281 m`）！**

基于此，工程上你有两种非常干净的具体实现方案（推荐 **方案 A 为主、方案 B 作兜底/对照**）：

### 方案 A 的设计起点：用离线补偿生成一维参考

1. **行走段去掉逐帧 `nav_vel` 胡萝卜，改为 RoboHome 式目标补偿：**
   * 在 `approach` 与 `carry_walk` 阶段，把 `nav_vel` 设为 `0`（或仅在第 0 轮快速摸底测量到达欠冲量 $e_{\text{arr}} = p_{\text{actual}}(\text{arr}) - p_{\text{goal}}$，例如实测少走 `10` cm）；
   * 回滚重试时，直接把规划器的目标站位/步幅前推 $p_{\text{goal}} \leftarrow p_{\text{goal}} - \alpha e_{\text{arr}}$，重新规划一条干净的一维行走轨 `feasible`；
2. **操纵段把 `wrist_fb` 烘焙进一维轨迹 `working_target`（而非在线叠加）：**
   * 原本 L-9/A-3 就已有跨轮回滚 `_apply_wrist_compensation`；在最后一轮（最终导出轮）直接把已收敛的 `wrist_fb` 曲线平滑叠加到 `working_target` 上再解一次 `WalkingIK`，得到单一一维 FK 认证轨迹 `cmd_seq`（shape `(T, 6, 7)`）；
3. **Sliding-Window Replay 验收门（入库唯一标准）：**
   * 恢复初始快照 `scene.restore(initial_state)`，彻底关闭 `nav_vel` 和 `wrist_fb`，严格按 VLA 部署方式滑窗切片 `cmd_seq[min(f + arange(11), T - 1)]` 从头到尾开环重放一遍；
   * 仅当此纯滑窗开环重放通过所有任务谓词、FK 证书与 200 Hz 足间力审计时，才将 `cmd.ref_kp_pose_w = cmd_seq` 写入 Parquet 数据集！
   * **优点**：完全不需要改 DataLoader 逻辑，一条轨迹就是标准的一维世界系 6 关键点参考，VLA 训练标签与推理切片 100% 零偏差，且不会出现累计 `cum_xy` 漂移。

### 方案 B 的设计起点：积分原在线归档

* **若希望保留现有采集器里的在线 `nav_vel`（只需在静止操纵段把 `nav_vel` 置 0，避免站立时无谓积分）：**
  1. 落盘时除 `cmd.ref_kp_pose_w[f] = windows[f][0]` 外，多存一列 `cmd.nav_vel_w[f]`（`(T, 2)` float32，每帧仅 8 字节）；
  2. DataLoader 切任意 50 步训练块 $[t_n, t_n + 49]$ 时，从该块起点 $t_n$ 重新归零做局部积分（$j = 0 \dots 49$）：

     $$\mathbf{p}^{W,\text{chunk}}_{t_n+j,k} = \mathbf{p}^{W,\text{cmd0}}_{t_n+j,k} + \sum_{\tau=t_n}^{t_n+j-1} 0.02\,\mathbf{v}_{\text{nav}}(\tau)$$

     这样每块起点 $j = 0$ 严格贴合实测机器人（不会累积到 1 米外），块内 50 帧（1 秒）自然带上 `PartyMimic` 所需的 10-15% 行走速度提前量；
  3. 采集验收门模拟 VLA 分块执行（每 $T_{\text{exec}} = 15$ 步切一块上述局部积分块喂给 `DeploySparse5`）验证通过后入库。



---

## 二、Commit `1cbc65a` 及蓝图对接的 6 项关键工程待优化清单

供合作者在同步推进 A-3 数据采集、统一 Parquet 导出器与上层 VLA（`λ₀-2B` / `GR00T`）训练对接时逐条核查落实：

### 1. 【P0】`cmd.ref_kp_pose_w` 真实口径与“滑窗重放验收门”
- **现状隐患**：蓝图假定存在单一 1D 序列 `cmd.ref_kp_pose_w[0..T]` 使得第 `t` 步喂给 PartyMimic 的 11 帧窗口恰好等于 `cmd.ref_kp_pose_w[t : t+11]`；但 `1cbc65a` 的 A-3/L-9 在线采集期存在 `windows[f][m] != windows[f+m][0]` 且确定性重放未验 1D 滑窗。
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
- **相机分辨率**。A-3 和 L-9 现有头戴画面均为 **`640 × 360`（16:9，`fovy=77.55°`、`fovx=110.0°`、俯角 `47.6°`）**，采用此尺寸统一落盘。
- **轻量视觉 DR**：当前地板、桌面、光源方向与相机外参完全固定。批量采集 150–200 条轨迹前，建议在统一数据导出器中加入低成本视觉 DR（灯光方向/亮度微扰、桌面/地面颜色微扰、头戴相机外参 `±1 cm, ±1.5°` 微扰），降低仿真域过拟合与未来 Sim-to-Real 落差。

---


## 三、L-9 数据接口与固定面板

`codex-dev` 的 L-9 面板由原 19 个布局和扩展 12 个布局构成，均复用两条源示范。原组含 8 个联合随机化布局，扩展组再扩大机器人起点、桌子、篮子和苹果的布局变化。第五节给出现行采集和全量复现命令。[原组清单](../manifests/humano_l9_module1_validation.json) · [扩展组清单](../manifests/humano_l9_extended_validation.json)

通过裸整轨的采集会写出 `reference_1d.npz`，包含 50 Hz 世界系六点 `cmd_ref_kp_pose_w`、双手命令、FK 见证和同拍实测骨盆。训练入口读取带有现行动作契约与双时域通过标记的归档。整条参考为 `(T, 6, 7)`，每个控制拍只取当前和未来 10 拍，序列末端重复最后一帧。控制器继续读取实时本体状态。当前 NPZ 是参考轨迹与复验产物，完整训练集还需同步第一人称 RGB、本体状态、语言和布局元数据。[采集入口](../src/partymimic/evokeypoint/l9/collector.py) · [动作分块入口](../src/partymimic/evokeypoint/vla_chunk.py)

## 四、旧在线归档的迁移对照

原 19 个布局的在线回放为 19/19。直接取 `cmd0` 的纯滑窗为 0/19，累积导航速度积分后为 17/19。对拒收例增加离线腕拟合后为 18/19，再加入桌前和对象相对腕补偿达到 19/19。这条路径用于复用旧在线归档。`cmd0` 已包含当拍腕反馈，迁移时直接使用其当前腕位。需复现时用 `--modes plan_b --archive-root PATH/plan_b_online`，归档含场景、初态、时钟、`cmd0`、导航速度和 ONNX 指纹。[一维滑窗与导航积分](../src/partymimic/evokeypoint/l9/replay.py) · [腕部拟合](../src/partymimic/evokeypoint/l9/distill.py)

## 五、现行 Plan A 的采集、补步和验收

1. **规划到篮和到桌。** 以对象坐标系中的原站位和随机化后的真实布局生成足步、摆动和支撑时序。第一轮纯回放测得的欠走和腕部残差，只用于下一轮重算规划或离线预补偿。验收对照原物理站位。篮前默认 8 cm，桌前 10 cm，两处同时检查偏航。桌前步幅还受到前脚与桌边的净空约束。
2. **补步从实测双支撑开始。** 篮前恢复后重新执行抓篮。桌前先试短补步和整轨验收。短补步无法完成任务时，可以从冻结轨迹接续至多两段实测补步。每段都保留完整 10 拍前瞻后重放取样，最终回放必须复现落脚姿态。桌前 6 cm 用于挑选有余量的候选，正式判据为 10 cm。第一次落脚已经合规时保留它，供第二步不安全或未改善时使用。
3. **站稳后重建操作。** 用最新实测姿态和独立操作模板重解放篮，双脚固定在落点，骨盆和躯干的水平运动限在支撑脚附近。篮子放稳后依据实测篮位、苹果和机器人姿态重解抓取及投递。腕部残差只在抓放事件附近做限幅的离线修正。遇到仅出现在抓后起抬的擦桌，尝试 5 mm 抬腕候选，并从初态复验。
4. **站立交接对齐指令原点，起摆接续上一拍足位。** 篮前和桌前均用实测双脚建设物理系站姿，以双踝中点把 IK 解接回原指令坐标，尾段共用固定 XY 偏移。物体与腕的几何仍在物理世界系计算。持篮步态转入摆动时，以前一拍求解出的足位和朝向作为摆动初值，将相对名义起点的偏差用五次曲线衰减至原规划落点。关节见证和六点指令仍由同一次全身 IK 与 FK 生成。
5. **每条参考从同一初态验收。** 全轨用冻结的一维滑窗重放并验证任务、FK、确定性和 200 Hz 双脚互碰。启用 `--vla-check` 时同时验证真值动作的 50/15 和 50/20，有条件的篮前放宽和双补步操作重建候选额外要求三种回放机器人触桌峰值 ≤1 N。默认先从 8 cm 篮前门限运行，只有整轨或双时域未通过且存在 `(8, 10]` cm 篮前到站失败时，才以 10 cm 从初态生成备选，并按同一物理与分块门验收。正式归档用报告中的 `basket_arrival_fallback` 追溯。

[采集与验收](../src/partymimic/evokeypoint/l9/collector.py) · [桌前补步与操作重解](../src/partymimic/evokeypoint/l9/docking.py)

### 31 布局复现

在 PartyMimic 根目录，使用已安装项目依赖的 `.venv`、`data/humano_l9` 和 `results/humano_a3/sparse5.onnx`。输出子目录由验证器新建。下面合并仓库中的两个固定清单。要复用本轮的调度顺序，`--manifest` 可改为 [本轮清单](../results/humano_l9/plan_a_current_31_20261209/manifest.json)。

```bash
RUN=results/humano_l9/plan_a_recheck
mkdir -p "$RUN"
.venv/bin/python - "$RUN/manifest.json" <<'PYTHON'
import json
import sys
from pathlib import Path

manifests = (
    Path("manifests/humano_l9_module1_validation.json"),
    Path("manifests/humano_l9_extended_validation.json"),
)
cases = [case for manifest in manifests for case in json.loads(manifest.read_text())]
assert len({case["case"] for case in cases}) == len(cases) == 31
Path(sys.argv[1]).write_text(json.dumps(cases, indent=2) + "\n")
PYTHON
MUJOCO_GL=disable .venv/bin/python -u tools/data/validate_humano_l9.py \
  --manifest "$RUN/manifest.json" --modes plan_a --workers 6 --timeout 1200 \
  --local-recovery --vla-check --foot-audit --save-rejected-reference \
  --out "$RUN/run"
```

省略 `--basket-arrival-tol-m` 使用正式策略的 8 cm 默认值和有条件的 10 cm 备选。传 `--basket-arrival-tol-m 0.08` 可以隔离严格 8 cm 的诊断。逐例结果见 `report.json`、`foot_frames.csv.gz` 和 `reference_1d.npz`，批次耗时与逐模式通过率见 `summary.json`。[验证入口](../tools/data/validate_humano_l9.py)

### 全量复跑发现的三个回归

2026-12-09 用 6 个环境重跑和上一轮逐配置相同的 31 个布局。首轮整轨 30/31，50/15 为 29/31，50/20 为 28/31。30 条生成了冻结轨迹的布局在所有已执行回放中的触桌和足间力均为 0 N。[全量首轮汇总](../results/humano_l9/plan_a_current_31_20261209/run/summary.json)

- `ep2_full_s304` 在本轮第 2 个规划候选、桌前重解尾段第 304 帧达到 OSQP 迭代上限。可行性检查找到满足约束的解，继续同一罚参数跑 30,000 步仍停在相同残差。两次求解达到上限后重设 ADMM 罚参数，在原约束和容差下收敛。首轮退出发生在冻结参考生成之前。视频比较上轮通过档与求解恢复后的回放。[QP 诊断](../results/humano_l9/plan_a_current_31_20261209/regression/s304_probe/qp_diagnosis.json) · [同屏回放](../results/humano_l9/plan_a_current_31_20261209/regression/ep2_full_s304_old_vs_solver_recovery.mp4)
- `ep1_moderate_02` 整轨持稳 22 拍，两种分块均为 0 拍。分块回放放篮后篮子沿世界 X 多移约 1.76 cm，苹果初次接触篮沿时的篮局部位置也越出有效开口，随后停在篮沿或滚出。[50/15 逐帧对照](../results/humano_l9/plan_a_current_31_20261209/regression/ep1_moderate_02_oracle_old_vs_regressed.mp4)
- `ep2_moderate_03` 整轨和 50/15 持稳 20、25 拍，50/20 仍能抓起苹果，但苹果与外沿接触后向外滚落。两例的分块姿态编解码检查均通过。首个只通过整轨的短补步候选会提前结束搜索，现行流程先验两种分块再接纳候选，失败时回到原有的候选搜索。[50/20 逐帧对照](../results/humano_l9/plan_a_current_31_20261209/regression/ep2_moderate_03_oracle_old_vs_regressed.mp4)

`s304` 重试后在默认 8 cm 篮前门限通过，桌前误差 5.43 cm，两个分块持稳 37、36 拍。启用接纳前分块检查后，`ep1_moderate_02` 选中另一段实测短补步，桌前误差 2.78 cm，两种分块持稳 19、29 拍。`ep2_moderate_03` 采用实测落脚后重建操作，桌前误差 2.10 cm，两种分块持稳 24、26 拍。最终结果由首轮的 28 个合格布局和这三次定向复验组成。31 个布局均使用默认 8 cm，未选用 10 cm 备选。31 条归档共 36,094 个有效命令帧，已抽查首、中、尾起点的 `50×53` 块和有效帧掩码。[验收清单](../results/humano_l9/plan_a_current_31_20261209/verified/summary.json) · [导出契约核验](../results/humano_l9/plan_a_current_31_20261209/export_contract_audit.json) · [ep1 的 50/15 修复前后](../results/humano_l9/plan_a_current_31_20261209/regression/ep1_moderate_02_oracle_failure_vs_fixed.mp4) · [ep2 的 50/20 修复前后](../results/humano_l9/plan_a_current_31_20261209/regression/ep2_moderate_03_oracle_failure_vs_fixed.mp4)

### 已验证的交接修复

旧版名义到桌后，`ep2_stress_03` 的参考双踝半秒内移动约 43–44 cm，`ep2_moderate_02` 8 cm 旧回放移动约 29–31 cm，两例实测脚都曾卸重。冻结指令坐标和重建操作接缝后，两例在默认篮前门限通过整轨与两种分块。第二次落脚后半秒内每只实际脚移动小于 0.5 mm。两例录像使用同一固定相机，橙色是原始世界系指令 FK。[逐帧诊断](../results/humano_l9/plan_a_table_handoff_audit/old_seam_evidence.png) · [stress_03 对照](../results/humano_l9/plan_a_stress03_fresh_operation/ep2_stress_03_official_table_handoff_comparison.mp4) · [moderate_02 对照](../results/humano_l9/plan_a_table_handoff_audit/ep2_moderate_02_8cm_two_steps_success_comparison.mp4)

### `1fbc853` 基线中其他相位的参考运动

篮前旧有的站姿对齐最多移动下半身 5.5 cm，约半秒内平滑完成，抓篮腕仍锁在世界物体目标。`ep2_moderate_02` 的 3.48–3.98 s 中，参考双踝各移动 5.5 cm，实测双踝均小于 0.03 cm。持篮起步时，该布局第 521→522 帧的左踝参考单拍移动 13.31 cm，右踝约移动 0.005 cm，骨盆移动 0.46 cm。支撑脚转摆动时，IK 解除此前的脚位锁定并追向有偏差的摆踝模板。此事件在上一轮同布局的默认 8 cm 候选中可逐帧复现。实际已卸重的左脚在这一拍移动约 0.99 cm，右脚保持承重。短片保留世界坐标和 50 Hz 的相邻帧。[半速参考与实测对照](../results/humano_l9/plan_a_current_31_20261209/regression/ep2_moderate_02_reference_residuals.mp4)

操作全段另有一个实测异常。`ep1_full_s402` 到桌后半秒实测双踝稳定，投递前伸时第 952–954 帧右脚卸重并重新落脚。右踝相对到桌落点最大位移从旧版的 0.61 cm 增至 5.87 cm。这几拍的右踝参考基本固定，左脚承重约 258–290 N，事件附近没有触桌或机器人碰篮。该布局三种回放仍完成任务。[旧新逐帧对照](../results/humano_l9/plan_a_current_31_20261209/regression/ep1_full_s402_late_foot_old_new.mp4)

### 起摆和篮前交接的定向复验

`ep2_moderate_02` 的旧第 521→522 帧，名义左踝仅移动 0.24 cm，IK 解除锁足后却突然追向离上一拍 FK 足位约 13.54 cm 的目标。起摆重锚定加篮前站姿对齐后，对应左脚起摆在第 507→508 帧，左踝指令平移由 13.31 降到 0.125 cm，旋转变化由 6.58° 降到 0.029°。到篮后半秒内两踝参考最大位移由 5.50 cm 降到约 1.73 cm，实测两脚均小于 0.02 cm。两版持篮步态的出脚次序有变化，视频按阶段和相同侧的脚对齐。[按原始世界坐标渲染的前后对照](../results/humano_l9/plan_a_swing_stability_20261209/videos/plan_a_stability_before_after.mp4)

`s402` 的 200 Hz 逐帧复验显示，旧版双脚在苹果抬起前已主要靠各自后端约 1 cm 的脚跟带支撑。右脚在第 951 帧末至 954 帧初连续 55 ms 无地面载荷，压力中心迅速左移。右足卸重在整轨、50/15、50/20 的同一个物理时刻复现，且当时仍握着苹果。只改起摆时，晚段仍会重新落脚。加入篮前实测站姿对齐后，三种回放对应窗口的最低右脚载荷均超过 164 N（200 Hz），右踝全操作范围的最大位移由 5.87 cm 降到 0.29 cm。`s402` 的到桌误差由 2.71 增至 9.59 cm，距 10 cm 门限约 4.1 mm。更新后站位仍需结合支撑与任务一起评价。[重心与接触逐帧数据](../results/humano_l9/plan_a_swing_stability_20261209/forensics/s402_centroidal_summary.json)

首次定向重生成 `ep2_moderate_02`、`ep1_full_s402`、`ep2_full_s301/304/306` 和 `ep2_stress_03`。整轨、50/15、50/20 分别为 **6/6**，三种回放触桌和双脚互碰均为 0 N，全部采用默认 8 cm 篮前门限。六例持篮起摆时的参考单踝最大单拍位移由旧版范围 5.38–13.31 cm 降到新版 0.080–0.277 cm。六条参考和实测骨盆在后续 31 例全量复跑中逐元素复现。[定向复验](../results/humano_l9/plan_a_swing_stability_20261209/swing_and_pickup/run/summary.json) · [补充回归](../results/humano_l9/plan_a_swing_stability_20261209/swing_and_pickup/holdouts/summary.json) · [全量复现证据](../results/humano_l9/plan_a_swing_stability_full31_20261209/targeted_archive_equivalence.json)

### `d6da4de` 全量复验与站位余量

起摆按支撑掩码从锁定切换到摆动时触发。篮前站姿对齐按到篮交接触发，根据实测脚的 XY 和偏航建立平地支撑，骨盆与躯干随实测和名义双踝中点之差重解，物体和腕的任务坐标留在场景中。交接处把新的物理 IK 解通过固定 XY 平移接回指令原点，站姿与尺度均由回放和规划产生。应用范围是 L-9 平地 `plan_a` 的各布局，代码按状态和相位统一执行。[篮前交接代码](../src/partymimic/evokeypoint/l9/collector.py) · [起摆重锚定代码](../src/partymimic/evokeypoint/ik.py)

六并发从初态直接跑完 31 个固定布局，整轨、50/15、50/20、FK 和确定性复验均 **31/31**。31 条的篮前 XY 门限均为 **8 cm**，自动 10 cm 备选触发 0 次。双脚互碰均为 0 N。按报告的 50 Hz 采样，三种回放触桌均为 0 N 的有 30/31，≤1 N 的有 31/31。[全量摘要](../results/humano_l9/plan_a_swing_stability_full31_20261209/run/summary.json) · [逐例任务对比](../results/humano_l9/plan_a_swing_stability_full31_20261209/regression/comparison.csv)

| 31 例逐拍指标 | `1fbc853` | `d6da4de` |
| --- | ---: | ---: |
| 持篮转摆动的单踝指令 XY 最大步进 P90 / 最大 | 7.97 / 13.31 cm | 0.37 / 1.41 cm |
| 单踝指令在全轨 ≥5 cm 的拍数 / 布局数 | 16 / 12 | 0 / 0 |
| 到篮后半秒指令双踝中点位移 P90 / 最大 | 5.50 / 5.50 cm | 0.010 / 0.011 cm |
| 到篮后半秒实测单踝最大位移 | 0.080 cm | 0.080 cm |
| 到桌后半秒实测单踝位移 P90 / 最大 | 0.088 / 0.178 cm | 0.102 / 1.072 cm |
| 桌前整段实测单踝位移 P90 / 最大 | 0.604 / 5.871 cm | 0.503 / 1.511 cm |
| 桌前单脚低于 20 N 连续至少 40 ms 的布局数（50 Hz 采样） | 1 | 0 |
| 桌前单脚低于 1 N 的布局数（50 Hz 采样） | 1 | 0 |

中点位移反映两脚的共同平移，单脚参考还可随站姿几何变化。当前篮前个别参考踝半秒内移动最多 2.15 cm。最大起摆残差在 `ep1_stress_03` 第 733→734 帧，支撑期的位置权重切到摆动期后，整身 IK 的软约束解允许右踝参考变化 1.41 cm，同拍实测右踝移动约 0.005 cm。全轨最大单拍 4.74 cm 发生在 `ep2_apple_far` 的摆动中段。[逐例踝位与承重](../results/humano_l9/plan_a_swing_stability_full31_20261209/kinematics_paired_by_layout.csv) · [事件定义与逐帧数据](../results/humano_l9/plan_a_swing_stability_full31_20261209/kinematics_paired_summary.json)

| 布局 | 到篮 XY 误差旧 → 新 | 到桌 XY 误差旧 → 新 | 新版篮前 / 桌前最小余量 |
| --- | ---: | ---: | ---: |
| `ep2_moderate_02` | 0.498 → 7.892 cm | 5.510 → 8.965 cm | 1.08 / 10.35 mm |
| `ep1_full_s402` | 2.472 → 7.826 cm | 2.708 → 9.588 cm | 1.74 / 4.12 mm |

余量取整轨、50/15、50/20 的最小值，使用采集器构造的原始目标和同一初态逐帧测量。两例的站位半径余量均比旧版小，`s402` 的三种回放仍复现定向试验中更稳定的支撑。[三种回放的精确余量](../results/humano_l9/plan_a_swing_stability_full31_20261209/analysis/near_boundary_exact_replay_margins.csv)

- `ep1_stress_03` 的桌前整段实测右踝最大位移从 0.483 增至 1.511 cm。第 798 帧右脚仍有 23.71 N 承重，足底切速达到 33.40 cm/s，第 799 帧已偏移约 1 cm。第 811 帧的单拍 19.84 N 之前已发生主要滑移，该拍前后的两帧只移动 0.043 cm。三种回放均完成任务，触桌为 0 N。[承重滑移对照](../results/humano_l9/plan_a_swing_stability_full31_20261209/videos/ep1_stress_03_desk_ankle_drift_old_new.mp4)
- `ep1_moderate_01` 第 880 帧的右中指近节触桌，50 Hz 峰值整轨与两种分块分别为 0.748、0.747、0.747 N。200 Hz 裸整轨复查，两版同一指节均有瞬态接触，峰值由 4.683 降至 2.355 N。当前实测腕升高 4.93 mm，约 3.63° 的腕朝向变化令该指节相对腕下降 6.18 mm，手部外廓因而在控制帧进入桌面接触范围。[手部触桌对照](../results/humano_l9/plan_a_swing_stability_full31_20261209/regression/ep1_moderate_01_finger_table_contact_before_after.mp4) · [接触帧与子步诊断](../results/humano_l9/plan_a_swing_stability_full31_20261209/regression/ep1_moderate_01_table_contact/event.json)

### `1fbc853` 到桌滑移与全轨平移审计

起点取各版最终到桌帧，已执行的补步在此之前。每个布局取两脚中位移较大的脚，再汇总跨布局的 P90 和最坏值。单位为 cm。旧版从初态逐拍重放，实测骨盆与归档逐元素一致。

| 到桌后的踝平面位移 | 上轮 P90 / 最大 | 当前 P90 / 最大 |
| --- | ---: | ---: |
| 0.50 s 内指令 | 15.39 / 44.16 | 1.60 / 2.01 |
| 0.50 s 内实测 | 0.57 / 20.97 | 0.088 / 0.178 |
| 1.00 s 内实测 | 0.81 / 20.97 | 0.100 / 0.178 |

只看上轮已经通过双时域的 30 例，0.50 s 实测 P90 从 0.47 降至 0.089 cm，1.00 s 从 0.58 降至 0.10 cm。两个窗口中均无布局退化超过 0.1 cm。到放篮时实测最大位移为 0.178 cm。完整操作的实测 P90 为 0.60 cm，最大值 5.87 cm 来自上述 `s402` 卸重重落脚。放篮阶段连续承重至少 80 N 的踝平面速度，逐例 P90 的中位数从 0.55 降至 0.15 cm/s。[逐例脚踝与接触数据](../results/humano_l9/plan_a_current_31_20261209/desk_ankles_and_reference_events.csv) · [配对滑移图](../results/humano_l9/plan_a_current_31_20261209/desk_ankle_paired.png)

扫描每 20 ms 的六点 XY。以各点沿共有方向投影至少为中位位移的 70%，且各点残差不高于该中位位移的 50% 作为共同平移判据，新 31 例没有满足判据的单拍整体移动。双脚低位同向的半秒窗口中，旧最大 43.40 cm，当前最大 5.50 cm，新版超过 5 cm 的八个窗口都位于篮前对齐。另有 12 个布局出现摆动开始时单踝单拍至少 5 cm 的参考边缘，数值最大的例子见上段。[全轨扫描](../results/humano_l9/plan_a_current_31_20261209/desk_ankles_and_reference_events.json) · [单踝跳变明细](../results/humano_l9/plan_a_current_31_20261209/single_ankle_command_edges.json)

## 六、Plan A 与刚体前馈对照及采集选择

| 31 个固定布局 | 整轨 | 50/15 | 50/20 | 三种均通过且触桌 ≤1 N |
| --- | ---: | ---: | ---: | ---: |
| 上轮 `plan_a` | 30/31 | 30/31 | 30/31 | 27/31 |
| `plan_a_rigid --dock-first` | 31/31 | 31/31 | 30/31 | 23/31 |
| `1fbc853` 首次六并发复验 | 30/31 | 29/31 | 28/31 | 28/31 |
| `1fbc853` 首轮合格结果及三次定向复验 | 31/31 | 31/31 | 31/31 | 31/31 |
| `d6da4de` 同一次六并发全量回归 | **31/31** | **31/31** | **31/31** | **31/31** |

`1fbc853` 合并验收的 31 条在三种回放中触桌和足间接触峰值均为 0 N。`d6da4de` 全量回归在第五节记录了唯一的 50 Hz 触桌样本及脚踝滑移差异。两版 31 条均通过 FK 和确定性复验。[历史汇总](../results/humano_l9/plan_a_selective_fallback_31/summary.json) · [`1fbc853` 逐例数据](../results/humano_l9/plan_a_current_31_20261209/paired/final/per_layout_tracking_and_timing.csv) · [`d6da4de` 逐例数据](../results/humano_l9/plan_a_swing_stability_full31_20261209/analysis/per_layout_timing_and_tracking.csv)

| 三种方法共同通过双时域的 29 个布局 | `1fbc853` | 早期 `plan_a` | `plan_a_rigid` |
| --- | ---: | ---: | ---: |
| 持篮 49 拍的骨盆 XY 位移向量误差 | 4.58 cm | 4.69 cm | 12.59 cm |
| 到桌操作的指令与实测世界骨盆 XY 距离 | 19.94 cm | 21.19 cm | 45.09 cm |
| 到桌操作消去固定 XY 偏置后的骨盆 XY 误差 | 3.21 cm | 3.83 cm | 3.50 cm |
| 指令轨迹的仿真时长中位数 | 22.34 s | 20.90 s | 20.02 s |

持篮指标在每条轨迹的持篮区间比较指令与实测的 0.98 s 位移向量，先取逐例 P90，再跨布局取中位数。到桌操作范围从最终站位到任务结束。原始世界差取逐例中位数，消偏后用各自在该范围的 XY 差中位向量作常量，取残差的逐例 P90。`d6da4de` 相对 `1fbc853` 的同布局 31 例，持篮误差为 4.64 → 4.69 cm，原始世界到桌差为 20.88 → 23.88 cm，去掉各自常量后的桌前误差为 3.100 → 3.103 cm。[历史三方配对指标](../results/humano_l9/plan_a_current_31_20261209/paired/final/paired_tracking_and_timing.json) · [两版成对数据](../results/humano_l9/plan_a_swing_stability_full31_20261209/analysis/timing_and_tracking.json)

后续 VLA 数据优先使用 `plan_a --local-recovery --vla-check`。该方法调整可执行的站位与足步，再以实测站姿重建操作段。刚体 A 在步行段按名义路径距离逐渐增加公共 XY 前馈，依然作为覆盖对照。固定 XY 会被第七节的块锚定消去，随时间改变的前馈保留在 50 拍动作目标中。因此需要一起比较短时位移、实际站姿和物体交互。世界坐标中的参考与实测差也单列，供检查位置偏置的来源。分块重放评估的是用真值预测时的物理与接口一致性，实际 VLA 的学习与闭环表现需要训练对照。

用 `--modes plan_a_rigid --dock-first --vla-check` 可复现刚体基线。若跨版本采集同一布局，保留来源和阶段恢复记录，训练和验证按布局、源示范分组。[刚体基线归档](../results/humano_l9/plan_a_dock_first_panel/summary.json)

## 七、v2.4 数据与训练契约

### 块锚定和命令队列

DataLoader 直接使用 [蓝图 §1.2 的混合锚定](../EvoKeypoint_VLA_BlueprintA_v2_4_Handoff.md)。整块一并减去块首**指令**骨盆 XY，用**实测**骨盆偏航换基，保留世界 Z。历史公共平移抵消，块内的变化保留。保留原始命令和实测观测，任意合法时间点都能取块。标签中的首帧物理 XY 恒为零。

已有启动指令时，首块可直接以其骨盆 XY 建队列，离线可用原始第一帧命令。后续块使用旧队列同一控制拍的指令骨盆 XY。反归一化后，将预测首帧骨盆 XY 残差作为一个公共平移消去，再混合重叠区。首发若缺少已有命令，可用实测 XY 启动。局部预测只提供相对位移。用开局指令代替实测 XY 后，三条代表布局均通过 50/15 与 50/20。换块时对旧、新局部系传输前缀，位置同时修正原点和航向，旋转只换航向。Oracle 验证真值参考的传输，独立预测的接缝与真机时延需单测。[动作接口](../src/partymimic/evokeypoint/vla_chunk.py) · [Oracle 调度](../src/partymimic/evokeypoint/l9/vla_check.py)

### λ₀ 归一化与相机口径

此前在刚体 Plan A 的 30 条双时域合格参考上检查了全部 30,809 个合法起点。首帧骨盆 XY 全为零，逐时间槽估计会得到首槽零跨度。汇总 1,503,700 个有效动作行后，X 的 `q01/q99` 为 [−0.10160, 0.38411] m，Y 为 [−0.12205, 0.11438] m，53 通道均有非零跨度。以上是全量审计，训练时应先按整条轨迹或布局划分，只用训练集有效行拟合共享的 53 个通道统计。

OpenLambda 分位缩放的分母包含 $10^{-6}$，精确恒零通道也可有限地归一化和反归一化。近零跨度仍会放大残差，适配时应保留常量或近常量尺度兜底。在真实物理单位反归一化后再执行首帧 XY 归零。适配器要用当前观测构造 $j=0$ 标签，保留尾部有效帧掩码。上游通用 Parquet handler 默认从下一帧取动作，重复尾帧时也沿用其帧掩码。Sparse5 适配应显式从当前拍取样，并将填充行标为无效。原始训练采集统一为 `640 × 360` 第一人称 RGB。现有 A-3/L-9 回放已使用这一尺寸。完整 λ₀ 接入仍需 53D 适配及同步 RGB、本体状态和任务元数据。[OpenLambda 分位统计](https://github.com/LambdaHumanoid/openlambda/blob/091cee9d9c6bd6daaa88dee72e38113405454cd1/src/openlambda/data/release_data.py#L23-L44) · [Parquet handler](https://github.com/LambdaHumanoid/openlambda/blob/091cee9d9c6bd6daaa88dee72e38113405454cd1/src/openlambda/data/domain_handler/parquet_episode.py#L133-L169)

### 刚体前馈的形状与 35% 复核

对 30 条双时域合格轨迹重跑临时插桩，指令、手部、FK 见证及实测骨盆数组均与归档逐元素相同。对每个非零前馈段，以平移前名义 IK 骨盆 XY 的累计弧长 $L_{\rm walk}$ 作分母，前馈终值的 XY 模长作分子。三个补步案例统计被采用的原段，插入的短步本身无新刚体前馈。

| 核查项 | 结果 |
|---|---:|
| 非零前馈段匹配显式五次时间斜坡 | 0/49 |
| 幅值比超过 35% 的步行段 | 16/49（空手 6/19，持篮 10/30） |
| 硬筛后保留的双时域合格轨迹 | 18/30（原组 16/19，扩展组 2/11） |
| 空手、持篮各自最大幅值比 | 47.08%、51.96% |

当前按名义弧长增长，段尾保持常量。与显式时间五次曲线 $S(u)=10u^3-15u^4+6u^5$ 的最大逐点偏差为归一化进度的 7.9–23.3 个百分点。缺少显式 $C^2$ 保证与实测轨迹失稳是两个独立判断。持篮前馈幅值比和持续承重踝水平速度 P90 的 Spearman 相关为 0.225，踝速度只作滑移代理。本机逐例结果见 [前馈审计](../results/humano_l9/plan_a_ramp_audit/forward_ramp_audit.json)。

六个布局共做 12 次重生成对照，覆盖显式时间五次斜坡、35% 限幅及二者组合，全部通过整轨、FK、确定性和双时域回放。仅限幅时，`ep2_tbl_L_yaw` 到桌误差由 7.38 cm 增至 9.67 cm，前馈比例最高的 `ep1_stress_03` 由 4.97 cm 增至 8.95 cm。`ep2_full_s303` 记录到的机器人触桌峰值从 2.77 N 增至 3.71 N。采用五次斜坡后，持续承重踝速度代理有升有降。35% 作为诊断标记，显式 $C^2$ 可继续作为生成候选。入库仍通过既有物理及双时域回放门。[本机配对重放](../results/humano_l9/plan_a_ramp_cap_probe/summary.json) · [补充试验](../results/humano_l9/plan_a_ramp_cap_probe/additional_high_ratio_cases.json)

### 单条数据耗时

| 实测批次 | 单条完整子进程均值 / 中位数 | 批次墙钟 |
| --- | ---: | ---: |
| `d6da4de` 31/31，6 个环境 | 206.20 / 192.09 s | 1260.86 s |
| `1fbc853` 首轮 31 例，6 个环境 | 195.99 / 173.27 s | 1145.19 s |
| `1fbc853` 经三例复验后的 31 条合格记录 | 207.79 / 183.86 s | 首轮与独立复验的汇总 |
| 历史 `plan_a_rigid --dock-first`，同 31 个布局、6 个环境 | 71.41 / 70.03 s | 435.29 s |

当前单布局子进程耗时的 P90 为 388.25 s，范围 29.66–568.25 s。六环境的实际吞吐约每 40.67 s 一条合格参考。单条墙钟包含初始化、候选搜索、整轨与分块回放、足部审计和落盘。仿真动作本身平均 23.28 s，中位 22.22 s。批次关闭视频渲染，计时范围截至参考和审计数据落盘。[本轮完整时间与吞吐](../results/humano_l9/plan_a_swing_stability_full31_20261209/analysis/timing_and_tracking.json) · [起摆修复前首轮逐例墙钟](../results/humano_l9/plan_a_current_31_20261209/run/summary.json) · [起摆修复前复验统计](../results/humano_l9/plan_a_current_31_20261209/verified/summary.json)

同布局记录中，`d6da4de` 的整轨候选尝试共 202 次，带 `--dock-first` 的刚体版为 41 次，实测补步候选的完整审计分别为 178 和 17 次。`plan_a` 在站位、步态或腕部补偿改变时重建时序并作废基础 IK 缓存。`plan_a_rigid` 单独调整导航前馈时复用基础 IK，把随名义路程变化的 XY 平移写入既有六点和浮动根见证。刚体版的相位重解与腕部修正仍会做 IK，`--dock-first` 还能提前接纳通过复验的补步。其平均动作长度 20.96 s，与当前 23.28 s 的差距小于候选搜索的耗时差距。两轮均开启分块验收，`d6da4de` 另外开启了逐帧足部审计，历史刚体时间适合比较实测总耗时，暂未单独测得各项目的耗时。[采集器的候选与缓存逻辑](../src/partymimic/evokeypoint/l9/collector.py) · [同布局刚体归档](../results/humano_l9/plan_a_dock_first_panel/summary.json)
