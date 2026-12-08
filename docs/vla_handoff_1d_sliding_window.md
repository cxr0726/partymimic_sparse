# PartyMimic × VLA 数据采集交接与关键工程优化清单（基于 `1cbc65a`）

> **适用范围**：`agy-dev`（L-9 独立子包已落地验证）及 `main`（A-3 主线待同步排查与改造）  
> **参考基线**：commit `1cbc65a`（L-9 5 阶段稀疏关键帧 + C2 柔顺衔接 + Blueprint v2.3）、`main` 分支 A-3 采集器  
> **核心结论**：当前在线反馈采集器存在**逐帧隐藏前瞻反馈（`windows[f][m] != windows[f+m][0]`）**，若直接取 `windows[:, 0]` 喂给 VLA 做纯 1D 滑窗重放，L-9 19 条任务通过率会从 **19/19 骤降至 0/19**。本文档给出根因推导、RoboHome (`arXiv:2611.37700`) 对标、推荐修改方案A/B，以及面向合作者的 6 项工程优化清单。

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

### 方案 A（最干净、与 RoboHome 完全同构，强烈推荐）：把补偿“烘焙”进单一一维参考，采集末轮跑纯开环（`nav_vel=0, wrist_fb=0`）

1. **行走段去掉逐帧 `nav_vel` 胡萝卜，改为 RoboHome 式目标补偿：**
   * 在 `approach` 与 `carry_walk` 阶段，把 `nav_vel` 设为 `0`（或仅在第 0 轮快速摸底测量到达欠冲量 $e_{\text{arr}} = p_{\text{actual}}(\text{arr}) - p_{\text{goal}}$，例如实测少走 `10` cm）；
   * 回滚重试时，直接把规划器的目标站位/步幅前推 $p_{\text{goal}} \leftarrow p_{\text{goal}} - \alpha e_{\text{arr}}$，重新规划一条干净的一维行走轨 `feasible`；
2. **操纵段把 `wrist_fb` 烘焙进一维轨迹 `working_target`（而非在线叠加）：**
   * 原本 L-9/A-3 就已有跨轮回滚 `_apply_wrist_compensation`；在最后一轮（最终导出轮）直接把已收敛的 `wrist_fb` 曲线平滑叠加到 `working_target` 上再解一次 `WalkingIK`，得到单一一维 FK 认证轨迹 `cmd_seq`（shape `(T, 6, 7)`）；
3. **Sliding-Window Replay 验收门（入库唯一标准）：**
   * 恢复初始快照 `scene.restore(initial_state)`，彻底关闭 `nav_vel` 和 `wrist_fb`，严格按 VLA 部署方式滑窗切片 `cmd_seq[min(f + arange(11), T - 1)]` 从头到尾开环重放一遍；
   * 仅当此纯滑窗开环重放通过所有任务谓词、FK 证书与 200 Hz 足间力审计时，才将 `cmd.ref_kp_pose_w = cmd_seq` 写入 Parquet 数据集！
   * **优点**：完全不需要改 DataLoader 逻辑，一条轨迹就是标准的一维世界系 6 关键点参考，VLA 训练标签与推理切片 100% 零偏差，且不会出现累计 `cum_xy` 漂移。

### 方案 B（零改采集器、保留现有高通过率）：落盘 `cmd0 + nav_vel` 并在 DataLoader 内按块局部积分 + 分块滑窗验收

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
- **相机分辨率确认**：当前 A-3（`scene.py`）和 L-9（`l9/scene.py`）头戴相机均已与 HUMANO 对齐为 **`640 × 360`（16:9，`fovy=77.55°`，`fovx=110.0°`，俯角 `47.6°`）**，相比 `640 × 480` 可直接节省 27%–52% 视觉 token 与显存，建议保持该尺寸落盘。
- **轻量视觉 DR**：当前地板、桌面、光源方向与相机外参完全固定。批量采集 150–200 条轨迹前，建议在统一数据导出器中加入低成本视觉 DR（灯光方向/亮度微扰、桌面/地面颜色微扰、头戴相机外参 `±1 cm, ±1.5°` 微扰），降低仿真域过拟合与未来 Sim-to-Real 落差。

---

