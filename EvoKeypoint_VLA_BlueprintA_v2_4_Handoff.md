# `EvoKeypoint-VLA`（瘦身版蓝图 A v2.4）技术方案与工程交接文档

> **文档用途**：本文件汇总了前期多轮深度调研、源码核查与架构讨论的核心结论，可直接作为独立上下文提供给其他对话窗口或编程智能体（Coding Agent）用于代码原型开发与实验推进。
> **v2.4 采集与执行契约**。L-9 采集优先使用 `plan_a`，以实测站位重规划足步和操作，并把腕部修正写入单一 50 Hz 指令参考。`plan_a_rigid` 保留作步行刚体前馈对照。入库执行整轨 1D 滑窗与 Oracle 50/15、50/20 两种分块验收。[L-9 现行采集与验收](docs/vla_handoff_1d_sliding_window.md#五现行-plan-a-的采集补步和验收)。标签使用块首指令骨盆 XY、实测骨盆偏航和世界 Z。首块可以直接使用已有启动指令的骨盆 XY，后续块从旧队列同一控制拍续接。
> **相机与时钟**。仿真头部相机统一按 `640 × 360`（16:9）落盘。动作块为 `50 步 @ 50 Hz × 53D`。MVP 关闭 RTC（`"rtc": false` / `--no-rtc`；直接调用 engine 时设 `--rtc_max_delay 0`），同步执行每块前 15–20 步。异步真机相机与 RTC 留到二期。
> **v2.2 既有基础**：① 首选 **`λ₀-2B`（`lambda0-midtrain-100k`）**（次选对照 `GR00T N1.7-3B`）与双路状态注入；② 面向 **2–4× 48 GB RTX 4090 训练 + 本机 RTX 4070 SUPER 12 GB 推理调试** 的两阶段单/多任务训练配方与参数冻结策略；③ **50 Hz 世界系原始数据落盘契约** 与 `PartyMimic sparse5`（10 帧骨盆偏航系）精确 $\mathrm{SE}(3)$ 转换规范。
> **目标平台**：Unitree G1（29-DoF 全身 + 双手简化 1-DoF 协同开合）｜**训练算力**：2–4× RTX 4090 (48 GB)｜**本机推理调试**：RTX 4070 SUPER (12 GB)｜**仿真引擎**：纯 MuJoCo（`mjlab` / MuJoCo 3.3+）｜**底层控制器**：[`Roboparty/PartyMimic`](https://github.com/Roboparty/PartyMimic)（`--interface sparse5`）

---

## 0. 核心前提与 `PartyMimic sparse5` 源码核查契约

在开始任何代码编写前，以下 4 条来自 `Roboparty/PartyMimic` 一手源码核查的硬事实必须严格遵守：

1. **5 点关键点精确接口（核自 `src/partymimic/motion.py` & `tools/export_deploy_onnx.py` `DeploySparse5`）**
   - 单帧参考维度：`SPARSE5_FRAME = 9 + 6 + 4 × 9 = 51`，底层 `goal` 将未来 10 帧（$f+1 \dots f+10$）均表达在**当前参考帧 $f$ 的骨盆偏航系 `yaw_mat(root_R[f])`** 下：
     - **Pelvis（9D）**：位置 3D + 旋转 6D
     - **Head / `torso_link`（6D）**：旋转 6D（注：`sparse5` 的 `goal` 与 `kp_err` 均不使用 Head 位置）
     - **左腕、右腕、左踝、右踝（4 × 9D = 36D）**：各自位置 3D + 旋转 6D
   - 控制频率与前瞻窗口：**50 Hz**，每步输入当前及未来共 **11 帧**关键点（$f \dots f+10$，算出 510D `goal`），同时策略观测中包含 **27D `SPARSE5_ERR`（`kp_err`）** 与 **6D `rel`（`R_robot^T @ R_ref(f)`）**。
   - **VLA 联合动作空间（`50 步 @ 50 Hz × 53D`）**：每帧 `51D sparse5` + `2D 手部 1-DoF 协同开合`（对齐 `LocoMan` / `RoboHome` 的闭链/平行夹爪简化），**整个 50 帧块统一表达在预测时刻 $t_n$ 冻结的重力对齐水平混合锚定系 $\mathcal{F}_{t_n}$（`cmd_pelvis_xy + meas_yaw`）下**，再经 3 步精确 $\mathrm{SE}(3)$ 转换送入 50 Hz `DeploySparse5`（详见 1.2.2 节）。

2. **开源训练脚本边界与负载机制（2026-12-03 commit `6b71c95` 最新核查）**
   - `train.py` **现已全量开源**：`--interface sparse5`、`--terrain`、`--wrist_payload 2.0`、`--act_lag 1,4`、`--kp_skip`、`--kp_aux`、`--init`、`--dr_torsion`，以及最新开源的 **`--grip`（`src/partymimic/grip.py`）与内置 3D 负载估计器 `pi.est`（`load_est = [F/50N, N/50N, v_rel]`）**。
   - **关键区分与选型结论（详见 4.1 节源码剖析）**：
     - `--wrist_payload 2.0`（**默认开启**）：在左右手腕刚体上各自独立附加 $[0, 2.0]\text{ kg}$ 隐式质量，**完美匹配常规单手/双手夹爪抓取任务**且零额外训练时长；
     - `--grip`（默认关闭）：专门建模**两掌间距 22–80 cm 隔空对挤、纯靠掌心摩擦抱起 0.2–6 kg 无抓手大重物**的虚拟弹簧-库仑摩擦模型（需额外 3×30k 步 / ~10 小时微调）。**针对常规抓取与移动操作，训练时不需要开启 `--grip`**；未来若遇无提手重箱（>2 kg）滑脱，可随时通过 `--init <base_ckpt> --grip`（内置 `grip_surgery()` 无损拓宽权重）热升级。
     - 仿真阶段（数据合成、IMPEL 接触打标、State-Fork 失败检测）依然**直接读取 MuJoCo Ground-Truth 接触力与相对切向滑移速度 $v_{\text{slip}}$**（零估计噪声）。

3. **`PartyMimic` 副产物 `WorldModel` 的能力边界（核自 `src/partymimic/networks.py`）**
   - 该 `WorldModel` 仅预测**机器人本体**在帧局部坐标系下的状态增量（外加可选 4 模式足底接触混合），**完全不包含任何物体位姿、接触反力、桌面支撑或铰接家具动力学**。
   - 因此它**绝对不能**用于接触操作任务的梯度反传优化（见 1.2 节），但极适合做推理期零梯度的本体平衡安全过滤。

4. **底层训练物理一致性**
   - `PartyMimic` 原生训练于 `mjlab>=1.6.0`（MuJoCo-Warp GPU 并行，29-DoF G1，`dt=0.005`、`implicitfast`、`pyramidal` 摩擦锥）。因此我们的原型仿真必须坚持 **MuJoCo 端到端一致**，避开 Isaac Lab / PhysX 的 Sim-to-Sim 动力学落差。

---

## 1. 瘦身版蓝图 A v2.4（`EvoKeypoint-VLA`）完整方法论

> 在保留顶会级创新辨识度的前提下，剔除高风险低收益模块（如 DiffGR00T WM 梯度反传），划分为 **MVP 核心闭环**、**Phase-2/3 冲顶加分项** 与 **第 5 节后续可选扩展（FUSE + P1/P2 工程优化）**。

```text
[模块 1：对象中心原子技能获取 + 物理闭环数据引擎]
  [阶段 A · 离线一次性预处理，每技能只跑 1 次 ──► 落盘静态 skills/<name>.json]
    ├─ 主线 S1：HUMANO / HumanoidMimicGen 1–3 条示范 ──► Step 1–3（FK切段 + 局部系 + 事件锚点 & SE(3) RDP 提纯）
    ├─ 备用 S2：T3 脚踏桶 / T4 跨障 / 已知铰接轴 ──► 纯几何解析参数化生成
    └─ 兜底 S3：[极少数异形] Viser 手标（HuScale 原版）
       │
  [阶段 B · 仿真批量合成：读取静态 skills/*.json，不再执行关键帧提纯]
       ▼
  Step 4：新场景随机化 + 行走原语 (W1/W2) 到站位 + 非接触关键帧微扰增广
       │
       ▼
  [二期可选] 感知门控 (HITCH: 不可见自动插 Scan)  ◄── MVP 框架搭建期暂不启用（Bypass），直接进下一步
       │
       ▼
  Step 5：50 Hz 五次多项式/SLERP 插值 + 约束浮动基 WB-IK (mink / HITCH) ──► 世界系 6 关键点参考 + 2D Hand
       │
       ▼
  Step 6：【P0 方案 A】纯 1D 开环足步重规划与腕部离线补偿 (禁用逐帧隐藏前瞻反馈)
       │   ├─► 通过 P0 双验收门 (① 整轨 1D 滑窗重放 ② Oracle Chunked-VLA 闭环) ──► 50 Hz 世界系 W 落盘
       │   └─► [可选 Phase-2] 回滚失败/成功配对 + 毫米级微扰 ──► AAPT VLM 预训练
       ▼
[模块 2：执行对齐策略、精确坐标桥接与推理安全盾]  ◄── [阶段 C · 部署控制：纯视觉 VLA -> PartyMimic，S1/WB-IK 零在线开销]
  VLA (首选 λ₀-2B [lambda0-midtrain-100k] / 次选对照 GR00T N1.7-3B + 双路状态注入 + IMPEL 6 点先验)
    • 输出契约：50 步 @ 50 Hz × 53D 块表达在混合锚定系 F_{t_n}（cmd_pelvis_xy 原点 + meas_pelvis_yaw 偏航 + 世界 Z 真值 + 6D 旋转）
    • 训练配方：阶段 A 单任务 --freeze_vlm 快跑 → 阶段 B 5–8 任务联合 (freeze_steps 后 vlm_lr_coef=0.1)
               MVP 期关闭 RTC (--no-rtc / --rtc_max_delay 0)，仅保留一/二阶时序平滑正则（RTC 留作二期/真机升级）
    • 推理期：MVP 仿真采用无 RTC 同步串行执行前 15–20 步 + 第 0 帧 XY 归零 + 队列 XY 续接混合，经 3 步 SE(3) 喂入 50 Hz DeploySparse5
             + 零梯度 Best-of-N 物理安全盾 (冻结 PartyMimic WorldModel + Critic, 1–2 ms)
             [二期/真机可选：Ψ₀ Test-Time VJP RTC 或 HuScale 跨块传输，按旧队列和实测偏航换基]
       │
       ▼
[模块 3：在线 State-Fork 恢复与闭环后训练]
  部署监测失败 t_f ──► MuJoCo Ring-Buffer State-Fork (原地/微回退)
                   ──► 查表读取静态 skills/*.json + 实时物体位姿重解 WB-IK 自救 + Jump-Free C^1 边界粘合
                   ──► 纠错集 D_corr + 原始失败集 D_f
                   ──► Phase 1: Sim-OPD (RAPID, 切回 --freeze_vlm, ρ=0.3 防遗忘)
                   ──► Phase 2: AFIL 负向失败排斥头 (DAG-VLA 双流匹配头)
                   ──► Phase 3 (可选): Chunk-Level IQL + AWR (真实 MuJoCo 接触奖励)
                   ──► [后续可选演进见 §5]: FUSE (OmniReset 多阶段重置缓存 + AlphaNIST SGS 边界采样)
```

### 1.1 模块 1：对象中心原子技能与物理闭环数据引擎

#### (1) 对象中心原子技能获取与组合流水线（S1 主线 + S2 备用 + S3 兜底）

- **离线 vs. 在线运行边界（重要架构澄清）**：

| 运行阶段 | 执行内容 | 是否运行关键帧提纯（Step 1–3） | 耗时与定位 |
| :--- | :--- | :--- | :--- |
| **阶段 A：离线技能提取** | 运行 S1 的 Step 1–3（或 S2 解析脚本），导出静态 `skills/<name>.json` | **✅ 是（唯一执行时机）** | 每类原子技能**离线只跑 1 次**（几秒完成）；完成后原始 HUMANO Parquet 与 SONIC 轨迹彻底退场 |
| **阶段 B：仿真数据合成 & State-Fork 自救** | 读取静态 `skills/*.json`，执行 Step 4–6（矩阵左乘实时物体位姿 $T^W_{o_m}$ + 插值 + 50 Hz WB-IK + 状态回滚） | **❌ 否** | 仿真中并行批量运行成百上千次；State-Fork 自救时也是直接查表重乘偏移后的 $T^W_{o_m}(t_f)$ |
| **阶段 C：VLA 策略部署控制** | 头部 RGB + 本体状态 → `EvoKeypoint-VLA` 输出 53D 动作块 → 冻结 `PartyMimic` 50 Hz 跟踪 | **❌ 否（整个 S1 与 WB-IK 完全退出）** | 推理期**零 S1 / 零关键帧库开销** |

- **统一静态技能文件 Schema（承袭 `HuScale arXiv:2611.36260`）**：
  - 无论技能来自 S1、S2 还是 S3，全部落盘为同一套极轻量静态 JSON（每技能约几 KB），世界系变换公式为 $K^{W,\text{ref}}_{i,t} = T^W_{o_m, t}\, K^{o_m,\text{ref}}_{i,t}$：
    ```json
    {
      "skill_name": "pick_ground_box",
      "source_type": "S1_hum_distill",          // "S1_hum_distill" | "S2_procedural" | "S3_viser"
      "anchor_frame_mode": "object_init",       // "object_init"(抓取) | "target_container"(放置) | "furniture_base"(抽屉/柜门)
      "target_object": "cardbox_a1",
      "active_arms": ["left", "right"],
      "active_foot": null,                      // T3 踩踏板时为 "right" 或 "left"
      "approach_stand_in_obj": {"xy": [-0.48, 0.0], "yaw": 0.0, "xy_tol": 0.05, "yaw_tol_deg": 8.0},
      "interp_mode": "quintic_slerp",           // 铰接旋转门可设为 "hinge_arc" 并附 hinge_axis / theta_range
      "keyframes": [
        {
          "idx": 0, "event": "pre_grasp",       // "start"|"pre_grasp"|"contact_close"|"lift"|"rdp_clearance"|"retreat"|"end"
          "T_ee_in_obj": {"left": [x,y,z, qw,qx,qy,qz], "right": [x,y,z, qw,qx,qy,qz]},
          "hand_cmd": [0.0, 0.0],               // 0=全开, 1=全闭
          "pelvis_z": 0.56,                     // 附带屈膝高度先验（null 表示默认站姿）
          "foot_target_in_obj": null,           // 踩踏板等脚部技能非空
          "dt_to_next": 0.45                    // 到下一关键帧原始时长（秒），Step 4 可随机缩放
        }
      ]
    }
    ```
  - 对 90% 的移动操作技能，**无需使用 `ATLAS`（`arXiv:2611.39194`）的单视频 GVHMR 提取**；仅在需要单膝跪地、大跨步等高敏捷特殊起手姿态时，才可选用单视频提取 1 个关键帧模板作为 IK 的初始参考姿态（Prior）。

- **主线 S1：`HUMANO` / `HumanoidMimicGen` 1-Shot 提纯与批量泛化流水线（建议实现方法）**
  - **数据核验**：`Symbiosis-Robotics/HUMANO/docs/data/format.md` 确认每条 Parquet 均保存完整 MuJoCo `sim.qpos`（`sim.nq`）、`sim.qvel`、`sim.robot_qpos`（50D）、`teleop.*_hand_joints`（7D×2）与 200 Hz `trajectory_physics_path`；`NVlabs/humanoidmimicgen` 同样保存完整仿真状态。仅需 **1–3 条**源示范即可反推出完全**控制器无关**的对象中心稀疏关键帧（覆盖 `T1`、`T2`、`T5` 及 `HUMANO` 全套任务）。
  - **Step 1（离线）：MuJoCo FK 回放与动静自动切段**
    - *读取与对齐*：读取 1–3 条 Parquet 的 `sim.qpos` 与 `teleop.*_hand_joints`（若来自 200 Hz 物理轨，按步长 4 降采样至 50 Hz）。
    - *无步进 FK 回放*：加载对应任务 MuJoCo XML，逐帧赋值 `data.qpos[:] = qpos[t]` 后调用 `mujoco.mj_forward(model, data)`（不步进动力学，毫秒级完成），直接提取每帧：骨盆位姿 $T^W_{\text{pelvis}}(t)$、双腕/双踝位姿 $T^W_{\text{wrist}, L/R}(t), T^W_{\text{ankle}, L/R}(t)$、场景全部可交互物体/铰接子连杆位姿 $T^W_o(t)$、归一化手部开合度 $g_{L/R}(t) \in [0,1]$（7D 手指关节均角归一化）、MuJoCo `data.contact` + `mj_contactForce` 算出的手–物体接触法向力 $F_{\text{hand}, o}(t)$，以及铰接关节速度 $\dot{q}_{\text{art}}(t)$。
    - *双阈值滞回动静切段（Hysteresis Segmentation）*：对骨盆平面线速度 $v_{xy}(t)=\|\dot{p}_{\text{pelvis},xy}(t)\|_2$ 与偏航角速度 $|\omega_z(t)|$ 做 0.2 s 滑动均值平滑。当 $v_{xy}<0.05\text{ m/s}$ 且 $|\omega_z|<0.12\text{ rad/s}$ 持续 $\ge 0.3\text{ s}$ 时切入 **Manipulation（静止操纵段）**；当 $v_{xy}>0.10\text{ m/s}$ 或 $|\omega_z|>0.25\text{ rad/s}$ 持续 $\ge 0.3\text{ s}$ 时切入 **Locomotion（行走段）**。剔除无手部明显运动且无接触/铰接变化的空闲静止段。
  - **Step 2（离线）：目标物体归属、锚定参考系选择与站位先验提取**
    - *目标物体 $o_m$ 判定*：对每个操纵段 $[t_0, t_1]$，优先选择在该段内发生非零接触力 $\sum_t F_{\text{hand},o}(t)>0$ 且接触帧数最多的刚体（或铰接位移 $|\Delta q_{\text{art}}|>0.05$ 对应的子连杆，如抽屉本体而非外框）；若源数据无接触力记录则退化为手腕与物体中心的最小欧氏距离 $\arg\min_o \min_t \|p^W_{\text{wrist}}(t)-p^W_o(t)\|_2$。
    - *锚定参考系选择（关键工程避坑！）*：
      - **抓取/提起段**（`anchor_frame_mode = "object_init"`）：**必须锚定在抓取前物体的初始静态位姿 $T^W_{o_m}(t_0)$**，计算
        $$T^{o_m}_{\text{ee}}(t) = \bigl(T^W_{o_m}(t_0)\bigr)^{-1}\, T^W_{\text{ee}}(t)$$
        （切忌用随手移动的实时 $T^W_{o_m}(t)$ 求逆，否则抓起后的 `Lift` 阶段相对位移会归零！）；
      - **放置段**（`"target_container"`）：锚定在目标托盘/桌面区域/货架层位姿 $T^W_{\text{target}}$；
      - **拉抽屉/开柜门段**（`"furniture_base"`）：锚定在固定家具基座系 $T^W_{\text{cabinet}}$。
    - *接近站位先验 $T^{o_m}_{\text{stand}}$*：提取操纵段起止时骨盆在选定参考系下的平面投影 $(x, y, \text{yaw})$；若有 2–3 条源示范，取各自站位中心均值及合法半径作为后续导航的可站立扇区。
  - **Step 3（离线）：关键帧提纯（Keyframe Distillation → 洗掉 SONIC 指纹，对齐 HuScale 格式）**
    - *注：`HuScale` 是正向在 Viser 从零标稀疏关键帧，没有此步；我们通过 Step 3 把 100–300 帧带 SONIC 滞后与人手抖动的稠密轨逆向提纯为 4–8 个干净稀疏关键帧。*
    - **Step 3.1 零相移轻度去抖**：对位置 $p^{o_m}_{\text{ee}}(t)$ 施加 `scipy.signal.savgol_filter`（窗长 7–9 帧即 0.14–0.18 s，3 阶）或 4 阶零相移 Butterworth（`filtfilt`，截止频率 6–8 Hz）；对旋转 $R^{o_m}_{\text{ee}}(t)$ 先映射到切空间 $\mathfrak{so}(3)$ 旋转向量做同款零相移滤波再 `exp` 回 $\mathrm{SO}(3)$，去除 1–3 cm 高频微颤且不偏移拐点相位。
    - **Step 3.2 强制物理事件锚点集 $\mathcal{I}_{\text{anchor}}$**（相邻 $< 5$ 帧的同类事件合并取峰值帧）：
      1. 段首 $t_0$ 与段尾 $t_1$；
      2. 手部开合跳变帧：$|\dot{g}(t)| > \dot{g}_{\text{th}}$ 的起止边沿（锁住闭合抓紧帧与松手释放帧）；
      3. 接触状态跃变帧：$F_{\text{hand}, o_m}(t)$ 上穿/下穿 $F_{\text{th}} \approx 1.0\text{ N}$ 的瞬间，以及物体与支撑面接触力归零的离桌瞬间；
      4. 铰接关节运动起止帧：$|\dot{q}_{\text{art}}(t)|$ 启动与停止帧；
      5. 末端低速驻点帧：$\|\mathbf{v}^{o_m}_{\text{ee}}(t)\|_2 < 0.03\text{ m/s}$ 的局部速度极小值（常对应 `Pre-grasp` 悬停对准）。
    - **Step 3.3 相邻锚点间的 $\mathrm{SE}(3)$ RDP 几何保形抽稀**：
      - 对 $\mathcal{I}_{\text{anchor}}$ 中每对相邻索引 $(a, b)$，按最小加加速度五次多项式 $s(\tau) = 10\tau^3 - 15\tau^4 + 6\tau^5$（$\tau = \frac{t-a}{b-a}$）构造直连插值曲线 $\hat{p}(t) = p(a)+s(\tau)(p(b)-p(a))$ 与 $\hat{R}(t) = \mathrm{SLERP}(R(a), R(b), s(\tau))$；
      - 计算每帧位置误差 $e_p(t)=\|p(t)-\hat{p}(t)\|_2$、旋转测地角误差 $e_R(t)=\|\log(R(t)^\top \hat{R}(t))\|_2$ 及归一化误差 $E(t)=\max(e_p(t)/\epsilon_p,\, e_R(t)/\epsilon_R)$（建议 $\epsilon_p \in [1.5, 2.5]\text{ cm},\; \epsilon_R \in [10^\circ, 15^\circ]$）；
      - 若 $\max_{t\in(a,b)} E(t) > 1$，将 $t^* = \arg\max_t E(t)$ 插入关键帧集并对 $(a,t^*)$、$(t^*,b)$ 递归细分（自动保留跨越桌沿/箱壁的越障拐点）。
    - **Step 3.4 封装质检、4–8 帧依据与强曲率例外**：
      - 打包每帧 $T^{o_m}_{\text{ee},k}$、$\Delta\tau_k=(t_{k+1}-t_k)/50$、$g_k$、屈膝高度 $z_{\text{pelvis},k}$ 与事件标签，写盘 `skills/<skill>.json`。
      - **安全下界校核（4 帧底线）**：若某抓取段仅提纯出 2–3 帧，自动沿接触帧手掌法向退回 6 cm 补插 `pre_grasp`、沿 $+z$ 抬高 6 cm 补插 `lift`，保障最小安全 4 帧骨架（`pre_grasp → contact_close → lift → retreat`），防止五次多项式直线插值撞翻物体或桌面拖行；HUMANO 静止段常含耦合子阶段 + 1–2 个 RDP 越障点，故典型落在 **4–8 帧**。
      - **强曲率例外**：对绕轴旋转柜门、倒水、擦拭等非直线连续接触，依赖 RDP 自动保留 **6–10 个弧线点**，或对 MuJoCo XML 含已知 `hinge` 轴的资产标记 `"interp_mode": "hinge_arc"` 改用极坐标圆弧解析插值。
  - **Step 4（仿真批量生成）：新场景随机化 + 站位导航 + 关键帧微扰增广**
    - 随机采样场景物体位姿 $T^W_{o_m}$ 与机器人初始位置；查静态 `skills/*.json` 算世界系目标站位 $T^W_{\text{stand}} = T^W_{o_m} T^{o_m}_{\text{stand}}$（叠加 $\pm 3\text{ cm}, \pm 5^\circ$ 站位扰动），调用 W1/W2 行走原语走到站位；
    - 仅对**非接触过渡关键帧**（`pre_grasp`、`lift`、`retreat`、`rdp_clearance`）施加 $\pm 1\text{–}3\text{ cm}$ 位置扰动、$\pm 5^\circ$ 姿态扰动及全段时长随机缩放 $\Delta\tau_k \leftarrow \gamma_k\Delta\tau_k$（$\gamma_k \sim \mathcal{U}[0.85, 1.20]$），**锁定 `contact_close` 帧精确不漂移**；再左乘 $T^W_{o_m}$ 映射至世界系（天然 $C^2$ 光滑，复现 `HumanoidMimicGen` 泛化跃升）。
  - **Step 5（仿真批量生成）：50 Hz 插值 + 约束 WB-IK → 导出 `sparse5`**
    - 按五次多项式 $s(\tau)$ + SLERP（或 `hinge_arc`）将世界系稀疏关键帧展开为 50 Hz 连续参考（连同分段手部指令 $g(t)$ 与骨盆高度 $z_{\text{pelvis}}(t)$），喂入 50 Hz 约束浮动基 WB-IK（`mink` / `HITCH ik.py`），经 FK 转换至当前帧骨盆偏航系，导出 **51D `sparse5` + 2D Hand**。
  - **Step 6（仿真批量生成）：冻结 `PartyMimic` 执行 + 方案 A 足步重规划与离线补偿 + P0 双门验收**
    - 严禁逐帧隐藏前瞻反馈（`nav_vel=0, w_offsets=0`）；步行段以实测到站误差重新规划足步，局部补步后用实测双支撑状态重建操作，交接保持固定指令 XY 坐标偏置；操纵段前 `mj_getState` 存盘 → 冻结 `PartyMimic` 闭环执行 → 在接触锚点实测误差 $\Delta p = p_{\text{actual}} - p^*$ 与任务谓词 → 超差则 `mj_setState` 回滚并按 $p_{\text{cmd}}^{(k+1)} \leftarrow p_{\text{cmd}}^{(k)} - \alpha(p_{\text{actual}}^{(k)} - p^*)$（$\alpha \in [0.6, 0.8]$）离线修补腕部参考重跑 Step 5–6（1–3 轮收敛）→ 整轨通过 **P0 双重验收门（门 ① 纯 1D 滑窗重放 + FK 证书 + 足撞 $\le 1.0\text{ N}$；门 ② Oracle Chunked-VLA 闭环通过）** 后才允许入库 $\mathcal{D}_s$（同步记录 GT 6 点接触标签）。

- **备用 S2：`T3` / `T4` 及规则铰接任务的纯几何解析参数化（Procedural Parameterization，同样离线产出 `skills/*.json`）**
  - **适用范围**：`HUMANO` / `HumanoidMimicGen` 中**没有现成示范**的任务（如双踝特色任务 **`T3 PedalBinDrop`**、**`T4 StepOverObstaclePick`**），以及 MuJoCo XML 中已明确给出 `slide`/`hinge` 轴参数的门/抽屉。
  - **实现方式**：直接读取 MuJoCo 模型几何/包围盒/铰接轴参数，用 20–50 行解析代码直接输出同一 Schema 的 `skills/<name>.json`：
    - **`T3 PedalBinDrop`**：读取 `pedal_geom` 顶面中心与行程，解析生成脚部 3 关键帧（悬于踏板上方 6 cm → 下压踩到底触发开盖 → 收脚回稳）+ 手部投物 3 关键帧（桶口上方对准 → 松手投递 → 撤离）；
    - **`T4 StepOverObstaclePick`**：读取障碍横杆 `(x_obs, y_obs, h_obs, w_obs)`，调用 `HITCH` 解析落脚点生成器规划跨栏步序（前跨落脚点 + 摆动踝净空 $h_{\text{obs}} + 8\text{ cm}$ 摆线弧 + 后跟脚跨过），跨过后直接衔接 S1/S2 抓取技能；
    - **已知铰接副解析弧线**：对 `hinge` 柜门直接按轴心与把手半径沿圆弧 $\theta \in [\theta_0, \theta_1]$ 采样，避免弦线插值别住把手。

- **兜底 S3（可选）**：仅对既无现成示范、几何又难以解析表达的极少数异形任务，使用 Viser 交互手标（`HuScale` 原版，约 7 分钟/技能）或录 1 条简短示范再走 S1 提纯。

#### (2) “50 Hz 约束 IK + 状态回滚补偿（+ 二期感知门控）”完整执行流（MVP 极简可实现，约 300 行代码）
1. **感知门控（Perception Gate，源自 `HITCH arXiv:2611.08039`）——⚠️ MVP 框架搭建期暂不启用（Bypass）**：
   - **当前阶段策略**：在框架搭建与 `T1`–`T5` 数据引擎/VLA 闭环冒烟期**暂不启用感知门控**，直接由任务状态机按接近站位先验 $T^{o_m}_{\text{stand}}$ 衔接行走与操纵，以最小化初期调试变量、加快主链路打通。
   - **二期接入方案（Phase-1.5 开关）**：待主闭环跑通后，在调用操作原子技能前开启视觉可见性检测——将目标物体 3D 包围盒投影至头部相机像素平面并做深度/光线投射遮挡校验；若目标不在视场内或可见像素占比低于阈值，自动插入 `Scan`（原地转向/低头扫视）子阶段，直至目标进入视野后才启动抓取，从而**根治长时程/大随机化场景下的视角因果混淆（Causal Confusion）**。
2. **50 Hz 约束浮动基全身 IK（基于 `mink` 或 `pink`）**：
   - **为什么必须做 IK**：`PartyMimic` 官方实验证明，直接把未经过运动学协调的目标喂给跟踪器会导致抬物成功率 0%、跌倒率 39%；加上 50 Hz 全身 IK 后，抬物成功率跃升至 92%–96%。
   - **核心约束集**：
     - 支撑脚位姿锚定（Stance-foot pinning）；
     - 29-DoF 关节限位与关节角速度上限（$\dot{q}_{\max}$）；
     - 自碰撞与膝部/躯干对桌沿防碰撞距离约束；
     - 质心（CoM）平面投影落入支撑多边形内部；
     - **姿态先验**：优先屈膝深蹲（Squat-over-Stoop）而非大幅前倾弯腰，保持头部相机视角稳定。
   - **输出转换**：IK 解出 50 Hz 无穿模关节轨迹 $(p_t, R_t, q_t)$ → 经正运动学（FK）导出**MuJoCo 世界系 $\mathcal{W}$ 下的 6 关键点参考位姿 `cmd.ref_kp_pose_w` + 2D Hand**，运行时实时切 11 帧窗口交给 `PartyMimic DeploySparse5` 计算 510D `goal` 与 27D `kp_err`。
   - **强烈推荐的底层适配**：拿到合成的 IK 与行走参考轨迹后，用 `PartyMimic --init <base_ckpt>` 在仿真中做 **5–10 分钟轻量微调**（`HITCH` 实证此举可将合成 IK 参考的跟踪成功率从 27.9% 直接拉升至 97.9%）。
3. **【P0 核心红线】纯 1D 开环足步重规划 + 腕部离线补偿 + 双重滑窗验收门（对齐 `RoboHome arXiv:2611.37700`）**：
   - **已实测踩坑（严禁逐帧隐藏前瞻反馈）**：实测表明，若采集器逐帧向 11 帧窗口的未来帧 $m=1\dots 10$ 偷加在线速度胡萝卜 `0.02 * m * nav_vel(f)`、逐帧变化的腕部 EMA 反馈 `w_offsets(f)` 或段末 lookahead 截断，会导致 `windows[f][m] != windows[f+m][0]`（峰值偏差 3.85–7.6 cm）；直接取第 0 帧做纯 1D 滑窗重放（对照组 `B0`），L-9 19 条通过率会从 **19/19 骤降至 0/19（步行欠走 10–17%）**。
   - **L-9 主采集路径 `plan_a`**：
     1. **彻底关闭在线逐帧反馈**（`nav_vel = 0`, `w_offsets = 0`）与段末 lookahead 截断，确保全轨是一条单一 50 Hz 1D 参考序列 `cmd_seq[0..T-1]`；
     2. **步行和到站**。按实测站位误差重规划到篮与到桌的足步，实测双支撑后重建操作，指令 XY 在尾段保持固定坐标偏置。按名义弧长累积 XY 的 `plan_a_rigid` 作为独立对照，显式时间斜坡及相对幅值只用于对照分析。
     3. **操纵段解耦腕部回滚补偿**：仅当步行已达标但抓取偏位（$\|\Delta p\| > 1.2\text{ cm}$ 或发生倾倒/滑落）时，回滚并按 $p_{\text{cmd}}^{(k+1)} \leftarrow p_{\text{cmd}}^{(k)} - \alpha(p_{\text{actual}}^{(k)} - p^*)$（$\alpha \in [0.6, 0.8]$）离线修补腕部参考重解 IK（1–3 轮收敛）；
     4. **【P0 双重入库验收门】（缺一不可，必须 100% 通过才允许写入 $\mathcal{D}_s$）**：
        - **验收门 ①（整轨纯 1D 滑窗开环重放门）**：从初始状态用 `cmd_seq[min(f + arange(11), T - 1)]` 纯开环滑窗重放，须同时满足任务谓词通过、FK 证书通过、`deterministic == True` 与 200 Hz 双脚互撞力 $\le 1.0\text{ N}$；
        - **验收门 ②（Oracle Chunked-VLA）**。按 **1.2(2) 节**混合锚定生成 `50×53` 块，以 $T_{\text{exec}}=15$ 和 $20$ 分别反解、续接队列、混合并喂给 `DeploySparse5`。两个时域均须通过任务谓词、双足互碰力与数值检查。Oracle 使用已知指令标签，闭环策略效果另行验证。
   - **L-9 刚体前馈基线审计**。30 条双时域合格轨迹插桩复跑后，指令、FK 见证、手部与实测骨盆数组均和归档一致。49 个非零段都按现行累计弧长增长，0/49 匹配显式五次时间斜坡 $10u^3-15u^4+6u^5$。35% 比例超标 16/49 段，硬筛只保留 18/30 条（原组 16/19，扩展组 2/11）。空手与持篮最大值分别为 47.08% 与 51.96%。六个布局上做了 12 次重新生成，覆盖显式五次斜坡、35% 限幅及组合，均通过双门。部分布局的到桌误差因限幅更接近 10 cm 门限。比例作为诊断指标，显式斜坡可作为生成候选。入库继续用两道物理验收门。[实验口径与逐例结果](docs/vla_handoff_1d_sliding_window.md#刚体前馈的形状与-35-复核)
4. **原始示范数据落盘契约（50 Hz MuJoCo 世界系 $\mathcal{W}$ Schema — 严禁在原始文件里写死单一锚定系！）**：
   - 采集落盘时全部保存为 **MuJoCo 世界系 $\mathcal{W}$** 的原始同步时间序列（Parquet + MP4），让 DataLoader 能在任意滑动起点 $t_n$ 零重采即时投影至混合锚定系 $\mathcal{F}_{t_n}$：

| 字段名 | Shape / Dtype | 坐标系 | 含义与用途（严格区分“实测偏航锚点”与“纯 1D 指令标签”） |
| :--- | :---: | :---: | :--- |
| `obs.rgb_ego` | `(T, 360, 640, 3)` uint8 (MP4) | 头部相机 | 与 50 Hz 动作时钟对齐的第一人称 RGB。仿真统一以 `640 × 360`（16:9）落盘，A-3/L-9 相机垂直视场约 77.55°、俯角约 47.6°。 |
| `obs.proprio` | `(T, 34)` float32 | 机器人本体 | 29 身体关节角 $q$ + 2 手部实测开合 + 3 投影重力 $g_b$ |
| **`obs.meas_pelvis_pose_w`** | `(T, 7)` float32 (`xyz+wxyz`) | **MuJoCo 世界系 $\mathcal{W}$** | **机器人实测骨盆位姿**——提供训练锚定系 $\mathcal{F}_{t_n}$ 的实测偏航角 $R_z(\psi_n^{\text{meas}})$（兼保留完整世界位姿供诊断/换底兼容） |
| `obs.meas_cam_pose_w`（可选） | `(T, 7)` float32（`xyz+wxyz`） | MuJoCo 世界系 $\mathcal{W}$ | 可选录制的相机位姿，用于观测复现。 |
| `obs.meas_kp_pose_w` | `(T, 6, 7)` float32 | **MuJoCo 世界系 $\mathcal{W}$** | 6 关键点实测 FK 位姿（仅作诊断/消融，**绝不作 VLA 动作标签**，避开 `LocoMan` ScaleBFM 双重滞后掉点坑） |
| **`cmd.ref_kp_pose_w`** ⭐ | `(T, 6, 7)` float32 (`xyz+wxyz`) | **MuJoCo 世界系 $\mathcal{W}$** | **通过 P0 纯 1D 滑窗验收门的单一开环 Commanded Reference 6 关键点世界位姿**（同时提供块起点水平原点 $\mathbf{o}_n^{\text{cmd}}$；顺序：`pelvis, head, l_wrist, r_wrist, l_ankle, r_ankle`） |
| **`cmd.hand_action`** ⭐ | `(T, 2)` float32 (`[0,1]^2`) | 标量指令 | 下发给左右手 1-DoF 夹爪的目标开合度 |
| `label.impel_engagement` | `(T, 6)` float32 (`[0,1]^6`) | 无坐标 | MuJoCo GT 自动打标的 6 通道参与度与接触标签 |
   - **相机输入**。仿真 `T1`–`T5`、A-3/L-9 和 HUMANO 评测统一使用 `640 × 360` 源画面。训练和部署使用相同处理配置，模型内重采样由处理器完成，用实际 `image_grid_thw` 核查视觉 token 数。异步真机相机优先按时间戳取预测时刻前最近可用的图像，并记录帧龄。

#### (3) `IMPEL`（`arXiv:2611.37025`）6 点参与度先验（MVP 核心必做）
- **扩展 6 通道**：在原论文 5 通道（`Torso, Arms, Wrists, Hands, Base`）基础上新增第 6 通道 **`Feet/Ankles`**，精准对应 `sparse5` 的双脚踝自由度（用于踩踏板、跨障碍、重心切换）。
- **零人工自动标注**：在 MuJoCo 采集阶段直接依据各部位 GT 接触力（如足底法向力、手掌接触力）与运动速率阈值自动生成每帧 6D 二值/连续参与度标签 $e_t \in [0,1]^6$。
- **网络注入**：外挂轻量 Transformer 预测未来窗口参与度隐特征 $H_t^{\text{eng}}$（在 `λ₀` 中可缩宽至 `d=768` 对齐动作专家，经其原生 `auxiliary_features` 零初始化门控通道或每 4 层交叉注意力注入），联合损失：
  $$\mathcal{L}_{\text{VLA}} = \mathcal{L}_{\text{FM}} + 0.1\,\mathcal{L}_{\text{eng}}$$
  （原论文在 Unitree G1 真机上实证带来 **+14.4%** 成功率提升）。

#### (4) `AAPT`（`arXiv:2611.35161`）毫米级近失误接触评估预训练（Phase-2 可选加分项）
- **论文来源**：`AAPT (Action-Aware Pre-Training)`（`arXiv:2611.35161`），通过让 VLM 学习评估“接近成功但差几毫米失败（Near-Miss）”的动作可行性与接触物理原因，显著提升精细操作泛化能力。
- **免费构造方案**：
  - 直接复用步骤 (2) 中**回滚淘汰的失败帧**与**补偿后成功的配对帧**（天然构成毫米级正负对照样本）；
  - 额外在接触前 0.2 s 对末端位姿施加 $\pm 5\text{–}30\text{ mm}$ 平移、$\pm 5\text{–}20^\circ$ 旋转微扰，在 MuJoCo 中快速 rollout 判定接触结果；
  - 自动生成连续可行性评分 $y_{\text{viab}} \in [0,1]$ + 模板化物理诊断文本（如“左腕偏高 14 mm 导致未扣住箱沿”），预训练 VLM 主干后丢弃评估头。

---

### 1.2 模块 2：VLA 基座选型、训练/冻结配方、精确坐标桥接与物理安全过滤

#### (1) VLA 基座选型、状态注入与两阶段冻结/训练配方（面向 2–4× 48 GB 4090 + 4070 SUPER 12 GB）

- **主干选型结论（经 `λ₀`/`GR00T N1.7`/`Ψ₀`/`π₀.₅`/`IMPEL`/`ζ₀`/`LocoMan` 源码与论文全景核查）**：
  1. **首选主干：`λ₀-2B`（[`LambdaHumanoid/openlambda`](https://github.com/LambdaHumanoid/openlambda)，Apache-2.0，无商业门控）**
     - **结构与显存优势**：`Qwen3.5-2B`（~2.0B）+ 24 层 `LayerwiseActionExpert`（`d=768`，仅 **~170M**）$\approx$ **2.2B**；BF16 推理实测仅占 **~5.0 GB**（本机 **RTX 4070 SUPER 12 GB** 可与纯 MuJoCo + `PartyMimic` + 安全盾轻松共存，剩 5–6 GB 裕量）；
     - **与蓝图天然契合**：自带 500h `HumanVerse` G1 全身预训练、原生 `HeterogeneousActionSpace.extend_specs()`（~15 行代码即可无损新增 `id=6`: `robot_partymimic_sparse5` 53D 契约）、原生 `num_actions=50 @ 50 Hz` 动作时域、原生 `action_expert_noise_samples=4`（1 次 VLM 前向训 4 份噪声）、原生 `HumanoEpisodeHandler`、以及 2026-12-03 新增的 `--freeze_vlm`（commit `091cee9`）；原生 RTC `action_prefix` 在 MVP 期显式关闭，留作二期按需开启；
     - **⚠️ 起点权重与 RTC 默认值铁律**：① 必须从通用 Stage II 底座 **`lambda-humanoid/lambda0-midtrain-100k`** 初始化，**严禁**从已过拟合至 HUMANO/SONIC 78D 的 `lambda0-humano-checkpoints` 开始微调；② 注意 `openlambda` 的 `runner.py`（`lambda0 train`）默认 `rtc=True`（即 `rtc_max_delay=8`），**MVP 阶段务必在配置中显式设 `"rtc": false` / CLI 传 `--no-rtc`（直调 `engine.py` 传 `--rtc_max_delay 0`）**，先跑纯净无前缀流匹配微调！
     - **状态注入改造（双路注入）**：核查 `openlambda` 源码，官方 ckpt 默认 `state_conditioning_mode="discrete_vlm"`（效仿 `π₀.₅` 将状态离散为 256 档数字拼入 VLM 文本，并将动作专家连续 `encoded_proprio` 置零）。对新增的 `id=6` 动作头，建议保留 VLM 文本离散状态（沿用 G1 原生关节+重力布局以兼容预训练），**同时移除 `modeling_lambda0.py` 中的连续状态清零分支**，让连续浮点状态同步送入可训练的 `action_encoders["6"]`，彻底消除冻结 VLM 时的状态量化瓶颈。
  2. **次选底座对照（论文底座无关消融）：`GR00T N1.7-3B`（[`NVIDIA/Isaac-GR00T`](https://github.com/NVIDIA/Isaac-GR00T)）**
     - 在 `IMPEL`、`ζ₀`、`LocoMan`、`HuScale` 中人形表现一致大幅领先 `π₀.₅`（+15–20 pp），本体状态原生走 `action_head` 连续 `CategorySpecificMLP`（不拼 VLM 文本）；
     - **推理显存**。在本机以单路 `640 × 360` 和 BF16 配置测量峰值显存后再设批量。训练期若使用冻结视觉特征缓存，验证处理器和训练图像增广的配置一致。

- **单任务 vs. 多任务联合 & 参数冻结两阶段配方（规避 `Ψ₀.₁` 100h / `LocoMan` 121 任务 32×A100 算力陷阱）**：

| 阶段 | 训练方式与数据量 | 参数冻结与 RTC 策略（对应 `openlambda` 4 参数组） | GPU 与超参配方（48 GB 4090） | 显存 & 耗时（估） |
| :--- | :--- | :--- | :--- | :---: |
| **阶段 A：原型验证 & 模块消融**（Week 1–4） | **单任务独立微调**（对齐 `IMPEL`/`CHAMP`/`WB-WAM`）：`T1`–`T5` 各 **150–200 条** | **❄️ `--freeze_vlm`**（冻 2B VLM）+ **`--no-rtc`（`--rtc_max_delay 0`）** + 冻旧头 `id=0..5`（`--trainable_action_space_ids 6`）；<br>**🔥 全训** `action_expert` (170M) + `conditioning` + 新 `action_heads["6"]` + `IMPEL` | **1× 4090 / 任务**（4 卡并行跑 4 任务）；`micro_bs=8–16` × `noise_samples=4`，`lr=1e-4`，20k–30k 步 | **~14–22 GB / 卡**<br>**~2–4 小时 / 任务** |
| **阶段 B：论文主实验冲顶**（Week 5+） | **5–8 任务轻量多任务联合**（对齐 `ζ₀` HumanoidArena 7 任务 700 条甜点）：`T1`–`T5` 或 `HUMANO` 精选 6–8 任务，共 **750–1,600 条** | **🟡 先冻后微解冻 VLM**（对齐官方 SIMPLE 90% `released_midtrain100k.train.json`）：**`--no-rtc`（`--rtc_max_delay 0`）**；前 `freeze_steps=2000–3000` 步冻 VLM 热身新头，之后放开 VLM 设 **`vlm_lr_coef=0.1` (`1e-5`)**（或仅开 VLM LoRA `r=16`）对齐 MuJoCo 渲染域；其余同上 | **4× 4090 DDP**；`gradient_checkpointing=true`，`bf16`，`micro_bs=4 × 4卡 × accum=2`（有效 `bs=32`，×4 噪声=128），40k–50k 步 | **~30–40 GB / 卡**<br>**~8–14 小时** |
| **阶段 C：模块 3 闭环后训练**（`Sim-OPD + AFIL`） | 与阶段 A/B 对齐，每任务 50–100 条自救/失败段，混入 **$\rho=0.3$ 原始示范** | **❄️ 切回 `--freeze_vlm`**（防少量在线样本洗坏 VLM 泛化）+ **`--no-rtc`**，仅增量微调 `action_expert` + `action_heads["6"]` + `IMPEL` + `AFIL` 负向头 | **1–2× 4090**；`lr=3e-5`，5k–10k 步 / 轮（迭代 2–3 轮） | **~16–24 GB / 卡**<br>**~1–2 小时 / 轮** |

> **顶会实验避坑预警**：`LocoMan` Table 6 实证即使 121 任务 + 32× A100 联合微调，端到端 VLA 的未见组合泛化仍 $\le 5\%$。因此切勿指望 5–8 任务联合 SFT 自动涌现未见长时程组合，我们的核心壁垒应牢牢锚定在 **模块 1 原子技能组合生成 + 模块 2 显式 53D 关键点/IMPEL 对齐 + 模块 3 `State-Fork + Sim-OPD + AFIL` 闭环进化**。

#### (2) `50 步 @ 50 Hz × 53D` VLA 输出契约 $\leftrightarrow$ `PartyMimic sparse5`（10 帧骨盆偏航系）精确 $\mathrm{SE}(3)$ 转换与两阶段部署规范

- **为什么坚持 `50 步 @ 50 Hz`（而不是 30 Hz）？**
  1. **原生对齐 `PartyMimic DeploySparse5`**：底层控制器运行于 50 Hz 且每步需未来 10 帧滑窗，50 Hz 输出可零重采样直喂，避免 30→50 Hz 插值引入相位滞后；
  2. **原生对齐 `λ₀-2B`（`lambda0-midtrain-100k`）预训练先验**：`λ₀` 的 Stage II/III 全量训练均采用 `50 步 @ 50 Hz = 1.0 s`（与 `IMPEL`/`LocoMan`/`HuScale`/`HUMANO`/`ζ₀` 真机一致）；
  3. **兼容未来真机 30 Hz 相机**。以 50 Hz 动作和本体时钟为主，按时间戳匹配预测前最近可用的 RGB。记录帧龄并按实机测得延迟评估仿真延迟增强。
- **为什么不能让 VLA 直接输出逐帧骨盆系 510D 或帧间差分？**
  - 逐帧独立骨盆系丢失帧间骨盆水平位移/偏航演化，无法在两次 VLA 推理间隙（15–20 个 50 Hz 步）内滚动切出每步 $f$ 所需的未来 10 帧窗口；而帧间增量积分 50 步会产生二次误差漂移导致双脚悬空/穿地。
- **统一重力对齐水平混合锚定系 $\mathcal{F}_{t_n}$（适配方案 A 纯 1D 开环 + `DeploySparse5` 全局 XY 规范不变性）**：
  - 在每次 VLA 预测时刻 $t_n$（每 $T_{\text{exec}} = 15\text{–}20$ 步 = 0.3–0.4 s 重规划一次），利用 `DeploySparse5` 对全局世界 XY 平移的严格规范不变性，采用 **“指令骨盆 XY 原点 + 实测骨盆偏航角”** 构建冻结锚定系：
    $$T^{\mathcal{W}}_{\mathcal{F}_{t_n}} = \begin{bmatrix} R_z(\psi_n^{\text{meas}}) & \mathbf{o}_n^{\text{cmd}} \\ \mathbf{0}^\top & 1 \end{bmatrix}, \qquad \mathbf{o}_n^{\text{cmd}} = \begin{bmatrix} p^{\mathcal{W}, \text{cmd}}_{\text{pelvis}, x}(t_n) \\ p^{\mathcal{W}, \text{cmd}}_{\text{pelvis}, y}(t_n) \\ 0 \end{bmatrix}, \qquad R_z(\psi_n^{\text{meas}}) = \operatorname{yaw\_mat}\!\big(R^{\mathcal{W}, \text{meas}}_{\text{pelvis}}(t_n)\big)$$
  - **为什么 XY 原点必须取 `cmd_pelvis_xy(t_n)` 而非 `meas_pelvis_xy(t_n)`？**
    1. **抵消方案 A 历史累计平移**。减去块首指令骨盆 XY 后，已经结束的步行段留下的公共常量会抵消。对块内正在进行的步行，标签保留 $(s(t_n+j)-s(t_n))\Delta_{\text{extra}}$，也保留局部躯体相对位姿、腕部补偿和世界高度 $Z$。
    2. **偏航角取块首实测骨盆偏航**。标签中的参考旋转保留相对实测朝向的偏差，解码后由 `DeploySparse5.rel = R_robot^T @ R_ref` 读取。
    3. **保留原始世界系数据**。原始参考和实测骨盆分别落盘，在任意起点按下式现场投影。第 0 帧局部骨盆 XY 恒为零，部署要使用的世界 XY 由当前命令队列提供。
- **训练目标构造（DataLoader 即时投影，严格用方案 A 1D Commanded Reference 作监督）**：
  - 读取通过 P0 双门验收落盘的 `cmd.ref_kp_pose_w[t_n : t_n+50]`，投影至 $\mathcal{F}_{t_n}$：
    $$\mathbf{p}^{\mathcal{F}}_{j, k} = R_z(\psi_n^{\text{meas}})^\top\!\big(\mathbf{p}^{\mathcal{W}, \text{cmd}}_{t_n+j, k} - \mathbf{o}_n^{\text{cmd}}\big), \qquad R^{\mathcal{F}}_{j, k} = R_z(\psi_n^{\text{meas}})^\top R^{\mathcal{W}, \text{cmd}}_{t_n+j, k}$$
  - 旋转转为连续 **6D 表示**（`mat_to_6d`，彻底避免 `HuScale` 四元数 $q \equiv -q$ 符号跳变），丢弃未使用的 Head 位置，按 `pelvis(3+6) + head(6) + [lw,rw,la,ra](4×9) + hand(2)` 打包为 **$\mathbf{A}_{t_n} \in \mathbb{R}^{50 \times 53}$**。
  - **监督与归一化**。动作使用通过双门的 `Commanded Reference`，实测位姿提供观测和航向。按完整轨迹或布局划分后，先生成带块首锚定的训练标签，再汇集各块的有效动作行，在样本及时间维上共享一组 53 通道 `q01/q99`。末尾重复帧只作定长填充，置 `action.valid_mask=false`。OpenLambda 默认分位缩放在跨度加入 $10^{-6}$，精确零跨度仍能有限地归一化和逆变换。近零跨度可能放大误差，可为真实常量或近常量通道配置稳定尺度。首帧物理 XY 归零放在反归一化后执行。
  - **归一化实测**。30 条轨迹的 30,809 个合法起点均为首帧骨盆 XY 恒零。汇总 1,503,700 个有效动作行后，骨盆 X/Y 的分位跨度分别为 0.48571 m、0.23642 m，53 通道均有非零跨度。上述数值用于验证时间维共享，训练参数须按训练划分拟合。Sparse5 的 λ₀ 适配需保留当前拍 $j=0$ 和尾块掩码。[统计及适配记录](docs/vla_handoff_1d_sliding_window.md#λ₀-归一化与相机口径)
- **时域安全约束**：
  - **MVP 同步无 RTC 模式**：$H_{\text{VLA}} = 50 \ge T_{\text{exec}}\,(15\text{–}20) + K_{\text{PartyMimic}}\,(10) = 25\text{–}30$（余量 20–25 帧 = 0.40–0.50 s）；
  - **二期异步 RTC 模式**：$H_{\text{VLA}} = 50 \ge d_{\text{RTC}}\,(5\text{–}8) + T_{\text{exec}}\,(15\text{–}20) + K_{\text{PartyMimic}}\,(10) = 30\text{–}38$（留 12–20 帧抗抖动余量）。
- **MVP 阶段仿真部署：无 RTC 同步串行 3 步 $\mathrm{SE}(3)$ 转换（100% 匹配 `PartyMimic DeploySparse5` 源码，对齐 `λ₀` SIMPLE / `IMPEL` / `LocoMan` / `HUMANO` 仿真主流做法）**：
  1. **Step ① 解码正交化 + 第 0 帧 XY 归零去抖**：每次重规划取当前观测同步推理（不传任何 `action_prefix`），对 $\hat{\mathbf{A}}_n \in \mathbb{R}^{50 \times 53}$ 中所有 6D 旋转做 Gram-Schmidt 正交化恢复合法 $\hat{R}^{\mathcal{F}}_{j, k} \in SO(3)$，拆出 2D 手部目标 $\hat{\mathbf{h}}_j \in [0, 1]^2$；对全部 50 帧、6 关键点的水平 XY 统一减去预测第 0 帧骨盆残留采样抖动 $\hat{\mathbf{p}}^{\mathcal{F}}_{0, \text{pelvis}, xy}$（通常 ±2–8 mm，确保新块起点严格位于 `(0, 0)`）；
  2. **Step ② 队列 XY 续接抬升 + 轻量跨块平滑（消灭行走 `-4 cm` 回拉刹车，且真机免全局 XY！）**：
     - 首块若已有启动指令，取该指令的骨盆 XY。离线回放可直接用原始块首指令；在线可用已知站姿或仿真起点初始化。无既有指令时可用实测水平位置或固定原点初始化队列。第 $n\ge 1$ 块取上一队列**同一控制拍**的指令骨盆 XY。设该已知原点为 $\tilde{\mathbf{o}}_n=[x_n,y_n,0]^\top$，用 $\hat{\mathbf p}^{\mathcal W}_{j,k}=R_z(\psi_n^{\rm meas})\hat{\mathbf p}^{\mathcal F}_{j,k}+\tilde{\mathbf o}_n$、$\hat R^{\mathcal W}_{j,k}=R_z(\psi_n^{\rm meas})\hat R^{\mathcal F}_{j,k}$ 抬升。局部模型输出本身没有绝对 XY 信息。
     - 用原始启动指令 XY 初始化队列的三条 L-9 布局均通过 50/15 与 50/20 Oracle。
     - 在公共队列头部前 3–5 帧（后续可按 §5 P1 放宽至 6–10 帧）与上一块尾部残留做轻度余弦/SLERP 混合，**执行前 $T_{\text{exec}} = 15\text{–}20$ 步（0.3–0.4 s）后丢弃剩余步骤并触发下一次同步推理**（仿真暂停物理等待推理，零物理停顿间隙）；
  3. **Step ③ 50 Hz 滑窗切片喂入 `PartyMimic`**：每 20 ms 步进当前帧索引 $j$，切出连续 11 帧窗口 $[j, j+1, \dots, j+10]$，算出 $H_j = \operatorname{yaw\_mat}(\hat{R}^{\mathcal{W}}_{j, \text{pelvis}})$：
     - **510D `goal`**（$m = 1 \dots 10$）：$\mathbf{p}^{\text{goal}}_{j,m,k} = H_j^\top(\hat{\mathbf{p}}^{\mathcal{W}}_{j+m,k} - \hat{\mathbf{p}}^{\mathcal{W}}_{j,\text{pelvis}})$，$R^{\text{goal}}_{j,m,k} = H_j^\top \hat{R}^{\mathcal{W}}_{j+m,k}$；
     - **27D `kp_err`**：机器人当前实测 FK（自身骨盆偏航系）与参考第 $j$ 帧（$H_j^\top$ 偏航系）4 肢位姿与头部旋转误差；
     - **6D `rel`**：$\operatorname{mat\_to\_6d}\big(R_{\text{robot}}(\text{now})^\top \hat{R}^{\mathcal{W}}_{j, \text{pelvis}}\big)$。
- **【二期 / 真机可选升级】异步 RTC 与显式关键点跨块坐标传输契约（留待 MVP 闭环跑通后接入）**：
  - **路线 R1（首选，零重训）：`Ψ₀` 风格 Test-Time RTC（VJP 伪逆引导）**：直接复用 MVP 期 `--no-rtc`（`--rtc_max_delay 0`）训出的无前缀权重，推理期在 10 步 Euler 去噪循环中仅增约 25 行 `torch.autograd.grad` 软掩码引导（核自 `Psi0/src/psi/models/psi0.py` L2181–2336），既消除真机 80–120 ms 推理停顿，又可避免 `Ψ₀` 实证指出的“朴素 GT Training-Time RTC 在失败恢复期盲目续写旧轨迹”缺陷；
  - **路线 R2（备选消融）：`HuScale §3.2` 风格 Training-Time RTC**：若开启训练期前缀条件，**切勿只用朴素 GT 前缀**，需配套实现 `HuScale` 的 **Previous Chunk Injection + Blended-Target 监督（如 `15 Fixed + 15 Blend + 20 GT`）+ 固定前缀边界条件下的 $L_{\text{temporal}}$**；
  - **RTC 前缀的坐标传输**。在旧块局部系取衔接步指令骨盆水平向量 $\mathbf c_s=[x_s,y_s,0]^\top$，设 $D=R_z(\psi_{n+1}^{\rm meas})^\top R_z(\psi_n^{\rm meas})$。将旧前缀传入新块时，位置用 $D(\mathbf p_{\rm old}-\mathbf c_s)$，旋转用 $D R_{\rm old}$，手部标量原样传递。坐标转换依赖旧队列和偏航。独立预测接缝、真实执行延迟与感知定位分别验收。

#### (3) 为什么砍掉 `DiffGR00T`（`arXiv:2611.32665`）世界模型梯度反传？与推理安全盾替代方案
1. **砍掉 WM 梯度反传的原因**：
   - **物理盲区致命**：`PartyMimic`（及同类本体世界模型）**完全不含物体状态与接触动力学**，在抓取、搬箱、拉抽屉任务中反传梯度会盲目牺牲手部接触精度去换取空载平衡；
   - **模型偏差与梯度投机**：实测本体世界模型 32 步推演收益相关性仅约 0.689，直接通过梯度反传优化 VLA 极易发生 `ObjMimic (arXiv:2611.39343)` 指出的“接触梯度投机（Gradient Exploitation）”；
   - **性价比低**：`HuScale` 不使用任何 WM 梯度反传，仅靠干净参考与时序正则即实现仿真 78.1%、真机 Unitree G1 8/10 成功率。
2. **训练期平滑对齐 + 推理期零梯度 Best-of-$N$ 物理安全盾**：
   - **训练期（MVP）**：关闭 RTC（`--no-rtc` / `--rtc_max_delay 0`）保持流匹配训练纯净高效，仅保留动作块一/二阶时间导数正则项保证 50 Hz 下发序列无高频抖动（RTC 留作二期/真机按需叠加）；
   - **推理期安全盾（1–2 ms）**：并行采样 $N = 4\text{–}8$ 条候选 53D 动作块，经上述 3 步转换为 `sparse5` 窗口后送入**冻结的 `PartyMimic WorldModel + Critic`** 做批量前向想象推演 16–32 步，按组合打分择优执行：
     $$J(\mathbf{a}^{(i)}) = V_{\text{critic}}(\hat{s}_{t+H}^{(i)}) - \lambda_1 \bar{e}_{\text{track}}^{(i)} - \lambda_2 \bar{\tau}_{\text{knee/ankle}}^{(i)}$$
     零梯度反传、不破坏预训练 VLM 权重，精准拦截会导致双足摔倒或膝/踝过载的危险动作块；真正的“本体 + 物体”执行对齐由模块 3 的真实 MuJoCo 闭环后训练无偏完成。

---

### 1.3 模块 3：在线规划器 State-Fork 无缝接管与闭环后训练

#### (1) 在线规划器 State-Fork 无缝接管（`DreamVLA 2611.10872` + `RoboHome` + `RAPID 2611.41658`）
- **State-Fork 恢复机制**：
  - VLA 在 MuJoCo 闭环部署时，实时维护一个轻量级仿真快照环形缓冲（Ring Buffer，如每 0.2 s 存一次 `mj_getState`）。
  - 当失败监测器（箱子滑脱/倾倒、抓取空抓、躯干倾斜角超限、超时停滞）在时刻 $t_f$ 触发时：
    - 优先尝试**原地分叉（$t_{\text{fork}} = t_f$）**或**微回退（$t_{\text{fork}} = t_f - \Delta t$，恢复至滑脱前 0.2–0.5 s）**；
    - 唤起**读取实时偏移后物体位姿的在线 WB-IK 规划器**（而非盲目重播旧轨迹！），动态规划自救轨迹完成剩余子阶段；
    - 将成功自救片段（同为 50 Hz 世界系 `cmd.ref_kp_pose_w` Schema）写入纠错数据集 $\mathcal{D}_{\text{corr}}$，并将触发失败前的原始错误片段写入负样本集 $\mathcal{D}_f$。
- **Jump-Free $C^1$ Handover（对齐 `RAPID arXiv:2611.41658` Eqs. 4 & 10 与 1.2.2 节锚定系）**：
  - 双足机器人在 VLA 与在线规划器切换瞬间，参考轨迹跳变会立刻诱发 `PartyMimic` 跟踪器失稳。
  - **实现方法**：
    1. VLA 块与 WB-IK 自救段均统一输出至 50 Hz 公共世界系参考队列（VLA 自身已在 $\mathcal{F}_{t_n}$ 具备水平 $\mathrm{SE}(2)$ 相对不变性与世界 $Z$ 锚定）；
    2. 接管点 $t_{\text{takeover}}$ 与交还点 $t_{\text{release}}$ 在公共参考队列上强制执行 $C^1$ 边界连续匹配（位置 $\mathbf{p}$ 与一阶差分速度 $\dot{\mathbf{p}}$ 采用三次埃尔米特/余弦混合，旋转采用 $\mathrm{SO}(3)$ SLERP 过渡，窗宽 0.1–0.2 s）。

#### (2) 三阶段阶梯式闭环后训练栈
- **Phase 1（核心必做）— Sim-OPD 在线策略蒸馏（`RAPID` Eqs. 7–9）**：
  - 将 $\mathcal{D}_{\text{corr}}$ 与原始示范集 $\mathcal{D}_s$ 按回放比例混合（推荐 $\rho = 0.3$ 原始示范防遗忘，纠错损失权重 $\alpha = 0.7$）。
  - **关于反事实遮挡动作对齐（Counterfactual Masked-Action Alignment）的重要工程警示**：
    - 如果在线教师是读取特权 3D 位姿的几何 WB-IK，切勿在遮挡增强时盖住目标物体 $>50\%$ 面积，否则学生策略会因视觉不可观测而被迫拟合“猜盲盒”动作；
    - 正确做法：限制随机遮挡框不覆盖目标关键抓取区域（或由冻结视觉 VLA 教师提供遮挡一致性蒸馏目标）。
- **Phase 2（高 ROI 轻量杀手锏）— `AFIL` / Failing Forward（`arXiv:2605.08434v3` Eqs. 6–8）**：
  - 在 VLA 的 Flow-Matching 解码端采用 **DAG-VLA 双头架构**：
    - 正向流匹配头 $\mathcal{G}_{\text{succ}}$：在 $\mathcal{D}_s \cup \mathcal{D}_{\text{corr}}$ 上训练；
    - 负向失败排斥头 $\mathcal{G}_{\text{fail}}$：在原始失败轨迹片段 $\mathcal{D}_f$ 上训练；
  - 推理期仅当两头速度场方向存在分歧时施加自适应负向排斥（防止排斥掉正常的共享起手动作）：
    $$v^*_{\text{FI}} = v_{\text{succ}} - \alpha\bigl(1 - \cos(v_{\text{succ}}, v_{\text{fail}})\bigr)\, v_{\text{fail}}$$
  - 几乎不增加训练显存与代码复杂度，直接把海量失败数据转化为正收益。
- **Phase 3（可选冲顶模块）— Chunk-Level IQL + AWR（`RAPID` Eqs. 11–13）**：
  - 在动作块粒度拟合 $Q_\phi(s_t, \mathbf{A}_t)$ 与期望回归价值 $V_\psi(s_t)$（期望分位数 $\tau = 0.7$）；
  - **关键实现细节**：规划器接管点**不能**置终止标志 $d_t^{\text{chunk}} = 1$，确保后续自救成功的长期奖励可以顺畅回传到失败前的状态；
  - 使用截断指数优势权重直接加权 Flow-Matching 监督损失：
    $$w_t = \min\!\left(w_{\max},\; \exp\!\left(\frac{\bar{Q}_t - V_\psi(s_t)}{\beta}\right)\right)$$
  - 奖励直接采用真实 MuJoCo 稀疏成功奖励 + 接触滑移/倾倒惩罚，无偏完成本体与物体的物理闭环对齐。

---

## 2. 仿真引擎、基准选型与 5 个黄金原型任务

> 对应第 2 轮基准与场景深度调研（全部经 GitHub 源码核查）。

### 2.1 2026 年底主流 Unitree G1 仿真基准横向核查

| 基准 / 环境 | 论文 & 开源仓库 | 物理引擎 | 与 `PartyMimic sparse5` 兼容性 | 核查结论与建议 |
| :--- | :--- | :--- | :--- | :--- |
| **`mjlab` 原生沙盒** | [`Roboparty/PartyMimic`](https://github.com/Roboparty/PartyMimic) 内置 | **MuJoCo-Warp**（GPU 并行） | **100%（1-bit 物理一致）** | **阶段 1 首推**：毫秒级并行采集、无 Isaac Sim 依赖，复用 RoboCasa/MolmoSpaces XML 资产 |
| **`HUMANO`** | `2611.41337` [`Symbiosis-Robotics/HUMANO`](https://github.com/Symbiosis-Robotics/HUMANO) (MIT) | **MuJoCo 3.3.6**（可选 Isaac Sim 4.5 渲染） | **极佳**：`src/humano/wbc/base.py` 原生抽象 `WholeBodyController`；支持纯 `sim_mode="mujoco"` | **阶段 2 顶会主评测必选**：不强制用其 SONIC 数据！官方 Basic ID 基线极低（`ACT 4.0%`、`π0.5 20.4%`、`GR00T N1.7 21.6%`），且含 `HUMANO-Plus` 7 项 OOD 测试 |
| **`HumanoidMimicGen`** | `2605.27724` [`NVlabs/humanoidmimicgen`](https://github.com/NVlabs/humanoidmimicgen) (Apache-2.0) | **纯 MuJoCo 3.2.6** + RoboSuite 1.5.1 | **高**（需替换其低层控制器为 PartyMimic） | **阶段 1 纯 CPU 轻装备选**：零 Isaac Sim，内置 9 个工业 G1 任务（含地箱搬运、推架、抓电钻、避障抓物） |
| **`BiGym 2.0`** | `2610.07594` [`swirl-uk/BiGym2`](https://github.com/swirl-uk/BiGym2) | 纯 MuJoCo | **差**：`bigym/loco/lowerbody.py` 硬耦合 `(vx, vy, wz, h)` 解耦底盘 | 不推荐作主评测（压制 `sparse5` 全身双踝优势） |
| **`HumanoidArena`** | `2606.17833` | Isaac Lab / PhysX | **差**（PhysX ↔ MuJoCo 存在 Sim-to-Sim 掉点） | **避坑**：切勿用 PhysX 评 MuJoCo 训出的 PartyMimic |
| **`LocoMan`** | `2612.01678`（代码未开源） | MuJoCo + Isaac Sim 3DGS | 121 个 G1 任务，固定闭链 1-DoF 手部协同 | 参考其 1-DoF 手部协同设计，暂不可运行 |

> **关键澄清**：选用 `HUMANO` 做评测**并不意味着必须使用它用 SONIC 采集的离线数据集**。我们只需向 `src/humano/wbc/` 注册一个约 150 行的 `PartyMimicWBC` 插件，即可用我们的**模块 1 零遥操作数据引擎**在 `HUMANO` 场景中自采 `sparse5` 数据、跑模块 2/3 算法，并在论文中同时汇报：**① 同底层（均用 `PartyMimic`）严格消融对比**，以及 **② 零遥操作自采闭环系统 vs. 官方 50 条 SONIC 遥操作基线的端到端对比**。

### 2.2 阶段 1（第 1–4 周）微沙盒 5 个黄金原型任务

专门设计以梯度验证“准静态操作 → 移动操作 → `sparse5` 双踝专属技能 → 长时程自救”：

1. **`T1 FloorBoxLiftToTable`**：低位屈膝深蹲抱起地面箱子 → 起身 → 行走至桌面 → 稳定放下（验证 Squat-over-Stoop IK、负重稳定与回滚补偿）。
2. **`T2 WalkOpenDrawerAndPlace`**：行走至柜前 → 拉开抽屉（铰接约束）→ 抓取桌上物体放入抽屉 → 推合抽屉（验证感知门控 `Scan` 与多阶段衔接）。
3. **`T3 PedalBinDrop` ⭐（`sparse5` 杀手级亮点）**：走近脚踏垃圾桶 → **单脚精确踩下脚踏板开盖**（双踝关键点直接驱动）+ 单手投递物体 → 松脚合盖（传统 `(vx, vy, wz, h)` 解耦底盘根本无法完成的全身腿-手协同任务！）。
4. **`T4 StepOverObstaclePick` ⭐（`sparse5` 杀手级亮点）**：识别地面低矮横杆/门槛 → 规划高抬腿跨障步态（精确控制摆动踝高度与落脚点）→ 跨过后抓取目标物体。
5. **`T5 TwoStageShelfTransfer`**：下层取物 → 绕障/跨距行走 → 抬升放至高层货架（压力测试长时程累积误差、State-Fork 在线恢复与 AFIL/Sim-OPD 提点）。

### 2.3 关键视觉/动作工程共识与建议仓库结构

- **视觉编码与动作表征共识**：
  - 主线采用 **`λ₀-2B`（`lambda0-midtrain-100k`，`Qwen3.5-2B` + 170M 逐层动作专家）** + **重力对齐混合块锚定系 $\mathcal{F}_{t_n}$ 下的 50×53D 连续 6D 关键点表征**（水平 XY 锚定于块起点指令骨盆 `cmd_pelvis_xy(t_n)`、偏航锚定于实测 `meas_pelvis_yaw(t_n)`、严格保留世界 $Z$ 高度真值，兼得 `FetchMan` 相对平移不变性、方案 A 漂移完全抵消与 `HuScale`/`LocoMan` 脚底触地防漂移优势）；次选底座对照为纯 BF16 推理的 `GR00T N1.7-3B`。
  - 本机 **RTX 4070 SUPER（12 GB）** 以单路第一人称 `640 × 360` 调试 λ₀ 或 GR00T 的 BF16 推理及 MuJoCo 闭环。模型实际图像尺寸遵循相同训练配置。
- **建议原型代码目录 (`evokeypoint_vla/`)**：
  ```text
  evokeypoint_vla/
  ├── controllers/
  │   ├── partymimic_sparse5_wbc.py   # PartyMimic sparse5 推理封装 + 50×53D -> 归零第0帧XY/队列XY续接 -> DeploySparse5 桥接
  │   └── humano_wbc_adapter.py       # [阶段 2] 接入 HUMANO WholeBodyController
  ├── skills/                           # [离线产出] S1/S2 提纯与解析生成的静态稀疏关键帧 JSON 库
  ├── planner/
  │   ├── wb_ik_mink.py               # 50 Hz 约束浮动基全身 IK (mink / HITCH)
  │   ├── footstep_walk_gen.py        # W1 行走原语 (落脚点 + 摆线抬脚 + 骨盆侧移 + T4 跨栏)
  │   ├── motionbricks_walk_gen.py    # [可选 W2] NVlabs/motionbricks -> FK 世界系关键点
  │   ├── perception_gate.py          # [MVP 搭建期暂不启用，二期接入] HITCH 视野可见性检测 + 自动插 Scan
  │   └── atomic_skills.py            # 统一 HuScale 稀疏关键帧协议 + S2 几何参数化 (T3/T4/铰接弧)
  ├── data_engine/
  │   ├── hum_to_obj_skill.py         # [离线一次性] 主线 S1 Step 1–3: FK切段 + 锚定局部系 + 事件锚点 & SE(3) RDP
  │   ├── rollback_collector.py       # [仿真批量] S1 Step 4–6: 方案 A 纯 1D 足步重规划与腕部离线补偿 + P0 双门(1D滑窗 & Oracle Chunked-VLA)验收
  │   ├── anchor_chunk_dataset.py     # DataLoader: cmd_pelvis_xy + meas_yaw 混合建 F_{t_n} + 投影 cmd.ref_kp_pose_w -> 50×53D (共享时间维归一化; MVP 无 RTC)
  │   ├── engagement_labeler.py       # IMPEL 6 点接触/运动 GT 自动打标器
  │   └── aapt_nearmiss_gen.py        # [Phase-2] 毫米级近失误接触评估数据构造
  ├── envs/
  │   └── mjlab_golden_tasks.py       # T1–T5 黄金原型任务环境 (MuJoCo-Warp / MuJoCo)
  ├── policy/
  │   ├── lambda0_sparse5_vla.py      # λ₀-2B (id=6 53D扩展 + 双路状态注入 + --no-rtc + IMPEL 6点 + AFIL 负向头; 二期预留 Test-Time VJP RTC)
  │   └── wm_safety_shield.py         # 冻结 PartyMimic WorldModel + Critic Best-of-N 过滤器
  └── post_train/
      ├── state_fork_runner.py        # Ring-Buffer State-Fork + Jump-Free C^1 边界粘合
      ├── sim_opd_trainer.py          # Phase 1: Sim-OPD (--freeze_vlm, ρ=0.3) + Phase 2: AFIL
      ├── chunk_iql_trainer.py        # [Phase-3] Chunk-Level IQL + AWR
      └── omnireset_sgs_sampler.py    # [后续可选 §5] FUSE: OmniReset 多阶段重置池 + AlphaNIST SGS 边界采样
  ```

---

## 3. 纯 IK 边界、行走原子技能、`PartyMimic Agent Use` 与 `RoboHome` 机制拆解

> 对应第 3 轮及本轮深度调研。

### 3.1 纯 IK 的能力边界
- **准静态 / 双足站立接触操作（抓、放、推、拉、深蹲抱箱）**：50 Hz 约束浮动基 WB-IK **完全胜任且不可或缺**（消除自碰撞、约束 CoM 在支撑多边形内，将 PartyMimic 抬箱从 0% 提升至 92%–96%）。
- **动态双足行走（Locomotion）**：**纯静态 IK 无法凭空发明步态**（不能自己决定何时换支撑脚、迈多远、重心如何左右动态转移），必须由专门的**行走原语（Walking Primitive）**先给出双脚与骨盆的时空轨迹，再交给 IK/FK 合成参考。

### 3.2 面向 `PartyMimic sparse5` 的 4 种行走原子技能实现路线

| 路线 | 核心机制 | 优点 | 缺点与补救 | 推荐阶段 |
| :--- | :--- | :--- | :--- | :--- |
| **W1（MVP 首推）** | `HITCH` 风格解析落脚点 + 摆线抬脚弧 + 骨盆正弦侧移 + 50 Hz `mink` WB-IK | 零动捕/模型依赖、确定性可控；**一套代码统管普通行走、端箱走、`T3` 踩踏板、`T4` 跨障碍** | 步态略机械；**用 `PartyMimic --init` 微调 5–10 分钟**即可将跟踪率从 27.9% → 97.9% | **阶段 1 必做** |
| **W2（自然步态增强）** | 开源 **`NVlabs/motionbricks`**（`2604.24833`，2 ms 推理，Apache-2.0 代码+开放权重）或 SONIC Kinematic Planner → FK 导出 51D `sparse5` | 启停/转向/侧步极其拟人，无需 SONIC tracker | 对跨障碍/踩踏板等精确落脚任务控制粒度不如 W1 | **阶段 2 扩展与论文消融** |
| **W3** | 基于 41h `g1_mix` 动捕库的 Motion Matching + 路径形变 | 零神经网络训练、步态 100% 真实 | 需手工做上身端箱拼接（Upper-Body Masking） | 备选 |
| **W4** | 独立 RL 行走策略在 MuJoCo 回放录参考 | 动力学绝对可行 | 多维护一套策略且难以与上身操作精细同步 | 不推荐 |

### 3.3 `PartyMimic` 官方 `Agent use` 章节三层拆解（核自 `docs/index.html`）
1. **`#agent`（端到端意图执行）**：Real-to-Sim 场景重建 + `<10` 条参考轨迹，结合 RoboParty 联署工作 **`INTACT`（`arXiv:2607.26056`）** 实现零搜索毫秒级（2.9–5.5 ms）意图到动作规划。
2. **`#agent-vlm`（视觉语言技能调度）**：本地 vLLM 运行 **`Qwen3.6-27B`（关闭 thinking 模式）** 读取头部相机画面，调用 `walk_to` / `pick` / `place_on` 等高层技能 → 由 **50 Hz 6 关键点中间层** 翻译后送给 `PartyMimic` 执行。
3. **`#agent-load`（负重操作闭环）**：50 Hz 全身 IK 生成全身参考 + 双手向内 10 cm 预压紧（squeeze）补偿 + `load_est` 负载估计闭环，验证了“高层技能/IK + `PartyMimic` 底层”在真机负重搬运上的可行性。

### 3.4 `RoboHome`（`arXiv:2611.37700v1`）轨迹合成与 Walking Primitive 机制
- **非逐条生成视频！成本均摊机制**：每个任务**仅调用 1 次视频生成模型**（Ref `[40]`：`Seedance 2.0`）并由 Coding Agent 编写 **1 份专家程序**；随后在随机化的机器人初始位姿、物体位姿和微扰下并行批量重跑该程序，**完全不再调用视频模型或 LLM API**（Unitree G1 平均通过率 87.3%，每小时轨迹的均摊编程 API 费用约 \$70）。
- **底层冻结跟踪器与原语分工**：
  - 冻结跟踪器 $\pi_{\text{trk}}$（Ref `[39]`）即 **`PartyMimic`**（RoboHome 本身即 RoboParty Lab 出品，使用 50 Hz 40D 关节参考模式）。
  - 视频经 `GenHOI` (`[4]`) + `GMR` (`[1]`) 恢复后，按骨盆水平速度拆为 Locomotion 与 Manipulation 段：
    - **Manipulation 段**：提取去掉落地点的手部相对形状 $\Delta_t$ 与夹爪开合时序，运行时从仿真读取实时目标点 $x^*$，整体平移为 $h_t = x^* + \Delta_t$，再配状态回滚末端补偿。
    - **Locomotion 段**：丢弃视频带脚滑与深度漂移的腿部动画，**仅保留 2D 平面根部路径参考点**，交给底层 **Walking Primitive（内置 Kinematic Motion Generator, KMG）** 实时生成沿 2D 路径点穿行的 50 Hz 平滑全身行走参考序列 $(p_t, R_t, q_t)$。
  - **开源现状**：[`Roboparty/RoboHome`](https://github.com/Roboparty/RoboHome) 当前仅释出场景生成代码（`src/`），未释出轨迹原语库 $\mathcal{L}$；工程上可直接用 **W1（解析落脚点 + `mink` WB-IK）** 或 **W2（开源 `NVlabs/motionbricks`）** 无缝平替。

---

## 4. 源码实测补充：`PartyMimic` 开源权重、`HITCH` 代码复用与 `T1`–`T5` 资产地图

> 本节记录对 `Roboparty/PartyMimic`、`Axellwppr/HITCH`、`NVlabs/humanoidmimicgen`、`Symbiosis-Robotics/HUMANO`、`swirl-uk/BiGym2`、`carlosferrazza/humanoid-bench` 的一手 `gh api` 源码核查结果，供工程落地直接避坑与复用。

### 4.1 `Roboparty/PartyMimic` 开源 G1 权重核查

- **`checkpoints/` 目录全部公开文件（无 GitHub Releases）**：
  1. `checkpoints/g1_mlp.pt`（47.06 MB）：**Unitree G1（`--robot g1mj`），MLP 编码器，默认关节参考接口（`--interface joint`，非 `sparse5`！）**，内含 policy + world model + critic（无优化器状态）；
  2. `checkpoints/rp1_mlp.pt`（46.59 MB）：RoboParty RP1，MLP，关节参考；
  3. `checkpoints/rp1_dh116s.{pt,onnx,yaml}`（原 `rp1_dh116s_g3` 已在 commit `6b71c95` 升级替换为叠加 15k 步足部扭转摩擦微调的新版权重）：仅限 RP1 + DH116S 灵巧手的 6 关键点（`ref_kp`）+ `hold` + `load_est` 权重。
  - **关键避坑**：官方**尚未释出 G1 的 `--interface sparse5` 权重**，也**未释出 G1 的 `--terrain` 权重**。但单张 24 GB RTX 4090 从头训练 G1 `sparse5` MLP 策略仅需 **约 31 分钟**（12,000 iters，显存峰值 <23.4 GB）。
- **`checkpoints/g1_mlp.pt` 精确训练参数（核自 `README.md` 与 `src/partymimic/train.py`）**：
  - 使用 **Project-Page Recipe**（seed 0，12,000 iters，单卡 RTX 4090 约 31 min）：
    - 网络与观测：`--robot g1mj`、`--interface joint`、默认 MLP、`--obs_err kp`、`--goal_frames 10`、`--hist 10`；
    - 核心超参：`--num_envs 4096`、`--horizon 32`、`--pi_opt muon --wm_opt muon --muon_wd 0.1`、`--std_scale 0.35`、`--wrist_kernel 0.5`、`--wrist_payload 2.0`（25% 空载）、`--action_noise 0`、`--v_clip 10 --v_clip_raw`、`--wm_guard 5 --v_guard 5`、`--reset_alloc lp --start_alloc lp --alloc_lambda 0.15 --motion_prior ...`；
    - **未开启新版默认部署项**：训练时关闭了指令延迟（`--act_lag 0,0`，新版默认 `1,4`）、腕部骨盆系核（`--wrist_frame world --wrist_std 0 --wrist_ori_kernel 0`）以及静态物理 DR（`--dr_solref "" --dr_armature "" --dr_damping "" --dr_torsion ""`）。若对 `g1_mlp.pt` 做 `--init` 微调，必须显式传入上述参数保持结构一致。
- **是否加了 `--terrain`？**
  - **否**，`g1_mlp.pt` 为**平地（flat ground）训练**。官方 `--terrain` 实验使用另一套全量 `g1_bones_full`（130,026 条切片 / 264 h，需 48 GB 卡、实占 26.3 GB 显存）且未发布权重。对于本项目的 `T1`–`T5` 任务，平地版 `sparse5` + 50 Hz 约束 IK（配 5–10 min `--init` 微调）完全够用。
- **训练参考数据规模（`data/motions/g1_mix`）**：
  - 共 **10,745 条切片、约 41 小时（50 Hz）**，全公开且可通过 `tools/data/build_library.sh g1` 重建（需在 HF 签 BONES-SEED 协议，约 23.5 GB）：
    - `BONES-SEED` 多样性子集：10,000 条；`KungfuAthlete`：635 条（另 308 条作 Extreme 测试集）；自采 `kneel_crawl`（MIT，随仓附带）：56 条；`LAFAN1` G1 重定向（`download_data.sh` 自带）：40 条；`XtremeMotion`：14 条。
- **新开源 `--grip` / `load_est` 源码剖析（2026-12-03 commit `6b71c95`）与常规抓取任务取舍**：
  - **源码本质（`src/partymimic/grip.py` + `networks.py` + `train.py`）**：并未在 MuJoCo 中生成真实刚体，而是在左右手掌碰撞体中心 $\mathbf{c}_L, \mathbf{c}_R$ 之间建立了一个**纯解析 1D 双掌虚拟挤压-摩擦重物模型**：
    - 仅在“双手位于骨盆前 $\ge 0.10\text{ m}$、**掌间距 $d \in (0.22, 0.80)\text{ m}$**、高度 $> 0.15\text{ m}$ 且间距稳定”的帧触发；
    - 通过单边弹簧正压力 $N = k\beta\,\text{softplus}((w_{\text{id}} - d)/\beta)$（$k \in [1500, 5000]\text{ N/m}$）与最大静摩擦 $C = 2\mu N$（$m \in [0.2, 6.0]\text{ kg}, \mu \in [0.4, 1.0]$）演化 1D 竖直滑移，经 `sim.data.xfrc_applied` 对双腕施加向外水平弹力 $\pm N\mathbf{u}$ 与向下重力 $-F/2$；
    - 观测增加 `hold[H]`，特权上下文 `xi` 扩展 12 维虚拟物体状态，策略内嵌 `[512, 256] -> 3` 的监督回归头 `pi.est` 预测 `[F/50N, N/50N, v_rel]`（`.detach()` 拼入 Decoder）；32 步想象推演每步计算 6 项滑移/掉落/过挤/漏缝/欠挤奖励（状态 detach 防刚度 BPTT 爆炸，保留单步手掌梯度）；官方微调代价为基座之后额外 **3×30k 步（~10 小时）**。
  - **常规抓取任务是否需要 `--grip`？——结论：不需要！**
    1. **物理机理错配**：单手/双手夹爪抓取（苹果、瓶子、抽屉、书本、脚踏投物）依赖**手指/夹爪闭合**，两手之间根本不存在 22–80 cm 的对向摩擦挤压力；若 `hold=0` 则多出死通道白耗算力，若误开 `hold=1` 反而会因 `w_gap`/`w_need` 惩罚强迫双手内收破坏精确抓取位姿；
    2. **默认自带 `--wrist_payload 2.0` 已完美够用**：核自 `src/partymimic/dr.py`，PartyMimic 默认训练已对**左右手腕各自独立**施加 $[0, 2.0]\text{ kg}$ 随机点质量 + 骨盆系 5 cm 腕部位置/朝向核（`--wrist_frame pelvis --wrist_std 0.05 --wrist_ori_kernel 0.5`）+ `--act_lag 1,4` 与静态 DR，零额外训练耗时（仍为 31 min）即可稳定对抗常规抓取负载与外力扰动；
    3. **零沉没成本热升级策略**：先不开 `--grip` 训出干净的 `g1_sparse5_base.pt`；仅当未来遇到**无提手大重箱（>2 kg）纯靠双掌摩擦夹持打滑**时，再调用开源 `train.py --init g1_sparse5_base.pt --grip`（内部 `grip_surgery()` 自动零初始化拓宽网络）做增量微调即可。

### 4.2 `Axellwppr/HITCH`（`hitch.axell.top`）开源边界与可复用宝藏

- **网页 5 个 Base Tasks 资产是否开源？**：**大部分未开源**。核查 [`Axellwppr/HITCH`](https://github.com/Axellwppr/HITCH) 的 `src/wbc_link_server/scenes/__init__.py`，目前仅注册了 2 个场景：`flat`（空地板）与 `tabletop_pick`（纯程序化 MuJoCo 几何原语拼接的桌/凳 + `cube/sphere/box/cylinder` + `bin/bucket/mat/disk`）。网页展示的双手搬箱、绕障导航、抽屉柜门、推拉房门等 Base Tasks 场景脚本与铰接资产均未释出。
- **真正可直接复用的核心代码宝藏**：
  - **完整解析行走生成器**：`src/wbc/skills/walking/`（`footsteps.py`、`generate.py`、`stance.py`、`trajectory.py`、`recovery.py`、`validation.py`、`walker.py`）——原生支持 `walk.target: [x, y]` 与 **自定义 1–12 个精确落脚点 `footsteps`（`side, xy, yaw_deg`）**；
  - **完整 50 Hz 约束全身 IK 规划器**：`src/wbc/helpers/`（`ik.py`、`ik_core.py`、`arm_ik.py`、`gait.py`、`posture.py`、`support.py`），直接支持骨盆高度 `height`（0.30–0.79 m）、躯干俯仰/偏航 `torso`、双手 `waypoints` 与手掌朝向；
  - **G1 + Dex3 灵巧手 MJCF**：`assets/g1/g1.xml` + `assets/g1/hands/dex3_1.xml`。
  - **工程收益**：本项目的 `planner/wb_ik_mink.py` 与 `planner/footstep_walk_gen.py` 可直接基于 `Axellwppr/HITCH/src/wbc/` 改造，将输出经 FK 转成 51D `sparse5` 喂给 `PartyMimic`，省去约 2 周底层调参。

### 4.3 5 个黄金任务（`T1`–`T5`）开源 MuJoCo 场景/资产精确复用表

| 黄金任务 | 现成开源状态 | 直接可借用的开源仓库与精确路径 / 任务名 | 改造工作量 |
| :--- | :--- | :--- | :--- |
| **`T1 FloorBoxLiftToTable`** | ✅ 完全现成 | 1. [`NVlabs/humanoidmimicgen`](https://github.com/NVlabs/humanoidmimicgen)（Apache-2.0，纯 MuJoCo）：`BoxLiftFloor` / `BoxLift` 及 `cardbox_a1/model.xml`、`lab_box_handles_v2/model.xml`、`factory_ergo_table/model.xml`；<br>2. [`Symbiosis-Robotics/HUMANO`](https://github.com/Symbiosis-Robotics/HUMANO)（MIT，纯 `sim_mode="mujoco"`）：`G1WholebodyGroundBoxPickTeleop-v0`（B-8/M-8）、`G1WholebodyGroundBoxToTableTeleop-v0`（A-6/S-16）。 | 几乎零改造 |
| **`T2 WalkOpenDrawerAndPlace`** | ✅ 完全现成 | 1. `Symbiosis-Robotics/HUMANO`：`g1_wholebody_drawer_open_teleop.py` + `G1WholebodyLongTableAppleToDrawerTeleop-v0`（L-1，铰接抽屉 `articulated:8` `bedside_table`，支持 HF / ModelScope 下载）；<br>2. [`swirl-uk/BiGym2`](https://github.com/swirl-uk/BiGym2)（纯 MuJoCo）：`bigym/envs/cupboards.py` + `props/cabintets.py`；<br>3. `RoboCasa` 标准铰接橱柜/抽屉 XML。 | 低（半天抽 XML 合并） |
| **`T3 PedalBinDrop` ⭐** | ⚠️ 无现成开源脚踏 XML | 核查实证：`HUMANO` / `SIMPLE` 的 `g1_wholebody_open_trash_can_teleop.py`（`articulated:5`）为下蹲**用手掀盖**，非脚踏连杆。<br>**双路径**：① **手写 ~50 行 MuJoCo MJCF（推荐）**：桶身 + `hinge` 桶盖 + 底部脚踏板，用原生 `<equality><joint joint1="pedal_joint" joint2="lid_joint" polycoef="0 -4.5 0 0 0"/></equality>` + `stiffness` 复位弹簧，5 分钟做成逼真脚踏桶；② 阶段 2 现成腿部交互任务可直接补测 `HUMANO` 的 `G1WholebodyBallKickTeleop-v0`（B-9/M-9）与 `L-8`（放球踢球）。 | 极低（1 小时内写完 MJCF） |
| **`T4 StepOverObstaclePick` ⭐** | ✅ 可极简拼装 | 1. [`carlosferrazza/humanoid-bench`](https://github.com/carlosferrazza/humanoid-bench)（纯 MuJoCo）：`basic_locomotion_envs.py` 中现成 `Hurdle`（跨栏）与 `Stair`；<br>2. `NVlabs/humanoidmimicgen`：`ObstacleAwarePickDrill`；<br>3. 在 `mjlab` 中只需向 `T1`/`tabletop_pick` 前方添加 1 条高度随机化（8–15 cm）静态横杆 `<geom type="box">`。 | 极低（30 分钟） |
| **`T5 TwoStageShelfTransfer`** | ✅ 完全现成 | 1. `NVlabs/humanoidmimicgen`：`BoxTableToShelf` + 工业货架 XML（`shelf_a12/model.xml`、`mobile_shelving_cart/model.xml`、`lab_shelf_board/model.xml`）；<br>2. `Symbiosis-Robotics/HUMANO`：`G1WholebodyTablePlateToShelfTeleop-v0`（A-2/S-12）、`G1WholebodyTableBookToShelfTeleop-v0`（L-19）、`G1WholebodyLongShelfBookToTableDrawerTeleop-v0`（L-20）。 | 几乎零改造 |

---

## 5. 后续可尝试的演进方向（FUSE 启发的可选后训练与评测扩展）

> **定位说明**：本节包含 Flexion **`FUSE`**（[官方技术博客](https://flexion.ai/news/fuse-a-new-post-training-paradigm-for-robot-learning)，2026-12；含 `OmniReset` `arXiv:2603.15789`、`AlphaNIST` `arXiv:2610.13354`）与数据采集实操中梳理出的 **P1/P2 非紧急工程优化储备项**。**均不阻塞 MVP v2.4 主闭环与 P0 1D 验收**，留作跑通首个 VLA 闭环后的后续排期或冲顶消融点。

1. **优先尝试 1（最高 ROI）：模块 3 `State-Fork` 升级 — `OmniReset` 多阶段重置缓存 + `AlphaNIST` SGS 能力边界采样**
   - **痛点**：长时程任务（`T2` 开抽屉放物、`T5` 两段货架转运、`HUMANO` Long-Horizon）在在线闭环采错时，若每次都从 $t = 0$ 从头走起，大量 4090 算力会浪费在已经熟练的前半段行走上，导致后半段精细接触失败样本极度稀疏。
   - **`OmniReset` 多阶段重置缓存（Multi-Stage Reset Cache）**：
     - 在模块 1 采集成功示范及模块 3 自救成功时，将每个子阶段的里程碑物理快照（如“走到柜前”、“抽屉拉开后”、“抓起物体离桌后”、“单脚踩开桶盖瞬间”）经 `mj_getState` 写入分层重置池 $\mathcal{B}_{\text{reset}} = \{s_0^{(j)}\}$；
     - 后训练 rollout 与在线采错直接从中间里程碑启动，把后半段高难度接触阶段的样本吞吐量放大数倍。
   - **`AlphaNIST` Success-Guided Sampling（SGS）能力边界采样**：
     - 在线维护每个重置态/场景变体的策略滑动成功率 $\hat{p}_j$，按方差最大化分布进行优先级采样：
       $$P\!\left(s_0^{(j)}\right) \propto \hat{p}_j\,(1 - \hat{p}_j) + \epsilon$$
     - 自动把有限的单卡仿真预算聚焦在**“似会非会（$\hat{p}_j \approx 0.5$）”的能力边界态**，跳过已全会（$\hat{p}_j \approx 1$）与彻底无解（$\hat{p}_j \approx 0$）的无效 rollout；与模块 3 现有的 `State-Fork + Sim-OPD + AFIL` 完全正交叠加。

2. **优先尝试 2：模块 1 5D 物理组合增广（Physics-Combinatorial Scaling）**
   - 借鉴 FUSE “以物理组合覆盖取代纯视觉堆量”的思路，在模块 1 批量回滚生成阶段，沿 5 个正交物理轴做组合随机化：**物体质量/质心偏移、表面摩擦系数、铰接阻尼/复位刚度、目标位姿与障碍布局、视觉材质/光照**，直接拉高 `HUMANO-Plus` 7 项 OOD 评测的物理泛化下限。

3. **优先尝试 3：Per-Pose OOD Gap 诊断指标**
   - 除常规整体成功率外，借鉴 FUSE 细粒度评估范式，分桶统计**“同位姿 ID vs. 位姿偏移 OOD”成功率衰减曲线（Per-Pose OOD Gap）**及各子阶段失败归因占比；既能作为论文的强可视化诊断图，又可直接反馈驱动 SGS 的场景采样权重。

4. **优先尝试 4：跨本体零重标泛化实验（Unitree G1 → RoboParty RP1）**
   - `PartyMimic` 原生同时支持 `g1mj` 与 `rp1`，且我们的对象中心关键帧 $\mathcal{K}_m$ 与 `sparse5` 5 点相对表征天然具备高度跨本体几何不变性；后期可直接复用同一套 S1/S2 稀疏关键帧技能库在 RP1 上复跑数据引擎与 VLA，作为顶会论文的强力跨本体泛化背书。

5. **后续工程优化储备清单（P1/P2，源自首轮采数联调，暂不阻塞 P0 闭环）**
   - **① 跨块平滑窗宽与脚高保护**：将同步无 RTC 跨块混合窗由 3–5 帧放宽至 **`6–10` 帧（120–200 ms）五次样条/SLERP**（L-9 实测可将关节冲击由 `3.6°/tick` 降至 `0.44°/tick`），并给解码脚踝高度加 `ankle_z >= 0.032 m` 平滑下界保护；
   - **② 原始落盘补存速度与元信息**：补录 `obs.qvel (29)`、`obs.base_ang_vel_b (3)`、`obs.base_lin_vel_b (3)`、`obs.hand_q`、`meta.task_prompt`、`meta.stage_id`（注：VLA 策略网络优先仅喂真机原生可得的 `q/qvel/base_ang_vel_b`，避免依赖仿真特权 `base_lin_vel_b`）；
   - **③ `DeploySparse5` ONNX 与安全盾推理细节**：还原 `(11, 6, 7)` 时为丢弃的 `head_pos` 填充有限值（如 `ref[:, 1, :3] = ref[:, 0, :3]`）过 `isfinite` 校验；底层训练留存完整 `.pt`（含 WorldModel/Critic）；Best-of-N 采样复用 1 次 VLM 前向 KV Cache 仅批跑 170M 动作专家；
   - **④ `λ₀-2B` 双路状态注入布局对齐消融**：在单任务上做 2 小时轻量对照（严格对齐预训练 44D 顺序的 `discrete_vlm` + 连续 `action_encoders["6"]` vs. 纯连续动作专家注入），确认最优状态通道；
   - **⑤ 轻量视觉域随机化**。基于统一的 `640 × 360` 输入验证灯光、纹理和相机外参的小幅随机化。

---

## 6. 给后续对话 / 编程智能体的直接起步清单（Next Actions）

若将本文档交给新对话或编程智能体直接开工，按以下严格顺序推进 **P0 1D 验收闭环 → 批量采集 → Week 3–4 MVP 闭环**：

1. **Day 1（零训练跑通端到端执行验证）**：
   - 拉取 `Roboparty/PartyMimic`，先直接用现成的 `checkpoints/g1_mlp.pt`（关节模式）+ 复用 `Axellwppr/HITCH` 的 `src/wbc/helpers/ik.py` 与 `src/wbc/skills/walking/`（原生输出 29 关节 50 Hz 参考），当天在 MuJoCo 里跑通“解析行走 + 约束全身 IK → `PartyMimic` 跟踪”。
2. **Day 2（单卡 31 分钟训出真正要用的 G1 `sparse5` 底层）**：
   - 先用 `LAFAN1`（40 clips）+ `kneel_crawl`（56 clips）做 5 分钟冒烟验证，再基于 `g1_mix`（41 h）用新版默认部署配方（带 `--act_lag 1,4` 与静态 DR，默认 `--wrist_payload 2.0`、**不开 `--grip` 与 `--terrain`**）训练 G1 `sparse5` 权重：
     ```bash
     bash scripts/train.sh logs/g1_sparse5 --robot g1mj --interface sparse5 --motion_dir data/motions/g1_mix --seed 0
     ```
   - 封装 `controllers/partymimic_sparse5_wbc.py`（实现 `50×53D` 混合块锚定系 → 队列 XY 续接 → `DeploySparse5` 11 帧滑窗 3 步 $\mathrm{SE}(3)$ 转换），把 HITCH IK/行走输出经 FK 导出世界系 6 关键点参考，再用少量合成轨迹做 5–10 min `--init` 微调将跟踪成功率拉升至 $>95\%$。
3. **【当前最优先 P0】1D 口径闭环测试与采集器改造推进方案（在批量采数与训 VLA 之前必须先过双门！）**：
   - **P0-Step 1（L-9 动作回归）**。用 `plan_a --local-recovery --vla-check` 采集，验证任意起点标签、首块指令原点、50/15 与 50/20，以及尾块掩码。验收与复现命令见 [L-9 交接文档](docs/vla_handoff_1d_sliding_window.md#五现行-plan-a-的采集补步和验收)。
   - **P0-Step 2（1–2 天，A-3 主线同步迁移 + 统一双门入库）**：将 `main` 分支 A-3 采集器同步迁移至**方案 A（纯 1D 足步重规划与腕部离线补偿）**，彻底移除逐帧隐藏前瞻反馈（在线 `nav_vel` 未来帧胡萝卜、`w_offsets` 逐帧漂移与段末 lookahead 截断）；在统一采集导出器中硬绑定 **两道入库验收门（门 ① 整轨 1D 滑窗重放 + FK 证书 + 足撞 $\le 1.0\text{ N}$；门 ② Oracle Chunked-VLA 闭环通过）**。
   - **P0-Step 3（批量采数）**：在 L-9、A-3 及 `T1`–`T5`（从 `NVlabs/humanoidmimicgen` / `HUMANO` / `BiGym2` 组装，离线 S1/S2 产出静态 `skills/*.json`，MVP 期先 Bypass `perception_gate`）上批量合成每任务 **150–200 条**全部通过 P0 双门的干净 1D 轨迹，按 **1.1 节 50 Hz 世界系 $\mathcal{W}$ Schema** 落盘。
4. **Week 3–4（`λ₀-2B` 无 RTC 极简闭环微调 + 安全盾 + 闭环自救提点 + `HUMANO` 主实验）**：
   - 基于 `LambdaHumanoid/openlambda` 与 **`lambda-humanoid/lambda0-midtrain-100k`**，通过 `extend_specs()` 新增 `id=6` (`robot_partymimic_sparse5`, 50 步 @ 50 Hz × 53D) + 开启双路状态注入 + 挂接 `IMPEL` 6 点先验；**MVP 期统一关闭训练期 RTC（`runner` 传 `"rtc": false` / `--no-rtc`，`engine` 传 `--rtc_max_delay 0`）**，仅保留一/二阶时序平滑正则（归一化沿块内时间共享，见 §1.2(2)）；
   - **阶段 A 快跑（建议先拿最稳的 L-9 单任务打通首个纯视觉闭环！）**：在 4× 48 GB 4090 上并行单任务微调（`--freeze_vlm --no-rtc --trainable_action_space_ids 6`，2–4 h/任务），在本机 4070 SUPER (12 GB) 上拉回 BF16 权重（~5 GB）联调纯 MuJoCo **无 RTC 同步串行闭环**（每块预测 50 步、执行前 $T_{\text{exec}}=15\text{–}20$ 步 + 第 0 帧 XY 归零 + 队列 XY 续接混合）；
   - **阶段 B 主表**：合并 5–8 任务（750–1,600 条）在 4× 4090 上联合训练（`--no-rtc`，`freeze_steps=2000` 后放开 VLM `vlm_lr_coef=0.1` 或 LoRA），并在 1–2 个任务补 `GR00T N1.7-3B` 纯 BF16 底座无关对照；
   - 接入冻结 `PartyMimic WorldModel + Critic` 零梯度 Best-of-$N$ 安全盾验证防跌倒收益；
   - 启动 `state_fork_runner.py` 采集在线失败与恢复数据，**切回 `--freeze_vlm --no-rtc`** 依次验证 **Phase 1 `Sim-OPD`**（$\rho=0.3$）与 **Phase 2 `AFIL` 负向排斥头**；
   - 编写 ~150 行 `humano_wbc_adapter.py` 切入 `HUMANO` + `HUMANO-Plus` 刷顶会主实验表；
   - **可选二期 / 真机演进项**。扩展混合窗、速度字段和视觉域随机化。在大随机化场景验证 `perception_gate.py`。异步 RTC 按 §1.2(2) 搬运旧队列前缀，并在 50 Hz 动作和 30 Hz 相机下实测时延。
