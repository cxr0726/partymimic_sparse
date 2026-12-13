# EvoKeypoint-VLA（L-9）进展、Freeze VLM 评测诊断与系统优化分析

> 更新日期：2026-12-12  
> 适用分支：`partymimic_sparse`（`agy-dev`） + `lambda_sparse`（`dev`，最新提交 `18666f7`）  
> 核心任务：Unitree G1 + Dex3 长时程全身移动操作 **HUMANO L-9**（走到篮前 → 举篮 → 抱篮走到桌前 → 放篮上桌 → 右手抓取 6 cm 小红苹果 → 放入篮内稳定持握）

---

## 一、VLA 当前整体进展与技术基线

### 1.1 分层架构与接口契约

项目采用**“冻结统一全身底层 WBC + 高层 VLA 预测稀疏关键点块”**的分层架构：

| 层级 | 模块 | 关键规格 |
| :--- | :--- | :--- |
| **底层 WBC（冻结）** | `PartyMimic sparse5` (`sparse5.onnx`) | 50 Hz 闭环控制，消费 11 帧世界系 6 刚体关键点滑窗 `(11, 6, 7)`，输出 G1 29-DoF 关节目标；双 Dex3 手采用 1D 开合协同 PD 驱动 |
| **高层 VLA** | `λ₀-2B`（`lambda0-midtrain-100k` 初始化） | `Qwen3.5-2B` 24 层 VLM + 24 层 `LayerwiseActionExpert`（`hidden=768`，逐层融合 Qwen 全部 24 层隐状态），总参数 ~2.2B |
| **视觉观测** | 单目头部相机 `ego`（挂载于 `torso_link`） | `640 × 360` RGB，`fovy = 77.6°`，焦距 `fx = fy = 224.07 px`，下倾 `47.6°`；当前为纯 MuJoCo 固定素模桌面、固定光照、`castshadow="false"` |
| **本体状态** | 46D HUMANO 顺序本体（`id=6` 双路注入） | `22 腿腰左臂 + 7 左手(字母序) + 7 右臂 + 7 右手(字母序) + 3 投影重力`；同时以 256-bin 离散文本 token 喂给 VLM，并直通连续 `action_encoders["6"]` |
| **动作空间** | `id=6` `robot_partymimic_sparse5`（50 步 × 53D） | 混合 chunk-anchored 坐标系（`cmd_pelvis_xy + meas_yaw + world_z`）：`pelvis_pos(3) + pelvis_rot6d(6) + head_rot6d(6) + 4×limb(pos3+rot6d6) + hand(2)`；`quantile_q01_q99_v1` 归一化，Flow Matching `velocity` 预测 |
| **闭环评测** | `partymimic/evokeypoint/l9/vla_eval.py` | 同步非 RTC（`--no-rtc`），默认 `execute=15`（0.30 s）、`blend=4`、`ode_steps=10`、`ankle_z_min=0.032 m`，实时审计 200 Hz 足间力与触桌力 |

### 1.2 近期关键里程碑

1. **数据集 `v1 → v2`（`l9_v2_stage3_bundle`，100 条随机布局）**：
   - 修复 L-9 篮前 1.58 s 马尔可夫死锁停顿，收紧桌前放置净空，下压 Stage 2 苹果抓握 Z 高度 8 mm（commit `c516c37`），对齐 46D HUMANO 本体顺序（commit `e705be1`）；
   - 同步落盘 `meta.stage_id`（含 `stage2_apple = 4`）与 6 通道特权参与度 `label.impel_engagement`（尚未接入训练损失与采样权重，零重导出即可直接启用）。
2. **`Freeze VLM` 基线完整跑完 40k 步**：
   - 配置文件：`lambda_sparse/configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k.train.json`（`freeze_vlm=true`, `bs=8×grad_accum=4`, `iters=40000`, `ema_decay=0.0`, `spatial_image_aug=true`）；
   - 已完成 `ckpt-20000` 与 `ckpt-40000` 全量 24 局闭环评测及腕–苹果斜率定量分析（见第二、三节）。
3. **第一轮核心架构升级已落地并启动训练（`lambda_sparse@dev` commit `18666f7`）**：
   - 新增可配置开关 `spatial_image_aug`（在 `image_augmentation.py`、`dataset.py`、`engine.py`、`runner.py` 贯通），支持对单目精抓相机关闭 `RandomCrop(0.95) + RandomRotation(±5°)`，仅保留 `ColorJitter`；
   - 更新并启动 48GB 4090 全量微调 VLM 实验 `sparse5_midtrain100k_fullft.train.json`（从 `lambda0-midtrain-100k` 启训，`freeze_vlm=false`, `vlm_lr_coef=0.1`, `warmup_steps=500`, `spatial_image_aug=false`, `iters=20000`, `save_interval=5000`, `bs=4×grad_accum=8`, `gradient_checkpointing=false` + `action_expert_gradient_checkpointing=true`，实测显存 **37 GB**、速度 **`3.9 s/it`**，全量 20k 步约 **22 小时**）。

---

## 二、Freeze VLM 已测 Checkpoint 闭环评测汇总

评测协议：固定 15 条训练集布局 + 9 条未见验证集布局（共 24 局，含与 `v1` 严格同分布配对的 12 训 + 6 验 = 18 局），固定种子、相同底层 ONNX 与 `execute=15, blend=4`。

### 2.1 全阶段闭环指标总表

| 评测集 | 指标 | `v1 ckpt-20k`（冻 VLM） | `v2 ckpt-20k`（冻 VLM） | **`v2 ckpt-40k`（冻 VLM，匹配视觉）** | `v2 ckpt-40k`（speed-up OOD 视觉） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **训练集**<br>(12 配对 / 15 全量) | 举篮 (`basket_lifted`) | 9/12 (75.0%) | 13/15 (86.7%) *(配对 11/12=91.7%)* | 13/15 (86.7%) | 12/15 (80.0%) |
| | 放篮上桌 (`basket_on_table`) | 9/12 (75.0%) | 13/15 (86.7%) *(配对 11/12=91.7%)* | 13/15 (86.7%) | 10/15 (66.7%) |
| | 抬果 (`apple_lifted`) | 2/12 (16.7%) | 2/15 (13.3%) *(配对 2/12=16.7%)* | **6/15 (40.0%，3×↑)** | 0/15 (0.0%) |
| | 端到端完整成功 | 1/12 (8.3%) | 2/15 (13.3%) *(配对 2/12=16.7%)* | **6/15 (40.0%，3×↑)** | 0/15 (0.0%) |
| **未见验证集**<br>(6 配对 / 9 全量) | 篮前彻底死锁 | 4/6 (66.7%) | **0/9 (0.0%)** | **0/9 (0.0%)** | — |
| | 举篮 / 放篮上桌 | 1/6 (16.7%) | 9/9 / 8/9 (88.9%) *(配对 6/6=100%)* | 8/9 / 8/9 (88.9%) | 6/9 / 6/9 (66.7%) |
| | 端到端完整成功（配对 6 / 全 9） | 0/6 (0.0%) | 2/6 (33.3%) / 2/9 (22.2%) | **4/6 (66.7%) / 5/9 (55.6%，2.5×↑)** | 0/6 / 0/9 (0.0%) |
| **全量合计**<br>(18 配对 / 24 全量) | 放篮上桌 (`basket_on_table`) | 10/18 (55.6%) | 21/24 (87.5%) *(配对 17/18=94.4%)* | **21/24 (87.5%)** | 16/24 (66.7%) |
| | **端到端完整成功** | 1/18 (5.6%) | 4/24 (16.7%) *(配对 4/18=22.2%)* | **11/24 (45.8%，2.75×↑)** | **0/24 (0.0%)** |
| | 抬果 → 入篮转化率 | 1/2 (50.0%) | 4/4 (100.0%) | **11/11 (100.0%)** | — |
| | 摔倒 / 200 Hz 足间力 | 0/18, 0.0 N | 0/24, 0.0 N | **0/24, 0.0 N** | 0/24, 0.0 N |

**`v2 ckpt-40k` 成功明细**：
- **未见验证集 5/9 成功**：`ep2_full_s301`（1189 拍）、`ep2_full_s303`（1158 拍）、`ep2_full_s305`（1274 拍）、`ep2_moderate_03`（1397 拍）、`ep2_vla_0106`（1307 拍，且苹果极远 **`x = +0.475 m`**）。
- **训练集 6/15 成功**：`0003 / 0005 / 0040 / 0060 / 0070 / 0075`（均 1155–1407 拍，含远端 `0060` `x = +0.452 m`）。

### 2.2 宏观评测结论

1. **Stage 1（行走、举篮、搬运、放篮）与 Stage 2 后半段（抬果入篮）已高度成熟**：全量 24 局 `0` 摔倒、`0.0 N` 200 Hz 足间力、篮前死锁 `0%`、放篮上桌 `87.5%`、只要成功抓起苹果则 `11/11 (100%)` 稳稳入篮。
2. **余弦退火后半程收敛收益巨大**：`v2` 在 `20k` 步时处于 `40k` 余弦曲线半山腰（LR 仍为 `0.505×` 且无 EMA），精抓末段抖动严重；完整退火至 `40k` 后，端到端成功率直接暴涨 **2.75×（16.7% → 45.8%）**。
3. **无过拟合，属于典型的“冻结 VLM + 空间增强噪声”下的欠拟合**：训练集 `40.0% (6/15)` 甚至低于未见验证集 `55.6% (5/9)`，证明模型并没有死背训练集布局，而是空间精定位上限被卡死。
4. **视觉 OOD 脆弱性拉响红灯**：`speed-up OOD` 视觉下抓苹果从 `45.8%` 直接归零（`0/24`），说明单着色器无 DR 仿真数据训出的策略对小目标视觉域偏移极度敏感。

---

## 三、定量诊断：腕–苹果回归斜率、向均值回归与失败分桶

### 3.1 实测骨盆坐标系下首次右手闭合回归分析

训练数据（`l9_v2` 100 条）中，苹果 `(x, y)` 均值 `(0.380, -0.215) m`、标准差 `5.4 / 5.0 cm`、变化范围 `28 / 32 cm`；右腕相对苹果偏移稳定为 `(-10.6, +1.9, +12.4) cm`（标准差 `2.3 / 2.7 / ~1.0 cm`，10.6 cm 为腕关节到掌心的固定几何偏置），说明**训练数据本身严格随苹果移动，不存在“固定抓取位姿”问题**。

| 组别 | 样本数 `n` | `x` 斜率 / 相关系数 `r` | `y` 斜率 / 相关系数 `r` | 相对理想偏移 `(dx, dy, dz)` | 水平总距中位数 `\|wr-ap\|_xy` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **训练真值（`l9_v2`）** | 100 | **0.90 / 0.91** | **1.02 / 0.97** | `(0.0, 0.0, 0.0) cm` | 11.1 cm（最大 14.2 cm） |
| `v2 ckpt-20k`（首批 trace） | 7 | 0.32 / 0.74 | 0.62 / 0.83 | —（苹果 `x` std `6.8→腕 2.9 cm`） | 15.1 cm |
| `v2 ckpt-40k`（同批 7 例） | 7 | 0.56 / 0.87 | 0.55 / 0.58 | — | 12.3 cm |
| **`v2 ckpt-40k` 全量 (`bTbl=1`)** | 21 | **0.58 / 0.83**<br>*(训 0.65 / 验 0.52)* | **0.76 / 0.77**<br>*(训 0.81 / 验 0.71)* | **`(-1.4, +2.1, +0.4) cm`**<br>*(中位 `\|err_xy\| = 3.1 cm`)* | **12.5 cm** |
| ├ 其中 **11 条成功局** | 11 | **0.89 / 0.97** | **0.82 / 0.94** | `(-0.7, +1.1, +0.1) cm` *(中位 2.2 cm)* | 11.9 cm |
| └ 其中 **10 条 `bTbl=1` 失败局** | 10 | 0.32 / 0.65 | 0.59 / 0.63 | **`(-2.3, +3.2, +0.7) cm`** *(中位 6.4 cm)* | 13.8 cm |

### 3.2 贝叶斯误差变量（Errors-in-Variables）反演

在 Flow Matching / L2 回归目标下，若策略从视觉中估计目标位置的**等效定位噪声标准差为 $\sigma_{\text{vis}}$**，训练集目标先验标准差为 $\sigma_{\text{prior}}$，则最优条件期望预测必然表现为“向均值回归”，斜率按如下公式衰减：

$$\beta_{\text{rel}} = \frac{\beta_{\text{policy}}}{\beta_{\text{data}}} = \frac{\sigma_{\text{prior}}^2}{\sigma_{\text{prior}}^2 + \sigma_{\text{vis}}^2} \implies \sigma_{\text{vis}} = \sigma_{\text{prior}} \sqrt{\frac{1 - \beta_{\text{rel}}}{\beta_{\text{rel}}}}$$

代入实测值反演：
- **`v2 ckpt-20k`**：`y` 相对斜率 `0.62/1.02 = 0.61` $\Rightarrow \sigma_{\text{vis}, y} \approx \mathbf{4.0\text{ cm}}$；`x` 相对斜率 `0.32/0.90 = 0.356` $\Rightarrow \sigma_{\text{vis}, x} \approx \mathbf{7.3\text{ cm}}$。
- **`v2 ckpt-40k`（全量 21 例）**：`y` 相对斜率 `0.76/1.02 = 0.745` $\Rightarrow \sigma_{\text{vis}, y} \approx \mathbf{2.9\text{ cm}}$；`x` 相对斜率 `0.58/0.90 = 0.644` $\Rightarrow \sigma_{\text{vis}, x} \approx \mathbf{4.0\text{ cm}}$，与实测中位平面误差 **`3.1 cm`** 高度吻合。

### 3.3 剩余 13 条失败局（+ OOD）的精确分桶

| 失败桶 | 占比 | 典型案例与定量表现 | 本质特征 |
| :--- | :---: | :--- | :--- |
| **桶 A：2–4 cm 擦边抓空** | **8 / 13 (61.5%)** | `0010 (-3.1, -0.7) cm`、`0080 (-2.9, +0.4) cm`、`0035 (-2.6, +1.9) cm`；多例已碰果（`aL = 0.3–0.8 cm`） | **存在一致的系统性单向偏移 `(-2.3, +3.2, +0.7) cm`**（偏短、偏左向篮子回拉、微高 6 mm）；首次抓空后重试发散漂移 12–24 cm |
| **桶 B：跨阶段站位偏远超界** | **2 / 13 (15.4%)** | `ep2_full_s302` 实测 `ap_x = +0.573 m`（超训练集上限 `0.552 m`，手腕饱和于 `0.342 m`）；`ep2_vla_0105` `ap_x = +0.467 m` 差 `-6.3 cm` | Stage 1b/1c 桌前停靠少走 5–8 cm 不影响放篮（30 cm 容差），却把苹果推出 Stage 2 原地伸臂物理极限，且数据中无桌前补步 |
| **桶 C：桌前抓篮微偏滑脱** | **3 / 13 (23.1%)** | `0001 / 0090` 提手滑脱（`bLift = 2.0–2.2 cm`）后空手起立；1 例放篮前犹豫超时 | 与桶 A 同源，同属 ~2 cm 末端视觉定位误差 |
| **桶 D：视觉 OOD 失效** | `speed-up OOD` **0/24** | 放篮上桌掉至 66.7%，抓果从 45.8% 归零至 0.0% | 无视觉 DR 导致 Action Expert 记住单一渲染器下的精确像素特征 |

---

## 四、根因机制深挖（源码审计 + 几何投影 + 2026 文献依据）

### 根因 1：【代码级隐形杀手】对唯一抓取相机施加了破坏几何的 `RandomCrop(0.95) + RandomRotation(±5°)`

- **源码证据**：`lambda_sparse/src/openlambda/data/domain_handler/sparse5.py` 第 380 行默认以 `camera_name="main"` 调用 `image_aug(...)`，命中 `image_augmentation.py` 中 `if "wrist" not in camera_name.lower():` 分支，对每张训练图施加 **95% 随机裁剪并缩回原尺寸（平移 + 5% 缩放）+ ±5° 随机旋转**。
- **针孔几何定量核算**（按 `partymimic_sparse/src/partymimic/evokeypoint/l9/scene.py` L122–135 精确参数：`f = 224.07 px`, `640×360`, 下倾 `47.6°`，在苹果均值 `(0.380, -0.215) m`、距相机 `0.52–0.69 m` 处）：
  - 苹果视直径仅 **`24–32 px`**（**还不到 Qwen3.5 经 2×2 合并后 1 个视觉 token `28–32 px` 的宽度**）；
  - 苹果每移动 **`1 cm`**：深度 `x` 仅移动 **`dv ≈ 3.1–3.7 px`**，横向 `y` 仅移动 **`du ≈ 3.2–4.3 px`**（`2–3 cm` 擦边误差在画面上仅 **`6–11 px`**）；
  - 而 `RandomCrop(0.95) + RandomRotation(±5°)` 在保持动作标签完全不变的情况下，直接向苹果像素坐标注入了 **`u` 方向 `σ ≈ 10 px`、`v` 方向 `σ ≈ 7 px`** 的随机噪声——**等效凭空叠加 `σ_x ≈ 2.1 cm`、`σ_y ≈ 2.7 cm` 的假标签位置噪声**，再叠加 `5%` 随机缩放（等效 `~3.5 cm` 视直径深度假抖动）。
- **实测印证**：`v2 ckpt-40k` 退火到位后的中位平面误差 **`3.1 cm`**，恰好卡死在这套空间增强强行制造的 **`~2.5–3.1 cm` 噪声底**上。`π₀.₅` 之所以敢对主视角做裁剪旋转，是因为它有不做空间裁剪的腕部相机兜底；而我们只有这一个头部单目相机。

### 根因 2：【架构级误配】`λ₀` 属联合预训练 `π` 系架构，冻结 VLM 锁死了“像素 `v` × 躯干俯仰”深度标定

- **代码与文献依据**：
  - 核查 `lambda_sparse/src/openlambda/recipes/{pretrain,midtrain,posttrain}.json`：`λ₀` 在 pretrain/midtrain（`vlm_lr_coef=0.1`）与官方 posttrain（`vlm_lr_coef=1.0`）中**全程联合训练 VLM 与 `LayerwiseActionExpert`**，架构机制属于 `π` 系而非预训练即冻 VLM 的 `GR00T` 系。
  - 2026 年 11 月大规模 VLA 微调样本效率研究 **[arXiv:2611.09964](https://arxiv.org/abs/2611.09964)**（6 模型、120 组微调、55 万次评测）实证：冻结 VLM 对预训练冻 VLM 的 `GR00T N1.5–N1.7` 几乎无损（最多 -6 pp），但对联合预训练的 `π₀ / π₀.₅` 是灾难性的——**Spatial 空间套件暴跌 23 pp，Long 长时程套件从 85%/98% 腰斩至 30%/47%**。
- **为什么前后深度 `x`（斜率 0.58）始终比横向 `y`（斜率 0.76）更差？**
  - 横向 `y` 与图像横坐标 `u` 近似一维线性对应，不太受躯干俯仰角波动影响；
  - 前后深度 `x` 在单目视角下**与躯干俯仰/骨盆高度强耦合**（躯干多前倾 2°，苹果 `v` 坐标偏移 `~8 px`，等效 `2.5 cm` 深度差），且当前 `l9/scene.py` 桌面是**纯色无纹理棕色块**、灯光设为 **`castshadow="false"`（无接触阴影）**，缺少纹理透视梯度与接触阴影。
  - 准确反解骨盆系 `x`，必须在 Qwen3.5 24 层内部把 **视觉 token（`v`、桌边）与 256-bin 离散本体 token（躯干俯仰/腿姿）** 做跨模态标定；`freeze_vlm=true` 把这 24 层标定通路完全锁死了。

### 根因 3：【梯度与模态失衡】本体捷径 + 53 维均匀 MSE 导致核心抓果梯度仅占 `~0.23%`

- **本体捷径（Proprioception Shortcut）**：`heterogeneous_action_space.py` 将 46D 连续 `proprio` 直接拼接到全部 50 个 action tokens 中直通动作头，而视觉信号隔着冻结 VLM 的跨注意力传入。ICLR 2026 **[GAP (arXiv:2602.12032)](https://arxiv.org/abs/2602.12032)** 明确指出，视觉-本体策略在运动连贯阶段（行走/搬运）会高度依赖本体惯性，进入运动转折与视觉精定位阶段（Stage 2 伸手抓果）时严重欠用视觉——这直接解释了失败局中右手受放篮松手惯性拉扯而偏左 **`dy = +3.2 cm`**、偏短 **`dx = -2.3 cm`** 的系统偏置。
- **53 维等权稀释 + 帧数稀释**：`action_loss.py` 对 53 维采用完全均匀 MSE，`right_wrist_x` 仅占 `1/53 (1.89%)`；叠加全轨 1,000–1,400 帧中 Stage 2 抓苹果仅占 `~12%` 帧数，**决定任务成败的抓果 `right_wrist_x` 仅贡献总训练梯度的 `~0.23%`**。

### 根因 4：【数据密度与结构】100 条尾部稀疏 + 零重试恢复样本 + 缺乏视场约束

- **100 条低于精抓尾部甜点区**：[OneExo (arXiv:2612.10940)](https://arxiv.org/abs/2612.10940) 与 [Zero-HLM (arXiv:2610.35075)](https://arxiv.org/abs/2610.35075) 共同证实，单任务 100 条仅是起步线（`OneExo` `Sim-100 = 35%`），扩至 **500–800 条**（尤其是操纵段高密度覆盖，`OneExo` Table 5 证明 **`Locomotion : Manipulation = 1 : 4`** 效率与成功率最优）才是稳定起飞拐点。当前 100 条铺在 `28×32 cm` 苹果域内，`x > 0.46 m` 远端尾部仅有约 3–6 条样本。
- **零重试样本导致首次失手即 OOD 发散**：100 条训练数据全部是一次成功，从未见过“右手已贴近苹果但闭合抓空”的状态，导致第二、三次重试漂移 12–24 cm 甚至去抓篮子。这与 [SimVLA (arXiv:2610.11248)](https://arxiv.org/abs/2610.11248) 引入 `SimDeploy` 在策略回放以及本蓝图 Module 3（`State-Fork + Online WB-IK + Sim-OPD`）的动机完全一致。
- **IK 缺少显式 $\mathcal{L}_{\text{fov}}$ 视场约束**：[OneExo](https://arxiv.org/abs/2612.10940) Table 2 消融显示，标准 IK 有效率仅 50%，加入分组姿态正则 $\mathcal{L}_{\text{post}}$（+12.82%）与视场安全边距代价 $\mathcal{L}_{\text{fov}}$ 后跃升至 75.39%；目前我们仅在 `t=0` 检查篮子可见性，未在 `ik.py` 中对全过程苹果/双腕视野边距加软约束。

### 根因 5：【推理开环滞后与零视觉 DR】

- **开环执行滞后**：`vla_eval.py` 默认 `execute=15`（300 ms 开环），下探闭合最后 0.3 s 内不重看画面，容易叠加 1–2 cm 的 PD/WBC 跟踪滞后（与实测 `dx=-1.4 cm, dz=+0.4~0.7 cm` 一致）。
- **零视觉 DR 与单着色器过拟合**：`speed-up OOD` 视觉下 `0/24` 直接证明，缺乏光照/颜色/纹理/阴影随机化或 3DGS 真实渲染桥接时，小目标精定位策略几乎不具备跨渲染器或跨真实环境的视觉鲁棒性。

---

## 五、系统化可优化点、对应依据与实施路线图

### P0 阶段：零重新采数，直接在现有 100 条 `l9_v2` 数据上立竿见影

| 编号 | 优化点 | 具体方案与代码位置 | 对应依据 | 预期收益与检验指标 |
| :--- | :--- | :--- | :--- | :--- |
| **P0-1** *(已落地运行中)* | **全量微调 VLM + 关掉单目空间裁剪旋转 + 20k 完整余弦退火** | `lambda_sparse` commit `18666f7`：`sparse5_midtrain100k_fullft.train.json`（从 `lambda0-midtrain-100k` 启训，`freeze_vlm=false`, `vlm_lr_coef=0.1`, `warmup_steps=500`, `spatial_image_aug=false`, `iters=20000`, `save_interval=5000`, `bs=4×8`, `gc=false` + `action_gc=true`） | 根因 1（消除 `2.1–2.7 cm` 假裁剪噪声）+ 根因 2（`arXiv:2611.09964` 联合预训练 VLM 解冻收益）+ `v2` 40k 完整退火 2.75× 实证 | 预计端到端 **`45.8% → 65–80%+`**，全量 `x/y` 斜率拉至 **`0.75–0.85+`**；重点对比 `ckpt-10k / 15k / 20k` |
| **P0-2** *(零重训，立即可测)* | **评测端缩短闭环步长 `execute`** | 在 `l9/vla_eval.py` 对现有 `v2 ckpt-40k` 及即将出炉的 `fullft` ckpt 测试 **`--execute 8`（或 `6`，120–160 ms 闭环）**，对比 `--execute 15` | 桶 A 系统偏置 `(-2.3, +3.2, +0.7) cm` 与末段 300 ms 开环滞后 | 零训练成本验证能直接救回多少 2–3 cm 擦边局，评估实时推理开销与精度折中 |
| **P0-3** *(零重导出，高 ROI)* | **Stage 2 过采样 3× + 关键块加权损失 + 可选轻度本体 Dropout** | 利用 Parquet **已落盘的 `meta.stage_id == 4` 与 `label.impel_engagement`**：<br>1. `sparse5.py` 将 `stage2_apple`（含放篮尾段 25 帧）过采样至 batch ~35%；<br>2. `action_loss.py` 对 `right_wrist_pos` 加权 **`3–5×`**、`hand_action` **`2×`**、`pelvis_pos` **`1.5×`**（或按 `1 + 2·impel_wrists` 动态加权）；<br>3. 若仍有 `dy=+2~3 cm` 惯性拖尾，对 `action_encoders["6"]` 连续本体加 **10–15% Dropout** | 根因 3（当前抓果 `x` 梯度仅占 `0.23%`；ICLR 2026 GAP 打破本体捷径）+ 桶 B（提高 `pelvis_pos` 权重收紧桌前停靠距离） | 把核心定位梯度提升 10–15×，压平 `(-2.3, +3.2, +0.7) cm` 偏置并减少 `s302` 类远站 |
| **P0-4** *(按 `fullft` 结果触发)* | **仅冻 ViT（`vlm.visual`）、微调 `visual.merger` + 24 层 LLM** | 若 `P0-1` 出现**训练集 >85% 但未见验证集掉点（视觉过拟合）**，在 `modeling_lambda0.py` 新增 `freeze_vision_encoder()`，仅冻结 `self.vlm.visual` 主干，保持 `visual.merger` 与 `self.vlm.language_model` 可训（`0.1–0.2×` LR） | 兼顾“保护底层视觉泛化（抗 OOD/Sim2Real）”与“解锁 LLM 24 层视觉×离散本体俯仰几何融合” | 抑制小样本过拟合、降低显存并提升视觉泛化 |

**`P0-1`（当前在训 `fullft 20k`）闭环结果三分支决策矩阵**：
- **分支 ①（最预期）**：`x/y` 斜率升至 `0.75–0.85+`，端到端达 `65–80%+`，剩余失败集中在远端尾部或首次擦边重试 $\implies$ 直接进 **P1-1 + P1-2**（短 Stage 2 分支 + 重试片段）冲刺 90%+。
- **分支 ②**：训练集 `>85%` 但未见验证集明显低于训练集（过拟合） $\implies$ 启用 **P0-4（冻 ViT 只训 LLM）+ P1-1（扩数据密度）**。
- **分支 ③**：训练集 `x` 斜率仍 `<0.65` 或 `(-2, +3) cm` 偏置未消 $\implies$ 立刻上 **P0-3（Stage 2 3× 过采样 + `right_wrist_pos` 5× 权重 + 本体 Dropout）**。

---

### P1 阶段：低算力数据扩产 + 闭环纠偏，冲刺 85–95%+

| 编号 | 优化点 | 具体方案与代码位置 | 对应依据 | 预期收益 |
| :--- | :--- | :--- | :--- | :--- |
| **P1-1** | **“100 整轨 + 200~300 短 Stage 2 分支”非对称扩产**（匹配 `iters=20k`） | **绝不把 Stage 1 从 100 砍到 50，也不复制前半段 1,000 帧**。<br>直接复用已验收的 100 条整轨中**放篮松手前 50–80 帧（1.0–1.5 s）**物理快照，每条重采样 2–3 个苹果位姿（**重点加密 `ap_x ∈ [0.43, 0.55] m` 与边缘 `y`**），仅生成后面 ~220 帧短分支；`normalization.json` 的 `q01/q99` **仅由 100 整轨计算** | `OneExo` Table 5（`1:4` 最优但需足够独立行走前缀；我们 `λ₀` 单帧马尔可夫天然支持短分支）；总帧数 ~16.5–19 万帧，对应 20k 步 **3.4–3.9 Epochs** 黄金区间，且 Stage 2 自然占比从 13% 升至 ~32% | 算力仅为整轨的 1/5，Stage 1 零退化，Stage 2 空间密度暴涨 **3–4×** |
| **P1-2** | **合成“抓空回撤重试”短恢复数据（轻量化 Module 3）** | 取 `v2/fullft` 首次抓空的桌前状态（或在桌前右腕加 `±4–8 cm` 随机扰动 + 张手），用现有 `WholeBodyIK` 生成 **50–100 条**“抬腕回撤 → 重新瞄准苹果中心 → 闭合抓起入篮”短片段，按 ~15% 混入训练 | 桶 A 中首次擦边后 100% 乱飘（0 条恢复样本导致 OOD）；对标蓝图 `State-Fork + Sim-OPD` 与 `SimVLA` `SimDeploy` | 赋予 VLA 二次修正抓起能力，单次 80% 命中率经一次重试即可推升至 **95%+** |
| **P1-3** | **解决桶 B 远站超界（`s302` `ap_x=0.573 m`）** | 1. 在 `l9/collector.py` / `docking.py` 收紧 Stage 1b/1c 到桌验收余量（从 10 cm 收紧至 6–7 cm），消除“放篮过关但站太远”的隐患；<br>2. 在短分支中对 `ap_x > 0.48 m` 增加大前倾躯干或 1 步微前迈样本 | 实测 `s302` 站位偏远导致苹果超出训练集最大 `0.552 m` 与物理臂长极限 | 消除跨阶段站位耦合导致的物理不可达失败 |
| **P1-4** | **采集端 `WholeBodyIK` 增加 $\mathcal{L}_{\text{fov}}$ 视场约束 + 阶段进度分 `PS`** | 1. 在 `ik.py` 增加目标苹果/篮子与双腕的头部相机图像边距二次惩罚（保持在 `[0.1, 0.9]` 安全框内）；<br>2. 在 `vla_eval.py` 增报 `HumanoidDojo` 风格加权阶段进度分 `PS` | `OneExo` Table 2（$\mathcal{L}_{\text{fov}} + \mathcal{L}_{\text{post}}$ 将有效率从 50% 提至 75.39%）；`HumanoidDojo` 细粒度阶段评估协议 | 根除隐蔽“盲操毒样本”，提升长时程评测诊断分辨率 |
| **P1-5** | **开启 `Motion–Environment Co-Adaptation` 加速模块 1 采数** | 当单次行走 rollout 脚步稳定但因几厘米残差抓偏苹果/放偏篮子时，按跟踪残差 SE(2) 微移桌面物体并配 Z 轴腕部补偿重验（结合 `speed_up_optimization.md` 并发与 GPU 优化） | `Zero-HLM` Table 6（去掉 SE(2) 环境共适应后有效生成率从 **61% 暴跌至 16%**） | 模块 1 扩产吞吐翻倍，低成本支撑 500–800 条/任务规模 |

---

### P2 阶段：根治视觉 OOD（`0/24`）与打通真实 Unitree G1 Sim-to-Real

| 编号 | 优化点 | 具体方案 | 对应依据 |
| :--- | :--- | :--- | :--- |
| **P2-1** *(高优必补)* | **定位 `speed-up OOD` 归零原因 + 引入仿真视觉 DR 与接触阴影** | 1. 先比对 `speed-up OOD` 与训练渲染的逐像素差异（GL 后端、光照、抗锯齿、颜色空间、视频压缩）；<br>2. 在 `l9/scene.py` 将 `castshadow="false"` 改为 **`"true"`**（为单目深度 `x` 提供强物理接触阴影线索），并增加轻量视觉 DR（光源方向/强度、桌面/地面 PBR 纹理与颜色微扰、苹果色温/反光、相机外参 `±1 cm, ±1.5°` 微扰），训练侧保持 `spatial_image_aug=false` + `ColorJitter` | `v2 ckpt-40k` 在 `speed-up OOD` 下 `45.8% → 0.0%` 的实测警报；`SimScale` / `SimVLA` 通过视觉 DR 避免单一渲染器过拟合 |
| **P2-2** *(科研涨点)* | **榨取免费仿真特权监督：`SimVQA` + 轻量 `BACA`** | 1. 导出器自动从 MuJoCo 真值生成空间关系/阶段进度 VQA（`SimVQA` 思路）与动作共训；<br>2. 在 MuJoCo 增设跟随底盘的第三视角虚拟相机，配合第一视角可见性掩码做跨视角特征对齐（`OneExo` `BACA` 思路，部署期零额外相机） | `OneExo` Table 6 实测 BACA 将真机 G1 `GR00T` 成功率从 **56.25% 拉升至 70.0%（+13.75 pp）**；`SimVLA` 靠百万级免费 `SimVQA` 显著增强跨场景 3D 空间接地 |
| **P2-3** *(真机部署前)* | **3DGS 离线 Z-buffer 合成 + 真机硬件对齐 + RTC + Few-Shot 预案** | 1. 若主攻实验室特定真实场景 Zero-Shot：保留 MuJoCo 跑物理，离线回放导出时用 **实验室 3DGS 背景 + MuJoCo 机器人/物体 Z-buffer 深度合成**（`Zero-HLM` / `OneExo` 路线，单场景重建成本仅 ~7h / \$22.82）；<br>2. 真实 G1 头部相机**关闭自动曝光**、棋盘格严格标定外参回同步到 MuJoCo，开启 **RTC** 异步推理；<br>3. 对 L-9 长时程组合任务同时规划 **Zero-Shot 基线 + 10–20 条 Few-Shot 真机混合微调**对照 | `Zero-HLM` 实测纯仿真 Zero-Shot 达 66.7%（+20 pp 超真机数据），`Humanoid World`（Sec 5.5）实证基础任务可 Zero-Shot、长时程组合任务配 Few-Shot 真机微调最稳 |

---

## 六、48GB RTX 4090 单卡训练工程速查表

### 6.1 已实测显存与速度锚点（`Lambda0-2B`, `global_batch_size=32`, `noise_samples=4`）

| 配置方案 | `freeze_vlm` | `bs × accum` | `vlm_gc / ae_gc` | `ema_decay` | 实测显存 | 实测速度 | 20k 步总耗时 | 备注 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `sparse5_midtrain100k.train.json` | `true` | `8 × 4` | `false / false` | `0.0` | **~25 GB** | **`2.1 s/it`** | ~11.7 h *(40k ≈ 23.3 h)* | 冻结基线，Action Expert 激活占 ~15 GB |
| `fullft`（全检查点） | `false` | `4 × 8` | `true / true` | `0.0` | ~30 GB | `4.53 s/it` | ~25.2 h | 显存最保守 |
| **`fullft`（半检查点，当前运行）** | **`false`** | **`4 × 8`** | **`false / true`** | **`0.0`** | **37 GB** | **`3.9 s/it`** | **~21.7 h** | **单卡 48GB 4090 最佳速度/显存平衡点**（切勿配 `8×4, vlm_gc=false`，预计 50–54 GB 必 OOM） |

### 6.2 `iters = 20k` 数据规模与 Epoch 匹配参考（`global_batch_size = 32`，64 万视觉采样）

| 数据组合 | 总帧数 | 20k 步 VLM Epoch | Stage 1 唯一布局 | Stage 2 唯一抓果 | 推荐度 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 现有 100 条整轨 | ~11.6 万 | ~5.5 Epochs | 100 | 100 | 当前验证 `fullft + 去裁剪` 足够 |
| 50 整轨 + 重复前缀拼成 200 整轨 | ~23.2 万 | ~2.8（前半段重复 4×） | 50（偏险） | 200 | **不推荐**（砍 Stage 1 覆盖且不增 Stage 2 占比） |
| **100 整轨 + 200~300 短 Stage 2 分支** | **~16.5–19 万** | **~3.4–3.9 Epochs** | **100（稳）** | **300–400** | **强烈推荐（20k 步最匹配规模）** |

> **热启与配置校验注意**：`lambda_sparse/src/openlambda/training/runner.py` 强制校验 `batch_size × grad_accum × world_size == global_batch_size`，且 `initialization="midtrain"` 要求父 checkpoint 的 `release_stage == "midtrain"`（从 `lambda0-midtrain-100k` 启训无冲突；若未来需要从 `posttrain` ckpt 热启，需放宽 `runner.py` 校验并使用新 `output` 目录 + `"resume": "none"`）。

---

## 七、主要参考文献与技术依据

1. **OneExo** (Dec 2026): *From One Demonstration to Generalizable Humanoid Loco-Manipulation with Exocentric Imagination* — [arXiv:2612.10940](https://arxiv.org/abs/2612.10940)（1:4 行走-操作非对称配比、$\mathcal{L}_{\text{post}} + \mathcal{L}_{\text{fov}}$ 正则 IK、BACA 第三视角跨视角特征对齐）
2. **Humanoid World** (Dec 2026): *A Comprehensive Benchmark for Humanoid Loco-Manipulation and Dexterous Manipulation* — [arXiv:2612.11498](https://arxiv.org/abs/2612.11498)（50 真实场景 3DGS+LiDAR、VLM 审查长停顿与动作质量、长时程任务 Zero-Shot vs Few-Shot 边界）
3. **HumanoidDojo** (Dec 2026): *A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks* — [arXiv:2612.11989](https://arxiv.org/abs/2612.11989)（MuJoCo 物理 + Isaac Sim 渲染解耦、加权阶段进度分 `PS`、耦合长时程瓶颈分析）
4. **Zero-HLM** (Oct 2026): *Generalizable Humanoid Loco-Manipulation without Real Robot Data* — [arXiv:2610.35075](https://arxiv.org/abs/2610.35075)（3DGS+Mesh 混合重建、Motion–Environment Co-Adaptation SE(2) 补偿、关闭自动曝光 + RTC 50 Hz 真机 Zero-Shot）
5. **VLA Adaptation & Frozen-VLM Study** (Nov 2026): *How Many Demonstrations Does a VLA Need? On the Sample Efficiency of VLAs* — [arXiv:2611.09964](https://arxiv.org/abs/2611.09964)（冻结 VLM 对联合预训练 `π` 系造成 23–56 pp 暴跌，对预训练冻 VLM 的 `GR00T` 几乎无损）
6. **GAP** (ICLR 2026): *When Would Vision-Proprioception Policies Fail in Robotic Manipulation?* — [arXiv:2602.12032](https://arxiv.org/abs/2602.12032)（本体惯性捷径在运动转折与视觉精定位阶段压制视觉模态）
7. **SimVLA** (Oct 2026): *Zero-Shot Sim-to-Real VLA Learning for Mobile Manipulation* — [arXiv:2610.11248](https://arxiv.org/abs/2610.11248)（免费百万级 `SimVQA` 共训 + `SimDeploy` 在策略回放）
8. **SimScale** (Dec 2026): *Agentic Simulation Data Scaling for Sim-to-Real Policy Learning* — [arXiv:2611.41502](https://arxiv.org/abs/2611.41502)（程序化资产扩增、人类示范节律对真机可学性的决定性作用）
9. **E2S2H** (Nov 2026): *Agentic Real-to-Sim for Learning Loco-Manipulation VLAs without Real-Robot Data* — [arXiv:2611.19196](https://arxiv.org/abs/2611.19196)（Unitree G1 + Dex3 零真机机器人数据迁移）
10. **VLA Proprioceptive State Study** (Aug 2026): *How Should Vision-Language-Action Models Use Proprioceptive State?* — [arXiv:2608.03052](https://arxiv.org/abs/2608.03052)（本体注入位置与短历史窗口消融）
