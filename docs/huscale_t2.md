# HuScale T2 抓瓶入盒

机器人从第一张桌子上用右手拿起潘婷瓶，绕桌走到第二张桌子，在敞口盒上方松手。实现位于 [evokeypoint/t2](../src/partymimic/evokeypoint/t2)，复用 A-3 / L9 的冻结 Sparse5、G1 与 Dex3、步态规划、全身 IK、50 Hz 控制和 200 Hz MuJoCo 物理。手模型的选择见 [Unitree 与 SONIC 比对](huscale_t2_dex3.md)。

## 120 条分层采集与 OpenLambda 导出

本机正式版本放在 [data_vla/t2_v1/](../data_vla/t2_v1/)。[t2_120](../data_vla/t2_v1/t2_120/) 保存 120 条示范的 Parquet、头摄视频、元数据和导出收据。[t2_120_bundle](../data_vla/t2_v1/t2_120_bundle/manifest.json) 保存训练与验证划分，118 条用于训练和拟合归一化统计，41、95 号留作离线验证。迁移时保留两个同级目录，OpenLambda 的 `--data-root` 指向 `t2_v1`，`--data` 指向 `t2_v1/t2_120_bundle`。

服务器用 `~/Workspace/lambda_sparse/data/t2_v1/`。本机 `~/workspace/openlambda/data/t2_v1` 是指向本机正式版本的软链接。试采、复跑和诊断输出均放在 `results/huscale_t2/` 下。

[采集报告](../results/huscale_t2/batch120/README.md)记录实际起点分布、每次采集、耗时、初始头摄可见性和 OpenLambda 读取检查。保留原始训练相机和 50 Hz 采样。橙色 FK 参考仅用于评审视频。

已发布的 `t2_v1` 使用 `direct` 进场、CPU ONNX 搜索和 `strict` 末段速度验收，原始示范、归一化统计和验收记录保持不变。新批次默认 `registered` 进场和 `retained` 验收，利用撤手和收尾阶段检查瓶子在盒内留存一秒。批采续跑会沿用已有报告的 `delivery_gate`，缺少该字段时按 `strict` 处理。同一批次禁止混用两套规则。`collector --verify` 自动采用该条示范的原始规则。

[批采入口](../src/partymimic/evokeypoint/t2/batch.py)支持两种起点。以取物桌朝向为坐标系，+X 向前，+Y 向左。机器人相对源示范起点在 X 方向采样 −40 至 +10 cm，朝向相对示范初始朝向偏转 ±12°。瓶心在桌面 X 方向仍为 −21 至 −14.5 cm，Y 方向为 −36 至 +36 cm。两张桌子、目标盒、瓶子的初始姿态和高度不变。

| `--layout-profile` | 骨盆横向位置，取物桌坐标 | 用途 |
|---|---|---|
| `extended`，批采默认 | HuScale 示范的 −47.97 cm 加 ±14 cm | 复现 `t2_v1` 和固定起点对照 |
| `centered` | 以桌子中线为零点，加 ±14 cm | 在同一组瓶位上比较左右进场 |

两者共用随机数流，给定相同的种子和布局编号，只有骨盆沿取物桌横轴平移。两种配置的 `spawn_table_delta_xy_m` 均记录相对各自标称起点的随机扰动。原始朝向相对取物桌法向偏左约 15.37°，横向居中不会让瓶子自动对准头摄中心。批采续跑自动读取已有配置，禁止在同一目录混合不同起点、进场或验收规则。单条采集另有 `moderate` 小范围默认配置。

- 沿桌子长边分六区，每区等分 20 条宽 6 mm 的小区间。每个小区间内连续随机采样一个成功瓶位。每组连续六个编号各落在不同分区，区内顺序由种子打乱。
- 初次布局编号等于数据集索引。若全流程拒收，在同一小区间用编号加 120 再采。新布局重抽瓶心和机器人起点。每次布局都保留报告，入选数据的 `source_episode_index` 指回实际布局编号。
- 抓取和放置各最多两轮修正。保留 [L9 回放优化](evokeypoint_task_refinement.md) 的 FK、确定性、50/15 和 50/20 复核。相同初态内的回滚、CPU 回退和重新验收合计一次布局尝试。成功率以最终成功数除以所有已完成的布局尝试数。扰动通过数、初始画面边缘和持瓶指节数单独统计。
- 每条通过后独立渲染。首帧是首个动作之前的相机观测，逐步检查实际状态与存档 qpos 一致。渲染完成标志位于数据集的 `.t2/`。最终检查所有输入输出文件摘要、120 个不同横向小区间和重试链，再计算整批归一化参数并发布 `meta/`。
- 完整发布后的 `summary.json` 从首次尝试计时到最后一次物理采集完成，总墙钟时间持续到数据集元数据写完，含与采集重叠的渲染和中断后的停机间隔。同一布局有 CPU 回退时，单次尝试耗时合计两次执行时间。

从仓库根目录运行。默认技能、模型和场景见下文。下例使用独立目录，按 `t2_v1` 的 CPU 搜索与验收规则采集。

```bash
export PYTHONPATH=src MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m partymimic.evokeypoint.t2.batch \
    --root results/huscale_t2/replicate120 --out results/huscale_t2/replicate120/t2_replicate120 \
    --seed 2026122301 --workers 6 --render-workers 2 --approach-mode direct --delivery-gate strict
```

中断后保持相同种子和路径重跑即可，按可用内存调整进程数。每个小区间默认至多 12 次布局尝试，`--max-attempts` 可调整。所有渲染都完成后可单独使用 `--publish-only` 汇总。已有合格轨迹或渲染结果会校验后复用。可用 `collector --seed 2026122301 --layout-index 17 --layout-profile extended --out 新目录` 单独测试新版在某一布局上的表现，复现旧版时另加 `--approach-mode direct --delivery-gate strict`。省略 `--layout-profile` 仍按下面的小范围试验采样。

### 共享 GPU 搜索和小批量复核

下例从桌心附近出发，使用自适应进场，在六个横向分区各试一个布局。每个工作进程复用场景和控制器，优先调度预计路线较长的布局。GPU 负责 Sparse5 搜索，CPU ONNX 从初态独立终验。默认开启同一布局的 CPU 搜索回退，`--no-gpu-cpu-fallback` 可关闭。省略 `--sparse5-pt` 可做全 CPU 对照，请为对照组另选 `--root`。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
job=results/huscale_t2/centered_pilot
pt=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
MUJOCO_GL=disable .venv/bin/python -m partymimic.evokeypoint.t2.batch \
    --root "$job" --seed 2026122301 --workers 6 --slots 0 1 2 3 4 5 \
    --layout-profile centered --approach-mode adaptive \
    --collect-only --max-attempts 1 --delivery-gate retained \
    --sparse5-pt "$pt" --gpu-device cuda:0 --gpu-cpu-fallback
```

`--collect-only` 跳过渲染。`--slots` 只处理指定编号，跳过整批元数据发布。补渲染时沿用同一目录、种子和编号，改用 `MUJOCO_GL=egl`，把 `--collect-only` 换成 `--out "$job/dataset"`。完整采集时移除 `--slots` 及其编号，省略 `--max-attempts 1` 恢复默认重试预算。

在 `collection_summary.json` 查看本次调用的采集耗时、布局通过率、回退和 GPU 合批记录。`attempts` 统计所选布局的累计尝试，`search_attempts` 另计 CPU 回退。GPU 拒收记录保存在 `gpu_rejected/`。预算用尽的编号列入 `exhausted_slots`，其余布局继续执行，最终以非零状态退出。只补渲染时保留已有采集汇总。计时口径见 [T2 与 L9 采集对照](huscale_t2_timing.md)。

### 默认进场、两站实测与全身 IK

| `--approach-mode` | 起步与预转 | 取物站 | 放置站 |
| --- | --- | --- | --- |
| `adaptive`，自适应选路 | 初始平足，普通和曲线进场都可以预转 | 先筛足步与瓶身投影，试走并按实测站姿重解全身 IK | 复用进场快照，沿原有持瓶路径试走、纠偏、重解 |
| `registered`，新采集默认 | 调平双脚初始参考，大角度才预转 | 所有布局试走、纠偏、按实测站姿重解全身 IK | 所有布局试走、纠偏、按实测站姿重解全身 IK |
| `measured`，旧分层试验 | 继承初始脚姿，大角度才预转 | 仅大角度布局按实测站姿重解，其余走 `direct` | 与分层 `direct` 相同 |
| `direct`，历史 `t2_v1` | 继承初始脚姿，直接沿曲线进场 | 分层布局试走后平移腕位 | 分层布局按实测偏差最多调整一次搬运距离，沿用规划站姿求解放置 |

`adaptive` 和 `registered` 保留真实物理起点。空手进场距离至少 25 cm 且方向偏差大于 35° 时，先按 L9 的判断原地预转。持瓶转身和两段绕桌曲线由 T2 单独定义。两站都在离线预演后以实际骨盆、关节与双脚重解操作段。目标站位和步行前馈分开，取物按桌面坐标系重新标定抓腔偏移，放置目标跟随盒子所在的目标站。见[进站复用指南](evokeypoint_task_refinement.md#7-先检查进站与双脚支撑再做手腕微调)。

#### 空手进场选路

[选路代码](../src/partymimic/evokeypoint/t2/approach.py)比较 L9 普通步态与回退比例 0.45、0.35、0.25 的二次 Bézier。普通步态允许侧移与收脚，终点双踝间距设为 20 cm，曲线沿用 23 cm。两种走法都复用 1.18 倍行走变速。固定对照 `registered` 始终走 0.45 曲线。

1. 先生成足步和躯干目标，不做全身 IK 或渲染。以双脚各自的横向轴检查双踝跨距，优先选用不超过 37 cm 的候选。如果全部超出，先试最窄的一条。这是几何筛选阈值。
2. 用相机外参、视场角和瓶身包围圆柱估计左右出画。按路径进度扣除指令前馈，将最差帧与第 15 百分位的水平边缘余量平均，得到 `side_margin_px`。取超出 8 像素的预计出画量，加上相对最快可行路线每慢一秒 6 像素的代价，选最小值。分数只做排序，未估计上沿出画或手部遮挡。实际可见比例以训练相机动作前画面的分割统计为准。
3. 只对首选解全身 IK。若踝滚转距离模型限位小于 1°，改试下一条。若四条均不满足，保留余量最大的一条。每次修正站位都重算预转与足步，通常沿用已选走法，跨距过宽或踝余量不足时才重新筛选。取物普通步态用 1.0 倍误差修正，曲线及放置沿用 1.15 倍。无需同时执行四条物理试走。

   在取物站，即使误差已进入 4.5 cm 半径，若沿桌子法向仍偏后超过 2.5 cm，`adaptive` 也会按 1.0 倍误差继续修正主路线。该策略沿用原有三次更新预算和最小误差选优，避免站位偏后导致掌心够不到瓶身。此处没有给示范追加到桌后的短步。放置站沿用 3.5 cm 半径。
4. 选中的进场在前瞻窗口即将越过接缝前保存快照。规划放置站时核验初态、控制器、足够长的命令前缀和手部指令再恢复。抓取微调、扰动选优和放置回滚不变。最终从初态重新执行连续参考，验收包含 FK、确定性重放、50/15 及 50/20 分块回放。

在 `calibration.station_attempts[selected_station]` 中检查 `gait`、`curve_fraction`、`preturn_rad`、`span_m`、`ankle_room_deg`、`candidates` 与 `rejected_ik`。普通步态的 `curve_fraction` 为 null。`ticks` 表示预转后的行走帧数。完整进场时长用 `stage_frames.approach / 50`。`calibration.delivery.reused_prefix_ticks` 为第二站复用的控制帧数。选路不读训练集统计、布局编号或上一批次结果。

以下命令单独检查 57 号布局。单条和批采都可省略 `--approach-mode registered`。旧批次续跑沿用已有记录，缺少模式字段时按 `direct` 处理。切换模式须使用新目录。`report.json` 的 `calibration` 记录起步参考和取物站，`calibration.delivery` 记录放置站。两站的 `station_attempts` 和 `selected_station` 对应试走与选择结果。整轨实际到站位置见 `reference_1d.npz` 的 `obs_meas_pelvis_pose_w`。

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
MUJOCO_GL=disable .venv/bin/python -m partymimic.evokeypoint.t2.collector \
    --seed 2026122301 --layout-index 57 --layout-profile extended \
    --approach-mode registered --delivery-gate retained \
    --out results/huscale_t2/registered_57
```

## 瓶位和机器人起点分层试采

[温和布局采样](../src/partymimic/evokeypoint/t2/layouts.py)以取物桌中心为原点。面向取物桌时，+X 向前，+Y 向左。源示范的瓶心在 (−18.09, +39.67) cm。源桌、目标桌和盒子固定，沿用示范的瓶身朝向和高度。道具与物理配置见[场景资产对照](huscale_t2_assets.md)，G1 和 Dex3 见[机器人资产对照](huscale_t2_robot_assets.md)。

| 随机量 | 采样范围 |
| --- | --- |
| 瓶心 Y | −36 至 +36 cm，沿 95 cm 长边分六个等宽区，每区 12 cm |
| 瓶心 X | −21 至 −14.5 cm，距前沿 9 至 15.5 cm |
| 机器人平移 | 相对示范起点，沿桌面 X 轴 ±10 cm，沿 Y 轴 ±14 cm |
| 机器人偏航 | 相对示范起始朝向 ±8° |

同时提供 `--seed` 和 `--layout-index` 可启用该模式。编号对 6 取余决定分区，每个区间内均匀抽样。每次抽样只依赖主种子和编号，支持打乱顺序和并发执行。正式采集可按每个区间的合格条数配额补采，失败时在同一区间选取未使用的编号，例如原编号加 6 的倍数。只用总合格数停止采集可能让较难抓的位置占比偏低。

[采集器](../src/partymimic/evokeypoint/t2/collector.py)在分层 `direct` 模式下先让冻结的 Sparse5 按规划试走，依据到桌前的实际骨盆位置修正抓取腕位，平移补偿上限为 9 cm。预演搬运后，若抵达放置站时位置误差超过 3.5 cm，重新规划搬运段，目标平移改变量至多 33 cm。`direct` 的两个测量点均停在预览窗口完整的最后一帧。正式验收从保存的初态重新开始，全程使用固定的参考命令。

### 新采集默认启用两轮物理回放优化

所有 `adaptive`、`registered` 布局和旧模式的分层布局均在预演基础上进行抓腔几何标定、实测腕位迭代、阶段回滚和扰动选优。可用 `--refine-rounds 0` 仅关闭后续迭代。未指定布局编号的 `direct` 默认直接规划且不迭代。采集输出仍使用原来的 50 Hz 和 200 Hz 时钟以及独立的整段验收。稳定落在盒内即可，允许瓶身贴壁。

[跨任务复用指南与复跑命令](evokeypoint_task_refinement.md)说明如何使用 L9 组件。[12 个布局对照和四条视频](../results/huscale_t2/optimization12/README.md)使用旧版 `direct` 下的相同初态。两组均 12/12 通过。关手前的抓腔中心误差均值从 5.63 降到 2.46 mm，持瓶期间至少四个指节受力的帧占比从 93.28% 升至 99.69%。轴向 2 cm 扰动从 70/72 升至 72/72，其中水平四个方向也参与选优。单独保留的水平对角线 2 cm 扰动两组均通过 48/48。

### 初版分层试验（仅站位预演）

主种子为 `20261223`。0–5 用于调试与导出，6–11 在采集参数确定后验证，未合并到训练数据。首轮沿用原腕部补偿时，0 和 1 没有提起瓶子。加入预演后，3 的 50/15 回放多留一秒仍有 3.84 cm/s 的末段峰速，追加第二秒后通过。12 个编号均保留原采样位置。最终 12 条均通过整瓶入盒、确定性重放、FK 核验和 50/15、50/20 两种动作块回放。该结果反映本次示范生成能力，尚未训练 T2 VLA。

- 初版曾录制两组六宫格和 12 条三视角录像。左侧原色为步进后的实测姿态，半透明橙色为同一控制帧的 Sparse5 世界坐标 FK 参考，手指使用闭合命令。参考没有逐帧贴合骨盆，行走后可见全局位移差。瓶子、右侧特写和头摄均为实测。渲染参数 `--no-reference` 可关闭叠加。
- 12 个初态均在 640×360 头摄中完整可见，逐像素比较瓶子单独渲染和整场景分割，另核对网格顶点投影。对 0–5999 的 6,000 个初态只检查瓶身凸包投影，未发现裁切，14 个距边缘不足 5 像素。训练如使用随机裁剪，应额外核对瓶身可见性。
- [试采归档](../results/huscale_t2/test_exports/t2_layout_pilot/meta/openlambda_dataset.json)包含 7,329 帧。OpenLambda 读取验证通过，含 7,035 个完整动作窗口、294 个尾部掩码窗口。训练 RGB 在动作前采样，无橙色叠加。

用原有的 `grasp_check` 分别给 12 条轨迹施加右腕前、后、左、右、上、下六个方向的偏移。1 cm 通过 72/72，2 cm 通过 70/72。1 号和 3 号在向左偏移 2 cm 时未提起。这项扰动只测到标称提起后两秒，数据集不包含扰动轨迹。

### 复跑分层试采

以下示例用当前默认的两轮优化对六个分区各采一条。复跑初版时给采集器增加 `--approach-mode direct --refine-rounds 0 --delivery-gate strict`。默认资产和权重见下文。单个布局未通过时保留原始报告，停止该示例的导出，避免混入未验收记录。

```bash
(
    set -e
    export PYTHONPATH=src MUJOCO_GL=egl
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    py=.venv/bin/python
    t2=partymimic.evokeypoint.t2
    mkdir -p results/huscale_t2
    pilot=$(mktemp -d results/huscale_t2/pilot.XXXXXXXX)
    cases=()
    for i in 0 1 2 3 4 5; do
        dir="$pilot/case_$i"
        "$py" -m "$t2.collector" --out "$dir" --seed 20261223 --layout-index "$i"
        "$py" -m "$t2.render" "$dir" --out "$dir/T2_reference.mp4"
        cases+=("$dir")
    done
    "$py" -m "$t2.export" "${cases[@]}" --out "$pilot/dataset"
)
```

## 原始布局与小幅平移试验

[HuScale 08b3c35](https://github.com/GuanyuCai-SJTU/Huscale/tree/08b3c35e93aa1c0797b78acc0e8efedc92bc4501) 发布了任务配方、场景和示范生成流程。40.38 秒的源轨迹由本机使用该版本的 T2、SONIC 规划器和 14490 跟踪器执行生成，种子为 `438000001`。本次使用同一条源示范，分别对原场景和四个轻微扰动布局重新规划并执行。以下数据只能描述这组本地试验，尚未训练 T2 VLA。

| 布局 | 控制帧 | 秒 | 最高抬升 cm | 末段脱手且连续触底帧 |
| --- | ---: | ---: | ---: | ---: |
| 原场景 | 1240 | 24.80 | 20.67 | 68 |
| 0 | 1237 | 24.74 | 20.90 | 68 |
| 1 | 1235 | 24.70 | 20.76 | 66 |
| 2 | 1304 | 26.08 | 20.91 | 118 |
| 3 | 1238 | 24.76 | 20.89 | 69 |

五条均通过 CPU ONNX 确定性重放、FK 核验、50/15 与 50/20 动作块重放。原场景的阶段长度依次为靠近 258、抓取 137、搬运 693、放置 114、静置 38 帧。该历史试验沿用 `strict` 规则。布局 2 落盒后仍在滚动，自动追加 50 帧静置，并重新验收整条轨迹。

### 右腕轨迹与抓持

行走时已抬腕避开桌沿。站定后用 56 个控制步走完经过预抓点的二次曲线，两端通过五次时间插值平滑起停，中途保持前伸。右腕坐标系下的瓶心目标从 (132, 66, 25) 调到 (101, 45, 36) mm。将右手闭合目标从 1.0 调到 0.88，以缓和深入抓握后的挤压。手指 PD、摩擦与力矩限制沿用 L9。

原布局闭合前最后一帧，按源桌的前、左、上三轴测量，实测右腕比旧版向前 18.7 mm、向左 18.1 mm、向下 7.0 mm。下表的前伸段从行走最后一帧计到首次闭合前，抓持段从瓶心升高 5 cm 计到抵达盒口前。每帧统计与瓶子接触法向力超过 0.1 N 的不同右手指节，掌瓶间隙取掌面碰撞几何到三个瓶身圆柱的距离最小值。两项均为评估包覆程度的指标，未测接触面积。

| 原布局指标 | 旧版 | 新版 |
| --- | ---: | ---: |
| 前伸段最大后撤 | 48.2 mm | 0 mm |
| 前伸段腕部路径长度 | 322.4 mm | 218.4 mm |
| 前伸段腕部峰速 | 0.707 m/s | 0.417 m/s |
| 抓持段掌瓶间隙中位数 | 35.0 mm | 5.6 mm |
| 至少四个指节受力的帧占比 | 0% | 96.9% |

在相同的五个布局，分别沿前后、左右、上下给右腕指令施加 1 cm 和 2 cm 误差。方向按归档骨盆航向定义，闭合前 25 帧起用 20 帧平滑加入误差，维持到标称提起后 2 秒。1 cm 两版均通过 30/30，2 cm 从 27/30 提升到 29/30。旧版三次失败都为右偏 2 cm。新版在布局 2 左偏 2 cm 时未能提起。测试范围限于提起与短时持瓶，不代表 VLA 成功率。所有无扰动轨迹另有全程回放验收。

### 本机文件

以下路径相对 PartyMimic 根目录。Git 忽略本机数据与第三方资产。

- `results/huscale_t2/official_438000001/README.md` 记录源示范、权重和 HuScale 验收。
- `results/huscale_t2/deep_grasp/` 包含新旧轨迹半速对比 `grasp_comparison.mp4`、腕部和抓持对照 `wrist_comparison.json`、五布局扰动报告 `grasp_perturbations.json` 及导出验收记录。
- 该目录下的 `base/T2_sparse5.mp4` 为新轨迹实测状态三视角预览。`base/` 和 `seed_0/` 至 `seed_3/` 的 `reference_1d.npz` 包含命令、FK 见证、初态和逐帧仿真结果，各自的 `report.json` 记录验收细节。
- [深抓试采归档](../results/huscale_t2/test_exports/t2_deep_grasp/meta/openlambda_dataset.json)共 6254 帧，6009 个完整窗口，245 个有尾部掩码的窗口。旧版 [试采导出](../results/huscale_t2/test_exports/t2/) 和 `results/huscale_t2/sparse5_438000001/` 保留用于对照。

## 复跑

命令从 PartyMimic 根目录执行。本机已有源示范与技能文件，可直接从第二步开始。

### 1. 准备源示范

新环境先按 [HuScale 安装说明](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/docs/release-guide.md) 在 `data/huscale/release-08b3c35` 准备对应版本和独立 Python 环境。源采集使用 MuJoCo 3.8.1，需要另取 [GEAR-SONIC 规划器](https://huggingface.co/nvidia/GEAR-SONIC/blob/7980b819ef25e35590be2e60b9354544399a072b/planner_sonic.onnx)。已有合格示范时可以跳过源采集。上游资产和模型的使用条件见 [HuScale 说明](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/THIRD_PARTY_NOTICES.md)。

```bash
mkdir -p results/huscale_t2
source_run=$(mktemp -d "$PWD/results/huscale_t2/source.XXXXXXXX")
(
    cd data/huscale/release-08b3c35
    .venv/bin/python collect.py --check-tracker
    .venv/bin/python collect.py --task task2 --require-all --output "$source_run/run"
)
attempt="$source_run/run/physics/task2_vla_forward/attempt_000_seed_438000001"
PYTHONPATH=src .venv/bin/python -m partymimic.evokeypoint.t2.demo --attempt "$attempt"
```

直接使用本机 `official_438000001` 时可省略 `--attempt`。提取器核对官方成功标志、瓶子位姿与录制时序，然后按手部事件、双脚支撑和瓶子高度提取九个事件，保存到 `data/huscale_t2/skills/task2.json`。其中预抓、抓取、抬升、预放、释放、撤手六个空间目标驱动新规划。其余三个事件保留用于检查。规划器只读取瓶子或盒子坐标系下的关键姿态、场景和出生位姿，源帧号与 40.38 秒的时长均不参与生成。

### 2. 生成、复核和渲染

需要原 L9 资源 `data/humano_l9/resources`、HuScale T2 场景与其引用的物体资源、`results/humano_a3/sparse5.onnx` 及同名 YAML。本机 PartyMimic 环境为 MuJoCo 3.11.0、ONNX Runtime 1.32.0。控制只需要 PartyMimic 环境和提取结果，无须运行 HuScale 的跟踪器。

```bash
export PYTHONPATH=src MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
t2=partymimic.evokeypoint.t2
mkdir -p results/huscale_t2
run=$(mktemp -d results/huscale_t2/repro.XXXXXXXX)
"$py" -m "$t2.collector" --out "$run/base"
"$py" -m "$t2.collector" --verify "$run/base"
"$py" -m "$t2.render" "$run/base"
"$py" -m "$t2.grasp_check" "$run/base"
```

`--out` 使用新目录或空目录。省略 `--seed` 保留源布局。只提供种子且省略 `--layout-index` 时，源桌和目标桌各自的 XY 分量最多平移 2.5 cm 和 5.5 cm，盒子随目标桌移动，瓶子相对源桌再移动最多 1.2 cm，机器人出生点最多平移 3 cm。这里的种子控制布局扰动，源采集种子保持不变。

### 3. 导出到 OpenLambda

```bash
episodes=("$run/base")
for seed in 0 1 2 3; do
    variant="$run/seed_$seed"
    if "$py" -m "$t2.collector" --out "$variant" --seed "$seed"; then
        episodes+=("$variant")
    fi
done
"$py" -m "$t2.export" "${episodes[@]}" --out "$run/dataset"
HF_HUB_OFFLINE=1 ../openlambda/.venv/bin/python tools/data/verify_l9_openlambda.py \
    --meta "$run/dataset/meta/openlambda_dataset.json"
```

训练数据采用 L9 的 46 维本体输入和 50×53 动作块。640×360 头部 RGB、本体和接触状态在动作执行前采样，每步执行后校验所有 qpos。近裁剪面固定在 5 cm，避免整个房间的包围尺寸影响手部可见性。预览视频使用动作执行后的状态。尾部补齐样本通过掩码排除，归一化只统计有效行。

## 实现与验收边界

- [场景](../src/partymimic/evokeypoint/t2/scene.py)保留两张桌、盒底与四面挡板、0.35 kg 自由瓶、三段圆柱碰撞和物体接触对。手指闭合由 L9 的两路标量命令和力矩控制完成。瓶子只受物理作用，没有附着约束。
- [规划](../src/partymimic/evokeypoint/t2/plan.py)按双脚支撑和路线长度重算步态，右腕按新版 Dex3 重新标定，持瓶转身后绕过第一张桌。步行前馈使用世界坐标，新版抓腔偏移随取物桌方向旋转。大幅更换桌子朝向、距离或瓶子几何需要重新标定。
- [物理验收](../src/partymimic/evokeypoint/t2/metrics.py)每个物理子步检查双脚互碰、机器人与桌和盒的接触。要求右手提起至少 5 cm，携带至盒口时连续无接触不超过两帧，提起后不能掉回桌面或地面。末 10 帧要求连续脱手触底。另按 [HuScale 的敞口盒判据](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/humanoidverse/task_generation/physical_success.py#L140-L175)校验末帧整瓶的水平包络和最低点，容差为 1 cm，允许横放和贴壁。
- `retained` 从末帧回查至少 50 帧，要求瓶心投影在盒内、机器人无接触，从真实触底起允许最多连续两帧的底部接触间断。末段速度只记入诊断。`strict` 要求末 10 帧瓶心峰速不超过 3 cm/s。只有该项失败时才会追加一秒静置并重新验收，分层布局最多追加两次。
- [重放](../src/partymimic/evokeypoint/t2/replay.py)检查 1D 时间轴上的每帧 FK、从初始状态重跑的 qpos，以及动作标签经 50/15 和 50/20 两种执行节奏解码后的实体任务结果。两种重放都使用已知动作标签，只能验证数据链路。实测模型泛化能力还需要独立训练和评估。
