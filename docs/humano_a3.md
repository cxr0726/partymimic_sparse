# EvoKeypoint 模块 1 · HUMANO A-3 牛奶盒入桶

本例把 HUMANO 的 1–3 条训练示范提纯为对象坐标系下的静态技能，再在原生 MuJoCo 中用冻结的 PartyMimic G1 sparse5 和双侧 Dex3 验证行走、抓起、搬运、持稳、释放和落桶。框架调试默认只写 JSON 报告。需要回看时可单独生成视频，生成训练样本时显式启用轨迹导出。

## 从仓库根目录运行

下面的命令使用仓库的 Python 3.12 环境。使用现有 Python 环境时，额外依赖为 PyArrow、OSQP 和 ONNX Runtime。

```bash
uv sync --locked --extra humano-a3
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python tools/data/fetch_humano_a3.py --episodes 3
TASK=G1WholebodyTableMilkToTrashCanTeleop
A3=data/humano_a3
RUN=results/humano_a3
SKILLS="$A3/skills_planar"
mkdir -p "$RUN"
python tools/data/check_humano_a3_source.py --out "$RUN/source_geometry.json"
for episode in "$A3/train/advanced/$TASK/data/chunk-000/"*.parquet; do
  name=$(basename "$episode" .parquet)
  python -m partymimic.evokeypoint.skill --episode "$episode" --out "$SKILLS/$name.json"
done
```

下载器按字节范围取出指定训练 Parquet、同版本元数据、牛奶盒和桶的 MJCF/网格、HUMANO G1 XML 及两手的 16 个网格，写入 `data/humano_a3/source_manifest.json`。三条示范的 46 个源文件合计 93,336,493 字节。桌面使用示范元数据中的尺寸和变换。记录中牛奶盒的初态来自首帧自由关节，固定桶的位置来自最终场景布局的静态 actor；应分别用这两个字段重建场景。[固定数据版本](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO/tree/9a5e0ab7c8d85c742c64693fc08838c996d3c750) · [官方数据格式](https://github.com/Symbiosis-Robotics/HUMANO/blob/d2ea9c993fa7c1f452166f78637add919c59e898/docs/data/format.md)

上面的提纯命令输出 v2 静态技能。其 approach 段只保存对象系平面路径点和操作站位（XY、航向、容差）。当前桌前通道净空足够，直线接近时中间路径点为空。要复现历史全身示范接近段，可加 `--recorded-approach` 并把输出写入单独的 v1 目录。

导出给定训练检查点，或直接复用本工作区已经生成的 ONNX 和同名 YAML。导出器使用训练动作库中的少量动作校验部署接口。

```bash
CKPT=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
python tools/export_deploy_onnx.py "$CKPT" "$RUN/sparse5.onnx"
MUJOCO_GL=egl python -m partymimic.evokeypoint.collector \
  --skill "$SKILLS/episode_000001.json" --onnx "$RUN/sparse5.onnx" \
  --out "$RUN/my_review_1" --video
```

单次调试默认只产生 `report.json`，成功退出码为 0，未通过物理验收为 2。需要双视角回看时加 `--video`，程序直接从本次重放的内存状态写 `replay.mp4`。视频左侧为世界状态，右侧为机器人头部视角。每次运行指定一个新的输出目录。

可通过批处理在固定种子下测试成功数。批处理默认写 `manifest.json` 和每次尝试的 `report.json`，保留实际分母和失败项。以下命令最多尝试五次，若达到次数上限而未达到目标成功数，退出码为 2。

```bash
python -m partymimic.evokeypoint.batch --skills "$SKILLS/episode_000001.json" \
  --seed 0 --target 5 --max-attempts 5 --out "$RUN/my_batch"
```

当需要离线训练样本时，给单次或批量命令传 `--save-trajectory`。成功样本写 `clean.npz`，拒收尝试写 `rejected.npz`。批处理的 `trajectories` 只列出接受且已实际写出的轨迹。对已存的 NPZ，可再用 `review --ego-only` 渲染与动作逐帧对齐的头部 RGB。

```bash
python -m partymimic.evokeypoint.collector --skill "$SKILLS/episode_000001.json" \
  --out "$RUN/my_export_1" --save-trajectory
MUJOCO_GL=egl python -m partymimic.evokeypoint.review "$RUN/my_export_1" \
  --out "$RUN/my_export_1/ego.mp4" --ego-only
```

## 从示范到执行

1. **提纯**。在原始 HUMANO G1 骨架上用记录的 `qpos/qvel/ctrl` 逐帧做 FK，重建手与牛奶盒、盒与桌/桶的接触。力是简化场景中重建的法向力，操作员的闭手命令是独立事件。用骨盆速度滞回、手部边沿、离桌与触桶事件、零相移滤波和 SE(3) RDP 提取关键帧。抓取锚定牛奶盒的初始位姿，放置锚定桶；两个锚之间平滑转场。三条源轨分别有 557、816、684 帧。v2 的动作关键帧用于抓取、转运和投放段。
2. **接近与操作交接**。默认 `--planner planar` 只从接近技能读取对象系平面路线与站位，根据当前仿真姿态、路径长度和转向生成步序和摆脚时钟。落脚、抬脚与骨盆运动由解析规划产生。走路时双腕使用机器人随身体携带的姿态，身体朝向变化时腕目标一起旋转。控制器仍需完整的可达全身参考。到达后按实测骨盆 XY 与航向容差验收。完成最后一个步态包后，以实测骨盆平面位姿放置操作参考，以实测关节和双足开始新的全身 IK，再经双支撑过渡接入对象系操作关键帧。近桌步态以名义 IK 跟踪支撑足固定落点，准静态质心约束只在双支撑时启用。
3. **控制**。原生 MuJoCo 复用 mjlab 的 G1 身体模型和隐式身体 PD，5 ms 物理步，四步一条策略指令。双手移植 HUMANO Dex3 的掌部、14 个活动关节、指节碰撞网格和限矩驱动。每手有一个标量开合目标，在 200 Hz 映射到七个关节的 PD。牛奶盒是 0.10 kg 自由刚体，手、盒、桌和桶之间通过 MuJoCo 接触传力。为复现 Dex3 抓持，场景使用 HUMANO 的 elliptic 摩擦锥及 noslip 求解，这与身体策略训练用的 pyramidal 配置有差异。
4. **世界坐标反馈**。sparse5 目标编码在参考骨盆航向系中。为消除相对桌和桶的漂移，操作期间利用仿真实测的骨盆和右腕误差，修正名义浮动基和 29 个身体关节。右腕误差通过带阻尼的全身 Jacobian 分配，双踝、躯干和基座参与加权约束。导航速度作用于未来基座位置。所有修正先进入广义配置，随后重新做 FK，生成控制器实际收到的六部位窗口。验收时独立逐帧重算 FK，检查关节角，以及窗口内和相邻已发帧之间的关节速度。
5. **回滚、释放和质检**。抓取前保存完整 MuJoCo integration state、策略历史、上一步动作及腕部滤波状态。误差超限时同址恢复并重解 IK，最多三轮腕部补偿。默认 `--release-mode settled` 用实际桶口和牛奶盒尺寸确定悬停位置。抓稳后移到桶口上方并保持闭手，连续检查盒子、右腕与骨盆的平动与转动速度、盒子底部相对桶沿高度和占用范围。只有达到整段持稳条件才打开右手，落桶后再检查盒在桶内且已脱手。没有通过的松手时刻时按失败记录，报告含实际释放帧与持稳判据。验收要求抓前盒子保持稳定、右手有载接触且离桌抬升超过 4.5 cm、释放附近仍携物到桶口、末尾十帧均脱离双手并满足下述入桶条件、全程站立、非预期穿透小于 12 mm、状态有限，且抓取时的腕位残差不超过 12 mm。最后从初态重放保存的电机动作，逐步独立核对实际身体状态、接触力和同一窗口经 ONNX 重算的动作。[HUMANO A-3 任务判据](https://github.com/Symbiosis-Robotics/HUMANO/blob/d2ea9c993fa7c1f452166f78637add919c59e898/src/humano/tasks/advanced/g1_wholebody_table_milk_to_trash_can_teleop.py)

### 行走时谁定义手腕

任务层给出平面路径和目标站位。规划器从仿真起点读一次实测姿态，按路程和转角确定交替摆脚的数量，A-3 的三条名义路线均用了四个摆脚相位。站宽和落脚位置来自解析步态。空手行走时双腕相对骨盆航向系保持起始的位置与朝向。直到实测到站，最后十个前视目标也只看到行走和终点驻足。到站后另用 1.2 s 接入示范对象系下的双腕预抓姿态，右腕弧线的额外净空随水平移动距离增加，最高 10 cm。这一过渡允许更换腕部终点而单独检验行走。

50 Hz 控制步的部署 ONNX 输入是 930 个本体历史值（10 帧关节角偏差、关节速度、基座角速度、投影重力、上次身体动作）、80 个实测和参考骨盆四元数历史值，以及 462 个六部位世界系参考值（当前帧和未来十帧的 xyz + wxyz）。部位顺序为骨盆、躯干、左腕、右腕、左踝、右踝。导出器把目标编码在当前参考骨盆航向系中，得到 10 × 51 的目标，并计算当前关键点跟踪误差；身体输出有 29 维。双手开合另送给 DEX-3。

RoboHome 从平面路径调用行走原语，HuScale 用 A* 路线和预训练 SONIC 生成运动。HITCH 的 `WalkGoal` 支持目标 XY 与转向，或显式足步；其行走代码可固定起始臂关节。本例借鉴任务路径与身体参考分层，保留冻结的 PartyMimic，直接生成与其接口相容的腕、踝参考。[RoboHome 附录 B](https://arxiv.org/html/2611.37700v1) · [HuScale §3.1](https://arxiv.org/html/2611.36260v1) · [HITCH §III-B](https://arxiv.org/html/2611.08039v1)

### 松手前的实测条件

当前任务优先把盒底送到桶沿上方 12 cm。若右手保持闭合但低位停靠达不到要求，采集器允许回到持物状态，试用 17 cm 的停靠高度。目标由持盒时的腕盒几何关系和桶口中心确定。在连续 0.40 s 内，每个 50 Hz 步都要求盒子的保守包围盒投影落在桶口内缩区域、盒底高出桶沿 7–22 cm、持续有右手载荷且不碰桌桶。盒子和手腕线速度上限为 5.5 cm/s，骨盆为 4.5 cm/s，踝为 3.5 cm/s。盒子和腕部角速度上限为 0.35 rad/s，骨盆为 0.25 rad/s。满足这些物体几何、持物与速度条件后，DEX-3 用 0.24 s 逐步张开。作出第一次开手决定后统一继续积分两秒。固定终点的最后十帧均须脱离双手。可按原任务的空间范围及末帧桶接触验收；若盒斜靠内壁，还可按几何中心和动力学质心持续位于有效开口内、桶沿以下，且有桶底或内壁末态承托验收。末帧之前允许盒在桶内下沉时短暂失去桶接触。报告保留两条判据、开手时的腕距和每次实际落桶结果。[释放实现](../src/partymimic/evokeypoint/release.py)

### 早期框架验证

三个原始场景及种子 37–42 的六次扰动均通过完整接触任务、开手前持稳检查、FK 校验和确定性重放。这九次默认只记录指标，三个原始场景另外渲染了调试视频。新版本在 000000、000001、000002 的实际到站误差分别为 0.71、2.30、3.78 cm，1–3 s 的骨盆侧倾峰峰值为 2.43°、2.14°、2.19°。松手开始时间分别为 11.46、11.64、13.60 s，之前 0.40 s 内右腕峰值线速度分别为 3.87、2.84、1.92 cm/s。[名义执行](../results/humano_a3/framework/planar_settled/) · [扰动清单](../results/humano_a3/framework/planar_settled_seeds37_42/manifest.json) · [000001 释放对照视频](../results/humano_a3/framework/release_comparison_000001.mp4)

三条名义轨右手都在发出闭手命令后才接触盒子。扰动种子 42 在伸手过渡中出现一次较早的接触，闭手前盒子相对初态的最大位移为 0.42 mm。单独把两腕提前到行走最后 0.8 s 融合至示范的预抓姿态，双踝和终点保持相同，该种子的第一次接触从第 189 帧提前到 178 帧，最大位移增至 1.70 mm。因此当前默认在到站后才接入示范腕部目标。[种子 42 的腕姿对照](../results/humano_a3/framework/seed42_wrist_transition.json) · [行走输入独立性核验](../results/humano_a3/framework/approach_independence.json)

### 同一技能的起点、台高与组合随机化

直接复用已有 `skills_planar/episode_*.json` 和冻结的 sparse5 ONNX。单次运行可指定绝对桌面高度及从原起点向外额外后退的距离。距离沿起点到桌面水平投影最近点的方向计算。报告中的 `spawn_to_table_edge_m` 为初始骨盆到桌沿的水平距离，`walk.route_xy_m` 为去往操作站位的路线。

```bash
MUJOCO_GL=egl python -m partymimic.evokeypoint.collector \
  --skill "$SKILLS/episode_000001.json" --start-setback 1.0 --table-height 0.70 \
  --video --out "$RUN/far_70cm"

MUJOCO_GL=egl python -m partymimic.evokeypoint.batch \
  --skills "$SKILLS"/episode_*.json --seed 201 --max-attempts 9 --target 9 \
  --start-setback-range 0.25 1.10 --table-height-range 0.60 0.70 \
  --spawn-stance "$SKILLS/episode_000001.json" \
  --video --out "$RUN/random_201_209"
```

布局的两个轴独立均匀采样，并与原有的局部 XY、过渡腕姿及分段时长扰动使用独立布局随机流。固定种子可以复现同一组条件，manifest 记录每次实际布局和失败项。批处理的 `--video` 同时记录成功和拒收试验，默认只写诊断报告。

不传 `--spawn-stance` 时使用各源示范的初始身体状态。指定共同站姿后，只读取该文件中的 G1 关节配置与速度、骨盆高度、滚转、俯仰和相应速度，并对齐当前任务的起点 XY 与航向。操作关键帧、手指指令、站位、桌盒桶锚点和随机种子仍属于原任务。报告分别记录任务技能和站姿文件的哈希。这个选项可用于有固定站立复位流程的数据生成。

- **行走**。长直线使用连续交替的落脚序列，最后增加 0.40 s 双支撑再检验实测站位。途中双腕保持随骨盆航向移动的携手姿态。原短步基线在示范桌高下，000001 额外后退 0.5、1.0、1.5 m 后，分别用 6.22、10.06、12.62 s 到站。[距离对照](../results/humano_a3/framework/long_walk_controls/comparison.json)
- **操作**。桌面和受支撑的奶盒等量升降。抓取右腕保留相对奶盒的接触姿态，转移段平滑切换到桶锚点。在这组近原桌高的对照中，骨盆、躯干、左腕和双踝保留原参考世界高度，全身 IK 分配右腕任务；桶口仍由桶的碰撞几何决定。底层策略、手部驱动和验收容差对各布局相同。[高度重定向](../src/partymimic/evokeypoint/height.py)
- **提前碰盒**。在已有回滚预算内，若第一次伸手交接期间盒子从稳定初态位移超过 2.5 cm，恢复到站后的仿真与控制器快照，将过渡中段的张开腕沿远离盒子的方向收回一个盒宽，再重解全身 IK。交接两端的位姿保持相同。确定性重放另用 200 Hz 统计闭手前的手盒接触，以捕捉 50 Hz 状态采样之间的触碰。[采集与回滚](../src/partymimic/evokeypoint/collector.py)

000001 的固定对照使用相同技能、相同模型与同一盒/桶布局。骨盆距桌沿 0.625 或 1.625 m，分别搭配 0.60、0.65、0.70 m 桌高，六种组合均通过。三条源技能在原起点分别使用 0.60、0.70 m 桌高，也得到六次通过。两组包含重叠试验。验收使用穿透深度和任务接触判据，部分通过样本仍有短时手桌载荷。000000 在 0.70 m 桌面的手桌峰值为 44.5 N。[固定六组视频](../results/humano_a3/layout_validation/settling_2s/comparison.mp4) · [跨示范桌高与接触报告](../results/humano_a3/layout_validation/settling_2s/height_checks/summary.json)

000001 在 0.75 m 桌面上的第一遍第 182 帧食指擦碰奶盒，持续 5 ms，闭手前最大盒位移 5.26 cm。恢复第 164 帧后使用 7.51 cm 腕部回撤，闭手前最大盒位移降至 2.82 mm，通过实际抓取与落桶。恢复后闭手前仍有四个带载物理子步。这个用例的最大抬升为 4.57 cm，接近 4.5 cm 验收线。[首次与恢复对照视频](../results/humano_a3/layout_validation/settling_2s/raised_table_comparison.mp4) · [原始冲击记录](../results/humano_a3/layout_validation/height_checks/ep1_075_first_divergence_200hz.json) · [恢复报告](../results/humano_a3/layout_validation/settling_2s/raised_table_recovery/report.json)

组合随机化使用三条静态技能轮换，额外后退均匀取 0.25–1.10 m，桌面高均匀取 0.60–0.70 m，同时启用原有局部扰动。加入伸手回滚前，种子 101–112 通过 7/12，四次未到站，一次身体任务通过但参考关节速度证书未通过。最终版本在另一组种子 201–209 通过 4/9，三条源技能分别为 2/3、2/3、0/3。拒收中，000002 的三次实际到站误差为 12.80、13.63、13.34 cm，超过 8 cm 容差。另有一次未达到全部开手条件、一次开手后未通过连续入桶。两个批次分别报告。种子 208 生成报告前进程中断，最终批次按相同种子、技能顺序和参数续跑完成。[最终九次记录与视频](../results/humano_a3/layout_validation/final_random_201_209/manifest.json) · [前一组十二次](../results/humano_a3/layout_validation/settling_2s/random_101_112/manifest.json) · [种子 103 的横向落脚偏移](../results/humano_a3/layout_validation/settling_2s/navigation_seed103/diagnosis.json)

000002 在种子 203 上保留原姿态、仅清零初速度后，到站误差由 12.80 cm 变为 12.85 cm。保留同一任务的起点 XY、朝向、操作站位和操作技能，改用 000001 的身体复位状态后，到站误差降为 3.96 cm，骨盆侧倾峰峰值从 5.95° 降至 2.31°，整条任务通过。起始身体状态同时影响物理执行和由实测姿态生成的足步、携手参考。[行走对照视频](../results/humano_a3/layout_validation/calibrated_spawn/seed203_comparison.mp4) · [三组初态消融](../results/humano_a3/layout_validation/spawn_posture_ablation/summary.json)

原短步基线的种子 201–209 全部改用同一站姿后，9/9 到站，6/9 完成投递，三条源技能分别为 1/3、2/3、3/3。两次未获得开手许可，一次开手后未持续入桶。种子 207 从通过变为拒收，说明标定起始状态对后续释放也有影响。站姿选择来自对种子 203 的诊断。在另行指定的种子 301–306 上，三条源技能各完成两次，合计 6/6，实测距桌沿 1.19–1.71 m，台高 61.2–69.5 cm。六次都用到了一轮抓取前腕部补偿。这些结果对应使用仿真快照的专家数据生成器。[同布局配对报告](../results/humano_a3/layout_validation/calibrated_spawn/matched_summary.json) · [六次新布局清单](../results/humano_a3/layout_validation/calibrated_spawn/fresh_301_306/manifest.json)

HuScale 在支撑面与可行域内生成布局，并检查净空、房间边界、可见性，独立验证留出布局。RoboHome 复用任务专家程序，在重采样场景中执行、回滚、重放。ATLAS 在导航到操作的交接点根据实际骨盆放置参考、根据目标接触点调整末端，对较高物体还会联动调整身体高度并保持双脚着地。当前 A-3 实验覆盖平地、相同资产、仿真真值锚点与两项显式布局变化，更换容器、避障、视觉定位和学习后的 VLA 均需要单独验证。[HuScale §4.1](https://arxiv.org/html/2611.36260v1#S4.SS1) · [RoboHome 附录 B](https://arxiv.org/html/2611.37700v1#A2) · [ATLAS §3.3](https://arxiv.org/html/2611.39194v1#S3.SS3)

### 同站姿九次投递逐帧复核

[九宫格同步回放](../results/humano_a3/layout_validation/calibrated_spawn/paired_201_209_comparison.mp4) 使用上面的原短步基线。每行依次对应三条源示范，逐格标注种子和场景。各格按同一仿真时钟播放，较早结束的格子停在终态。九次重录的物理结果和原报告一致。[逐帧诊断](../results/humano_a3/layout_validation/calibrated_spawn/nine_review/failure_analysis.json) · [视频与报告索引](../results/humano_a3/layout_validation/calibrated_spawn/nine_review/video_manifest.json)

| 种子 | 已完成的动作 | 决定拒收的事件 |
| --- | --- | --- |
| 201 | 已到站并将盒抬高 9.33 cm | 35 个候选停驻分支中，满足连续 0.40 s 稳定条件时，最小腕位误差 14.28 mm，超过 12 mm 开手门限。整次没有发出开手命令。 |
| 207 | 已到站并将盒抬高 8.17 cm | 37 个候选分支中，同一条件下最小腕位误差 29.44 mm。全部 403 个满足稳定条件的候选时刻都触及局部关节补偿幅度上限，终态仍握盒。 |
| 202 | 第 807 帧开始开手，第 814 帧手与盒脱离 | 盒子斜靠桶壁后下沉。最后十帧里，第 903 帧盒在桶内但与桶的接触力为零，第 904 帧恢复到 7.06 N。第 907 帧盒仍在桶内；连续入桶仅 9/10 帧。 |

种子 201 的 865 个合格稳定时刻中有 853 个也触及局部补偿幅度上限。这里统计回滚过程里实际模拟过的候选时刻，不同分支可以共享同一个仿真起点。该诊断定位了当前姿态与限幅下的跟踪瓶颈，全身几何可达域仍可能包含其他站姿或关节解。

### 按到操作站位的距离分配步长

现行平面规划器按每段路线终点往回安排交替落脚。最后 0.80 m 采用原短步尺度，0.80–1.07 m 过渡，更远时使用大步。三个区间相邻异侧落脚的名义中心线推进量分别为 10、13.5、17 cm；实际规划会按路线长度、转角和交替收脚调整。在前进行走巡航期间，左右踝相对中点沿行进方向的初始错位逐渐消除，进站时平滑恢复终点站姿。脚间横向宽度保留。单段不超过 0.80 m 的参考沿用原步序。[解析规划](../src/partymimic/evokeypoint/walking.py)

同一 65 cm 桌面、同一 000001 技能和控制器的四组固定距离（0.767、0.817、1.264、1.763 m）都完成了物理抓放和确定性重放。1.763 m 路线对比如下。实测落脚按足底法向载荷从卸载恢复至承重识别，位置取该时刻的踝部。所有步距投影到直线路径上。[步态对照视频](../results/humano_a3/adaptive_walk/stride_comparison.mp4) · [四种距离及步长消融](../results/humano_a3/adaptive_walk/gait_controls.json) · [每一步的同脚跨距](../results/humano_a3/adaptive_walk/measured_stride.json)

| 1.763 m 路线 | 原短步 | 距离自适应 |
| --- | ---: | ---: |
| 规划摆腿次数、实测到站时间 | 18 次，12.62 s | 16 次，11.34 s |
| 远处落地脚相对另一脚的领先量，中位数（右 / 左） | 19.26 / 0.49 cm | 14.84 / 14.92 cm |
| 同一只脚连续两次落地的前进距离，中位数（巡航 / 近站） | 20.0 / 21.3 cm | 28.8 / 19.4 cm |
| 到站平面误差、全程骨盆侧倾峰峰值 | 5.08 cm，2.33° | 5.12 cm，3.41° |

上表同脚跨距要求两端均处于对应实测距离区间，去掉最后并足。新版的远、近段分别有 3、6 个观测值。在整套新版（含下述跨帧关节限速）上重跑同站姿种子 201–209，9/9 到站，7/9 通过。原先通过的六个场景均保持通过，202 也通过；201、207 仍未满足开手条件。后两者在满足停驻条件时的最佳腕位误差分别为 15.62 和 29.44 mm。本组是已知场景的配对回归。[新版与原版逐种子对照](../results/humano_a3/adaptive_walk/paired_summary.json)

### 30 cm 桌面原腕部重定向基线

将桌面和受支撑的奶盒从 65 cm 同时下调到 30 cm，桶留在地面。短距离接近、三条静态技能、同一 ONNX、手部驱动和验收门限均沿用原设置。逐组各运行三条示范，不额外采样布局。修正前，无论各自站姿或统一站姿都只通过 1/3。000001 一度完成物理投递，但连续两个 20 ms 控制包之间右肘参考跳变 1.004 rad，等效 50.20 rad/s，超过 37 rad/s 上限。现行实现从上一帧已发出的关节配置起在速度范围内生成下一个参考，再做 FK；每条停驻分支都从各自的分叉帧继承配置。

| 复位方式 | 完整验收通过 | 剩余失败 |
| --- | --- | --- |
| 各用自己的示范站姿 | 000000、000001（2/3） | 000002 抓取腕位残差 13.12 mm，超过 12 mm 门限，后续也未触发稳定开手。 |
| 统一用 000001 的站姿 | 000001、000002（2/3） | 000000 已持盒抬升，桶口范围、净空与稳定条件未同时满足，维持闭手。 |

000001 在两组是同一物理设置。该示范在高、低桌闭手时实测骨盆高度分别为 76.7、64.0 cm；低桌时名义骨盆高度参考仍约 77 cm。此次通过属于任务级通过，低桌第 212 帧左膝触桶，峰值 143.3 N、最大穿透 0.33 mm。000000 自身站姿通过的低桌运行中非预期接触载荷为零。额外将躯干、骨盆和被动腕同时下移 14 cm 的试验在跨帧限速修正前通过 0/3，最终使用原高度重定向。本组对应加入实测交接与低桌髋部前倾之前的版本。[30 与 65 cm 同步视频](../results/humano_a3/low_table_030/height_comparison_ep1.mp4) · [结果与消融](../results/humano_a3/low_table_030/summary.json) · [低桌接触审计](../results/humano_a3/low_table_030/force_audit_ep1/report.json)

### HuScale 的标定目标与 ATLAS 的到站交接

HuScale §3.1 的式 (1) 明确给出对象坐标系到世界系的刚体变换。Viser 标定阶段记录每个操作相位的对象相对关键点、时序和手部命令。新布局中，若对象位姿为 `T_world_object`，则关键点的世界位姿为 `T_world_object @ T_object_keypoint`。离桌更远只改变导航起点；奶盒升高 5 cm 而朝向不变时，锚定奶盒的接触目标随之升高 5 cm。HuScale 再从机器人当前实测姿态求有界的在线全身 IK，在 50 Hz 插值目标，并在选定相位交界处按跟踪误差重规划。原文所述适用范围是满足支撑、净空等条件的布局；论文未给出对任意台高均可达的保证。[HuScale §3.1，式 (1)](https://arxiv.org/html/2611.36260v1#S3.SS1)

A-3 的 `expand_skill` 使用相同的对象位姿复合，抓取锚定盒、释放锚定桶，转运时平滑过渡。默认的平面行走在交接时读取实测骨盆 XY 和航向、双踝、身体关节和仿真中的盒桶位姿。整段操作参考先随骨盆平面变换；活动腕在闭手前逐渐回到实测对象系下的目标位姿，转运时切换到桶锚点。桥接参考从当前机器人状态出发。操作段全身 IK 重新初始化，后续每个控制帧仍使用腕与骨盆反馈修正广义坐标并做 FK。可用单次采集命令的 `--no-measured-handoff` 与规划终点交接对照。ATLAS 的相机接触点更新和在线学习器并未进入这一实现。[交接变换](../src/partymimic/evokeypoint/handoff.py) · [ATLAS §3.3](https://arxiv.org/html/2611.39194v1#S3.SS3)

### 实测到站、低桌抓姿和以物体为准的投递

当桌面比示范降低超过 8 cm，随高度差逐渐启用低桌抓姿。降低 35 cm 时，名义骨盆降低 3 cm、向后移 0.8 cm 并前倾 4.5°，胸部绕髋前倾 10°。左腕随胸部做相同刚体变换，保留腕与胸部的相对姿态；右腕保留对象系抓取目标。转运离开奶盒锚点时，额外的髋部修正平滑退出。低桌 IK 对两侧大腿、小腿碰撞体与桶的各凸碰撞块使用 2.5 cm 净空目标。关节限速、支撑足和落地后的动力学跟踪仍参与最终解。[低桌重定向](../src/partymimic/evokeypoint/height.py) · [腿桶距离约束](../src/partymimic/evokeypoint/stabilize.py)

在同一台高 30 cm、共同 `000001` 站姿下复核。旧版 000001 闭手时骨盆后仰 0.65°、胸部前倾 16.0°，旧 000000 示范对应 6.5° 和 22.2° 前倾。只启用实测到站，000001 胸部仍约 16.0°。加入低桌协调后变为 22.6°，仍有约 141 N 的膝桶载荷；进一步加入净空约束，000001 骨盆与胸部分别前倾 5.4°、24.0°，左右膝分别屈曲约 71°、76°，投递通过，非预期载荷峰值降为零。这里胸部俯仰按胸部自身航向测量，视频对齐实际闭手帧。三条统一站姿试验全部通过；000000 仍有右膝触桌，000002 仍有手指触桌。改为各自复位时，000002 的抓取腕位残差约 39 mm，未抓稳。[三画面侧面对照](../results/humano_a3/measured_handoff/low_table_grasp_comparison.mp4) · [姿态幅度和启动时机消融](../results/humano_a3/low_posture/ablation_summary.json)

松手前的腕距是实测右腕与**当前持盒关系推算的桶上方停驻腕位**之间的世界系三维直线距离。该参考由进入停驻时的实测腕位，加上盒中心到桶中心的水平位移和盒底到期望高度的垂直位移得到。它仍用于控制与诊断。开手取决于盒子与桶的真实几何、持物和运动状态，收录取决于开手后继续积分两秒的物理落桶结果。种子 201、207 的新版实测腕距分别为 6.65、3.76 cm，均真实投递通过。旧 202 的相同物理轨道重新评分，最后十帧都在桶内且脱手，第 903 帧的短暂无接触已经允许。[两次松手视频](../results/humano_a3/measured_handoff/settled_drops_201_207.mp4) · [旧 202 逐帧重新判定](../results/humano_a3/measured_handoff/release_only/historical_202_regraded.json)

用同一套步态、场景、站姿、模型与随机种子配对。201–209 的上轮默认版本通过 7/9；只改开手与终态入桶条件，旧交接通过 9/9；再使用实测交接同样通过 9/9。固定新投放判据时，九个布局平均抓取腕位误差从 6.35 降到 5.73 mm，各布局变化方向并不一致。最终实现另在此前报告过的 301–306 六个布局通过 6/6。低桌统一站姿的 000001、000002 抓取腕位误差分别为 11.97、11.95 mm，接近 12 mm 上限。各自站姿中 000000 成功时的非预期载荷为零。所有本轮验收均采用冻住的 ONNX 和确定性物理重放，只保存诊断与视频。[配对汇总及逐次报告](../results/humano_a3/measured_handoff/summary.json) · [低桌自身站姿 000000 完整视频](../results/humano_a3/low_posture/production/own/ep0/replay.mp4)

### 30 cm 桌面下的初始站姿与抓取回滚

对同一条 000002 操作技能，保留起点 XY、航向、奶盒与桶布局，仅改变复位时的姿态和速度。原站姿与共同站姿在到站交接时实测踝间横距分别为 13.02、18.99 cm。第 164 帧交接时，两者对齐后的闭手腕目标相同；首次伸手到第 308 帧闭手时，实测骨盆在世界 Y 方向分别移动 −27.14、−8.14 cm，两者名义 IK 的右腕目标位置仅差 3.3 mm，实际右腕的 Y 坐标已相差 15.6 cm。只替换腿关节与骨盆复位状态并保留原上肢能完成投递，只替换双臂和腰部不能复现同样的改善。

| 第 308 帧右腕到对象系目标的距离 | 首次 | 回滚 1 | 回滚 2 | 回滚 3 |
| --- | ---: | ---: | ---: | ---: |
| 原 000002 站姿 | 185.65 mm | 107.07 mm | 50.18 mm | 38.63 mm |
| 共同 000001 站姿 | 61.90 mm | 25.77 mm | 18.07 mm | 11.95 mm |

两次都回到第 228 帧（闭手前 1.6 s）的物理与控制器快照，修正腕部参考后重解 IK。原站姿末轮直到第 326 帧才出现右手载荷，最长仅连续 3 个 50 Hz 采样；盒子最高升起 3.43 cm，此时右手载荷为零。有载且脱桌时的最大抬升仅 2.16 cm，低于 4.5 cm 的物理抬升条件。共同站姿末轮从第 321 帧到 677 帧持续有载，盒子抬升 35.97 cm。共同站姿的首次运行就已经实际抬起盒子，当时腕位误差为 61.90 mm。腕位误差是闭手时的参考跟踪质量指标，与抓稳/抬升分别记录。

额外对照保持原奶盒、桶、技能和 000002 复位。仅把回滚预算升至九次，腕误差降到 1.27 mm，仍未完成投递。另将接近站位的名义踝间距从 21 调至 28 cm，实测交接踝间距为 22.98 cm，首次伸手的骨盆世界 Y 漂移降至 7.03 cm；在第三次修正后误差为 14.54 mm，第四次为 9.48 mm，并完成投递。该对照同时改变了步态终点和回滚预算，验证范围限于这一固定布局。[双站姿闭环视频](../results/humano_a3/grasp_stance_audit/ep2_reset_comparison.mp4) · [配对与消融逐次记录](../results/humano_a3/grasp_stance_audit/summary.json)

### 离线关键帧如何进入到站后的控制

以 `episode_000001.json` 为例，操作段保存 pick 13、transfer 5、place 30 个关键帧。每帧包含对象坐标系中的右腕和左腕、骨盆和躯干、双踝位姿、手指命令、事件及到下一帧的时间。初次实例化时，`expand_skill` 把对象系位姿与当前奶盒或桶的世界位姿复合，位置用五次曲线插值，旋转用四元数 SLERP，得到 50 Hz 的任务目标。完成行走的最后一条指令后，`register_manipulation` 把这段参考刚性放到实测骨盆平面位置和航向，活动腕在到达闭手时渐进恢复奶盒相对抓取位姿，转运过程中切换到容器锚点。求解器从实测身体关节起步，双支撑时固定实测双踝，重解整个操作段。跟踪时再按实测骨盆和腕位误差修正浮动基及身体关节，FK 生成 sparse5 的前视窗口；Dex3 手指单独按相位执行。[关键帧展开](../src/partymimic/evokeypoint/skill.py) · [到站对齐](../src/partymimic/evokeypoint/handoff.py)

HuScale 经 Viser 标定对象系关键帧，用 A* 与 SONIC 生成导航参考，操作时从实测状态在线解全身 IK，并在选定相位边界按误差重规划。ATLAS 从视频重定向出全身参考，在到站时按实测骨盆对齐，再由头部相机定位的部件接触点编辑活动末端；另有在线学习的命令修正。当前 A-3 从 HUMANO 示范提纯关键帧，采用解析足步、仿真真值对象锚点、到站时重解操作段以及执行中的局部全身反馈。当前评估对比了本地变体，未对三套完整系统做同布局同控制器的闭环基准。[HuScale §3.1](https://arxiv.org/html/2611.36260v1#S3.SS1) · [ATLAS §3.3–3.4](https://arxiv.org/html/2611.39194v1#S3.SS3)

### 转入桶上方持稳时的手臂抖动

原实现进入停驻段时从跟踪移动的前视序列切换到同一 IK 帧重复填充的序列。65 cm 桌面 `000001` 对照中，相邻两个控制包对同一未来时刻给出的右腕位置出现突变。新版复用上一包中与当前时刻重叠的已可达配置，再用 0.40 s 五次曲线接入桶上方的停驻参考，限速后重做 FK。冻结的身体策略、Dex3 开合时长、物体持稳窗口和落桶验收保持同一设置。[正常速度、局部慢放与实测曲线](../results/humano_a3/release_motion/parking_comparison.mp4) · [停驻控制](../src/partymimic/evokeypoint/release.py)

在这组配对中，策略输入里同一未来时刻的右腕位置最大改写量从 66.2 降到 3.1 mm，切换当帧的右臂 PD 位置目标最大跳变从 19.1° 降到 2.2°。停驻开始后 0.40 s 内实测腕部线加速度 RMS 从 4.56 降到 2.07 m/s²，右臂七关节角加速度 RMS 从 15.8 降到 6.7 rad/s²。开手晚了 0.12 s，两次均完成投递。30 cm 桌面配对的腕部线加速度 RMS 从 3.98 降到 1.55 m/s²。[配对指标与同站姿回归](../results/humano_a3/release_motion/summary.json)

### 抓取后持盒转身、直行到左侧桶

单次采集或批量采集可以传入 `--bin-xy X Y`，单位为米，坐标系为仿真世界地面。以下示例使用 65 cm 桌面和原有三条示范中的第二条。生成报告和回放，无须导出训练轨迹。

```bash
MUJOCO_GL=egl .venv/bin/python -m partymimic.evokeypoint.collector \
  --skill data/humano_a3/skills_planar/episode_000001.json \
  --bin-xy -0.85 1.22 --out results/humano_a3/my_left_bin_example --video
```

抓取与近桌提盒使用奶盒附近的示范参考。开始转身前检查两项物理证据：右手有载且盒子脱离支撑时曾抬高超过 4.5 cm，最近五个采样连续持盒。然后用示范结束转运时的身体到桶相对位置，反解面向新桶的站位。解析足步先转向再直行，携物时双腕相对骨盆保持转身前的姿态，右手保持闭合；两脚的名义横距为 30 cm。桶旁的放置参考随站位旋转和平移，开手前还须经过完整携物路线和桶口上方 0.40 s 的连续持稳检查。验收从物理重放重算转角、直行距离、全程持物接触和到站误差，另查携物期间机器人与桌子之间是否出现超过 1 N 的载荷。[规划](../src/partymimic/evokeypoint/carry.py) · [实测指标](../src/partymimic/evokeypoint/carry_metrics.py)

65 cm 桌面、主桶位 `(-0.70, 1.00)`、各条技能使用自身复位时，三条示范都实际持盒到站、开手并落桶。其中两条通过收录。000000 在转身时右手指擦桌，直行中右髋与桌的峰值接触力达到 159.5 N。隔离试验将该模板转身时向桌外移开 12.2 cm，髋桌接触超过 1 N 的采样数从 19 减少到 3，峰值反而增加至 305.4 N，未纳入默认规划。两处其他左侧桶位及 30 cm 桌面的独立组合分别使用 000001 实际复测。实验覆盖当前圆桶和无额外障碍物的平地，路线生成仍需考虑桌边的动态身体净空。[逐次物理报告、视频及原始锚点对照](../results/humano_a3/left_bin/summary.json) · [净空消融](../results/humano_a3/loaded_carry/table_gap0325/ep0/report.json)

桶位 `(-1.57, 0.68)` 使 000001 的解析转角约为直角。实测左转 91.85°，在转向阶段骨盆平移 5.14 cm，随后朝目标方向直行 80.55 cm。687/687 个携物采样中右手始终有载，奶盒始终未接触桌或桶。这条回放携物期间机器人与桌的接触力为零，左右踝之间有两个超过 1 N 的采样，峰值 69.9 N。同一桶位的 000000、000002 也均实际投递成功，000000 因碰桌未通过收录。四个左侧桶位加一个低桌组合共九次物理试验，9/9 入桶，7/9 通过全部验收。这些是固定案例。[接近直角的持盒转向视频](../results/humano_a3/left_bin/evaluation/right_angle/ep1/replay.mp4) · [直行 0.99 m、无非预期接触的回放](../results/humano_a3/left_bin/evaluation/farther/ep1/replay.mp4) · [30 cm 桌面回放](../results/humano_a3/left_bin/evaluation/low/ep1/replay.mp4)

### 低位操作中的非交互手与双脚

HuScale 用 Viser 标定每个相位的对象系身体关键点，执行时从实测全身状态求 IK。论文给出了双手都在跟踪表示中的定义，没有给出所有单手任务统一的闲置腕高度。ATLAS 在实测骨盆处对齐全身示范，仅把感知接触点偏移施加到交互腕。对于低于示范的物体，原文明确只用接触点公式降低交互端。RoboHome 的专家程序调用手部路径和姿态调整原语，在仿真中把操作路径端点对准抓取点，其公开的运动合成说明也没有指定非交互手必须锁在骨盆系。[HuScale §3.1](https://arxiv.org/html/2611.36260v1#S3.SS1) · [ATLAS §3.3](https://arxiv.org/html/2611.39194v1#S3.SS3) · [RoboHome 附录 B](https://arxiv.org/html/2611.37700v1#A2) · [RoboHome 发布内容](https://github.com/Roboparty/RoboHome)

本例的低桌右手抓取用到站后的实测左腕和骨盆构建非交互手参考。每次 IK 迭代重新计算当前骨盆带动的左腕目标，并从左腕雅可比减去骨盆上目标点的雅可比。这能允许骨盆在约束内继续下降，同时给左腕保留抓取前的相对姿态。冻结的跟踪器仍会产生实际跟踪误差。相同 000001 旧步态和复位下，三组闭手时左腕离地高度依次是 86.6 cm（原方法）、75.9 cm（只按名义骨盆变换）、68.6 cm（在全身 IK 内定义相对任务）。三次实际投递成功。[三路同步回放](../results/humano_a3/passive_wrist/low_wrist_comparison.mp4) · [逐次物理指标](../results/humano_a3/passive_wrist/paired_summary.json)

站宽按左右踝间向量投影到骨盆的水平侧向轴计算，单位为米。脚尖外展角取足部前向相对于骨盆航向的有符号水平夹角，左右脚均以向外为正，只在该足承重至少 20 N 的时刻统计。重放报告的 `walk.foot_alignment` 分别记录空手行走、触发的站距补步、持盒转向与直行，左右脚之间的接触力来自每个 5 ms 的物理子步；步行中的两脚还能通过前后错位及离地高度保持净空。

解析足步借鉴 HITCH 的做法，在转向时绕骨盆航向分步安排左右落点，把摆脚落点投影到支撑脚外侧，在摆动时逐渐归正该脚朝向。当前实现限制终点参考偏角在 ±6°，空手短程名义踝距 21 cm、长程平滑增至 25 cm、持物 30 cm。同轴直行先迈落后的脚，已并齐时用确定性的起步侧。九个固定物理用例覆盖的空手接近和持物行走均无双脚间载荷超过 1 N 的物理子步。近直角桶位 000002 的转身碰脚从 99 个子步、170.7 N 降到零；直行时承重足相对骨盆的绝对朝向偏差 P90 从 44.6° 降至 5.7°。单独复测的 201–209 种子仍通过 9/9。[足步实现](../src/partymimic/evokeypoint/walking.py) · [脚部同步回放](../results/humano_a3/foot_clearance/walking_feet_comparison.mp4) · [分相位与种子报告](../results/humano_a3/foot_clearance/summary.json)

在当前 A-3 默认控制流程中，当台面比源示范低逾 8 cm 时，到站后实测站宽。小于 15 cm 则先向支撑脚转移重心，向外迈动较靠中线的一脚。名义宽度 25 cm；接近站位容差边缘时，重新承重阶段的骨盆参考向站位内收，给重心转移留余量。系统确认摆脚确实卸载并抬起、双脚重新连续承重且已减速、实测宽 20–30 cm 及原到站位置与航向检查均通过后，才重新登记操作参考。单手低抓的回滚保留原三次预算和 12 mm 闭手腕位门限。已有物理提盒证据后，利用前两次执行的腕误差估计已观测方向的修正量；若张开的手指已推动奶盒，则在再次接近时留出向上的余量，并在接触目标处平滑归零。[补步](../src/partymimic/evokeypoint/stance.py) · [采集器](../src/partymimic/evokeypoint/collector.py)

30 cm 台面上，000001 使用 000002 的身体复位时，到站宽 9.99 cm；补步后 23.83 cm，闭手时 22.16 cm，实际完成投递。000002 自身复位的最终同设置开关对照中，关闭补步和开启补步的闭手站宽分别为 10.53 和 22.36 cm，从操作交接到闭手的左踝位移分别为 4.28 和 0.82 cm。两次都抓起并送到桶口，最终盒子均停在桶外。该例保留拒收记录。[窄站距完整投递](../results/humano_a3/support_walk/videos/full_low1narrow.mp4) · [补步特写](../results/humano_a3/support_walk/videos/step_low1narrow.mp4) · [000002 失败回放](../results/humano_a3/support_walk/videos/full_low2.mp4) · [整套改动配对汇总](../results/humano_a3/support_walk/summary.json)

八个互异的低桌用例全部通过 FK 和确定性重放，七次通过完整物理验收。各用自身复位时三条技能通过 2/3；统一使用 000001 复位时为 3/3，其中 000001 复用自身复位的同一次执行。000000、000001 另用 000002 复位的两例和低桌加左侧桶的 000001 均完成投递。

对同一个 9.99 cm 站宽的 000001 用例，只关闭补步时，从伸手交接到闭手，骨盆横向移动 27.14 cm，左踝平移 28.58 cm。开启后，两项实测分别为 5.92 和 1.41 cm。对照按开始伸手的时刻同步，两侧相机都固定在同一世界位置。[补步开关与下蹲稳定性对照](../results/humano_a3/support_walk/videos/balance_low1narrow.mp4)

用以下命令可复现同一窄站距下的完整投递。

```bash
MUJOCO_GL=egl .venv/bin/python -m partymimic.evokeypoint.collector \
  --skill data/humano_a3/skills_planar/episode_000001.json \
  --spawn-stance data/humano_a3/skills_planar/episode_000002.json \
  --table-height 0.30 --out results/humano_a3/my_low_stance_test --video
```

### 低桌抓取的腰部侧屈与矢状面分担

基线为 `5c67bc2`。30 cm 低桌的 8 个固定配置使用同一身体跟踪器、DEX-3、原站位和验收条件。旧版闭手时实际腰侧屈均在 25.9°–27.0°，示例 000001 发出的可达参考达 29.79° 模型边界。新参考按目标高度降低骨盆，在示范桌从 65 cm 降到 30 cm 时增加 8 cm 名义下蹲，逐渐减掉示范躯干相对骨盆的侧弯。到站后全身 IK 使用腰侧屈趋向 0°、腰俯仰趋向 16° 的不同软权，并以骨盆侧轴相对重力的方向限制身体侧倾。两项腰部目标随低腕下降而介入，提盒离开桌面后退权。实测闭手关节还受支撑、可达性、腕部反馈和冻结的 sparse5 影响。[高度重定向](../src/partymimic/evokeypoint/height.py) · [逆运动学](../src/partymimic/evokeypoint/ik.py)

同一 000001 自身站姿、闭手时刻的几何消融中，原始腰侧屈 26.56°，仅改变骨盆高度和胸部参考后仍有 25.50°。加入分轴软目标后降到 6.19°，再加入重力方向约束后为 6.79°，该约束同时把躯干侧倾从 23.14° 降到 20.03°。最终方案相对最初基线，胸部侧倾由 34.98° 降至 20.03°。骨盆自身侧倾由 9.12° 变为 13.39°。平衡仍由多个关节共同完成。[四组物理消融](../results/humano_a3/sagittal_squat/ablation.json) · [同步视频](../results/humano_a3/waist_and_stride/videos/low_table_squat.mp4)

| 000001 自身站姿 | 基线 | 分轴 IK 与骨盆重力约束 |
| --- | ---: | ---: |
| 闭手时骨盆离地 | 66.8 cm | 61.3 cm |
| 腰侧屈 / 腰俯仰 | 26.6° / 26.2° | 6.8° / 23.5° |
| 左 / 右髋屈曲幅度 | 47.8° / 47.0° | 60.6° / 65.2° |
| 左 / 右膝屈曲 | 71.2° / 75.0° | 81.4° / 88.2° |
| 伸手阶段腰侧屈力矩 RMS / 绝对峰值 | 12.8 / 17.4 Nm | 8.2 / 12.6 Nm |
| 伸手阶段腰俯仰 / 右髋俯仰 / 右膝峰值 | 17.8 / 22.1 / 40.3 Nm | 21.2 / 35.5 / 52.4 Nm |

报告 `replay.pick_joint_load` 对每个 5 ms 物理子步记录仿真广义关节驱动力矩，自操作交接到闭手统计 RMS 和绝对峰值。宇树对腰俯仰与侧屈采用双电机四连杆并联模型，实际传动关系随姿态变化。本项目场景中的独立轴向 50 Nm 力矩上限无法换算出实机持续电流、温升或电机余量。HITCH 的公开实现也按骨盆高度构造低姿态种子，前倾先分配给骨盆，余量交给腰俯仰。[宇树 G1 模型](https://github.com/unitreerobotics/unitree_rl_mjlab/blob/main/src/assets/robots/unitree_g1/g1_constants.py#L150-L161) · [HITCH 低位姿态](https://github.com/Axellwppr/HITCH/blob/275afdf06c8b9ac6e3a3e17afeeec0d2ae0b2e88/src/wbc/helpers/gait.py#L33-L49)

整机跟踪误差会吃掉名义避碰余量。仅加入上述矢状面偏好时，000002 的两种站姿在低抓段分别出现 380.9、382.5 N 的非预期接触峰值，主要来自右大腿与桌沿。最终版在到站后先从实测状态求一次普通间隙的参考，按该段每一帧做 FK，检查双侧大腿碰撞体与桌面的最小距离。若名义净空小于 15 mm，就为该次操作重解 IK，把大腿到桌面的规划间隙增至 55 mm。这个选择发生在执行前，并在后续抓取回滚中复用。其他站姿沿用普通间隙。000002 两次预检的名义最小距离都约 8 mm。[中间版本接触的部位和帧](../results/humano_a3/waist_and_stride/contact/low2common/contact.json) · [各布局配对](../results/humano_a3/waist_and_stride/paired_summary.json)

最终 8 个不同的 30 cm 低桌配置均实际完成投递并通过 FK 和确定性重放，基线为 7/8。原来失败的 000002 自身复位现以 11.69 mm 的闭手腕位误差完成抓取并落桶。两种 000002 站姿的全程非预期接触峰值分别为 17.85 N 和 10.68 N。000001 自身复位仍在闭手后的近桌转运动作第 373 帧发生一次双踝接触，峰值为 35.73 N。该例伸手至闭手期间没有超过 1 N 的非预期接触。完整左桶组合回放包含行走、下蹲、持盒转身、直行与投递。[000001 残余接触定位](../results/humano_a3/waist_and_stride/contact/verified_low1/contact.json) · [低桌左桶完整视频](../results/humano_a3/waist_and_stride/verified/lowcarry1/replay.mp4)

### HITCH 的直行步长与持盒步态

HITCH 官网 `arena-shelf` 在 18.92–22.36 s 有一条持物直行 1.12 m 的命令。在 HITCH 发布版本 `275afdf06` 上，以 75 cm 名义骨盆高度复算相同命令，中段连续异脚落点相隔 27.9–28.0 cm，同脚跨距约 55.9 cm，最后一步收齐。摆动和换重时间为 0.42 s、0.12 s。这些是已知起姿的规划值。官网片段缺少实测触地坐标，按脚长粗估与约 28 cm 的量级相符。[官方片段](https://hitch.axell.top/media/arena-shelf/front.mp4#t=18.92,22.36) · [命令与物理时间](https://hitch.axell.top/data/arena-shelf.json) · [HITCH 步态与姿态参数](https://github.com/Axellwppr/HITCH/blob/275afdf06c8b9ac6e3a3e17afeeec0d2ae0b2e88/src/wbc/helpers/gait.py) · [轨迹生成](https://github.com/Axellwppr/HITCH/blob/275afdf06c8b9ac6e3a3e17afeeec0d2ae0b2e88/src/wbc/skills/walking/trajectory.py#L164-L185)

原版将最后 0.80 m 全部分配给 10 cm 的靠站步。新版按距操作站位的剩余路程预算 28、22、16 cm 的前进量，进入最后 16 cm 后完成落脚并收齐。摆动时间随该脚的运动距离变化，起落端垂直速度、加速度归零，持物最后两步按足部平均速度减速。原地转身、横移和明显斜向的进站使用保守步态。基本向前的路线，空手达到 1 m、持盒达到 45 cm 时即可启用上述步幅。[路径和时序](../src/partymimic/evokeypoint/walking.py) · [支撑与摆脚](../src/partymimic/evokeypoint/stabilize.py)

为对齐 HITCH 的路程，A-3 将桶放在 `(-1.7478731637941434, 0.881027194050743)`，使用 65 cm 桌面和 `000001` 自身站姿，转约 90° 后仍需直行 1.12 m。这里的步长按 50 Hz 实测重新承重时两踝沿行进方向的距离统计，同脚跨距取同一只脚相邻两次落地的前进量。旧版的最大前后踝距为 16.0 cm，直行及靠站用时 8.78 s。新版六次实测依次为 26.4、27.2、29.0、20.9、15.3、0.1 cm，同脚最大跨距 56.8 cm，用时 4.66 s。两次均完成真实投递。[按转弯结束时刻同步的视频](../results/humano_a3/waist_and_stride/videos/walking_112cm.mp4) · [逐落脚对照](../results/humano_a3/waist_and_stride/hitch_112m.json)

承重足的晃动用相邻两帧均承重至少 80 N 的踝部平面速度及角速度统计，包含足底滚动造成的踝关节位移。0.78 m 左侧桶布局的两项第 90 百分位从 3.97 降至 1.81 cm/s、从 43.0 降至 22.1 °/s。1.46 m 布局双脚互碰力峰值从 90.6 N 降至零，但骨盆横向摆幅从 16.8 增至 20.3 cm。1.93 m 的 `000002` 成功到站并入桶，承重踝运动反而增加。单项步长或快慢不能替代这些分相位指标。[1.46 m 动作对照](../results/humano_a3/waist_and_stride/videos/walking_after_turn.mp4) · [完整步态评估](../results/humano_a3/stride_refine/summary.json)

六个固定步态场景和正常桌高种子 201–209 均已通过完整物理验收、FK 和确定性重放。另设的 1.12 m HITCH 距离对照也独立完成投递。以下命令复现后一场景，默认只写报告与视频。

```bash
MUJOCO_GL=egl .venv/bin/python -m partymimic.evokeypoint.collector \
  --skill data/humano_a3/skills_planar/episode_000001.json \
  --bin-xy -1.7478731637941434 0.881027194050743 \
  --out results/humano_a3/my_112cm_carry --video
```

## 显式导出的采集格式与历史基线

`clean.npz` 用于通过的轨迹，`rejected.npz` 用于诊断。实际送入策略的每个十帧窗口共享本控制步的参考骨盆坐标系，并带有本步反馈。训练完整动作块时读取同一步的 `sparse5_goal`，直接拼接跨步的 `label53` 会混合多个坐标系。令 N 为 50 Hz 控制步数，时刻 f 的观测先于第 f 个动作，物理状态序列有 N+1 帧。

| 字段 | 形状 | 含义 |
|---|---|---|
| `ref_window` | N × 11 × 6 × 7 | 实际发送的当前及未来十帧，世界系 xyz + wxyz |
| `ref_qpos_window` | N × 11 × 36 | 每个实际参考的可达配置，世界系骨盆 xyz + wxyz 与 29 个 SDK 顺序身体关节。用于从 FK 独立复核 `ref_window` |
| `sparse5_goal`、`label53` | N × 10 × 51、N × 53 | 当前参考骨盆航向系下的完整未来目标、第一步 51D 与本步双手开合 |
| `action`、`hand` | N × 29、N × 2 | ONNX 身体输出、左右 Dex3 协同目标，1 为闭合 |
| `qpos`、`qvel`、`actual`、`milk` | N+1 帧 | 场景状态、六个实测跟踪部位与牛奶盒世界位姿 |
| `forces`、`engagement` | (N+1) × 6 | 躯干、臂、腕、手、基座、脚的外接触法向力和参与度。参与度由力或部位运动速率触发 |
| `task_contact`、`in_bin` | N+1 帧 | 两手与盒、盒与桌/桶的法向力、非预期接触力与穿透深度、两手与盒的切向滑速、入桶判定。列名见报告 |
| `target_world`、`corrected_world`、`fk_world`、`ik_root_joint` | N+1 帧 | 目标、回滚修正目标、名义 IK 的 FK 和骨盆加 SDK 顺序身体关节 |
| `physics_initial`、`physics_fork`、`fork_*` | 快照 | 复原初态和操纵段状态所需的物理、策略历史与滤波状态 |

基线提交 `734bad6` 使用 `--planner footsteps --release-mode verified` 的 A-3 训练清单是 `results/humano_a3/stability/footsteps/dataset.json`。三个原始场景均通过，同一组 `000001` 种子 0–4 全部通过。每个收录序列有 640 × 360、50 FPS 的无字幕头部视频，RGB 第 f 帧对应执行第 f 个动作前的物理状态。上一版 `results/humano_a3/validated/dataset.json` 保留作对照，原始场景 1/3 通过，种子 0–4 中 2/5 通过。对 v1 技能使用 `--planner legacy --release-mode recorded` 可以复现更早的执行路径。上面的基线成绩使用当时的行走和释放条件。对三条示范的偏离定位、策略播放对照、论文实现边界和复现实验命令见[稳定性报告](humano_a3_stability.md)。
