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
2. **接近与操作交接**。默认 `--planner planar` 只从接近技能读取对象系平面路线与站位，根据当前仿真姿态、路径长度和转向生成步序和摆脚时钟。落脚、抬脚与骨盆运动由解析规划产生。走路时双腕使用机器人随身体携带的姿态，身体朝向变化时腕目标一起旋转。控制器仍需完整的可达全身参考。到达后按实测骨盆 XY 与航向容差验收，经过双支撑过渡再跟踪操作关键帧。近桌步态以名义 IK 跟踪支撑足固定落点，准静态质心约束只在双支撑时启用。
3. **控制**。原生 MuJoCo 复用 mjlab 的 G1 身体模型和隐式身体 PD，5 ms 物理步，四步一条策略指令。双手移植 HUMANO Dex3 的掌部、14 个活动关节、指节碰撞网格和限矩驱动。每手有一个标量开合目标，在 200 Hz 映射到七个关节的 PD。牛奶盒是 0.10 kg 自由刚体，手、盒、桌和桶之间通过 MuJoCo 接触传力。为复现 Dex3 抓持，场景使用 HUMANO 的 elliptic 摩擦锥及 noslip 求解，这与身体策略训练用的 pyramidal 配置有差异。
4. **世界坐标反馈**。sparse5 目标编码在参考骨盆航向系中。为消除相对桌和桶的漂移，操作期间利用仿真实测的骨盆和右腕误差，修正名义浮动基和 29 个身体关节。右腕误差通过带阻尼的全身 Jacobian 分配，双踝、躯干和基座参与加权约束。导航速度作用于未来基座位置。所有修正先进入广义配置，随后重新做 FK，生成控制器实际收到的六部位窗口。验收时独立逐帧重算 FK，检查关节角，以及窗口内和相邻已发帧之间的关节速度。
5. **回滚、释放和质检**。抓取前保存完整 MuJoCo integration state、策略历史、上一步动作及腕部滤波状态。误差超限时同址恢复并重解 IK，最多三轮腕部补偿。默认 `--release-mode settled` 用实际桶口和牛奶盒尺寸确定悬停位置。抓稳后移到桶口上方并保持闭手，连续检查盒子、右腕与骨盆的平动与转动速度、盒子底部相对桶沿高度和占用范围。只有达到整段持稳条件才打开右手，落桶后再检查连续接触。没有通过的松手时刻时按失败记录，报告含实际释放帧与持稳判据。验收要求抓前盒子保持稳定、右手有载接触且离桌抬升超过 4.5 cm、释放附近仍携物到桶口、末尾连续十帧入桶且已脱手、全程站立、非预期穿透小于 12 mm、状态有限，且抓取和释放帧的腕部误差均不超过 12 mm。最后从初态重放保存的电机动作，逐步独立核对实际身体状态、接触力和同一窗口经 ONNX 重算的动作。[HUMANO A-3 任务判据](https://github.com/Symbiosis-Robotics/HUMANO/blob/d2ea9c993fa7c1f452166f78637add919c59e898/src/humano/tasks/advanced/g1_wholebody_table_milk_to_trash_can_teleop.py)

### 行走时谁定义手腕

任务层给出平面路径和目标站位。规划器从仿真起点读一次实测姿态，按路程和转角确定交替摆脚的数量，A-3 的三条名义路线均用了四个摆脚相位。站宽和落脚位置来自解析步态。空手行走时双腕相对骨盆航向系保持起始的位置与朝向。直到实测到站，最后十个前视目标也只看到行走和终点驻足。到站后另用 1.2 s 接入示范对象系下的双腕预抓姿态，右腕弧线的额外净空随水平移动距离增加，最高 10 cm。这一过渡允许更换腕部终点而单独检验行走。

50 Hz 控制步的部署 ONNX 输入是 930 个本体历史值（10 帧关节角偏差、关节速度、基座角速度、投影重力、上次身体动作）、80 个实测和参考骨盆四元数历史值，以及 462 个六部位世界系参考值（当前帧和未来十帧的 xyz + wxyz）。部位顺序为骨盆、躯干、左腕、右腕、左踝、右踝。导出器把目标编码在当前参考骨盆航向系中，得到 10 × 51 的目标，并计算当前关键点跟踪误差；身体输出有 29 维。双手开合另送给 DEX-3。

RoboHome 从平面路径调用行走原语，HuScale 用 A* 路线和预训练 SONIC 生成运动。HITCH 的 `WalkGoal` 支持目标 XY 与转向，或显式足步；其行走代码可固定起始臂关节。本例借鉴任务路径与身体参考分层，保留冻结的 PartyMimic，直接生成与其接口相容的腕、踝参考。[RoboHome 附录 B](https://arxiv.org/html/2611.37700v1) · [HuScale §3.1](https://arxiv.org/html/2611.36260v1) · [HITCH §III-B](https://arxiv.org/html/2611.08039v1)

### 松手前的实测条件

当前任务优先把盒底送到桶沿上方 12 cm。若右手保持闭合但低位停靠达不到要求，采集器允许回到持物状态，试用 17 cm 的停靠高度。目标由持盒时的腕盒几何关系和桶口中心确定。在连续 0.40 s 内，每个 50 Hz 步都要求盒子的保守包围盒投影落在桶口内缩区域、盒底高出桶沿 7–22 cm、持续有右手载荷且不碰桌桶。盒子和手腕线速度上限为 5.5 cm/s，骨盆为 4.5 cm/s，踝为 3.5 cm/s。盒子和腕部角速度上限为 0.35 rad/s，骨盆为 0.25 rad/s。满足这些条件和腕部 12 mm 的到位误差后，DEX-3 用 0.24 s 逐步张开。作出第一次开手决定后继续积分一秒，保留该次落桶结果，落桶失败的试验照实拒收。[释放实现](../src/partymimic/evokeypoint/release.py)

### 本轮框架验证

三个原始场景及种子 37–42 的六次扰动均通过完整接触任务、开手前持稳检查、FK 校验和确定性重放。这九次默认只记录指标，三个原始场景另外渲染了调试视频。新版本在 000000、000001、000002 的实际到站误差分别为 0.71、2.30、3.78 cm，1–3 s 的骨盆侧倾峰峰值为 2.43°、2.14°、2.19°。松手开始时间分别为 11.46、11.64、13.60 s，之前 0.40 s 内右腕峰值线速度分别为 3.87、2.84、1.92 cm/s。[名义执行](../results/humano_a3/framework/planar_settled/) · [扰动清单](../results/humano_a3/framework/planar_settled_seeds37_42/manifest.json) · [000001 释放对照视频](../results/humano_a3/framework/release_comparison_000001.mp4)

三条名义轨右手都在发出闭手命令后才接触盒子。扰动种子 42 在伸手过渡中出现一次较早的接触，闭手前盒子相对初态的最大位移为 0.42 mm。单独把两腕提前到行走最后 0.8 s 融合至示范的预抓姿态，双踝和终点保持相同，该种子的第一次接触从第 189 帧提前到 178 帧，最大位移增至 1.70 mm。因此当前默认在到站后才接入示范腕部目标。[种子 42 的腕姿对照](../results/humano_a3/framework/seed42_wrist_transition.json) · [行走输入独立性核验](../results/humano_a3/framework/approach_independence.json)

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
