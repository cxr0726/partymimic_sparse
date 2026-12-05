# EvoKeypoint 模块 1 · HUMANO A-3 牛奶盒入桶

本例把 HUMANO 的 1–3 条训练示范提纯为对象坐标系下的静态技能，再在原生 MuJoCo 中用冻结的 PartyMimic G1 sparse5 和双侧 Dex3 生成训练轨迹。运行成功的判据覆盖接近、抓起、搬运、松手和入桶后的稳定接触。每次尝试都保留结果，批量采集的训练索引只收录通过确定性重放的轨迹。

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
mkdir -p "$RUN"
python tools/data/check_humano_a3_source.py --out "$RUN/source_geometry.json"
for episode in "$A3/train/advanced/$TASK/data/chunk-000/"*.parquet; do
  name=$(basename "$episode" .parquet)
  python -m partymimic.evokeypoint.skill --episode "$episode" --out "$A3/skills/$name.json"
done
```

下载器按字节范围取出指定训练 Parquet、同版本元数据、牛奶盒和桶的 MJCF/网格、HUMANO G1 XML 及两手的 16 个网格，写入 `data/humano_a3/source_manifest.json`。三条示范的 46 个源文件合计 93,336,493 字节。桌面使用示范元数据中的尺寸和变换。记录中牛奶盒的初态来自首帧自由关节，固定桶的位置来自最终场景布局的静态 actor；两者在源文件中的位置字段语义不同。[固定数据版本](https://huggingface.co/datasets/Symbiosis-Robotics/HUMANO/tree/9a5e0ab7c8d85c742c64693fc08838c996d3c750) · [官方数据格式](https://github.com/Symbiosis-Robotics/HUMANO/blob/d2ea9c993fa7c1f452166f78637add919c59e898/docs/data/format.md)

导出给定训练检查点，或直接复用本工作区已经生成的 ONNX 和同名 YAML。导出器使用训练动作库中的少量动作校验部署接口。

```bash
CKPT=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
python tools/export_deploy_onnx.py "$CKPT" "$RUN/sparse5.onnx"
python -m partymimic.evokeypoint.collector \
  --skill "$A3/skills/episode_000001.json" --onnx "$RUN/sparse5.onnx" \
  --out "$RUN/my_nominal_1"
MUJOCO_GL=egl python -m partymimic.evokeypoint.review "$RUN/my_nominal_1" \
  --out "$RUN/my_nominal_1/replay.mp4"
```

每次执行指定一个新的输出目录。成功返回 0，轨迹被拒收返回 2，两者都有 `report.json`。视频左侧是实际世界状态，右侧是机器人头部视角。使用 `--ego-only` 可以导出与动作一一对应的无字幕头部 RGB。仿真和采集可以无图形界面运行。

固定种子的单次增广和有上限的批量采集可分别运行。这里的批量命令会测试五个种子并记录真实分母。当成功数低于目标且次数用完时，程序以 2 退出，已通过的文件仍在清单中。

```bash
python -m partymimic.evokeypoint.collector \
  --skill "$A3/skills/episode_000001.json" --seed 4 --rounds 3 --out "$RUN/my_seed_4"
python -m partymimic.evokeypoint.batch --skills "$A3/skills/episode_000001.json" \
  --seed 0 --target 5 --max-attempts 5 --out "$RUN/my_batch"
```

## 从示范到执行

1. **提纯**。在原始 HUMANO G1 骨架上用记录的 `qpos/qvel/ctrl` 逐帧做 FK，重建手与牛奶盒、盒与桌/桶的接触。力是简化场景中重建的法向力，操作员的闭手命令是独立事件。用骨盆速度滞回、手部边沿、离桌与触桶事件、零相移滤波和 SE(3) RDP 提取关键帧。抓取锚定牛奶盒的初始位姿，放置锚定桶；两个锚之间平滑转场。三条源轨分别有 557、816、684 帧，整段任务分别保留 57、71、56 个关键帧。
2. **规划**。阶段 B 只读取静态 JSON 和资产。默认 `--planner footsteps` 从示范提取的操作站位反推接近终点，生成四个交替摆脚相位，每次抬脚约 4.5 cm。利用线性倒立摆和未来压力中心预览生成骨盆 XY。开放手指的近似包络靠近盒子时，提前收回右臂，在闭手前恢复抓取目标。抓取、转运和投放的其余动作来自对象坐标中的关键帧，以 50 Hz 五次多项式和 SLERP 重建。设置种子后独立扰动物体和起点，并扰动非接触过渡帧和时长。名义浮动基 IK 使用 MuJoCo Jacobian 与 OSQP，限制关节角、速度和指定碰撞对的距离，支撑脚高权重跟踪固定落点。准静态质心约束只在双支撑时启用。
3. **控制**。原生 MuJoCo 复用 mjlab 的 G1 身体模型和隐式身体 PD，5 ms 物理步，四步一条策略指令。双手移植 HUMANO Dex3 的掌部、14 个活动关节、指节碰撞网格和限矩驱动。每手有一个标量开合目标，在 200 Hz 映射到七个关节的 PD。牛奶盒是 0.10 kg 自由刚体，手、盒、桌和桶之间通过 MuJoCo 接触传力。为复现 Dex3 抓持，场景使用 HUMANO 的 elliptic 摩擦锥及 noslip 求解，这与身体策略训练用的 pyramidal 配置有差异。
4. **世界坐标反馈**。sparse5 目标编码在参考骨盆航向系中。为消除相对桌和桶的漂移，每个控制步用仿真实测的骨盆和右腕误差，修正名义浮动基和 29 个身体关节。右腕误差通过带阻尼的全身 Jacobian 分配，双踝、躯干和基座参与加权约束。导航速度作用于未来基座位置。所有修正先进入广义配置，随后重新做 FK，生成控制器实际收到的六部位窗口。验收时独立逐帧重算 FK，检查关节角，以及窗口内和相邻已发帧之间的关节速度。
5. **回滚、释放和质检**。抓取前保存完整 MuJoCo integration state、策略历史、上一步动作及腕部滤波状态。误差超限时同址恢复并重解 IK，最多三轮腕部补偿。默认 `--release-mode verified` 在右手已抓起盒子、仍持物且进入桶口区域时，从实际状态分叉试开手。分支继续用同一 ONNX、更新后的本体观测及已规划的身体窗口运行，至多验证一秒。收录首个通过全部任务判据的候选，全部失败时保留原释放命令。验收要求抓前盒子保持稳定、右手有载接触且离桌抬升超过 4.5 cm、释放附近仍携物到桶口、末尾连续十帧入桶且已脱手、全程站立、非预期穿透小于 12 mm、状态有限，且抓取和释放帧的腕部误差均不超过 12 mm。最后从初态重放保存的电机动作，逐步独立核对实际身体状态、接触力和同一窗口经 ONNX 重算的动作。[HUMANO A-3 任务判据](https://github.com/Symbiosis-Robotics/HUMANO/blob/d2ea9c993fa7c1f452166f78637add919c59e898/src/humano/tasks/advanced/g1_wholebody_table_milk_to_trash_can_teleop.py)

## 采集格式与本次实测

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

当前训练入口是 `results/humano_a3/stability/footsteps/dataset.json`。三个原始场景均通过，同一组 `000001` 种子 0–4 全部通过。每个收录序列有 640 × 360、50 FPS 的无字幕头部视频，RGB 第 f 帧对应执行第 f 个动作前的物理状态。上一版 `results/humano_a3/validated/dataset.json` 保留作对照，原始场景 1/3 通过，种子 0–4 中 2/5 通过。使用 `--planner legacy --release-mode recorded` 可以复现旧执行路径。对三条示范的偏离定位、策略播放对照、论文实现边界和复现实验命令见[稳定性报告](humano_a3_stability.md)。
