# HuScale T2 抓瓶入盒

机器人从第一张桌子上用右手拿起潘婷瓶，绕桌走到第二张桌子，在敞口盒上方松手。实现位于 [evokeypoint/t2](../src/partymimic/evokeypoint/t2)，复用 A-3 / L9 的冻结 Sparse5、G1 与 Dex3、步态规划、全身 IK、50 Hz 控制和 200 Hz MuJoCo 物理。手模型的选择见 [Unitree 与 SONIC 比对](huscale_t2_dex3.md)。

## 120 条分层采集与 OpenLambda 导出

本机正式数据集的训练入口是 [data_vla/t2_120/meta/openlambda_dataset.json](../data_vla/t2_120/meta/openlambda_dataset.json)。[采集报告](../results/huscale_t2/batch120/README.md)记录实际起点分布、每次采集、耗时、初始头摄可见性和 OpenLambda 读取检查。保留原始训练相机和 50 Hz 采样。橙色 FK 参考仅用于评审视频。

[批采入口](../src/partymimic/evokeypoint/t2/batch.py)使用 `extended` 采样配置。以取物桌朝向为坐标系，+X 向前，+Y 向左。机器人相对源示范起点在 X 方向采样 −40 至 +10 cm，Y 方向 ±14 cm，朝向相对示范初始朝向偏转 ±12°。瓶心在桌面 X 方向仍为 −21 至 −14.5 cm，Y 方向为 −36 至 +36 cm。两张桌子、目标盒、瓶子的初始姿态和高度不变。

- 沿桌子长边分六区，每区等分 20 条宽 6 mm 的小区间。每个小区间内连续随机采样一个成功瓶位。每组连续六个编号各落在不同分区，区内顺序由种子打乱。
- 初次布局编号等于数据集索引。若全流程拒收，在同一小区间用编号加 120 再采。新布局重抽瓶心和机器人起点。每次布局都保留报告，入选数据的 `source_episode_index` 指回实际布局编号。
- 抓取和放置各最多两轮修正。保留 [L9 回放优化](evokeypoint_task_refinement.md) 的 FK、确定性、50/15 和 50/20 复核。相同初态内的回滚、延长静置或重新验收都算一次布局尝试。成功率以最终成功数除以所有已完成的布局尝试数。扰动通过数、初始画面边缘和持瓶指节数单独统计。
- 每条通过后独立渲染。首帧是首个动作之前的相机观测，逐步检查实际状态与存档 qpos 一致。渲染完成标志位于数据集的 `.t2/`。最终检查所有输入输出文件摘要、120 个不同横向小区间和重试链，再计算整批归一化参数并发布 `meta/`。
- 采集墙钟时间从首次尝试开始到最后一次物理采集完成。总墙钟时间持续到数据集元数据写完，含与采集重叠的渲染。若中断后续跑，墙钟时间包含停机间隔。单次尝试均耗时按各自起止时间的差计算。

从仓库根目录运行。默认技能、模型和场景见下文。下例使用独立目录，保留已交付的 120 条数据。

```bash
export PYTHONPATH=src MUJOCO_GL=egl
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m partymimic.evokeypoint.t2.batch \
    --root results/huscale_t2/replicate120 --out data_vla/t2_replicate120 \
    --seed 2026122301 --workers 6 --render-workers 2
```

中断后保持相同种子和路径重跑即可，按可用内存调整进程数。每个小区间默认至多 12 次布局尝试，`--max-attempts` 可调整。所有渲染都完成后可单独使用 `--publish-only` 汇总。已有合格轨迹或渲染结果会校验后复用。可用 `collector --seed 2026122301 --layout-index 17 --layout-profile extended --out 新目录` 单独复跑某一布局。省略 `--layout-profile` 仍按下面的小范围试验采样。

## 瓶位和机器人起点分层试采

[温和布局采样](../src/partymimic/evokeypoint/t2/layouts.py)以取物桌中心为原点。面向取物桌时，+X 向前，+Y 向左。源示范的瓶心在 (−18.09, +39.67) cm。源桌、目标桌和盒子固定，沿用示范的瓶身朝向和高度。道具与物理配置见[场景资产对照](huscale_t2_assets.md)，G1 和 Dex3 见[机器人资产对照](huscale_t2_robot_assets.md)。

| 随机量 | 采样范围 |
| --- | --- |
| 瓶心 Y | −36 至 +36 cm，沿 95 cm 长边分六个等宽区，每区 12 cm |
| 瓶心 X | −21 至 −14.5 cm，距前沿 9 至 15.5 cm |
| 机器人平移 | 相对示范起点，沿桌面 X 轴 ±10 cm，沿 Y 轴 ±14 cm |
| 机器人偏航 | 相对示范起始朝向 ±8° |

同时提供 `--seed` 和 `--layout-index` 可启用该模式。编号对 6 取余决定分区，每个区间内均匀抽样。每次抽样只依赖主种子和编号，支持打乱顺序和并发执行。正式采集可按每个区间的合格条数配额补采，失败时在同一区间选取未使用的编号，例如原编号加 6 的倍数。只用总合格数停止采集可能让较难抓的位置占比偏低。

[采集器](../src/partymimic/evokeypoint/t2/collector.py)先让冻结的 Sparse5 按规划试走。依据到桌前的实际骨盆位置修正抓取腕位，平移补偿上限为 9 cm。预演搬运后，若抵达放置站时位置误差超过 3.5 cm，重新规划搬运段，目标平移改变量至多 33 cm。两个测量点均停在预览窗口完整的最后一帧。正式验收从保存的初态重新开始，全程使用固定的参考命令。唯一失败项为落稳时，每次延长一秒静置并从头复核，最多两次。末 10 帧峰速阈值始终为 3 cm/s。

### 分层布局默认启用两轮物理回放优化

传入 `--layout-index` 时，在预演基础上进行抓腔几何标定、实测腕位迭代、阶段回滚和扰动选优。`--refine-rounds 0` 可复现下方的初版试验。未传入布局编号时默认关闭。采集输出仍使用原来的 50 Hz 和 200 Hz 时钟以及独立的整段验收。稳定落在盒内即可，允许瓶身贴壁。

[跨任务复用指南与复跑命令](evokeypoint_task_refinement.md)说明如何使用 L9 组件。[12 个布局对照和四条视频](../results/huscale_t2/optimization12/README.md)使用相同初态。两组均 12/12 通过。关手前的抓腔中心误差均值从 5.63 降到 2.46 mm，持瓶期间至少四个指节受力的帧占比从 93.28% 升至 99.69%。轴向 2 cm 扰动从 70/72 升至 72/72，其中水平四个方向也参与选优。单独保留的水平对角线 2 cm 扰动两组均通过 48/48。

### 初版分层试验（仅站位预演）

主种子为 `20261223`。0–5 用于调试与导出，6–11 在采集参数确定后验证，未合并到训练数据。首轮沿用原腕部补偿时，0 和 1 没有提起瓶子。加入预演后，3 的 50/15 回放多留一秒仍有 3.84 cm/s 的末段峰速，追加第二秒后通过。12 个编号均保留原采样位置。最终 12 条均通过整瓶入盒、确定性重放、FK 核验和 50/15、50/20 两种动作块回放。该结果反映本次示范生成能力，尚未训练 T2 VLA。

- [逐条结果与视频](../results/huscale_t2/layout_pilot/README.md)包括两组六宫格和 12 条三视角录像。左侧原色为步进后的实测姿态，半透明橙色为同一控制帧的 Sparse5 世界坐标 FK 参考，手指使用闭合命令。参考没有逐帧贴合骨盆，行走后可见全局位移差。瓶子、右侧特写和头摄均为实测。渲染参数 `--no-reference` 可关闭叠加。
- 12 个初态均在 640×360 头摄中完整可见，逐像素比较瓶子单独渲染和整场景分割，另核对网格顶点投影。对 0–5999 的 6,000 个初态只检查瓶身凸包投影，未发现裁切，14 个距边缘不足 5 像素。训练如使用随机裁剪，应额外核对瓶身可见性。
- [导出数据](../data_vla/t2_layout_pilot/meta/openlambda_dataset.json)包含 7,329 帧。OpenLambda 读取验证通过，含 7,035 个完整动作窗口、294 个尾部掩码窗口。训练 RGB 在动作前采样，无橙色叠加。

用原有的 `grasp_check` 分别给 12 条轨迹施加右腕前、后、左、右、上、下六个方向的偏移。1 cm 通过 72/72，2 cm 通过 70/72。1 号和 3 号在向左偏移 2 cm 时未提起。这项扰动只测到标称提起后两秒，数据集不包含扰动轨迹。

### 复跑分层试采

以下示例用当前默认的两轮优化对六个分区各采一条。复跑初版时给采集器增加 `--refine-rounds 0`。默认资产和权重见下文。单个布局未通过时保留原始报告，停止该示例的导出，避免混入未验收记录。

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

五条均通过 CPU ONNX 确定性重放、FK 核验、50/15 与 50/20 动作块重放。原场景的阶段长度依次为靠近 258、抓取 137、搬运 693、放置 114、静置 38 帧。布局 2 落盒后仍在滚动，自动追加 50 帧静置，并重新验收整条轨迹。落稳标准仍为末 10 帧脱手触底且瓶心峰速不超过 3 cm/s。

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
- 新版 OpenLambda 入口为 `data_vla/t2_deep_grasp/meta/openlambda_dataset.json`。共 6254 帧，6009 个完整窗口，245 个有尾部掩码的窗口。旧版 `data_vla/t2/` 和 `results/huscale_t2/sparse5_438000001/` 保留用于对照。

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
- [规划](../src/partymimic/evokeypoint/t2/plan.py)按双脚支撑和路线长度重算步态，右腕按新版 Dex3 重新标定，持瓶转身后绕过第一张桌。步行与腕部补偿根据这条路线的实测跟踪偏差设置，使用世界坐标。大幅更换桌子朝向、距离或瓶子几何需要重新标定。
- [物理验收](../src/partymimic/evokeypoint/t2/metrics.py)每个物理子步检查双脚互碰、机器人与桌和盒的接触。要求右手提起至少 5 cm，携带至盒口时连续无接触不超过两帧，提起后不能掉回桌面或地面。末 10 帧要求脱手触底，瓶体中心速度不超过 3 cm/s。另按 [HuScale 的敞口盒判据](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/humanoidverse/task_generation/physical_success.py#L140-L175)校验整瓶的水平包络和最低点，容差为 1 cm，允许横放。
- [重放](../src/partymimic/evokeypoint/t2/replay.py)检查 1D 时间轴上的每帧 FK、从初始状态重跑的 qpos，以及动作标签经 50/15 和 50/20 两种执行节奏解码后的实体任务结果。两种重放都使用已知动作标签，只能验证数据链路。实测模型泛化能力还需要独立训练和评估。
