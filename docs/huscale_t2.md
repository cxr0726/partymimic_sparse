# HuScale T2 抓瓶入盒

机器人从第一张桌子上用右手拿起潘婷瓶，绕桌走到第二张桌子，在敞口盒上方松手。实现位于 [evokeypoint/t2](../src/partymimic/evokeypoint/t2)，复用 A-3 / L9 的冻结 Sparse5、G1 与 Dex3、步态规划、全身 IK、50 Hz 控制和 200 Hz MuJoCo 物理。手模型的选择见 [Unitree 与 SONIC 比对](huscale_t2_dex3.md)。

## 本机结果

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

`--out` 使用新目录或空目录。省略 `--seed` 保留源布局。提供种子后，源桌和目标桌各自的 XY 分量最多平移 2.5 cm 和 5.5 cm，盒子随目标桌移动，瓶子相对源桌再移动最多 1.2 cm，机器人出生点最多平移 3 cm。这里的种子控制布局扰动，源采集种子保持不变。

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
