# EvoKeypoint 新任务如何复用 L9 的物理回放优化

目标是在离线采集时用实测抓取误差修正参考动作。交给训练的每条轨迹仍是一整段固定命令，能从保存的初态独立执行。T2 延用 HuScale 成功示范的关键帧和自有步态，控制 50 Hz，物理 200 Hz。下列时间窗口均按控制帧计。

## 先划分职责

| 环节 | 可复用的实现 | 新任务要给出的信息 |
| --- | --- | --- |
| 平足起步、预转和到站重解 | [平足与站位搜索](../src/partymimic/evokeypoint/station.py)、[预转和步态](../src/partymimic/evokeypoint/walking.py) | 支撑面、实际站位、路线、目标容差和全身 IK 回调 |
| 几何与实测残差 | [L9 的抓腔几何](../src/partymimic/evokeypoint/l9/placement.py)、[腕部残差与限幅](../src/partymimic/evokeypoint/l9/collector.py) | 用哪只手、物体参考点、抓取方向、关手前的测量区间 |
| 多轮回放与修正 | [共享的腕部偏移曲线](../src/partymimic/evokeypoint/refinement.py) 和 [L9 手臂 IK 投影](../src/partymimic/evokeypoint/l9/distill.py) | 事件帧、允许改动的范围、下一事件、物体脱手和放置失败如何区分 |
| 快照回滚 | [FrozenTrials](../src/partymimic/evokeypoint/refinement.py) 调用 [L9 FrozenPrefixes](../src/partymimic/evokeypoint/l9/search.py) 和 [sliding_windows](../src/partymimic/evokeypoint/l9/replay.py) | 每个物理子步读力的函数、控制步结束后的观测函数、分支帧 |
| 扰动选优 | [L9 best_probe_index](../src/partymimic/evokeypoint/l9/apple_approach.py) 和 [T2 扰动示例](../src/partymimic/evokeypoint/t2/grasp_check.py) | 候选排序、扰动所在坐标系、幅度、通过条件、另留哪些方向只做测试 |
| 常驻场景与批量搜索 | [Sparse5CollectionRuntime](../src/partymimic/evokeypoint/collection_runtime.py)、[共享 GPU 服务与调度](../src/partymimic/evokeypoint/collection_pool.py) | 场景构造与布局重置、工作量估计、同一分区的重采规则、独立终验 |

[T2 搜索器](../src/partymimic/evokeypoint/t2/refine.py)负责瓶子和盒子的特定规则。[采集器](../src/partymimic/evokeypoint/t2/collector.py)管理试走、搜索、从头验收与落盘。L9 的苹果动作时序、篮筐判据、策略抓空后的重抓数据生成仍留在 L9。

## 1. 定义抓取事件与手内目标

T2 先按到桌和搬运预演修正站位，再用右手闭合量首次大于零、首次下降定位关手和松手。若有多次交接或左右手交替，要为每个事件明确手、目标物体和下一事件。

在半闭合 Dex3 上，取拇指、食指、中指相应碰撞体计算抓腔中心和指间轴。T2 从侧面握瓶，保留瓶身需要的轴向抓取高度，让另外两个方向由模型几何决定。本次右腕坐标系下的目标点约为 (132.3, 60.6, 36.0) mm。换物体或手模型时，重新检查轴向和掌心位置。

取关手前最后 7 帧，逐帧用实测腕部姿态把抓腔中心变到世界系。用物体目标点减去这个中心，各分量取中位数。用实测与指令骨盆的航向差旋转误差向量，避免把行走造成的两个世界原点之差叠加到手上。

## 2. 多轮执行，用物理结果决定下一次尝试

- 抓取阶段先试第 0 轮，再最多修正两轮。T2 每轮用残差的 0.8 倍，单步最多 25 mm，累计最多 45 mm，残差小于 1 mm 时提前停止。每轮从同一基础命令投影累计修正，避免反复修改关节产生漂移。
- 共用的五次平滑曲线在事件前 38 帧开始，前 8 帧到位，保持到后 16 帧，到后 45 帧退出。下一事件可缩短窗口。用手臂 IK 重新生成腕位和 FK 见证，腿、腰和未修改帧保持原值。
- 放置先试原动作。若脱手前已掉瓶，从提起后逐渐加强闭合，最多增加原值的 4%，上限为 1。若放偏，依据盒内坐标的实测偏差修正松手腕位。放置增益 0.65，单步最多 35 mm，累计最多 65 mm。
- 通过完整复核就停止。T2 新采集默认利用撤手和收尾阶段检查瓶子是否留在盒内，允许贴壁，壁距不参与打分。历史 `strict` 模式还会为末段速度超限的候选尝试延长静置。

这些数值是这批瓶子布局的参数。迁移到其他物体，先按手指尺度、材料、事件间距和控制频率确定范围，再用相同初态做对照。

## 3. 回滚只复用控制器已消费且完全相同的前缀

每条初态建立独立的 `FrozenTrials(scene, controller, initial, measure_loads, observe)`。前者回调在每个物理子步读取力，后者在控制帧结束后复制关键点、物体位姿和接触统计。回调只读，不能保留会被下一步改写的数组视图。

1. 在控制动作前同时保存 MuJoCo 积分状态和控制器记忆。T2 选关手修正前、扰动前、提起后、抓取试验结束及松手修正前。
2. 若第一个改动的位姿帧是 `k`，具有 10 帧前瞻的控制器在 `k - 10` 已经看到该变化。按实际消费的完整窗口和双手命令逐字节比较，只恢复到首个差异之前或该动作尚未执行的时刻。没有相符快照时从初态开始。
3. 用 `run(cmd, hand, stop=..., checkpoints=...)` 试跑后缀。扰动试跑只读取缓存。搜索完成后丢弃缓存，最终验收始终重置场景与控制器。

## 4. 扰动参与选优，另留方向做检查

先淘汰未提起、掉落、超限碰撞或失稳的候选。T2 以早期持瓶时至少四个指节受力的帧占比按 0.1 取整排序，同档优先抓腔残差小的候选。按此顺序，在实测骨盆航向系试前后左右各 2 cm 的右腕偏移。复用 L9 的逐个评估，若有候选 4/4 通过即可结束，否则取通过数最多者，同分沿用原排序。

独立报告轴向六方向、水平对角线四方向各 1 cm 和 2 cm 的结果。对角线按总长度归一化，未参与选优。轴向 2 cm 中四个方向与选优重合。扰动只检查到标称提起后 2 秒，不参与导出。增加新任务时另留一组布局验证泛化。

## 5. 最后从初态复核并保留失败记录

[T2 物理判据](../src/partymimic/evokeypoint/t2/metrics.py)检查站立、双脚、机器人与桌盒碰撞、右手提起至少 5 cm、搬运到盒口前的接触和掉落。末 10 帧要求瓶子连续脱手触底，末帧检查 HuScale 敞口盒的整瓶水平包络和最低点，容差 1 cm，允许横放和贴壁。

- 新批次默认 `retained`。从末帧回查至少 50 个控制帧（1 秒），瓶心投影持续在盒内且机器人已松手。从真实触底开始计时，期间允许最多连续两帧的底部接触间断。末段速度仅作诊断，盒内滚动无需追加静置和整段重跑。
- 历史数据 `t2_v1` 采用 `strict`。末 10 帧瓶心峰速须不超过 3 cm/s，只有速度超限时分层布局每次可追加 50 帧、最多两次，并从初态重新验收。旧报告缺少 `delivery_gate` 时按 `strict` 复核。

通过后再做逐帧 FK、确定性重放和 [50/15、50/20 两种已知标签分块回放](../src/partymimic/evokeypoint/t2/replay.py)。若候选失败，继续尝试其他放置方案，最后可用原始规划从头复核。只有全通过才写入 `reference_1d.npz`。查看 `report.json` 的 `refinement.pickup`、`delivery`、`certificates` 和 `selected` 可追踪残差、恢复帧、扰动、复核和最终选择。

## 6. 新任务如何接入常驻场景和共享 GPU 搜索

1. 参照 [T2CollectionRuntime](../src/partymimic/evokeypoint/t2/collector.py) 封装任务初始化。每个工作进程持有一份技能和一个 `Sparse5CollectionRuntime`。`prepare_scene` 按场景配置和 ONNX 路径缓存模型与控制器。布局变化通过 `set_layout(anchors)` 更新，几何、资源或物理参数变化时更换场景键。每个布局都要重置机器人、物体和控制器历史，重新保存初态。
2. 参照 [T2 批采入口](../src/partymimic/evokeypoint/t2/batch.py)，用 `spawn` 创建工作池。主进程用 `sparse5_service` 启动一份 [Sparse5GpuService](../src/partymimic/evokeypoint/sparse5_gpu.py)，启动时核对 PT 和 ONNX 的输入及动作。各工作进程通过 `connect_gpu_worker` 取得独立槽位并把预测器交给常驻对象。GPU 合并低层策略推理，MuJoCo 在工作进程内执行。未指定 PT 时使用 CPU ONNX。
3. 向 `accepted_layouts` 提供 `effort`、`worker` 和 `redraw`。按预计工作量从大到小提交，T2 用接近距离和绕桌距离估算。`worker(layout, cpu_fallback)` 在独立 CPU ONNX 终验并落盘后返回是否通过。GPU 搜索未通过时，同一池优先用原初态在 CPU 重新搜索。仍未通过再由 `redraw` 在同一分区重抽，预算用尽返回 `None`。服务或文件异常直接报错，保留已完成的布局。
4. 正式复核通过 `cpu_controller` 获取 ONNX 控制器，重置后执行整条固定命令。搜索快照只用于候选比较。对同一布局分别做冷启动、跨布局复用及 GPU 搜索后的 CPU 复核，检查初态、接触、FK、确定性、分块回放和导出首帧。另测中断续跑和 CPU 回退，确认每个分区只发布一条成功记录。命令见 [T2 批采说明](huscale_t2.md)。

## 7. 先检查进站与双脚支撑，再做手腕微调

新任务可以直接复用 [station.py](../src/partymimic/evokeypoint/station.py) 和 [walking.py](../src/partymimic/evokeypoint/walking.py)。[T2 两张桌子的接入示例](../src/partymimic/evokeypoint/t2/landing.py)只定义任务坐标、路线、容差与手部目标。L9 和 T2 共用预转判断、站位增量限幅、步态变速、关节过渡和 FK 平移。L9 保留原有初态、任务搜索及验收逻辑。

### 从物理初态生成进场参考

先在桌面或工作区的局部坐标下检查起点、目标和偏航的联合分布。源示范可能从桌边出发，在它周围对称随机化仍会造成单侧进场。做成对实验时，保持种子、分区、重抽序列、目标和所有扰动一致，只替换局部坐标中的标称位置。参考 [T2 布局](../src/partymimic/evokeypoint/t2/layouts.py) 的 `extended` 与 `centered`。分别统计目标相对桌面、机器人和相机的位置，以及实际首迈脚。位置居中与偏航对准要分开验证。

1. 保存真实场景和关节初态。平地调用 `level_feet(keypoints)`，给首段规划器传入修正后的副本。仅将左右脚目标的滚转、俯仰归零，保留各自 XY、高度和偏航。物理重置、策略观测以及 IK 初始关节角保持原值。这个目标不要求 IK 结果或实测脚姿严格水平。斜面应使用支撑面法线。
2. 每次改变目的地都重新调用 `approach_preturn(start, goal_xy)`。从起点到指令目标至少 25 cm 且连线方向与骨盆偏航相差大于 35° 时，先用 `_walk_leg` 原地转向，再从转身末帧规划空手进场。短距离或小转角仅跳过预转。负重、避障等路线由任务定义。T2 持瓶时先朝第一张桌的外角转身，再沿两段曲线绕桌。
3. 对空手直线进场，调用 `_walk_leg(..., approach=True, allow_curve=False)` 生成普通足步，保留 L9 的交替落脚、间距保护、斜向收脚和步长调度。默认 `allow_curve=True` 保留 L9 原有的距离和角度判断。需要指定曲线时，向 `_curved_approach_leg` 传入局部 `fraction`，控制点沿终点朝向反向退回 `min(fraction × 双踝中点直线距离, 0.45 m)`。不同路线和搬运段之间不共享可变参数。预转只对准起终点连线，曲线起始切线仍可偏离物体方向。

### 低成本选路

- 参考 [T2 空手进场](../src/partymimic/evokeypoint/t2/approach.py)。在同一预转末姿态上生成候选足步。先用两只脚各自的横向轴检查最大双踝间距，再比较预计转向时的物体投影和行走时长。几何阶段不播放物理仿真。仅对选中路线求 IK，若踝关节接近限位，优先换路线再求解。即使已经预转，末端大角度横移仍可能触限。
- 改变试走落点后，重新计算预转角和足步。优先保留走法以稳定试走反馈，若预估步宽超限再筛选。用任务实际相机、目标尺寸和标定的行走前馈估计投影。上桌目标、地面目标的裁切方向可能不同。投影评分不能代替最终相机分割、持物质量和执行验收。
- 从其他任务复用时，应重新检查普通步态和曲线的站位响应。T2 普通步态按实测误差等量修正，曲线按 1.15 倍修正。通过 `search_station(update=...)` 指定任务策略，并共用 `update_station` 限幅。控制频率、预览窗口和模型关节范围保持一致。

### 每个需要准确操作的站点都做离线实测

- `plan(shift)` 返回一段新的 `Segment(cmd, q, hand)` 和预转弧度。将步行前馈加到**指令目标**，将实际需要到达的位置单独传给 `search_station`。试走后按实测骨盆 XY 减物理目标计算误差，并独立记录偏航偏差。超差时反向修正，每次限幅 15 cm。T2 取物和放置的容差分别为 4.5 和 3.5 cm，累计限幅 33 cm，最多修正三次。始终保留平面误差最小的一次。容差用于决定是否继续调整，耗尽预算仍由整轨物理验收把关。
- 当小幅偏后会显著减少接触面积时，单独检查站位误差沿抓取方向的投影。T2 自适应模式进入取物容差后，若沿桌面法向仍偏后超过 2.5 cm，就在剩余预算内按实测误差等量纠偏。横向或前向同等偏差不会额外触发。迁移时按抓取可达范围重新标定，并用掌心间隙、持物指节数和未参与选优的扰动检查效果。
- 搬运站传入 `prefix=combine(approach, grasp)`。仅执行完前 `len(prefix.cmd) - controller.future` 帧后保存场景与控制器快照，前缀不足一个前瞻窗口时直接从初态开始。Sparse5 前瞻 10 帧，每个候选重放末 10 帧和新后缀。各次搜索结束后恢复初态，清空控制器记忆。
- 同一布局、同一控制器下连续搜索两个站点时，创建一次 `StationPrefix(scene, controller)`，两次调用都传 `reuse`。第一次保存最优试走尚未消费未知后缀时的快照。第二次核对初态、完整前瞻命令和已用手指指令后才恢复，任一不一致就从头运行。更换布局或修改模型后重新创建。报告中的 `reused_prefix_ticks` 记录实际节省的控制帧。正式验收禁用快照。
- 先判断主路线还有没有可用的修正空间。若桌边净空限制使主路线无法继续前推，或者已到站但站姿妨碍操作，可参考 [L9 到桌恢复](../src/partymimic/evokeypoint/l9/docking.py)从实际双脚承重的稳定点生成短步后缀。检查足端与桌边净空、持物接触和接缝连续性，再从头执行整轨。T2 当前只修正主路线，避免把试走停止阈值当成补步触发条件。
- `solve_at_station` 以选中试走的浮动基座和关节角为 IK 初值，固定双脚的实测 XY、偏航。本站平地 G1 的踝高目标为 34 mm。任务回调 `solve(seed)` 在物理场景坐标下按瓶子或盒子重解全身 IK，返回新片段。抓取偏移随桌朝向旋转，不能再叠加行走前馈。按双踝中点对齐指令系，以 15 帧五次插值接续关节并重算 FK，同步平移参考和关节见证。场景、目标和实测数据都不平移。
- 查看 `report.json` 中的 `calibration.initial_feet`、取物站的 `calibration.station_attempts`、`selected_station` 及放置站的 `calibration.delivery`。预演末尾会复制末帧补齐前瞻，放置站也使用尚未做腕部迭代的抓取前缀。完整后缀和手部修正会改变实测落点。最终使用全部真实命令从初态回放，按归档 `obs_meas_pelvis_pose_w` 核对实际到站误差。此流程只用于离线生成，不在 VLA 推理时读取真值来修正动作。

### 新任务的验收与视野检查

分别统计支撑脚规划目标、`fk_witness` 中的 IK 关节角、`cmd_ref_kp_pose_w` 的脚部 FK 姿态、MuJoCo `qpos` 的实测角。前两者与实际执行可能有差异。按旧训练集分位数对照旋转分量峰值，避免直接截断单个旋转分量。新数据确定后按新训练划分重新拟合。用固定布局对照初态、接缝连续性、双脚间距、触限、碰撞、抓取和放置。

足底相对地面的倾角、踝相对小腿的关节角和执行器跟踪结果分别测量。双脚横跨时，踝滚转需要抵消小腿倾斜。若收紧关节范围，IK 可能改为牺牲脚姿。T2 的第 50 维取右脚 FK 旋转矩阵 R[2,1]，对小角度偏离很敏感。先查出现尖峰的帧处在支撑还是摆动期，比较步宽、步数、预转角和骨盆横移，复核实际 200 Hz 关节状态。切勿根据某个任务的典型角度直接缩小所有任务的硬限位。

相机检查使用真实动作前状态和训练相机参数，分阶段指定目标。T2 进场看瓶子，绕桌和放置看盒子。统计局部裁切、完全出画、遮挡、最长不可见时间和实际策略查询时刻的可见比例。先检查步态、关节和任务成功，再比较不同路线的视野。评审视频里的橙色参考不进入相机检查。单列完整轮廓与抓取区域的出画比例。投影越界表示画面裁切，画内轮廓被手或其他物体覆盖表示遮挡。使用全场景和目标单独渲染的分割图复核两者，避免改动曲线后减少了裁切却增加了手部遮挡。

T2 新批次默认 `registered`。旧 `measured` 只对大转角的分层布局在取物站重解，旧 `direct` 用于复现 `t2_v1`。恢复批次时沿用已有进场模式与验收规则。对照不同方案须使用不同的输出目录。

## 复跑 T2 的配对试验

从仓库根目录运行。权重、示范和资产准备见 [T2 说明](huscale_t2.md)。新默认方案无论是否指定布局编号，抓取和放置均最多修正两轮。`--refine-rounds 0` 关闭后续手部迭代，保留所选模式的站位预演。两组使用同一主种子、布局编号和验收规则。下例沿用新批次默认规则，复跑历史对照时给两组采集命令都加上 `--approach-mode direct --delivery-gate strict`。失败保留原报告。每次用新的输出目录。

```bash
(
    set -eu
    export PYTHONPATH=src MUJOCO_GL=egl
    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    py=.venv/bin/python
    t2=partymimic.evokeypoint.t2
    mkdir -p results/huscale_t2
    job=$(mktemp -d results/huscale_t2/paired.XXXXXXXX)
    echo "$job"
    for arm in before after; do
        rounds=0
        if [[ "$arm" == after ]]; then rounds=2; fi
        for i in {0..11}; do
            d="$job/$arm/case_$i"
            if "$py" -m "$t2.collector" --seed 20261223 --layout-index "$i" \
                    --refine-rounds "$rounds" --out "$d"; then
                "$py" -m "$t2.grasp_check" "$d" > "$d/grasp_check.json"
                "$py" -m "$t2.grasp_check" "$d" --diagonal > "$d/diagonal.json"
            fi
        done
    done
    "$py" tools/data/compare_t2.py --before "$job/before" --after "$job/after" \
        --out "$job/comparison" --count 12
)
```

[配对工具](../tools/data/compare_t2.py)核对种子、布局、机器人起点、时钟和双方成功轨迹的初始状态。拒收计入通过率，质量指标只比较双方都合格的同一子集。缺文件或初态不一致会单列并返回错误。逐条检查可运行 `.venv/bin/python -m partymimic.evokeypoint.t2.collector --verify 轨迹目录`，使用相同的环境变量。

## 接入下一个任务前的回归项

- 更改未来帧或手指命令时，回滚结果应与从头执行逐帧一致。覆盖没有有效快照、提前掉落和已成功放置三种情况。
- 固定控制器、物理频率和布局，保留零轮对照。记录失败阶段和编号，分开报告任务通过、抓取质量和未参与选择的扰动。
- 保存实际执行和参考动作叠加视频。训练图像只保留物理画面。用已知标签解码通过后，再用独立的策略评估衡量 VLA 成功率。
