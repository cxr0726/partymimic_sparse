# EvoKeypoint 新任务如何复用 L9 的物理回放优化

目标是在离线采集时用实测抓取误差修正参考动作。交给训练的每条轨迹仍是一整段固定命令，能从保存的初态独立执行。T2 延用 HuScale 成功示范的关键帧和自有步态，控制 50 Hz，物理 200 Hz。下列时间窗口均按控制帧计。

## 先划分职责

| 环节 | 可复用的实现 | 新任务要给出的信息 |
| --- | --- | --- |
| 几何与实测残差 | [L9 的抓腔几何](../src/partymimic/evokeypoint/l9/placement.py)、[腕部残差与限幅](../src/partymimic/evokeypoint/l9/collector.py) | 用哪只手、物体参考点、抓取方向、关手前的测量区间 |
| 多轮回放与修正 | [共享的腕部偏移曲线](../src/partymimic/evokeypoint/refinement.py) 和 [L9 手臂 IK 投影](../src/partymimic/evokeypoint/l9/distill.py) | 事件帧、允许改动的范围、下一事件、物体脱手和放置失败如何区分 |
| 快照回滚 | [FrozenTrials](../src/partymimic/evokeypoint/refinement.py) 调用 [L9 FrozenPrefixes](../src/partymimic/evokeypoint/l9/search.py) 和 [sliding_windows](../src/partymimic/evokeypoint/l9/replay.py) | 每个物理子步读力的函数、控制步结束后的观测函数、分支帧 |
| 扰动选优 | [L9 best_probe_index](../src/partymimic/evokeypoint/l9/apple_approach.py) 和 [T2 扰动示例](../src/partymimic/evokeypoint/t2/grasp_check.py) | 候选排序、扰动所在坐标系、幅度、通过条件、另留哪些方向只做测试 |

[T2 搜索器](../src/partymimic/evokeypoint/t2/refine.py)负责瓶子和盒子的特定规则。[采集器](../src/partymimic/evokeypoint/t2/collector.py)管理试走、搜索、从头验收与落盘。L9 的苹果动作时序、篮筐判据、策略抓空后的重抓数据生成仍留在 L9。

## 1. 定义抓取事件与手内目标

T2 先按到桌和搬运预演修正站位，再用右手闭合量首次大于零、首次下降定位关手和松手。若有多次交接或左右手交替，要为每个事件明确手、目标物体和下一事件。

在半闭合 Dex3 上，取拇指、食指、中指相应碰撞体计算抓腔中心和指间轴。T2 从侧面握瓶，保留瓶身需要的轴向抓取高度，让另外两个方向由模型几何决定。本次右腕坐标系下的目标点约为 (132.3, 60.6, 36.0) mm。换物体或手模型时，重新检查轴向和掌心位置。

取关手前最后 7 帧，逐帧用实测腕部姿态把抓腔中心变到世界系。用物体目标点减去这个中心，各分量取中位数。用实测与指令骨盆的航向差旋转误差向量，避免把行走造成的两个世界原点之差叠加到手上。

## 2. 多轮执行，用物理结果决定下一次尝试

- 抓取阶段先试第 0 轮，再最多修正两轮。T2 每轮用残差的 0.8 倍，单步最多 25 mm，累计最多 45 mm，残差小于 1 mm 时提前停止。每轮从同一基础命令投影累计修正，避免反复修改关节产生漂移。
- 共用的五次平滑曲线在事件前 38 帧开始，前 8 帧到位，保持到后 16 帧，到后 45 帧退出。下一事件可缩短窗口。用手臂 IK 重新生成腕位和 FK 见证，腿、腰和未修改帧保持原值。
- 放置先试原动作。若脱手前已掉瓶，从提起后逐渐加强闭合，最多增加原值的 4%，上限为 1。若放偏，依据盒内坐标的实测偏差修正松手腕位。放置增益 0.65，单步最多 35 mm，累计最多 65 mm。
- 放稳且通过完整复核就停止。只有落稳一项失败时可增加静置，分层布局最多两次、每次 50 帧。需要额外等待时也可尝试更早落稳的放置方案。先试等待短的候选，时间相同时优先改动少的。稳定后瓶身贴盒壁允许通过，壁距不参与打分。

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

[T2 物理判据](../src/partymimic/evokeypoint/t2/metrics.py)检查站立、双脚、机器人与桌盒碰撞、右手提起至少 5 cm、搬运到盒口前的接触和掉落。末 10 帧要求瓶子脱手触底，中心峰速不超过 3 cm/s。沿用 HuScale 敞口盒的水平整瓶包络和最低点判据，容差 1 cm，允许横放和贴壁。

通过后再做逐帧 FK、确定性重放和 [50/15、50/20 两种已知标签分块回放](../src/partymimic/evokeypoint/t2/replay.py)。若候选失败，继续尝试其他放置方案，最后可用原始规划从头复核。只有全通过才写入 `reference_1d.npz`。查看 `report.json` 的 `refinement.pickup`、`delivery`、`certificates` 和 `selected` 可追踪残差、恢复帧、扰动、复核和最终选择。

## 复跑 T2 的配对试验

从仓库根目录运行。权重、示范和资产准备见 [T2 说明](huscale_t2.md)。指定分层编号默认两轮，省略编号默认零轮。`--refine-rounds 0` 保留原版的站位预演。两组使用同一主种子和布局编号，失败保留原报告。每次用新的输出目录。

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
