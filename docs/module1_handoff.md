# 模块一交接 · G1 抓取桌上奶盒并投入桶

本模块用 HUMANO Advanced A-3 的三条电操作示范生成可重复执行的仿真任务。机器人可以从桌外走到操作站位，用右侧 DEX-3 抓起奶盒，向移远的桶转身、行走并投放。判断一次执行是否成功，要看实际受力、物体运动和最终落桶。原示范的几何回放只用记录的关节和物体状态重建场景，用于核对坐标和提取事件。下文的任务成功数均来自冻结策略驱动的物理回放。[蓝图 §1.1](../EvoKeypoint_VLA_BlueprintA_v2_Handoff.md) · [原始场景与历次实验](humano_a3.md)

**当前范围**为一个任务、三条源示范和 58 个回归布局，其中 56 个完成物理投递。抓稳后才从实测状态决定原地放置、直接转身或先后撤。30 cm 桌面的低姿抓取在转运前增加了双脚支撑的持盒起身。

## 目前完成到哪里

| 蓝图环节 | 现有实现 | 适用范围 |
|---|---|---|
| S1 · 示范提纯 | 对原始 G1 做正运动学（FK），重建接触，从动静边界、手指命令和几何误差提纯关键帧。生成含布局锚点、平面站位、姿态先验和事件的静态 JSON。批量回放只需 JSON、模型和场景资产。 | 一个任务，三条源示范。抓取段分别保留 7、13、9 个姿态，投放段各 2 个。数量随段长、事件和重建误差变化。部分操作姿态仍有示范的脚与躯干先验。 |
| W1 · 到站和搬运 | 以平面路线、目标航向、当前踝位和路程生成交替落脚。远处扩大步幅，靠站减速。空手行走时双腕随身体携带，持盒步态从实测握持姿态接入。到达容差外可再规划，足距偏窄可补步并检验实际换重。 | HITCH 风格的解析行走，自行实现以适配 sparse5。已验证平地直通路线、移桶转向与近桌净空。W2 学习式步态、障碍绕行及不平地面尚待验证。 |
| Step 4–5 · 布局与操作 | 支持改变机器人起点、桌高、盒在桌面的前后/左右位置、桶位置。到站用实测骨盆的 XY 与航向配准，再从实测关节和双脚重解操作段 IK。抓取目标锚定奶盒，投放目标锚定桶。30 cm 低桌增加预蹲和前屈，腰侧屈受抑制，被动左腕随身体调整。 | 场景使用仿真真值。适用性取决于站位、操作臂可达性、盒仍受桌面支撑以及桶口空间。当前求解器为 MuJoCo Jacobian 加 OSQP。 |
| Step 6 · 执行、回滚与验收 | 原生 MuJoCo 中使用 mjlab G1 身体模型和 HUMANO 双侧 DEX-3，每手 7 个关节由一个开合标量驱动。冻结的 sparse5 在 50 Hz 输出 29 个身体动作，物理与手部 PD 在 200 Hz 运行。抓取失败可恢复物理、策略历史与补偿状态，默认允许基线之后再修正三轮。 | 当前为单机仿真。物体质量、摩擦、碰撞形状和接触求解配置与已验证的 A-3 模型绑定。 |
| 数据接口与后续蓝图 | 可选导出实际发送的参考窗口、53D 标签、手部与接触信号、参与度和与动作对齐的头部视频。FK 校验与独立确定性重放覆盖下发参考、策略动作、物理状态及接触。 | 蓝图 S2 铰接/踩踏等参数化原语、S3 人工标注入口、跨任务规模化数据集及模块二视觉策略仍在后续范围。 |

## 一次物理回放

从仓库根目录执行。采集器用 CPU ONNX Runtime 推理，无窗口录像可使用 EGL。下载器只取 A-3 的三个训练片段、同版本元数据以及必要的机器人和物体资产，约 93 MB。[下载脚本](../tools/data/fetch_humano_a3.py) · [技能提取](../src/partymimic/evokeypoint/skill.py)

```bash
uv sync --locked --extra humano-a3
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl

A3=data/humano_a3
TASK=G1WholebodyTableMilkToTrashCanTeleop
RUN=results/humano_a3
SKILLS="$A3/skills_planar"
mkdir -p "$RUN"
python tools/data/fetch_humano_a3.py --episodes 3
for episode in "$A3/train/advanced/$TASK/data/chunk-000/"*.parquet; do
  name=$(basename "$episode" .parquet)
  python -m partymimic.evokeypoint.skill --episode "$episode" --out "$SKILLS/$name.json"
done
```

现有训练工作区可直接复用 `results/humano_a3/sparse5.onnx` 和同名 YAML。新克隆需要取得这一对文件，或者取得下列训练检查点和少量兼容的训练动作再运行导出器。导出器读取检查点内的训练参数。若原动作库路径已变，可通过 `MOTION_DIR` 指向本地动作库。本次验证使用的 ONNX SHA-256 为 `1654116a4b7ef90d766e96f021bd348151e4074ebca0ae312be0e57e195e30ad`。[导出与一致性检查](../tools/export_deploy_onnx.py)

```bash
CKPT=logs/g1_sparse5_flat_bones_reset32_pd20_lag02_std1_200k_s0/ckpt_200000.pt
python tools/export_deploy_onnx.py "$CKPT" "$RUN/sparse5.onnx"
```

复现中心布局 `ep0_center`。使用 `000000` 自身起姿，起点在示范基础上再后退 0.60 m，盒子在示范位置，桌高 0.65 m，桶心位于世界坐标 (−1.98, 1.13) m。每次指定尚未存在的输出目录。

```bash
python -m partymimic.evokeypoint.collector \
  --skill "$SKILLS/episode_000000.json" --onnx "$RUN/sparse5.onnx" \
  --start-setback 0.60 --table-height 0.65 --milk-offset-xy 0 0 \
  --bin-xy -1.98 1.13 --foot-audit --video --out "$RUN/my_ep0_center"

python -m unittest discover -s tests -p 'test_a3*.py'
```

复现低桌靠边的 `low_edge_right` 布局时，用 `episode_000001.json`、`--table-height 0.30 --milk-offset-xy -0.008 -0.10` 和新输出目录，其余参数同上。偏移用桌面局部坐标，正 X 向桌深处，正 Y 向机器人看去的左侧。在 65 cm 桌面的九格验证中，深度偏移覆盖 −0.8 至 +5.5 cm，左右偏移覆盖 ±10 cm。这些范围受原始盒位置与桌边余量限制。要复现原桶低桌三例，分别选择三条源技能，只设置 `--table-height 0.30`，使用源起点、盒位和桶位。

重录低桌抓稳后先起身、再后撤的案例时，使用 `episode_000000.json` 自身起姿，传 `--start-setback 0 --table-height 0.30 --milk-offset-xy 0.06 0.03 --bin-xy -1.106 -1.599`，将 `--out` 改为新目录。

默认调试只写 `report.json`。上例另写 `replay.mp4` 和足部逐帧诊断。物理验收通过返回 0，拒收返回 2。需要数据集时再显式传 `--save-trajectory`。输出中的 `ref_window` 是每步实际下发的当前与未来十帧六部位世界位姿，`sparse5_goal` 是同一参考骨盆系内的 10 × 51 目标，`label53` 为第一步 51D 目标加双手开合。生成动作块时应读取同一步的 `sparse5_goal`，因为相邻控制步的参考坐标系会变化。[采集入口](../src/partymimic/evokeypoint/collector.py) · [批处理入口](../src/partymimic/evokeypoint/batch.py) · [完整字段说明](humano_a3.md#显式导出的采集格式与历史基线)

## 准入与诊断

1. **走到桌前。** 查看 `walk` 的计划、到站误差和实际站宽。靠站的平面位置与航向容差为 8 cm、12°。若实测踝距小于 20 cm，可重新补步，要求两脚实测承重、落脚完成和站宽合格后再进入操作。足步参考、实际踝轨迹及足底受力可用 `--foot-audit` 对齐。[行走](../src/partymimic/evokeypoint/walking.py) · [站位验收](../src/partymimic/evokeypoint/stance.py)
2. **抓稳和搬运。** 右腕目标随奶盒定位。求解器从实测姿态启动全身 IK，在执行时把腕部与漂移补偿施加到广义配置，再从该配置做 FK 生成参考。抓取验收要求实际右手加载、奶盒离桌抬升超过 4.5 cm 及抓取腕位残差不超过 12 mm。此后还要检验持物接触、转身、前进及到桶边的误差。参考可达和策略实际跟上的程度可分别从 `reference_certificate` 和 `checks` 读取。[交接](../src/partymimic/evokeypoint/handoff.py) · [IK](../src/partymimic/evokeypoint/ik.py) · [持物路线](../src/partymimic/evokeypoint/carry.py)
3. **低位抓稳后先起身。** 抓稳时若实测骨盆低于 0.69 m，双踝参考固定在当时位置，保持骨盆航向，右手闭合随身体起升，骨盆目标 0.770 m。躯干相对骨盆的目标偏航保留在 ±15° 内。起身后需要连续五个观测的实测骨盆均达到 0.69 m、双脚各承重至少 20 N、骨盆竖向速度不超过 0.10 m/s，同时满足躯干倾角、持续持物和桌面净空要求。通过后才从当前站姿决定下一段。默认 `planar/settled` 下，原桶低桌从这一站姿固定双踝参考、把右腕重新对准原桶后投放。移桶布局从站姿规划持物路线。原桶常高桌继续使用近桌技能。[起身动作与实测门限](../src/partymimic/evokeypoint/carry.py)
4. **是否先后撤。** 对有独立持盒转运的布局，在实测闭手姿态下，以骨盆为中心扫过准备转动的航向角，每个角度间隔最多 5°。转角超过 5° 时，检查机器人和盒子到桌面的最小净空。两者分别预留 6.5 cm、2.5 cm，任一不足就先规划约 18 cm 的后撤，再转身直行。几何扫掠假设握持形状随骨盆一起转，实际行走的变形和滑动需用物理子步的接触记录核对。[扫掠与退步](../src/partymimic/evokeypoint/carry.py)
5. **稳定释放。** 用实测腕盒关系与实际桶口计算停驻点。连续 0.40 s 满足握持、盒底高度、投影净空和速度条件后才逐步开手。抓取时的 12 mm 腕距门限不用于决定投放。开手之后独立检查脱手和落桶，末十帧须脱离双手。盒子在桶内下沉时允许短暂失去桶接触，末态仍须满足相应的几何和承托条件。[释放和落桶验收](../src/partymimic/evokeypoint/release.py)
6. **判读结果。** 先查 `accepted`、`checks[-1]`、`reference_certificate`、`deterministic`。多轮尝试共用仿真快照，报告中的 `checks` 依次保存尝试。录像是最终留存分支的物理时钟。分析碰撞时优先看 200 Hz 子步，50 Hz 控制帧可能错过峰值。[足部审计](../src/partymimic/evokeypoint/foot_audit.py) · [运动指标](../src/partymimic/evokeypoint/motion_audit.py)

## 已有视频与验证范围

`docs/static/videos` 中的样片可随 Git 克隆打开。下表标为本机归档的案例和逐帧诊断位于 `results/`，该目录由运行生成。

| 案例 | 可以检查什么 |
|---|---|
| [中心布局提盒与转运交接对照](static/videos/a3_carry_dispatch.mp4) | 对照后撤判定时刻、转身前的身体俯仰、左右换重和落脚。随仓库提供。 |
| [抓稳后直接后撤、转弯再投放](static/videos/a3_loaded_retreat.mp4) | 新版 `000002` 中心布局。与上一条 `000000` 的直接转身对比，两条路线按实测净空选择。随仓库提供。 |
| [30 cm 低桌的持盒起身](static/videos/a3_low_rise.mp4) | 对照抓稳时与转运前的膝、骨盆、躯干姿态，留意起身期间的双脚。随仓库提供。 |
| [30 cm 低桌起身、后撤并右转入桶](static/videos/a3_low_rise_retreat.mp4) | 移桶后左髋缺少直接转身的净空。包含完整退步和真实落桶。随仓库提供。 |
| [30 cm 桌靠边布局的开手慢放](static/videos/a3_low_table_release.mp4) | 历史 `retreat_stance_place` 版本，双视角显示开手后手指与奶盒延迟分离，再撤腕落桶。随仓库提供。 |
| [中心布局新版全程](../results/humano_a3/lift_dispatch/videos/ep0_full.mp4) | 本机录像，包含走近桌子直到脱手落桶。新克隆可用上方中心布局命令重录。 |
| [历史步序与换重](../results/humano_a3/retreat_stance_place/videos/step_selection.mp4) · [历史桶唇失手](../results/humano_a3/retreat_stance_place/videos/old_spin2_landing.mp4) | 本机归档。第一个视频比较相同提盒状态下的退步数，第二个呈现正常开手后沿桶唇向外滚出的拒收例。 |

**冻结版本的回归结果。** 相同的 58 个输入从初态重跑，56 个通过完整投递，58 个均通过下发参考 FK 校验和确定性重放。40 个移桶布局与 7 个低桌起身后原地放置布局记录了 200 Hz 运输接触。47 个布局中，机器人–桌及盒–桌的阶段峰值均为 0 N。全套中 13 例经过起身门并完成投递，6 例执行实际后撤。另有 78 项仓库单元测试通过。框架验证关闭训练轨迹保存。这些布局反复用于开发，不能据此估计陌生场景的成功率。[版本内逐例参数与结果](../manifests/humano_a3_module1_validation.csv) · [本机逐例报告汇总](../results/humano_a3/lift_dispatch/outcomes.json) · [上一轮回归](../results/humano_a3/retreat_stance_place/outcomes.json)

| 验证集 | 上一轮 | 本版 |
|---|---:|---:|
| 常高桌九格，源 `000001` | 9/9 | 9/9 |
| 常高桌独立采样布局，源 `000001` | 12/12 | 12/12 |
| 常高桌另两条源技能 | 6/6 | 5/6 |
| 30 cm 桌、移桶，三个布局 | 3/3 | 3/3 |
| 另外 28 个历史布局 | 27/28 | 27/28 |
| 合计 | 57/58 | 56/58 |

两个拒收例都完成了持物移动和开手。`old_spin2` 的奶盒最终质心仍高出桶沿 3.35 cm，缺少桶内承托。`ep2_deep_left` 是本版的退化，f1158 开手，f1167 脱手，f1183 首次接触桶后反弹，最后落在距桶心约 40.8 cm 处。后者说明开手前满足桶口和稳定门限，仍有可能在碰撞中弹出。[桶沿例](../results/humano_a3/lift_dispatch/final/old_spin2/report.json) · [反弹例](../results/humano_a3/lift_dispatch/final/ep2_deep_left/report.json)

**中心旧录像的 7–10 s。** 第 319 帧（6.38 s）发闭手指令，第 327 帧首次右手带载且盒子离开支撑，第 388 帧（7.76 s）首次满足抬高 4.5 cm 与连续五帧持物要求。旧版把净空检查排在源转运段末，第 365–491 帧还在播放源 `000000` 第 307–433 帧之间的 13 个姿态锚点。第 388→491 帧，实测骨盆航向 25.9°→64.1°、前倾 4.3°→19.2°，躯干前倾 8.0°→25.4°。第 491 帧（9.82 s）手指旋转扫掠与桌面的最小距离 1.78 cm，小于预留的 6.5 cm。盒子净空 3.66 cm，大于其 2.5 cm 预留。此时才开始后撤，第 622 帧（12.44 s）才进入解析转身。这解释了观众在后撤前看到的左转和弯腰。[旧版完整录像](../results/humano_a3/retreat_stance_place/videos/ep0_full.mp4) · [旧版分支报告](../results/humano_a3/retreat_stance_place/final/ep0_center/report.json)

**本版的提盒交接。** 有独立持物路线时，逐个控制步检查实际抓稳证据。常高桌中心两例展示了相同站点如何选出不同的下一步。下表中的帧数为最终留存分支的 50 Hz 控制帧。两例均成功落桶，持盒移动期间机器人–桌及盒–桌的 200 Hz 接触峰值均为 0 N。[000000 报告](../results/humano_a3/lift_dispatch/final/ep0_center/report.json) · [000002 报告](../results/humano_a3/lift_dispatch/final/ep2_center/report.json)

| 源技能 | 首次满足抓稳并判断净空 | 转身扫掠最小净空（机器人 / 盒） | 实际执行 |
|---|---|---|---|
| `000000` | f373，7.46 s | 7.72 / 3.29 cm | f373 进入转身计划，f668 开始直行，f1083 开手。 |
| `000002` | f452，9.04 s | 6.15 / 3.73 cm | f452 进入后撤，实测沿退行方向移动 14.75 cm。f583 进入转身，f830 开始直行，f1196 开手。 |

**30 cm 低桌起身后的实测姿态。** 中心移桶例在 f559 抓稳，f613（1.08 s 后）满足起身条件。骨盆从 60.03 升到 74.15 cm，左/右膝屈曲从 88.84°/95.02° 降到 46.96°/47.60°，躯干侧倾/前倾从 18.52°/26.73° 降到 10.26°/11.14°。这段时间两踝相对起点的最大水平位移为 4.91/0.35 mm，最后五帧左右脚的最小承重分别为 100.7/226.3 N。起身后的扫掠净空充足，允许直接转向。实测骨盆高度和膝角说明它保留了一定屈膝承重。采用相同起身逻辑，原桶、各用自身起姿的三条源技能也都完成投放。[中心低桌报告](../results/humano_a3/lift_dispatch/final/low_center/report.json) · [起身对照录像](static/videos/a3_low_rise.mp4)

**起身后仍需要后撤的低桌例。** 奶盒向桌内移 6 cm、向左移 3 cm，桶移到另一侧。机器人在 f622 开始持盒起身，f692 实测骨盆达到 71.95 cm 并站稳，最后五帧左右足最小承重约 116/211 N。此时奶盒净空 22.11 cm，左髋净空只有 5.68 cm，触发后撤。实际沿规划退向后退 16.27 cm，f823 开始右转，实测转角 −117.69°。f1118 进入直行，f1338 到桶边，f1454 开手，f1554 通过落桶验收。持物移动期间机器人与奶盒的 200 Hz 触桌峰值均为 0 N。为检查此路径，冻结版本在开发用定向搜索的 10 次执行中有 7 次完成投递，其中 2 个接受分支实际触发并完成后撤。第二例左髋扫掠净空 4.84 cm，实退 16.21 cm，f822 开始转身，f1394 开手。该组单列，不计入 58 组验证。[专项布局](../results/humano_a3/lift_dispatch/low_retreat_probes.json) · [本例报告](../results/humano_a3/lift_dispatch/extra/low_rise_retreat/report.json)

**低桌原桶的修改前对照。** 上表两例都显式改变了桶位置。过去的原桶路径沿本地操作参考把盒送到桶口。在该基线的三条 30 cm 原桶回放中，从首次物理抓稳到投放段入口，`000000` 的实测骨盆高度从 0.587 升至 0.772 m，航向从 20.0° 变到 60.8°。它在高度 0.640 m 时已转 10°，后段右脚前进约 18 cm。`000001` 从 0.619 升至 0.773 m，只转 3.4°。`000002` 从 0.597 升至 0.755 m，转约 15°，首次转 5° 时高度已为 0.701 m。后两例两踝离抓稳时平面位置最多分别 4.4、2.4 mm。这三条旧轨迹都成功投放，其中 `000000` 边起身边转向。新版在起身通过后从当时站姿重解原桶投递，双脚在这一段保持落点。[原桶 000000](../results/humano_a3/retreat_stance_place/final/old_low0/report.json) · [原桶 000001](../results/humano_a3/retreat_stance_place/final/old_low1/report.json) · [原桶 000002](../results/humano_a3/retreat_stance_place/final/old_low2/report.json) · [新版 000000 原桶全程](../results/humano_a3/lift_dispatch/native_low0_video/replay.mp4)

**为什么转身会左右晃。** 早接管后，`000000` 需要在原地转约 108.59°。旧步态在每只脚上驻留较久，参考骨盆相对双踝中点就有较大侧移，执行时测到的摆幅又大于已下发的参考。固定同一早接管配置，单独改变持盒转身步态，调整摆脚时长和承重时的支撑点。下发参考的横摆峰峰值从 14.79 降到 9.39 cm，实测从 16.35 降到 8.79 cm，骨盆侧倾峰峰值从 3.01° 降到 2.18°。连续承重超过 80 N 的踝中心水平速度 P90 从 15.08 降到 13.56 mm/s。最后一项含足绕接触点转动，应与足底实际滑速分别解读。[固定交接条件下的步态对照](../results/humano_a3/lift_dispatch/turn_ablation.json)

## 仍需解决的问题

- **优先验证动作交接与步态。** 对同一布局按物理事件对齐时间轴，分别报告提盒、后撤、转身、直行的实测足宽、左右法向力、承重时足底滑速、骨盆侧倾及 200 Hz 触桌峰值。同一条路线能完成投递，仍可能在换重时出现可见晃动。对偏深、偏侧和低桌布局保留全试验分母及拒收录像。
- **把抓取与身体先验解耦。** A-3 的右腕相对盒位姿可复用，非交互关节、身体倾角和近桌转运还有源示范的影响。增加其他接近方向、起始站姿和目标高度，按实测支撑足、关节负荷与腕部可达性比较，尤其关注低桌屈髋屈膝时的髋膝力矩与腰侧弯。当前 FK 证书与仿真力矩记录不能给出实机连续承载裕度。
- **投递末端。** 对现有两条落桶拒收，记录开手后盒体倾角、触桶时速度和反弹方向，检验停驻点、释放高度及腕部退出的影响。比较时保持末态承托判据，区分卡在桶沿与先入桶再弹出。
- **扩大独立评估。** 在冻结参数后另采样布局，公布每条技能的通过率和失败阶段。随后逐轴改变盒质量、摩擦、质心、桶口尺寸及场景遮挡。跨物体、跨任务、实机传感器估计与有障碍路线仍需独立验证。模块二数据采集开始前，还需划分任务/布局训练集与留出集，按帧核对视觉与动作，再启用批量轨迹保存。
