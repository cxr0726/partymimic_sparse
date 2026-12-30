# 四物体 Pick-and-Hold 批采与复核

2026-12-30 · [架构与教师判据](s2_s1_s0_unified_blueprint_v3.md#teacher) · [跨任务复用指南](evokeypoint_task_refinement.md) · [Three.js 渲染](../tools/pick_hold_render/README.md)

## 批次定义

本批已完成并验收 **480 条物理源**。首次布局通过 470/480，另 10 条在同分组补采成功。479 条由 GPU 搜索后经 CPU 验收，1 条来自同布局 CPU 重搜。交付位置为 `data_vla/pick_and_hold_480`，原始采集归档在 `results/pick_and_hold_480_source`。苹果、瓶子、易拉罐和牛奶盒各 120 条。每种物体 60 条原地抓取、60 条程序补步后抓取。每局桌面上只有一个物体，右手抓起后保持，不包含放下动作。三种外观共 1,440 个视觉样本，共享同一组物理状态和命令。

- 初始布局种子 `2026123001` 与开发集 `20261230` 分开。近组骨盆距桌沿 21–25 cm，远组 25–60 cm，按 5 cm 分档。目标相对初始骨盆向右 5–25 cm，每组按右偏三等分各 20 条。保留实际到站偏差。
- 远组用程序预演，依据落点做至多两次站位更新，再按实测关节、两脚与物体位姿重解 IK。变时长仅调整首段接近，倍率 0.90–1.15。沿用 47 例回归的 `close_window=0`。不增加独立的合指时刻搜索。
- `--balanced` 比较所有合格初始候选的扰动通过数和推移、滑移、掌距余量。`--repair-side` 允许瓶子提前碰撞时绕行，瓶子和牛奶盒扰动失败时按失败方向修正抓姿。苹果保留 L9 对心与斜向进掌，罐保留侧抓候选。`--require-all` 要求 2 cm 水平四向全过。苹果移动实物，其他三类扰动腕部参考。
- 从历史开发集取四物体各一近一远做启动预检。8/8 通过 GPU 搜索和 CPU 整轨、FK、四向、50/15 与 50/20 复核。41 个标称候选实际复用了合计 7,671 拍相同前缀。该组只用于验收采集器，未计入正式批次。

## 启动、查看和续作

使用 PartyMimic 环境及其相邻的 OpenLambda 环境。需备妥[本机资产与权重](s2_s1_s0_unified_blueprint_v3.md#reproduce)、与 ONNX 匹配的 `ckpt_200000.pt`、NVIDIA 显示环境、Chrome、Node、FFmpeg 与渲染依赖。以下命令从 PartyMimic 仓库根目录执行。

```bash
root="$PWD/results/pick_and_hold_480_source"
cat "$root/status.json"
tail -n 10 "$root"/collection/{physics,render}.log
```

本机首次以临时用户服务 `partymimic-pick480.service` 启动，可以用 `systemctl --user status partymimic-pick480` 核对。服务退出后查看 `status.json` 和日志。以下为原始批采与续作示例。本批已完成，不必重跑。新批次需使用单独的空目录。保持用户会话、工作目录和依赖可用。运行中不要重复启动或切换工作目录的代码版本。

```bash
.venv/bin/python -u tools/data/collect_pick_hold.py \
  --root "$PWD/results/pick_and_hold_480_source" \
  --seed 2026123001 --workers 6 --render-workers 2
```

[总入口](../tools/data/collect_pick_hold.py)同时启动[物理批采](../src/partymimic/evokeypoint/pick_hold/batch.py)与[增量渲染](../tools/pick_hold_render/batch.py)。`accepted` 是已独立通过的物理源数量，`verified_triples` 是三个视频都通过校验的物理源数量。两项都达到 480 后还要导出和读回。仅在 `stage` 为 `complete` 且 `collection/verify.log` 末尾为成功结果时，才把整个目录视作可用数据包。

## 失败处理与入库

1. [共享 GPU 服务](../src/partymimic/evokeypoint/sparse5_gpu.py)启动时比较 PT 和 ONNX 输出，合并各进程的 S0 推理。CPU 执行 MuJoCo、IK 和物理检查。每个新布局独立创建场景。候选间仅在指令预览窗口和手指动作逐值相同时[回滚快照](../src/partymimic/evokeypoint/refinement.py)，还原物理状态和控制器历史。本批苹果扰动从各自的初态重跑。下文列出了新加入的独立缓存选项。
2. [CPU 验收](../src/partymimic/evokeypoint/pick_hold/replay.py)冻结 GPU 选中命令，从原始初态执行并重测四向容错。CPU 轨迹另做确定性复演，要求逐拍 qpos 最大差为 0，同时通过 FK 和两种已知标签分块。存档以 CPU 实测为准。GPU 和 CPU 的状态不混拼。
3. GPU 搜索失败或 CPU 复验不通过，先在同一初态用 CPU 从头搜索。仍失败才更换同一槽位的布局。第 k 次补采取主种子加 k 的新网格同一索引，保持物体、近远组、距离档和右偏档。每槽最多 16 个布局，耗尽时明确报错。程序或文件错误不会计作物理失败。
4. `collection/rejects/` 只保存拒收诊断 JSON，不导出失败视频。按布局统计首试时，GPU 拒收后 CPU 同布局通过只算一个布局。完整批次的 `collection/episodes.csv` 及 `summary.json` 汇总实际入库、搜索后端与补采次数。各槽的 `draw` 为零表示首个布局。
5. RGB24 中间帧使用 `/dev/shm` 临时目录，每条编码后回收。按源状态与视频摘要核对，不另存 PNG、无损视频或对比合辑。三外观 H.264 采用 640×360、50 Hz、CRF 18、GOP 15、yuv420p。全量检查帧数与时间戳，并用 OpenLambda 随机寻址对照顺序解码。

**实际拒收案例。** 正式批次 `apple_far_12` 的首个布局在标称动作下持稳 148 拍。苹果沿桌面 X 轴移动 −2 cm 后，合指前推移在 GPU 搜索和同布局 CPU 重搜中分别为 23.406 mm 和 23.404 mm，超过 20 mm 上限。两次均只通过 3/4 方向。同一物理布局只记一次失败。该槽随后在桌沿距离 50–55 cm、右偏第一档中补采。新布局的骨盆距桌沿 51.94 cm、右偏 7.94 cm，最坏推移 15.06 mm，四向全过，已入库。

## 本机原始归档与训练范围

下表以 `results/pick_and_hold_480_source/` 为根目录。

| 目录 | 内容 |
|---|---|
| `episodes/<ID>/` | `pick_hold.npz` 保留全程命令、状态、手指动作、关节解、接触与事件。`report.json` 保存布局、候选、修正、扰动和复验证书 |
| `videos/<ID>/` | `manifest.json`、基准外观和两组随机外观的 `<seed>/ego.mp4` |
| `collection/` | 参数、模型摘要、拒收诊断、日志和整批汇总 |
| `sparse5/` | [导出器](../tools/data/export_pick_hold.py)生成 Parquet、视频相对软链接、时间掩码、划分、统计与 `bundle/manifest.json` |

保留完整物理时间轴。训练只监督区间 `[walk_ticks + 20, ready + 50)`，预测起点至少剩 5 拍。接近阶段开始于 `walk_ticks + 48`，因此在伸手前仍保留 28 拍。这里以事件切点作为初版交接假设，尚未用在线交接器验证。按物理源分组，每物体近远各留 3 条作验证，分别覆盖初始右偏的三个区间，远组再尽量覆盖三个距离区间。合计 456 条训练、24 条验证。归一化只用训练源，每种外观的相同动作只统计一次。服务器仅需下文发布的两个独立子目录。复核见 [OpenLambda 读回脚本](../tools/data/verify_pick_hold.py)。

**为何保留起势但屏蔽前 20 拍的监督。** [原地](../src/partymimic/evokeypoint/pick_hold/plan.py)和[补步后](../src/partymimic/evokeypoint/pick_hold/approach.py)分别用 15、20 拍做 IK 接缝混合。取本批八个分组的 `_00` 号物理源，临时作为训练示例。24 段视频共 9,231 帧。若从 `walk_ticks` 开始监督，左踝参考起始倾角约 0.57°，后续几乎水平，极窄的分位区间将动作第 41 维的绝对峰值放大到 832.01，左手本体第 25 维到 25.77。按新的起点重新拟合 q01/q99 后，同批全部动作与本体通道的最大绝对值分别为 1.72、1.70。两次均保留全程视频、物理状态和指令。新切点下按物理源去重后有 1,949 个合法起点和 89,170 行有效动作，已用 OpenLambda 读回。该小样本仅用于初期排查，整批三库统计见下文。

```bash
../openlambda/.venv/bin/python tools/data/verify_pick_hold.py \
  --root "$PWD/data_vla/pick_and_hold_480"
```

## 近距复位与动作交接

正式 480 条采用原来的 `READY`，按最低踝对齐 35 mm，保留起势过渡。它来自 T2 的取整关节角，右脚初始俯仰约 −0.574°。旧 L9+T2 的第 49 维动作（从 0 开始计数，右踝旋转矩阵的 `R[2,0]`）分位范围为 −0.001933 到 0.000842。复位时该值 0.010018，换算成归一化值约 7.61。它描述脚部参考朝向，关节速度、双足载荷与实测姿态需要从 `loads` 和 `measured` 另行检查。

[采集入口](../tools/data/collect_pick_hold.py)和[物理采集器](../src/partymimic/evokeypoint/pick_hold/batch.py)新增可选参数 `--level-near-reset`，仅用于新批次。该模式在[复位](../src/partymimic/evokeypoint/pick_hold/plan.py)时以原先的站姿为种子，令双脚保持各自的平面位置与偏航，以 35 mm 踝高做双支撑全身 IK，再把骨盆平面位置和偏航配准到采样值。复位实际关节并重算整段教师、扰动和独立验收。远距补步沿用原来的物理复位。模式写入 `collection/settings.json`，禁止用不同配置续写同一目录。

程序负责走停衔接和首段稳定，局部策略在双脚承重且动作预览衔接一致后接管。训练切点使用事件偏移 20 拍。这个数值掩码只决定哪些时间窗进入监督，不能替代部署时的驻稳和交接判据。

## 复核首试和训练尺度

[进度脚本](../tools/data/monitor_pick_hold.py)按物理布局、重采次数与后端归并日志。首布局失败率用同布局 CPU 回退完成后的结果统计。等待回退的布局暂不计入该列分母。另列 GPU 搜索后通过 CPU 验收的直接入库率。去掉 `--interval 15` 可只输出一次。

```bash
out=results/pick_and_hold_480_review
python3 tools/data/monitor_pick_hold.py --root results/pick_and_hold_480_source --out "$out" --interval 15
```

[归一化审计](../tools/data/audit_pick_hold_normalization.py)需要本机保留 L9、T2、Pick 原始数据和对应的切分及统计文件。完成导出后可分别运行以下两种起点。输出写入独立目录，已有同名文件时拒绝覆盖。脚本不会替换训练包中的统计文件。每次使用数 GB 的临时列文件，退出时自动回收。

```bash
out=results/pick_and_hold_480_review
PYTHONPATH=src .venv/bin/python -m tools.data.audit_pick_hold_normalization --pick-source results/pick_and_hold_480_source --output "$out/normalization_audit.json"
PYTHONPATH=src .venv/bin/python -m tools.data.audit_pick_hold_normalization --pick-source results/pick_and_hold_480_source --include-entry --output "$out/normalization_entry.json"
```

各策略都使用同一批训练和留出物理源。联合 q01/q99 从原始合法行重新计算。旧 L9 完整 99 条、P1-A 98 条、T2 118 条，加本批 456 条。以行数加权，三种外观的命令和状态只算一次。`--include-entry` 在同一条轨迹上额外纳入 `[walk_ticks, walk_ticks + 20)` 的起点，同步改变拟合和验证。按各组的最大绝对值、发生通道、控制拍及超界行数比较，并检查同一归一化误差还原后的物理量。采用新统计时训练与部署必须共用同一变换。


## 苹果扰动前缀复用

正式 480 条用旧版苹果搜索。每次对名义轨迹施加苹果偏移都从复位试跑到保持结束。对照 L9，区别在于苹果从哪个时刻发生位移。L9 完整任务在抓取前的分叉点平移苹果作为排序测试。本批要求平移后的苹果从初态参与物理演化。初态变更会影响物体落稳和接触历史，不能直接搬用原苹果的站稳快照。

新批次可用 `--reuse-apple-prefix` 开启[分支复用](../src/partymimic/evokeypoint/pick_hold/replay.py)。每个布局有一个标称缓存及四个独立的偏移缓存。每种初态的第一个候选仍从复位运行。后续候选可以在 `reach − controller.future` 续跑，前提是场景、控制器和初始状态一致，每个已消费窗口的 11 帧命令和手指指令逐字节一致。恢复快照时包含 MuJoCo 积分状态、控制器历史、上一拍动作及此前载荷。偏移方向改变、前瞻不一致或检查点不可用就重新回放。四向测试、评分规则与保持段均保留。开启此选项时，入选动作及四方向 CPU 验收使用独立缓存，从头执行，CPU 搜索路径也一样。`reused_ticks` 统计标称候选，`reused_probe_ticks` 统计偏移试验。

本机另以 CPU ONNX 对一近一远各做了一对全流程对照。每个候选的命令、手指、初始状态、逐拍 qpos、子步载荷、末态与控制器历史的摘要一致。独立验收也通过。仅统计抓取搜索执行拍数，不含站位预演和独立验收。此小样本不能代表 GPU 批处理的墙钟收益。

| 布局 | 续跑起点 | 原执行拍数 | 优化后执行拍数 | 省下标称拍 | 省下扰动拍 |
|---|---:|---:|---:|---:|---:|
| `apple_far_00` | 138 | 8,303 | 6,371 | 828 | 1,104 |
| `apple_near_00` | 38 | 5,328 | 4,910 | 266 | 152 |

## 抓法候选与四向试验

[生成候选](../src/partymimic/evokeypoint/pick_hold/candidates.py)时可以主动改变参考腕姿。苹果沿用 L9 的抓取关键帧、横向对心、进掌深度修正及斜向进掌，并在对心解附近试探进退。侧抓物体沿用 T2 的接触误差修正和不同包覆深度。每次改抓法都重新求解 IK、做标称回放。随后冻结某一候选，逐个方向测它对误差的容忍度。每次仅改一项。四个方向分别试验，避免误差互相抵消。扰动数据仅参与评分。

| 搜索范围 | 四向试验的改变量 | 保持不变的量 | 评判范围 |
|---|---|---|---|
| [完整 L9 的苹果](../src/partymimic/evokeypoint/l9/collector.py) | 抓前快照的苹果沿桌面 X 或 Y 平移 ±2 cm，线速度和角速度置零 | 候选动作、S0 历史和抓前机器人状态 | 从分叉点到松手。按标称质量排序，遇到不可超越的满分可以停止 |
| 本批苹果 120 条 | 第 0 拍就给苹果加相同四个位置偏移，允许自行落稳 | 全程机器人指令，含补步和手指 | 从各自初态到保持结束。已测过的相同前缀可以在同一方向内复用 |
| 本批瓶子、罐、牛奶盒各 120 条 | 按标称实测骨盆朝向，右腕参考沿前后左右各偏 2 cm。从合指前 25 拍开始，20 拍内五次平滑引入，随后保持 | 物体初态、其他关键点参考及手指指令 | 可复用腕部扰动进入 S0 前瞻之前的相同前缀，运行至保持结束 |

核对本批 480 份入库报告，120 份只有 `apple_xy`，360 份只有 `wrist_xy`。单次工具的 `--audit-stability` 可对最终动作额外做 1、2 cm 腕部六轴向和四个平面对角试验。本批没有运行该选项。未向同一动作叠加物体误差与腕部误差。偏移腕部可能改变全身控制与接触时机，所以这两种测试不可直接当作同一分布。

完整 L9 的 100 份最终记录中，94 份只试一组四向，6 份试两组，每方向 178 拍，合计 75,472 拍。本批前 100 条苹果在 `--balanced` 下测试 297 组、1,188 次，共 491,432 拍。该数只含候选搜索的扰动回放。调整落点、评分和独立复验证书各自另计。

**快照对照。** 取 6 个留出苹果布局的最终命令，比较从复位偏移和在 `reach − 10` 的标称快照偏移。两者都运行到保持结束，统一使用本批 `retained` 条件，只改变施加偏移的时刻。各 24/24 通过。抓前机器人位置、速度与控制历史逐值相同，苹果位置最多相差 0.188 mm，姿态差 0.239°，线速度差 16.753 mm/s。末帧位置差最大 1.236 mm，滑移 P90 配对差最大 1.229 mm。抓前移位可以作为快速预筛的备选方法。由于样本经过筛选，临界候选的误判率仍未知。本批的最终判据保持从初态验证。

## 三库统计与交接选择

正式训练包使用 **到站后 20 拍起、三库全部通道联合标定**。合并训练切分的 411,849 行本体和 19,734,615 行有效动作，再按通道计算 q01、q99。三外观仅增加图像多样性。训练只抽取本批示范。未将 L9 和 T2 的动作作为本轮监督样本。

| 监督入口及统计 | 训练动作绝对峰值 | 验证动作绝对峰值 | 验证本体绝对峰值 | 验证动作超过 3 的物理源 |
|---|---:|---:|---:|---:|
| 到站首拍，旧 L9+T2 | 7.61 | 7.61 | 2.72 | 12/24 |
| 到站首拍，三库联合 | 9.46 | 9.46 | 1.49 | 12/24 |
| +20，本批单独统计 | 6.20 | 1.89 | 1.89 | 0/24 |
| +20，三库联合 | 1.27 | 1.13 | 1.48 | 0/24 |

**右踝的峰值来源。** `level_feet` 给 IK 设定 34 mm 的水平踝目标。[过渡函数](../src/partymimic/evokeypoint/station.py)从原先的关节状态开始混合，首拍新解的权重为 0。正式采集采用旧复位，保留了初始倾角。逐条读取实际入库的指令，使用包含起势的三库统计检查到站后头 20 拍，第 49 维在全部 240 条近距的第 0–9 拍超过 3，全部 240 条远距的到站段都未超过 3。远距在第 0 拍复位后还要补步，到站首拍已离开复位过渡。

这里的原始关节角同时用于近距机器人复位和 IK 过渡的第一帧。46 维输入包含实测关节角和投影重力，53 维动作则由参考关节解做正向运动学，编码为身体关键点位姿和手指闭合量。右踝参考旋转包含骨盆和整条腿的影响，不能和单个踝关节角直接比较。首拍方案的验证状态最大值 1.4884 来自 `bottle_near_16` 第 74 拍的右肩俯仰，和首拍右踝旋转峰值出现的时间、通道都不同。

该旋转矩阵分量在首拍为 0.010018，三库联合 q01、q99 分别为 −0.001533 和 0.000675。用 `(x − q01) / scale − 1` 换算，得到 9.46。分位区间不会包含所有极值。起点处的第一拍只进入一个动作窗，中后段单拍可进入 50 个重叠窗。大量水平脚部参考使分位区间进一步收窄。该数值用于诊断标定尺度，不等同于物理关节超速。+20 屏蔽这段接缝，同时留下 28 拍伸手前的监督，不需要重采。

左手输入方面，重用旧 T2 未见组的 1,593 次固定本体观测，按本批独立统计换算，左手 7 维最大绝对值为 14,121.88，三库全联合后为 1.712。联合尺度可降低静止手指微小变化造成的输入放大，同时也会改变右腕同等预测误差对应的毫米数。是否减少跌倒仍需实际新模型的闭环验证。

## 发布与服务器训练

本机训练目录只保留 `data_vla/pick_and_hold_480/pick_hold_480/{data,meta,videos}` 和同级的 `pick_hold_480_bundle/{manifest.json,train,validation,stats}`。视频与标签都是独立文件。`meta/eval/` 只含 24 条验证源的程序入口、S0 已消费前瞻和用于比对的入口姿态。归档和采集诊断留在本机。

从已验收的归档重新构建该版本，使用新的输出目录。发布脚本核对本批审计和历史统计的摘要，默认拒绝覆盖。

```bash
out=results/pick_hold_rebuild
.venv/bin/python tools/data/publish_pick_hold.py --output "$out"
PYTHONPATH=src .venv/bin/python -m tools.data.prepare_pick_hold_eval --root "$out"
../openlambda/.venv/bin/python tools/data/verify_pick_hold.py --root "$out" \
  --source results/pick_and_hold_480_source
```

OpenLambda 的 `dev` 分支在 `configs/lambda0/posttrain/partymimic_pick_hold/` 和 `scripts/pick_hold/` 提供配置及入口。服务器直接拉取 PartyMimic 的 `remote_deploy` 和 OpenLambda 的 `dev`。数据单独复制到 `~/Workspace/lambda_sparse/data/pick_and_hold_480/`，同时保留两个同级子目录。训练用的 `pick_hold_480_bundle` 包含切分清单和统计，必须和数据一起传输。

评测资产由 `remote_deploy` 下的 `tools/eval/package_pick_hold_assets.py --from-t2` 单独打包，沿用 T2 的 24 项资产，补充另外 15 项。可离线提供浏览器和 Node.js 运行依赖。部署流程详见该分支 `docs/pick_hold_server.md`。先在 `lambda_sparse` 执行 `bash scripts/pick_hold/run.sh check` 验证配置、抽帧和 24 个入口，预检不启动训练。

首版从 midtrain 100k 的原始权重启动。四类物体共享 LoRA 秩 32 和一个 Sparse5 动作专家。沿用 T2 的每卡 8、全局批量 32、主学习率 5e−5、500 步预热、BF16 前向与 FP32 可训练参数。关闭 RTC 和额外空间图像增强，先在同一训练配方下评估任务分解的效果。30,000 步是训练预算，每 1,000 步离线验证，每 5,000 步保存并在基准外观的 24 个物理源上闭环评测。每组仅 3 个布局，选模型时同时查看总成功数、近远差、各物体失败原因、左手峰值和跌倒。最后再用新布局和新外观做独立测试，避免把反复参与选择的验证集当成泛化结果。

在线评测保留已执行的程序前缀和 10 拍前瞻，之后每次使用实时 Three.js 头部图像、46 维实测本体和文字指令。50 拍预测执行 25 拍，最多 400 拍。末段连续持稳 100 拍才判成功。原教师正对照 24/24 通过，首次达到判据在接管后 250–286 拍，比监督末端晚 9–26 拍。原示范这部分为相同的静态保持指令。评测期间仍由模型滚动预测持稳动作，不读取教师抓取段。
