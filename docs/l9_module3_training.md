# L-9 模块三恢复数据与 Round 1 混训

本轮在 [局部修复流程](l9_module3_recovery.md) 后加入 [导出器](../tools/data/export_l9_recovery.py) 和 [分段规则](../src/partymimic/evokeypoint/l9/recovery_utils/training_data.py)。沿用 [设计稿 §5.1](../EvoKeypoint_VLA_module3.md) 的完整落盘、选择性监督和固定基座。按本次决定，**FM 只供复核，不删样、不改变采样概率、不乘到损失上**。本轮完成数据与训练管线实测，未运行 5,000 步微调或 WiSE-FT。

## 训练池与归一化

入口为 `data_vla/l9_v2_new/l9_recovery_round1/manifest.json`。本机 OpenLambda 的 `data/l9_v2_new` 指向同一数据根目录。原示范及变体保留在原目录，恢复包内只新增恢复视频和 Parquet，并引用原两组数据。恢复包约 1019 MiB。保存模型时只复制清单、切分、统计量等元数据，数据根目录须单独保留。

| 来源 | 训练轨迹 | 验证轨迹 | 旧 LoRA32 30k 起点概率 | 本轮起点概率 |
| --- | ---: | ---: | ---: | ---: |
| 原完整示范 P0 | 99 | 1 | 77.4217% | 54.1952% |
| 原 P1-A 操作变体 | 98 | 2 | 22.5783% | 15.8048% |
| 严格一维 50/25 恢复 | 50 | 0 | — | 30% |

LoRA32 30k 的 `training_config.json` 记录 `frame_uniform`。原训练集中完整示范有 124,673 个合法起点，操作片段有 36,358 个。旧训练对这 161,031 个起点等概率抽取。本轮保留它们在原数据组内的分布，每个原起点概率为 `0.70 / 161031`。原数据组按各数据集和轨迹的合法起点数选择轨迹，再均匀选起点。

恢复组按轨迹均匀抽取，每条概率 0.30 / 50 = 0.60%。同一次混训中每条原轨迹平均概率 0.70 / 197 ≈ 0.3553%。两者比值约 **1.69 倍**，分别相当于平均单条完整示范的 1.10 倍、单条操作片段的 3.72 倍。这是抽到轨迹的概率。受边界截断、动作掩码和损失权重影响，有效监督行数和梯度占比会不同。

- 使用 LoRA32 30k 原 `data_bundle/stats`。两个原文件逐字节保留，恢复集统计文件只替换 `dataset_name`。46 维本体、53 维动作的 q01/q99 和训练来源完全一致。统计量仅由原训练 197 条计算，未加入恢复轨、验证轨或后续轮次。训练启动校验会拒绝不同的统计量。这样可以保持动作输出单位和离散本体状态的 256 桶边界。
- 按每个恢复合法起点计一次，15,781 行本体、696,790 行有效动作均为有限值。本体有 5.15% 的标量落在归一化区间 [-1,1] 外，动作为 2.46%。动作不裁切，离散状态在边界之外会损失幅度信息。
- 保留原验证母布局 `0072` 及其两个变体，排除 val15、unseen20、原自主成功和所有回滚剪掉的失败分支。原 14 条来自 train50，保留原索引、视频和 Parquet。新 36 条来自 [新增训练布局](../manifests/humano_l9_module3_round1.json)。共 50 个独立布局，56 段修复，22 条由教师完成投递并收尾，28 条在最后交还后由学生完成。各条来源见本轮实验目录的 `sources.json`。

## 恢复采集与质量复核

本轮实验目录为 `results/humano_l9/module3_expand50_20261216`。沿用原温和随机化的 `EP2_MODERATE_BOUNDS`、篮桌净空、初始相机可见性和投影边界。修正初始接触检查，按场景的部位编号和对象名识别脚与地面、篮与地面、果与桌面的支撑接触。相同种子 2026121607 下，修正前后 225 条候选清单一致。实际按顺序运行前 111 个，68 个自主完成，36 个自主失败后修复通过，7 个未修复。到量即停，这批训练布局不用于报告留出成功率。

使用严格一维 50/25、LoRA32 30k、6 个独立仿真进程共享一个 GPU 推理服务。前 24 个布局按单请求推理，其余启用可选的 `--batch-inference`，保留每条的噪声种子和独立仿真时钟。50 条中的 31 条来自批量服务。六个实测观测重排批次后输出相同，批量相对单请求的指令平均绝对差为 0.000571，最大 0.00859，跨动作通道且混合单位。BF16 运算和并发调度可能改变后续闭环，不能保证重跑得到相同的失败轨迹。最终使用已保存指令从零独立重放，核对实测、物体、FK、接触和存档数组，并从 Parquet 读回指令、手指、FK 见证与本体。

首次接管分布为提篮 6 条、搬篮 4 条、抓果 22 条、投递 18 条。`contact_round.json` 按 50 Hz 控制拍末复核，9 条全轨触桌峰值超过 1 N，其中 6 条在可监督段也超过 1 N。旧 `ep2_vla_0086` 左髋在学生段达到 75.03 N，新 `ep2_recovery_0059` 的 80.47 N 在排除段。新 `ep2_recovery_0089` 的右髋在最终学生段达到 15.80 N。P0 的全轨 1 N 限制针对双脚互撞，投递接管后另外检查触桌与撤手安全。其余阶段触桌作为质检项保留，值得在后续训练对照时复查。

## 单条轨迹的采样方式

一条修复保留一整条 50 Hz 流。Parquet 每行对应下发前的观测、世界系指令和 FK 见证，另有同拍 640 × 360 第一视角视频。读取时按块首指令骨盆 XY 和实测偏航构造 53 维标签。`train/l9_recovery.json` 的 `repair_spans` 为左闭右开区间，单段另带 `takeover_t` 和 `handback_t`。不通过任务里程碑推断接管时刻。分段按接管与发起交还查询的时刻记账，交还后开头仍有已被 Sparse5 使用的锁定参考。

| `meta.recovery_role` | 区间 | 起点相对权重 |
| --- | --- | ---: |
| 0 | 首次接管之前、各修复之间再次失败的学生段 | 0 |
| 1 | 每个教师段 B，至少还剩 5 个有效动作 | 3 |
| 2 | 仅最后一次交还成功的学生段 C | 前 25 拍为 2，随后为 1 |
| 3 | 末尾仅供复现前瞻的 10 拍 | 0 |

在恢复集的每个可监督区间内，原始手指命令单拍变化大于 0.05 的前后各 25 拍乘 2.5，位置和手指变化都低于 0.001 的空闲拍乘 0.2。两个系数可叠加。组内先等概率抽恢复轨迹，再在该轨内按权重抽合法起点。

以 `ep2_vla_0047` 为例，1,307 行包含教师段 [960,1040)、[1080,1297)。从 1035 开始的 50 帧块只有前 5 帧有监督，之后 45 帧的标签置零且掩码为假。1036–1079 不作起点。第二次由教师结束任务，最后合法起点为 1292。1297–1306 仅供重放，不构造虚假的学生续跑。单段 `ep2_vla_0068` 则为 [940,1040) 修复，1040–1178 属于成功学生段。

## 实测与复核

- `media_audit.json` 逐帧解码 200 条原始视频（含验证）与 50 条恢复视频，共 225,709 帧，核对时间戳、帧号和 Parquet。恢复包有 62,613 帧。三者使用相同的 `ego` 视角，640 × 360、50 Hz、MP4/H.264 High、8 位 yuv420p、每 15 帧一个关键帧。导出共用 `ego_video_writer`。P1-A 只保存操作片段，恢复轨保存完整的最终重放流。
- `sampling.json` 逐项核对 161,031 个原起点、15,781 个恢复起点和有效掩码，含 8,176 个教师起点、2,520 个仅剩 5–49 拍的教师尾块。10 万次抽样命中原数据 70,136 次，教师 22,985 次，最后交还窗 1,007 次，学生后段 5,872 次。恢复占起点 29.86%，占有效动作行 28.15%。两个 worker 实读 64 批共 256 个样本，禁区命中与越界监督均为零。
- `fm/fm_report.json` 使用同一 LoRA32 30k 和原 99 条完整训练示范的分阶段参照。每条恢复抽 4 个不跨界的完整块，每块 32 份噪声。50 条高于对应阶段 P95。FM 表示冻结策略在该窗的速度场拟合误差，不能区分有效的新动作和坏动作。分数仅供诊断。提供分数时核对轨迹与元数据哈希，`fm_exact_rgb` 记录计分像素是否与编码前相同。
- 上一批 14 条的 `module3_mix_round1_20261216/model_smoke.json` 使用真实 P1-A 样本和 `0051` 的第 888 拍。该教师段到 927 拍交还，39 拍有效，剩余 11 拍和填充维度的输入、输出梯度为零。726 个可训练张量梯度均有限，186 个 LoRA B 矩阵均有非零梯度，冻结参数无梯度。单批 BF16 前反向峰值分配 8.79 GiB，不含优化器状态。未更新参数。
- 本轮仅执行数据验证和训练预检。原验证集只有一个母布局，建议另按独立布局评估原成功保持、各阶段恢复和新失败。

## 复现

在 PartyMimic 根目录设置路径。重建本轮时使用已核对的训练来源。目标目录须为新目录。默认直接从状态流渲染编码，不生成整轨 RGB 缓存。

```bash
export PYTHONPATH="$PWD/src:$PWD" MUJOCO_GL=egl HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
ol="$HOME/workspace/openlambda"
ck="$ol/outputs/l9_v2_p1a_sparse5_posttrain_lora32/ckpt-30000"
run=results/humano_l9/module3_expand50_20261216
root=data_vla/l9_v2_new
manifest=manifests/humano_l9_module3_round1.json
.venv/bin/python tools/data/generate_l9_ep2_manifest.py \
  --seed 2026121607 --count 225 --case-prefix ep2_recovery --no-preview \
  --out "$run/candidates_rebuild.json"
mapfile -t ids < <(.venv/bin/python -c 'import json,sys; print(*(r["case"] for r in json.load(open(sys.argv[1]))), sep="\n")' "$manifest")
common=(--manifest "$manifest" --model "$ck" --workers 6 --split train --execute 25 --budget 6 --max-repairs 3)
.venv/bin/python tools/eval/recover_l9_vla.py "${common[@]}" \
  --out "$run/repro_first" --cases "${ids[@]:0:24}"
.venv/bin/python tools/eval/recover_l9_vla.py "${common[@]}" --batch-inference \
  --out "$run/repro_batch" --cases "${ids[@]:24}"
```

需要凑足指定条数时，用足够大的候选清单并传入 `--target-passed N`。若要复用当前 50 条已验证的轨迹和 FM 报告，可以直接从原始档案重新导出。下面的合并清单只用于导出，推理种子使用每批原清单中的顺序。重新导出会按案例名排序，训练分布一致，索引顺序可能变化。

```bash
.venv/bin/python -c 'import json,sys; print(json.dumps(sum((json.load(open(p)) for p in sys.argv[1:]),[])))' \
  manifests/humano_l9_module3_train50.json "$manifest" > "$run/combined.json"
mapfile -t dirs < <(.venv/bin/python -c 'import json,sys; print(*json.load(open(sys.argv[1])).values(),sep="\n")' "$run/sources.json")
.venv/bin/python tools/data/export_l9_recovery.py --model "$ck" --manifest "$run/combined.json" \
  --data-root "$root" --out "$root/l9_recovery_rebuild" --workers 2 --recovery-share 0.30 \
  --fm-report "$run/fm/fm_report.json" "${dirs[@]}"
"$ol/.venv/bin/python" tools/data/verify_l9_recovery.py \
  --bundle "$root/l9_recovery_round1" --expected-recovery 50 --decode-all --workers 8
```

增量扩充时传 `--base-bundle` 指定上一包，只传新轨迹目录，保持原索引和媒体内容。可省略 `--fm-report`，或用 `--fm-cache "$run/frames"` 仅缓存每个新增案例计分时需要的四帧。在 FM 命令中传同一个 `--fm-cache` 及新增目录，可用 `--reference-report` 复用同一冻结策略与清单的校准。完成后清理图像缓存。

在 OpenLambda 仓库根目录运行以下检查。配套使用 OpenLambda `dev` 的 `5530bd7` 或其后续兼容版本。训练配置从 30k 已合并的权重启动，重新初始化 LoRA 增量和优化器，不恢复原训练步数。冻结视觉端和 merger，保留动作头。非 RTC，学习率 3e-5，全局批量 32，计划 5,000 步。沿用原 LoRA32 30k 的有效标量等权损失，`sparse5_block_weights=false`，仅保留分组诊断。每 500 步做内置验证，每 1,000 步保存。仓库基础配置未开启额外仿真评估。[独立部署包](../tools/deploy/l9_round1/README.md) 默认每次保存后同步运行严格 50/25 的 val15、train50 和 p1a25。

```bash
cd "$HOME/workspace/openlambda"
cfg=configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json
.venv/bin/lambda0 train --config "$cfg" --check-only
.venv/bin/python scripts/check_sparse5_recovery.py \
  --bundle data/l9_v2_new/l9_recovery_round1 --num-workers 2 --batches 64 \
  --reference-bundle outputs/l9_v2_p1a_sparse5_posttrain_lora32/ckpt-30000/data_bundle \
  --out /tmp/l9_recovery_audit.json
# 确定开始正式微调后执行下一行
# .venv/bin/lambda0 train --config "$cfg"
```
