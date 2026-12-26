# L-9 训练中同步闭环评估

## 非 RTC 检查点默认严格 50/25

带 RTC 训练元数据的检查点默认使用 `rtc_sync`，冷启动 P=0，后续 P=10，无额外混合。参见[同步、异步与短锁评估](sparse5_rtc_eval.md)。如已设置 `L9_EVAL_PROTOCOL`，环境变量优先于自动选择。

服务器使用 PartyMimic 的 `remote_deploy` 和 OpenLambda 的 `dev`。按照 [Round 1 部署与训练指南](../tools/deploy/l9_round1/README.md) 更新、检查和启动。原来的仿真资源可以复用。`speed-up` 用于本地采集和恢复开发。

`tools/eval/eval_l9_checkpoint.py` 对非 RTC 权重默认选择 `strict25`。原 30k 基座和恢复混训检查点均使用 50 Hz 控制，每次预测 50 帧，执行 25 帧，锁定前瞻 10 帧并用 4 帧衔接。全身 IK 仅投影新下发的参考。全程由模型自主执行，无教师修复。默认按顺序分组报告验证布局 `val15`、训练布局 `train50` 和训练片段 `p1a25`。`unseen20` 用于选定检查点之后的独立复测。

- `successes` 统计未摔倒且曾连续 10 拍满足放篮和苹果入篮的轨迹，`still_success_at_end` 另计末尾仍满足条件的数量。
- 每组使用固定起点、顺序和查询种子。放篮后片段先恢复完整物理状态和跟踪器历史，指令队列从空开始。默认完整轨最多 1600 拍，片段最多 450 拍。
- 两种协议的结果分开保存。手动运行时用新的 `--output` 目录，自动训练回调位于本轮输出目录下的 `vla_eval`。不能将两种协议的成功率直接对比。

## 历史 50/15 协议

以下命令仅适用于旧的两组数据和 75 个训练起点。请在独立终端先设置以下变量，或直接调用 `tools/eval/eval_l9_checkpoint_legacy.py`。退出旧实验终端或运行 `unset L9_EVAL_PROTOCOL` 即恢复默认。请勿在本轮恢复混训中设置 `legacy15`。

```bash
export L9_EVAL_PROTOCOL=legacy15
```

### 旧版首次部署

以下命令从已安装好训练环境的 OpenLambda 根目录运行。将单独提供的 `l9_eval_runtime.tar.gz` 和 `l9_eval_runtime.sha256` 上传到服务器主目录。服务器需要可用的 NVIDIA 驱动、EGL 和 uv。

```bash
git switch dev
git pull --ff-only
export L9_OPENLAMBDA_ROOT="$PWD"
export L9_PARTYMIMIC_ROOT="$(dirname "$PWD")/PartyMimic"
git clone --single-branch -b remote_deploy git@github.com:cxr0726/partymimic_sparse.git "$L9_PARTYMIMIC_ROOT"
cd "$L9_PARTYMIMIC_ROOT"
(cd "$HOME" && sha256sum -c l9_eval_runtime.sha256)
tar -xzf "$HOME/l9_eval_runtime.tar.gz"
uv sync --frozen --extra humano-a3
MUJOCO_GL=egl .venv/bin/python tools/eval/eval_l9_checkpoint.py \
    --check-bundle "$L9_OPENLAMBDA_ROOT/data/l9_v2_new/l9_v2_p1a_stage3_bundle"
```

已有 PartyMimic 仓库可直接检出并快进 `remote_deploy`。若已有同名策略或资源，请用独立部署目录解包。预检会实际构建 75 个场景并渲染第一视角，检查所有入选的 P1-A 快照、ONNX 和配套 YAML。训练数据放在自定义路径时，预检和训练命令使用同一份 bundle。

| PartyMimic 相对路径 | 内容 |
| --- | --- |
| `results/humano_a3/sparse5.onnx` 和 `results/humano_a3/sparse5.yaml` | 配套的 50 Hz 下层控制器，ONNX 在 CPU 上运行 |
| `data/humano_l9/resources/{robots/g1_sonic,objects}` | Dex3、苹果、篮子等 MuJoCo 资产 |
| `data/humano_l9/skills/episode_000002.json` | 生成场景的初始锚点与站姿 |
| `data/humano_l9/p1a_starts/*.npz` | 98 个训练片段的首帧物理状态和控制器历史 |
| `manifests/humano_l9_ep2_vla100_candidates.json`、工作台和地面纹理 | 由 Git 提供 |

不需要下载完整 HUMANO、原始控制器 PT、整轨示范或采集搜索日志。运行包与训练数据独立于 Git。OpenLambda 的训练进程保留模型和优化器，评估会再加载一份检查点。请为推理、CUDA 上下文和渲染留出显存。本地 10k 权重测试的推理进程 PyTorch 峰值约 4.6 GiB，未包含训练进程和渲染开销。

### 旧版启动与查看

```bash
cd "$L9_OPENLAMBDA_ROOT"
config=configs/lambda0/posttrain/partymimic_l9/sparse5_midtrain100k_freezevlm_p1a.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

该配置开启 `training.l9_checkpoint_eval`。默认训练到 40k，在 10k、20k、30k、40k 完整保存权重和训练状态后同步评估。主进程等待子进程退出，其他训练进程同步等候。评估用独立进程从已保存的权重构建推理模型，保持原训练模型、梯度、优化器和随机数序列。原有每 1,000 步的离线验证仍然保留。命令行加 `--no-l9-checkpoint-eval` 可单次关闭闭环评估。

在另一个终端从 OpenLambda 根目录执行以下命令。

```bash
out=outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm
tail -F "$out/vla_eval/eval.log"
grep 'train/' "$out/vla_eval/eval.log"
```

所有检查点共用 `eval.log`，每局结束立即写一行，末尾单列两组的成功率。每个检查点目录保存逐局 JSON、`summary.json`、输入校验值和 `runner.log`。默认不录制视频。

- `bsk_lift` 为篮子曾抬高 12 cm。片段起点已完成搬篮，标为 `-`。`bsk_tbl`、`apl_in` 和 `apl_lift` 分别记录是否曾放篮到桌、苹果是否曾入篮和苹果是否曾抬高 3 cm。
- 复用 L-9 闭环验收。没有摔倒，且篮在桌上和苹果入篮同时连续满足至少 10 帧算成功。连续保持 30 帧可提前结束。单个 `apl_in=1` 不代表成功。
- `close` 为右手指令首次越过 0.5 的局内帧号，`gap` 为整轨抬篮后首次左手开手至后续首次右手闭合的帧差。逐局 `hand_events` 保留闭手阈值上穿记录和实测首次触果时刻，短时抖动可能产生多个上穿。帧号从 0 起算。
- `infer` 为每次策略查询的平均毫秒数，`interfoot` 为 200 Hz 双足接触峰值。完整布局最多 1,600 帧，片段最多 450 帧。两者均用原生 640×360 第一视角、50/15 滑窗、4 帧交接和 10 步 ODE。

## 抽样与接管

读取每份 `ckpt-*/data_bundle/train`，核对父布局留出集合、两组训练索引和共享归一化参数，仅使用该检查点的统计量。固定种子 297，从 99 条完整训练轨迹无放回抽取 50 条，再从 49 个 P1-A 训练母布局中随机抽 25 个，各随机取一个变体。两组独立抽样，当前共覆盖 61 个母布局。验证母布局 0072 和两个变体均排除。所有检查点复用同一份 `vla_eval/panel.json`、顺序和逐块噪声种子。两组结果分别衡量训练分布下的全程执行与放篮后操作，不能作为未见布局的泛化成绩。

完整轨迹按训练布局从地面篮子开始。P1-A 用训练元数据的母布局、苹果局部偏移、切点和变体 ID。导出的 Parquet 缺少完整的物体速度、求解器状态和 Sparse5 历史，因此快照由原采集记录一次性生成。离线生成时逐值检查 46 维本体、关节速度和六关键点。评估时恢复 MuJoCo 状态和控制历史，核对桌子、苹果、篮子及机器人姿态。第一条指令完全由待评模型查询得到，动作队列从空开始。快照没有后续动作标签，首帧之后无需教师数据。

### 旧版中断与复验

遇到进程异常、缺少资产或超过两小时限时，日志标记 `INCOMPLETE`，保留已完成的局并继续训练。重新从该检查点续训或手动执行下列命令会补齐缺失局。权重、控制器、起点或面板不符会拒绝混用旧结果。完整结束的检查点不会重复推理。

```bash
cd "$L9_OPENLAMBDA_ROOT"
model="$PWD/outputs/l9_v2_p1a_sparse5_posttrain_freeze_vlm/ckpt-10000"
"$L9_PARTYMIMIC_ROOT/.venv/bin/python" "$L9_PARTYMIMIC_ROOT/tools/eval/eval_l9_checkpoint.py" \
    --openlambda-root "$PWD" --model "$model"
```

手动命令附加 `--smoke` 可各跑一局，结果独立保存在 `vla_eval/smoke`。更换评估协议时请指定新 `--output`。若两仓库不是同级目录，请在训练环境中保留两个根目录环境变量。可选 `L9_PARTYMIMIC_PYTHON` 指向模拟器 Python，`L9_EVAL_DEVICE` 指向可见的推理设备。使用多 GPU 服务器时按实际 EGL 枚举设置 `MUJOCO_EGL_DEVICE_ID`。

### 仅在采集机重建首帧

针对 2026-12-12 这一批保留了完整一维参考的变体，在 PartyMimic 根目录执行。使用其他采集批次时应重新生成并核对快照。

```bash
.venv/bin/python tools/data/prepare_l9_eval_starts.py \
    --bundle data_vla/l9_v2_new/l9_v2_p1a_stage3_bundle \
    --runs results/humano_l9/p1a_20261212/variants/runs --workers 4
tar -chzf l9_eval_runtime.tar.gz results/humano_a3/sparse5.{onnx,yaml} \
    data/humano_l9/skills/episode_000002.json data/humano_l9/p1a_starts \
    data/humano_l9/resources/{robots/g1_sonic,objects}
sha256sum l9_eval_runtime.tar.gz > l9_eval_runtime.sha256
```
