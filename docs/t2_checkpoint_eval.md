# HuScale T2 的 LoRA32 训练与闭环评测

服务器使用 PartyMimic 的 `remote_deploy` 与 OpenLambda 的 `dev`。采集代码留在本机的 `huscale-task`。沿用原有两个虚拟环境、GPU 推理程序和 `lambda0-midtrain-100k` 原始权重。T2 使用自己的数据、归一化、场景、任务指令和物理判定。

## 从本次离线包安装

默认服务器路径沿用 VLA 测试 (3)。把 `t2_120_server.tar` 及同名 `.sha256` 文件放到服务器的家目录。以下命令适用于已有 L9 Run 7 环境，两个仓库至少已有 PartyMimic `a65887f`、OpenLambda `ae4d86e`。增量 Git 包只允许快进更新。若已经通过 Git 更新到相同提交，可省略两条 pull。代码、数据与运行资源分开，保留原 L9 的数据和输出。

```bash
cd "$HOME"
sha256sum -c t2_120_server.tar.sha256
cd "$HOME/Workspace"
tar -xf "$HOME/t2_120_server.tar"
pkg="$PWD/t2_120_server"

git -C partymimic_sparse switch remote_deploy
git -C partymimic_sparse pull --ff-only "$pkg/partymimic.bundle" remote_deploy
git -C lambda_sparse switch dev
git -C lambda_sparse pull --ff-only "$pkg/openlambda.bundle" dev
```

## 训练

每个新终端执行以下环境设置。若目录名不同，调整两个仓库路径。若实际没有单独的评测卡，保持原先选择的可见 GPU 即可。模型和评测进程共用这张卡，需要同时容纳训练常驻权重、优化器和推理模型。另有可见空闲卡时可设 `T2_EVAL_DEVICE=cuda:1` 并将两张卡都加入可见列表。

```bash
cd "$HOME/Workspace/lambda_sparse"
export CUDA_VISIBLE_DEVICES=0
export MUJOCO_GL=egl
export T2_PARTYMIMIC_ROOT="$HOME/Workspace/partymimic_sparse"
export T2_DATA_ROOT="$HOME/Workspace/t2_120_server/data"
export T2_RUNTIME_ROOT="$HOME/Workspace/t2_120_server/runtime"
out="$PWD/outputs/t2_120_sparse5_lora32_30k_fp32"

bash scripts/t2/run.sh check
bash scripts/t2/run.sh train
```

`check` 先运行 OpenLambda 训练预检，再检查 120 对视频与 Parquet 的文件存在性、视频非空、Parquet 行数、归一化归属、固定评测清单和 24 个起点的相机、本体及控制器初始化。它不会启动 30K 训练，也不会解码完整视频。部署包包含已准备的 `t2_120_bundle`。若另行只复制了 `t2_120`，先执行 `bash scripts/t2/run.sh prepare` 生成 bundle。

训练超参数位于 OpenLambda 的 `configs/lambda0/posttrain/partymimic_t2/sparse5_midtrain100k_lora_r32.train.json`。脚本只处理路径、启动和续训模式。首次训练拒绝覆盖非空输出目录。若要使用其他输出位置，启动前导出 `T2_OUTPUT` 并同步修改下方的 `out`。续训和日志命令分别为

```bash
bash scripts/t2/run.sh resume
tail -F "$out/vla_eval/eval.log"
```

- 使用 midtrain 100K 的原始权重，新建 rank 32、alpha 64 的语言 LoRA。冻结视觉塔，训练 merger、动作专家、条件模块与 Sparse5 动作头。语言 LoRA 学习率 3e-5，merger 1e-5，动作专家 1e-4。可训练参数使用 FP32，混合精度 BF16。
- 固定种子 297。单卡微批 8，梯度累积 4 次，全局批量 32。非 RTC，动作空间 id 6，46 维本体与 50×53 动作块。按帧均匀采样，沿用等权 MSE，未加入 L9 恢复数据。
- 120 条完整示范中，118 条共 140,699 帧用于训练。编号 41 和 95 共 2,494 帧用于离线验证。只用训练集拟合归一化。每 1,000 步评估一次离线损失与动作块 MSE，每条验证轨迹抽 8 帧。两条轨迹的离线指标不能代替闭环成功率。
- 每 5,000 步发布一次检查点，直到 30,000 步。训练器同步调用 PartyMimic，结束后继续训练。若评测进程失败或超过两小时，训练继续，日志会出现 `INCOMPLETE`。这类失败不计作物理失败。排查 `$out/vla_eval/ckpt-N/runner.log` 后补评。

## 评测与选模

训练每次固定评测 12 个独立验证布局和 12 个训练内布局，每组在桌面六个横向分区各有两例。验证集用于选模，训练内组只诊断拟合程度。选定检查点后再对 30 个未见布局各跑一次，每个分区五例。所有组的起点固定在 [清单](../manifests/huscale_t2_eval.json) 中，保留原批次重试后的布局编号。示例如下，数字 20000 仅作占位，实际使用验证集选定的步数。

```bash
# 手动补评。已有完整结果将复用，部分结果会从缺失布局开始。
bash scripts/t2/run.sh eval "$out/ckpt-20000"
cat "$out/vla_eval/ckpt-20000/summary.json"

# 最终未见测试
bash scripts/t2/run.sh test "$out/ckpt-20000"
cat "$out/vla_test/ckpt-20000/summary.json"

# 独立重复评测，使用新目录
bash scripts/t2/run.sh eval "$out/ckpt-20000" --output "$out/repeat_$(date +%Y%m%d_%H%M%S)"

# 如需与旧 L9 非锁定的 50/15 做对照
bash scripts/t2/run.sh eval "$out/ckpt-20000" --protocol legacy15 --output "$out/legacy15"
```

若想在训练结束后集中评测，可在首次训练或续训命令后加 `--no-t2-checkpoint-eval`，离线验证仍会执行。随后手动评测已发布的六个检查点。

```bash
for step in 5000 10000 15000 20000 25000 30000
do
    bash scripts/t2/run.sh eval "$out/ckpt-$step"
done
```

## 评测协议

默认采用部署分支 L9 的严格 50/25。VLA 工作进程运行在 CUDA 上，推理输入为当前 640×360 第一视角 RGB、46 维本体和数据集中文指令。每次预测 50 帧，执行 25 帧，锁定已消费的 10 帧前瞻和手指指令，做含端点的 4 帧过渡及 FK 投影。ODE 10 步，控制 50 Hz，物理 200 Hz，最长 1,600 拍。保持原生 EGL 渲染，关闭教师修复。CPU ONNX 运行低层 Sparse5 控制器。

[物理判定](../src/partymimic/evokeypoint/t2/metrics.py)要求保持站立、通过脚间与桌盒碰撞检查、右手提瓶并持瓶到盒口、释放后落在盒底并静稳、整个瓶子落在盒内。允许贴壁。默认连续松手落底 30 拍后开始检查能否提前成功，抵达时间上限则按采集时的最后 10 拍稳定条件判断。跌倒提前结束。每组分别记录成功、提起、到盒口、最终在盒内与跌倒的数量。

每个检查点使用自身的 `data_bundle/stats/huscale_t2_sparse5.json`。逐局 JSON 保存 RGB、本体和动作的哈希值，以及物理判定和失败原因。输入、协议或检查点改变时请选新的输出目录。原生渲染重复执行可能产生细微像素差异，单次闭环轨迹不保证逐帧一致。比较检查点时保持布局、种子、硬件及渲染设置一致。

## 资源边界

`T2_RUNTIME_ROOT` 指向独立资源目录，下含 `data/huscale/release-08b3c35`、`data/humano_l9/resources/robots/g1_sonic` 和 `results/humano_a3/sparse5.{onnx,yaml}`。默认查找 PartyMimic 根目录。运行评测不需要原始 HuScale 示范或本机采集结果。打包清单见 [package_t2_assets.py](../tools/eval/package_t2_assets.py)，上游许可随资源保存。部署包不含训练环境、midtrain 100K 基座或 L9 检查点。
