# L-9 恢复混训部署

训练从 OpenLambda 的 `dev` 启动，仿真使用 PartyMimic 的 `remote_deploy`。直接改 OpenLambda 的 [训练 JSON](https://github.com/cxr0726/lambda_sparse/blob/dev/configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json)。[启动脚本](https://github.com/cxr0726/lambda_sparse/blob/dev/scripts/l9_round1/run.sh) 设置环境、运行预检和启动进程。旧版 `L9Round1/run.sh`、`recovery_5k.json` 和 `recovery_10k.json` 已停用。改训练参数无须重新打包。

## 复用原 LoRA32 训练机

已有 30k 权重、两组原数据、两个虚拟环境和旧 `l9_eval_runtime.tar.gz` 解压内容时，只需上传 `data_vla/l9_v2_new/l9_recovery_round1.zip`。旧包与本轮需要的 82 个评估资源已逐文件比对，内容相同。已切到 `speed-up` 的服务器请切回 `remote_deploy`，原来使用 `remote_deploy` 的服务器也需要拉取最新提交。旧仓库若是单分支克隆，也可用以下命令。先确认两个仓库没有未保存的改动。

```bash
cd /home/jaka/Workspace/PartyMimic
git fetch origin remote_deploy
if git show-ref --verify --quiet refs/heads/remote_deploy; then
  git switch remote_deploy
  git merge --ff-only FETCH_HEAD
else
  git switch -c remote_deploy FETCH_HEAD
fi

cd /home/jaka/Workspace/lambda_sparse
git switch dev
git pull --ff-only
.venv/bin/python -c 'import lambda0; print(lambda0.__file__)'
```

训练环境应导入当前检出的 `src/openlambda`。如指向旧的安装副本，使用原训练环境的安装方式重新可编辑安装本仓库。不要从旧部署包加载 `src`。原先的 LoRA32 输出目录为 `outputs/l9_v2_p1a_sparse5_posttrain_lora_r32/ckpt-30000`，其中要有完整权重和 `data_bundle`。若本机实际目录为 `lora32`，可以修改 JSON 顶层 `model`，也可只给这个检查点建软链接。JSON 中相对路径均从配置文件所在目录解析。

将 ZIP 放到服务器主目录，在训练仓库根目录执行下列命令。校验值只对应本次发布的 50 条恢复数据。目标目录已有同名数据时先核实版本，避免混合两次导出。

```bash
cd /home/jaka/Workspace/lambda_sparse
(cd "$HOME" && echo "5f4183d09f0a8a83e79bd86693eb8e55a70b94d2dae583c52ee4c99ffd37c8e8  l9_recovery_round1.zip" | sha256sum -c -) &&
  test ! -e data/l9_v2_new/l9_recovery_round1 &&
  unzip -q "$HOME/l9_recovery_round1.zip" -d data/l9_v2_new
ls -d data/l9_v2_new/{l9_v2,l9_v2_p1a,l9_recovery_round1}
```

三组数据共用原 197 条训练数据的统计量。70/30 混采清单随恢复数据的 `manifest.json` 发布。无需额外传 `l9_v2_p1a_stage3_bundle` 或重新计算统计量。若直接上传目录，传实际恢复目录及全部 112 个文件，勿传本机的绝对软链接。

## 检查与训练

```bash
cd /home/jaka/Workspace/lambda_sparse
export CUDA_VISIBLE_DEVICES=0
export L9_EVAL_PROTOCOL=strict25
export L9_GROUPS=val15,train50,p1a25
bash scripts/l9_round1/run.sh check
bash scripts/l9_round1/run.sh smoke
# 可选，补齐相同协议下的原始 30k 对照
# bash scripts/l9_round1/run.sh base
bash scripts/l9_round1/run.sh train
```

也可以沿用原 LoRA32 的训练命令，默认两个仓库同级，仿真目录名为 `PartyMimic`。以下是同一实验的另一种启动方式，只需选一种。

```bash
config=configs/lambda0/posttrain/partymimic_l9/sparse5_lora32_recovery_round1.train.json
.venv/bin/lambda0 train --config "$config" --check-only
.venv/bin/lambda0 train --config "$config"
```

- `check` 在新输出目录为空时运行。它在 CLI 参数预检之外还核对原统计量、采样分布、标签掩码和实际数据读取。启用闭环时还会检查场景、P1-A 快照和第一视角。`smoke` 用 30k 每组跑一例，`base` 跑完所选组，两者结果分开保存在训练输出目录同级的 `_base` 目录。
- 在 JSON 改顶层 `batch_size`、`global_batch_size`、`output` 及 `training.iters`、`learning_rate`、`save_interval`、`validation_interval` 和 `l9_checkpoint_eval` 等字段。单卡全局批量 32 时，微批 2 累积 16 次，微批 8 累积 4 次。旧的 `STEPS`、`BATCH_SIZE` 和路径覆盖变量不再参与训练。若要跑 10k，在启动前改 `training.iters` 并为独立实验换一个空的 `output`。
- 训练从合并旧 LoRA 的完整 30k 重新初始化 rank 32 增量和优化器。沿用非 RTC、有效动作标量等权 MSE，`training.sparse5_block_weights=false`。中断续训用 `bash scripts/l9_round1/run.sh resume`，沿用同一 JSON 并显式请求 `--resume auto`。
- 每次保存后同步评估，默认 `val15,train50,p1a25` 共 90 例。两组原数据的 30k 基座和三组混训的新权重均按同一协议评估。只跑验证组可设置 `export L9_GROUPS=val15`。仅用 `val15` 选权重，`unseen20` 留给最终复测。严格 50/25，保护前瞻 10 帧，过渡 4 帧，FK 投影，ODE 10 步，不介入教师。分组、顺序、噪声种子固定。若换组，使用新输出目录。
- 评估会另载一份策略，预留 CUDA 和 EGL 显存。另卡可设 `L9_EVAL_DEVICE`，超时或失败会记 `INCOMPLETE` 并继续训练。用 `tail -F outputs/l9_recovery_round1_lora32/vla_eval/eval.log` 查看进度。各检查点目录含 `runner.log` 和成功完成后的 `summary.json`。GPU 渲染和推理可能有微小差异，少数案例的成败变化需独立复测。

```bash
# 示例，按实际 output 和所选检查点替换
out=outputs/l9_recovery_round1_lora32
bash scripts/l9_round1/run.sh eval "$out/ckpt-3000"
bash scripts/l9_round1/run.sh final "$out/ckpt-3000"
```

## 旧协议复测

新版入口默认 `strict25`。仅在复测旧版训练集 75 例时使用 `L9_EVAL_PROTOCOL=legacy15`，详见[旧版 50/15 说明](../../../docs/l9_checkpoint_eval.md)。不同协议要使用独立输出目录，旧版仅支持原两组元数据。一次性设置环境变量后请恢复 `strict25`。新协议的默认分组不含 `unseen20`。

## 仅在缺少仿真资产时使用备用包

在有完整资产的 PartyMimic 根目录执行 `bash tools/deploy/l9_round1/build.sh`，输出到 `results/humano_l9/round1_runtime`，可用第一个参数指定目录。打包只读取下层策略 ONNX 和 YAML、一个技能 JSON、54 个模型文件及 `manifests/humano_l9_module3_p1a25.json` 指定的 25 个起点快照。两个仓库的源码、训练配置、贴图、清单由 Git 提供。训练数据、30k 权重和虚拟环境单独复用。

新机器要先配好支持 FLA 的 OpenLambda 训练环境，并在 PartyMimic 根目录运行 `uv sync --frozen --extra humano-a3 --python 3.12`。将备用包及校验文件放在服务器主目录。解压到独立空目录，在运行检查、训练和评估的同一终端设置 `L9_RUNTIME_ROOT`，例如

```bash
(cd "$HOME" && sha256sum -c l9_round1_runtime.tar.gz.sha256) &&
  mkdir "$HOME/l9_round1_runtime" &&
  tar -xzf "$HOME/l9_round1_runtime.tar.gz" -C "$HOME/l9_round1_runtime"
export L9_RUNTIME_ROOT="$HOME/l9_round1_runtime"
```

默认直接使用 PartyMimic 仓库下的 `data/humano_l9` 和 `results/humano_a3`。已有旧 `L9Round1` 解压目录时也可把 `L9_RUNTIME_ROOT` 指向它，只复用里面的资产。非同级目录可设置绝对路径 `L9_PARTYMIMIC_ROOT`、`L9_PARTYMIMIC_PYTHON` 和 `L9_OPENLAMBDA_PYTHON`。保留仓库的评估脚本和布局清单。
