# HuScale T2 的 LoRA32 训练与闭环评测

服务器使用 PartyMimic 的 `remote_deploy` 与 OpenLambda 的 `dev`。采集代码留在本机的 `huscale-task`。沿用原有两个虚拟环境、GPU 推理程序和 `lambda0-midtrain-100k` 原始权重。T2 使用自己的数据、归一化、场景、任务指令和物理判定。

T2 也支持 [Training-Time RTC 闭环](sparse5_rtc_eval.md)。本页的既有训练配方保持非 RTC。

## 数据目录

训练数据统一保留两个同级目录，`t2_120/` 存放导出的视频、Parquet 和元数据，`t2_120_bundle/` 存放切分清单及训练集归一化统计。bundle 用相对路径 `t2_120` 定位数据。移动共同的父目录即可，不能单独改名。

- 本机正式数据在 `~/workspace/PartyMimic/data_vla/t2_v1/`，`~/workspace/openlambda/data/t2_v1` 通过软链接引用。本机 `t2_120/.t2/` 记录逐条导出的来源和校验值，供断点恢复与发布前复核使用，不随训练数据部署。试采产物在 `results/huscale_t2/test_exports/`。
- 服务器沿用 L9 的两个仓库。在 `~/Workspace` 解包后，新增或复用的文件位置如下。

```text
~/Workspace/
├── lambda_sparse/data/t2_v1/
│   ├── t2_120/
│   └── t2_120_bundle/
└── partymimic_sparse/
    ├── data/huscale/release-08b3c35/
    ├── data/humano_l9/resources/robots/g1_sonic/
    ├── results/humano_a3/sparse5.onnx
    ├── results/humano_a3/sparse5.yaml
    └── tools/deploy/t2_v1/
        ├── openlambda.bundle
        ├── partymimic.bundle
        ├── files.sha256
        └── README.md
```

沿用 L9 的手模型 XML、16 个手部网格和 Sparse5 的 ONNX 与 YAML。部署包带齐这 19 个文件，已有内容一致的文件直接复用。T2 额外使用 HuScale 目录下的场景 XML、两个任务描述、瓶身网格和四张贴图，并附带两份许可与声明。Git 增量包与校验清单只在部署时使用。

## 安装新版部署包

把 `t2_v1.tar` 和 `t2_v1.tar.sha256` 放在服务器的家目录。原来的 L9 Run 7 环境已有两个虚拟环境与 `lambda_sparse/lambda0-midtrain-100k/`。离线 Git 增量包需要 PartyMimic `a65887f` 和 OpenLambda `ae4d86e` 的历史，支持从上一个 T2 版本快进。使用已有的 `partymimic_sparse` 和 `lambda_sparse` 两个仓库。以下命令适用于首次安装和旧版升级。

```bash
(
set -e
cd "$HOME"
sha256sum -c t2_v1.tar.sha256
cd "$HOME/Workspace"
tar --skip-old-files -xf "$HOME/t2_v1.tar"
pkg="$PWD/partymimic_sparse/tools/deploy/t2_v1"
sha256sum --quiet -c "$pkg/files.sha256"

git -C partymimic_sparse switch remote_deploy
git -C partymimic_sparse pull --ff-only "$pkg/partymimic.bundle" remote_deploy
git -C lambda_sparse switch dev
git -C lambda_sparse pull --ff-only "$pkg/openlambda.bundle" dev
)
```

任一校验失败时先排查同名文件，再执行后续命令。`tar` 保留已存在文件，`files.sha256` 在 `~/Workspace` 下逐文件检查数据、资源和代码包。无需手动移动数据或重新生成 bundle。升级后旧的同级部署目录不参与自动寻址。若服务器已经解过旧包，可在新版预检通过后自行归档旧目录。

## 启动环境

训练、续训或手动评测时，在相应终端先执行以下命令。沿用原有 EGL 设备设置。标准目录下程序能自动定位两个仓库和运行资源。清除旧终端的路径覆盖后，`pm` 和 `root` 仅用于手动预检和补评。

```bash
cd "$HOME/Workspace/lambda_sparse"
export CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl PYTHONHASHSEED=297
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
unset T2_RUNTIME_ROOT T2_PARTYMIMIC_ROOT T2_PARTYMIMIC_PYTHON T2_OPENLAMBDA_ROOT T2_OPENLAMBDA_PYTHON T2_MANIFEST L9_OPENLAMBDA_PYTHON
pm="$HOME/Workspace/partymimic_sparse"
root="$PWD/data/t2_v1"
cfg=configs/lambda0/posttrain/partymimic_t2/sparse5_midtrain100k_lora_r32.train.json
out="$PWD/outputs/t2_120_sparse5_lora32_30k_fp32"
```

## 预检

第一条校验训练配置、bundle 和回调路径。第二条启动 MuJoCo 检查 24 个评测布局、相机与控制器，能在训练前发现缺失的场景资产。

```bash
.venv/bin/python -m lambda0 train --config "$cfg" --resume none --check-only

PYTHONPATH="$pm/src" "$pm/.venv/bin/python" -u "$pm/tools/eval/eval_t2_vla.py" \
    --openlambda-root "$PWD" --check-bundle "$root/t2_120_bundle"
```

可选的真实模型前向测试会从训练目录读取样本，执行 10 步 ODE，不更新权重。

```bash
.venv/bin/python scripts/smoke_test_sparse5_posttrain.py --config "$cfg" --batch-size 1 --ode-steps 10
```

## 从 Midtrain 100K 开始训练

```bash
.venv/bin/python -m lambda0 train --config "$cfg" --resume none
```

首次训练拒绝写入已有内容的输出目录。中断后在相同环境下续训，使用原输出目录。

```bash
.venv/bin/python -m lambda0 train --config "$cfg" --resume auto
```

另开终端查看闭环评测日志。

```bash
tail -F "$HOME/Workspace/lambda_sparse/outputs/t2_120_sparse5_lora32_30k_fp32/vla_eval/eval.log"
```

### 逐局进度和历史结果

OpenLambda 在每次发布检查点后启动新的 PartyMimic 评测进程。更新本地部署副本后，从下一次启动的评测开始生效。正在运行的评测继续使用已加载的代码。终端输出及 `vla_eval/eval.log` 沿用 L9 的格式，以下是格式示例。

```text
ckpt-10000 [1/24] val12 val_0000 success=0 stage=approach hold=0 fell=True
ckpt-10000 [13/24] train12 case_0000 success=1 stage=delivery hold=30 fell=False
ckpt-10000 val12 autonomous 3/12 (25.00%)
```

- 分组后缀是本次实际选择的局数。按清单顺序编号，断点恢复时也打印已完成的局。每组结果和失败原因分别保留在 `summary.json` 和逐局 JSON 中。
- `stage` 表示已达到的最远物理事件。`approach` 表示未记录右手与瓶子的有效接触，抓空也可能停在此阶段。`grasp` 表示已接触但没有提起 5 cm，`carry` 表示已提起，`delivery` 表示已持瓶到达盒口。`invalid` 表示空轨迹或非有限状态。
- `hold` 是末段连续松手且触底的控制帧数，控制频率为 50 Hz。T2 还要通过碰撞、搬运、容纳和末速等判据，故保持 30 帧仍可能失败。`fell` 对应原有 `standing` 失败，骨盆高度不超过 0.34 m 或直立分量不超过 0.4 时立即触发。L9 则要求连续 10 帧异常。对齐日志不改变物理判据。
- 新逐局文件的 `baseline` 汇总上述字段。`metrics` 记录首次高度或倾角越界、碰桌、脚间碰撞及右手接触的零基帧号，未发生的事件为 `null`。每个 `queries` 条目的 `forecast_max_abs_z49_z50` 是完整预测块的两维归一化绝对峰值，`executed_max_abs_z49_z50` 来自该查询周期内真正送给低层控制器的当前参考姿态，含已锁定的前瞻。它们均为指令数据。用 `start_frame` 对照事件时序，勿将完整预测块的未执行部分当作实测关节姿态。

已评测完的旧检查点可用原目录下的 `inputs.json` 与逐局 JSON 直接打印。以下命令只读，不加载模型、不启动策略推理、不覆写旧评测。在新代码下重新跑同一检查点时，代码摘要会变化，应指定新的 `--output` 目录保留原记录。

```bash
cd "$HOME/Workspace/partymimic_sparse"
PYTHONPATH=src .venv/bin/python tools/eval/eval_t2_vla.py \
    --report-only "$HOME/Workspace/lambda_sparse/outputs/t2_120_sparse5_lora32_30k_fp32/vla_eval/ckpt-10000"
```

### 仓库默认训练配置

- 使用 midtrain 100K 的原始权重，新建 rank 32、alpha 64 的语言 LoRA。冻结视觉塔，训练 merger、动作专家、条件模块与 Sparse5 动作头。语言 LoRA 学习率 3e-5，merger 1e-5，动作专家 1e-4。可训练参数使用 FP32，混合精度 BF16。
- 固定种子 297。单卡微批 8，梯度累积 4 次，全局批量 32。非 RTC，动作空间 id 6，46 维本体与 50×53 动作块。按帧均匀采样，沿用等权 MSE，未加入 L9 恢复数据。
- 120 条完整示范中，118 条共 140,699 帧用于训练。编号 41 和 95 共 2,494 帧用于离线验证。只用训练集拟合归一化。每 1,000 步评估一次离线损失与动作块 MSE，每条验证轨迹抽 8 帧。两条轨迹的离线指标不能代替闭环成功率。
- 每 5,000 步发布一次检查点，直到 30,000 步。训练器同步调用 PartyMimic，结束后继续训练。若评测进程失败或超过两小时，训练继续，日志会出现 `INCOMPLETE`。这类失败不计作物理失败。排查 `$out/vla_eval/ckpt-N/runner.log` 后补评。

## 评测与选模

训练每次固定评测 12 个独立验证布局和 12 个训练内布局，每组在桌面六个横向分区各有两例。验证集用于选模，训练内组只诊断拟合程度。选定检查点后再对 30 个未见布局各跑一次，每个分区五例。所有组的起点固定在 [清单](../manifests/huscale_t2_eval.json) 中，保留原批次重试后的布局编号。下例使用第 20,000 步演示命令，实际根据验证结果选择检查点。训练器和评测推理使用 CUDA。若需要单独补评，运行以下命令，已完成的布局会复用。

```bash
PYTHONPATH="$pm/src" "$pm/.venv/bin/python" -u "$pm/tools/eval/eval_t2_vla.py" \
    --openlambda-root "$PWD" --model "$out/ckpt-20000" --device cuda:0 \
    --groups val,train --limit 12 --output "$out/vla_eval"
cat "$out/vla_eval/ckpt-20000/summary.json"
```

选定权重后运行未见测试。

```bash
PYTHONPATH="$pm/src" "$pm/.venv/bin/python" -u "$pm/tools/eval/eval_t2_vla.py" \
    --openlambda-root "$PWD" --model "$out/ckpt-20000" --device cuda:0 \
    --groups unseen --limit 0 --output "$out/vla_test"
cat "$out/vla_test/ckpt-20000/summary.json"
```

若需独立复跑，请使用新的 `--output` 目录。对照历史 L9 非锁定的 50/15 时添加 `--protocol legacy15`，另选输出目录。仅在需要训练后集中评测时，为训练命令添加 `--no-t2-checkpoint-eval`，离线验证仍会执行。

## 评测协议

默认采用部署分支 L9 的严格 50/25。VLA 工作进程运行在 CUDA 上，推理输入为当前 640×360 第一视角 RGB、46 维本体和数据集中文指令。每次预测 50 帧，执行 25 帧，锁定已消费的 10 帧前瞻和手指指令，做含端点的 4 帧过渡及 FK 投影。ODE 10 步，控制 50 Hz，物理 200 Hz，最长 1,600 拍。保持原生 EGL 渲染，关闭教师修复。CPU ONNX 运行低层 Sparse5 控制器。

[物理判定](../src/partymimic/evokeypoint/t2/metrics.py)要求保持站立、通过脚间与桌盒碰撞检查、右手提瓶并持瓶到盒口、释放后落在盒底并静稳、整个瓶子落在盒内。允许贴壁。默认连续松手落底 30 拍后开始检查能否提前成功，抵达时间上限则按采集时的最后 10 拍稳定条件判断。跌倒提前结束。每组分别记录成功、提起、到盒口、最终在盒内与跌倒的数量。

每个检查点使用自身的 `data_bundle/stats/huscale_t2_sparse5.json`。逐局 JSON 保存 RGB、本体和动作的哈希值，以及物理判定和失败原因。输入、协议或检查点改变时请选新的输出目录。原生渲染重复执行可能产生细微像素差异，单次闭环轨迹不保证逐帧一致。比较检查点时保持布局、种子、硬件及渲染设置一致。

## 检查点评测如何读取资源

1. OpenLambda 训练器发布检查点后调用 `src/openlambda/training/l9_eval.py` 中的 `evaluate_saved_checkpoint(..., task="t2")`。它在同级 `partymimic_sparse` 下启动该仓库的 `.venv/bin/python` 和 [eval_t2_vla.py](../tools/eval/eval_t2_vla.py)，传入检查点路径和 OpenLambda 根目录。训练预检中的 `t2_checkpoint_eval_paths.runtime_root` 应为 PartyMimic 根目录。
2. 与 [L9 评测](../tools/eval/eval_l9_checkpoint.py) 一样，默认从 PartyMimic 仓库读取非 Git 资源。[T2Scene](../src/partymimic/evokeypoint/t2/scene.py) 从 `data/huscale/release-08b3c35` 装配桌、瓶、盒及材质，从 `data/humano_l9` 读取手模型，G1 身体来自原虚拟环境的 mjlab。低层控制器从 `results/humano_a3` 读取 ONNX 与同名 YAML。每次启动在 `runner.log` 打印实际路径。
3. 评测布局固定来自 PartyMimic 的 `manifests/huscale_t2_eval.json`。策略工作进程使用 OpenLambda 虚拟环境和 CUDA，读取当前 `ckpt-N` 权重及其 `data_bundle/stats/huscale_t2_sparse5.json`。无需原始 HuScale 示范或本机试采文件。

仅自定义部署需要设置 `T2_RUNTIME_ROOT`，指向同时包含 `data/` 和 `results/` 的目录。手动评测也可以显式传入 `--runtime-root`。T2 不使用 L9 的路径覆盖。资源清单见 [package_t2_assets.py](../tools/eval/package_t2_assets.py)。部署包不含虚拟环境、midtrain 100K 基座或 L9 检查点。

## 仅更换统计量的 T2 v1 对照训练

已部署原版的服务器只需更新 PartyMimic 的 `remote_deploy` 和 OpenLambda 的 `dev`。使用 OpenLambda 中 `configs/lambda0/posttrain/partymimic_t2/README.md` 的完整命令。该实验在原始 T2 训练和验证清单上使用 T2 与 L9 训练集共同拟合的状态及动作统计。原有数据、场景和控制器可以继续使用。

在上文启动环境中，从 OpenLambda 根目录执行以下命令可单独检查新 bundle。

```bash
.venv/bin/python scripts/t2/prepare_l9norm.py
PYTHONPATH="$pm/src" "$pm/.venv/bin/python" "$pm/tools/eval/eval_t2_vla.py" \
    --openlambda-root "$PWD" --check-bundle "$root/t2_120_l9norm_bundle"
```

检查点评测仍然只运行 T2，沿用原先的布局、种子及推理设置。评测器核对统计来源中的 T2 训练集与 L9 P0、P1a 训练集，拒绝含验证编号的统计清单。评测读取各检查点保存的归一化参数。请保留原检查点及旧评测目录，新实验使用 `outputs/t2_120_l9norm_sparse5_lora32_30k_fp32`。
