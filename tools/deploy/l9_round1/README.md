# L-9 恢复训练与严格 50/25 闭环

此目录包含 OpenLambda `dev` 的训练代码和 PartyMimic `speed-up` 的仿真代码、运行资产、独立评估入口。复用服务器现有的训练和仿真虚拟环境，启动脚本只在子进程使用包内的代码。不需要切换分支、覆盖仓库文件或同步整个 results。不要把本地的绝对软链接、虚拟环境复制到服务器。

在采集机的 PartyMimic 根目录执行 `bash tools/deploy/l9_round1/build.sh` 可以重建运行包。默认读取同级 openlambda 仓库和本仓库的 data_vla/l9_v2_new。两个仓库均应已提交当前改动，且本机需具备运行资产和 P1-A 快照。可将新输出目录作为第一个参数传入。

训练沿用 30k 的有效动作标量等权 MSE，两份配置都明确设置 `sparse5_block_weights=false`。教师段、手指事件和交还窗权重只改变抽取起点的概率，不改变动作通道的损失。训练加载已合并旧 LoRA 的完整 30k，新增 rank 32 的零增量 LoRA，保留原动作头，重建优化器。

## 服务器目录

原 30k 记录的项目根为 `/home/jaka/Workspace/lambda_sparse`。假设它已经包含旧数据和原权重。把本地真实目录 `PartyMimic/data_vla/l9_v2_new/l9_recovery_round1` 完整上传到现有数据根，和下列另两组并列。必须含 data、videos、train、validation、stats、meta 和 manifest.json。三组数据通过同一个数据根引用。保持 30k 的 data_bundle 及其原归一化统计量不变。正式使用的 70/30 采样计划保存在新包 manifest.json。无需额外复制旧的 l9_v2_p1a_stage3_bundle。

```text
Workspace/
  PartyMimic/.venv/bin/python
  lambda_sparse/
    .venv/bin/python
    L9Round1/
    outputs/l9_v2_p1a_sparse5_posttrain_lora_r32/ckpt-30000/
    data/l9_v2_new/
      l9_v2/
      l9_v2_p1a/
      l9_recovery_round1/
```

将 L9Round1.tar.gz 及校验文件上传到项目根目录。用空的新目录解包。下列命令在同一个终端执行。如果服务器沿用原环境，无需重新安装。若未配仿真环境，进入 L9Round1 后运行 `uv sync --frozen --extra humano-a3 --python 3.12`，再回到项目根目录。需要可用的 NVIDIA 驱动与 EGL。训练沿用支持 FLA 的 OpenLambda 环境。

```bash
cd /home/jaka/Workspace/lambda_sparse
sha256sum -c L9Round1.tar.gz.sha256
tar -xzf L9Round1.tar.gz
export CUDA_VISIBLE_DEVICES=0
export STEPS=5000 BATCH_SIZE=2
bash L9Round1/run.sh check
bash L9Round1/run.sh smoke
# 可选，补齐相同协议下的原始 30k 对照
bash L9Round1/run.sh base
# 训练从新输出目录开始
bash L9Round1/run.sh train
```

`check` 会先校验恢复数据的 112 个文件，再检查训练参数、旧统计量和 197+50 的合法起点，并实际构建每个入选场景、恢复 P1-A 快照和渲染第一视角。首次 check 应在本轮输出目录为空时进行。smoke 每组只跑第一例，结果单独保存。base 在新输出目录同级的后缀为 `_base` 的目录保存。主训练每 500 步做离线验证，每 1,000 步保存一次并暂停训练，同步跑严格 50/25，无任何教师修复。评估进程会另载一份策略，请给 CUDA 推理、EGL 和缓存留足显存。评估失败或两小时超时会记 INCOMPLETE 并继续训练，查看对应 runner.log。

## 选择配置与评估

- 建议先做 5k。若一开始就决定以 10k 为上限，先设 `export STEPS=10000` 再重复 check、smoke、train。两套余弦日程、输出相互独立。中断续训时用相同设置运行 `bash L9Round1/run.sh resume`。不要把已跑完的 5k 直接当作新一轮的初始策略。
- 单卡默认 2 × 16 累积，总批量 32。若显存允许，可在检查和训练前均设置 `export BATCH_SIZE=8`，变成 8 × 4。旧训练用过后者，须另预留闭环评估空间。每次保存都会写完整模型和 training_state，不自动删除旧档。
- 默认分组 `val15,train50,p1a25`。train50、p1a25 继承旧版 297 抽样的 50 个全程及 25 个片段。它们衡量训练集拟合，分开报告。val15 用于挑选检查点。另留 unseen20 作最终复测。若训练期间仅看验证集，先设 `export L9_GROUPS=val15`。每次评估沿用相同组、顺序和种子。切换评估组时换一个输出目录。主指标为无摔倒且同时满足放篮、入篮连续 10 拍，另列末帧仍满足 10 拍的数量。片段从存档状态和控制器历史开始，命令队列为空。未使用教师标签。
- 观测和指令都是 50 Hz。每次生成 50 帧，执行 25 帧，保护前瞻 10 帧，过渡 4 帧，投影新参考，ODE 10 步。训练用非 RTC 标签，执行周期由评估端设置。严禁跨协议直接比较新旧得分。
- 选择检查点时优先看验证布局的自主修复和原成功布局退化，再复核按阶段的成功和末态。10k 预算不保证比 5k 更好。最终对所选 checkpoint 与 30k 基座分别执行 final，勿用最终复测集反复调参。

```bash
out="outputs/l9_recovery_round1_lora32_${STEPS:-5000}_strict25"
tail -F "$out/vla_eval/eval.log"
# 示例只展示 3000 步，请换成实际挑选的步骤
cat "$out/vla_eval/ckpt-3000/summary.json"
bash L9Round1/run.sh eval "$out/ckpt-3000"
bash L9Round1/run.sh final "$out/ckpt-3000"
```

默认优先搜索 `outputs/l9_v2_p1a_sparse5_posttrain_lora_r32/ckpt-30000`，其次目录名为 `lora32` 的版本。可以传绝对路径环境变量 L9_BASE_CKPT、L9_TRAIN_DATA、L9_ROUND_OUTPUT、L9_OPENLAMBDA_PYTHON、L9_PARTYMIMIC_PYTHON。多卡机器如果为评估留一张可见的独立卡，可设置 L9_EVAL_DEVICE，渲染按物理 EGL 枚举设置 MUJOCO_EGL_DEVICE_ID。只有一张可见卡时保留默认。不要把代理模型、旧评估入口或新的 stats 放入本轮权重目录。


## 复验注意事项

运行时固定布局、噪声种子与 PYTHONHASHSEED。每个案例 JSON 的 queries 保存每块的观测图像、本体和指令 SHA-256，可以定位首次差异。GPU 推理和实时渲染具有数值敏感性。若两个检查点仅差一个成功案例，应换独立输出目录复测，同时检查按布局的成败变化。默认不会自动对 WiSE-FT 进行参数融合，也不会执行额外教师修复。

在服务器仅保留旧版两组训练数据时，从本地传入约 1 GiB 的恢复目录即可。若没有旧版训练环境，需要先另行安装原 OpenLambda 环境。原环境启用了 flash-linear-attention，模型权重、数据目录与两个 Python 环境均未包含在压缩包内。此包已包含运行闭环所需的仿真资源、贴图、控制器和片段快照。
