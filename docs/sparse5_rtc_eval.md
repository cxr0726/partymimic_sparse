# Sparse5 同步与异步 RTC 评估

适用于 PartyMimic `remote_deploy` 和 OpenLambda `dev`。按 OpenLambda 的 `docs/sparse5_training_time_rtc.md` 准备首轮 L-9 训练。旧的非 RTC 配方与训练数据无需修改。

## 协议与时间轴

控制器 50 Hz，每拍读取当前拍和未来 10 拍。动作块固定 H=50。S 为查询间隔，D 为安装延迟预算，L 为安装时最少保留的旧参考数，P=D+L 为发给模型的已知前缀。M 是训练支持的最大 P。B 表示在 P 之后混合多少帧，不消耗新的物理帧。

| 协议 | S | D | L | P | 未来 10 拍中允许改写的最大帧数 |
|---|---:|---:|---:|---:|---:|
| `rtc_sync` 默认 | 25 | 0 | 10 | 10 | 0 |
| `rtc_sync` 高频严格 | 15 | 0 | 10 | 10 | 0 |
| `rtc_sync` 高频短锁 | 15 | 0 | 5 | 5 | 5 |
| `rtc_async` 默认 | 25 | 7 | 10 | 17 | 0 |
| `rtc_async` 短锁 | 20 | 7 | 5 | 12 | 5 |
| `rtc_async` 较高延迟 | 25 | 8 | 10 | 18 | 0 |

- 复位后没有旧计划，冷启动统一用 P=0，返回后再启动控制时钟。P1-A 片段恢复实测状态及跟踪器历史，指令队列仍从空开始。
- 在 q 拍观察，取旧队列 `[q,q+P)` 的 FK 参考及手指，按 q 拍指令骨盆 XY 和实测偏航编码为 53D。不得沿用上一块归一化值。模型返回后用同一锚点解码。实际采用的前缀逐值保留，未承诺部分从 `q+P−1` 的关节解热启动全身 IK。
- 例子取 q=25、D=7、L=10。25–31 拍执行旧队列。31 拍已经读取 31–41。32 拍安装时跳过已执行的 7 拍，保留 32–41，42 拍是新生成的第一行，索引 17。若 L=5，保留 32–36，37–41 允许被新预测改写。短锁只用于部署实验，不能宣称整条轨迹可按一个固定的一维序列无损重放。
- `fixed` 用离散事件模拟固定延迟。`measured` 在查询时仍按预算定 P，用本机实际耗时向上取整到 20 ms 控制拍决定安装时间。早到时多保留旧参考，超预算抛错中止该次评估，防止无提示缩短保护区。端到端计时含相机渲染、本体、IPC、模型、解码与 FK，排除排队等待、驱动器及真实网络。两者都使用同一个仿真线程推进物理，不提供实机并发调度器。
- 关键条件为 `D < S`、`S+D+10 ≤ 50`、`S+P+B ≤ 50` 和 `P ≤ M`。建议 S>P，让本次新生成的动作在下次查询前已有机会真正执行。
- 已训练 RTC 的模型默认 `rtc_sync`。原模型默认 `strict25`。两者都可显式使用 `strict25` 或 `legacy15` 评估无前缀条件 P=0，前者仍保留旧版 10 拍队列和含端点四帧混合，后者沿用历史协议和面板。旧权重不能冒充 RTC 模型。环境变量 `L9_EVAL_PROTOCOL`、`T2_EVAL_PROTOCOL` 会覆盖自动选择，显式 CLI 优先。

## L-9 命令

从 OpenLambda 根目录运行。默认示例使用服务器路径。将 `model` 改为已发布的 RTC 检查点。`--smoke` 每组只跑一个起点，平台验证后去掉。不同参数使用不同输出目录。L-9 RTC18 训练在 10k、20k、30k 保存并调用同步严格 50/25 闭环，另测短锁、延迟和过渡时无需改训练配置。

```bash
pm="$HOME/Workspace/partymimic_sparse"
model="$PWD/outputs/l9_v2_p1a_sparse5_posttrain_lora_r32_fp32_rtc18/ckpt-10000"
dest="$PWD/outputs/l9_rtc18_eval"
export L9_ACTION_BACKEND=combined MUJOCO_GL=egl
export L9_OPENLAMBDA_PYTHON="$PWD/.venv/bin/python"
export PYTHONPATH="$pm/src"
l9=("$pm/.venv/bin/python" "$pm/tools/eval/eval_l9_checkpoint.py"
    --model "$model" --openlambda-root "$PWD" --device cuda:0 --groups val15)
"${l9[@]}" --smoke --protocol rtc_sync --output "$dest/check"
"${l9[@]}" --protocol rtc_sync  --replan-period 25 --lock-buffer 10 --output "$dest/s25_l10"
"${l9[@]}" --protocol rtc_sync  --replan-period 15 --lock-buffer 5 --output "$dest/s15_l5"
"${l9[@]}" --protocol rtc_async --replan-period 25 --sim-delay 7 --lock-buffer 10 --output "$dest/s25_d7_l10"
"${l9[@]}" --protocol rtc_async --replan-period 20 --sim-delay 7 --lock-buffer 5 --output "$dest/s20_d7_l5"
"${l9[@]}" --protocol rtc_async --replan-period 25 --sim-delay 8 --lock-buffer 10 --delay-mode measured --output "$dest/s25_budget8_l10"
```

初次比较只改一个因素。建议固定 S=25 和 B=0，把 L 从 10 调到 7、6、5。验证后再减 S。控制相同 D、L、S，分别传 `--seam-blend 0`、`2`、`4` 做接缝消融。RTC 默认 B=0。B>0 仅混合前缀后的 B 行，在五次平滑曲线内部取样 i/(B+1)，i 从 1 到 B。位置和手指按权重插值，朝向用 SLERP。混合后再做 FK 投影。

T2 使用 `tools/eval/eval_t2_vla.py`、相应 T2 权重及 `--groups val,train --limit 12`，RTC 参数相同。两任务均可用任务名前缀 `L9_RTC_` 或 `T2_RTC_` 配置 `REPLAN_PERIOD`、`SIM_DELAY`、`LOCK_BUFFER`、`SEAM_BLEND`、`ODE_STEPS` 和 `DELAY_MODE`。两侧 worker 共用 `L9_ACTION_BACKEND`。手动独立运行默认 eager，需要加速时如上显式指定 combined。默认 10 步 ODE，其他步数回落到 eager。

## 读报告

- `inputs.json` 固定协议、D、S、L、B、M、后端、代码指纹与权重。`worker.json` 记录启动状态。`queries` 记录每次发起的观测、指令哈希和真实后端，`rtc_audit` 只记实际安装的请求。最后一拍前仍在途的请求不会归到正在执行的块。
- `summary.json` 中的 `rtc_audit` 排除冷启动计算延迟和换块分位数。`prefix_recon_err_m` 检查空间坐标往返。`strict_1d_violations` 计数窗口重叠不一致的接缝，L=10 时必须为零，L<10 时另看 `max_revised_overlap` 是否在允许范围。
- `seam_jump_at_P_m` 对比同一物理时刻的旧预测与新预测，取平滑前数值。`splice_step_m` 衡量投影后相邻两拍的最大位置步长，`splice_second_difference_m` 衡量位置二阶差分。三者都排除未编码的躯干 XYZ。换块前后的预测差与单拍实际下发的位移是两项独立指标。若任务中途终止，规划好的接缝也可能还没执行。
- `prefix_max_abs_z` 监测条件输入的归一化极值。`forecast_max_abs_z49_z50` 包括已锁定行以及未用预测，`executed_max_abs_z49_z50` 只统计实际送到 tracker 的当前拍右踝旋转两个分量。后者按安装时间归属，预览不计入执行量。
- `wall_budget_misses` 记录本机耗时是否超过固定模拟预算。`min_effective_l_buf` 是实际剩余保护长度。迟到的 measured 请求会抛错，不会写成成功安装。`overrun_count` 在正常完成的评估中应为零。

## 2026-12-26 验证范围

OpenLambda 单步实际训练、配对验证、保存后，在 `ep2_full_s301` 上用 combined 检查 4 种模式、实测时延和 2/4 帧混合。两个仅一步的试验分别从原始 midtrain 和既有 LoRA32 30k 初始化。严格模式的重叠窗口均完全相同，固定 L=5 每次最多改写 5 行。采样还没收敛，单步权重不能用于比较投放成功率。非 RTC Run 7 使用相同 16 组输入、相同噪声种子，修改前后 combined 输出逐位相同。

[Training-Time RTC 方法](https://arxiv.org/html/2512.05964#S4)使用承诺前缀条件化。[SIMON 附录 G](https://arxiv.org/pdf/2612.35514#page=33)部署时硬锁 3 拍。[HALO 部署实现](https://github.com/apple-aiml-research/ml-halo/blob/35d8334e9f7dc3e2b7a7737a9a3ec34f170c809f/tracker/deploy_cpp/src/g1/control_loop.cpp#L1299-L1308)关闭跨计划过渡混合，保留计划内重采样。这些做法支持把 B=0 作为起点，实际是否需要平滑仍要比较训练后闭环。

按正式保存回调的环境变量复验，PartyMimic 全套 211 项测试通过。L-9 的 15 个验证布局、50 个训练布局和 25 个放篮后片段全部通过起点与第一视角渲染预检。打印的参数为 S=25、D=0、L=10、B=0、ODE=10。预检不加载策略，任务成功率以后续检查点的闭环报告为准。
