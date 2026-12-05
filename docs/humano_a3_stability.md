# HUMANO A-3 稳定性实验

控制器固定为 `ckpt_200000.pt` 导出的 sparse5 ONNX。机器人使用 mjlab G1 身体、HUMANO 双侧 Dex3 和真实的盒、桌、桶接触。源示范的几何回放逐帧载入 HUMANO 记录的机器人和物体状态，调用 `mj_forward` 核对姿态和接触。以下执行实验则在 50 Hz 更新 ONNX 和双手命令，由 200 Hz MuJoCo 积分得到下一帧。结果文件以 `results/humano_a3/` 为根目录。

## 首次偏离和任务失败

三条**旧版首次执行**与各自原始示范按零起点、50 Hz 对齐。定义可复查的偏离时刻为连续五帧误差超过 5 cm 的第一帧。骨盆取世界系 XY，右腕取世界系 XYZ。这里的误差基准是源示范，12 mm 任务验收使用的是规划的接触目标。

| 示范 | 骨盆 / 右腕偏离帧 | 闭手时骨盆误差 / IK 后腕修正 / 实际腕误差 | 对象接触和后果 |
|---|---|---|---|
| 000000 | 95 / 102 | 14.5 / 15.4 / 8.0 cm | 第 148 帧左手中指碰盒，3.95 N。第 176 帧盒子已移动超过 2.5 cm，第 181 帧才保存回滚状态。第 261 帧闭手，整次右手都未触盒。末轮补偿在第 282 帧触发失衡阈值 |
| 000001 | 90 / 96 | 5.9 / 6.5 / 1.1 cm | 第 304 帧闭手，第 309 帧右手拇指与中指建立接触。抓起、搬运、入桶均通过 |
| 000002 | 93 / 103 | 13.6 / 19.4 / 35.3 cm | 第 272 帧右手中指以 21.66 N 撞盒，第 283 帧才闭手，第 294 帧盒子已触桶。首次执行没有完成抓起搬运，第 519 帧失衡。末轮补偿失衡提前到第 412 帧 |

三条最早都出现了骨盆漂移，包括最终成功的 000001。区分成败的第一个接触事件，是手指相对盒子的位置和时机。旧版直接在 IK 输出的右腕 XYZ 上加世界系误差，失败两条末轮在闭手帧分别加到 34.6 和 33.1 cm，腕部相对示范的误差反而达到 46.3 和 53.0 cm。对 000000，在已经移动的盒子上恢复状态，也无法靠修正右腕撤销此前的左手碰撞。[逐帧 CSV、首次与末次执行的测量](../results/humano_a3/stability/diagnostics/) · [源示范与执行曲线](../results/humano_a3/stability/diagnostics/source_vs_rollout.png)

## 1–3 秒侧倾从哪里来

只更换喂给同一个 ONNX 的参考，在同一 A-3 场景、同一初态执行。下表是**实际执行的骨盆 roll 峰峰值**，各列单位为度。新版解析接近步态会改变接近轨迹，因此最后一列衡量执行晃动幅度。

| 示范 | 直跟源示范 FK | 直跟提纯轨迹 | 旧名义全身 IK | 旧 IK 加外层反馈 | 新版完整执行 |
|---|---:|---:|---:|---:|---:|
| 000000 | 8.06 | 7.96 | 9.44 | 13.88 | 2.43 |
| 000001 | 8.37 | 8.01 | 12.83 | 14.10 | 4.15 |
| 000002 | 10.81 | 10.52 | 11.89 | 13.34 | 1.54 |

000001 的源示范自身为 7.93°。在旧完整执行中只取消单支撑时的准静态质心投影约束，保留原支撑足目标及骨盆反馈增益，14.10° 降至 8.21°，roll 角速度 RMS 从 20.03 降至 10.30°/s，接近源示范的 10.09°/s。右腕反馈此时权重为零。旧约束在摆脚时要求质心回到单脚足印，骨盆侧向修正过强；横向世界坐标行程从 33.60 cm 降至 19.70 cm，源示范为 19.26 cm。单独把任务的足底滑动摩擦系数从 0.6 调到训练评估的 1.0，旧执行仍有约 13.7°。[参考对照](../results/humano_a3/stability/tracker/a3_approach.json) · [包含原反馈的单变量实验](../results/humano_a3/stability/diagnostics/comparison.json)

同一 ONNX 另外直接播放了训练动作库中的放松直走、向左转弯停步、单手负重步态。原始 G1、任务版 G1＋Dex3、只改变脚底摩擦的 Dex3 三种模型共九次，均跑完全段且满足训练的高度和倾斜终止判据。以 1–3 秒为例，直走源动作自身侧倾 18.58°，原始 G1 执行 18.95°，Dex3 执行 18.16°；转弯片段此时尚近乎静止，三者分别为 0.074°、0.051°、0.041°。对执行中抽样的真实状态，部署本体观测与训练实现最大差小于 1e-6，同一状态的 ONNX 与 PyTorch 原始动作最大差 1.91e-5。该对照用 CPU MuJoCo、无噪声、无额外动作时延。三条动作的原始 G1 终点仍有 6.4–31.8 cm 的水平漂移，涉及接触时仍需世界系反馈。[播放视频与完整报告](../results/humano_a3/stability/tracker/)

## 为什么旧版第 795 帧才松手

原始 000001 的开手命令在第 795 帧，即 15.90 秒。旧采集器照这个事件给右 Dex3 发命令。10.00–15.90 秒，机器人在继续跟踪示范的腕部下降和调整，实测右腕高度从 0.628 m 降到 0.453 m。旧轨迹第 390 帧就已持盒到桶口区域。保存完全相同的物理状态和策略历史，只在候选帧提前开手，身体策略继续闭环运行。在 7.80、9.80、10.30 秒开手可稳定落桶，恰在 10.00 秒开手反而飞出桶。那一帧盒子仍有约 0.71 m/s 的水平速度，10.30 秒时约为 0.02 m/s。单帧画面中盒子在桶口上方只说明位置允许投放。[旧轨迹的分叉试验](../results/humano_a3/stability/diagnostics/early_release.json)

新版在已抓起、仍持物、位于桶口区域、接触目标误差达标时试投。000001 的候选 388 失败，393 成功。因此收录在 7.86 秒松手，并保留随后一秒实际动力学。该选择是离线数据引擎的仿真分叉，使用任务真值，部署端的实时视觉投放仍需单独评测。[三路同钟视频](../results/humano_a3/stability/diagnostics/episode_000001_source_old_optimized.mp4) · [9.80、10.00、10.30 秒释放分叉慢放](../results/humano_a3/stability/diagnostics/episode_000001_release_forks.mp4)

## 新版验收

| 示范 | 源开手时间 → 验证通过的开手时间 | 抓取 / 释放时实际腕部误差 | 实际最高抬升 |
|---|---|---|---|
| 000000 | 10.66 → 9.00 s | 10.02 / 11.90 mm | 8.66 cm |
| 000001 | 15.90 → 7.86 s | 7.28 / 7.63 mm | 8.69 cm |
| 000002 | 13.24 → 7.62 s | 9.35 / 7.46 mm | 8.48 cm |

三个原始场景均在首轮腕部解算后通过，释放时仍分别测试了 2、2、5 个物理分支。相同 000001 扰动种子 0–4 的收录数由 2/5 提高到 5/5，其中 0 和 4 各用了一次腕部回滚。冻结参数后，种子 20–28 轮流作用于三条静态技能，9/9 通过。两组均有实际分母。牛奶盒与桶的 XY 扰动各为 ±1.8 cm、起点各为 ±1.2 cm，另有非接触路径和阶段时长扰动。这些数字覆盖同一场景和三个示范内的局部变化。[同种子清单](../results/humano_a3/stability/footsteps/augmentation/manifest.json) · [额外种子逐次验收](../results/humano_a3/stability/footsteps/heldout/verification.json)

训练清单含三个原始场景和五个同种子增广，共 3,560 帧头部 RGB 和 3,560 个身体/双手动作。用训练端 `MotionLib.goal` 重算全窗口 510 维目标，最大绝对差 4.18e-7 以内。三条原始场景逐窗口的 FK 位置重算误差为零，姿态误差约 1e-7 rad，29 关节均在角度和速度范围内。持续支撑的脚在单个 200 ms 参考窗口中的水平位移最高约 2.6 cm，原因是未来骨盆导航修正也会移动足部的世界目标。FK 证明有对应全身配置；接触、站立、入桶依赖实际动力学重放验证。[训练清单](../results/humano_a3/stability/footsteps/dataset.json) · [关节速度与支撑脚位移](../results/humano_a3/stability/footsteps/reference_audit.json)

## 与蓝图及三篇论文的对应关系

- **蓝图的 S1 路线**。原始轨只用于离线提纯。在线生成读取对象坐标系下的静态技能，执行 50 Hz 全身 IK、FK 转 51 维 sparse5、冻结 PartyMimic 跟踪和双手控制，最后做物理回滚和确定性验收。当前每条示范保有自己的站位，近桌接近已用解析步态重建，搬运段仍按对应示范关键帧展开。随机化范围针对这张桌和这个桶。跨任务共享的技能库、任意平面路径和障碍导航属于更大的蓝图范围。
- **HITCH** 将足步生成和受关节角、速度、自碰撞约束的全身 IK 组合，再交给跟踪器。旧版直接展开示范足踝轨迹；本版在单桌接近段根据目标站位生成四个交替摆脚相位，用线性倒立摆预览骨盆运动。这里独立实现了 MuJoCo Jacobian 和 OSQP 求解，未直接移植 HITCH 的 walking 或 mink 代码。步态参考由规划器给出，关节动作始终由同一个已训练 sparse5 产生。[HITCH §III-B](https://arxiv.org/html/2611.08039v1)
- **HuScale** 的操作参考从对象关键帧和机器人实测状态做在线全身 IK，导航使用 A* 和 SONIC locomotion prior。本版借鉴其实测反馈和全身协调，在名义配置附近分配右腕补偿，从改好的全身配置重新 FK，所有发出的参考都保留配置可复核。技能锚点来自 HUMANO 示范提纯，反馈使用仿真定位。[HuScale](https://arxiv.org/html/2611.36260v1)
- **RoboHome** 的附录给出带世界坐标终点的手部路径、实测末端误差、回滚重试和确定性重放。本版沿用这条误差校正链，并额外在持物到桶口后做提前释放的物理分叉。通过的分支用于离线生成数据。三条示范上的腕部补偿与释放选择均未改动网络权重。[RoboHome 附录 B](https://arxiv.org/html/2611.37700v1)

## 复现实验

环境和静态技能准备见[运行指南](humano_a3.md)。下面从仓库根目录运行，采集器与批处理的输出目录必须是新目录。旧失败轨若要重建首次执行，使用 `--planner legacy --release-mode recorded --rounds 0`，拒收退出码是 2，`rejected.npz` 保留完整物理状态。

```bash
source .venv/bin/activate
export MUJOCO_GL=egl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN=results/humano_a3
python tools/a3_tracker_control.py --video --a3-runs "$RUN/validated/nominal" \
  --out "$RUN/recheck_tracker"
python tools/data/diagnose_humano_a3.py --early-open --gait-ablation \
  --comparison-run "$RUN/stability/footsteps/nominal/episode_000001" \
  --out "$RUN/recheck_diagnostics"
python tools/data/diagnose_humano_a3.py --release-video-only --out "$RUN/recheck_diagnostics"
python -m partymimic.evokeypoint.batch --skills data/humano_a3/skills/episode_*.json \
  --seed 20 --target 9 --max-attempts 9 --out "$RUN/recheck_seeds_20_28"
```
