# Pick-and-Hold 离线 Three.js 渲染

适用于单物体场景的苹果、瓶子、易拉罐和牛奶盒。复用同一条实测物理轨迹，输出一个或多个外观版本。它不会修改物理、动作标签或在线评测的默认渲染器。

## 运行

从 PartyMimic 根目录执行。需要项目 Python 环境、本地仿真资产、Node.js、npm 与 Chrome。默认 Chrome 路径是 `/usr/bin/google-chrome`，也可设置 `CHROME_BIN`。在本机验证的组合为 Node 22.23.2、Chrome 156.0.8078.47、Three.js r188、Playwright Core 1.58.2。npm 锁文件固定 JS 库，系统浏览器版本由运行环境提供。

```bash
npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
.venv/bin/python -m partymimic.evokeypoint.pick_hold \
  --seed 291250 --index 0 --out "$work/trial"
.venv/bin/python tools/pick_hold_render/render.py "$work/trial/pick_hold.npz" \
  --out "$work/images" --count 25 --seeds 0 5 10 --masks --audit
```

`--out` 使用新目录，避免混入上次输出。读取同名 JSON 的 `layout`，若不存在则读取同目录的 `report.json`。可通过 `--metadata` 显式指定。源文件必须属于当前编译资产、坐标约定和关节顺序。脚本检查维度、有限值、物体初始位置和旋转，不能自动辨别所有可能的资产版本差异。

- 省略 `--count` 和 `--frames` 会渲染每个控制拍。`--frames 0,48,133` 可按原始索引选帧。文件名为绝对帧号，不因抽样、分批或倒序而重排。
- `--seeds 0 5 10` 表示三套外观，0 为固定基准。每个种子在一整段内固定目标颜色与粗糙度、桌面色调与纹理、地面颜色与铺砖间距、灯光位置、强度和色温。瓶和罐使用原贴图，苹果、纸盒沿用网格且无原生 UV。若指令依赖颜色，需约束色域或同步更新指令。全部示例使用不依赖颜色的物体类别。
- 输出为 `<seed>/rgb/<tick>.png`。按 RGB 解码，保留 640×360 与 sRGB。`--masks` 输出同帧可见目标的黑白掩码，仅供评估。`manifest.json` 记录状态摘要、场景与代码摘要、相机、依赖版本、外观参数及每帧解码后 RGB 的 SHA-256。仅在完整命令成功退出后使用结果。
- `--audit` 另外启动两个全新的浏览器进程，分别倒序和打乱顺序渲染同一批输入，逐帧比较解码后的 RGB 摘要，发现不一致则报错。普通批量任务可以省去这两轮。重复性只在固定资产、状态、代码、版本及图形后端上验证。
- 复现测试可执行 `.venv/bin/python -m unittest discover -s tests -p 'test_pick_hold_render.py'`。浏览器集成测试需要已安装本目录的依赖与系统 Chrome。

## 训练视频

使用系统 FFmpeg 与 ffprobe。先按上文命令得到物理验收通过的 `pick_hold.npz` 和同目录的布局报告。以下命令各自从该轨迹独立渲染，通常选一种运行即可。

```bash
.venv/bin/python tools/pick_hold_render/render.py "$work/trial/pick_hold.npz" \
  --out "$work/train" --seeds 0 5 10 --format h264 --crf 18 --gop 15
.venv/bin/python tools/pick_hold_render/render.py "$work/trial/pick_hold.npz" \
  --out "$work/small" --seeds 0 5 10 --format av1 --crf 28 --gop 15
```

- 默认仍输出 PNG。视频模式要求一个完整的连续轨迹，禁用抽帧参数。每个种子生成独立的 `<seed>/ego.mp4`，保留 640×360，50 帧/秒。第 t 个呈现帧对应 `pre[t]` 和第 t 拍的动作。视频不含动作标签，需关联源物理轨迹或相应的 Parquet。
- 本地批量采集可在视频命令上追加 `--backend nvidia --raw-batches`。前者要求 Chrome 实际选中 NVIDIA，未选中时直接报错。后者将逐帧 RGB24 按批写到临时文件，校验完整字节数后交由 FFmpeg 编码，跳过中间 PNG。它可单独用于默认软件后端，支持 `--audit`，不能与 `--masks` 同用。每种外观需要临时空间 `帧数 × 640 × 360 × 3` 字节，审计会额外保留两轮中间结果。摘要沿用逐帧 PNG 的逻辑键名。
- H.264 使用 libx264 medium，默认 CRF 18、`yuv420p`、最大 GOP 15、最多 3 个 B 帧。可选 `--pix-fmt yuv444p` 保留色彩细节，或 `--bframes 0` 禁用 B 帧。AV1 使用 libaom-av1，默认 CRF 28、`yuv420p`、最大 GOP 15、cpu-used 7、row-mt 1。CRF 数值仅适合在同一编码器和设置下比较。
- 编码前的源 PNG 只保留在本次任务的临时目录，退出后清理。开启 `--audit` 时先比较原始像素，再编码一次。训练数据通常不需 `--masks`，启用时会另外保留逐帧掩码 PNG。单个作业的峰值临时空间与本次外观数量、轨迹长度及审计次数有关。
- 编码后逐帧检查呈现时间戳、总帧数、关键帧间隔和视频格式。仅成功时写入 `manifest.json`。其中 `raw_rgb_sha256` 对应编码前像素，`videos` 对应文件摘要及参数，`sha256` 对应实际保留的 PNG。不要把有损解码像素与源像素做相等断言。训练机安装 OpenLambda 后可以在视频目录上复核文件完整性、顺序帧和随机索引的一致性。

```bash
PYTHONPATH=../openlambda/src ../openlambda/.venv/bin/python \
  tools/pick_hold_render/verify_video.py "$work/train" --samples 32
```

## 批量渲染和断点续作

物理批采器验收一条后，将 `report.json` 和 `pick_hold.npz` 一起发布到 `episodes/<ID>/`。下面的命令在本机 Linux、NVIDIA 和相邻 OpenLambda 环境下边采边渲染。若只需处理已经完成的物理数据，去掉 `--watch`。若只处理一部分，用实际轨迹数替换 480。

```bash
root="$PWD/results/pick_and_hold_480_source"
.venv/bin/python tools/pick_hold_render/batch.py \
  --source "$root/episodes" --out "$root/videos" \
  --workers 2 --watch --expected 480
```

- 只处理已验收的轨迹，核对四向扰动、独立重放、两种分块和动作时序。每条沿用其 `proposal` 中的 `appearance_a/b/c`，包括基准外观 0 和两套随机外观。采用 NVIDIA、原始 RGB 批读与 H.264 medium CRF 18、GOP 15、yuv420p。每条三份视频，均包含完整轨迹。
- `videos/<ID>/` 在三份视频全部通过 FFmpeg 时间戳与格式检查、OpenLambda 顺序读取和随机寻址检查后才出现。每份视频抽取 18 个随机索引，并检查首末帧与首个 GOP 边界，重叠索引只查一次。目录内只保留 `manifest.json` 和三个 `<seed>/ego.mp4`。清单记录物理归档、状态、原始 RGB 与视频摘要。
- 再次执行同一命令会校验已发布结果并跳过完整条目。源文件、视频摘要或验收记录异常时停止，不覆盖原数据。临时浏览器和编码错误会在同一物理输入上重试至多两次。`--watch` 在物理采集提前停止后仍会等待尚缺的数量，可用 Ctrl+C 停止，正在渲染的条目完成或超时后释放临时目录。
- 使用 `--openlambda` 指定含 `.venv/bin/python` 和 `src/openlambda` 的工作区。默认使用相邻的 `../openlambda`。临时 RGB 和浏览器文件默认写入 `/dev/shm` 的独立临时目录，三种外观每 500 拍约需 0.97 GiB 原始帧空间，另需浏览器及场景内存。可用 `--scratch` 指向其他有足够空间的目录。可用内存低于 4 GiB 时，监视模式暂缓开启下一条。

## 离线抓取参数

原地抓取支持 `--approach-range 0.9 1.15` 或 `--approach-scale 1.10`。前者按 seed 和 index 复现采样，后者固定为原时长的 1.10 倍。只调整到预抓位的第一段时长，重新求 IK 和复验，保留各自贴合、手指闭合和提起的节奏。

`--require-all` 要求四向扰动全部通过。默认优先满足原包覆和掌距排序，遇到首个四向全过的候选即停止。`--robust` 和 `--balanced` 两种可选排序都会完成所有合格候选的四方向测试，先最大化通过数。前者再最小化最坏推移，后者再最小化推移、滑移和掌距占各自验收上限的最大比例。

可在 `--balanced --require-all` 上追加 `--repair-side`，或在 Python 的 `pick_hold.replay.search` 传入 `repair_side=True`。默认关闭。原瓶子轨迹在最终贴掌之前碰撞且基础验收失败时，按第一次接触的时刻生成向后和向上的绕行候选，重新求手臂 IK。瓶子或牛奶盒的获选抓姿只有一侧扰动失效时，从同一抓姿向反方向小幅平移，牛奶盒还会尝试绕抓腔中心旋转。新候选须重新过基础验收和四向扰动，找到第一个四向全过的修正即停止。最终仍从原始状态做独立复验。补步命令、合指时刻和手指命令不随此选项改变。控制器预看未来动作，手臂指令变化可能提前影响实测状态。该搜索使用离线仿真接触和物体状态，只用于生成示范。

可按物体设置 `--max-cavity-m`、`--max-attitude-deg`、`--max-relative-m-s`、`--max-shift-m`。仅使用上限时会筛掉未通过的候选。再传 `--close-window 6` 则在原时刻未通过门槛时，用开手物理回放寻找前后各 6 拍内距离原时刻最近的可行时刻。只移动合指命令，重新执行与复验。默认无额外门槛、时移窗口为零。这是离线示范生成选项，依赖仿真真值。

```bash
.venv/bin/python -m partymimic.evokeypoint.pick_hold --seed 291250 --index 0 \
  --balanced --require-all --approach-range 0.9 1.15 --out "$work/strict"
.venv/bin/python -m partymimic.evokeypoint.pick_hold.layouts --per-asset 120 \
  --seed 20261230 --out "$work/proposals.csv"
```

第二个命令仅生成近远混合布局清单。清单的行号与原地抓取的 `--index` 分属不同采样器。远端样本要经过程序补步、到站复核和从初始状态连续进行的物理验收。

## 场景和时序

借鉴 [POINSOT §III-C3 的场景重建与重渲染](https://arxiv.org/html/2612.42774#S3.SS3.SSS3)。每帧只将 `pre[t]` 写入独立的 `MjData`，调用 `mj_fwdPosition`，导出各可见网格的世界变换以及 `ego` 的位置和旋转。相机和机器人来自同一个动作前时刻。既不调用 `mj_step`，也不使用期望腕姿、IK 参考或执行后的下一拍。物体自由运动，包括抓取中的滑移，按记录状态还原。

使用编译后的网格顶点和变换，去掉重复的碰撞模型。世界保持 Z 轴向上，相机局部沿 −Z 看、+Y 向上。焦距、宽高比、近远裁剪面取自现有仿真相机。当前仅处理这四种资产的对齐网格索引。桌面使用真实包围盒，地面固定在世界坐标中，显示为边长 60 m 的平面。

Chrome 进程使用独立临时上下文，默认使用 SwiftShader 软件 WebGL2。关闭 MSAA 和抖色，禁用浏览器页面外部网络请求，仅加载当前的本地场景、纹理和模块。没有时间累积、逐帧随机噪声或外部资源依赖。切换后端或驱动后要重新审计，不能假设跨设备的原始像素完全一致。

## 数据与评测

同一物理轨迹的所有外观应放在同一训练或验证分组里。先划分资产、布局和母轨迹，再扩充外观。训练时使用与在线控制一致的图像处理和颜色通道。保留物理源和外观种子，避免对有损视频再次编码。

本版保留现有针孔头部相机。尚未引入论文中的立方体贴图重投影、镜头畸变、腕部鱼眼、标定偏移或硬件延迟。物理尺寸、质量、摩擦或可交互家具位置变化应重新执行抓取和物理验收。神经网络闭环重复运行还取决于初始状态、采样种子、数值精度、动作历史和调度。
