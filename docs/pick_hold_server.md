# Pick-and-Hold 服务器部署与预检

沿用 T2 的 PartyMimic 与 OpenLambda 虚拟环境及 `lambda_sparse/lambda0-midtrain-100k/`。评测和训练代码通过 Git 更新，训练数据、仿真资产与可选的离线浏览器依赖各自独立。下面假设两个仓库都配置了对应的上游分支并使用 `~/Workspace` 布局。

## 需要上传的内容

| 项目 | 放置位置 | 用途 |
|---|---|---|
| 本机 `data_vla/pick_and_hold_480/` | `~/Workspace/lambda_sparse/data/pick_and_hold_480/` | 独立传输。保留 `pick_hold_480/` 和 `pick_hold_480_bundle/` 两个同级目录，避免多套一层。后者是训练切分清单和归一化统计 |
| `pick_hold_t2_assets.zip` 及其 `.sha256` | 服务器家目录 | 在原 T2 资产基础上增加苹果、罐、牛奶盒的 15 项文件，附两份 HuScale 许可与声明。瓶子、手、控制器和场景复用 T2 |
| `pick_hold_render_linux_x64.tar.gz` 及其 `.sha256` | 服务器家目录，可选 | Linux x86-64 的 Node.js、Chrome Headless Shell、Playwright Core 及 Three.js。已有可用渲染环境时可跳过 |

## 服务器操作

在原 T2 服务器上更新两份代码，并检查资产。先确认两个分支分别跟踪 `cxr0726/partymimic_sparse` 的 `remote_deploy` 和 `cxr0726/lambda_sparse` 的 `dev`。快进失败时保留现有工作，先核对分支。

```bash
(
set -euo pipefail
cd "$HOME/Workspace/partymimic_sparse"
git switch remote_deploy
git pull --ff-only
git -C ../lambda_sparse switch dev
git -C ../lambda_sparse pull --ff-only
(cd "$HOME" && sha256sum -c pick_hold_t2_assets.zip.sha256)
unzip -nq "$HOME/pick_hold_t2_assets.zip"
sha256sum --quiet -c manifests/pick_hold_assets.sha256
)
```

[资产清单](../manifests/pick_hold_assets.sha256)覆盖 39 项运行资产。解压保留同名旧文件，任何校验失败都应先定位路径或版本差异。缺少原始 T2 资产时，用下文制作的完整 `pick_hold_runtime_assets.zip` 代替增量 ZIP。

服务器没有浏览器环境时，按以下命令装入可选的离线渲染依赖。该包只写入 `tools/deploy/pick_hold_480/` 和 `tools/pick_hold_render/node_modules/`。系统仍需提供 Chrome 依赖的动态库。可用 `ldd tools/deploy/pick_hold_480/runtime/chrome/chrome-headless-shell` 排查缺失项。

```bash
(
set -euo pipefail
cd "$HOME"
sha256sum -c pick_hold_render_linux_x64.tar.gz.sha256
cd "$HOME/Workspace/partymimic_sparse"
tar --skip-old-files -xzf "$HOME/pick_hold_render_linux_x64.tar.gz"
sha256sum --quiet -c tools/deploy/pick_hold_480/files.sha256
)
```

如果自行安装依赖，请准备 Node.js 18 或更高版本、Chrome 或 Chromium，并从 PartyMimic 根目录执行 `npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit --no-fund`。浏览器可执行路径可用 `CHROME_BIN` 指定。参见[在线相机说明](../tools/pick_hold_render/README.md)。

确认训练数据已解压后运行预检。该命令仅核对配置、训练与验证数据、程序前缀和相机，不启动训练。

```bash
cd "$HOME/Workspace/lambda_sparse"
bash scripts/pick_hold/run.sh check
```

应看到 456 个训练源、24 个验证源和 24 个成功加载的评测入口。每个物理源的三种视觉外观都属于同一划分。

## 本机生成独立部署资源

在具备完整资产的 PartyMimic `remote_deploy` 根目录执行。输出目录中使用新文件名，避免覆盖旧版本。去掉 `--from-t2` 即可生成完整 39 项资产包。渲染运行环境可以独立制作，需要已有 npm 缓存、Node 发行包及匹配的 Chrome Headless Shell。

```bash
out=results/pick_hold_server
python3 tools/eval/package_pick_hold_assets.py --from-t2
(cd "$out" && sha256sum pick_hold_t2_assets.zip > pick_hold_t2_assets.zip.sha256)

python3 tools/eval/package_pick_hold_renderer.py \
  --chrome-dir "$out/browser/chromium_headless_shell-1208/chrome-headless-shell-linux64" \
  --out "$out/pick_hold_render_linux_x64.tar.gz"
```

## 自动评测的范围

服务器按原 T2 布局安装时，评测入口会自动找到随包的 Node.js 和 Chrome。默认 `PICK_HOLD_RENDERER=swiftshader` 走无显示器的 CPU 渲染，避免与训练争用显存。NVIDIA Vulkan 可用时可以在预检和训练前统一设置 `PICK_HOLD_RENDERER=nvidia`。后端改变可能带来像素差异，需单独记录评测结果。

- 每次保存完成及恢复训练时，主进程调用 [评测程序](../tools/eval/eval_pick_hold_vla.py)，其他进程等待。读取当前检查点 `data_bundle` 的统计、切分和原始验证前缀的摘要，逐项核对。另一个 OpenLambda 进程加载发布权重，原训练模型仍占用显存。可通过 `PICK_HOLD_EVAL_DEVICE` 指定独立可见 GPU。
- 四个物体各 3 近、3 远，共 24 个留出源，固定基准外观种子 0。控制频率 50 Hz。按原布局复位，执行归档的程序补步及驻稳前缀，近距只执行 20 拍起势。入口不重置 S0 历史，保留已预读的 10 拍，再用 4 拍混合。入口包截止在首次伸手前 18 拍，没有教师抓取动作。
- 每次查询从**当拍执行前**的物理状态渲染 640×360 RGB，模型只接收图像、指令和实测 46 维本体。输出 50×53，每 25 拍重规划，执行前检查全身 IK 与锁定前瞻。接管后最多 400 拍。评测衡量给定程序到站后的局部操作能力，未评测自由导航、完全在线的 S2 决策或独立检测何时交接。
- 物体碰撞几何最低点离桌至少 5 cm。每拍的 4 个物理子步中至少一次同时满足右手拇指与食指或中指各超过 0.1 N，其他外部支撑始终低于 0.05 N。连续保持 100 拍，最近 100 拍腕系滑移 P90 ≤15 mm，末 50 拍世界坐标漂移 <10 mm。身体碰桌达到 0.05 N、骨盆上轴竖直分量 ≤0.70 或骨盆高度 <45 cm 时提前结束。教师候选筛选另含命令速度、预推移和四向容错等条件。
- 原始教师在 24 例中全部达标，接管后首次达标需要 250–286 拍。比训练掩码结束多 9–26 拍。对应示范尾部是相同的保持指令。闭环评测仍由模型连续预测，不冻结末帧。此正对照只检验时序和测量口径。

训练配置见 OpenLambda 的 `configs/lambda0/posttrain/partymimic_pick_hold/README.md`。在 `lambda_sparse` 目录下用 `bash scripts/pick_hold/run.sh train` 启动，`bash scripts/pick_hold/run.sh resume` 续训。每 5,000 步的评测写入 `outputs/pick_hold_480_sparse5_lora32_30k_fp32/vla_eval/ckpt-<步数>/summary.json`，分别报告总体、每种物体、远近及各交叉组。每例另记查询图像和动作摘要、左手输入与右踝动作峰值。评测出错时训练继续，检查 `vla_eval/eval.log` 与 `runner.log` 后可运行 `bash scripts/pick_hold/run.sh eval outputs/pick_hold_480_sparse5_lora32_30k_fp32/ckpt-5000` 补齐缺失布局。输入、评测器或权重摘要变化时使用单独的 `--output` 目录。
