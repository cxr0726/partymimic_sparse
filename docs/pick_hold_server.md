# Pick-and-Hold 离线部署与预检

服务器沿用 T2 的 `~/Workspace/partymimic_sparse/.venv`、`~/Workspace/lambda_sparse/.venv` 和 `~/Workspace/lambda_sparse/lambda0-midtrain-100k/`。部署包包含两条分支的 Git 历史、四种物体和手部资产、Sparse5 ONNX 与 YAML、Node.js、Three.js、Playwright Core、Chrome Headless Shell，以及训练和评测数据。Python 环境、系统动态库和初始模型权重沿用服务器已有安装。

## 制作离线包

在本机 PartyMimic 的 `remote_deploy` 检出目录执行。先提交需要部署的 PartyMimic 和 OpenLambda 改动。打包器从 Git 的 `remote_deploy` 和 `dev` 分支读取代码，未提交的改动不会进入 Git bundle。JS 依赖按已提交的锁文件在临时目录中离线安装。首次在新机器上打包，需要先运行一次 `npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit --no-fund` 填充 npm 缓存。

```bash
source_pm="$HOME/workspace/PartyMimic"
python3 tools/eval/package_pick_hold_server.py \
    --data-root "$source_pm/data_vla/pick_and_hold_480" \
    --openlambda-root "$HOME/workspace/openlambda" \
    --chrome-dir "$source_pm/results/pick_hold_server/browser/chromium_headless_shell-1208/chrome-headless-shell-linux64" \
    --out "$source_pm/results/pick_hold_server/pick_hold_480.tar"
```

打包机使用 Linux x86-64、官方发行的 Node.js 及同一安装前缀下的 `LICENSE`。命令打印两个分支的提交号并生成 `pick_hold_480.tar` 和 `pick_hold_480.tar.sha256`，若文件已存在则停止。将这两个文件一起放到服务器的家目录。

## 在服务器校验、解压与更新

在已有两个 Git 仓库的服务器执行。先确认当前工作区可以安全切换分支。命令保留同名旧文件，再用包内校验清单检查内容。一旦发现不一致，先核对报错文件，避免覆盖已有数据或在错误版本上启动。

```bash
(
set -euo pipefail
cd "$HOME"
sha256sum -c pick_hold_480.tar.sha256
cd "$HOME/Workspace"
tar --skip-old-files -xf "$HOME/pick_hold_480.tar"
pkg="$PWD/partymimic_sparse/tools/deploy/pick_hold_480"
sha256sum --quiet -c "$pkg/files.sha256"

git -C partymimic_sparse bundle verify "$pkg/partymimic.bundle"
git -C lambda_sparse bundle verify "$pkg/openlambda.bundle"
git -C partymimic_sparse switch remote_deploy
git -C partymimic_sparse pull --ff-only "$pkg/partymimic.bundle" remote_deploy
git -C lambda_sparse switch dev
git -C lambda_sparse pull --ff-only "$pkg/openlambda.bundle" dev
git -C partymimic_sparse rev-parse HEAD
git -C lambda_sparse rev-parse HEAD
)
```

将两行提交号与打包时记录的提交号对照。快进更新遇到分支分叉会停止。清单路径均相对 `~/Workspace`，包含两个 Git bundle 与全部单独部署的普通文件。已提交的源码与桌面贴图随 Git 更新。两份数据目录在 `lambda_sparse/data/pick_and_hold_480/` 下并排存放。

| 目录 | 内容 |
| --- | --- |
| `pick_hold_480/` | 480 条物理轨迹，每条三种外观，共 1,440 个视频、1,440 份 Parquet 和元数据，其中 `meta/eval/` 提供 24 个验证布局的入口状态。 |
| `pick_hold_480_bundle/` | 按物理轨迹划分的 456 条训练集和 24 条验证集，以及统一归一化统计。 |

## 使用现有环境预检

在服务器新终端执行。Node.js 和浏览器直接使用解压后的版本，无需联网安装 npm 依赖。Three.js 的 SwiftShader 后端不需要 X11。Chrome 仍需系统动态库，若启动失败可用 `ldd "$CHROME_BIN"` 检查缺失依赖。建议用普通用户运行。

```bash
(
set -euo pipefail
cd "$HOME/Workspace/lambda_sparse"
pm="$HOME/Workspace/partymimic_sparse"
runtime="$pm/tools/deploy/pick_hold_480/runtime"
export PATH="$runtime:$PATH"
export CHROME_BIN="$runtime/chrome/chrome-headless-shell"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MUJOCO_GL=egl
export PICK_HOLD_PARTYMIMIC_ROOT="$pm" PICK_HOLD_RUNTIME_ROOT="$pm"
export PICK_HOLD_PARTYMIMIC_PYTHON="$pm/.venv/bin/python"
export PICK_HOLD_OPENLAMBDA_PYTHON="$PWD/.venv/bin/python"
export PICK_HOLD_DATA_ROOT="$PWD/data/pick_and_hold_480"
node --version
"$CHROME_BIN" --version
bash scripts/pick_hold/run.sh check
)
```

`check` 只做训练配置、数据与评测入口预检，不启动训练。这里的环境变量在子 shell 退出后失效。独立测试相机时可参照 [在线相机说明](../tools/pick_hold_render/README.md)。

## 自动评测的范围

服务器按原 T2 布局安装时，评测入口会自动找到随包的 Node.js 和 Chrome。默认 `PICK_HOLD_RENDERER=swiftshader` 走无显示器的 CPU 渲染，避免与训练争用显存。NVIDIA Vulkan 可用时可以在预检和训练前统一设置 `PICK_HOLD_RENDERER=nvidia`。后端改变可能带来像素差异，需单独记录评测结果。

- 每次保存完成及恢复训练时，主进程调用 [评测程序](../tools/eval/eval_pick_hold_vla.py)，其他进程等待。读取当前检查点 `data_bundle` 的统计、切分和原始验证前缀的摘要，逐项核对。另一个 OpenLambda 进程加载发布权重，原训练模型仍占用显存。可通过 `PICK_HOLD_EVAL_DEVICE` 指定独立可见 GPU。
- 四个物体各 3 近、3 远，共 24 个留出源，固定基准外观种子 0。控制频率 50 Hz。按原布局复位，执行归档的程序补步及驻稳前缀，近距只执行 20 拍起势。入口不重置 S0 历史，保留已预读的 10 拍，再用 4 拍混合。入口包截止在首次伸手前 18 拍，没有教师抓取动作。
- 每次查询从**当拍执行前**的物理状态渲染 640×360 RGB，模型只接收图像、指令和实测 46 维本体。输出 50×53，每 25 拍重规划，执行前检查全身 IK 与锁定前瞻。接管后最多 400 拍。评测衡量给定程序到站后的局部操作能力，未评测自由导航、完全在线的 S2 决策或独立检测何时交接。
- 物体碰撞几何最低点离桌至少 5 cm。每拍的 4 个物理子步中至少一次同时满足右手拇指与食指或中指各超过 0.1 N，其他外部支撑始终低于 0.05 N。连续保持 100 拍，最近 100 拍腕系滑移 P90 ≤15 mm，末 50 拍世界坐标漂移 <10 mm。身体碰桌达到 0.05 N、骨盆上轴竖直分量 ≤0.70 或骨盆高度 <45 cm 时提前结束。教师候选筛选另含命令速度、预推移和四向容错等条件。
- 原始教师在 24 例中全部达标，接管后首次达标需要 250–286 拍。比训练掩码结束多 9–26 拍。对应示范尾部是相同的保持指令。闭环评测仍由模型连续预测，不冻结末帧。此正对照只检验时序和测量口径。

训练配置见 OpenLambda 的 `configs/lambda0/posttrain/partymimic_pick_hold/README.md`。在 `lambda_sparse` 目录下用 `bash scripts/pick_hold/run.sh train` 启动，`bash scripts/pick_hold/run.sh resume` 续训。每 5,000 步的评测写入 `outputs/pick_hold_480_sparse5_lora32_30k_fp32/vla_eval/ckpt-<步数>/summary.json`，分别报告总体、每种物体、远近及各交叉组。每例另记查询图像和动作摘要、左手输入与右踝动作峰值。评测出错时训练继续，检查 `vla_eval/eval.log` 与 `runner.log` 后可运行 `bash scripts/pick_hold/run.sh eval outputs/pick_hold_480_sparse5_lora32_30k_fp32/ckpt-5000` 补齐缺失布局。输入、评测器或权重摘要变化时使用单独的 `--output` 目录。
