# Pick-and-Hold 服务器部署与预检

沿用 T2 的 PartyMimic 与 OpenLambda 虚拟环境及 `lambda_sparse/lambda0-midtrain-100k/`。评测和训练代码通过 Git 更新，训练数据、仿真资产与可选的离线浏览器依赖各自独立。下面假设两个仓库都配置了对应的上游分支并使用 `~/Workspace` 布局。

## 需要上传的内容

| 项目 | 放置位置 | 用途 |
|---|---|---|
| 本机 `data_vla/pick_and_hold_480/` | `~/Workspace/lambda_sparse/data/pick_and_hold_480/` | 独立传输。保留 `pick_hold_480/` 和 `pick_hold_480_bundle/` 两个同级目录，避免多套一层。后者是训练切分清单和归一化统计 |
| `pick_hold_t2_assets.zip` 及其 `.sha256` | 服务器家目录 | 在原 T2 资产基础上增加苹果、罐、牛奶盒的 15 项文件，附两份 HuScale 许可与声明。瓶子、手、控制器和场景复用 T2 |
| `pick_hold_render_linux_x64.tar.gz` 及其 `.sha256` | 服务器家目录，可选 | Linux x86-64 的 Node.js、Chrome Headless Shell、Playwright Core 及 Three.js。已有可用渲染环境时可跳过 |

### 已有原版 480 条数据时的增量更新

新训练包从第 0 拍开始监督。原有 1,440 段视频、任务文本、控制器、资产和渲染依赖均可沿用。只更新 `pick_hold_480/data/`、`pick_hold_480/meta/{info.json,episodes.jsonl,normalization_audit.json}` 和整个 `pick_hold_480_bundle/`。只换归一化文件会使采样索引和标签掩码不一致。旧 `meta/eval/` 不再被读取。50 条独立布局随本仓库的 [评测清单](../manifests/pick_hold_eval.json) 拉取。

本机 `results/pick_hold_reset0/` 中的 `pick_hold_reset0_labels.tar.xz` 与 `.sha256` 可用于更新已有数据。将二者传到服务器家目录，在已有数据没有被训练任务使用时执行。没有旧数据的服务器直接使用上表中的完整新目录。

```bash
(
set -euo pipefail
cd "$HOME"
sha256sum -c pick_hold_reset0_labels.tar.xz.sha256
data="$HOME/Workspace/lambda_sparse/data/pick_and_hold_480"
test -f "$data/pick_hold_480/meta/tasks.jsonl"
test -d "$data/pick_hold_480/videos"
tar -xJf pick_hold_reset0_labels.tar.xz -C "$data"
)
```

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

应看到 456 个训练源、24 个离线验证源、50 个独立评测初态和 `policy_start_tick=0`。每个物理源的三种视觉外观都属于同一划分。三库仅使用训练源共同标定，右踝 R[2,0] 的动作归一化半宽增至 4 倍。旧版 +20 统计和旧输出目录均不可混用。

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

- 每次保存完成及恢复训练时，主进程调用 [评测程序](../tools/eval/eval_pick_hold_vla.py)，其他进程等待。读取当前检查点 `data_bundle` 并核对统计、切分以及评测布局的独立性。另一 OpenLambda 进程加载发布权重，原训练模型仍占用显存。可通过 `PICK_HOLD_EVAL_DEVICE` 指定独立可见 GPU。
- 评测清单共 50 个新布局，与 480 个训练及离线验证源无重合。近距 21–25 cm，远距 25–60 cm，各 25 个。每组每物体 6 或 7 个。固定基准外观种子 0。初态使用采集时的 READY 姿态，时间为零，S0 控制历史和前瞻为空，无程序补步、驻稳、目标落点或教师动作输入。
- 第 0 拍即查询 VLA，模型依据实时 Three.js 640×360 头部 RGB、指令和实测 46 维本体自行补步、抓取、提起和保持。输出 50×53，每 25 拍重规划，执行前做全身 IK 和前瞻衔接。时限 650 拍，按 50 Hz 为 13 秒仿真时间，最多查询 26 次。
- 物体碰撞几何最低点离桌至少 5 cm。每拍的 4 个物理子步中至少一次同时满足右手拇指与食指或中指各超过 0.1 N，其他外部支撑始终低于 0.05 N。连续保持 100 拍，最近 100 拍腕系滑移 P90 ≤15 mm，末 50 拍世界坐标漂移 <10 mm。身体碰桌达到 0.05 N、骨盆上轴竖直分量 ≤0.70 或骨盆高度 <45 cm 时提前结束。教师候选筛选另含命令速度、预推移和四向容错等条件。
- 每例记录起始、最近与结束时的骨盆距桌沿、最大前进量、首次提起拍号、有效持稳时长及失败原因。旧版 24 个程序到站入口的结果与本版起点不同。

训练配置见 OpenLambda 的 `configs/lambda0/posttrain/partymimic_pick_hold/README.md`。每 5,000 步的评测写入 `outputs/pick_hold_480_reset0_sparse5_lora32_30k_fp32/vla_eval/ckpt-<步数>/summary.json`，报告总体、每种物体、远近及交叉组。检查 `vla_eval/eval.log` 与 `runner.log` 后可运行 `bash scripts/pick_hold/run.sh eval outputs/pick_hold_480_reset0_sparse5_lora32_30k_fp32/ckpt-5000` 补齐缺失布局。修改权重、代码或评测输入后，使用单独的 `--output` 目录。
