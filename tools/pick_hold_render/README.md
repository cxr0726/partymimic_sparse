# Pick-and-Hold 在线相机

在 PartyMimic 仓库根目录执行命令。运行环境需要项目 Python 依赖、CPU ONNX Runtime、Node.js 18 以上和 Chrome 或 Chromium。可用 `CHROME_BIN` 指定浏览器可执行文件。优先使用非 root 用户运行 Chrome。容器内以 root 启动时 Chromium 不使用沙箱。

## 服务器准备

已有 T2 环境时优先用[增量资产与可选离线渲染依赖](../../docs/pick_hold_server.md)。本页下方提供从零制作全部资产的方式。

在有完整资产的机器上生成运行包。输出路径必须是新文件。

```bash
python tools/eval/package_pick_hold_assets.py --out /tmp/pick_hold_runtime_assets.zip
```

把 ZIP 复制到服务器，在服务器上的同一版本 PartyMimic 根目录解压。运行包包含四个目标物、Dex3、Sparse5 ONNX 与匹配的 YAML，以及 HuScale 的许可证和第三方声明。地面和桌面贴图已随仓库的 `src/partymimic/evokeypoint/textures/` 提供。G1 来自 mjlab。运行包不含 VLA 权重、训练视频和测试初态。

```bash
unzip -n /tmp/pick_hold_runtime_assets.zip
npm ci --prefix tools/pick_hold_render --ignore-scripts --no-audit --no-fund
```

若离线部署包已带有该目录的 `node_modules`，可以跳过 npm 安装。渲染期间不需联网。已验证的版本为 Chrome 156、Node.js 22、Three.js r188 和 Playwright Core 1.58.2。

## 评测

每个评测进程创建一个浏览器。每次重置时载入新场景和固定外观，按需渲染执行动作前的当前图像。

```python
from tools.pick_hold_render.online import OnlineRenderer

with OnlineRenderer(backend="swiftshader") as camera:
    camera.reset(scene, seed=0)
    print(camera.info["renderer"])
    rgb = camera.render(scene.data.qpos)
```

相机在独立的 `MjData` 中对输入状态执行 `mj_fwdPosition`。返回值是 `uint8[360, 640, 3]`，RGB 自上而下排列。传感器模拟使用 MuJoCo 几何与相机位姿，提供给策略的是图像。输出不经过 H.264 压缩。外观种子 0 对应基准外观。

| backend | 运行条件 |
| --- | --- |
| `swiftshader` | 默认，CPU WebGL，不依赖 X11。 |
| `nvidia` | 通过 ANGLE 和 Vulkan 使用 NVIDIA GPU，无需 X11。需要可用的 Vulkan ICD 和图形驱动。 |
| `nvidia-gl` | NVIDIA OpenGL，要求可用的 X11 显示，与原采集后端相同。 |
| `auto` | 初次加载优先尝试无显示的 NVIDIA Vulkan，失败时切换至 SwiftShader，并在该进程中固定后端。 |

指定后端时会校验实际 WebGL 设备和 MSAA 设置。每次评测可保存 `camera.info`，记录后端、浏览器版本和外观。跨驱动或渲染后端时原始像素可能略有差异。

## 无显示回归

下面的测试从临时 ZIP 重建四个场景，检查 CPU 版 Sparse5 加载、重复读图一致性、状态变化、外观变化和仿真状态不变性。替换 `swiftshader` 为 `nvidia` 即可检查 GPU 环境。

```bash
env -u DISPLAY -u WAYLAND_DISPLAY PYTHONPATH=src PICK_HOLD_BROWSER_TEST=swiftshader \
    .venv/bin/python -m unittest discover -s tests -p 'test_pick_hold_online.py' -v
```
