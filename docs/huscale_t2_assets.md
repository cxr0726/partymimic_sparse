# HuScale T2 场景资产核对

**两张桌子、瓶子、盒子及其物体间的接触配置均沿用 HuScale。** 主要变化在 G1 和手、地面几何、任务标记、相机和物理求解配置。瓶子原先偏在一角源于示范布局，扩大桌面上的位置范围只需改变初始位姿。

核对基准为 [HuScale 08b3c35 的 T2 模板](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/tasks/task2/scene_room.xml)、本机种子 `438000001` 的运行 XML 和 `actual_replay.mjb`、PartyMimic 的 [T2Scene](../src/partymimic/evokeypoint/t2/scene.py)。下表采用实际运行模型。为隔离随机化影响，对照时给 T2Scene 使用同一源示范的初始锚点。机器人详见 [G1 与手部资产](huscale_t2_robot_assets.md) 和 [Dex3 版本对照](huscale_t2_dex3.md)。

## 物体、房间和标记

| 项目 | HuScale 原场景 | PartyMimic T2 |
| --- | --- | --- |
| 取物桌、放置桌 | `scene_task2_table`、`b_scene_task2_table`，各一个固定实心长方体，长宽高按局部 XYZ 为 60 × 95 × 75 cm，统一浅木色，无独立桌腿或桌面贴图 | 改名 `source_table`、`target_table`，几何与颜色保留 |
| 潘婷瓶 | `scene_pantene_bottle`，0.35 kg，自由关节，外观为一个 OBJ，碰撞为下、中、上三段圆柱，直径分别约 9.23、8.86、6.64 cm | 改名 `bottle`，关节改名 `bottle_free`，网格、标签、质心、惯量、圆柱、碰撞掩码和 1 mm 接触裕量保留 |
| 敞口盒 | `b_task2_open_box`，固定盒底及四壁，外边 42 × 57 cm，内宽 39 × 54 cm，盒底厚 1.2 cm，壁厚 1.5 cm，壁高 10 cm | 改名 `box`，仍用五块长方体和蓝色织物纹理，坐标原点移至盒底几何中心 |
| 地面 | `floor`，17 × 17 × 0.12 m 的长方体，中心 z = −0.06 m | `ground`，无限平面，表面均在 z = 0。木地板纹理保留，编译后的摩擦均为 `[1, 0.005, 0.0001]` |
| 房间 | 4 面墙、4 条踢脚线、天花板、玻璃、5 条窗框和 1 扇门板 | 16 个几何体逐一保留。墙参与碰撞，其他 12 个仅用于显示 |
| 灯光 | 3 盏方向光和相机头灯，阴影贴图边长 4096 | 保留。两盏灯因运行 XML 写出精度，方向单位向量分量相差小于 0.000001 |
| 背景 | 黑色天空盒、未用于木地面的 `groundplane` 棋盘贴图和材质 | 未引入这两项内建贴图与棋盘材质。实际使用的 6 种房间及物体材质均保留 |
| 任务标记 | `scene_pantene_bottle_grasp_site`、`task2_box_target_site` | 移除这两个辅助点，抓取参考示范关键帧，验收使用瓶身外形和盒内边界 |

**位置核对。** 裸模板中瓶心相对取物桌的局部 XY 为 (−18.64, −21.19) cm。应用任务配方后，源示范与未扰动的 T2 均为 (−18.09, +39.67) cm。局部 X 向桌内，Y 沿 95 cm 长边且正向朝机器人面桌时的左侧，桌边在 Y = ±47.5 cm。示范瓶心离左边缘仅 7.83 cm。布局试采改变瓶子与机器人的起点，固定两张桌和盒子。

源盒底中心相对原盒体原点偏移 (0.84, 0.05, 0.756) m。T2 将偏移转到世界系后用作盒体原点，五块几何体和验收边界同时换到新局部系。未扰动时，两张桌、瓶子、盒子共 11 个几何体的世界位置最大分量差小于 10⁻¹⁵ m。

## 外部依赖逐文件核对

非机器人外部文件共五份。以下路径相对 `data/huscale/release-08b3c35/`。模板、运行 XML、T2 实际引用的文件路径与 SHA-256 一致。编译后瓶网格的顶点、面、法线及 UV 数组也一致，四张贴图的像素逐一匹配。

| 用途 | 文件 | SHA-256 前 12 位 |
| --- | --- | --- |
| 瓶外观，90,273 个三角面 | `data/scene_manitwin_pantene/assets/pantene_000.obj` | `d9503cea6d16` |
| 地板，1024 × 1024 | `assets/input/13e6074230e08f/wood_floor.png` | `13e6074230e0` |
| 墙面，1024 × 1024 | `assets/input/08e25e30210ca8/white_stucco.png` | `08e25e30210c` |
| 瓶签，256 × 256 | `assets/input/69d014251fbc8f/bottle_label_style0.png` | `69d014251fbc` |
| 盒面，256 × 256 | `assets/input/27f497780995a4/box_fabric_style0.png` | `27f497780995` |

## 相机和物理配置

| 项目 | HuScale 实测示范 | PartyMimic T2 |
| --- | --- | --- |
| 头部 RGB | `groot_ego_view`，320 × 320，垂直视场 90° | `ego`，640 × 360，垂直视场 77.55° |
| 相对 `torso_link` 的相机位置与俯角 | (5, 0, 38) cm，向下 15° | (5.76, 1.75, 42.99) cm，向下 47.60° |
| 其他相机 | `task2_overview`、`task2_box_view` | `overview`、`tracking`。演示视频还会用自由相机，训练 RGB 只用 `ego` |
| 近、远裁剪 | 0.11 m、550 m | 0.05 m、60 m |
| 控制、物理 | 50 Hz、400 Hz，每控制步 8 个物理步 | 50 Hz、200 Hz，每控制步 4 个物理步 |
| 引擎、积分、雅可比 | MuJoCo 3.8.1，Euler，dense | MuJoCo 3.11.0，implicitfast，auto |
| 求解、线搜索、CCD、无滑移迭代上限 | 120、80、100、12 | 100、50、35、2 |
| 求解器、摩擦锥、impratio | Newton，椭圆，12 | Newton，椭圆，10 |

两侧均保留 21 对显式接触，3 段瓶体分别与 2 张桌子、5 块盒板配对。所有配对的 `condim=4`、`solref=[0.006, 1]`、`solimp=[0.9, 0.98, 0.001, 0.5, 2]`。桌面 6 对与盒板 15 对的五维摩擦分别为 `[0.35, 0.02, 0.001, 0.0001, 0.0001]` 与 `[0.9, 0.02, 0.001, 0.0001, 0.0001]`。这些配对不含手指，机器人换手和求解设置仍会影响抓握。

## 本地复核

上游 XML 的步长是 0.005 s，真实采集存档为 0.0025 s，故物理项使用 MJB。原始模型由 HuScale 独立环境读取，T2 在 PartyMimic 环境读取。工作树根目录下执行以下命令可重建本次本地对照记录，脚本和报告均放在 Git 忽略的结果目录。

```bash
PYTHONPATH=src .venv/bin/python results/huscale_t2/layout_pilot/assets/compare_scene.py
```

查看该目录的 `scene_summary.json` 和 `asset_files.json` 可核对差异及完整文件哈希。逐项编译数据在 `hu_template.json`、`hu_runtime_xml.json`、`hu_replay.json` 和 `party_scene.json`。

本次还按 `case_0` 到 `case_11` 的采集与验证报告逐一重建场景。12 组的两张桌子、盒子、房间、材质、灯光、相机、接触和物理参数均与未扰动的 T2 一致。瓶子外观与三段碰撞体仅同步平移，未改变高度、朝向或尺寸。各组机器人起点及瓶子坐标见 `pilot_checks.json`。
