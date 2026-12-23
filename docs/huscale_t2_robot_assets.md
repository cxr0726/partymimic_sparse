# HuScale T2 与 PartyMimic 的 G1 机器人资产

**两者都有 29 个机身关节和 14 个指关节，43 根关节轴逐一相同。** 机身主要差在腰部、躯干、头部和全身碰撞几何。抓瓶时还需要考虑右手指节尺寸、碰撞垫和滑动摩擦的变化。

HuScale 以 `08b3c35` 种子 `438000001` 的 `runtime/scene_with_authored_assets.xml` 和同次 `actual_replay.mjb` 为准，网格来自 `humanoidverse/asset_zoo/robots/unitree_g1/xmls/assets/`。本项目 [T2Scene](../src/partymimic/evokeypoint/t2/scene.py#L137) 使用 [mjlab G1](../src/partymimic/g1mj/g1mj_constants.py) 的 `xmls/g1.xml` 和 `FULL_COLLISION`，经 [_add_dex3](../src/partymimic/evokeypoint/scene.py#L85) 接入 `data/humano_l9/resources/robots/g1_sonic/g1_29dof_with_hand.xml`。下文只统计 `pelvis` 子树。房间、道具和相机见[场景对照](huscale_t2_assets.md)。

## 网格与外观

按实际挂在机器人几何体上的网格名去重，HuScale 共 50 份 STL，本项目 49 份。49 个同名网格中 29 份 SHA-256 完全相同，20 份内容不同。表内数量为编译后的三角面数。

| 部位 | HuScale | PartyMimic T2 |
| --- | --- | --- |
| 29 份相同 | `pelvis.STL`、`pelvis_contour_link.STL`、`logo_link.STL`，左右各 13 份，含髋 3、膝 1、踝 2、肩 3、肘 1、腕 3 | 相同文件 |
| 腰部偏航 | `waist_yaw_link.STL` 6,724 | `waist_yaw_link_rev_1_0.STL` 12,398 |
| 腰部侧倾 | `waist_roll_link.STL` 482 | `waist_roll_link_rev_1_0.STL` 1,716 |
| 躯干 | `torso_link.STL` 44,658 | `torso_link_rev_1_0.STL` 51,410 |
| 头部 | `head_link.STL` 6,750 | `head_link.STL` 18,654 |
| 腰部支撑 | `waist_support_link.STL` 3,008，挂在躯干上 | 无此网格 |
| 双手 16 份 | 每侧 `{left,right}_hand_{palm,thumb_0,thumb_1,thumb_2,index_0,index_1,middle_0,middle_1}_link.STL`，每掌 11,120 | 同名文件全部不同，每掌 42,802 |

机身灰、黑主色的 RGB 均为 0.7、0.2。本项目双手外观使用深灰材料 `dex3_graphite`，RGB 为 (0.075, 0.078, 0.081)。具体文件路径、顶点数、面数和哈希见 [robot_meshes.csv](../results/huscale_t2/layout_pilot/assets/robot_meshes.csv)。

## 质量、运动学与控制

- 整机从 36.1649 kg 变为 34.3942 kg。30 个共同的非指节刚体中，27 个的质量、质心和刚体系惯量张量相同。差异集中在 `waist_yaw_link`（0.244 → 0.214 kg）、`waist_roll_link`（0.047 → 0.086 kg）及 `torso_link`（9.598 → 7.818 kg）。14 个指节的惯性参数均不同，合计从 0.64708 变为 0.64742 kg，掌部计入腕部。HuScale 另有左右 `gripper_center_frame` 两个无质量参考体，因此刚体共 46 个，本项目 44 个。
- 非指节刚体仅 4 处局部位置不同。腰部侧倾、躯干、左右肩俯仰的父系 z 分别从 35、19、237.78、237.78 mm 变为 44、0、247.78、247.78 mm。零角度时每侧肩高变化相抵。所有共同刚体的父子关系和局部旋转一致。
- 两者均有一条自由根关节。29 个机身关节的角度范围、转子惯量、阻尼和干摩擦相同。14 个指节局部位置全部不同，10 个限位不同。右手食指根的腕系 x 从 141.5 变为 119.2 mm，零位第二关节相差 29.3 mm。右手顺序从拇、食、中变为拇、中、食，按名称匹配。见 [Dex3 版本核对](huscale_t2_dex3.md)。
- 两边均有 43 个执行器。HuScale 接收力矩，本项目机身用位置执行器，手指沿用 L9 力矩控制。模型内的双踝俯仰、侧倾力矩上限从 40、35 N·m 变为 50、50 N·m，其余 25 个机身关节相同。两侧 `thumb_0` 保留 2.45 N·m，其余 12 个手指关节从 0.7 变为 1.4 N·m，14 个指关节阻尼从 0.01 变为 0.05 N·m·s/rad。
- HuScale 134 个传感器含每个关节的位置、速度和驱动力矩共 129 项，另有 5 项基座观测。本项目模型内共 5 项，分别为角速度、线速度、线加速度、向上轴和根子树角动量。

## 碰撞与抓持

| 部位 | HuScale | PartyMimic T2 |
| --- | --- | --- |
| 机器人全部几何体 / 碰撞树叶节点 | 111 / 53（32 网格、9 盒、8 球、4 圆柱） | 96 / 47（29 胶囊、14 网格、2 球、2 盒） |
| 骨盆及上身 | 骨盆轮廓、躯干、标志、头和腰部支撑共 5 个网格 | 骨盆球、躯干胶囊、头部球 |
| 每腿及脚 | 髋 3、膝 1、踝俯仰 1 个网格，足底 4 个半径 5 mm 的球 | 髋 2、膝 2 个胶囊，足底 7 个半径 10 mm 的胶囊。足底几何体的滑动摩擦从 1 变为 0.6 |
| 每臂及腕 | 肩 2 圆柱加 1 网格，肘 1、腕 3 个网格 | 肩、肘、腕各 1 胶囊 |
| 左手 | 7 网格加拇指中节 1 盒 | 形状类型数量相同，网格不同 |
| 右手 | 原生手部碰撞关闭，手掌 1 个、指节 7 个透明盒形接触垫 | 与本项目左手相同，掌及 6 个指节用网格，拇指中节用盒 |

HuScale 的运行 XML 里 53 个几何体碰撞掩码为 (1, 1)。运行存档中 87 个为 (1, 2)，包括 34 个未进入编译碰撞树的外观几何体。表中按碰撞树计数。运行时该掩码屏蔽机器人自碰撞。本项目 47 个为 (1, 1)，另显式排除骨盆与左右髋侧倾、每侧肘与同侧腕俯仰共 4 对。

**对抓瓶的影响。** HuScale 右手接触垫的 `friction` 为 [2, 0.02, 0.001]，`condim=4`，裕量 1 mm。本项目指节为 [1, 0.005, 0.0001]，`condim=3`，裕量 0。分别在源示范 `actual_replay.npz` 的 `qpos[840]`、本项目 `deep_grasp/base/reference_1d.npz` 的 `qpos[570]` 做 `mj_forward`，观察到手瓶接触均为 4 维，组合后的滑动摩擦系数为 2 和 1，接触裕量为 2 和 1 mm。这两帧用于核对接触参数，不能直接比较成功率。应在当前模型上验证抓深、提起、搬运和释放。

逐项数值见本地 [刚体](../results/huscale_t2/layout_pilot/assets/robot_bodies.csv)、[关节与执行器](../results/huscale_t2/layout_pilot/assets/robot_joints.csv)、[几何体](../results/huscale_t2/layout_pilot/assets/robot_geoms.csv)及[三套模型明细](../results/huscale_t2/layout_pilot/assets/robot_detail.json)。数值比较采用 SI 单位，相对容差 10⁻⁶，绝对容差 10⁻⁹。HuScale XML 和 MJB 使用 MuJoCo 3.8.1，本项目使用 3.11.0。
