# HuScale T2 的 Dex3 选型

**T2 沿用 HUMANO A-3 / L9 的 Dex3。** [T2 场景](../src/partymimic/evokeypoint/t2/scene.py)通过共用的 [`_add_dex3`](../src/partymimic/evokeypoint/scene.py) 加载 `data/humano_l9/resources/robots/g1_sonic/g1_29dof_with_hand.xml`，保持手部几何和控制方式与已有任务一致。HuScale 提供场景和成功示范的关键帧。抓取时要在 L9 手上重新验证手腕相对瓶子的位姿和闭合量。

## 两套模型的来源

Unitree 单独发布的 [Dex3-1 右手 URDF](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/dexterous_hand_description/dex3_1/dex3_1_r.urdf) 使用掌坐标系。按 [G1 URDF](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description/g1_29dof_with_hand_rev_1_0.urdf) 加上固定安装偏移，食指根的腕系 x 为 41.5 + 77.7 = 119.2 mm。

SONIC 有两份模型。[默认 Sim2Sim 配置](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml#L3) 指向 [scene_43dof.xml](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml#L2-L3)，加载的[手部模型](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_hand.xml#L468-L540)与 L9 指节运动学相符。该场景还注释了原生手模型的仿真稳定性问题。这里复用 L9 的接触配置与手指控制环，独立检查抓持和释放。

[SONIC 官方部署模型](https://github.com/NVlabs/GR00T-WholeBodyControl/blob/1e1ec4f5f27e6c3e03048f693bd7c60cce04afda/gear_sonic_deploy/g1/g1_29dof_with_hand.xml#L449-L532)和 [HuScale T2](https://github.com/GuanyuCai-SJTU/Huscale/blob/08b3c35e93aa1c0797b78acc0e8efedc92bc4501/tasks/task2/scene_room.xml#L311-L365) 的手部参数与 [Unitree 2024-09-03 版](https://github.com/unitreerobotics/unitree_ros/blob/4e723b990d3f46e735d4c80a4977dbce32180056/robots/g1_description/g1_29dof_with_hand.xml#L285-L324)一致。Unitree 在 [2024-09-25 更新了手部模型和网格](https://github.com/unitreerobotics/unitree_ros/commit/9a7481d1e8652bf444d995da40c6f2de451c662d)。A-3 / L9 与更新后的 [G1 rev_1_0 MJCF](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description/g1_29dof_with_hand_rev_1_0.xml#L276-L323) 一致。两套都有官方出处，实机版本需结合 [机器型号](https://github.com/unitreerobotics/unitree_ros/blob/37e8cf528f1e2bded0cd615b63b7b66b6881b3cc/robots/g1_description/README.md#L6-L34)及所装灵巧手核实。

| 右手 MJCF 参数 | SONIC 部署 / HuScale | A-3 / L9 / 本项目 T2 |
| --- | --- | --- |
| 食指根相对腕部的 x 偏移 | 141.5 mm | 119.2 mm |
| 食指第二关节相对第一关节的 x 偏移 | 52.8 mm | 45.8 mm |
| 食指第二关节角度范围 | 0–120° | 0–100° |
| XML 中的手指顺序 | 拇、食、中 | 拇、中、食 |

零位时，食指第二关节沿腕部 x 轴相差 29.3 mm。屈指后偏差随角度变化。HuScale 还关闭了原生指尖网格碰撞，增加了盒形接触垫。T2 保留 L9 的碰撞配置，按关节名关联控制量，避免直接复制示范里的手指数组。

## 如何核对

1. 读取上表对应的 MJCF。按左右手的 `*_hand_*_joint` 名称匹配 14 个指关节，比较各关节所在 `body` 的局部 `pos`、`quat`（缺省为单位四元数）、`inertial.mass` 和关节的 `axis`、`range`。两组内各 14 个指节均一致。跨组有 14 处局部位置和 10 处限位不同，旋转轴全部相同。
2. 从每份 MJCF 的 `asset/mesh` 解析两块手掌和 14 个指节的 STL。按同名文件比较内容，用 `sha256sum` 核对 SONIC 的 Git LFS 指针中记录的 SHA-256。两组内各 16 份完全一致，跨组 16 份全部不同。
3. 单独检查 `geom` 的形状、`contype`、`conaffinity` 和摩擦参数。即使网格一致，接触行为也可能不同。
