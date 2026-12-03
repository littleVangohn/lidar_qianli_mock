# 本地仿真资源（不提交公开仓库）

本目录保存完整仿真和 B0 所需的本地资源。除本 README 外，`assets/` 已被 `.gitignore` 排除；这些文件不随 Git/GitHub 分发。

## 目录

| 路径 | 用途 | 公开分发 |
| --- | --- | --- |
| `rmuc2026_field.obj` | 冻结 B0 场地网格和 MuJoCo 场地 | 未确认许可，不提交 |
| `robot_registry.yaml` | 23 个机器人派生模型、碰撞盒、稳定底座和来源记录 | 未确认许可，不提交 |
| `robot_models/*.xml` | 由上游模型派生的 MuJoCo XML | 未确认许可，不提交 |
| `simulation/assets_processed/` | 场地高度图、部分机器人 STL | 未确认许可，不提交 |
| `simulation/robot_assets/` | 机器人装配 XML/URDF 与网格 | 未确认许可，不提交 |
| `simulation/configs/` | 场地帧、物理参数和场地代理来源记录 | 本地，不提交 |
| `simulation/scenes/` | 场地碰撞/高度场代理与历史场景 XML | 未确认许可，不提交 |
| `provenance/` | 上游来源、STL 清单、哈希与许可备注 | 建议保留追溯 |

## 许可状态

**尚未完成再分发许可审计。** 场地 OBJ 来自本机 `RM_Hero_Linux_Handoff` 交接目录，仓库内记录为只读复制，未找到可再分发许可声明。机器人模型来自多个上游项目，许可并不统一，例如：

- `rm-controls/rm_description`：BSD-3-Clause；
- `robomaster-oss/rmoss_gz_resources`、`SMBU-PolarBear-Robotics-Team/rmu_gazebo_simulator`：Apache-2.0；
- `Blackjack200/bevy_robomaster_simulator`（bevy_hero / bevy_vehicle）：AGPL-3.0；
- `Lanstic/rm-27wheel-leg`：上游未声明许可；
- 其余来源见 `provenance/model_download_inventory.md` 和 `provenance/model_sources.txt`。

在许可确认前，不得把这些资源加入公开提交、Release 或 LFS。公开仓库只保留代码、配置、文档和不含第三方模型的 demo。

## 获取与放置

公开仓库不提供自动下载。维护者本地恢复时：

1. 将场地网格放到 `assets/rmuc2026_field.obj`，SHA-256 应为 `421759aadeb4b6424625917bd6fa0f6679947736ea08875b6cab5786c0881e92`。
2. 将派生机器人 XML 放到 `assets/robot_models/`，并保证每个 XML 的 `file="..."` 相对路径可解析。
3. 将机器人网格放到 `assets/simulation/robot_assets/meshes/`，场地/高度图放到 `assets/simulation/assets_processed/`。
4. 运行 `python -c "from simulation.scene import build_ctx; print(len(build_ctx().models))"`，应输出 `22`。当前 `rm26_wbr` 因缺少 `model_descriptions/rm_mjcf/...` 网格被排除，与历史冻结仿真一致；不要为凑数改用其他模型。

历史完整备份位于项目外 `D:\lidar_archive\restructure_20261203_113259\`（维护者本机），其中保留了整理前的 `renders/models/` 源 XML 和网格副本。

## 坐标与单位

资源统一使用米和 `+Z` 向上；场地帧为 `field_2026_sim`。Avia 位姿是规则锚定的代理位姿，不是 2027 实场标定。详见 `simulation/configs/sensor_avia.yaml` 和 `docs/architecture.md`。
