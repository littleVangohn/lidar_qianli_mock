# 本地数据（不提交公开仓库）

本目录保存实采和仿真数据。除本 README 外，`data/` 已被 `.gitignore` 排除。

| 路径 | 内容 | 处置 |
| --- | --- | --- |
| `recordings/live_20261119_173148/` | 一次实采：相机 MCAP 约 1.36 GB、LiDAR MCAP 约 128 MB、设备日志和 metadata | 私有原始数据，仅本地保留；不得提交 |
| `samples/`（已移出） | 旧 V3.5.1 边界 smoke fixtures | 已移至外部归档，不再属于交付主线 |

实采记录未经脱敏和再分发许可检查，不能上传 GitHub 或 Release。仿真数据由 `simulation/generate.py` 生成，历史 final 结果位于 `artifacts/rm2027_radar_pose/`（同样本地忽略）。

复现实验请使用 `docs/reproduction.md` 中的命令；公开 demo 使用运行时生成的平面网格，不依赖本目录。
