# RM2027 固定 Avia 雷达感知基线

匿名多目标检测与跟踪的仿真基线：单帧 LiDAR 点云经 B0 静态背景剔除、M1 因果滑窗、M2 欧氏聚类/密集目标拆分/中位数定位、M3 恒速卡尔曼跟踪，输出匿名轨迹 ID、位置、速度和状态。静态与动态场景共用同一 `step()` 和同一份配置，不使用相机、神经网络、GT 或场景标签。

本仓库是 2026-12-03 工程重构后的发布候选。算法未改：重构前后对 120 个静态场景、36 条动态序列共 **20,364 个窗口**做了逐窗输出哈希比较，**156/156 条流、20,364/20,364 个窗口完全一致**。

## Pipeline

```text
NPZ 射线流
  -> M1 时间索引 (t-200 ms, t]，每 50 ms 输出
  -> B0 有效回波 + 场地 OBJ 距离 <= 0.02 m 剔除（串行或点级增量缓存）
  -> ROI X[-13,13] Y[-7,7] Z[-0.5,3.5] m
  -> M2 cKDTree 0.50 m 连通分量；大簇 BEV 0.20 m 峰值拆分；逐簇中位数定位
  -> M3 CV-KF 预测、马氏门控 7.815、Hungarian 关联、确认/遮挡/重捕获
  -> 轨迹预测到窗口结束并输出
```

## 安装

历史环境：Windows + Python 3.10.11。核心依赖以 `pyproject.toml` 为准。

```powershell
python -m venv .venv-lidar
.\.venv-lidar\Scripts\python.exe -m pip install -e .
.\.venv-lidar\Scripts\rm-radar.exe --help
```

完整仿真另装可选依赖：

```powershell
.\.venv-lidar\Scripts\python.exe -m pip install -e .[sim]
```

## 最小 demo

不依赖场地、机器人模型或数据：

```powershell
rm-radar demo --out artifacts/demo
```

生成 1 s 合成点流和平面地图，运行完整 B0/M1/M2/M3，写出 `artifacts/demo/result.json`。

处理自带 NPZ 流：

```powershell
rm-radar run --config configs/unified.yaml --stream <stream.npz> --out <result.json> --incremental-b0
```

串行 B0 对照用 `--serial-b0`；两种模式互斥。

## 完整仿真与评测

场地 OBJ、机器人模型和 Avia 代理配置体积大且许可未确认，**不随仓库分发**；恢复方式见 `assets/README.md`。完整命令见 `docs/reproduction.md`，包括：

```powershell
python -m simulation.generate --kind dynamic --split final --count 36 --duration-s 25 --out artifacts/rm2027_radar_pose/final_dynamic_v2 --seed 2700501
python -m experiments.evaluate --suite final --static artifacts/rm2027_radar_pose/final_static_v2 --dynamic artifacts/rm2027_radar_pose/final_dynamic_v2 --out artifacts/reproduce_incremental --workers 2 --incremental-b0
```

## 量化结果

| 指标 | 实测 | 说明 |
|---|---:|---|
| 动态完整 step P95 / P99 | 13.55 / 14.95 ms | 36 条 × 25 s、18,324 窗，PC 2 worker 离线；非实机端到端 |
| 动态 Precision / Recall | 99.295% / 98.210% | 4,500 共同评分帧，可观测 GT |
| 动态 IDF1 / TrackRecall | 97.807% / 97.336% | 同一评测口径 |
| 动态 Ghost / IDSW | 1.404% / 3.629 次/100 track-min | IDSW 5 次 / 137.77 track-min |
| 动态 XYZ P95 | 0.241 m | 已匹配位置误差 |
| 静态 ExactCount@1–8 | 93.48% | **低于 95% 门槛**，历史串行 B0 结果 |
| 静态 ExactCount@9–14 | 86.76% | 历史串行 B0 结果 |

以上是 MuJoCo 仿真结果，不是真实 Avia 或 2027 实场验证。设计更新率 20 Hz（W=200 ms、S=50 ms），不是长期队列吞吐。旧 218.76 ms 截尾阶段统计不能与 13.55 ms 墙钟直接计算加速比。

重构等价验证任务在同一台机器、2 个 worker、未隔离系统负载下顺序测量了 18,324 个动态窗口：旧实现 P95 39.89 ms，新实现 P95 37.19 ms。该组数据只用于重构前后相对检查，不是干净基准，不能与上面的 13.55 ms / 14.95 ms 直接比较；本轮未恢复专用时延基准脚本。

## 目录

```text
src/rm_radar/      唯一在线包：pipeline / preprocessing / windowing / detection / tracking / io
configs/           唯一在线配置 unified.yaml
simulation/        MuJoCo 场景、Avia 代理射线、数据生成与视频
experiments/       离线评测与指标
docs/              algorithm_report.md、architecture.md、reproduction.md、baseline_manifest.json
assets/            本地资源（忽略，需单独恢复）
data/              实采数据（忽略，不公开）
artifacts/         本地产物与历史结果（忽略）
```

`simulation/` 和 `experiments/` 不进入在线包；`src/rm_radar` 不反向导入它们。缓存仍随整条输入流增长，README 不把它描述为有界环形缓冲。

## 状态与限制

- 算法状态：`ALGORITHM_SIM_BASELINE`，动态仿真基线可作为回退点；全部质量指标尚未通过。
- 工程状态：`REFACTOR_PASS`（完整逐窗等价、可编辑安装、demo 与 CLI smoke 已验证）。
- 未验证：真实 Avia 采集链路、长期内存上界、实机实时队列、Linux 实机。
- 本交付按用户要求不保留一次性测试、自测、逐窗等价和时延基准脚本；CI 只做安装、`pip check` 和 demo smoke。等价验证证据在项目外归档。
- **GitHub 发布仍为阻塞状态**：项目许可证未选择；场地 OBJ 与部分机器人模型（含 AGPL-3.0 和未声明许可来源）再分发许可未确认；实采数据未脱敏。详见 `docs/baseline_manifest.json`。

## 许可与引用

本仓库尚未授予开源许可证。在 `LICENSE` 和第三方许可审计完成前，不应公开再分发。算法依据与历史实验见 `docs/algorithm_report.md` 和 `docs/archive/`。
