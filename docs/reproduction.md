# 复现说明

本文只列实际存在的入口和本轮验证过的命令。所有命令在项目根目录执行，默认使用 PowerShell 和项目自带虚拟环境。

## 1 环境

历史结果环境：Windows、Python 3.10.11、NumPy 2.2.6、SciPy 1.15.3、Open3D 0.20.0、PyYAML 6.0.3、trimesh 5.2.1。仿真另需 MuJoCo 3.17.0、mujoco_lidar 0.3.5、opencv-python 5.1.0.95。

```powershell
python -m venv .venv-lidar
.\.venv-lidar\Scripts\python.exe -m pip install -e .
# 需要生成/渲染仿真时：
.\.venv-lidar\Scripts\python.exe -m pip install -e .[sim]
```

`pyproject.toml` 是依赖唯一权威来源；`requirements.txt` 只是兼容安装入口（`-e .[sim]`）。

## 2 最小 demo（不需要 assets/data）

```powershell
rm-radar --help
rm-radar demo --out artifacts/demo
```

该命令生成 1 s 合成点流和一个 40 m × 40 m 平面 OBJ，运行完整 B0/M1/M2/M3，输出 `artifacts/demo/result.json`。本轮已实际验证。

## 3 在线 CLI

```powershell
rm-radar run `
  --config configs/unified.yaml `
  --stream artifacts/rm2027_radar_pose/final_dynamic_v2/dyn_pose_final2_0000/online/stream.npz `
  --out artifacts/cli_smoke.json `
  --incremental-b0 `
  --max-windows 2
```

`--incremental-b0` 为默认在线模式；串行对照改为 `--serial-b0`，二者互斥。完整仿真流需要 `assets/rmuc2026_field.obj`。

## 4 完整仿真数据

历史 final 数据的生成配置：

```powershell
# 120 个静态场景，每个 20 s，种子基数 2700401
.\.venv-lidar\Scripts\python.exe -m simulation.generate --kind static --split final --count 120 --duration-s 20 --out artifacts/rm2027_radar_pose/final_static_v2 --seed 2700401

# 36 条动态序列，每条 25 s，种子基数 2700501
.\.venv-lidar\Scripts\python.exe -m simulation.generate --kind dynamic --split final --count 36 --duration-s 25 --out artifacts/rm2027_radar_pose/final_dynamic_v2 --seed 2700501
```

每条场景/序列的 manifest 记录实际 `seed`、模型、机器人、物理参数、`stream` 和 `rays_gt` 路径。dev 种子基数：静态 2700201，动态 2700301。生成完整数据集耗时较长；本轮只重新执行了 1 个 3 s 静态场景的 smoke，未全量重生成。

场地 OBJ、机器人模型和 Avia 配置不随公开仓库分发。获取方式和许可状态见 `assets/README.md`。

## 5 离线评测

```powershell
.\.venv-lidar\Scripts\python.exe -m experiments.evaluate `
  --suite final `
  --static artifacts/rm2027_radar_pose/final_static_v2 `
  --dynamic artifacts/rm2027_radar_pose/final_dynamic_v2 `
  --out artifacts/reproduce_incremental `
  --workers 2 `
  --incremental-b0
```

串行对照把 `--incremental-b0` 换成 `--serial-b0` 并另设输出目录。`--limit-static` / `--limit-dynamic` 可用于小规模 smoke；本轮实际执行了各 1 个，并生成 `aggregate.json`、`static_rows.json`、`dynamic_rows.json` 和 CSV。

评测口径：3D 0.5 m 一对一匹配；共同评分帧 200 ms；静态主分母为可观测 GT（评分前 200 ms 内至少 5 个有效首回波）。在线流水线不读取 GT。

## 6 重构等价验证

2026-12-03 重构前后，使用相同 Python 环境、相同 156 条流（120 静态 + 36 动态）和相同配置，对 20,364 个窗口比较：

- `UnifiedPipeline.step` 完整输出（含检测、轨迹、状态、速度、标志、时间）；
- 轨迹内部状态与增量 B0 `_flags`；
- B0 每次 `process` 的 mask/索引返回。

结果：156/156 条流、20,364/20,364 个窗口哈希完全一致，0 个差异。该验证脚本和结果按“不保留测试/调试脚本”的要求放在项目外归档，不进入交付目录；归档位于 `D:\lidar_archive\restructure_20261203_113259\`（维护者本机）。

同一验证任务顺带记录了 `step` 墙钟：18,324 个动态窗口，旧实现 P50/P95/P99 = 25.53/39.89/47.00 ms，新实现 = 22.48/37.19/45.84 ms（2 worker、未隔离负载）。这只说明重构未出现相对退化，不是干净时延基准；历史 clean 结果仍是 13.55/14.95 ms。

## 7 状态与限制

- 算法状态：仿真动态基线；历史静态 ExactCount@1–8 为 93.48%，未达 95%。
- 未验证：真实 Avia 采集链路、长期有界缓存、实机实时队列、Linux 实机运行。
- 本交付没有保留一次性测试、调试、时延基准脚本；CI 只做安装与 demo smoke。
- 许可未确定，公开仓库发布仍为阻塞状态；见 `docs/baseline_manifest.json`。
