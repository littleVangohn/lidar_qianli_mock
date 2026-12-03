# AGENT.md｜RM2027 固定雷达感知工程重构与 GitHub 发布准备

> 工作目录：`D:\lidar`（以实际根目录为准）  
> 任务性质：工程重构、模块解耦、依赖整理、可复现性验证、公开仓库发布准备。  
> 当前算法依据：《RM2027 固定雷达感知算法预研报告》（2026-12-02 版）、增量 B0 及全流水线时延复验报告、历史冻结配置与实测证据。  
> 原则：**只整理当前正式主线，不借重构重新选算法、调参、改评测口径或宣称验收通过。**

## 1. 目标和不可变约束

本次需要将当前含 `preprocessing/`、`multimodal/`、`artifacts/`、`renders/`、`config/`、`assets/`、`data/` 等目录的研究工作区，重构为可以独立安装、运行、测试、阅读和维护的 Python 项目。算法按明确的职责和数据契约拆分，避免将点云预处理、聚类、拆分、定位、跟踪、仿真及实验计时集中在少数巨型 Python 文件中。最终只保留一条正式感知 Pipeline 和一份权威在线配置。

1. 不改变正式检测、跟踪、时间戳、坐标系、ROI、ID 分配、遮挡重捕获、缓存重置、边界处理或匹配语义；不将历史备选方案重新启用。
2. B0 原判定逻辑是有效回波筛选与点到静态 OBJ 三角表面距离过滤，阈值 0.02 m；增量层只复用点级判断结果。现有 B0 冻结源码与配置须先做哈希备份，重构后通过行为等价验证，而不是假装文件哈希不变。
3. 同一 `step()`、同一份参数处理静态与动态。禁止新增按数据目录、场景名称、运动标签、GT 或未来帧切换算法的逻辑。
4. 当前仿真动态质量已达标；历史静态 ExactCount@1–8=93.48% 低于 95%，增量静态完整复验此前未完成；真实 Avia 链路、长时有界缓存与实机实时性尚未验证。不得因代码整理把状态写为全量 PASS。
5. 本轮不进行 ROS 2/C++ 移植、相机融合、无线电融合、神经网络训练、窗口参数重新搜索或算法优化。整流缓存改环形缓冲等语义变化另立任务，不能混入结构重构。
6. 不直接上传或推送 GitHub，不创建公开远程仓库，不覆盖用户已有远程历史；完成本地发布候选，给出实际检查结果和待用户确认项。

## 2. 重构前审计与证据保护（G0）

先扫描实际文件树和导入关系，不将截图、旧报告中的路径当作当前文件存在的证明。核对 `UnifiedPipeline.step`、`cut_window`、`IncrementalB0.foreground`、`Pipeline.process`、`euclidean_cluster_labels`、`_peak_groups`、`localize`、`TimeAwareTracker` 的实际实现及其依赖；确定当前 CLI、测试入口、配置读取方式、数据契约和所有正式运行路径。

- 检查现有 Git 状态；若已有仓库，保留用户修改及历史，不执行 `reset --hard`、`clean -fdx` 或强制改写。若非 Git 工作区，先备份再重构，待发布审计后才可本地初始化 Git（不提交/推送远程）。
- 在项目根目录之外建立唯一带时间戳备份目录，例如 `D:\lidar_archive\restructure_YYYYMMDD_HHMMSS\`，记录原路径、哈希、大小、恢复方式；不要把 `.venv-lidar` 整体复制到公开仓库。不得跨 junction/symlink 删除数据。
- 保护 raw recordings、原始样本、场地 OBJ、机器人模型、仿真 XML、实验 manifest、final 原始输出、逐窗 CSV/JSON、视频、研究报告及复现命令。先验证外部归档可读再移走，不进行不可逆的批量删除。
- 选取正式配置下的小规模固定输入做重构前 golden：空场、稀疏车、多车粘连、动态交叉、遮挡、起停、重复时间戳、无离线 keep_mask。保存 B0 masks/indices、窗口边界、M2 簇与中心、M3 ID/状态/速度及完整非计时输出。保留原始点顺序、浮点 dtype 和软件环境。
- 输出一份简洁迁移清单（实际路径→新路径→处置方式），明确哪些路径仅供历史追溯，哪些仍为运行依赖。旧 `agent_v36_1.md`、`plan.md`、阶段性计划及临时文件不直接混入公开主线。

## 3. 目标目录结构（G1）

采用标准 `src` 布局，包名建议 `rm_radar`，发行名 `rm-radar`。若现有安装约束要求不同名称，说明理由并保持唯一包名，不产生第二套生产实现。以下是目标结构而非声称现有目录已存在。文件粒度以单一职责、独立测试及依赖方向为准，不为追求文件数量机械拆分。

```text
lidar/
├── src/
│   └── rm_radar/
│       ├── __init__.py
│       ├── pipeline.py                 # UnifiedPipeline：仅调度和组织输出
│       ├── cli.py                      # 命令行参数与输入输出适配
│       ├── config.py                   # 类型化配置、加载与校验
│       ├── contracts.py                # Stream/Window/Detection/Track 等契约
│       ├── preprocessing/              # B0：静态背景分离
│       │   ├── __init__.py
│       │   ├── validity.py             # P1 有效回波判定
│       │   ├── map_distance.py         # Open3D 场景索引与点到三角面查询
│       │   ├── background.py           # 2 cm 判定、mask 与原始索引
│       │   └── incremental.py          # IncrementalB0 缓存与失效管理
│       ├── windowing/                  # M1：时间和空间输入组织
│       │   ├── __init__.py
│       │   ├── temporal.py             # 时间索引、因果窗口和调度
│       │   ├── coordinates.py          # 世界/传感器坐标变换
│       │   ├── roi.py                  # 空间裁剪
│       │   └── assembler.py            # cut_window：调用 B0、组装窗口
│       ├── detection/                  # M2：实例分离与几何定位
│       │   ├── __init__.py
│       │   ├── euclidean.py            # cKDTree + 邻接图 + 连通分量
│       │   ├── bev_density.py          # XY 投影、栅格密度、高斯平滑
│       │   ├── peak_split.py           # 峰搜索、间距抑制、子簇分配/回退
│       │   ├── localization.py         # Median XYZ、形状协方差、点索引
│       │   └── detector.py             # 检测器编排，不重复算法实现
│       ├── tracking/                   # M3：匿名多目标跟踪
│       │   ├── __init__.py
│       │   ├── state.py                # 轨迹状态与内部数据结构
│       │   ├── kalman.py               # CV 模型、F/Q/H/R、预测与更新
│       │   ├── association.py          # 马氏门控、代价矩阵、Hungarian
│       │   ├── lifecycle.py            # 确认/遮挡/删除、重捕获与出生抑制
│       │   └── tracker.py              # TimeAwareTracker：流程编排与ID
│       └── io/                         # 输入输出边界
│           ├── __init__.py
│           ├── stream.py               # NPZ/流式数据契约读取
│           └── serialization.py        # JSON/CSV 等输出适配
├── configs/
│   ├── unified.yaml                    # 唯一正式在线配置（含B0参数或显式引用）
│   └── simulation/
│       └── sensor_avia.yaml             # 仿真代理位姿，不是实场标定
├── simulation/                         # MuJoCo、射线生成、运动场景；不进入在线包
│   ├── generate.py
│   ├── scene.py
│   ├── motion.py
│   ├── lidar.py
│   ├── render.py
│   └── scenes/
├── experiments/                        # 离线研究，不被 src 反向导入
│   ├── datasets.py
│   ├── evaluation.py                  # GT匹配与评测调度
│   ├── metrics.py                     # 指标公式与归一化
│   ├── ablation.py                    # dev 消融入口
│   ├── benchmark.py                   # 端到端 step 墙钟计时
│   ├── equivalence.py                 # golden/串行增量等价
│   └── replay.py                      # 软件实时回放
├── tests/
│   ├── unit/
│   │   ├── test_preprocessing.py
│   │   ├── test_incremental.py
│   │   ├── test_windowing.py
│   │   ├── test_euclidean.py
│   │   ├── test_peak_split.py
│   │   ├── test_localization.py
│   │   ├── test_kalman.py
│   │   ├── test_association.py
│   │   └── test_lifecycle.py
│   ├── integration/
│   │   ├── test_pipeline.py
│   │   └── test_equivalence.py
│   └── fixtures/                      # 小型、合成且可公开的测试输入
├── assets/                            # 仅公开许可明确、运行必需的小资源
│   └── README.md
├── data/
│   └── README.md                       # 数据获取/生成说明；原始数据不提交
├── artifacts/                         # 本地产物目录，Git忽略（可按需创建）
├── docs/
│   ├── algorithm_report.md             # 最新五章综合预研报告
│   ├── architecture.md                 # 模块数据流/契约和代码导航
│   ├── reproduction.md                 # 真实可执行复现命令
│   └── baseline_manifest.json          # 新发布候选清单，保留历史证据引用
├── .github/
│   └── workflows/
│       └── ci.yml                     # 安装、轻量单元测试、集成 smoke
├── .gitignore
├── pyproject.toml                     # 包元数据、依赖、可选实验依赖和入口
├── README.md
└── AGENT.md                           # 本任务书，可作为维护规范保留
```

目录中的 `simulation/*.py`、`experiments/*.py` 是职责目标；依据实际源文件迁移，若已有合理模块可保留，不必全部重写。不得为未实现的驱动、融合、ROS2 或新算法创建空文件夹/占位模块。`LICENSE`、`THIRD_PARTY_NOTICES` 仅在授权确定后添加真实内容；若用户未选择项目许可证，列为发布阻塞项，不擅自授予许可。

## 4. 正式算法拆分合同（G2）

### 4.1 实际调用顺序与依赖方向

```mermaid
flowchart TD
    A[连续射线流] --> B[M1 时间索引: 200 ms / 50 ms]
    B --> C{点级B0已计算?}
    C -->|否| D[B0 P1 + OBJ距离 <= 2cm 判定]
    D --> E[写入缓存]
    C -->|是| F[读取缓存]
    E --> G[M1 ROI与前景窗口组装]
    F --> G
    G --> H[M2 cKDTree + 欧氏连通分量]
    H --> I[尺寸触发BEV密度峰拆分]
    I --> J[Median XYZ + 形状协方差]
    J --> K[M3 CV-KF预测至测量参考时刻]
    K --> L[马氏门控 + Hungarian]
    L --> M[KF更新 + 生命周期]
    M --> N[预测至窗口末端并组装输出]
```

`pipeline.py` 依赖 windowing、detection、tracking；`windowing/assembler.py` 依赖 preprocessing；各模块依赖公共 contracts/config。`simulation`、`experiments`、可视化工具仅调用正式包，正式包不得导入它们。`__init__.py` 只导出稳定接口，不执行加载地图、生成数据或其他重操作。模块内部使用明确的相对/绝对导入，不使用 `sys.path.append` 拼接工作目录。

### 4.2 B0（preprocessing）

| 文件 | 输入和输出 | 职责边界 |
|---|---|---|
| `validity.py` | 原始坐标、有效标志、距离 → valid mask | 保持原有限值、量程及 mask 检查 |
| `map_distance.py` | OBJ + 世界坐标 → 无符号距离 | Open3D RaycastingScene 初始化/复用；不能退化为顶点 KD-Tree 或高度场 |
| `background.py` | valid mask + 距离 → background/keep/source indices | 维持 `d <= 0.02 m` 删除、`d > 0.02 m` 保留；提供旧契约等价的 B0 接口 |
| `incremental.py` | 窗口原始索引 + 点数组 → 缓存后的 keep mask | 仅处理尚未计算的点，复用 `_processed` 和 `_flags`；维护重置语义 |

地图加速结构应由显式生命周期管理，不得在每窗无意重建；保留现有初始化、chunk、线程配置及数据类型。地图变化、配置变化、流替换、时间倒退等条件下按照旧语义清除缓存；原地修改输入必须显式 reset。离线 keep_mask 只作诊断，不能作为默认在线判定。缓存仍随整条流增长，README 如实标注，不擅自改为环形缓存。

### 4.3 M1（windowing）

`temporal.py` 保留 `searchsorted(..., side='right')` 的 `(t-W,t]` 时间语义，输入纳秒非递减时间戳，W=200 ms、S=50 ms、预滚300 ms、测量参考为窗口中点 t−100 ms。`coordinates.py` 保留外参矩阵方向、行向量约定与原 dtype；`roi.py` 保留 X[-13,13]、Y[-7,7]、Z[-0.5,3.5] m 的实际边界比较。`assembler.py` 先求索引、调用 B0、再做 ROI 交集，保留点顺序、点时间、原始全局索引及诊断字段。不能把全局索引错当切片内部索引；不得提前截断点云或改变 B0 计时范围。

### 4.4 M2（detection）

- `euclidean.py`：cKDTree 查三维距离 ≤0.50 m 的点对，构建无向邻接关系并提取连通分量；至少5点形成候选。保持分量排序和原点索引；不换成 DBSCAN，不引入随机性。
- `bev_density.py`：只负责 XY 投影、0.20 m 网格计数、σ=1格高斯平滑。保持现有网格原点、坐标取整、边界模式及浮点 dtype。
- `peak_split.py`：只有原候选 XY 最大跨度≥1.10 m 且点数≥10时触发；沿用局部极大值搜索、密度排序、最小峰间距0.70 m、最多4峰、最近峰分配、每有效子簇≥5点及不足两个有效子簇时回退的实际代码语义。峰值并列、排序与边界行为必须从源码核实，不以报告推测替换实现。
- `localization.py`：原始 XYZ 逐轴中位数定位，计算点云形状协方差、点数、来源索引及测量时刻。形状协方差不是标定的量测噪声。
- `detector.py`：只编排候选→拆分→定位，保持 `SpatialObservation` 的公开字段；`resolver=peak`。不启用 `conditional` 的峰谷/形状门控，不引入 GT 数量或跟踪先验强制拆分。

### 4.5 M3（tracking）

- `state.py`：轨迹 ID、六维状态 `[x,y,z,vx,vy,vz]`、协方差、测量时间、命中/漏检、生命周期与观测标记。严禁共享可变默认状态。
- `kalman.py`：保留 CV 预测、真实 dt、过程噪声参数0.02、量测噪声参数0.2及原协方差更新方法；原 Q 的时间尺度实现必须等价。窗口重叠不做启发式 R 膨胀，QCMM 关闭。
- `association.py`：平方马氏距离门限7.815、合法配对代价、Hungarian 一对一分配与未匹配集合；保留不可行代价和确定性并列处理。不得将新生轨迹重捕获与普通关联混淆。
- `lifecycle.py`：确认命中≥2且确认时长≥0.20 s；连续漏检1.2 s 转遮挡，删除阈值5.0 s；仅遮挡重捕获、距离门限4.0 m；重复出生抑制0.40 m，重复合并关闭。状态更新/删除的精确比较符与调用顺序以实际源码为准。
- `tracker.py`：编排预测、门控匹配、更新、重捕获、新生、删除及输出；ID 单调分配，不复用、不改写，预测至窗口结束时刻。区分当前观测与仅预测轨迹。不得引入红蓝队、车型、装甲编号语义或将匿名轨迹 ID 当作机器人真实身份。

### 4.6 代码质量和接口

所有公开函数提供类型标注、简洁 docstring、输入形状/单位/坐标系与返回字段说明。统一配置从 `config.py` 加载、校验后传递给模块，不在多个模块散落相同阈值。保持 NumPy/Open3D/SciPy 原计算逻辑，避免为代码风格重写数学公式。纯算法函数不写盘、不打印逐点日志、不依赖 CLI；文件读取和序列化在 io，实验计时在 benchmark。不可避免的状态与缓存由对象持有，不使用隐藏全局变量。编排文件不得继续容纳整套数学实现；也不为几十行纯函数制造无意义的多层抽象。

## 5. 旧目录迁移策略（G3）

| 当前目录/文件（按实际核验） | 目标及处理 |
|---|---|
| `preprocessing/pipeline.py`、`config.yaml` | 冻结备份；将真实算法拆入 `src/rm_radar/preprocessing/`；合并或显式引用唯一配置，原参数逐项核对 |
| `preprocessing/baseline/` | 历史哈希/证据归档，不复制第二套运行实现 |
| `multimodal/lidar_only/v361/pipeline.py` | `src/rm_radar/pipeline.py` |
| `v361/windows.py`、`incremental_b0.py` | `windowing/` 与 `preprocessing/incremental.py` |
| `v361/detect.py`、`detection/l1_cluster.py`、`dense_resolver.py`、`localization/geometry.py` | 拆至 `detection/` 各职责文件 |
| `tracking/v361.py` | 拆至 `tracking/`；逐项验证状态机、ID与关联顺序 |
| `v361/generate.py`、`video.py`、仿真 XML、`renders/` | 仿真程序迁移；模型/渲染产物按许可与依赖分别放置或归档 |
| `v361/ablate.py`、`evaluate.py`、`latency_benchmark.py`、`final_equivalence.py` 等 | `experiments/`，保留正式评测和必要复现入口 |
| `multimodal/.../camera/`、历史 QCMM/NLL/conditional 等 | 不进入默认运行主线；仅在复现实验确有需要时置于隔离实验扩展，否则外部归档 |
| `config/` 与散落 YAML | `configs/`；合并重复配置，私有真实标定单独保存；禁止静态/动态双正式配置 |
| `docs/` | 五章综合报告为主文档；历史报告与原始 manifest 可追溯归档，修复本地引用和图表链接 |
| `data/recordings/`、`data/samples/` | 原始 MCAP/NPZ 等保留本地或外部归档，未经检查不提交；允许少量人工生成的合成 fixture |
| `artifacts/`、`tmp/`、`.pi/`、`.venv-lidar/` | 本地/外部存储，不进入发布集合；临时输出在依赖审计后清理 |

旧 CLI 如必须兼容，仅保留薄转发适配，不保留两份算法实现；在 README 标注迁移日期和新命令。若全部内部消费者已迁移且无需外部兼容，可移除旧 namespace。严禁复制 `v361` 后又独立修改其内部算法。迁移后搜索硬编码 `D:\lidar`、旧模块路径和过时文件路径；历史文档原样引用例外须注明。

## 6. 公开仓库、依赖与数据边界（G4）

### 6.1 发布物与依赖

以 `pyproject.toml` 为包元数据/依赖唯一权威来源，记录现有测试 Python 3.10.11 与实际 NumPy/SciPy/Open3D 版本。核心运行仅声明真实所需依赖；MuJoCo、视频渲染等放可选 `sim`/`dev` 或其他经核实的 extras，避免核心算法必须安装完整仿真栈。若保留 `requirements.txt`，明确是从权威依赖生成的复现锁定文件或安装兼容入口，避免两套互相矛盾的列表。

从新建环境验证 `python -m pip install -e .`、实际 CLI help、最小 sample 输入和测试；优先支持 Windows，并验证可行时的 Linux CI。CI 不假装已在未运行平台通过，不下载大型未授权模型。相对路径以配置文件或明确的项目资源根为准；不要依赖当前 shell 所在目录。公开命令行接口示例（实现并实测后才写入 README）：`rm-radar run --config configs/unified.yaml --stream <path> --out <path> --incremental-b0`，另保留真实串行 B0 对照模式。缺资源时报出具体缺失路径和合法获取步骤，不悄悄换用其他地图。

### 6.2 Git 忽略与公开审计

至少排除以下类别；按实际仓库核对，不用笼统 `*.json` / `*.yaml` 误排正式配置和必要小型 fixture：

```gitignore
.venv*/
.venv-lidar/
.pi/
__pycache__/
*.py[cod]
.pytest_cache/
.ruff_cache/
.mypy_cache/
.coverage
htmlcov/
build/
dist/
*.egg-info/
.env
.env.*
!.env.example
artifacts/
tmp/
logs/
data/recordings/
data/samples/
# 如需保留空目录说明，在对应目录用明确的 README 或例外规则。
```

核查场地 OBJ、机器人 CAD/STL、Avia 扫描表、真实相机图像、MCAP、第三方代码、字体及视频是否有再分发许可；未确认的全部排除公开集合，不能用 Git LFS 绕过许可问题。LFS/Release 仅用于已明确授权的必要大资源，并在用户确认后使用。检查校准参数、个人信息、学号、机器名、本机目录、网络地址、令牌、密钥、账号和设备序列号等敏感内容；公开示例使用合成数据和代理配置。保留规则文档的合法引用，不随意复制整份受版权保护资料。

如已有 Git 历史，`.gitignore` 无法移除已经跟踪的文件或历史敏感信息；审计 tracked files 与拟公开提交历史，发现问题则报告阻塞、在用户授权前不重写历史。检查 staged/untracked 文件、文件大小和总量；超过 GitHub 常规文件大小限制的必要资源须有外部获取方案，不在本轮直接上传。可用 `git status --short`、`git ls-files`、`git diff --check`、`git check-ignore` 等只读或本地检查。严禁盲目 `git add .`。

### 6.3 README 和 docs

根 README 按“项目定位/实际能力 → Pipeline → 安装 → 最小 demo → 完整仿真复现 → 量化结果 → 局限 → 许可/引用”编写。明确仅提供匿名实例定位跟踪，默认无相机、无神经网络。结果用以下历史证据（并标注版本/范围）：

| 指标 | 已有实测 | 说明 |
|---|---:|---|
| 动态完整 step P95 / P99 | 13.55 / 14.95 ms | 36条×25s、18,324窗，PC 2 worker 离线全量；非实机端到端 |
| 动态 Precision / Recall | 99.295% / 98.210% | 4,500共同评分帧，viewable GT |
| 动态 IDF1 / TrackRecall | 97.807% / 97.336% | 同一评测口径 |
| 动态 Ghost / IDSW | 1.404% / 3.629次/100 track-min | IDSW 5次/137.77 track-min |
| 动态 XYZ P95 | 0.241 m | 已匹配位置误差 |
| 历史静态 Exact@1–8 / @9–14 | 93.48% / 86.76% | 前者低于95%；串行B0历史final |
| 设计更新率 | 20 Hz | W=200ms/S=50ms；不是实测长期队列吞吐 |

不得将旧218.76 ms截尾阶段统计直接与13.55 ms墙钟计算加速倍数；动态逐窗等价18,324窗是既有优化证据，仍需本次重构重新验证。`algorithm_report.md` 保留用户要求的五章结构：量化指标、结论、Pipeline、模块详细解释、实验详情；同步更新源码链接但不篡改历史结果。`architecture.md` 说明代码依赖、输入/输出、单位、时间语义；`reproduction.md` 只列实际可执行的新命令、资源获取方式、dev/final种子与原始证据位置。

## 7. 测试与重构等价验收（G5）

按 G0→G1/G2→G3/G4 的迁移阶段逐步运行测试；每个模块迁移后立即验证，不在最后一次性排查。测试应独立于大型 MuJoCo 模型与私有数据；fixture 只用于正确性 smoke，不能替代正式质量复验。

| 类别 | 必须覆盖 |
|---|---|
| B0 | 无效/NaN/Inf/距离边界、地图距离0.02m边界、mask/全局索引、空窗 |
| 增量 | 首窗、重叠窗、重复时间戳、无预计算mask、换流、回退、配置变更及显式reset、串行等价 |
| M1 | 左开右闭、坐标变换、ROI边界、时间中点、原始点顺序 |
| M2 | 邻接半径、链式粘连、少于5点、BEV触发/峰筛选/回退、中值与索引 |
| M3 | 恒速预测、马氏门控、不可行匹配、一对一分配、确认/遮挡/删除/重捕获、ID单调性、预测标记 |
| 集成 | 静动态同一配置、CLI安装运行、无GT依赖、跨窗口一致性、包导入无副作用 |
| 发布 | 只用公开允许资源的新环境安装与smoke、路径可移植性、敏感文件扫描 |

### 7.1 正式回归要求

1. 重构前后运行同一固定输入、同一配置、同一软件环境；逐窗对比 B0 valid/background/keep/source indices、窗口内容、M2 检测/簇索引/XYZ、M3 轨迹 ID/状态/速度/标志、最终输出。默认要求离散字段严格一致，浮点字段优先逐元素一致；如确有浮点平台差异，记录最大误差、来源和明确容差，不能在出现计数/匹配/ID变化时用容差掩盖。
2. 原始数据可访问时，使用 corrected pose 的 120 静态场与36动态序列做回归；动态共18,324原生窗口、4,500共同评分帧，保持0.5m匹配和200ms内≥5有效首回波的可观测分母。静态增量完整复验可在本轮补做，但必须独立标明新实测，不继承历史值。不得因静态历史93.48%失败而在final上调参。
3. 对动态运行串行/增量等价检查，记录实际覆盖窗数和差异；若原始历史输入不可用，不造数据或借用其他数据宣称原集通过。可用合成样本加有限回归，并将状态标记为 `LIMITED_REGRESSION`，列出缺失项。
4. 在同机同输入同资源条件下比较重构前后完整 `step()` P50/P95/P99、最大值、超50ms窗数，不截尾、不重复计时、不把阶段P95相加。分项 B0/M1/M2/M3 用于诊断；不要求机械复现13.55ms，但发生明显退化须复测和定位。若无法测量，明确 `NOT_TESTED`。峰值内存、真实驱动与长期回放如未测仍保留限制。
5. 数据不可用、编译/安装失败、关键等价性失败或性能明显回退时，不宣布 `REFACTOR_PASS`，恢复原正式运行路径并记录阻塞。不得把重构失败与历史算法质量失败混为一谈。

## 8. 清理、冻结与最终交付（G6）

在测试通过后，移走旧生产 namespace、重复配置、无用脚本、临时日志及历史输出；必要历史复现实验可隔离存档。清理前验证外部归档、清理后核对没有仍被 import/README/复现命令引用的缺失文件。清理范围只限授权项目目录，禁止递归清空外部磁盘。

生成新的 `docs/baseline_manifest.json`，包括真实包版本、源码/配置/地图哈希、历史 manifest 引用、实际测试覆盖、数据来源、复现命令和状态；旧 hash 不改写。算法冻结状态、重构验收状态、GitHub 发布就绪状态分别记录。建议状态值：

- `REFACTOR_PASS` / `LIMITED_REGRESSION` / `REFACTOR_BLOCKED`；
- `ALGORITHM_SIM_BASELINE`（历史静态未通过，真实部署未验证）；
- `GITHUB_READY`（仅在许可、数据脱敏、依赖、公开 demo 和必要回归完成后）或 `GITHUB_RELEASE_BLOCKED`（列明具体阻塞）。

最终回复只需给出真实成果，不要再生成大量重复报告。必须包含：

| 验收交付 | 要求 |
|---|---|
| 最终目录树 | 展示实际结构及 B0/M1/M2/M3 模块文件 |
| 迁移与清理统计 | 移动/归档/移除文件数与大小、备份位置；说明仍保留的兼容入口 |
| 算法一致性 | 重构前后差异统计、测试通过数、正式数据覆盖与未运行项 |
| 量化回归 | 现有质量与本轮实测时延分别列出；静态失败如实保留 |
| 安装与运行 | 已实际验证的命令、环境、测试命令、公开样例资源获取方式 |
| GitHub 发布候选 | 拟提交文件清单/体积、忽略项、许可与敏感信息审计、阻塞项 |
| 最终状态 | 真实 `REFACTOR_*`、算法状态及 `GITHUB_*`，不进行远程推送 |

**最终要求：一个正式 Python 包、一条统一 Pipeline、一份在线配置、可独立测试的算法模块、可复现的实验入口、清晰的 GitHub README，以及可回退且不泄露私有资源的工程结构。**
