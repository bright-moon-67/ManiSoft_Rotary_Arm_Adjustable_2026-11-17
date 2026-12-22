# DiffManiSoft 服务器迁移与开发交付

2026 年 12 月 22 日 · 固定基座软体臂 · 已推进至 V0.7 短训练验证

**迁移时请传输当前工作区。** 核对时 Git HEAD 为 `29848c5 Initial commit`，新增求解器、实验脚本、数据、权重和文档仍未跟踪，`ui/scene.js` 有本地修改。单独克隆该提交会缺少这些内容。本文更新了[早期交付记录](delivery_2026-12-22.md)中 V0.5–V0.7 的状态。工程范围以 [AGENTS.md](../AGENTS.md) 为准，阶段目标见[原计划](../reference/plan1.md)。

目标环境暂按 Linux x86_64、Bash、单张 RTX 4090 24 GB 编写。当前实测来自 Windows、Ryzen 7 6800H、RTX 3050 Laptop 4 GB。服务器型号、驱动、权限及安装路径待现场核对。下列 Linux 命令属于迁移方案，4090 性能和服务器兼容性待实测。

## 1. 迁移范围与交接顺序

1. 在 Windows 项目根目录打包源码、原始模型、基准、结果和权重，传到服务器并核对摘要。
2. 在 Linux 新目录解压，分别建立原模型环境和可微训练环境。先跑 CPU 正向、梯度及独立回放，再跑 CUDA。
3. 用已交付策略复现固定种子的评估结果，完成一次短训练，最后测批量性能。每次复测写入独立目录。
4. 首轮服务器开发优先测长时域梯度、显存和端到端耗时，再扩大训练规模。V0.1–V0.4 的剩余验收项见第 7 节。

| 必需内容 | 作用 |
|---|---|
| 根目录 Python 文件、[配置](../arm_config.json)、requirements*.txt、LICENSE-PyElastica.txt、elastica/ | 原模型、固定安装位姿、内置 PyElastica 源码与许可 |
| [diffmanisoft/](../diffmanisoft/)、[benchmarks/](../benchmarks/)、[examples/](../examples/) | 可微求解器、控制、学习、验证与训练入口 |
| [datasets/reference/](../datasets/reference/) | T01–T07、T11、T12 共九个独立 NPZ |
| [results/](../results/) | 轨迹、回放、辨识、性能记录和三组策略权重 |
| ui/、启动脚本、README.md、AGENTS.md、docs/、reference/ | 网页资源、开发边界和阶段依据 |

### Windows 端传输

从包含 `arm_config.json` 的项目根目录执行。替换登录名和主机名。归档写到上级目录，以下命令只传输项目文件，Git 历史与本机虚拟环境留在原机。

```powershell
$remoteHost = 'user@server'
$archive = '..\diffmanisoft-20261222.tar.gz'
tar.exe -czf $archive --exclude=.git --exclude=.venv --exclude=__pycache__ --exclude='*.pyc' --exclude='*.nbc' --exclude='*.nbi' --exclude='.env*' .
Get-FileHash -Algorithm SHA256 -LiteralPath $archive
scp $archive "${remoteHost}:~/"
```

### Linux 端接收

将 `sha256sum` 的结果与 Windows 输出逐位比较。摘要一致后，在新目录解压。以下代码块依次在同一 Bash 会话执行。

```bash
cd "$HOME"
sha256sum diffmanisoft-20261222.tar.gz
```

```bash
mkdir "$HOME/diffmanisoft-20261222" &&
  cd "$HOME/diffmanisoft-20261222" &&
  tar -xzf "$HOME/diffmanisoft-20261222.tar.gz"
ls arm_config.json elastica/__init__.py diffmanisoft/environment.py
ls datasets/reference/*.npz results/learning/random_reach/*/policy.pt
nvidia-smi
```

期望列出 9 个基准和 bptt、ppo、actor_critic 三个权重。若同名目录已存在，换用新的空目录后再解压。

## 2. 环境和运行约定

| 环境 | 本机已运行版本 | Linux 迁移方案 |
|---|---|---|
| 原始仿真 | Python 3.12.13、NumPy 1.26.0、SciPy 1.15.2、Numba 0.61.0、llvmlite 0.44.0 | Python 3.12，按 [requirements.txt](../requirements.txt) 安装，使用项目内 elastica/ |
| 可微计算 | Python 3.9.23、PyTorch 1.12.0+cu116、NumPy 1.23.5、SciPy 1.13.1、Matplotlib 3.5.1 | 候选为 Python 3.11、PyTorch 2.5.1 cu121、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.8.4 |

下面假设服务器提供 python3.12、python3.11、venv 和支持 CUDA 12.1 运行时的 NVIDIA 驱动。若计算平台提供其他 CUDA 镜像，按平台驱动选择匹配的 PyTorch 构建，并记录实际版本。可微环境升级后必须复查梯度和策略回放。

```bash
python3.12 -m venv .venv
python3.11 -m venv .venv-torch
.venv/bin/python -m pip install -r requirements.txt
.venv-torch/bin/python -m pip install numpy==1.26.4 scipy==1.13.1 matplotlib==3.8.4
.venv-torch/bin/python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
```

每次重新登录后，从项目根目录执行以下初始化。原模型子进程通过 `MANISOFT_REFERENCE_PYTHON` 查找解释器。使用绝对路径，避免子进程切换工作目录后找不到环境。

```bash
export MANISOFT_REFERENCE_PYTHON="$PWD/.venv/bin/python"
REF="$MANISOFT_REFERENCE_PYTHON"
PY="$PWD/.venv-torch/bin/python"
export MPLBACKEND=Agg
RUN=$(mktemp -d "$PWD/results/server-XXXXXXXX")
echo "$RUN"
"$REF" -c 'import sys, elastica, arm_sim; print(sys.version, elastica.__file__)'
"$PY" -c 'import sys, torch, diffmanisoft; print(sys.version, torch.__version__, torch.version.cuda, torch.cuda.is_available())'
"$REF" -m pip freeze > "$RUN/reference-packages.txt"
"$PY" -m pip freeze > "$RUN/torch-packages.txt"
nvidia-smi > "$RUN/gpu.txt"
cp arm_config.json "$RUN/"
```

原模型导入路径应指向当前项目中的 elastica/。如果 CUDA 返回 False，先完成 CPU 检查，记录 GPU 未验证。记录 RUN 的实际路径以便后续查看日志。

## 3. 首轮验收

### 3.1 CPU 与原模型回放

```bash
"$PY" examples/forward_simulation.py --device cpu
"$PY" benchmarks/check_batch.py
"$PY" benchmarks/check_learning.py
"$PY" benchmarks/check_gradients.py
"$REF" examples/replay_sequence.py results/reach_lbfgs/optimized.npz "$RUN/replay.npz"
"$PY" - "$RUN/replay.npz" <<'PY'
import sys
import numpy as np
with np.load(sys.argv[1]) as actual, np.load("results/reach_lbfgs/optimized_replay.npz") as saved:
    tip = actual["tip_mm"]
    assert tip.shape == saved["tip_mm"].shape == (6, 3)
    assert np.isfinite(tip).all()
    print("max replay delta, mm", np.linalg.norm(tip - saved["tip_mm"], axis=1).max())
    print("final target error, mm", np.linalg.norm(tip[-1] - [8, -4, -430]))
    np.testing.assert_allclose(tip, saved["tip_mm"], rtol=0, atol=1e-3)
PY
```

检查脚本应正常退出，末端梯度有限且非零。回放终点误差约 0.164 mm。这里的 0.001 mm 是迁移复测建议的逐坐标差异阈值。若超限，优先检查配置快照、单位、时间步、原始环境和加载的 elastica 路径。

完整双后端对照包含 T12 的 10 秒仿真，可单独运行。需要重建基准时使用独立输出位置。compare_backends.py 固定读取随项目交付的 datasets/reference/。

```bash
"$PY" benchmarks/compare_backends.py > "$RUN/compare.log"
"$REF" benchmarks/reference.py --case T03 T11 --output "$RUN/reference"
```

### 3.2 策略加载和短训练

```bash
"$PY" examples/train_policy.py --task random_reach --algorithm bptt --envs 4 --horizon 3 --updates 0 --seed 42 --load results/learning/random_reach/bptt/policy.pt --output "$RUN/eval"
"$PY" examples/forward_simulation.py --device cuda
"$PY" examples/train_policy.py --device cuda --dtype float64 --task random_reach --algorithm bptt --envs 4 --horizon 3 --updates 3 --seed 42 --output "$RUN/train"
```

CPU 评估可对照 [BPTT 记录](../results/learning/random_reach/bptt/metrics.json)，末步平均误差约 15.727 mm，整体 RMSE 约 18.274 mm。GPU 与不同版本的随机数结果可能变化。训练检查输出 policy.pt、metrics.json、evaluation.npz，并检查奖励、梯度和位置有限。仅保存网络权重，`--load` 会重新建立优化器。评估用 `--updates 0`。同一输出路径重复运行会改写结果。

### 3.3 性能复测

```bash
"$PY" benchmarks/performance.py --device cuda --batch 1 16 --warmup 1 --repeat 3 --output "$RUN/smoke.json"
"$PY" benchmarks/performance.py --device cpu cuda --batch 1 16 64 256 1024 --dtype float64 float32 --mode infer checkpoint --horizon 1 --chunk 10 --warmup 1 --repeat 3 --output "$RUN/performance.json"
```

完整矩阵应有 40 行，分别统计 ok、oom、skipped。若显存不足，优先减小批量、时域，再比较分块长度。仅在独立训练试验中使用截断反传，它会切断早期状态梯度。服务器大规模训练前，单独测量多控制周期训练峰值和每轮耗时。

## 4. 控制、辨识和学习入口

以下命令把结果写入 RUN。轨迹优化和系统辨识脚本当前使用 CPU，二者均会按需调用原模型。可直接指定 CUDA 的入口为 forward_simulation、performance 和 train_policy。

```bash
"$PY" examples/trajectory_optimization.py --target 8 -4 -430 --optimizer lbfgs --steps 6 --iterations 7 --output "$RUN/reach"
"$PY" examples/trajectory_optimization.py --path line --optimizer lbfgs --steps 6 --iterations 4 --output "$RUN/line"
"$PY" examples/trajectory_optimization.py --csv results/waypoints.csv --iterations 3 --output "$RUN/csv"
"$PY" examples/system_identification.py --case ID01 ID06 --output "$RUN/id"
"$PY" examples/train_policy.py --algorithm ppo --task random_reach --device cuda --envs 4 --horizon 3 --updates 3 --output "$RUN/ppo"
"$PY" examples/train_policy.py --algorithm actor_critic --segment 2 --task random_reach --device cuda --envs 4 --horizon 3 --updates 3 --output "$RUN/ac"
```

- 轨迹可选 reach、line、circle、ellipse、sine、helix。CSV 无表头，每行世界坐标 X,Y,Z，单位 mm，每行一个控制周期。optimized.npz 包含完整驱动与配置，optimized_replay.npz 为原模型独立回放，trajectory.json 收录误差和损失。
- ID01–ID03 使用可微后端合成数据，ID04–ID06 使用 PyElastica 数据。训练和验证使用独立驱动。fit.npz 保存灵敏度矩阵与验证轨迹，report.json 保存参数、奇异值及误差。相同目录内的多个辨识任务会共享汇总文件，批量提交时分别指定输出目录。
- 学习任务与随机化字段见[学习说明](learning.md)。robust 需要提供 `--ranges` JSON。传感器噪声、负载及参数范围需结合实测确定。现有跨段策略可加载到 2、3、4 段模型，跨构型精度待验证。

### 网页与远程使用

服务器首轮使用命令行。Windows 的 start_*.cmd 依赖本机环境。[reach_server.py](../reach_server.py) 中 TORCH_PYTHON 固定指向 Windows d2l 的 python.exe，Linux 上启用到达和 MPC 网页前需改为可配置的可微解释器路径。`MANISOFT_REFERENCE_PYTHON` 只控制实验脚本调用原模型的方向。网页服务绑定本机回环地址，远程浏览可通过 SSH 端口转发。原版 demo.py 含云台动作，固定基座检查使用 benchmarks/reference.py。

## 5. 模型边界与数据格式

- 使用默认零角度安装和法兰偏置。根节点 (0, 0, −0.115) m，根单元材料轴矩阵 diag(1,−1,−1)，根部线速度与角速度为零。仅软体臂参与控制、优化、辨识及策略训练。
- 每段长 98.5 mm，5 个杆单元。默认三段、15 个单元、16 个节点。驱动归一化到 [0,1]，每段四通道。单步输入 [B,S,4] 或 [B,4S]，rollout 在最前增加时间维。原模型回放序列为 [T,S,4]，学习评估文件中的动作是 [T,B,4S]，跨入口使用需选定环境并重排。
- 世界坐标取右、前、上，内部使用 m、s、kg、Pa，网页与目标命令行使用 mm。80 μs 物理步长，250 子步组成 20 ms 控制周期。参考 NPZ 含初始帧，rollout 从第一控制周期末开始。半步内力与整步末状态要按时刻对齐。

## 6. 已交付结果和证据

| 工作 | 已记录结果 | 适用范围 |
|---|---|---|
| [固定基座基准](baseline_report.md) | 9 组数据，重复生成逐字段一致 | T01–T07、T11、T12，跳过云台运动 |
| [动力学与梯度](forward_validation.md) | 1 秒最大末端 RMSE 1.2632×10⁻¹¹ m，双控制步驱动梯度相对误差最高 2.319×10⁻⁹ | 三段 CPU float64，仿真后端对照 |
| [定点到达](../results/reach_lbfgs/trajectory.json) | 原模型回放从 21.199 mm 降至 0.164 mm | 单目标 (8,−4,−430) mm，6 个控制周期 |
| [直线跟踪](../results/line/trajectory.json) | RMSE 从 12.794 mm 降至 2.851 mm | 0.12 s 短轨迹，其他轨迹见 results/ 各子目录 |
| [七参数辨识](../results/ID06/report.json) | 独立轨迹 RMSE 从 3.733 mm 降至 7.79×10⁻¹⁰ mm | 无噪声仿真，最大与最小奇异值约为 71.11 和 0.00309，弱敏感方向需带噪复测 |
| [批量性能](../results/performance.json) | 40 组通过，1024 环境 GPU FP32 推理 540.17、分块反传 136.07 环境控制步/s，后者峰值 179.70 MiB | RTX 3050 Laptop，单周期，无预热、单次计时 |
| [学习流程](learning.md) | BPTT、PPO、短时域 Actor-Critic 的评估 RMSE 分别为 18.274、18.958、17.557 mm | 4 环境、3 控制步、3 轮采样，更新预算不同，尚无收敛结论 |
| [MPC 原型](mpc_demo.md) | 单次闭环末采样误差 0.099 mm | 0.24 s 仿真耗时约 72 s，50 Hz 实时性待测 |

上述结果用于迁移回归。24 GB 显存能承载的训练批量需按完整策略、时域和反传方式实测。50 Hz 在线控制要求从状态输入到驱动输出的整轮计算在 20 ms 内完成，批量吞吐量与单环境延迟应分别报告。

## 7. 后续开发优先级

| 顺序 | 工作 | 完成依据 |
|---|---|---|
| P0 迁移验收 | 保存环境、GPU、配置、日志，核对回放、梯度和策略重载 | 第 3 节各项结果可追溯，列出失败或跳过的组合 |
| P0 补齐基础验证 | 完成 V0.1 物理与坐标说明、V0.2 映射秩及零空间、V0.3 单子步中间量对照 | 对齐半步应变、内力、力矩与整步状态，覆盖 2、3、4 段 |
| P0 长时域数值验收 | V0.4 按 1、5、10、25、50、100 控制步核对驱动、初始状态和物理参数梯度，扫描 40、80、100、160、200 μs | 记录误差、NaN/Inf、发散边界、显存和耗时，保留 80 μs 基准 |
| P0 控制与辨识 | V0.5 增加长轨迹、目标集合、带噪辨识和独立验证，补齐第一期统一验收报告 | 汇总定位成功率、跟踪误差、控制变化率、参数不确定性及无法可靠恢复的方向 |
| P1 性能 | V0.6 测多时域 FP32/FP64 和直接/分块反传，按热点评估编译、CUDA Graphs、融合内核及离散伴随 | 对比正确性、训练吞吐、单步延迟和显存，再决定是否启动 PCS |
| P1 学习 | V0.7 扩大多种子训练，按相同交互步数和计算预算对比三种策略，再推进 SHAC、世界模型混合训练 | 留出目标与扰动集，报告成功率、RMSE、控制平滑性、泛化和训练成本 |
| 后续集成 | V1.0 统一网页、双后端叠加、轨迹导入导出、策略回放、实机 CSV/NPZ 接口及 ID07 | 取得实机数据后校准坐标、时间同步、负载与执行器参数 |

接手时建议首先交付一份服务器复测记录，包含 GPU 型号、驱动、两个解释器依赖、RUN 路径、偏差和训练规模上限。当前 V0.5–V0.7 已有可运行入口，第一期全项验收和实机验证仍待完成。
