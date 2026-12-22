# 吊装柔性臂仿真台 · 可调参数归档版

版本日期 **2026-11-17**。

用于吊装柔性臂的动力学、动作检查以及后续控制算法接入。浏览器显示三维姿态和读数，Python 求解器计算重力、惯性、阻尼、伸缩、弯曲和扭转。可切换 **2、3、4 段**，对应 **8、12、16 路驱动**。

## 安装和启动

将 ZIP 解压到可写目录。使用 **64 位 CPython 3.12**。首次安装需要从 PyPI 下载依赖，装好后可在本机离线使用。

Windows 在解压后包含本 README 的目录打开 PowerShell，运行以下命令。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B web_server.py
```

若 Python 安装未提供 `py`，用 3.12 解释器的完整路径替换第一行中的 `py -3.12`。例如通过 `& '完整路径/python.exe' -m venv .venv` 建立环境。依赖安装以后，也可双击 `start_ui.cmd` 打开浏览器和仿真服务。

Linux 或 macOS 可用对应的解释器路径。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B web_server.py
```

终端显示 `Soft arm UI ready` 后打开 [本地仿真台](http://127.0.0.1:18766/)。首次启动需要编译数值内核。使用 `--port` 可选择其他本机端口，在运行终端按 Ctrl+C 停止。

## 参数和单位

| 参数 | 归档默认值 | 定义与单位 |
| --- | --- | --- |
| 段数 | 3 | 从横梁向末端编号，各段四路驱动。可切换 2、3、4 段 |
| 等效杨氏模量 | 2 MPa | 统一材料基准，界面为 MPa，配置 `youngs_modulus_pa` 为 Pa |
| 各段弯曲刚度 | 100%、2.5%、2.5% | 当前材料基准弯曲刚度的倍率。100% 对应配置值 1.0，只调对应段的横向弯曲分量 |
| 单段质量 | 500 g | 所有段共用的质量，配置 `section_mass_kg` 为 kg，同步改变分布重力与惯性 |
| 最大伸长率 | 150% | 满输入自由长度占原长的百分比，配置 `max_length_ratio` 为 1.5。原长 98.5 mm 时对应满输入自由长度 147.75 mm，净伸长率为 50% |
| 云台角 | 0°、0°、0° | 角 1 为绕 Z 回转，角 2 为前后摆动，角 3 为绕软臂自转。单位为度 |
| 驱动通道 | 0 | 各段四路，UI 为 0–100%，Python 接口为归一化 0–1 |

质量可调 200–1000 g，最大长度比例可调 100%–200%，杨氏模量可调 0.1–10 MPa，分段弯曲倍率可调 2%–100%。在浏览器输入数值后按回车，运行时由求解器应用。在顶部切换段数会复位姿态、驱动和仿真时间，并带入材料设置。

零位坐标为 +X 向右、+Y 向前、+Z 向上。法兰相对云台摆轴的偏置为 115 mm。角 1 和角 3 为右正左负，各为 −180° 至 180°，角 2 为前正后负，范围 −90° 至 90°。从上俯视截面，后排从左到右是 3、4，前排是 2、1。尺寸、驱动设定和初值存放在 `arm_config.json`。悬挂后读到的各段实际长度还包含受力产生的伸缩。

## 从 Python 使用

```python
import numpy as np
from arm_sim import ExtensibleArm

arm = ExtensibleArm()
state = arm.reset()
u = np.zeros(arm.command_shape)
u[0, :2] = 1.0
state = arm.step(u, gimbal_angles_deg=[0, 0, 0])
print(state.tip_position_m, state.section_lengths_m)
```

仿真控制周期为 20 ms。位置、角速度和质量分别使用米、弧度每秒和千克。输入按段从上至下，每段按通道 1–4 排列。

在 Windows 用 `.\.venv\Scripts\python.exe -B demo.py --output runs/check` 运行可重复的自检和 50 Hz 记录。输出目录使用新名称。可选地安装 `requirements-render.txt`，再加 `--render` 导出 MP4 和预览图。

## 依赖与来源

ZIP 提供应用源码、默认配置、浏览器资源、验证脚本和求解器源码。浏览器资源由本机 Python 进程提供。数值依赖固定在 `requirements.txt`。视频输出使用额外的 Matplotlib 与 ImageIO-FFmpeg。

`elastica/` 来自当前环境的 PyElastica 0.3.2 源码，基于提交 `d55e86dc0bd1b46b3b8ca88cd460b71392f7c655`，包含原环境在 `mesh/mesh_initializer.py` 和 `modules/contact.py` 中的兼容改动。许可证在 `LICENSE-PyElastica.txt`。本地入口使用 `physics_stepper.py` 逐步推进 PositionVerlet。[PyElastica 项目](https://github.com/GazzolaLab/PyElastica)
