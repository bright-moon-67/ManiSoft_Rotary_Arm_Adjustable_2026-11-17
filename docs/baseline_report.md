# V0.1 固定基座软体臂基准

在项目根目录使用原始 Python 3.12 环境运行。默认生成全部九组数据，可用第二条命令单独复跑指定场景。

```powershell
.venv\Scripts\python.exe benchmarks/reference.py
.venv\Scripts\python.exe benchmarks/reference.py --case T03 T11 --output results/replay
```

默认三段臂共 15 个单元，固定根节点位于世界坐标 (0, 0, −0.115) m。每个场景从静止直杆开始。控制周期 20 ms，每周期 250 个 80 μs 物理子步。通道和段号从 1 开始，未列出的通道输入为零。

| 场景 | 输入与参数 | 终点位置 (mm)，世界坐标 |
|---|---|---|
| T01 | 零驱动，重力作用 | 0, 0, −410.739 |
| T02 | 全段四通道均为 0.3 | 0, 0, −455.126 |
| T03 | 第 1 段通道 1 为 0.6 | −25.602, −27.572, −412.137 |
| T04 | 第 1 段通道 1、2 均为 0.6 | 0, −54.217, −413.091 |
| T05 | 第 1 段通道 1、3 均为 0.6 | 0, 0, −425.519 |
| T06 | 第 i 段通道 i 为 0.4 | −15.303, −20.080, −422.628 |
| T07 | 各段通道 1 为 0.2(1−cos(2πt))，t 以秒计 | −8.387, −9.032, −412.536 |
| T11 | T03 输入，杨氏模量由 2 降至 1.6 MPa | −23.961, −25.804, −412.679 |
| T12 | T07 输入持续 10 s | −23.879, −25.716, −410.518 |

T12 记录 501 帧，其余场景各记录 1 s 共 51 帧。两次独立运行的九组数据逐字段完全一致。各采样时刻根部位置和姿态相对初值的变化、根部线速度和角速度均在 1e−12 容差内。所有记录的动力学量均为有限值。

## 读取与对照

```python
import json
import numpy as np

with np.load("datasets/reference/T03.npz", allow_pickle=False) as data:
    config = json.loads(data["config_json"].item())
    print(data["actions"].shape, data["tip_position_m"][-1])
```

第 k 条 actions 将第 k 帧推进至第 k+1 帧，形状为 [控制步数, 段数, 4]。nodes_m 和 velocity_m_s 使用世界坐标。directors 将世界向量变换到材料坐标，omega_material_rad_s 为材料系角速度。tip_rotation 使用原工程观测接口的末端姿态约定。

activation、rest_sigma 和 rest_kappa_inv_m 记录执行器激活量、自然应变和自然曲率。sigma_at_force_eval、kappa_at_force_eval_inv_m、internal_forces_N 和 internal_torques_Nm 来自最后一个物理子步的力计算阶段，与整步末的位置相差半个物理步。第 0 帧为初始化值。
