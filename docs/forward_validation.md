# 固定基座可微求解器运行与验证

从项目根目录运行。原模型使用项目 .venv 的 Python 3.12.13。可微模型复用本机 d2l 环境的 Python 3.9.23、PyTorch 1.12.0+cu116 和 NumPy 1.23.5。两个解释器通过 datasets/reference 下的 NPZ 交换数据。

```powershell
$torchPython = Join-Path $env:USERPROFILE '.conda\envs\d2l\python.exe'
& $torchPython examples/forward_simulation.py --device cuda
& $torchPython benchmarks/check_gradients.py
& $torchPython benchmarks/compare_backends.py
```

## 计算约定

原工程的 ExtensibleArm.step 每个控制周期重复 250 次激活更新和 ElasticaSimulator.step。可微模型使用同一时间步长。输入形状为 [B,4S] 或 [B,S,4]，rollout 在最前增加时间维，返回每个控制周期末的状态。初始帧由 reset 单独返回。参数字典支持按环境传入标量，弯曲倍率形状为 [B,S]。改变段数时，沿用网页逻辑，缩短时截取前几段，新增段沿用最后一段的倍率。

世界坐标为右、前、上，材料坐标初始为右、后、下。D 将世界向量变换到材料系，根部 D 固定为 diag(1,−1,−1)。角速度使用材料系，半步更新为 exp(−ω Δt/2)D。相邻单元曲率为 −log(Dᵢ₊₁ Dᵢᵀ)/ℓ，ℓ 为静止单元长度。对数映射适用于相邻转角小于 π 的连续杆。

每个子步先更新一阶激活量，四通道自由应变通过矩阵 [1,−y,−x] 的伪逆映射为伸长和两个弯曲分量。界面自然曲率取两侧平均。截面积 A 为宽乘深，等效圆截面惯性矩 I=A²/(4π)。单元质量 m 均分到两端，转动惯量为 mI/A 乘 diag(1,1,2)。剪切刚度为 27GA/28，轴向刚度为 EA，弯曲刚度为 EI 乘相邻倍率的调和平均，扭转刚度为 2GI。

Position Verlet 半步推进位置与姿态，再按中间构型计算内力、内力矩和重力。角动量方程包含剪切力矩、曲率耦合、陀螺项和伸长率变化。更新速度后施加解析阻尼并清零根部速度，最后再推进半步。实现对应 elastica/rod/cosserat_rod.py、elastica/rod/factory_function.py 和 elastica/dissipation.py。

## 实测范围

CPU float64 采用三段臂。每个控制周期末比较欧氏距离，姿态采用相对旋转矩阵的迹计算角度。下表为各组场景中最大的轨迹 RMSE。

| 场景 | 末端位置 m | 全节点位置 m | 末端姿态 ° |
|---|---:|---:|---:|
| T01–T07、T11，1 s | 1.2632e-11 | 9.7113e-12 | 2.9504e-5 |
| T12，10 s | 1.2499e-10 | 5.4136e-11 | 6.6294e-5 |

两步梯度测试使用末端位置投影 0.7x−0.3y+0.5z，中心差分步长为 1e−4。两个控制周期共 500 个物理步，前后两组各 12 个驱动的相对误差分别为 2.319e−9、8.201e−10。9 个归一化参数的联合相对误差为 3.841e−8，包含杨氏模量、质量、阻尼、执行器时间常数、最大伸长增量、三段弯曲倍率和泊松比。三组余弦相似度均超过 0.999。旋转指数和对数映射通过零角、微小角与一般角的 gradcheck。

RTX 3050 三段臂和 CPU 二、四段臂均完成单周期正向与末端横向位置反传。10 s 对照使用无梯度模式。长时域反传、初始状态梯度和步长收敛性仍待验证。
