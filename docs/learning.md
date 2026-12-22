# V0.7 固定基座策略训练

在项目根目录使用 PyTorch 环境运行。下面三组实验使用相同初始化、相同训练目标序列和独立的固定评估种子。

```powershell
$torchPython = Join-Path $env:USERPROFILE '.conda\envs\d2l\python.exe'
& $torchPython benchmarks/check_learning.py
foreach ($algorithm in 'bptt','ppo','actor_critic') {
    & $torchPython examples/train_policy.py --algorithm $algorithm --task random_reach --envs 4 --horizon 3 --updates 3
}
& $torchPython examples/train_policy.py --load results/learning/random_reach/bptt/policy.pt --updates 0 --task random_reach --horizon 3 --envs 4
```

结果位于 `results/learning/<任务>/<算法>/`。训练保存权重 policy.pt、指标 metrics.json 和评估序列 evaluation.npz，包含驱动、目标、实际位置及误差。指定 `--output` 可以分开保存不同试验。仅评估时默认写入单独子目录。固定目标通过 `--target-mm 8 -4 -430` 设置，程序内部使用米。

## 两种调用方式

```python
from diffmanisoft import DiffManiSoftEnv

env = DiffManiSoftEnv(num_envs=4, num_segments=3, horizon=3, checkpoint_steps=25)
obs = env.reset(seed=42)
action = obs.new_full((4, 12), 0.2, requires_grad=True)
next_state, next_obs, reward = env.transition(env.state, action, env.parameters)
(-reward.mean()).backward()
obs, score, terminated, info = env.step(action.detach())
```

函数式 transition 保留梯度，调用方传递返回的状态。step 在无梯度模式下更新环境。所有环境同步到达时域上限后调用 reset。每段输入四个 [0,1] 驱动。观测依次为目标减带噪末端位置（乘 50）、带噪末端相对根部位置（乘 2）、末端速度、进度和分段激活。奖励为真实位置误差（米）平方范数乘 −2500，再减去实际驱动均方值的 0.001 倍。第一个动作对应轨迹第一行，返回观测指向下一目标。

任务包括 reach、random_reach、tracking、moving_target 和 robust。tracking 默认沿半径 5 mm 的圆运动。调用 `env.reset(trajectory=points)` 可传入 [时间,3] 或 [时间,批量,3] 的世界坐标序列。策略根据每段的相对位置、段数及激活共享网络权重，支持 2、3、4 段。

robust 要求 `--ranges` 指向 JSON，按参数名给出绝对上下界。可用字段为 youngs_modulus_pa、section_mass_kg、section_bending_scales、damping、chamber_time_constant_s、max_length_ratio、drive_gain、noise_std_m、delay_steps 和 payload_kg。分段刚度系数和每通道增益分别独立采样，延迟单位为整数控制周期，负载建模为末节点集中质量。范围由用户给定，测试脚本中的数值只用于功能检查。

## 短训练记录

CPU float64，4 个环境，3 个控制周期（60 ms），3 轮采样。指标为 4 个独立评估目标上所有采样点的三维位置 RMSE。

| 训练方式 | 初始 mm | 训练后 mm | 末步平均误差 mm |
|---|---:|---:|---:|
| BPTT | 19.015 | 18.274 | 15.727 |
| PPO | 19.015 | 18.958 | 16.662 |
| 短时域 Actor-Critic | 19.015 | 17.557 | 14.802 |

BPTT 每轮更新一次，PPO 每轮使用四次全批量更新，Actor-Critic 在每个短片段末更新并在非终止边界引入价值估计。计算预算不同，此次实验只检查训练与回放流程。重新加载 BPTT 权重后复现三段评估指标，并成功运行四段移动目标。跨构型精度、长时域收敛、实机扰动分布仍需独立实验。
