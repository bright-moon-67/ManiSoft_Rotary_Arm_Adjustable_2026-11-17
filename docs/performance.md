# V0.6 固定基座批量求解

在项目根目录使用可微环境运行。下列命令对应本次单次计时，去掉预热和重复参数后默认预热 1 次、测量 3 次，分别取正向与反向时间中位数。

```powershell
$torchPython = Join-Path $env:USERPROFILE '.conda\envs\d2l\python.exe'
& $torchPython benchmarks/check_batch.py
& $torchPython benchmarks/performance.py --warmup 0 --repeat 1
```

使用 `--sections 2 3 4` 分拓扑测量。每个批次内使用独立初速度、驱动、质量、模量、分段弯曲刚度、阻尼、时间常数与自由伸长比。默认三段，输入为 [时间, 批量, 3, 4]，也支持最后两维展平。基座固定，批内所有环境共用法兰偏置。

| 调用 | 用途 |
|---|---|
| `sim.infer(state, actions, params)` | 仅推理 |
| `sim.rollout(state, actions, params)` | 直接反向传播 |
| `sim.rollout(state, actions, params, checkpoint_steps=10)` | 每 10 个物理子步保留边界状态，反传时重算，末块可短于 10 步 |
| `sim.rollout(state, actions, params, truncate_every=5)` | 每 5 个控制周期断开状态梯度，得到近似梯度 |

基准支持 `--mode infer direct checkpoint`。用 `--horizon` 设置控制周期数，`--chunk` 设置每块物理子步数。输出默认写到 [performance.json](../results/performance.json)，可用 `--output` 指定新文件。每组完成后保存。CUDA 不可用时记录 skipped，内存分配失败记录 oom。

## 计时口径

本机使用 Ryzen 7 6800H、单 CPU 计算线程和 RTX 3050 Laptop 4 GB。PyTorch 1.12.0+cu116，Python 3.9.23。每个环境推进 20 ms，共 250 个 80 μs 子步。反传目标是批内末端位置平方和，求导对象是完整驱动序列。计时前后同步 CUDA。显存为 PyTorch 峰值已分配量，单位 MiB。

环境控制步/s 等于批量乘控制周期数除以正反向总秒数。实时倍率等于单个环境的仿真时长除以总秒数。推理只计正向。单次无预热结果用于检查运行范围，包含首次调用开销。

## 检查范围

`check_batch.py` 已通过 2、3、4 段独立环境与批量对照，23 个子步按 10、10、3 分块。核对了状态、驱动梯度、初速度梯度及六类参数梯度。两控制周期测试验证推理、完整反传与截断反传的前向位置一致，截断后末步目标对首步动作的梯度为零。

本机 PyTorch 缺少 `torch.compile`。专用 CUDA/Triton 内核、通用离散伴随求解器和隐式或多速率积分仍待开发。PCS 决策需要结合训练时域和目标吞吐量，目前保留完整杆模型。
