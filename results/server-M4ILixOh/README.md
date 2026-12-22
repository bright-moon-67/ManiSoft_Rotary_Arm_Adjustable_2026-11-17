# 固定基座软体臂服务器复测 · 2026-12-22

项目相对路径为 results/server-M4ILixOh。沿用现有环境，两个解释器均为 Python 3.12.13。原模型 .venv 使用项目内 elastica，训练 .venv-torch 继承系统包，PyTorch 2.12.1+cu130。RTX 4090 D，24564 MiB，驱动 580.95.05。详见 ref.txt、torch.txt、gpu.txt 和 arm_config.json。可微脚本设置 OMP_NUM_THREADS=1，MPLBACKEND=Agg。

- 九份参考数据与三份权重齐全。未核对迁移包摘要，未逐一重跑九场景。
- CPU 与 CUDA 的 forward_simulation 末端位置一致至 1e-14 m，驱动导数有限且非零。check_batch、check_learning、check_gradients 均正常退出。CPU 两步驱动梯度最大相对误差 2.900e-9，材料与执行器 3.807e-8。
- 原模型回放 results/reach_lbfgs/optimized.npz，六帧逐坐标最大偏差 2.615e-12 mm，阈值 0.001 mm。终点距 (8, −4, −430) mm 为 0.164094 mm。delta.log 按此顺序记录两值。
- random_reach，4 环境，3 步，seed 42，CPU 零更新重载。eval、ppo、actor_critic 的 RMSE 分别为 18.273960、18.958214、17.556706 mm，与各自交付记录相差均小于 3e-13 mm。
- 同等规模 CUDA FP64 BPTT 从头训练 3 轮，验证 RMSE 从 15.534275 降到 14.876353 mm。奖励、梯度范数及全部评估数组有限，已保存权重。train.log 末行依次为脚本运行时间 27.44 s（含前后评估，已导入 torch）和 PyTorch 峰值分配 18.89 MiB（仅张量）。CPU 和 CUDA 的随机目标可能不同。尚未确定收敛性和最大训练规模。

## CUDA 单控制周期性能

默认三段，每周期 250 子步，分块长度 10，预热 1 次，测量 3 次，正反向分别取中位数。详见 smoke.json。

|环境数|精度|模式|总耗时 ms|环境控制步/s|
|---|---|---|---|---|
|1|float64|infer|370.90|2.70|
|1|float32|infer|369.23|2.71|
|1|float64|checkpoint|2517.15|0.40|
|1|float32|checkpoint|2527.03|0.40|
|16|float64|infer|372.59|42.94|
|16|float32|infer|372.28|42.98|
|16|float64|checkpoint|2595.43|6.16|
|16|float32|checkpoint|2573.49|6.22|

下一步先补齐单子步和长时域梯度验收，再测完整 40 组性能矩阵和多周期训练峰值。50 Hz 需独立测量从状态输入到控制输出的延迟。
