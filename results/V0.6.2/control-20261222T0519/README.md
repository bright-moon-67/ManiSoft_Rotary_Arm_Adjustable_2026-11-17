# V0.6.2 运行目录 · 2026-12-22

阶段报告：[docs/V0.6.2_realtime.md](../../../docs/V0.6.2_realtime.md)

- 预录观测：[../observations.npz](../observations.npz)（512 帧 × 22 维，random_reach bptt 策略 CPU FP64 闭环，seed=0）。
- `summary.json`：6 组（3 策略 × CPU/CUDA）接口检查、纯推理（10,000 次）与 50 Hz 循环（10,500 周期）统计。
- `*_cycles.csv`：逐周期计划/实际/各阶段时间戳、唤醒偏差、响应、抖动、超时与漏发标记。
- `*_inference.csv`：10,000 次纯推理逐次延迟。
- `command.txt`、`arm_config.json`、`git.txt`、`hardware.txt`、`*-packages.txt`：命令与环境快照。
