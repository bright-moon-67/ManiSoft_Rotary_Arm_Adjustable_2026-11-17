# V0.6.1 运行目录 · 2026-12-22

阶段报告：[docs/V0.6.1_performance.md](../../../docs/V0.6.1_performance.md)

| 文件/目录 | 内容 |
|---|---|
| `performance_sweep.json/.csv/.log` | 40 组批量扫描（CPU/CUDA × 批量 1/16/64/256/1024 × FP32/FP64 × 推理/分块反传，1 次预热 3 次计时） |
| `performance_repeat30.json/.csv/.log` | 批量 1、CPU/CUDA、两种精度、推理/分块反传，10 次预热 30 次计时 |
| `performance_selected_b1024.json/.csv/.log` | 入选批量 1024，CUDA，两种精度、推理/分块反传，10 次预热 30 次计时 |
| `profile_*/summary.json` | PyTorch Profiler 时间线、内核统计、注解跨度与 cProfile 热点 |
| `profile_*/key_averages.txt` | 关键算子平均表 |
| `profile_*/cprofile*.txt/.prof` | Python 函数热点 |
| `optimize/summary.json` | torch.compile、CUDA Graph、组合路径的计时与数值一致性；含冻结容差与有限差分 |
| `optimize/optimize.log` | 正式优化验证日志（修复 CUDA Graph 静态材料生命周期后） |
| `optimize/optimize_first_attempt_failed_json.log` | 首次运行（发现图回放 NaN 与 JSON NaN 序列化失败）保留记录 |
| `train_performance.json/.log` | 批量 1024、时域 1/5/10/25、直接/分块反传、块长 10/25 的采样/反传/更新分段计时 |
| `check_gradients.log` | 复跑梯度检查输出 |
| `arm_config.json`、`git.txt`、`hardware.txt`、`*-packages.txt` | 配置快照、源码状态、硬件与依赖 |
| `command*.txt`、`optimize_command.txt`、`train_performance_command.txt` | 实际执行命令 |

复现顺序（项目根目录，`OMP_NUM_THREADS=1 MPLBACKEND=Agg`）：

1. `benchmarks/performance.py --device cpu cuda --batch 1 16 64 256 1024 --dtype float64 float32 --mode infer checkpoint --warmup 1 --repeat 3 --seed 0 --threads 1 --output results/V0.6.1/<run>/performance_sweep.json`
2. 同脚本 `--device cpu cuda --batch 1 --warmup 10 --repeat 30` 与 `--device cuda --batch 1024 --warmup 10 --repeat 30`
3. `benchmarks/profile_simulator.py`（各配置 `--cycles 1`）
4. `TORCHINDUCTOR_CACHE_DIR=<run>/inductor_cache benchmarks/optimize_simulator.py --batch 1 1024 --dtype float32 float64 --chunk 10 --warmup 10 --repeat 30 --output <run>/optimize`
5. `benchmarks/train_performance.py --batch 1024 --horizon 1 5 10 25 --mode direct checkpoint --chunk 10 25 --device cuda --dtype float64 --warmup 1 --repeat 2 --output <run>/train_performance.json`
