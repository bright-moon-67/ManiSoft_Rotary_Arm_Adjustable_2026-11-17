# V0.7 运行目录 · 2026-12-22

阶段报告：[docs/V0.7_training.md](../../../docs/V0.7_training.md)

## 快照

- `git.txt`：HEAD 与本地变更；`arm_config.json`：机械臂配置。
- `hardware.txt`：GPU/CPU/PyTorch/CUDA；`torch-packages.txt`、`reference-packages.txt`：依赖冻结。
- `randomization_v1/`：扰动配置快照；`eval_set_metadata.json`、`eval_set_targets.npz`：固定目标集副本。
- 数据集生成命令与日志：`make_eval_set_command.txt`、`make_eval_set.log`。

## 子目录

- `smoke/`：训练/验证/最佳权重保存的冒烟测试。
- `old_weights/<name>/test_eval/`：旧权重在固定测试集上的评估（任务 reach，时域 15）。
- `main_env_steps/`、`main_wall_seconds/`：方法×种子的等环境步数、等墙钟预算训练与测试评估；
  `aggregate/` 为按种子均值/离散汇总；`selected_candidates.json` 仅按验证集选择候选。
- `scaling/h{3,10,25,50,100}/`：BPTT 时域扩容与稳定性检查。
- `robust_training/`、`task_training/`、`deploy/train_*`：联合扰动、形变/切换/跟踪与部署观测训练。
- `robustness/`、`task_results/`、`deploy/eval/`：扰动类别、任务与部署观测评估。
- `closed_loop/`：候选权重导出、原模型（`.venv` PyElastica）与可微模型同目标闭环对比。
- `realtime_final/`：最终候选权重 50 Hz 软件循环与纯推理复测（逐周期 CSV）。
- `run_stage2.sh`、`run_stage3a.sh`、`run_stage3b.sh`：阶段批量命令脚本；`commands.md` 为命令索引。

所有训练目录包含 `train.log`（首行为完整命令）、`train/metrics.json`（配置、曲线、验证选择、
训练成本）、`train/policy.pt`、`train/best_policy.pt` 与 `test_eval/metrics.json`、`evaluation.npz`。
`main_env_steps/campaign_summary_first_attempt.json` 与 `actor_critic_seed*/train_first_attempt.log`
保留 Actor-Critic 修复前失败记录；`robustness.log` 保留了 `evaluate_robustness.py`
首次写 summary 时因嵌套 Path 序列化失败的错误，49 组单评估已全部落盘并用
`examples/aggregate_robustness.py` 重建 `robustness/summary.json` 与 `summary.csv`。
