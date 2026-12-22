# V0.7 命令记录

环境变量统一：`OMP_NUM_THREADS=1 MPLBACKEND=Agg`；Python 为 `.venv-torch/bin/python`
（参考模型闭环使用 `.venv/bin/python`）。各训练/评估目录的 `*.log` 首行也保存完整命令。

## 数据与环境快照

- 目标集：
  `.venv-torch/bin/python examples/make_eval_set.py --count 640 --seed 20261222 --bounds-mm 0 16 -12 4 -27.5 -11.5 --test 100 --val 30 --threshold-mm 1.0 --steps 10 --iterations 15 --stop-reachable 260 --init-logit -1.5 --chunk 0 --lr 0.3 --device cuda --dtype float32 --output results/V0.7/eval_sets`
- 硬件/依赖/配置/源码快照：`hardware.txt`、`torch-packages.txt`、`reference-packages.txt`、
  `git.txt`、`arm_config.json`、`randomization_v1/`、`eval_set_metadata.json`。
- 冒烟测试：`examples/train_policy.py --algorithm bptt --task reach --envs 64 --horizon 3 --updates 1 --chunk 25 --device cuda --dtype float64 --seed 0 --train-dataset results/V0.7/eval_sets/targets.npz --val-dataset results/V0.7/eval_sets/targets.npz --val-split val --val-horizon 15 --eval-every 1 --best-output --output results/V0.7/run-20261222T0548/smoke/bptt`。

## 主对照

- 旧权重：`examples/evaluate_policy.py --policy results/learning/random_reach/<name>/policy.pt --task reach --dataset results/V0.7/eval_sets/targets.npz --split test --horizon 15 --device cuda --dtype float64 --output results/V0.7/run-20261222T0548/old_weights/<name>/test_eval`（bptt/ppo/actor_critic）。
- 等环境步数：`examples/run_v07_campaign.py --output results/V0.7/run-20261222T0548/main_env_steps --dataset results/V0.7/eval_sets/targets.npz --methods bptt ppo actor_critic --seeds 0 1 2 --budget-mode env_steps --env-steps 40960 --envs 1024 --horizon 5 --chunk 25 --eval-horizon 15 --val-horizon 15 --eval-every 4 --device cuda --dtype float64 --group env_steps`。首次运行因截断 Actor-Critic 未 detach 嵌套机械臂状态导致反传错误，记录保留于 `*_first_attempt*`；修复 `diffmanisoft/learning.py` 后以 `--methods actor_critic` 补跑。
- 等墙钟 + 时域扩容：`bash results/V0.7/run-20261222T0548/run_stage2.sh`（墙钟 60 s；BPTT 批量 1024、时域 3/10/25/50/100 单次更新）。
- 后续阶段：`bash results/V0.7/run-20261222T0548/run_stage3a.sh`（扰动/任务/部署训练）与
  `bash results/V0.7/run-20261222T0548/run_stage3b.sh`（候选选择、鲁棒/任务/部署评估、原模型闭环、最终权重 50 Hz 复测）。
- 汇总：`examples/aggregate_campaign.py --root results/V0.7/run-20261222T0548 --output results/V0.7/run-20261222T0548/aggregate`、
  `examples/aggregate_robustness.py --root results/V0.7/run-20261222T0548/robustness`（首次
  `evaluate_robustness.py` 在写入 summary 时因嵌套 Path 序列化失败，49 组单评估已保存，修复后
  用该脚本重建 summary）与
  `examples/summarize_v07.py --run results/V0.7/run-20261222T0548 --output results/V0.7/run-20261222T0548/summary_tables.md`。
- 时域扩容命令见 `run_stage2.sh`；训练脚本在 `scaling/h*/train.log` 首行记录。
