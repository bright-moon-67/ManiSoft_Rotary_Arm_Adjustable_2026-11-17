#!/usr/bin/env bash
# V0.7 stage 2: equal wall-clock comparison and horizon scaling.
set -u
cd /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17
RUN=results/V0.7/run-20261222T0548
DATASET=results/V0.7/eval_sets/targets.npz
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1

.venv-torch/bin/python examples/run_v07_campaign.py \
  --output "$RUN/main_wall_seconds" --dataset "$DATASET" \
  --methods bptt ppo actor_critic --seeds 0 1 2 \
  --budget-mode wall_seconds --wall-seconds 60 \
  --envs 1024 --horizon 5 --chunk 25 --eval-horizon 15 \
  --val-horizon 15 --eval-every 4 --device cuda --dtype float64 \
  --group wall_seconds > "$RUN/main_wall_seconds.log" 2>&1
echo WALL_EXIT=$?

for h in 3 10 25 50 100; do
  mkdir -p "$RUN/scaling/h$h"
  .venv-torch/bin/python examples/train_policy.py \
    --algorithm bptt --task reach --envs 1024 --horizon "$h" --updates 1 \
    --chunk 25 --device cuda --dtype float64 --seed 0 \
    --train-dataset "$DATASET" --val-dataset "$DATASET" --val-split val \
    --val-horizon 15 --eval-every 1 --best-output \
    --output "$RUN/scaling/h$h/train" > "$RUN/scaling/h$h/train.log" 2>&1
  echo "SCALING_H${h}_EXIT=$?"
done > "$RUN/scaling.log" 2>&1
cat "$RUN/scaling.log"
echo STAGE2_DONE
