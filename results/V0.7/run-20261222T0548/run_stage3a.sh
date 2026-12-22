#!/usr/bin/env bash
# V0.7 stage 3a: robust, task and deployment-observation training.
set -u
cd /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17
RUN=results/V0.7/run-20261222T0548
DATASET=results/V0.7/eval_sets/targets.npz
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
PY=.venv-torch/bin/python

mkdir -p "$RUN/robust_training/combined_bptt_seed0" \
         "$RUN/task_training/deformed_bptt_seed0" \
         "$RUN/task_training/switch_bptt_seed0" \
         "$RUN/task_training/tracking_circle_ppo_seed0" \
         "$RUN/deploy/train_filtered_bptt_seed0" \
         "$RUN/deploy/train_action_bptt_seed0"

$PY examples/train_policy.py --algorithm bptt --task reach \
  --envs 1024 --horizon 5 --updates 100000 --env-steps 40960 --chunk 25 \
  --device cuda --dtype float64 --seed 0 \
  --ranges configs/randomization_v1/combined.json \
  --train-dataset "$DATASET" --val-dataset "$DATASET" --val-split val \
  --val-horizon 15 --eval-every 4 --best-output \
  --output "$RUN/robust_training/combined_bptt_seed0/train" \
  > "$RUN/robust_training/combined_bptt_seed0/train.log" 2>&1
echo ROBUST_EXIT=$?

$PY examples/train_policy.py --algorithm bptt --task deformed_reach \
  --envs 1024 --horizon 5 --updates 100000 --env-steps 40960 --chunk 25 \
  --device cuda --dtype float64 --seed 0 --initial-deformation 0.5 \
  --train-dataset "$DATASET" --val-dataset "$DATASET" --val-split val \
  --val-horizon 15 --eval-every 4 --best-output \
  --output "$RUN/task_training/deformed_bptt_seed0/train" \
  > "$RUN/task_training/deformed_bptt_seed0/train.log" 2>&1
echo DEFORMED_EXIT=$?

$PY examples/train_policy.py --algorithm bptt --task target_switch \
  --envs 1024 --horizon 20 --updates 2 --chunk 25 \
  --device cuda --dtype float64 --seed 0 \
  --output "$RUN/task_training/switch_bptt_seed0/train" \
  > "$RUN/task_training/switch_bptt_seed0/train.log" 2>&1
echo SWITCH_EXIT=$?

$PY examples/train_policy.py --algorithm ppo --task tracking \
  --envs 1024 --horizon 25 --updates 8 --chunk 25 \
  --device cuda --dtype float64 --seed 0 \
  --tracking-path circle --speed-m-s 0.06 --path-length-m 0.03 \
  --output "$RUN/task_training/tracking_circle_ppo_seed0/train" \
  > "$RUN/task_training/tracking_circle_ppo_seed0/train.log" 2>&1
echo TRACKING_EXIT=$?

$PY examples/train_policy.py --algorithm bptt --task reach \
  --envs 1024 --horizon 5 --updates 100000 --env-steps 40960 --chunk 25 \
  --device cuda --dtype float64 --seed 0 \
  --velocity-source filtered --activation-source sim \
  --train-dataset "$DATASET" --val-dataset "$DATASET" --val-split val \
  --val-horizon 15 --eval-every 4 --best-output \
  --output "$RUN/deploy/train_filtered_bptt_seed0/train" \
  > "$RUN/deploy/train_filtered_bptt_seed0/train.log" 2>&1
echo FILTERED_EXIT=$?

$PY examples/train_policy.py --algorithm bptt --task reach \
  --envs 1024 --horizon 5 --updates 100000 --env-steps 40960 --chunk 25 \
  --device cuda --dtype float64 --seed 0 \
  --velocity-source true --activation-source action \
  --train-dataset "$DATASET" --val-dataset "$DATASET" --val-split val \
  --val-horizon 15 --eval-every 4 --best-output \
  --output "$RUN/deploy/train_action_bptt_seed0/train" \
  > "$RUN/deploy/train_action_bptt_seed0/train.log" 2>&1
echo ACTION_EXIT=$?
echo STAGE3A_DONE
