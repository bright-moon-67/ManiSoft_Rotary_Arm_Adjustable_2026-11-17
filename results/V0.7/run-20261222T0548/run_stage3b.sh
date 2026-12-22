#!/usr/bin/env bash
# V0.7 stage 3b: evaluation, robustness, deployment, closed-loop and realtime rerun.
set -u
cd /root/rivermind-data/ManiSoft_Rotary_Arm_Adjustable_2026-11-17
RUN=results/V0.7/run-20261222T0548
DATASET=results/V0.7/eval_sets/targets.npz
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTHONUNBUFFERED=1
PY=.venv-torch/bin/python

$PY examples/select_v07_candidates.py --run "$RUN" \
  --output "$RUN/selected_candidates.json" > "$RUN/select_candidates.log" 2>&1
echo SELECT_EXIT=$?
get_path() {
  $PY - "$RUN/selected_candidates.json" "$1" "$2" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
for item in data["selected_per_campaign_method"]:
    if item["campaign"] == sys.argv[2] and item["method"] == sys.argv[3]:
        print(item["weights"])
        raise SystemExit(0)
raise SystemExit(1)
PY
}
BEST=$($PY - "$RUN/selected_candidates.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["overall"]["weights"])
PY
)
RB=$(get_path main_env_steps bptt)
RP=$(get_path main_env_steps ppo)
RA=$(get_path main_env_steps actor_critic)
echo "candidates best=$BEST bptt=$RB ppo=$RP ac=$RA"

# 1. Robustness over none, single-factor, combined and out-of-range categories.
$PY examples/evaluate_robustness.py \
  --output "$RUN/robustness" --dataset "$DATASET" --split test \
  --horizon 15 --device cuda --dtype float64 --seed 0 \
  --policy old_bptt=results/learning/random_reach/bptt/policy.pt \
  --policy old_ppo=results/learning/random_reach/ppo/policy.pt \
  --policy old_actor_critic=results/learning/random_reach/actor_critic/policy.pt \
  --policy retrained_bptt="$RB" \
  --policy retrained_ppo="$RP" \
  --policy retrained_actor_critic="$RA" \
  --policy robust_combined="$RUN/robust_training/combined_bptt_seed0/train/best_policy.pt" \
  > "$RUN/robustness.log" 2>&1
echo ROBUST_EVAL_EXIT=$?

# 2. Deformed reach, target switch and tracking tasks.
for name in bptt ppo actor_critic; do
  mkdir -p "$RUN/task_results/deformed/old_$name"
  $PY examples/evaluate_policy.py \
    --policy results/learning/random_reach/$name/policy.pt \
    --task deformed_reach --initial-deformation 0.5 --dataset "$DATASET" \
    --split test --horizon 15 --device cuda --dtype float64 \
    --output "$RUN/task_results/deformed/old_$name" \
    > "$RUN/task_results/deformed/old_$name.log" 2>&1
  echo DEFORMED_OLD_${name}_EXIT=$?
done
mkdir -p "$RUN/task_results/deformed/trained_bptt"
$PY examples/evaluate_policy.py \
  --policy "$RUN/task_training/deformed_bptt_seed0/train/best_policy.pt" \
  --task deformed_reach --initial-deformation 0.5 --dataset "$DATASET" \
  --split test --horizon 15 --device cuda --dtype float64 \
  --output "$RUN/task_results/deformed/trained_bptt" \
  > "$RUN/task_results/deformed/trained_bptt.log" 2>&1
echo DEFORMED_TRAINED_EXIT=$?

for name in bptt ppo actor_critic; do
  mkdir -p "$RUN/task_results/switch/old_$name"
  $PY examples/evaluate_policy.py \
    --policy results/learning/random_reach/$name/policy.pt \
    --task target_switch --envs 100 --switch-step 10 --horizon 20 \
    --device cuda --dtype float64 --output "$RUN/task_results/switch/old_$name" \
    > "$RUN/task_results/switch/old_$name.log" 2>&1
  echo SWITCH_OLD_${name}_EXIT=$?
done
mkdir -p "$RUN/task_results/switch/trained_bptt"
$PY examples/evaluate_policy.py \
  --policy "$RUN/task_training/switch_bptt_seed0/train/policy.pt" \
  --task target_switch --envs 100 --switch-step 10 --horizon 20 \
  --device cuda --dtype float64 --output "$RUN/task_results/switch/trained_bptt" \
  > "$RUN/task_results/switch/trained_bptt.log" 2>&1
echo SWITCH_TRAINED_EXIT=$?

for path in circle line sine variable_speed; do
  for name in bptt ppo actor_critic; do
    out="$RUN/task_results/tracking/old_${name}_${path}"
    mkdir -p "$out"
    $PY examples/evaluate_policy.py \
      --policy results/learning/random_reach/$name/policy.pt \
      --task tracking --metric tracking --tracking-path "$path" \
      --horizon 25 --speed-m-s 0.06 --path-length-m 0.03 \
      --device cuda --dtype float64 --output "$out" > "$out.log" 2>&1
    echo TRACKING_OLD_${name}_${path}_EXIT=$?
  done
  out="$RUN/task_results/tracking/trained_ppo_${path}"
  mkdir -p "$out"
  $PY examples/evaluate_policy.py \
    --policy "$RUN/task_training/tracking_circle_ppo_seed0/train/policy.pt" \
    --task tracking --metric tracking --tracking-path "$path" \
    --horizon 25 --speed-m-s 0.06 --path-length-m 0.03 \
    --device cuda --dtype float64 --output "$out" > "$out.log" 2>&1
  echo TRACKING_TRAINED_${path}_EXIT=$?
done

# 2b. Communication-delay tracking phase lag (trained circle policy).
out="$RUN/task_results/tracking_comdelay/trained_ppo_circle"
mkdir -p "$out"
$PY examples/evaluate_policy.py \
  --policy "$RUN/task_training/tracking_circle_ppo_seed0/train/policy.pt" \
  --task tracking --metric tracking --tracking-path circle \
  --horizon 25 --speed-m-s 0.06 --path-length-m 0.03 \
  --ranges configs/randomization_v1/communication_delay.json \
  --device cuda --dtype float64 --output "$out" > "$out.log" 2>&1
echo TRACKING_COMDELAY_EXIT=$?

# 3. Deployment observation mappings: zero-shot and retrained.
mkdir -p "$RUN/deploy/eval"
for name in old_bptt old_ppo old_actor_critic candidate_best; do
  case "$name" in
    old_bptt) policy=results/learning/random_reach/bptt/policy.pt ;;
    old_ppo) policy=results/learning/random_reach/ppo/policy.pt ;;
    old_actor_critic) policy=results/learning/random_reach/actor_critic/policy.pt ;;
    candidate_best) policy="$BEST" ;;
  esac
  for variant in filtered action; do
    out="$RUN/deploy/eval/${name}_${variant}"
    mkdir -p "$out"
    if [ "$variant" = filtered ]; then
      vargs="--velocity-source filtered --activation-source sim"
    else
      vargs="--velocity-source true --activation-source action"
    fi
    $PY examples/evaluate_policy.py --policy "$policy" --task reach \
      --dataset "$DATASET" --split test --horizon 15 --device cuda --dtype float64 \
      $vargs --output "$out" > "$out.log" 2>&1
    echo DEPLOY_ZERO_${name}_${variant}_EXIT=$?
  done
done
mkdir -p "$RUN/deploy/eval/retrained_filtered"
$PY examples/evaluate_policy.py \
  --policy "$RUN/deploy/train_filtered_bptt_seed0/train/best_policy.pt" \
  --task reach --dataset "$DATASET" --split test --horizon 15 \
  --device cuda --dtype float64 --velocity-source filtered --activation-source sim \
  --output "$RUN/deploy/eval/retrained_filtered" > "$RUN/deploy/eval/retrained_filtered.log" 2>&1
echo DEPLOY_RETRAINED_FILTERED_EXIT=$?
mkdir -p "$RUN/deploy/eval/retrained_action"
$PY examples/evaluate_policy.py \
  --policy "$RUN/deploy/train_action_bptt_seed0/train/best_policy.pt" \
  --task reach --dataset "$DATASET" --split test --horizon 15 \
  --device cuda --dtype float64 --velocity-source true --activation-source action \
  --output "$RUN/deploy/eval/retrained_action" > "$RUN/deploy/eval/retrained_action.log" 2>&1
echo DEPLOY_RETRAINED_ACTION_EXIT=$?

# 4. Closed-loop reference comparison on three fixed targets.
mkdir -p "$RUN/closed_loop"
$PY examples/export_policy_npz.py "$BEST" "$RUN/closed_loop/policy.npz" \
  > "$RUN/closed_loop/export.log" 2>&1
targets=("8 -4 -430" "0 -4 -430" "9.262 -1.162 -433.915")
for i in 0 1 2; do
  .venv/bin/python examples/closed_loop_reference.py \
    --policy-npz "$RUN/closed_loop/policy.npz" --target-mm ${targets[$i]} \
    --horizon 15 --output "$RUN/closed_loop/reference_$i.json" \
    > "$RUN/closed_loop/reference_$i.log" 2>&1
  echo REFERENCE_${i}_EXIT=$?
  $PY examples/closed_loop_compare.py --policy "$BEST" \
    --target-mm ${targets[$i]} --horizon 15 --device cuda --dtype float64 \
    --output "$RUN/closed_loop/diffmanisoft_$i.json" \
    > "$RUN/closed_loop/diffmanisoft_$i.log" 2>&1
  echo DIFFMANISOFT_${i}_EXIT=$?
done

# 5. Final candidate 50 Hz realtime rerun (CPU and CUDA).
mkdir -p "$RUN/realtime_final"
$PY benchmarks/realtime_control.py --weights final="$BEST" \
  --device cpu cuda --dtype float64 --cycles 10500 \
  --observations results/V0.6.2/observations.npz \
  --output "$RUN/realtime_final" > "$RUN/realtime_final/run.log" 2>&1
echo REALTIME_EXIT=$?
echo STAGE3B_DONE
