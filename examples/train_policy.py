"""Train or evaluate a shared fixed-base arm policy on batched simulations."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy, differentiable_update, evaluate, ppo_update


def load_targets(path, split):
    with np.load(path) as data:
        targets = data["targets_m"]
        key = f"{split}_indices"
        if key in data.files:
            targets = targets[data[key]]
    return np.asarray(targets)


def target_paths(targets, horizon):
    return np.tile(np.asarray(targets)[None], (horizon, 1, 1))


def evaluate_targets(policy, env, paths, horizon, seed=None):
    policy.eval()
    with torch.inference_mode():
        obs = env.reset(seed=seed, trajectory=paths)
        errors = []
        for _ in range(horizon):
            action = policy(obs).sigmoid().clamp(0, 1)
            obs, _, _, info = env.step(action)
            errors.append(info["error_mm"].detach().cpu().numpy())
    policy.train()
    errors = np.stack(errors)
    window = min(10, horizon)
    last_max = errors[-window:].max(axis=0)
    return dict(rmse_mm=float(np.sqrt(np.mean(errors ** 2))),
                final_mm=float(errors[-1].mean()),
                last10_max_mean_mm=float(last_max.mean()),
                success_rate_1mm=float((last_max <= 1.0).mean()),
                errors_mm=errors.tolist())


def gpu_utilization():
    function = getattr(torch.cuda, "utilization", None)
    if function is None:
        return None
    try:
        value = function()
        return None if value is None else float(value)
    except Exception:  # noqa: BLE001 - utilization is best effort
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["bptt", "ppo", "actor_critic"], default="bptt")
    parser.add_argument("--task", choices=DiffManiSoftEnv.tasks, default="reach")
    parser.add_argument("--sections", type=int, choices=[2, 3, 4], default=3)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--updates", type=int, default=5)
    parser.add_argument("--segment", type=int, default=2)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--target-mm", type=float, nargs=3)
    parser.add_argument("--ranges", type=Path, help="JSON object of absolute [min,max] intervals")
    parser.add_argument("--load", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tracking-path", choices=["circle", "line", "sine", "variable_speed"],
                        default="circle")
    parser.add_argument("--speed-m-s", type=float)
    parser.add_argument("--path-length-m", type=float)
    parser.add_argument("--initial-deformation", type=float, default=0.0)
    parser.add_argument("--switch-step", type=int)
    parser.add_argument("--velocity-source", choices=["true", "filtered"], default="true")
    parser.add_argument("--activation-source", choices=["sim", "action"], default="sim")
    parser.add_argument("--train-dataset", type=Path)
    parser.add_argument("--val-dataset", type=Path)
    parser.add_argument("--val-split", default="val")
    parser.add_argument("--env-steps", type=int)
    parser.add_argument("--wall-seconds", type=float)
    parser.add_argument("--val-horizon", type=int, default=0,
                        help="Validation horizon; defaults to the training horizon")
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--best-output", action="store_true")
    args = parser.parse_args()
    if min(args.envs, args.horizon, args.segment, args.chunk) < 1 or args.updates < 0:
        parser.error("Positive counts required, updates may be zero for evaluation")
    if not 0 <= args.gamma <= 1 or not 0 < args.lr < float("inf"):
        parser.error("Expected 0 <= gamma <= 1 and a positive finite learning rate")
    if args.train_dataset and args.task in ("tracking", "moving_target", "target_switch"):
        parser.error("Target datasets apply to positioning tasks only")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    directory = args.output or ROOT / "results" / "learning" / args.task / args.algorithm
    if not args.updates and args.output is None:
        directory = directory / f"evaluation_{args.sections}sections"
    ranges = json.loads(args.ranges.read_text(encoding="utf-8")) if args.ranges else {}
    target = np.array(args.target_mm) / 1000 if args.target_mm else None
    env = DiffManiSoftEnv(num_envs=args.envs, num_segments=args.sections, device=args.device,
                          dtype=args.dtype, horizon=args.horizon, task=args.task, target=target,
                          checkpoint_steps=args.chunk, randomization=ranges,
                          tracking_path=args.tracking_path, speed_m_s=args.speed_m_s,
                          path_length_m=args.path_length_m,
                          initial_deformation=args.initial_deformation,
                          switch_step=args.switch_step,
                          velocity_source=args.velocity_source,
                          activation_source=args.activation_source)
    policy = Policy().to(device=env.sim.device, dtype=env.sim.dtype)
    if args.load:
        policy.load_state_dict(torch.load(args.load, map_location=env.sim.device))
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)
    validation_seed = args.seed + 1000000
    before, _ = evaluate(env, policy, validation_seed)

    val_horizon = args.val_horizon or args.horizon
    train_targets = load_targets(args.train_dataset, "train") if args.train_dataset else None
    val_targets = load_targets(args.val_dataset, args.val_split) if args.val_dataset else None
    val_env = None
    val_paths = None
    if val_targets is not None:
        val_task = "reach" if args.task in ("robust", "target_switch") else args.task
        val_env = DiffManiSoftEnv(num_envs=len(val_targets), num_segments=args.sections,
                                  device=args.device, dtype=args.dtype, horizon=val_horizon,
                                  task=val_task, checkpoint_steps=args.chunk,
                                  randomization=ranges,
                                  initial_deformation=args.initial_deformation,
                                  tracking_path=args.tracking_path,
                                  velocity_source=args.velocity_source,
                                  activation_source=args.activation_source)
        val_paths = target_paths(val_targets, val_horizon)

    started = time.perf_counter()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        peak_before = torch.cuda.memory_allocated() / 2**20
    else:
        peak_before = None
    utilization = []
    stop_sampling = threading.Event()

    def sample():
        while not stop_sampling.is_set():
            value = gpu_utilization()
            if value is not None:
                utilization.append(value)
            stop_sampling.wait(.5)

    sampler = threading.Thread(target=sample, daemon=True) if args.device == "cuda" else None
    if sampler is not None:
        sampler.start()
    history = []
    validation_curve = []
    best_state = None
    best_metric = None
    best_metric_dict = None
    updates_done = 0
    try:
        while updates_done < args.updates:
            if args.env_steps is not None and updates_done * args.envs * args.horizon >= args.env_steps:
                break
            if args.wall_seconds is not None and time.perf_counter() - started >= args.wall_seconds:
                break
            if train_targets is not None:
                start = (updates_done * args.envs) % len(train_targets)
                selection = [train_targets[(start + j) % len(train_targets)] for j in range(args.envs)]
                paths = target_paths(np.stack(selection), args.horizon)
                obs = env.reset(seed=args.seed + updates_done, trajectory=paths)
            else:
                obs = env.reset(seed=args.seed + updates_done)
            if args.algorithm == "ppo":
                reward, gradient = ppo_update(env, policy, optimizer, obs, args.gamma)
            else:
                segment = args.segment if args.algorithm == "actor_critic" else None
                reward, gradient = differentiable_update(env, policy, optimizer, obs, args.gamma, segment)
            updates_done += 1
            entry = dict(update=updates_done, reward=reward, gradient_norm=gradient,
                         env_steps=updates_done * args.envs * args.horizon,
                         wall_s=time.perf_counter() - started)
            if val_env is not None and (args.eval_every <= 0 or updates_done % args.eval_every == 0):
                check = evaluate_targets(policy, val_env, val_paths, val_horizon, validation_seed)
                entry["val"] = {key: value for key, value in check.items() if key != "errors_mm"}
                validation_curve.append(dict(update=updates_done, **entry["val"]))
                metric_key = (-check["success_rate_1mm"], check["rmse_mm"])
                if best_metric is None or metric_key < best_metric:
                    best_metric = metric_key
                    best_metric_dict = dict(entry["val"])
                    best_state = {key: value.detach().clone() for key, value in policy.state_dict().items()}
            history.append(entry)
            print(entry, flush=True)
    finally:
        stop_sampling.set()
        if sampler is not None:
            sampler.join()

    after, rollout = evaluate(env, policy, validation_seed)
    directory.mkdir(parents=True, exist_ok=True)
    if updates_done:
        torch.save(policy.state_dict(), directory / "policy.pt")
        if args.best_output and best_state is not None:
            torch.save(best_state, directory / "best_policy.pt")
    np.savez_compressed(directory / "evaluation.npz", **{k: v.cpu().numpy() for k, v in rollout.items()})
    wall_s = time.perf_counter() - started
    peak_after = torch.cuda.max_memory_allocated() / 2**20 if args.device == "cuda" else None
    if args.algorithm == "ppo":
        optimizer_updates = updates_done * 4
    elif args.algorithm == "actor_critic":
        optimizer_updates = updates_done * ((args.horizon + args.segment - 1) // args.segment)
    else:
        optimizer_updates = updates_done
    report = dict(options=dict(vars(args), resolved_val_horizon=val_horizon), ranges=ranges,
                  validation_seed=validation_seed,
                  before=before, after=after, history=history, validation_curve=validation_curve,
                  best_validation=best_metric_dict,
                  training_cost=dict(optimizer_updates=optimizer_updates,
                                     outer_updates=updates_done,
                                     env_steps=updates_done * args.envs * args.horizon,
                                     gradient_horizon=(args.segment if args.algorithm == "actor_critic"
                                                       else (1 if args.algorithm == "ppo"
                                                             else args.horizon)),
                                     gradient_mode=("truncated" if args.algorithm == "actor_critic"
                                                    else ("one_step" if args.algorithm == "ppo"
                                                          else ("checkpoint_recompute"
                                                                if args.chunk > 0 else "direct"))),
                                     wall_s=wall_s,
                                     env_steps_per_s=(updates_done * args.envs * args.horizon
                                                      / wall_s if wall_s > 0 else None),
                                     peak_gpu_mib=peak_after,
                                     peak_gpu_delta_mib=(peak_after - peak_before
                                                         if None not in (peak_after, peak_before)
                                                         else None),
                                     gpu_utilization_mean=(float(np.mean(utilization))
                                                           if utilization else None),
                                     gpu_utilization_max=(float(np.max(utilization))
                                                          if utilization else None),
                                     device=args.device))
    (directory / "metrics.json").write_text(json.dumps(report, default=str, indent=2, allow_nan=False),
                                           encoding="utf-8")
    print(before, after)


if __name__ == "__main__":
    main()
