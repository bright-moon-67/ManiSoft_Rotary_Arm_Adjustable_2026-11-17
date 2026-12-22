"""Evaluate a saved policy on fixed targets, trajectory classes or perturbation ranges."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy


class PositionPI:
    """Fixed-target controller for the default three-section arm at 50 Hz."""

    def __init__(self, initial_obs):
        # Reach starts at rest. Observation columns 0:3 are (goal - tip) * 50 in SI.
        self.offset_mm = initial_obs[:, :3] * 20
        self.integral_mm = torch.zeros_like(self.offset_mm)
        self.kp = initial_obs.new_tensor([8., 8., .65])
        # Approximate steady displacement (mm) per unit differential X/Y
        # and common extension drive, calibrated with constant input steps.
        signs = initial_obs.new_tensor([[-1, 1, 1, -1],
                                        [-1, -1, 1, 1],
                                        [-1, -1, -1, -1]])
        self.allocation = signs / initial_obs.new_tensor([[240.], [260.], [149.]])

    def __call__(self, obs):
        error_mm = obs[:, :3] * 20
        correction = self.offset_mm + self.kp * error_mm + self.integral_mm
        self.integral_mm.add_(error_mm, alpha=.1).clamp_(-6., 6.)
        section_drive = (correction @ self.allocation).clamp(0., 1.)
        return section_drive.repeat(1, 3)


def load_policy(path, device, dtype):
    policy = Policy().to(device=device, dtype=dtype)
    policy.load_state_dict(torch.load(path, map_location=device))
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def percentile(values, fraction):
    if len(values) == 0:
        return None
    ordered = np.sort(np.asarray(values))
    index = min(len(ordered) - 1, max(0, int(math.ceil(fraction * len(ordered))) - 1))
    return float(ordered[index])


def summarize(values):
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return dict(count=0)
    return dict(count=int(values.size), mean=float(values.mean()),
                median=float(np.median(values)), p95=percentile(values, .95),
                max=float(values.max()), min=float(values.min()))


def positioning_metrics(errors_mm, tips_mm, targets_mm):
    steps, batch = errors_mm.shape
    window = min(10, steps)
    last = errors_mm[-window:]
    last_max = last.max(axis=0)
    success = last_max <= 1.0
    initial = tips_mm[0]
    final_target = targets_mm[-1]
    direction = final_target - initial
    norm = np.linalg.norm(direction, axis=1, keepdims=True)
    direction = np.divide(direction, norm, out=np.zeros_like(direction), where=norm > 1e-12)
    projection = np.einsum("tbi,bi->tb", tips_mm - final_target[None], direction)
    overshoot = np.maximum(0., projection.max(axis=0))
    settling = []
    for index in range(batch):
        within = errors_mm[:, index] <= 1.0
        start = None
        for step in range(steps):
            if within[step:].all():
                start = step
                break
        settling.append(start if start is not None else steps)
    return dict(
        horizon=steps, final_error_mm=summarize(errors_mm[-1]),
        last10_max_error_mm=summarize(last_max),
        success_rate_1mm=float(success.mean()),
        success_count=int(success.sum()), total=int(batch),
        settling_step=summarize(settling),
        settling_time_s_mean=float(np.mean(settling) * 0.02),
        overshoot_mm=summarize(overshoot),
        rmse_mm=float(np.sqrt(np.mean(errors_mm ** 2))),
        per_target_success=[bool(x) for x in success],
        per_target_last10_max_mm=last_max.tolist(),
    )


def tracking_metrics(errors_mm, tips_mm, targets_mm, dt=0.02):
    steps, batch = errors_mm.shape
    lags = []
    for index in range(batch):
        best_lag, best_error = 0, float("inf")
        for lag in range(-5, 6):
            if lag >= 0:
                predicted, reference = tips_mm[lag:, index], targets_mm[:steps - lag, index]
            else:
                predicted, reference = tips_mm[:steps + lag, index], targets_mm[-lag:, index]
            if len(predicted) < max(2, steps // 2):
                continue
            error = float(np.sqrt(np.mean(np.sum((predicted - reference) ** 2, axis=-1))))
            if error < best_error:
                best_lag, best_error = lag, error
        lags.append(best_lag)
    return dict(
        horizon=steps, rmse_mm=float(np.sqrt(np.mean(errors_mm ** 2))),
        p95_error_mm=percentile(errors_mm.ravel(), .95),
        max_error_mm=float(errors_mm.max()),
        final_error_mm=summarize(errors_mm[-1]),
        phase_lag_steps=summarize(lags),
        phase_lag_ms_mean=float(np.mean(lags) * dt * 1000),
    )


def evaluate(args):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    use_pi = getattr(args, "position_pi", False)
    if use_pi and (args.task != "reach" or args.sections != 3 or args.initial_deformation):
        raise ValueError("Position PI requires three-section reach from rest")
    policy = None if use_pi else load_policy(args.policy, device, dtype)
    ranges = json.loads(args.ranges.read_text(encoding="utf-8")) if args.ranges else {}

    # Determine target batch and trajectory override.
    if args.dataset:
        with np.load(args.dataset) as data:
            targets = data["targets_m"]
            key = f"{args.split}_indices"
            indices = data[key] if key in data.files else None
        if indices is not None:
            targets = targets[indices]
        if args.limit:
            targets = targets[:args.limit]
        batch = len(targets)
        paths = np.tile(targets[None], (args.horizon, 1, 1))
    else:
        batch = args.envs
        paths = None

    env = DiffManiSoftEnv(num_envs=batch, num_segments=args.sections, device=args.device,
                          dtype=args.dtype, horizon=args.horizon, task=args.task,
                          randomization=ranges, checkpoint_steps=args.chunk,
                          seed=args.seed, tracking_path=args.tracking_path,
                          speed_m_s=args.speed_m_s, path_length_m=args.path_length_m,
                          initial_deformation=args.initial_deformation,
                          switch_step=args.switch_step,
                          velocity_source=args.velocity_source,
                          activation_source=args.activation_source)
    with torch.inference_mode():
        obs = env.reset(seed=args.seed, trajectory=paths)
        if use_pi:
            policy = PositionPI(obs)
        actions, tips, target_rows, errors = [], [], [], []
        for _ in range(args.horizon):
            action = policy(obs) if use_pi else policy(obs).sigmoid().clamp(0, 1)
            obs, reward, done, info = env.step(action)
            actions.append(action.detach().cpu().numpy())
            tips.append(info["tip_m"].detach().cpu().numpy() * 1000)
            target_rows.append(info["target_m"].detach().cpu().numpy() * 1000)
            errors.append(info["error_mm"].detach().cpu().numpy())
    actions = np.stack(actions)
    tips = np.stack(tips)
    target_rows = np.stack(target_rows)
    errors = np.stack(errors)
    variation = float(np.mean(np.sqrt(np.mean(np.diff(actions, axis=0) ** 2, axis=(0, 2)))))
    saturation = float(np.mean((actions <= 0.01) | (actions >= 0.99)))
    metric_type = args.metric or ("tracking" if args.task in ("tracking", "moving_target") else "positioning")
    metrics = tracking_metrics(errors, tips, target_rows) if metric_type == "tracking" else \
        positioning_metrics(errors, tips, target_rows)
    metrics.update(action_variation_rms=variation, saturation_ratio=saturation,
                   task=args.task, metric_type=metric_type, split=args.split,
                   horizon=args.horizon, batch=batch)
    args.output.mkdir(parents=True, exist_ok=True)
    sequence = {}
    for key, value in getattr(env, "parameters", {}).items():
        if isinstance(value, torch.Tensor):
            sequence[f"param_{key}"] = value.detach().cpu().numpy()
    for field in ("noise", "bias", "drift", "velocity_noise", "delay_schedule"):
        value = getattr(env.state, field, None)
        if isinstance(value, torch.Tensor):
            sequence[f"state_{field}"] = value.detach().cpu().numpy()
    np.savez_compressed(args.output / "evaluation.npz", actions=actions, tips_mm=tips,
                        targets_mm=target_rows, error_mm=errors, **sequence)
    report = dict(options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                  ranges=ranges, randomization_sequence=sorted(sequence), metrics=metrics)
    (args.output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    controller = parser.add_mutually_exclusive_group(required=True)
    controller.add_argument("--policy", type=Path)
    controller.add_argument("--position-pi", action="store_true",
                            help="Use calibrated position feedback for three-section reach from rest")
    parser.add_argument("--task", choices=DiffManiSoftEnv.tasks, default="reach")
    parser.add_argument("--metric", choices=["positioning", "tracking"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--envs", type=int, default=1)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--tracking-path", choices=["circle", "line", "sine", "variable_speed"],
                        default="circle")
    parser.add_argument("--speed-m-s", type=float)
    parser.add_argument("--path-length-m", type=float)
    parser.add_argument("--initial-deformation", type=float, default=0.0)
    parser.add_argument("--switch-step", type=int)
    parser.add_argument("--velocity-source", choices=["true", "filtered"], default="true")
    parser.add_argument("--activation-source", choices=["sim", "action"], default="sim")
    parser.add_argument("--sections", type=int, choices=[2, 3, 4], default=3)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args)


if __name__ == "__main__":
    main()
