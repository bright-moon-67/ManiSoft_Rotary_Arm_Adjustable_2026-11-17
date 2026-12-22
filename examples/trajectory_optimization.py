"""Optimize a fixed-base drive sequence and replay it in PyElastica."""
import argparse
from pathlib import Path

import numpy as np
import torch

from experiment_io import ROOT, original, save_json
from diffmanisoft import Simulator, State
from torch.utils.checkpoint import checkpoint


def targets(args, sim):
    if args.csv:
        points = np.loadtxt(args.csv, delimiter=",", ndmin=2)
        if points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
            raise ValueError("Expected at least two finite XYZ rows in mm")
        return points
    goal = np.asarray(args.target)
    t = np.linspace(0, 1, args.steps)
    start = sim.reset().tip_position[0].numpy() * 1000
    if args.path == "reach":
        return np.tile(goal, (args.steps, 1))
    if args.path == "line":
        return start + t[:, None] * (goal - start)
    angle = 2 * np.pi * t
    if args.path == "sine":
        points = start + t[:, None] * (goal - start)
        points[:, 1] += args.radius * np.sin(angle)
        return points
    points = np.tile(goal.astype(float), (args.steps, 1))
    points[:, 0] += args.radius * np.cos(angle)
    points[:, 1] += args.radius * np.sin(angle) * (0.5 if args.path == "ellipse" else 1)
    if args.path == "helix":
        points[:, 2] += args.radius * (1 - 2 * t)
    return points


def constrain(raw, limit):
    previous = torch.zeros_like(raw[0])
    sequence = []
    for value in raw:
        previous = (previous + (value - previous).clamp(-limit, limit)).clamp(0, 1)
        sequence.append(previous)
    return torch.stack(sequence)


def predict_tips(sim, controls):
    if len(controls) <= 6 or not torch.is_grad_enabled():
        return sim.rollout(sim.reset(), controls).tip_position[:, 0] * 1000

    # Rebuild one control interval at a time during backward for long CSV paths.
    def advance(action, *values):
        return tuple(sim.step(State(*values), action))

    state = sim.reset()
    tips = []
    for action in controls:
        state = State(*checkpoint(advance, action, *state))
        tips.append(state.tip_position[0])
    return torch.stack(tips) * 1000


def optimize(sim, target, args):
    raw = torch.nn.Parameter(sim.reset().activation.repeat(len(target), 1, 1, 1))
    if args.optimizer == "adam":
        optimizer = torch.optim.Adam([raw], lr=0.08)
    else:
        optimizer = torch.optim.LBFGS([raw], max_iter=1, line_search_fn="strong_wolfe")
    history = []
    best = None

    def evaluate():
        nonlocal best
        controls = constrain(raw, args.max_delta)
        tips = predict_tips(sim, controls)
        errors = (tips - target).square().sum(-1)
        objective = errors[-1] if args.path == "reach" and not args.csv else errors.mean()
        changes = torch.diff(controls, dim=0, prepend=torch.zeros_like(controls[:1]))
        loss = objective + 0.01 * controls.square().sum() + 0.1 * changes.square().sum()
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite trajectory loss")
        history.append(loss.item())
        if best is None or loss.item() < best[0]:
            best = loss.item(), controls[:, 0].detach().numpy().copy(), tips.detach().numpy().copy()
        return loss

    def closure():
        optimizer.zero_grad()
        loss = evaluate()
        loss.backward()
        if not torch.isfinite(raw.grad).all():
            raise FloatingPointError("Nonfinite drive gradient")
        return loss

    for _ in range(args.iterations):
        optimizer.step(closure)
        with torch.no_grad():
            raw.copy_(constrain(raw, args.max_delta))
    with torch.no_grad():
        evaluate()
    return best[1], best[2], history


def metrics(tips, target, rotation):
    errors = np.linalg.norm(tips - target, axis=1)
    angle = np.arccos(np.clip((np.trace(rotation[-1]) - 1) / 2, -1, 1))
    return dict(final_mm=float(errors[-1]), rmse_mm=float(np.sqrt(np.mean(errors ** 2))),
                max_mm=float(errors.max()), final_angle_to_neutral_deg=float(np.degrees(angle)))


def plot(directory, target, baseline, tips, history, dt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    time = np.arange(1, len(tips) + 1) * dt
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True, constrained_layout=True)
    for i, axis in enumerate(axes):
        axis.plot(time, target[:, i], "k--", label="Target")
        axis.plot(time, baseline[:, i], color="#999999", label="Zero input")
        axis.plot(time, tips[:, i], "o-", color="#00796b", label="Optimized replay")
        axis.set_ylabel("XYZ"[i] + " (mm)")
    axes[0].legend(ncol=3, fontsize=8)
    axes[-1].set_xlabel("Time (s)")
    fig.savefig(directory / "optimized_trajectory.png", dpi=180)
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(7, 4), constrained_layout=True)
    axis.plot(history, "o-", color="#245998")
    axis.set(xlabel="Objective evaluation", ylabel="Loss", yscale="log")
    fig.savefig(directory / "optimization_loss.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=float, nargs=3, default=[8., -4., -430.])
    parser.add_argument("--path", choices=["reach", "line", "circle", "ellipse", "sine", "helix"],
                        default="reach")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--radius", type=float, default=4.)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--optimizer", choices=["adam", "lbfgs"], default="adam")
    parser.add_argument("--max-delta", type=float, default=0.25)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    if args.steps < 2 or args.iterations < 1 or not 0 < args.max_delta <= 1:
        parser.error("Expected steps >= 2, iterations >= 1 and 0 < max-delta <= 1")
    torch.set_num_threads(1)
    sim = Simulator()
    target = targets(args, sim)
    actions, prediction, history = optimize(sim, sim.tensor(target), args)
    delta = np.diff(actions, axis=0, prepend=np.zeros_like(actions[:1]))
    assert actions.min() >= 0 and actions.max() <= 1
    assert np.abs(delta).max() <= args.max_delta + 1e-12
    directory = args.output
    baseline, neutral = original(directory, "baseline", np.zeros_like(actions))
    replay, rotation = original(directory, "optimized", actions)
    dt = sim.arm["control_dt_s"]
    report = dict(path="csv" if args.csv else args.path, optimizer=args.optimizer,
                  iterations=args.iterations, steps=len(actions), control_dt_s=dt,
                  max_delta=args.max_delta, peak_rate_per_s=float(np.abs(delta).max() / dt),
                  baseline=metrics(baseline, target, neutral), optimized=metrics(replay, target, rotation),
                  replay_rmse_mm=float(np.sqrt(np.mean(np.sum((prediction - replay)**2, axis=1)))),
                  loss_evaluations=history)
    np.savez_compressed(directory / "tracking.npz", target_mm=target, prediction_mm=prediction,
                        replay_mm=replay, rates_per_s=delta / dt)
    save_json(directory / "trajectory.json", report)
    plot(directory, target, baseline, replay, history, dt)
    print(report)


if __name__ == "__main__":
    main()
