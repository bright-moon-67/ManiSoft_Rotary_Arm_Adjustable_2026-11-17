"""Generate split target datasets with an independent gradient-based reachability check."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator


def build_candidates(count, seed, bounds):
    defaults = np.array([8.0, -4.0, -19.5])
    (x0, x1), (y0, y1), (z0, z1) = bounds
    center = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    explicit = [defaults, center]
    for axis in range(3):
        for edge in (0, 1):
            point = list(center)
            limits = bounds[axis]
            point[axis] = limits[edge]
            explicit.append(tuple(point))
    rng = np.random.default_rng(seed)
    random_points = np.stack([rng.uniform(x0, x1, count),
                              rng.uniform(y0, y1, count),
                              rng.uniform(z0, z1, count)], axis=1)
    points = np.concatenate([np.array(explicit, dtype=float), random_points], axis=0)
    keep = np.ones(len(points), dtype=bool)
    for i in range(1, len(points)):
        if np.linalg.norm(points[i] - points[:i], axis=1).min() < 1e-6:
            keep[i] = False
    return points[keep]


def reachability(offsets_mm, rest_m, args):
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    sim = Simulator(device=device, dtype=dtype, batch_size=len(offsets_mm),
                    num_segments=args.sections)
    targets = (torch.as_tensor(rest_m, device=device, dtype=dtype)
               + torch.as_tensor(offsets_mm / 1000, device=device, dtype=dtype))
    raw = torch.nn.Parameter(torch.full((args.steps, len(offsets_mm), args.sections * 4),
                                        float(args.init_logit), device=device, dtype=dtype))
    optimizer = torch.optim.Adam([raw], lr=args.lr)
    state = sim.reset()
    errors = []
    best_error = torch.full((len(offsets_mm),), float("inf"), device=device, dtype=dtype)
    best_actions = None
    for iteration in range(args.iterations):
        optimizer.zero_grad()
        actions = raw.sigmoid().view(args.steps, len(offsets_mm), args.sections, 4)
        checkpoint_steps = None if args.chunk <= 0 else args.chunk
        trajectory = sim.rollout(state, actions, checkpoint_steps=checkpoint_steps)
        error = (trajectory.tip_position[-1] - targets).square().sum(-1).sqrt() * 1000
        detached_error = error.detach()
        improved = detached_error < best_error
        if improved.any():
            best_error = torch.where(improved, detached_error, best_error)
            candidate_actions = actions.detach().clone()
            if best_actions is None:
                best_actions = candidate_actions
            else:
                best_actions = torch.where(improved[None, :, None, None],
                                           candidate_actions, best_actions)
        loss = error.mean()
        loss.backward()
        if not torch.isfinite(raw.grad).all():
            raise FloatingPointError("Nonfinite reachability gradient")
        optimizer.step()
        errors.append(float(error.detach().mean()))
        reachable_now = int((best_error <= args.threshold_mm).sum())
        print(f"reachability {iteration + 1}/{args.iterations} mean_mm={errors[-1]:.3f} "
              f"reachable={reachable_now}/{len(offsets_mm)}", flush=True)
        if args.stop_reachable > 0 and reachable_now >= args.stop_reachable:
            break
    if best_actions is None:
        best_actions = raw.sigmoid().view(args.steps, len(offsets_mm), args.sections, 4).detach()
    error_mm = torch.full((len(offsets_mm),), float("inf"), device="cpu", dtype=torch.float64)
    # Re-evaluate saved best actions in one batch to confirm terminal errors.
    with torch.no_grad():
        trajectory = sim.rollout(state, best_actions)
        error_mm = (trajectory.tip_position[-1] - targets).norm(dim=-1) * 1000
    return best_actions.detach().cpu(), error_mm.detach().cpu(), errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20261222)
    parser.add_argument("--bounds-mm", type=float, nargs=6,
                        default=[-14., 26., -22., 14., -32., -4.])
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--val", type=int, default=30)
    parser.add_argument("--threshold-mm", type=float, default=.5)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--init-logit", type=float, default=-1.5)
    parser.add_argument("--stop-reachable", type=int, default=0,
                        help="Stop once this many candidates pass the threshold (0 disables)")
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--lr", type=float, default=.15)
    parser.add_argument("--sections", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--output", type=Path, default=ROOT / "results/V0.7/eval_sets")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    bounds = [(args.bounds_mm[2 * index], args.bounds_mm[2 * index + 1]) for index in range(3)]
    offsets = build_candidates(args.count, args.seed, bounds)
    sim = Simulator(device="cpu", dtype=torch.float64)
    rest_m = sim.reset().tip_position[0].detach().numpy()
    actions, error_mm, history = reachability(offsets, rest_m, args)
    reachable = error_mm <= args.threshold_mm
    indices = np.flatnonzero(reachable.numpy())
    if len(indices) < args.test + args.val:
        raise SystemExit(f"Only {len(indices)} reachable targets under {args.threshold_mm} mm; "
                         f"need at least {args.test + args.val}")
    rng = np.random.default_rng(args.seed + 1)
    shuffled = rng.permutation(indices)
    test_indices = np.sort(shuffled[:args.test])
    val_indices = np.sort(shuffled[args.test:args.test + args.val])
    train_indices = np.sort(shuffled[args.test + args.val:])
    args.output.mkdir(parents=True, exist_ok=True)
    targets_m = rest_m + offsets / 1000
    np.savez_compressed(args.output / "targets.npz",
                        offsets_mm=offsets, targets_m=targets_m, rest_tip_m=rest_m,
                        reachable=reachable.numpy(), error_mm=error_mm.numpy(),
                        commands=actions.numpy(), train_indices=train_indices,
                        val_indices=val_indices, test_indices=test_indices)
    center = (np.array(args.bounds_mm[0::2]) + np.array(args.bounds_mm[1::2])) / 2
    radial = np.linalg.norm(offsets - center, axis=1)
    report = dict(
        seed=args.seed, generation=dict(type="uniform box plus center/axis extremes",
                                        bounds_mm=args.bounds_mm, count=len(offsets)),
        reachability=dict(method="Adam on per-step command trajectory through differentiable simulator",
                          threshold_mm=args.threshold_mm, steps=args.steps,
                          iterations=len(history), planned_iterations=args.iterations,
                          stop_reachable=args.stop_reachable, init_logit=args.init_logit,
                          chunk=args.chunk, lr=args.lr,
                          device=args.device, dtype=args.dtype,
                          reachable_count=int(len(indices)),
                          mean_error_mm=float(error_mm[reachable].mean()),
                          loss_history=history),
        splits=dict(train=int(len(train_indices)), val=int(len(val_indices)),
                    test=int(len(test_indices))),
        test_coverage=dict(radial_mm_min=float(radial[test_indices].min()),
                           radial_mm_max=float(radial[test_indices].max()),
                           radial_mm_mean=float(radial[test_indices].mean()),
                           positive_x=int((offsets[test_indices, 0] > center[0]).sum()),
                           negative_x=int((offsets[test_indices, 0] <= center[0]).sum()),
                           positive_y=int((offsets[test_indices, 1] > center[1]).sum()),
                           negative_y=int((offsets[test_indices, 1] <= center[1]).sum())),
    )
    (args.output / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("splits", "test_coverage")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
