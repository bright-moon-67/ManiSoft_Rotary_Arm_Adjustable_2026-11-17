"""Measure complete multi-step policy updates: sampling, backward and optimizer step."""
import argparse
import gc
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy


def p95(samples):
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, int(round(.95 * (len(ordered) - 1)))))
    return ordered[index]


def measure(args, horizon, mode, chunk):
    device = args.device
    torch.manual_seed(args.seed)
    env = DiffManiSoftEnv(num_envs=args.batch, num_segments=args.sections, device=device,
                          dtype=args.dtype, horizon=horizon, task=args.task,
                          checkpoint_steps=chunk if mode == "checkpoint" else None,
                          seed=args.seed)
    policy = Policy().to(device=env.sim.device, dtype=env.sim.dtype)
    policy.train()
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr)

    def timestamp():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def trial():
        start = timestamp()
        obs = env.reset(seed=args.seed)
        after_reset = timestamp()
        state = env.state
        objective = 0.
        gamma = args.gamma
        for step in range(horizon):
            action = policy(obs).sigmoid()
            state, obs, reward = env.transition(state, action, env.parameters)
            objective = objective + gamma ** step * reward
        after_sampling = timestamp()
        loss = -objective.mean()
        optimizer.zero_grad(set_to_none=True)
        before_backward = timestamp()
        loss.backward()
        after_backward = timestamp()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        after_update = timestamp()
        fresh = all(torch.isfinite(p).all() for p in policy.parameters())
        gradient = torch.isfinite(norm) if norm.numel() == 1 else torch.isfinite(norm).all()
        if not fresh or not bool(gradient):
            raise FloatingPointError("Nonfinite policy parameters or gradient")
        return (after_reset - start, after_sampling - after_reset, after_backward - before_backward,
                after_update - after_backward, after_update - start, float(norm))

    for _ in range(args.warmup):
        trial()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = [trial() for _ in range(args.repeat)]
    columns = list(zip(*samples))
    medians = [statistics.median(column) for column in columns]
    peaks = [p95(column) for column in columns[:5]]
    reset_s, sampling_s, backward_s, update_s, total_s, grad_norm_median = medians
    duration = env.sim.dt * env.sim.substeps * horizon
    return dict(status="ok", reset_s=reset_s, sampling_s=sampling_s, backward_s=backward_s,
                update_s=update_s, total_s=total_s, reset_p95_s=peaks[0], sampling_p95_s=peaks[1],
                backward_p95_s=peaks[2], update_p95_s=peaks[3], total_p95_s=peaks[4],
                grad_norm_median=grad_norm_median, grad_norm_max=max(columns[5]),
                grad_norm_min=min(columns[5]),
                samples=dict(reset_s=list(columns[0]), sampling_s=list(columns[1]),
                             backward_s=list(columns[2]), update_s=list(columns[3]),
                             total_s=list(columns[4]), grad_norm=list(columns[5])),
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
                env_steps_per_s=args.batch * horizon / total_s,
                simulated_s=duration, realtime=duration / total_s,
                substeps_per_control=env.sim.substeps, checkpoint_steps=None if mode == "direct" else chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--sections", type=int, choices=[2, 3, 4], default=3)
    parser.add_argument("--horizon", type=int, nargs="+", default=[1, 5, 10, 25])
    parser.add_argument("--mode", nargs="+", choices=["direct", "checkpoint"], default=["direct", "checkpoint"])
    parser.add_argument("--chunk", type=int, nargs="+", default=[10, 25])
    parser.add_argument("--task", choices=DiffManiSoftEnv.tasks, default="reach")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--gamma", type=float, default=.99)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, default=ROOT / "results/train_performance.json")
    args = parser.parse_args()
    if min([args.batch, args.threads, args.repeat] + args.horizon + args.chunk) < 1 or args.warmup < 0:
        parser.error("Counts must be positive except warmup, which may be zero")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    if args.device == "cuda" and not cuda:
        parser.error("CUDA is not available")
    report = dict(cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, threads=args.threads,
                  seed=args.seed, batch=args.batch, sections=args.sections, dtype=args.dtype,
                  task=args.task, lr=args.lr, gamma=args.gamma, warmup=args.warmup,
                  repeat=args.repeat, gpu=torch.cuda.get_device_name() if cuda else None,
                  gpu_mib=torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else None,
                  rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    for horizon in args.horizon:
        for mode in args.mode:
            chunks = args.chunk if mode == "checkpoint" else [None]
            for chunk in chunks:
                row = dict(horizon=horizon, mode=mode, chunk=chunk)
                try:
                    if chunk is not None and chunk > horizon * 250:
                        row.update(status="skipped", reason="chunk exceeds horizon substeps")
                    else:
                        row.update(measure(args, horizon, mode, chunk))
                except (FloatingPointError, ArithmeticError) as exc:
                    row.update(status="diverged", reason=str(exc)[:500])
                except (MemoryError, RuntimeError) as exc:
                    message = str(exc).lower()
                    if not isinstance(exc, MemoryError) and not any(
                            phrase in message for phrase in ("out of memory", "can't allocate memory",
                                                              "not enough memory")):
                        row.update(status="failed", reason=str(exc)[:500])
                    else:
                        row.update(status="oom", reason=str(exc)[:500])
                gc.collect()
                if args.device == "cuda":
                    torch.cuda.empty_cache()
                report["rows"].append(row)
                temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
                os.replace(temporary, args.output)
                print(row, flush=True)


if __name__ == "__main__":
    main()
