"""Measure fixed-base batched rollouts, including synchronized CUDA backward."""
import argparse
import gc
from itertools import product
import json
import os
from pathlib import Path
import platform
import statistics
import sys
import time

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator


def p95(samples):
    """Nearest-rank 95th percentile for small sample counts."""
    ordered = sorted(samples)
    index = max(0, min(len(ordered) - 1, int(round(.95 * (len(ordered) - 1)))))
    return ordered[index]


def cpu_peak_mib():
    """Process high-water RSS in MiB (monotonic, so report per-group deltas too)."""
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    if resource is not None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def inputs(sim, horizon):
    scale = torch.linspace(.95, 1.05, sim.batch, dtype=sim.dtype, device=sim.device)
    pattern = torch.arange(horizon * sim.sections * 4, device=sim.device)
    commands = (0.1 + 0.04 * (pattern % 9).to(sim.dtype)).view(horizon, 1, sim.sections, 4)
    actions = commands * scale[None, :, None, None]
    parameters = {k: sim.arm[k] * scale for k in
                  ("youngs_modulus_pa", "damping", "chamber_time_constant_s", "max_length_ratio")}
    mass = sim.arm.get("section_mass_kg")
    if mass is None:
        mass = sim.area * sim.arm["density_kg_m3"] * sim.arm["segment_length_m"]
    parameters["section_mass_kg"] = scale * mass
    scales = list(sim.arm.get("section_bending_scales") or [1.0])
    factors = (scales + [scales[-1]] * sim.sections)[:sim.sections]
    parameters["section_bending_scales"] = scale[:, None] * sim.tensor(factors)
    state = sim.reset()
    state.velocity[:, -1, 0] = (scale - 1) * 0.01
    return state, actions, parameters


def measure(args, device, dtype, batch, mode, sections):
    sim = Simulator(device=device, dtype=dtype, batch_size=batch, num_segments=sections)
    state, actions, parameters = inputs(sim, args.horizon)
    grad = mode != "infer"
    actions.requires_grad_(grad)
    chunk = args.chunk if mode == "checkpoint" else None

    def timestamp():
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def trial():
        start = timestamp()
        if grad:
            result = sim.rollout(state, actions, parameters, checkpoint_steps=chunk)
            objective = result.tip_position[-1].square().sum()
        else:
            result = sim.infer(state, actions, parameters)
        middle = timestamp()
        if grad:
            derivative, = torch.autograd.grad(objective, actions)
        end = timestamp()
        if not all(torch.isfinite(v).all() for v in result):
            raise FloatingPointError("Nonfinite state")
        if grad and not torch.isfinite(derivative).all():
            raise FloatingPointError("Nonfinite gradient")
        return middle - start, end - middle if grad else 0.

    for _ in range(args.warmup):
        trial()
    rss_before = cpu_peak_mib()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    samples = [trial() for _ in range(args.repeat)]
    forwards, backwards = zip(*samples)
    totals = [a + b for a, b in samples]
    forward, backward, elapsed = (statistics.median(forwards), statistics.median(backwards),
                                  statistics.median(totals))
    rss_after = cpu_peak_mib()
    duration = sim.dt * sim.substeps * args.horizon
    return dict(status="ok", forward_s=forward, backward_s=backward if grad else None,
                total_s=elapsed, forward_p95_s=p95(forwards),
                backward_p95_s=p95(backwards) if grad else None,
                total_p95_s=p95(totals),
                peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
                peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else None,
                cpu_peak_rss_mib=rss_after, cpu_rss_delta_mib=(rss_after - rss_before
                                                               if None not in (rss_after, rss_before) else None),
                env_steps_per_s=batch * args.horizon / elapsed, realtime=duration / elapsed,
                simulated_s=duration, substeps_per_control=sim.substeps, checkpoint_steps=chunk)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    parser.add_argument("--device", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--dtype", nargs="+", choices=["float32", "float64"], default=["float64", "float32"])
    parser.add_argument("--mode", nargs="+", choices=["infer", "direct", "checkpoint"],
                        default=["infer", "checkpoint"])
    parser.add_argument("--sections", type=int, nargs="+", choices=[2, 3, 4], default=[3])
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "results/performance.json")
    args = parser.parse_args()
    if min(*args.batch, args.chunk, args.repeat, args.horizon, args.threads) < 1 or args.warmup < 0:
        parser.error("Counts must be positive except warmup, which may be zero")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    cuda = torch.cuda.is_available()
    report = dict(cpu=platform.processor(), os=platform.platform(), python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda, threads=args.threads,
                  seed=args.seed, gpu=torch.cuda.get_device_name() if cuda else None,
                  gpu_mib=torch.cuda.get_device_properties(0).total_memory / 2**20 if cuda else None,
                  warmup=args.warmup, repeat=args.repeat, horizon=args.horizon, rows=[])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    for sections, batch, mode, device, dtype in product(
            args.sections, args.batch, args.mode, args.device, args.dtype):
        row = dict(sections=sections, batch=batch, mode=mode, device=device, dtype=dtype)
        if device == "cuda" and not cuda:
            row.update(status="skipped", reason="CUDA unavailable")
        else:
            try:
                row.update(measure(args, device, dtype, batch, mode, sections))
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
            if device == "cuda":
                torch.cuda.empty_cache()
        report["rows"].append(row)
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporary, args.output)
        print(row, flush=True)


if __name__ == "__main__":
    main()
