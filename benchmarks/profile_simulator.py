"""Collect CUDA/CPU timelines, kernel statistics and Python hotspots per control cycle."""
import argparse
import cProfile
import json
import os
from pathlib import Path
import platform
import pstats
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator
from diffmanisoft import simulator as simulator_module
from performance import inputs
from train_performance import p95


def cycle_runner(sim, state, actions, parameters, mode, chunk):
    actions.requires_grad_(mode != "infer")

    def run():
        if mode == "infer":
            return sim.infer(state, actions, parameters)
        result = sim.rollout(state, actions, parameters, checkpoint_steps=chunk)
        objective = result.tip_position[-1].square().sum()
        return torch.autograd.grad(objective, actions)[0]
    return run


def event_summary(events, cycles):
    from torch.autograd import DeviceType
    cuda, submissions = [], []
    synchronizations = 0
    annotations, cuda_annotations = {}, {}
    for event in events:
        name = event.name
        start, end = event.time_range.start, event.time_range.end
        if event.is_user_annotation:
            bucket = cuda_annotations if event.device_type == DeviceType.CUDA else annotations
            entry = bucket.setdefault(name, dict(count=0, total_us=0.))
            entry["count"] += 1
            entry["total_us"] += end - start
            continue
        if event.device_type == DeviceType.CUDA:
            cuda.append((start, end, name))
            continue
        if "Synchronize" in name:
            synchronizations += 1
        elif any(token in name for token in ("LaunchKernel", "Memcpy", "Memset", "GraphLaunch")):
            submissions.append((start, end, name))
    cuda.sort(key=lambda item: item[0])
    kernels = [item for item in cuda if "Memcpy" not in item[2] and "Memset" not in item[2]]
    copies = [item for item in cuda if "Memcpy" in item[2] or "Memset" in item[2]]
    gaps = [max(0., b[0] - a[1]) for a, b in zip(cuda, cuda[1:])]
    submissions.sort(key=lambda item: item[0])
    cpu_gaps = [max(0., b[0] - a[1]) for a, b in zip(submissions, submissions[1:])]
    span = (cuda[-1][1] - cuda[0][0]) if cuda else 0.
    busy = sum(end - start for start, end, _ in cuda)
    summary = dict(
        total_events=len(events), cpu_events=len(events) - len(cuda), cuda_events=len(cuda),
        kernels_per_cycle=len(kernels) / cycles,
        memcpy_memset_device_events_per_cycle=len(copies) / cycles,
        synchronize_calls_per_cycle=synchronizations / cycles,
        launch_api_calls_per_cycle=len(submissions) / cycles,
        annotation_cpu_elapsed_us_per_cycle={key: value["total_us"] / cycles
                                              for key, value in annotations.items()},
        annotation_device_span_us_per_cycle={key: value["total_us"] / cycles
                                              for key, value in cuda_annotations.items()},
        annotation_calls_per_cycle={key: value["count"] / cycles
                                    for key, value in annotations.items()},
    )
    if cuda:
        summary.update(
            gpu_span_us=span, gpu_busy_us=busy, gpu_idle_us=sum(gaps),
            gpu_idle_fraction=sum(gaps) / max(span, 1e-9),
            gpu_busy_fraction=busy / max(span, 1e-9),
            gpu_gap_count_over_10us=sum(gap > 10 for gap in gaps),
            gpu_gap_p95_us=p95(gaps) if gaps else 0.,
            gpu_gap_max_us=max(gaps) if gaps else 0.,
        )
    if cpu_gaps:
        summary.update(
            cpu_submission_gap_mean_us=sum(cpu_gaps) / len(cpu_gaps),
            cpu_submission_gap_p95_us=p95(cpu_gaps),
            cpu_submission_gap_max_us=max(cpu_gaps),
            cpu_submission_gap_count_over_50us=sum(gap > 50 for gap in cpu_gaps),
        )
    return summary


def kernel_table(events, cycles):
    from torch.autograd import DeviceType
    table = {}
    for event in events:
        if event.device_type != DeviceType.CUDA or event.is_user_annotation:
            continue
        name = event.name
        entry = table.setdefault(name, dict(name=name, count=0, total_us=0.))
        entry["count"] += 1
        entry["total_us"] += event.time_range.elapsed_us()
    rows = []
    for entry in table.values():
        kind = ("memcpy_memset" if ("Memcpy" in entry["name"] or "Memset" in entry["name"])
                else "kernel")
        rows.append(dict(entry, kind=kind, per_cycle_us=entry["total_us"] / cycles,
                         avg_us=entry["total_us"] / max(entry["count"], 1)))
    rows.sort(key=lambda row: row["total_us"], reverse=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    parser.add_argument("--mode", choices=["infer", "direct", "checkpoint"], default="infer")
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--sections", type=int, default=3)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--cycles", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tool", nargs="+", choices=["torch", "cprofile"], default=["torch", "cprofile"])
    parser.add_argument("--trace", action="store_true", help="Also export a Chrome trace JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    sim = Simulator(device=args.device, dtype=getattr(torch, args.dtype),
                    batch_size=args.batch, num_segments=args.sections)
    state, actions, parameters = inputs(sim, args.horizon)
    run = cycle_runner(sim, state, actions, parameters, args.mode,
                       args.chunk if args.mode == "checkpoint" else None)
    for _ in range(args.warmup):
        run()
    if args.device == "cuda":
        torch.cuda.synchronize()
    report = dict(device=args.device, batch=args.batch, dtype=args.dtype, mode=args.mode,
                  chunk=args.chunk if args.mode == "checkpoint" else None,
                  sections=args.sections, horizon=args.horizon, cycles=args.cycles,
                  warmup=args.warmup, threads=args.threads, seed=args.seed,
                  python=platform.python_version(), torch=torch.__version__,
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  notes=[])

    if "torch" in args.tool:
        activities = [torch.profiler.ProfilerActivity.CPU]
        if args.device == "cuda":
            activities.append(torch.profiler.ProfilerActivity.CUDA)
        simulator_module.set_annotations(True)
        try:
            with torch.profiler.profile(activities=activities, record_shapes=False,
                                        profile_memory=False, with_stack=False) as profile:
                for _ in range(args.cycles):
                    run()
                if args.device == "cuda":
                    torch.cuda.synchronize()
        finally:
            simulator_module.set_annotations(False)
        if args.trace:
            profile.export_chrome_trace(str(args.output / "trace.json"))
        sort_by = "self_device_time_total" if args.device == "cuda" else "self_cpu_time_total"
        table = profile.key_averages().table(sort_by=sort_by, row_limit=60,
                                             max_name_column_width=80)
        (args.output / "key_averages.txt").write_text(table + "\n", encoding="utf-8")
        events = list(profile.events())
        kernels = kernel_table(events, args.cycles)
        report["torch_profiler"] = dict(
            kernels=kernels[:20],
            top_kernels_total_us=sum(row["total_us"] for row in kernels[:10]),
            device_event_total_us=sum(row["total_us"] for row in kernels),
            kernel_rows=len(kernels),
        )
        report["timeline"] = event_summary(events, args.cycles)
        report["annotations_enabled"] = True
        if args.device == "cpu":
            report["notes"].append("CUDA kernels and timeline not applicable on CPU runs")

    if "cprofile" in args.tool:
        simulator_module.set_annotations(False)
        profiler = cProfile.Profile()
        profiler.enable()
        for _ in range(args.cycles):
            run()
        if args.device == "cuda":
            torch.cuda.synchronize()
        profiler.disable()
        profiler.dump_stats(str(args.output / "cprofile.prof"))
        stats = pstats.Stats(profiler)
        with open(args.output / "cprofile.txt", "w", encoding="utf-8") as handle:
            stats.stream = handle
            stats.sort_stats("tottime").print_stats(60)
        with open(args.output / "cprofile_cumulative.txt", "w", encoding="utf-8") as handle:
            stats.stream = handle
            stats.sort_stats("cumulative").print_stats(60)
        rows = []
        for (filename, line, name), (cc, nc, tt, ct, callers) in stats.stats.items():
            if cc >= 1:
                rows.append(dict(function=name, file=filename, line=line, calls=nc,
                                 self_s=tt / args.cycles, cumulative_s=ct / args.cycles))
        rows.sort(key=lambda row: row["self_s"], reverse=True)
        report["cprofile_top"] = rows[:30]
        report["cprofile_total_self_s_per_cycle"] = sum(row["self_s"] for row in rows)

    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                              encoding="utf-8")
    print(json.dumps({k: report[k] for k in report if k in ("timeline", "torch_profiler")},
                     indent=2)[:4000], flush=True)


if __name__ == "__main__":
    main()
