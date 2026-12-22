"""Validate policy inference and 50 Hz software scheduling for the three saved policies."""
import argparse
import csv
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy


class SimulatedInterface:
    """Stand-in for the actuator driver: records the last command for each joint."""

    def __init__(self, action_dim):
        self.buffer = np.zeros(action_dim, dtype=np.float64)
        self.writes = 0

    def write(self, action):
        self.buffer[:] = action
        self.writes += 1


def percentile(samples, value):
    if not samples:
        return None
    ordered = sorted(samples)
    rank = min(len(ordered) - 1, max(0, int(math.ceil(value * len(ordered))) - 1))
    return ordered[rank]


def summary(samples):
    if not samples:
        return dict(count=0)
    return dict(count=len(samples), mean=statistics.fmean(samples),
                median=statistics.median(samples), p95=percentile(samples, .95),
                p99=percentile(samples, .99), max=max(samples), min=min(samples))


def load_policy(path, device, dtype):
    policy = Policy().to(device=device, dtype=dtype)
    state = torch.load(path, map_location=device)
    policy.load_state_dict(state)
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    return policy


def record_observations(output, frames, seed, device="cpu", dtype="float64"):
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    env = DiffManiSoftEnv(num_envs=1, num_segments=3, device=device, dtype=getattr(torch, dtype),
                          horizon=8, task="random_reach", seed=seed)
    policy = load_policy(ROOT / "results/learning/random_reach/bptt/policy.pt",
                         env.sim.device, env.sim.dtype)
    collected = []
    with torch.inference_mode():
        while len(collected) < frames:
            obs = env.reset(seed=seed + len(collected))
            for _ in range(env.horizon):
                collected.append(obs[0].detach().cpu().numpy().copy())
                action = policy(obs).sigmoid()
                obs, _, _, _ = env.step(action)
                if len(collected) >= frames:
                    break
    data = np.stack(collected)[:frames]
    np.savez_compressed(output, observations=data, seed=seed,
                        source="DiffManiSoftEnv random_reach, bptt policy, CPU float64")
    return data


def make_group_frame(data, dtype):
    frames = torch.from_numpy(data).to(dtype=dtype)
    return frames


def check_interface(policy, policy_path, data, device, dtype):
    frames = make_group_frame(data, dtype)
    batch = frames[:min(len(frames), 256)].to(device)
    cpu_policy = policy if device.type == "cpu" else load_policy(policy_path, torch.device("cpu"), dtype)
    with torch.inference_mode():
        action = policy(batch).sigmoid()
        cpu_action = cpu_policy(batch.cpu()).sigmoid()
    cpu_value = cpu_action.detach().cpu().numpy()
    device_value = action.detach().cpu().numpy()
    return dict(input_shape=list(batch.shape), output_shape=list(action.shape),
                input_dim_ok=bool(batch.shape[-1] == 22), output_dim_ok=bool(action.shape[-1] == 12),
                finite=bool(np.isfinite(device_value).all()),
                min=float(device_value.min()), max=float(device_value.max()),
                in_range=bool((device_value >= 0).all() and (device_value <= 1).all()),
                cpu_device_max_abs=float(np.abs(device_value - cpu_value).max()),
                cpu_device_allclose_1e9=bool(np.allclose(device_value, cpu_value, rtol=0, atol=1e-9)))


def pure_inference(policy, frame, device, dtype, calls, warmup):
    obs = frame.to(device).unsqueeze(0)
    with torch.inference_mode():
        for _ in range(warmup):
            action = policy(obs).sigmoid()
            if device.type == "cuda":
                torch.cuda.synchronize()
        latencies = []
        for _ in range(calls):
            if device.type == "cuda":
                torch.cuda.synchronize()
            started = time.perf_counter()
            action = policy(obs).sigmoid().clamp_(0, 1)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append(time.perf_counter() - started)
    return summary(latencies), latencies


def wait_until(deadline, spin=0.0003):
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return
        if remaining > spin:
            time.sleep(remaining - spin)


def control_loop(policy, frames, device, dtype, total_slots, period, spin,
                 csv_path, warmup_cycles=100):
    interface = SimulatedInterface(12)
    frame_tensors = frames.to(dtype=dtype)
    # Warm-up includes policy, transfer and interface paths, outside the timed sequence.
    with torch.inference_mode():
        for index in range(warmup_cycles):
            obs = frame_tensors[index % len(frame_tensors)].unsqueeze(0).to(device)
            action = policy(obs).sigmoid().clamp_(0, 1)
            interface.write(action[0].to("cpu", torch.float64).numpy())
    t0 = time.monotonic()
    records = []
    last_write = None
    k = 0
    with torch.inference_mode():
        while k < total_slots:
            planned = t0 + k * period
            now = time.monotonic()
            if now >= planned + period:
                # More than one full period late: log every missed slot once, jump ahead.
                skip = min(int((now - planned) // period), total_slots - k)
                for slot in range(k, k + skip):
                    records.append(dict(slot=slot, planned_s=t0 + slot * period,
                                        actual_start_s=None, obs_ready_s=None,
                                        transfer_ready_s=None, action_ready_s=None,
                                        write_done_s=None, wake_deviation_s=None,
                                        response_s=None, compute_interface_s=None,
                                        interval_jitter_s=None, timeout=True, missed=True))
                k += skip
                continue
            wait_until(planned, spin)
            actual_start = time.monotonic()
            obs_frame = frame_tensors[(k + warmup_cycles) % len(frame_tensors)]
            obs_cpu = obs_frame.unsqueeze(0).clone()  # observation construction
            obs_ready = time.monotonic()
            obs = obs_cpu.to(device)  # host-to-device transfer
            transfer_ready = time.monotonic()
            with torch.inference_mode():
                action = policy(obs).sigmoid().clamp_(0, 1)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                action_ready = time.monotonic()
                host = action[0].to("cpu", torch.float64).numpy()
                interface.write(host)
            write_done = time.monotonic()
            response = write_done - planned
            missed = False
            timeout = response > period
            interval = None if last_write is None else write_done - last_write
            jitter = None if interval is None else interval - period
            records.append(dict(
                slot=k, planned_s=planned, actual_start_s=actual_start,
                obs_ready_s=obs_ready, transfer_ready_s=transfer_ready,
                action_ready_s=action_ready, write_done_s=write_done,
                wake_deviation_s=actual_start - planned, response_s=response,
                compute_interface_s=write_done - actual_start,
                interval_jitter_s=jitter, timeout=timeout, missed=missed))
            last_write = write_done
            k += 1

    # Per-cycle CSV (headers and rows written outside the timed window).
    fields = ["slot", "planned_s", "actual_start_s", "obs_ready_s", "transfer_ready_s",
              "action_ready_s", "write_done_s", "wake_deviation_s", "response_s",
              "compute_interface_s", "interval_jitter_s", "abs_interval_jitter_s",
              "timeout", "missed"]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            output = dict(row)
            output["abs_interval_jitter_s"] = (None if row["interval_jitter_s"] is None
                                               else abs(row["interval_jitter_s"]))
            output["planned_s"] = row["planned_s"] - t0
            for key in ("actual_start_s", "obs_ready_s", "transfer_ready_s",
                        "action_ready_s", "write_done_s"):
                output[key] = None if row[key] is None else row[key] - t0
            writer.writerow(output)

    completed = [row for row in records if not row["missed"]]
    missed = sum(bool(row["missed"]) for row in records)
    completed_timeouts = sum(bool(row["timeout"]) and not row["missed"] for row in records)
    timeouts = completed_timeouts + missed
    consecutive = 0
    longest = 0
    for row in records:
        if row["timeout"]:
            consecutive += 1
            longest = max(longest, consecutive)
        else:
            consecutive = 0
    wake = [row["wake_deviation_s"] for row in completed]
    compute = [row["compute_interface_s"] for row in completed]
    response = [row["response_s"] for row in completed]
    jitter = [row["interval_jitter_s"] for row in records if row["interval_jitter_s"] is not None]
    abs_jitter = [abs(value) for value in jitter]
    stats = dict(
        planned_slots=total_slots, completed_slots=len(completed), missed_slots=missed,
        timed_out_slots=completed_timeouts,
        timeout_rate=timeouts / total_slots if total_slots else None,
        max_consecutive_timeouts=longest,
        wake_deviation=summary(wake), compute_interface=summary(compute),
        cycle_response=summary(response), jitter_signed=summary(jitter),
        jitter_abs=summary(abs_jitter),
        min_remaining_budget_s=None if not response else period - max(response),
        pass_10000_zero_timeout=bool(total_slots >= 10000 and timeouts == 0 and missed == 0),
        interface_writes=interface.writes, last_action=list(interface.buffer),
    )
    return stats, records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", nargs="+", choices=["bptt", "ppo", "actor_critic"],
                        default=["bptt", "ppo", "actor_critic"])
    parser.add_argument("--weights", action="append", default=[],
                        metavar="NAME=PATH",
                        help="Evaluate explicit weights (repeatable) instead of the built-in policy names")
    parser.add_argument("--device", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--cycles", type=int, default=10500)
    parser.add_argument("--period", type=float, default=0.020)
    parser.add_argument("--spin", type=float, default=0.0003)
    parser.add_argument("--inference-calls", type=int, default=10000)
    parser.add_argument("--inference-warmup", type=int, default=1000)
    parser.add_argument("--warmup-cycles", type=int, default=100)
    parser.add_argument("--observations", type=Path,
                        default=ROOT / "results/V0.6.2/observations.npz")
    parser.add_argument("--record-observations", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-inference", action="store_true")
    parser.add_argument("--skip-loop", action="store_true")
    parser.add_argument("--skip-check", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/V0.6.2")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)

    if args.record_observations:
        data = record_observations(args.observations, args.record_observations, args.seed)
        print(f"recorded {data.shape} observations to {args.observations}", flush=True)
        return
    if not args.observations.exists():
        parser.error(f"Observation file missing: {args.observations}; run --record-observations")

    with np.load(args.observations) as loaded:
        observations = loaded["observations"]
    frames = torch.from_numpy(observations)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(device=args.device, dtype=args.dtype, cycles=args.cycles, period_s=args.period,
                  spin_s=args.spin, observations=str(args.observations),
                  observation_frames=int(len(observations)), seed=args.seed,
                  python=platform.python_version(), torch=torch.__version__,
                  cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  cpu_threads=torch.get_num_threads(), groups=[])
    if args.weights:
        policies = []
        for entry in args.weights:
            if "=" not in entry:
                parser.error("Expected NAME=PATH for --weights")
            name, path = entry.split("=", 1)
            policies.append((name, Path(path).expanduser().resolve()))
    else:
        policies = [(name, ROOT / "results/learning/random_reach" / name / "policy.pt")
                    for name in args.policy]
    for policy_name, policy_path in policies:
        for device_name in args.device:
            device = torch.device(device_name)
            dtype = getattr(torch, args.dtype)
            policy = load_policy(policy_path, device, dtype)
            try:
                weights_label = str(policy_path.relative_to(ROOT))
            except ValueError:
                weights_label = str(policy_path)
            group = dict(policy=policy_name, device=device_name, dtype=args.dtype,
                         weights=weights_label)
            if not args.skip_check:
                group["interface_check"] = check_interface(policy, policy_path, observations, device, dtype)
            if not args.skip_inference:
                stats, latencies = pure_inference(policy, frames[0], device, dtype,
                                                   args.inference_calls, args.inference_warmup)
                group["pure_inference"] = stats
                np.savetxt(args.output / f"{policy_name}_{device_name}_inference.csv",
                           np.array(latencies), delimiter=",", header="seconds", comments="")
            if not args.skip_loop:
                csv_path = args.output / f"{policy_name}_{device_name}_cycles.csv"
                stats, _ = control_loop(policy, frames, device, dtype, args.cycles, args.period,
                                        args.spin, csv_path, args.warmup_cycles)
                group["control_loop"] = stats
                try:
                    group["cycles_csv"] = str(csv_path.relative_to(ROOT))
                except ValueError:
                    group["cycles_csv"] = str(csv_path)
            report["groups"].append(group)
            (args.output / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(policy_name, device_name, "done", flush=True)


if __name__ == "__main__":
    main()
