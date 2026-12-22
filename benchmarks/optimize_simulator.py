"""Validate and time torch.compile and CUDA Graphs against an eager CPU FP64 reference."""
import argparse
import gc
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator, State
from diffmanisoft import simulator as simulator_module
from performance import inputs, p95


def sanitize(value):
    if isinstance(value, dict):
        return {key: sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return f"nonfinite:{value}"
    return value


def timestamp(device):
    if device == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def median_p95(samples):
    return statistics.median(samples), p95(samples)


def state_difference(left, right):
    return {field: (getattr(left, field) - getattr(right, field)).abs().max().item()
            for field in left._fields}


def compiled_runner(sim, state, action, material, block):
    function = torch.compile(sim._integrate)
    count = sim.substeps // block

    def run():
        result = state
        for _ in range(count):
            result = function(result, action, material, block)
        return result
    return run, function


def make_graph(sim, state, action, material, steps):
    static_state = State(*(value.clone() for value in state))
    static_action = action.detach().clone()
    static_material = tuple(value.clone() if torch.is_tensor(value) else value
                           for value in material)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.no_grad():
        for _ in range(3):
            sim._integrate(static_state, static_action, static_material, steps)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    pool = torch.cuda.graph_pool_handle()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool), torch.no_grad():
        output = sim._integrate(static_state, static_action, static_material, steps)
    torch.cuda.synchronize()
    capture = dict(peak_gpu_mib=torch.cuda.max_memory_allocated() / 2**20,
                   peak_gpu_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)

    def run(new_state=None, new_action=None):
        if new_state is not None:
            for target, value in zip(static_state, new_state):
                target.copy_(value)
        if new_action is not None:
            static_action.copy_(new_action)
        graph.replay()
        return output
    run.pool = pool  # keep the private graph pool handle and static inputs alive
    run.material = static_material
    return run, graph, static_state, static_action, output, capture


def timed(run, device, warmup, repeat):
    for _ in range(warmup):
        run()
    samples = []
    for _ in range(repeat):
        started = timestamp(device)
        run()
        samples.append(timestamp(device) - started)
    return median_p95(samples)


def peak_memory(run, device):
    if device != "cuda":
        return None, None
    run()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    run()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() / 2**20,
            torch.cuda.max_memory_reserved() / 2**20)


def run_rollout_variant(sim, state, actions, parameters, variant, function, block):
    material = sim._material(parameters)
    states = []
    current = state
    for step in range(actions.shape[0]):
        action = sim._command(actions[step])
        if variant == "eager":
            current = sim._integrate(current, action, material, sim.substeps)
        elif variant == "compile":
            for _ in range(sim.substeps // block):
                current = function(current, action, material, block)
        else:
            raise ValueError(variant)
        states.append(current)
    return State(*(torch.stack(values) for values in zip(*states)))


def metrics_vs_reference(result, reference, reference_gradient, actions):
    loss = result.tip_position[-1].square().sum()
    reference_loss = reference.tip_position[-1].square().sum()
    gradient, = torch.autograd.grad(loss, actions)
    gradient = gradient.detach().cpu().double()
    reference_gradient = reference_gradient.detach().cpu().double()
    left = State(*(value.detach().cpu().double() for value in result))
    right = State(*(value.detach().cpu().double() for value in reference))
    state_error = state_difference(left, right)
    return dict(
        tip_max_abs_m=(left.tip_position - right.tip_position).abs().max().item(),
        tip_rmse_m=(left.tip_position - right.tip_position).square().mean().sqrt().item(),
        final_position_max_abs_m=(left.position[-1] - right.position[-1]).abs().max().item(),
        final_directors_max_abs=(left.directors[-1] - right.directors[-1]).abs().max().item(),
        final_velocity_max_abs=(left.velocity[-1] - right.velocity[-1]).abs().max().item(),
        final_omega_max_abs=(left.omega[-1] - right.omega[-1]).abs().max().item(),
        final_activation_max_abs=(left.activation[-1] - right.activation[-1]).abs().max().item(),
        state_max_abs=max(state_error.values()),
        loss_abs=abs(loss.item() - reference_loss.item()),
        loss_rel=abs(loss.item() - reference_loss.item()) / max(abs(reference_loss.item()), 1e-30),
        gradient_rel=((gradient - reference_gradient).norm()
                      / max(reference_gradient.norm().item(), 1e-30)).item(),
        gradient_max_abs=(gradient - reference_gradient).abs().max().item(),
    )


def freeze_tolerances(errors):
    """Derive frozen acceptance limits from the unoptimized variant errors."""
    floors = dict(tip_max_abs_m=1e-7, tip_rmse_m=1e-7,
                  state_max_abs=1e-6, loss_abs=1e-14, loss_rel=1e-6,
                  gradient_rel=1e-4)
    return {key: max(10 * errors[key], floors[key]) for key in floors}


def validate_numerics(args):
    torch.manual_seed(args.seed)
    report = dict(reference="cpu float64 eager, horizon 2", dtypes={}, optimized=[],
                  notes=["Acceptance limits are ten times the unoptimized error, with floors."])

    for dtype in ("float64", "float32"):
        torch_dtype = getattr(torch, dtype)
        sim = Simulator(device=args.device, dtype=torch_dtype, batch_size=1,
                        num_segments=args.sections)
        state, actions, params = inputs(sim, 2)
        actions.requires_grad_(True)
        ref_sim = Simulator(device="cpu", dtype=torch.float64, batch_size=1,
                            num_segments=args.sections)
        ref_state = State(*(value.detach().cpu().to(torch.float64) for value in state))
        ref_actions = actions.detach().cpu().to(torch.float64).requires_grad_(True)
        ref_params = {key: (value.detach().cpu().to(torch.float64) if torch.is_tensor(value) else value)
                      for key, value in params.items()}
        reference = ref_sim.rollout(ref_state, ref_actions, ref_params)
        reference_loss = reference.tip_position[-1].square().sum()
        reference_gradient, = torch.autograd.grad(reference_loss, ref_actions)

        result = sim.rollout(state, actions, params)
        errors = metrics_vs_reference(result, reference, reference_gradient, actions)
        tolerances = freeze_tolerances(errors)
        report["dtypes"][dtype] = dict(unoptimized_errors=errors, frozen_tolerances=tolerances)

        block = args.chunk
        torch._dynamo.reset()
        try:
            function = torch.compile(sim._integrate)
            actions_opt = actions.detach().clone().requires_grad_(True)
            output = run_rollout_variant(sim, state, actions_opt, params, "compile", function, block)
            compiled_errors = metrics_vs_reference(output, reference, reference_gradient, actions_opt)
            passed = all(compiled_errors[key] <= tolerances[key] for key in tolerances)
            report["optimized"].append(dict(variant="compile", dtype=dtype, passed=passed,
                                            errors=compiled_errors))
        except Exception as exc:  # noqa: BLE001 - record unsupported paths
            report["optimized"].append(dict(variant="compile", dtype=dtype, status="failed",
                                            reason=f"{type(exc).__name__}: {exc}"[:500]))

        try:
            material = sim._material(params)
            graph_run, graph, static_state, static_action, output, capture = make_graph(
                sim, state, actions[0].detach(), material, sim.substeps)
            with torch.no_grad():
                first = graph_run(state, actions[0]).tip_position.clone()
                eager0 = sim._integrate(state, actions[0], material, sim.substeps)
                same = state_difference(graph_run(state, actions[0]), eager0)
                second = state_difference(graph_run(state, actions[0]), eager0)
                replay1 = graph_run(state, actions[1]).tip_position.clone()
                eager1 = sim._integrate(state, actions[1], material, sim.substeps)
                matches1 = state_difference(graph_run(state, actions[1]), eager1)
                change = (replay1 - first).abs().max().item()
                expected_change = (eager1.tip_position - eager0.tip_position).abs().max().item()
            report["optimized"].append(dict(
                variant="cuda_graph", dtype=dtype,
                replay_matches_eager_max_abs=max(same.values()),
                repeated_replay_stable_max_abs=max(second.values()),
                command2_matches_eager_max_abs=max(matches1.values()),
                output_changes_with_command_max_abs=change,
                expected_command_change_max_abs=expected_change,
                replay_matches_eager=bool(max(same.values()) <= tolerances["state_max_abs"]),
                replay_matches_eager_command2=bool(max(matches1.values()) <= tolerances["state_max_abs"]),
                capture_gpu_mib=capture["peak_gpu_mib"],
                capture_gpu_reserved_mib=capture["peak_gpu_reserved_mib"],
            ))
        except Exception as exc:  # noqa: BLE001
            report["optimized"].append(dict(variant="cuda_graph", dtype=dtype, status="failed",
                                            reason=f"{type(exc).__name__}: {exc}"[:500]))
    return report


def finite_difference(args):
    torch.manual_seed(args.seed)
    sim = Simulator(device=args.device, dtype=torch.float64, batch_size=1,
                    num_segments=args.sections)
    state, actions, params = inputs(sim, 1)
    action = actions[0].detach().clone()
    material = sim._material(params)
    function = torch.compile(sim._integrate)
    block = args.chunk

    def integrate(commands, gradient_enabled=False):
        context = torch.enable_grad() if gradient_enabled else torch.inference_mode()
        with context:
            current = state
            for _ in range(sim.substeps // block):
                current = function(current, commands, material, block)
            return current.tip_position.square().sum()

    commands = action.clone().requires_grad_(True)
    gradient, = torch.autograd.grad(integrate(commands, True), commands)
    step = 1e-4
    flat = action.flatten()
    plus = flat.repeat(flat.numel(), 1)
    minus = flat.repeat(flat.numel(), 1)
    indices = torch.arange(flat.numel(), device=flat.device)
    plus[indices, indices] += step
    minus[indices, indices] -= step
    with torch.no_grad():
        plus_values = torch.stack([integrate(value.view_as(action).to(device=args.device,
                                                             dtype=sim.dtype))
                                   for value in plus.to(device=args.device, dtype=sim.dtype)])
        minus_values = torch.stack([integrate(value.view_as(action).to(device=args.device,
                                                              dtype=sim.dtype))
                                    for value in minus.to(device=args.device, dtype=sim.dtype)])
    reference = ((plus_values - minus_values) / (2 * step)).view_as(gradient)
    relative = ((gradient - reference).norm() / reference.norm()).item()
    cosine = torch.nn.functional.cosine_similarity(gradient.flatten(), reference.flatten(), dim=0).item()
    return dict(device=args.device, dtype="float64", variant="compile", block=block,
                gradient_norm=gradient.norm().item(), reference_norm=reference.norm().item(),
                relative_error=relative, cosine=cosine, step=step,
                entries=int(gradient.numel()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda"], default="cuda")
    parser.add_argument("--batch", type=int, nargs="+", default=[1])
    parser.add_argument("--dtype", nargs="+", choices=["float32", "float64"], default=["float32", "float64"])
    parser.add_argument("--sections", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeat", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-compile", action="store_true")
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--skip-numerics", action="store_true")
    parser.add_argument("--skip-finite-difference", action="store_true")
    parser.add_argument("--skip-variants", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(device=args.device, batches=args.batch, dtypes=args.dtype,
                  sections=args.sections, chunk=args.chunk, warmup=args.warmup,
                  repeat=args.repeat, seed=args.seed, python=platform.python_version(),
                  torch=torch.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                  variants=[], checks={})

    for batch in ([] if args.skip_variants else args.batch):
        for dtype in args.dtype:
            torch.manual_seed(args.seed)
            sim = Simulator(device=args.device, dtype=getattr(torch, dtype),
                            batch_size=batch, num_segments=args.sections)
            state, actions, params = inputs(sim, 1)
            action = actions[0].detach()
            material = sim._material(params)

            def eager_run():
                with torch.inference_mode():
                    return sim._integrate(state, action, material, sim.substeps)

            eager_median, eager_p95 = timed(eager_run, args.device, args.warmup, args.repeat)
            eager_allocated, eager_reserved = peak_memory(eager_run, args.device)
            record = dict(batch=batch, dtype=dtype, variant="eager",
                          median_s=eager_median, p95_s=eager_p95, speedup=1.0,
                          cold_start_s=None, peak_gpu_mib=eager_allocated,
                          peak_gpu_reserved_mib=eager_reserved, status="ok")
            report["variants"].append(record)
            print(record, flush=True)

            if not args.skip_compile:
                torch._dynamo.reset()
                explain = dict(status="not_run", reason="recorded on the batch 1 float32 representative")
                if batch == args.batch[0] and dtype == args.dtype[0]:
                    try:
                        explanation = torch._dynamo.explain(sim._integrate)(
                            state, action, material, args.chunk)
                        explain = dict(graph_count=getattr(explanation, "graph_count", None),
                                       graph_break_count=getattr(explanation, "graph_break_count", None),
                                       break_reasons=[str(reason) for reason in
                                                      getattr(explanation, "break_reasons", [])][:10])
                    except Exception as exc:  # noqa: BLE001
                        explain = dict(status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
                torch._dynamo.reset()

                def snapshot_counters():
                    result = {}
                    for key, value in torch._dynamo.utils.counters.items():
                        if hasattr(value, "items"):
                            result[str(key)] = {str(k): int(v) if isinstance(v, int) else v
                                                for k, v in value.items()}
                    return result

                counters_before = snapshot_counters()
                runner, function = compiled_runner(sim, state, action, material, args.chunk)

                def compiled_run():
                    with torch.inference_mode():
                        return runner()

                started = timestamp(args.device)
                compiled_run()
                cold = timestamp(args.device) - started
                counters_after_first = snapshot_counters()
                median, p95_value = timed(compiled_run, args.device, args.warmup, args.repeat)
                counters_after_steady = snapshot_counters()
                allocated, reserved = peak_memory(compiled_run, args.device)
                record = dict(batch=batch, dtype=dtype, variant="compile_block",
                              block=args.chunk, median_s=median, p95_s=p95_value,
                              speedup=eager_median / median, cold_start_s=cold,
                              peak_gpu_mib=allocated, peak_gpu_reserved_mib=reserved,
                              extra_gpu_mib=(allocated - eager_allocated
                                             if None not in (allocated, eager_allocated) else None),
                              breakeven_calls=(cold / (eager_median - median)
                                               if eager_median > median else None),
                              graph_breaks=explain,
                              dynamo_counters_before=counters_before,
                              dynamo_counters_after_first=counters_after_first,
                              dynamo_counters_after_steady=counters_after_steady,
                              recompiled_during_steady=(counters_after_steady != counters_after_first),
                              status="ok")
                report["variants"].append(record)
                print(record, flush=True)

                # Separate single-substep compilation for the same configuration.
                torch._dynamo.reset()
                substep = torch.compile(sim._integrate)

                def substep_run():
                    with torch.inference_mode():
                        current = state
                        for _ in range(sim.substeps):
                            current = substep(current, action, material, 1)
                        return current

                started = timestamp(args.device)
                substep_run()
                substep_cold = timestamp(args.device) - started
                median, p95_value = timed(substep_run, args.device, args.warmup, args.repeat)
                report["variants"].append(dict(
                    batch=batch, dtype=dtype, variant="compile_substep", block=1,
                    median_s=median, p95_s=p95_value, speedup=eager_median / median,
                    cold_start_s=substep_cold, breakeven_calls=(substep_cold / (eager_median - median)
                                                                 if eager_median > median else None),
                    status="ok"))
                print(report["variants"][-1], flush=True)

            if not args.skip_graph:
                try:
                    started = timestamp(args.device)
                    graph_run, graph, static_state, static_action, output, capture = make_graph(
                        sim, state, action, material, sim.substeps)
                    graph_cold = timestamp(args.device) - started

                    def replay_run():
                        with torch.no_grad():
                            graph_run(state, action)

                    median, p95_value = timed(replay_run, args.device, args.warmup, args.repeat)
                    allocated, reserved = peak_memory(replay_run, args.device)
                    record = dict(batch=batch, dtype=dtype, variant="cuda_graph",
                                  steps=sim.substeps, median_s=median, p95_s=p95_value,
                                  speedup=eager_median / median, cold_start_s=graph_cold,
                                  breakeven_calls=(graph_cold / (eager_median - median)
                                                   if eager_median > median else None),
                                  peak_gpu_mib=allocated, peak_gpu_reserved_mib=reserved,
                                  capture_gpu_mib=capture["peak_gpu_mib"],
                                  capture_gpu_reserved_mib=capture["peak_gpu_reserved_mib"],
                                  extra_gpu_mib=(allocated - eager_allocated
                                                 if None not in (allocated, eager_allocated) else None),
                                  extra_gpu_reserved_mib=(capture["peak_gpu_reserved_mib"] - eager_reserved
                                                          if None not in (capture["peak_gpu_reserved_mib"],
                                                                          eager_reserved) else None),
                                  status="ok")
                    report["variants"].append(record)
                    print(record, flush=True)
                    if not args.skip_compile:
                        try:
                            combined_state = State(*(value.clone() for value in state))
                            combined_action = action.detach().clone()
                            combined_material = tuple(value.clone() if torch.is_tensor(value) else value
                                                      for value in material)
                            combined_stream = torch.cuda.Stream()
                            combined_stream.wait_stream(torch.cuda.current_stream())
                            with torch.cuda.stream(combined_stream), torch.no_grad():
                                current = combined_state
                                for _ in range(sim.substeps // args.chunk):
                                    current = function(current, combined_action, combined_material, args.chunk)
                            torch.cuda.current_stream().wait_stream(combined_stream)
                            torch.cuda.synchronize()
                            combined_pool = torch.cuda.graph_pool_handle()
                            combined_graph = torch.cuda.CUDAGraph()
                            started = timestamp(args.device)
                            with torch.cuda.graph(combined_graph, pool=combined_pool), torch.no_grad():
                                current = combined_state
                                for _ in range(sim.substeps // args.chunk):
                                    current = function(current, combined_action, combined_material, args.chunk)
                                combined_output = current
                            combined_cold = timestamp(args.device) - started

                            def combined_replay():
                                with torch.no_grad():
                                    for target, value in zip(combined_state, state):
                                        target.copy_(value)
                                    combined_action.copy_(action)
                                    combined_graph.replay()
                                    return combined_output
                            combined_replay.pool = combined_pool
                            combined_replay.material = combined_material

                            median, p95_value = timed(combined_replay, args.device,
                                                      args.warmup, args.repeat)
                            with torch.no_grad():
                                combined_replay()
                                torch.cuda.synchronize()
                                combined_eager = sim._integrate(state, action, material, sim.substeps)
                                torch.cuda.synchronize()
                                combined_diff = max(state_difference(combined_output,
                                                                    combined_eager).values())
                                combined_finite = all(torch.isfinite(value).all().item()
                                                      for value in combined_output)
                            report["variants"].append(dict(
                                batch=batch, dtype=dtype, variant="compile_block_cuda_graph",
                                block=args.chunk, median_s=median, p95_s=p95_value,
                                speedup=eager_median / median, cold_start_s=combined_cold,
                                breakeven_calls=(combined_cold / (eager_median - median)
                                                 if eager_median > median else None),
                                matches_eager_max_abs=combined_diff,
                                finite=combined_finite,
                                note="cold_start_s is capture only; compilation is counted in compile_block",
                                status="ok"))
                        except Exception as exc:  # noqa: BLE001
                            report["variants"].append(dict(
                                batch=batch, dtype=dtype, variant="compile_block_cuda_graph",
                                status="failed", reason=f"{type(exc).__name__}: {exc}"[:500]))
                        print(report["variants"][-1], flush=True)
                except Exception as exc:  # noqa: BLE001
                    record = dict(batch=batch, dtype=dtype, variant="cuda_graph",
                                  status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
                    report["variants"].append(record)
                    print(record, flush=True)

            gc.collect()
            torch.cuda.empty_cache()

    if not args.skip_numerics:
        report["checks"]["numerics"] = validate_numerics(args)
        print("numerics checks complete", flush=True)
    if not args.skip_finite_difference:
        try:
            report["checks"]["finite_difference"] = finite_difference(args)
        except Exception as exc:  # noqa: BLE001
            report["checks"]["finite_difference"] = dict(
                status="failed", reason=f"{type(exc).__name__}: {exc}"[:500])
        print("finite difference complete", flush=True)

    (args.output / "summary.json").write_text(
        json.dumps(sanitize(report), indent=2, default=str, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
