"""Evaluate policies across none, single-factor, combined and out-of-range perturbations."""
import argparse
import csv
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
from evaluate_policy import evaluate


def parse_policy(text):
    if "=" not in text:
        raise argparse.ArgumentTypeError("Expected name=path")
    name, path = text.split("=", 1)
    return name, Path(path)


def json_safe(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", action="append", type=parse_policy,
                        help="Repeatable name=path; defaults to the three saved random_reach policies")
    parser.add_argument("--configs-dir", type=Path, default=ROOT / "configs/randomization_v1")
    parser.add_argument("--categories", nargs="+",
                        default=["none", "sensor_noise", "communication_delay", "material_drive",
                                 "payload", "combined", "out_of_range"])
    parser.add_argument("--dataset", type=Path, default=ROOT / "results/V0.7/eval_sets/targets.npz")
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--task", default="reach")
    parser.add_argument("--metric", choices=["positioning", "tracking"], default="positioning")
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--tracking-path", default="circle")
    parser.add_argument("--speed-m-s", type=float)
    parser.add_argument("--path-length-m", type=float)
    parser.add_argument("--initial-deformation", type=float, default=0.0)
    parser.add_argument("--velocity-source", choices=["true", "filtered"], default="true")
    parser.add_argument("--activation-source", choices=["sim", "action"], default="sim")
    parser.add_argument("--sections", type=int, default=3)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "results/V0.7/robustness")
    args = parser.parse_args()
    policies = args.policy or [
        ("old_bptt", ROOT / "results/learning/random_reach/bptt/policy.pt"),
        ("old_ppo", ROOT / "results/learning/random_reach/ppo/policy.pt"),
        ("old_actor_critic", ROOT / "results/learning/random_reach/actor_critic/policy.pt"),
    ]
    summary = dict(options=json_safe(vars(args)),
                  categories=args.categories, rows=[], note=(__doc__ or "").strip())
    summary["note"] += ("; recovery time after perturbation removal is not implemented because the "
                        "environment keeps per-episode randomization fixed; reported as null.")
    for name, policy_path in policies:
        baseline = None
        for category in args.categories:
            ranges = None if category == "none" else args.configs_dir / f"{category}.json"
            directory = args.output / name / category
            options = SimpleNamespace(
                policy=policy_path, task=args.task, metric=args.metric,
                dataset=args.dataset, split=args.split, limit=args.limit,
                horizon=args.horizon, tracking_path=args.tracking_path,
                speed_m_s=args.speed_m_s, path_length_m=args.path_length_m,
                initial_deformation=args.initial_deformation, switch_step=None,
                velocity_source=args.velocity_source, activation_source=args.activation_source,
                sections=args.sections, chunk=args.chunk, device=args.device, dtype=args.dtype,
                ranges=ranges, seed=args.seed, output=directory)
            report = evaluate(options)
            metrics = report["metrics"]
            if category == "none":
                baseline = metrics
            row = dict(policy=name, category=category, metrics=metrics,
                       success_rate_drop=(None if baseline is None else
                                          baseline["success_rate_1mm"] - metrics["success_rate_1mm"]),
                       final_error_increment_mm=(None if baseline is None else
                                                 metrics["final_error_mm"]["mean"]
                                                 - baseline["final_error_mm"]["mean"]),
                       rmse_increment_mm=(None if baseline is None else
                                          metrics["rmse_mm"] - baseline["rmse_mm"]),
                       recovery_time_s=None)
            summary["rows"].append(row)
            print(name, category, "success", metrics["success_rate_1mm"],
                  "final", metrics["final_error_mm"]["mean"], flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fields = ["policy", "category", "success_rate_1mm", "final_error_mm", "last10_max_error_mm",
              "rmse_mm", "action_variation_rms", "saturation_ratio", "success_rate_drop",
              "final_error_increment_mm", "rmse_increment_mm", "recovery_time_s"]
    with open(args.output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in summary["rows"]:
            metrics = row["metrics"]
            writer.writerow(dict(policy=row["policy"], category=row["category"],
                                 success_rate_1mm=metrics["success_rate_1mm"],
                                 final_error_mm=metrics["final_error_mm"]["mean"],
                                 last10_max_error_mm=metrics["last10_max_error_mm"]["mean"],
                                 rmse_mm=metrics["rmse_mm"],
                                 action_variation_rms=metrics["action_variation_rms"],
                                 saturation_ratio=metrics["saturation_ratio"],
                                 success_rate_drop=row["success_rate_drop"],
                                 final_error_increment_mm=row["final_error_increment_mm"],
                                 rmse_increment_mm=row["rmse_increment_mm"],
                                 recovery_time_s=row["recovery_time_s"]))


if __name__ == "__main__":
    main()
