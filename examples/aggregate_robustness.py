"""Rebuild robustness summary JSON/CSV from per-policy/category evaluation outputs."""
import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--categories", nargs="+",
                        default=["none", "sensor_noise", "communication_delay", "material_drive",
                                 "payload", "combined", "out_of_range"])
    args = parser.parse_args()
    root = args.root
    policies = sorted(path.name for path in root.iterdir() if path.is_dir())
    rows = []
    for policy in policies:
        baseline = None
        for category in args.categories:
            path = root / policy / category / "metrics.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text(encoding="utf-8"))["metrics"]
            if category == "none":
                baseline = metrics
            row = dict(policy=policy, category=category, metrics=metrics,
                       success_rate_drop=(None if baseline is None else
                                          baseline["success_rate_1mm"] - metrics["success_rate_1mm"]),
                       final_error_increment_mm=(None if baseline is None else
                                                 metrics["final_error_mm"]["mean"]
                                                 - baseline["final_error_mm"]["mean"]),
                       rmse_increment_mm=(None if baseline is None else
                                          metrics["rmse_mm"] - baseline["rmse_mm"]),
                       recovery_time_s=None)
            rows.append(row)
    summary = dict(options=dict(root=str(root), policies=policies, categories=args.categories),
                   categories=args.categories, rows=rows,
                   note=("Rebuilt from per-policy/category metrics.json after the initial "
                         "evaluate_robustness summary serialization failed on nested Path values; "
                         "recovery time after perturbation removal is not implemented because the "
                         "environment keeps per-episode randomization fixed; reported as null."))
    output = args.output or root
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    fields = ["policy", "category", "success_rate_1mm", "final_error_mm", "last10_max_error_mm",
              "rmse_mm", "action_variation_rms", "saturation_ratio", "success_rate_drop",
              "final_error_increment_mm", "rmse_increment_mm", "recovery_time_s"]
    with open(output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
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
    print("rows", len(rows), "policies", policies, flush=True)


if __name__ == "__main__":
    main()
