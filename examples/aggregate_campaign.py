"""Aggregate V0.7 training runs and per-seed test evaluations into mean and dispersion."""
import argparse
import csv
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def safe_stats(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return dict(count=0)
    return dict(count=len(values), mean=float(np.mean(values)),
                std=float(np.std(values, ddof=0)), min=float(np.min(values)),
                max=float(np.max(values)))


def find_runs(root):
    runs = []
    for metrics_path in sorted(Path(root).rglob("test_eval/metrics.json")):
        run_dir = metrics_path.parent.parent
        train_metrics_path = run_dir / "train_metrics.json"
        train = json.loads(train_metrics_path.read_text(encoding="utf-8")) if train_metrics_path.exists() else {}
        test = json.loads(metrics_path.read_text(encoding="utf-8"))
        relative = run_dir.relative_to(root).parts
        runs.append(dict(relative=relative, run_dir=str(run_dir),
                         options=train.get("options", {}),
                         training_cost=train.get("training_cost", {}),
                         test_metrics=test.get("metrics", {})))
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = find_runs(args.root)
    groups = {}
    for run in runs:
        parts = run["relative"]
        if len(parts) >= 2:
            group, run_name = parts[0], parts[-1]
            method = re.sub(r"_seed\d+$", "", run_name)
        else:
            group, method = "default", parts[0]
        groups.setdefault((group, method), []).append(run)
    summary = dict(root=str(args.root), runs=runs, groups=[])
    for (group, method), items in sorted(groups.items()):
        metrics = items[0]["test_metrics"]
        numeric_keys = [key for key, value in metrics.items()
                        if isinstance(value, (int, float)) and not isinstance(value, bool)]
        test_stats = {key: safe_stats([item["test_metrics"].get(key) for item in items])
                      for key in numeric_keys}
        for nested in ("final_error_mm", "last10_max_error_mm", "rmse_mm"):
            if nested in metrics:
                test_stats[nested] = safe_stats(
                    [(item["test_metrics"].get(nested) or {}).get("mean")
                     if isinstance(item["test_metrics"].get(nested), dict)
                     else item["test_metrics"].get(nested) for item in items])
        entry = dict(group=group, method=method, seeds=len(items),
                     runs=[item["run_dir"] for item in items], test=test_stats,
                     training={key: safe_stats([item["training_cost"].get(key) for item in items])
                               for key in ("optimizer_updates", "env_steps", "wall_s",
                                           "env_steps_per_s", "peak_gpu_mib",
                                           "gpu_utilization_mean")},
                     training_runs=items)
        summary["groups"].append(entry)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(args.output / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        fields = ["group", "method", "seeds", "success_rate_mean", "success_rate_std",
                  "final_error_mean", "final_error_std", "last10_max_mean", "rmse_mean",
                  "env_steps_mean", "wall_s_mean", "optimizer_updates_mean"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for entry in summary["groups"]:
            test = entry["test"]
            training = entry["training"]
            writer.writerow(dict(
                group=entry["group"], method=entry["method"], seeds=entry["seeds"],
                success_rate_mean=test.get("success_rate_1mm", {}).get("mean"),
                success_rate_std=test.get("success_rate_1mm", {}).get("std"),
                final_error_mean=test.get("final_error_mm", {}).get("mean"),
                final_error_std=test.get("final_error_mm", {}).get("std"),
                last10_max_mean=test.get("last10_max_error_mm", {}).get("mean"),
                rmse_mean=test.get("rmse_mm", {}).get("mean"),
                env_steps_mean=training.get("env_steps", {}).get("mean"),
                wall_s_mean=training.get("wall_s", {}).get("mean"),
                optimizer_updates_mean=training.get("optimizer_updates", {}).get("mean")))
    print(json.dumps([dict(group=e["group"], method=e["method"], seeds=e["seeds"],
                           success=e["test"].get("success_rate_1mm", {}).get("mean"),
                           final=e["test"].get("final_error_mm", {}).get("mean"),
                           rmse=e["test"].get("rmse_mm", {}).get("mean"))
                      for e in summary["groups"]], indent=2), flush=True)


if __name__ == "__main__":
    main()
