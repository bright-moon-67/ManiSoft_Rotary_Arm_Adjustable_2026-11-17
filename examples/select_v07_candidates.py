"""Select candidate checkpoints using validation metrics only."""
import argparse
import json
from pathlib import Path
import re


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runs = []
    for path in sorted(args.run.glob("main_*/**/train_metrics.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        run_dir = path.parent
        campaign = run_dir.parts[-3]
        name = run_dir.name
        method = re.sub(r"_seed\d+$", "", name)
        validation = report.get("best_validation") or {}
        cost = report.get("training_cost") or {}
        weights = run_dir / "train/best_policy.pt"
        if not weights.exists():
            weights = run_dir / "train/policy.pt"
        runs.append(dict(campaign=campaign, method=method, name=name,
                         weights=str(weights), validation=validation,
                         training_cost=cost,
                         selection_key=[-float(validation.get("success_rate_1mm", 0.0)),
                                        float(validation.get("rmse_mm", float("inf")))]))
    groups = {}
    for item in runs:
        key = (item["campaign"], item["method"])
        groups.setdefault(key, []).append(item)
    selected = []
    for (campaign, method), items in sorted(groups.items()):
        best = min(items, key=lambda item: tuple(item["selection_key"]))
        selected.append(best)
    overall = min(runs, key=lambda item: tuple(item["selection_key"])) if runs else None
    report = dict(rule="validation success_rate_1mm descending, then validation rmse_mm ascending",
                  runs=runs, selected_per_campaign_method=selected, overall=overall)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(dict(selected=[(s["campaign"], s["method"], s["name"],
                                     s["validation"].get("success_rate_1mm"),
                                     s["validation"].get("rmse_mm"),
                                     s["weights"]) for s in selected],
                          overall=None if overall is None else (overall["name"],
                                                                overall["weights"])), indent=2))


if __name__ == "__main__":
    main()
