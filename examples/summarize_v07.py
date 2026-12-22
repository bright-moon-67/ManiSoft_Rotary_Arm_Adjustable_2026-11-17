"""Summarize a V0.7 run directory into markdown tables for the stage report."""
import argparse
import json
from pathlib import Path
import re

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def stats(values):
    values = [float(v) for v in values if v is not None]
    if not values:
        return None, None
    return float(np.mean(values)), float(np.std(values, ddof=0))


def fmt(value, digits=3):
    return "—" if value is None else f"{float(value):.{digits}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.run
    lines = []

    old = sorted(root.glob("old_weights/*/test_eval/metrics.json"))
    if old:
        lines += ["### 旧权重测试集", "",
                  "| 权重 | 最后10最大(mm) | 成功率 | RMSE(mm) | 调节时间(s) | 超调(mm) | 动作变化 | 饱和比例 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for path in old:
            m = load(path)["metrics"]
            name = path.parts[-3]
            lines.append(f"| {name} | {fmt(m['last10_max_error_mm']['mean'])} | "
                         f"{fmt(m['success_rate_1mm'])} | {fmt(m['rmse_mm'])} | "
                         f"{fmt(m['settling_time_s_mean'])} | {fmt(m['overshoot_mm']['mean'])} | "
                         f"{fmt(m['action_variation_rms'], 5)} | {fmt(m['saturation_ratio'], 4)} |")
        lines.append("")

    campaigns = sorted(root.glob("main_*"))
    for campaign in campaigns:
        runs = sorted(campaign.glob("*/*/test_eval/metrics.json"))
        if not runs:
            continue
        grouped = {}
        for path in runs:
            run_dir = path.parent.parent
            train_path = run_dir / "train_metrics.json"
            train = load(train_path) if train_path.exists() else {}
            name = run_dir.name
            method = re.sub(r"_seed\d+$", "", name)
            grouped.setdefault(method, []).append((load(path)["metrics"], train))
        lines += [f"### {campaign.name}", "",
                  "| 方法 | 种子数 | 成功率 | 最后10最大(mm) | RMSE(mm) | 交互步 | 外层更新 | 优化器更新 | 墙钟(s) | 峰值显存(MiB) | GPU利用率 |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for method, items in sorted(grouped.items()):
            success = stats([item[0].get("success_rate_1mm") for item in items])
            last10 = stats([item[0].get("last10_max_error_mm", {}).get("mean") for item in items])
            rmse = stats([item[0].get("rmse_mm") for item in items])
            env_steps = stats([(item[1].get("training_cost") or {}).get("env_steps") for item in items])
            outer = stats([(item[1].get("training_cost") or {}).get("outer_updates") for item in items])
            optim = stats([(item[1].get("training_cost") or {}).get("optimizer_updates") for item in items])
            wall = stats([(item[1].get("training_cost") or {}).get("wall_s") for item in items])
            peak = stats([(item[1].get("training_cost") or {}).get("peak_gpu_mib") for item in items])
            util_vals = [(item[1].get("training_cost") or {}).get("gpu_utilization_mean") for item in items]
            util_vals = [v for v in util_vals if v is not None]
            util = fmt(np.mean(util_vals), 2) if util_vals else "不可用"
            lines.append(f"| {method} | {len(items)} | {fmt(success[0])}±{fmt(success[1])} | "
                         f"{fmt(last10[0])} | {fmt(rmse[0])}±{fmt(rmse[1])} | "
                         f"{fmt(env_steps[0], 0)} | {fmt(outer[0], 1)} | {fmt(optim[0], 1)} | "
                         f"{fmt(wall[0], 1)} | {fmt(peak[0], 1)} | {util} |")
        lines.append("")

    scaling = []
    for path in sorted((root / "scaling").glob("h*/train/metrics.json")):
        horizon = int(path.parts[-3][1:])
        scaling.append((horizon, load(path)))
    if scaling:
        lines += ["### 时域扩容", "",
                  "| 时域 | 状态 | 梯度范数 | 验证成功率 | 验证RMSE(mm) | 墙钟(s) | 峰值显存(MiB) |",
                  "|---:|---|---:|---:|---:|---:|---:|"]
        for horizon, report in sorted(scaling):
            history = report.get("history") or []
            gradient = history[-1].get("gradient_norm") if history else None
            best = report.get("best_validation") or {}
            cost = report.get("training_cost") or {}
            lines.append(f"| {horizon} | ok | {fmt(gradient, 4)} | "
                         f"{fmt(best.get('success_rate_1mm'))} | {fmt(best.get('rmse_mm'))} | "
                         f"{fmt(cost.get('wall_s'), 1)} | {fmt(cost.get('peak_gpu_mib'), 1)} |")
        for failure in sorted((root / "scaling").glob("h*")):
            if not (failure / "train/metrics.json").exists():
                lines.append(f"| {failure.name[1:]} | 失败/未保存 | — | — | — | — | — |")
        lines.append("")

    robustness = root / "robustness/summary.json"
    if robustness.exists():
        summary = load(robustness)
        lines += ["### 扰动评估", "",
                  "| 策略 | 类别 | 成功率 | 最后10最大(mm) | RMSE(mm) | 成功率下降 | RMSE增量(mm) | 动作变化 | 饱和比例 | 恢复时间(s) |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for row in summary.get("rows", []):
            m = row["metrics"]
            lines.append(f"| {row['policy']} | {row['category']} | {fmt(m.get('success_rate_1mm'))} | "
                         f"{fmt((m.get('last10_max_error_mm') or {}).get('mean'))} | {fmt(m.get('rmse_mm'))} | "
                         f"{fmt(row.get('success_rate_drop'))} | {fmt(row.get('rmse_increment_mm'))} | "
                         f"{fmt(m.get('action_variation_rms'), 5)} | {fmt(m.get('saturation_ratio'), 4)} | — |")
        lines.append("")

    for folder, title in (("task_results", "任务评估"), ("deploy", "部署观测")):
        base = root / folder / "eval" if folder == "deploy" else root / folder
        paths = sorted(base.rglob("metrics.json")) if base.exists() else []
        if paths:
            lines += [f"### {title}", "",
                      "| 名称 | 任务/路径 | 成功率 | 最后10最大 | 轨迹RMSE(mm) | P95(mm) | 最大(mm) | 相位滞后(ms) | 动作变化 | 饱和比例 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
            for path in paths:
                m = load(path)["metrics"]
                label = str(path.parent.relative_to(root))
                task = m.get("task", "")
                if m.get("metric_type") == "tracking":
                    lines.append(f"| {label} | {task}/{m.get('tracking_path')} | — | — | "
                                 f"{fmt(m.get('rmse_mm'))} | {fmt(m.get('p95_error_mm'))} | "
                                 f"{fmt(m.get('max_error_mm'))} | {fmt(m.get('phase_lag_ms_mean'), 2)} | "
                                 f"{fmt(m.get('action_variation_rms'), 5)} | {fmt(m.get('saturation_ratio'), 4)} |")
                else:
                    lines.append(f"| {label} | {task} | {fmt(m.get('success_rate_1mm'))} | "
                                 f"{fmt((m.get('last10_max_error_mm') or {}).get('mean'))} | {fmt(m.get('rmse_mm'))} | — | — | — | "
                                 f"{fmt(m.get('action_variation_rms'), 5)} | {fmt(m.get('saturation_ratio'), 4)} |")
            lines.append("")

    closed = sorted((root / "closed_loop").glob("*.json"))
    if closed:
        lines += ["### 原模型闭环", "", "| 文件 | 目标(mm) | RMSE(mm) | 末误差(mm) | 最后10最大(mm) | 成功 |",
                  "|---|---|---:|---:|---:|---|"]
        for path in closed:
            report = load(path)
            lines.append(f"| {path.name} | {report.get('target_mm')} | {fmt(report.get('rmse_mm'))} | "
                         f"{fmt(report.get('final_mm'))} | {fmt(report.get('last10_max_mm'))} | "
                         f"{report.get('success_1mm')} |")
        lines.append("")

    realtime = sorted(root.glob("realtime*/summary.json"))
    if realtime:
        lines += ["### 最终权重实时性", ""]
        for path in realtime:
            summary = load(path)
            lines += ["| 策略 | 设备 | 响应均值(ms) | 响应P99(ms) | 响应最大(ms) | 超时率 | 最大连续超时 | 剩余预算(ms) | 通过 |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---|"]
            for group in summary.get("groups", []):
                loop = group.get("control_loop") or {}
                response = loop.get("cycle_response") or {}
                lines.append(f"| {group.get('policy')} | {group.get('device')} | "
                             f"{fmt(1000 * response.get('mean'))} | {fmt(1000 * response.get('p99'))} | "
                             f"{fmt(1000 * response.get('max'))} | {fmt(loop.get('timeout_rate'), 6)} | "
                             f"{loop.get('max_consecutive_timeouts')} | "
                             f"{fmt(1000 * loop.get('min_remaining_budget_s'))} | {loop.get('pass_10000_zero_timeout')} |")
            lines.append("")

    text = "\n".join(lines)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
