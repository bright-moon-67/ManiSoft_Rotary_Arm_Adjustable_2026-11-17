"""Print Markdown tables from a realtime_control summary.json."""
import argparse
import json
from pathlib import Path


def ms(value):
    return "N/A" if value is None else f"{value * 1000:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    report = json.loads(args.summary.read_text(encoding="utf-8"))
    print("## Pure inference (ms, 10,000 calls after 1,000 warmup)\n")
    print("| policy | device | mean | median | P95 | P99 | max |\n|---|---|---:|---:|---:|---:|---:|")
    for group in report["groups"]:
        s = group.get("pure_inference", {})
        print(f"| {group['policy']} | {group['device']} | {ms(s.get('mean'))} | "
              f"{ms(s.get('median'))} | {ms(s.get('p95'))} | {ms(s.get('p99'))} | {ms(s.get('max'))} |")
    print("\n## 50 Hz software loop (10,500 planned cycles)\n")
    print("| policy | device | wake mean | compute mean | response mean | response P99 | response max | "
          "jitter abs P99 | timeout rate | max consecutive | remaining budget ms | pass |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for group in report["groups"]:
        c = group.get("control_loop", {})
        w = c.get("wake_deviation", {})
        ci = c.get("compute_interface", {})
        rp = c.get("cycle_response", {})
        j = c.get("jitter_abs", {})
        print(f"| {group['policy']} | {group['device']} | {ms(w.get('mean'))} | {ms(ci.get('mean'))} | "
              f"{ms(rp.get('mean'))} | {ms(rp.get('p99'))} | {ms(rp.get('max'))} | {ms(j.get('p99'))} | "
              f"{c.get('timeout_rate')} | {c.get('max_consecutive_timeouts')} | "
              f"{ms(c.get('min_remaining_budget_s'))} | {c.get('pass_10000_zero_timeout')} |")
    print("\n## Interface checks\n")
    for group in report["groups"]:
        check = group.get("interface_check", {})
        print(group["policy"], group["device"], check)
    print("\n## Signed jitter\n")
    for group in report["groups"]:
        c = group.get("control_loop", {})
        print(group["policy"], group["device"], c.get("jitter_signed"))


if __name__ == "__main__":
    main()
