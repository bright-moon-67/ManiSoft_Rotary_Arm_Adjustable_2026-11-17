"""Run a V0.7 budget-matched training and test-evaluation campaign."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = str(Path(sys.executable))


def run(command, log_path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(" ".join(str(item) for item in command) + "\n", encoding="utf-8")
    completed = subprocess.run([str(item) for item in command], cwd=ROOT,
                               stdout=open(log_path, "a", encoding="utf-8"),
                               stderr=subprocess.STDOUT)
    return completed.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["bptt", "ppo", "actor_critic"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--budget-mode", choices=["env_steps", "wall_seconds"], required=True)
    parser.add_argument("--env-steps", type=int, default=30720)
    parser.add_argument("--wall-seconds", type=float, default=60.0)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--chunk", type=int, default=25)
    parser.add_argument("--eval-horizon", type=int, default=15)
    parser.add_argument("--val-horizon", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--task", default="reach")
    parser.add_argument("--ranges", type=Path)
    parser.add_argument("--velocity-source", default="true")
    parser.add_argument("--activation-source", default="sim")
    parser.add_argument("--initial-deformation", type=float, default=0.0)
    parser.add_argument("--group", default="")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(options={key: str(value) if isinstance(value, Path) else value
                           for key, value in vars(args).items()}, runs=[])
    for method in args.methods:
        for seed in args.seeds:
            label = args.group or args.budget_mode
            run_dir = args.output / label / f"{method}_seed{seed}"
            train_dir = run_dir / "train"
            train_command = [
                PYTHON, "examples/train_policy.py", "--algorithm", method, "--task", args.task,
                "--sections", "3", "--envs", str(args.envs), "--horizon", str(args.horizon),
                "--updates", "100000", "--chunk", str(args.chunk), "--device", args.device,
                "--dtype", args.dtype, "--seed", str(seed),
                "--train-dataset", str(args.dataset), "--val-dataset", str(args.dataset),
                "--val-split", "val", "--best-output",
                "--eval-every", str(args.eval_every),
                "--velocity-source", args.velocity_source,
                "--activation-source", args.activation_source,
                "--initial-deformation", str(args.initial_deformation),
                "--output", str(train_dir)]
            if args.val_horizon:
                train_command += ["--val-horizon", str(args.val_horizon)]
            if args.ranges is not None:
                train_command += ["--ranges", str(args.ranges)]
            if args.budget_mode == "env_steps":
                train_command += ["--env-steps", str(args.env_steps)]
            else:
                train_command += ["--wall-seconds", str(args.wall_seconds)]
            record = dict(method=method, seed=seed, run_dir=str(run_dir), status="ok")
            code = run(train_command, run_dir / "train.log")
            if code != 0 or not (train_dir / "metrics.json").exists():
                record.update(status="train_failed", exit_code=code)
                report["runs"].append(record)
                (args.output / "campaign_summary.json").write_text(json.dumps(report, indent=2),
                                                                    encoding="utf-8")
                continue
            shutil.copyfile(train_dir / "metrics.json", run_dir / "train_metrics.json")
            weights = train_dir / "best_policy.pt"
            if not weights.exists():
                weights = train_dir / "policy.pt"
            eval_dir = run_dir / "test_eval"
            eval_command = [
                PYTHON, "examples/evaluate_policy.py", "--policy", str(weights),
                "--task", args.task, "--dataset", str(args.dataset), "--split", "test",
                "--horizon", str(args.eval_horizon), "--sections", "3",
                "--device", args.device, "--dtype", args.dtype,
                "--velocity-source", args.velocity_source,
                "--activation-source", args.activation_source,
                "--initial-deformation", str(args.initial_deformation),
                "--output", str(eval_dir)]
            if args.ranges is not None:
                eval_command += ["--ranges", str(args.ranges)]
            code = run(eval_command, run_dir / "test_eval.log")
            record.update(weights=str(weights), eval_exit_code=code,
                          status="ok" if code == 0 else "eval_failed")
            report["runs"].append(record)
            (args.output / "campaign_summary.json").write_text(json.dumps(report, indent=2),
                                                                encoding="utf-8")
            print(record, flush=True)


if __name__ == "__main__":
    main()
