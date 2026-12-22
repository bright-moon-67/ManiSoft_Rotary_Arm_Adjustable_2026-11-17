"""Closed-loop replay of a torch policy in DiffManiSoft for reference comparison."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import DiffManiSoftEnv
from diffmanisoft.learning import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--target-mm", type=float, nargs=3, required=True)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "float64"], default="float64")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    policy = Policy().to(device=device, dtype=dtype)
    policy.load_state_dict(torch.load(args.policy, map_location=device))
    policy.eval()
    for parameter in policy.parameters():
        parameter.requires_grad_(False)
    target = np.asarray(args.target_mm) / 1000
    env = DiffManiSoftEnv(num_envs=1, num_segments=3, device=args.device, dtype=args.dtype,
                          horizon=args.horizon, task="reach", target=target)
    tips, errors = [], []
    with torch.inference_mode():
        obs = env.reset(seed=0)
        for _ in range(args.horizon):
            action = policy(obs).sigmoid().clamp(0, 1)
            obs, _, _, info = env.step(action)
            tips.append(info["tip_m"].detach().cpu().numpy()[0] * 1000)
            errors.append(float(info["error_mm"].detach().cpu().numpy()[0]))
    errors = np.asarray(errors)
    window = min(10, args.horizon)
    report = dict(horizon=args.horizon, target_mm=(target * 1000).tolist(),
                  rmse_mm=float(np.sqrt(np.mean(errors ** 2))), final_mm=float(errors[-1]),
                  last10_max_mm=float(errors[-window:].max()),
                  success_1mm=bool(errors[-window:].max() <= 1.0),
                  source="DiffManiSoft differentiable simulator closed loop")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), tips_mm=np.stack(tips),
                        target_mm=target * 1000, error_mm=errors)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
