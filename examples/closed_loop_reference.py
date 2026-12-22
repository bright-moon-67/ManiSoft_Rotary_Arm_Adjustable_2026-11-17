"""Closed-loop replay of an exported policy in the original PyElastica environment."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from arm_sim import ArmConfig, ExtensibleArm


def actor_numpy(weights, obs, sections):
    first = weights["actor_0_weight"]
    first_bias = weights["actor_0_bias"]
    second = weights["actor_2_weight"]
    second_bias = weights["actor_2_bias"]
    activation = obs[10:].reshape(sections, 4)
    position = np.linspace(0., 1., sections)
    context = np.broadcast_to(obs[:10], (sections, 10))
    features = np.concatenate([context, activation, position[:, None],
                               np.full((sections, 1), sections / 4)], axis=1)
    hidden = np.tanh(features @ first.T + first_bias)
    raw = hidden @ second.T + second_bias
    return 1. / (1. + np.exp(-raw)).reshape(-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-npz", type=Path, required=True)
    parser.add_argument("--target-mm", type=float, nargs=3, required=True)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    weights = dict(np.load(args.policy_npz))
    config = ArmConfig.load()
    arm = ExtensibleArm(config)
    origin = np.add(config.gimbal.pivot_m, config.gimbal.flange_offset_m)
    goal = np.asarray(args.target_mm) / 1000
    if goal.shape != (3,) or not np.isfinite(goal).all():
        raise SystemExit("Expected a finite target in millimetres")
    state = arm.reset()
    tips, errors = [], []
    for step in range(args.horizon):
        tip = np.asarray(state.tip_position_m, dtype=float)
        obs = np.concatenate([(goal - tip) * 50, (tip - origin) * 2,
                              np.asarray(state.tip_velocity_m_s, dtype=float),
                              [step / args.horizon],
                              np.asarray(state.chamber_activation, dtype=float).reshape(-1)])
        action = actor_numpy(weights, obs, config.section_count)
        state = arm.step(action.reshape(config.section_count, 4))
        tips.append(np.asarray(state.tip_position_m) * 1000)
        errors.append(float(np.linalg.norm(state.tip_position_m - goal) * 1000))
    errors = np.asarray(errors)
    window = min(10, args.horizon)
    report = dict(horizon=args.horizon, target_mm=(goal * 1000).tolist(),
                  rmse_mm=float(np.sqrt(np.mean(errors ** 2))),
                  final_mm=float(errors[-1]),
                  last10_max_mm=float(errors[-window:].max()),
                  success_1mm=bool(errors[-window:].max() <= 1.0),
                  source="original PyElastica closed loop, numpy actor")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix(".npz"), tips_mm=np.stack(tips),
                        target_mm=goal * 1000, error_mm=errors)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
