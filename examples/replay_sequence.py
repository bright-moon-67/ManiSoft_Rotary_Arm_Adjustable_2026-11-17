"""Replay exported (time, section, channel) controls in the original environment."""
import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(actions, settings, parameters):
    sys.path.insert(0, str(ROOT))
    from arm_sim import ArmConfig, ExtensibleArm, GimbalConfig, NEUTRAL_DIRECTORS

    base = ArmConfig(gimbal=GimbalConfig(**settings["gimbal"]), **settings["arm"])
    config = replace(base, **parameters)
    arm = ExtensibleArm(config)
    origin = np.add(config.gimbal.pivot_m, config.gimbal.flange_offset_m)
    tips, rotations = [], []
    for action in actions:
        state = arm.step(action)
        np.testing.assert_allclose(state.nodes_m[0], origin, atol=1e-12, rtol=0)
        np.testing.assert_allclose(arm.rod.director_collection[:, :, 0], NEUTRAL_DIRECTORS,
                                   atol=1e-12, rtol=0)
        for rates in (arm.rod.velocity_collection, arm.rod.omega_collection):
            np.testing.assert_allclose(rates[:, 0], 0, atol=1e-12)
        tips.append(state.tip_position_m * 1000)
        rotations.append(state.tip_rotation)
    return np.stack(tips), np.stack(rotations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with np.load(args.sequence, allow_pickle=False) as data:
        actions = data["actions"]
        parameters = json.loads(data["parameters"].item())
        config = json.loads(data["config"].item())
    tips, rotations = replay(actions, config, parameters)
    np.savez_compressed(args.output, tip_mm=tips, rotation=rotations)
