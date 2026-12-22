"""Generate fixed-base ManiSoft reference trajectories with the original solver."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from arm_sim import ArmConfig, ExtensibleArm, GRAVITY_M_S2


SCENARIOS = ("T01", "T02", "T03", "T04", "T05", "T06", "T07", "T11", "T12")


def commands(case, config):
    duration = 10 if case == "T12" else 1
    steps = round(duration / config.control_dt_s)
    time = np.arange(steps) * config.control_dt_s
    actions = np.zeros((steps, config.section_count, 4))
    if case == "T02":
        actions[:] = 0.3
    elif case in ("T03", "T11"):
        actions[:, 0, 0] = 0.6
    elif case == "T04":
        actions[:, 0, :2] = 0.6
    elif case == "T05":
        actions[:, 0, ::2] = 0.6
    elif case == "T06":
        for section in range(config.section_count):
            actions[:, section, section % 4] = 0.4
    elif case in ("T07", "T12"):
        actions[:, :, 0] = 0.2 * (1 - np.cos(2 * np.pi * time[:, None]))
    return actions


def snapshot(arm, state):
    rod = arm.rod
    return {
        "time_s": state.time_s,
        "nodes_m": state.nodes_m,
        "velocity_m_s": rod.velocity_collection.T.copy(),
        "directors": rod.director_collection.transpose(2, 0, 1).copy(),
        "omega_material_rad_s": rod.omega_collection.T.copy(),
        "tip_position_m": state.tip_position_m,
        "tip_rotation": state.tip_rotation,
        "activation": state.chamber_activation,
        "rest_sigma": rod.rest_sigma.T.copy(),
        "rest_kappa_inv_m": rod.rest_kappa.T.copy(),
        # Position Verlet evaluates internal loads at the half step.
        "sigma_at_force_eval": rod.sigma.T.copy(),
        "kappa_at_force_eval_inv_m": rod.kappa.T.copy(),
        "internal_forces_N": rod.internal_forces.T.copy(),
        "internal_torques_Nm": rod.internal_torques.T.copy(),
    }


def simulate(case, config):
    if case == "T11":
        config = replace(config, youngs_modulus_pa=0.8 * config.youngs_modulus_pa)
    arm = ExtensibleArm(config)
    actions = commands(case, config)
    frames = [snapshot(arm, arm.observe())]
    for action in actions:
        frames.append(snapshot(arm, arm.step(action)))
    data = {key: np.stack([frame[key] for frame in frames]) for key in frames[0]}
    for key, values in data.items():
        if not np.isfinite(values).all():
            raise FloatingPointError(f"{case}: nonfinite {key}")
    for key in ("nodes_m", "directors"):
        root = data[key][:, 0]
        np.testing.assert_allclose(root - root[0], 0, atol=1e-12)
    for key in ("velocity_m_s", "omega_material_rad_s"):
        np.testing.assert_allclose(data[key][:, 0], 0, atol=1e-12)
    data.update(
        actions=actions,
        config_json=json.dumps(asdict(config)),
        gravity_m_s2=np.asarray(GRAVITY_M_S2),
        node_mass_kg=arm.rod.mass.copy(),
        fiber_fit=arm.fiber_fit,
    )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SCENARIOS, nargs="+", default=SCENARIOS)
    parser.add_argument("--output", type=Path, default=ROOT / "datasets" / "reference")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = ArmConfig.load()
    for case in args.case:
        data = simulate(case, config)
        path = args.output / f"{case}.npz"
        temporary = path.with_suffix(".tmp.npz")
        np.savez_compressed(temporary, **data)
        temporary.replace(path)
        print(f"{case}  {data['time_s'][-1]:.2f} s  tip (m) {data['tip_position_m'][-1]}", flush=True)


if __name__ == "__main__":
    main()
