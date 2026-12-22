"""Bake four fixed-base PyTorch trajectories for offline browser playback."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    config = json.loads((ROOT / "arm_config.json").read_text(encoding="utf-8"))
    names = ["环绕摆动", "左右弯曲", "多段反向弯曲", "轴向伸缩"]
    sim = Simulator(config=config, batch_size=len(names))
    dt = sim.arm["control_dt_s"]
    t = np.arange(round(2.4 / dt)) * dt
    phase = 2 * np.pi * t / 1.8
    envelope = np.clip(np.minimum(t / 0.24, (2.1 - t) / 0.3), 0, 1)
    actions = np.zeros((len(t), len(names), sim.sections, 4))
    for section in range(sim.sections):
        actions[:, 0, section] = 0.31 * (1 + np.cos(phase[:, None] - np.arange(4) * np.pi / 2))
        actions[:, 1, section] = np.maximum(0, np.sin(phase[:, None]) * [0.62, -0.62, -0.62, 0.62])
        actions[:, 2, section] = np.maximum(0, np.sin(phase[:, None]) * (-1)**section * [0.85, 0.85, -0.85, -0.85])
    actions[:, 3] = (0.8 * np.sin(phase / 2)**2)[:, None, None]
    actions *= envelope[:, None, None, None]
    initial = sim.reset()
    result = sim.rollout(initial, actions)

    def frames(key):
        return torch.cat((getattr(initial, key)[None], getattr(result, key)))

    positions = frames("position")
    rotations = frames("directors").transpose(-1, -2) @ sim.neutral
    activation = frames("activation")
    payload = {"config": {**config["arm"], **config["gimbal"]}, "clips": []}
    for i, name in enumerate(names):
        clip = {"name": name, "nodes": positions[:, i].numpy().round(7).tolist(),
                "rotations": rotations[:, i].numpy().round(6).tolist(),
                "activation": activation[:, i].numpy().round(4).tolist()}
        payload["clips"].append(clip)
        print(name, "tip span (mm)", np.ptp(positions[:, i, -1].numpy(), axis=0) * 1000)
    output = ROOT / "ui" / "motions.js"
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    output.write_text("const motionData = " + data + ";\n", encoding="utf-8")


if __name__ == "__main__":
    main()
