"""Compare all fixed-base control samples with the saved PyElastica runs."""
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator


@torch.no_grad()
def compare(cases):
    records = []
    for case in cases:
        with np.load(ROOT / "datasets" / "reference" / (case + ".npz")) as data:
            records.append({key: data[key] for key in
                            ("actions", "nodes_m", "directors", "activation", "config_json")})
    config = json.loads(records[0]["config_json"].item())
    sim = Simulator(config=config, batch_size=len(cases))
    parameters = {"youngs_modulus_pa": [
        json.loads(record["config_json"].item())["youngs_modulus_pa"]
        for record in records]}
    actions = np.stack([record["actions"] for record in records], axis=1)
    trajectory = sim.rollout(sim.reset(), actions, parameters)
    for index, (case, record) in enumerate(zip(cases, records)):
        error = trajectory.position[:, index].numpy() - record["nodes_m"][1:]
        tip = np.sqrt(np.mean(np.sum(error[:, -1] ** 2, axis=-1)))
        nodes = np.sqrt(np.mean(np.sum(error ** 2, axis=-1)))
        directors = trajectory.directors[:, index].numpy()
        relative = directors[:, -1] @ record["directors"][1:, -1].transpose(0, 2, 1)
        angle = np.arccos(np.clip((np.trace(relative, axis1=1, axis2=2) - 1) / 2, -1, 1))
        degrees = np.degrees(np.sqrt(np.mean(angle ** 2)))
        np.testing.assert_allclose(trajectory.activation[:, index].numpy(),
                                   record["activation"][1:], atol=1e-10, rtol=0)
        print(f"{case} tip={tip:.4e} m nodes={nodes:.4e} m rotation={degrees:.4e} deg", flush=True)
        if not (tip < 1e-3 and nodes < 1e-3 and degrees < 0.5):
            raise AssertionError(f"{case} exceeds reference tolerances")


if __name__ == "__main__":
    torch.set_num_threads(1)
    compare(["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T11"])
    compare(["T12"])
