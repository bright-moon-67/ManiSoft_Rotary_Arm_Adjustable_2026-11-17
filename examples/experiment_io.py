"""Exchange fixed-base experiments between the two Python environments."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CONFIG = (ROOT / "arm_config.json").read_text(encoding="utf-8")


def original(directory, name, actions, parameters=None):
    directory.mkdir(parents=True, exist_ok=True)
    sequence = directory / f"{name}.npz"
    output = directory / f"{name}_replay.npz"
    np.savez_compressed(sequence, actions=actions, config=CONFIG,
                        parameters=json.dumps(parameters or {}))
    default = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = os.environ.get("MANISOFT_REFERENCE_PYTHON", str(default))
    subprocess.run([python, str(ROOT / "examples/replay_sequence.py"),
                    str(sequence), str(output)], check=True)
    with np.load(output) as data:
        return data["tip_mm"], data["rotation"]


def save_json(path, record):
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
