"""Export actor weights to NPZ for the reference environment (which has no torch)."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft.learning import Policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    state = torch.load(args.policy, map_location="cpu")
    arrays = {}
    for name in ("actor.0.weight", "actor.0.bias", "actor.2.weight", "actor.2.bias"):
        if name in state:
            arrays[name.replace(".", "_")] = state[name].detach().cpu().numpy().astype(np.float64)
    if len(arrays) != 4:
        raise SystemExit("Policy file does not contain the expected actor layers")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    print("exported", args.output, flush=True)


if __name__ == "__main__":
    main()
