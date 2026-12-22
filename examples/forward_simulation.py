"""Run a fixed-base control interval and differentiate the tip position."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from diffmanisoft import Simulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sections", type=int, choices=(2, 3, 4), default=3)
    args = parser.parse_args()
    sim = Simulator(device=args.device, num_segments=args.sections)
    action = sim.tensor([[0.6, 0, 0, 0] + [0] * (4 * (args.sections - 1))])
    action.requires_grad_()
    state = sim.step(sim.reset(), action)
    gradient, = torch.autograd.grad(state.tip_position[0, 0], action)
    if not torch.isfinite(gradient).all() or gradient.norm() == 0:
        raise FloatingPointError("Invalid endpoint gradient")
    print("Tip (m):", state.tip_position.detach().cpu().tolist())
    print("Tip x derivative w.r.t. commands:", gradient.cpu().tolist())


if __name__ == "__main__":
    main()
