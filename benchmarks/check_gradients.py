"""Compare two-step endpoint gradients against batched central differences."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from diffmanisoft import Simulator
from diffmanisoft.physics.rotations import exp_map, log_map


def endpoint(z):
    sim = Simulator(batch_size=len(z))
    actions = z[:, :24].reshape(-1, 2, 12).transpose(0, 1)
    parameters = {
        "youngs_modulus_pa": 2e6 * z[:, 24],
        "section_mass_kg": 0.5 * z[:, 25],
        "damping": 7 * z[:, 26],
        "chamber_time_constant_s": 0.1 * z[:, 27],
        "max_length_ratio": 1 + 0.5 * z[:, 28],
        "section_bending_scales": z[:, 29:32] * sim.tensor([1, 0.025, 0.025]),
        "poisson_ratio": 0.49 * z[:, 32],
    }
    trajectory = sim.rollout(sim.reset(), actions, parameters)
    return trajectory.tip_position[-1] @ sim.tensor([0.7, -0.3, 0.5])


def check():
    torch.set_num_threads(1)
    vectors = torch.tensor([[0., 0., 0.], [1e-9, 0., 0.], [0.2, -0.1, 0.3]],
                           requires_grad=True, dtype=torch.float64)
    torch.autograd.gradcheck(exp_map, (vectors,), atol=1e-8, rtol=1e-6)
    torch.autograd.gradcheck(log_map, (exp_map(vectors),), atol=1e-8, rtol=1e-6)
    torch.testing.assert_close(log_map(exp_map(vectors)), vectors)
    values = torch.ones(33, dtype=torch.float64)
    values[:24] = torch.linspace(0.1, 0.7, 24, dtype=torch.float64)
    values.requires_grad_()
    gradient, = torch.autograd.grad(endpoint(values[None]), values)
    with torch.no_grad():
        h = 1e-4
        delta = torch.eye(len(values), dtype=values.dtype) * h
        plus, minus = endpoint(torch.cat((values + delta, values - delta))).chunk(2)
        reference = (plus - minus) / (2 * h)
        for name, indices in (("first action", slice(0, 12)), ("second action", slice(12, 24)),
                              ("material and actuator", slice(24, None))):
            actual = gradient[indices]
            expected = reference[indices]
            relative = (actual - expected).norm() / expected.norm()
            cosine = torch.cosine_similarity(actual, expected, dim=0)
            print(f"{name}: relative={relative:.3e}, cosine={cosine:.10f}")
            if not (relative < 1e-3 and cosine > 0.999):
                raise AssertionError(name)
            torch.testing.assert_close(actual, expected, atol=1e-9, rtol=1e-3)


if __name__ == "__main__":
    check()
