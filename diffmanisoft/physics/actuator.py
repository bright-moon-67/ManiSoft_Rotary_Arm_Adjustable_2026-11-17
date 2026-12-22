"""Four quadrant chambers per section, ordered as in arm_sim.ArmConfig."""
import torch


def fiber_fit(width, depth, rear_up, tensor):
    # Analytic pseudoinverse of [1, -y, -x] at the quadrant centers.
    y = (1 if rear_up else -1) / depth
    x = 1 / width
    return tensor([[0.25, 0.25, 0.25, 0.25],
                   [-y, -y, y, y], [-x, x, x, -x]])


def update(activation, action, gain, max_ratio, fit, elements):
    activation = activation + gain * (action - activation)
    strain = ((max_ratio - 1) * activation) @ fit.T
    strain = strain.repeat_interleave(elements, dim=1)
    axial = strain[..., 0]
    zero = torch.zeros_like(axial)
    sigma = torch.stack((zero, zero, axial), -1)
    curvature = 0.5 * (strain[:, :-1, 1:] + strain[:, 1:, 1:])
    kappa = torch.cat((curvature, zero[:, :-1, None]), -1)
    return activation, sigma, kappa
